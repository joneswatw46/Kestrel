#pragma once

#include "chat_delivery.hpp"
#include "chat_request.hpp"
#include "dsa_select.hpp"
#include "kv_page.hpp"

#include <charconv>
#include <exception>
#include <istream>
#include <ostream>
#include <span>

namespace kestrel {

// Adapter for --resident-step N. Bind N for a fixed worker, or omit it when
// launching a worker with exactly the request limit. The caller owns the streams.
class ResidentChatStep {
    enum class Phase { idle, reading, action, last };
    Phase phase_ = Phase::idle;
    std::istream& replies_;
    std::ostream& actions_;
    std::size_t worker_count_ = 0;
    std::size_t text_context_ = kDsaTopK;

    std::string line() {
        // Longest valid line is "cancelled". Keep embedded NULs visible
        // to the comparisons and require a terminating newline.
        char value[sizeof("cancelled")];
        if (!replies_.getline(value, sizeof(value)) || replies_.eof())
            throw std::runtime_error("incomplete resident reply");
        return {value, static_cast<std::size_t>(replies_.gcount() - 1)};
    }

    bool drain() {
        if (phase_ == Phase::idle) return true;
        if (phase_ == Phase::reading) return false;
        const bool cancel = phase_ == Phase::action;
        phase_ = Phase::reading;
        if (cancel && !(actions_ << "cancel\n" << std::flush)) return false;
        if (line() != (cancel ? "cancelled" : "done")) return false;
        phase_ = Phase::idle;
        return true;
    }

public:
    enum class TextContext { standard, selected_32k };
    ChatDelivery slot{[this](bool) { return drain(); }};

    ResidentChatStep(std::istream& replies, std::ostream& actions,
                     TextContext context = TextContext::standard)
        : replies_(replies), actions_(actions),
          text_context_(context == TextContext::selected_32k ? 32768 : kDsaTopK) {}

    ResidentChatStep(std::istream& replies, std::ostream& actions, std::size_t count)
        : replies_(replies), actions_(actions), worker_count_(count) {
        if (!count) throw std::invalid_argument("invalid resident step count");
    }

    std::size_t text_context() const { return text_context_; }

    void check_limit(std::size_t limit) const {
        if (worker_count_ && limit > worker_count_)
            throw std::invalid_argument("request exceeds resident step count");
    }

    // Only the launcher accepts a count and prompt line. An already
    // running --resident-step process accepts next/cancel exclusively.
    void check_prompt(std::span<const int> ids, std::size_t limit, bool image = false) const {
        check_limit(limit);
        const auto count = worker_count_ ? worker_count_ : limit;
        const auto context = image ? kDsaTopK : text_context_;
        if (!limit || ids.empty() || count > kDsaTopK || ids.size() > context - count)
            throw std::invalid_argument(context == kDsaTopK ? "invalid short resident prompt length"
                                                          : "invalid selected resident prompt length");
        for (int id : ids)
            if (id < 0 || id >= 262144) throw std::invalid_argument("invalid Nano prompt ID");
    }

    void check_image_request(std::string_view body, std::size_t limit) const {
        if (body.empty() || body.size() > (1U << 20) ||
            (worker_count_ && limit != worker_count_))
            throw std::invalid_argument("invalid resident image request");
    }

    template<class Emit>
    bool generate_prompt(std::span<const int> ids, std::size_t limit, Emit emit,
                         std::string_view image_body = {}) {
        if (!slot.active() || phase_ != Phase::idle)
            throw std::logic_error("invalid resident submission");
        check_prompt(ids, limit, !image_body.empty());
        std::string command;
        if (!image_body.empty()) {
#ifdef KESTREL_IMAGE_CHAT
            // The worker renders the original PNG request, not bare image
            // placeholder IDs. Embedded LFs count toward the byte length.
            check_image_request(image_body, limit);
            command = "image " + std::to_string(limit) + " " +
                      std::to_string(image_body.size()) + "\n";
            command.append(image_body);
#else
            throw std::invalid_argument("resident image support disabled");
#endif
        } else {
            command = std::to_string(worker_count_ ? worker_count_ : limit);
            for (int id : ids) {
                command += ' ';
                command += std::to_string(id);
            }
            command += '\n';
        }
        // A short write or failed flush leaves the launch state unknown.
        // Do not send a cancellation command into a partial prompt.
        phase_ = Phase::reading;
        if (!actions_.write(command.data(), command.size()).flush())
            throw std::runtime_error("resident prompt submission failed");
        return read_tokens(limit, emit);
    }

    // emit returns true on a semantic stop (e.g. EOS). A final ID never
    // accepts an action, even if delivery fails while writing that ID.
    template<class Emit>
    bool generate(std::size_t limit, Emit emit) {
        if (!slot.active() || phase_ != Phase::idle || !limit)
            throw std::logic_error("invalid resident generation");
        check_limit(limit);
        return read_tokens(limit, emit);
    }

private:
    template<class Emit>
    bool read_tokens(std::size_t limit, Emit& emit) {
        const auto count = worker_count_ ? worker_count_ : limit;
        for (std::size_t i = 0; ; ++i) {
            phase_ = Phase::reading;
            if (i && !(actions_ << "next\n" << std::flush))
                throw std::runtime_error("resident action failed");
            const auto value = line();
            unsigned id;
            const auto end = value.data() + value.size();
            const auto [p, ec] = std::from_chars(value.data(), end, id);
            // Match the HTTP launcher's canonical decimal Nano IDs. An
            // ambiguous reply must not be treated as a valid EOS or reset.
            if (ec != std::errc{} || p != end || id >= 262144 ||
                (value.size() > 1 && value.front() == '0'))
                throw std::runtime_error("invalid Nano token ID");
            phase_ = i + 1 == count ? Phase::last : Phase::action;
            const bool stop = emit(id);
            if (!slot.active()) throw std::runtime_error("resident delivery ended early");
            if (stop || i + 1 == limit) {
                // A shorter request still leaves the worker waiting for an
                // action. Cancel the unused steps, but report a length stop.
                // Confirm reset before the endpoint emits its final event.
                if (!drain()) throw std::runtime_error("resident reset unconfirmed");
                return !stop;
            }
        }
    }
};

// HTTP transport supplies a bounded, fully received request. Tokenization
// includes the rendered template, images and tools before slot admission.
struct ChatEndpoint {
    std::string model;
    std::size_t context, output_limit, body_limit;

    template<class Encode>
    static auto encode_input(Encode& encode, const ChatRequest& request, const std::string& body) {
        if constexpr (requires { encode(request, body); }) return encode(request, body);
        else return encode(request);
    }

    // Pass the adapter itself for fixed workers so admission happens before
    // encoding, opening an SSE response or submitting the prompt.
    template<class Encode, class Open, class Generate>
    void serve(std::string_view method, std::string_view path, const std::string& body,
               std::string_view id, std::int64_t created, ResidentChatStep& worker,
               Encode encode, Open open, Generate generate) const {
        serve(method, path, body, id, created, worker.slot,
              [&](const ChatRequest& request) {
                  worker.check_limit(request.max_tokens);
                  return encode_input(encode, request, body);
              }, std::move(open), std::move(generate));
    }

    template<class Encode, class Open, class Generate>
    void serve(std::string_view method, std::string_view path, const std::string& body,
               std::string_view id, std::int64_t created, ChatDelivery& slot,
               Encode encode, Open open, Generate generate) const {
        if (method != "POST" || path != "/v1/chat/completions")
            throw std::invalid_argument("unsupported chat route");
        if (body.size() > body_limit || !context || context > kMaxTokens ||
            !output_limit || output_limit > context)
            throw std::invalid_argument("invalid chat limits");
        if (!slot.ready()) throw std::logic_error("chat slot unavailable");
        const auto request = parse_chat_request(body, output_limit);
        if (request.model != model || id.empty() || created < 0)
            throw std::invalid_argument("invalid chat metadata");
        const auto prompt = [&] {
            try { return encode_input(encode, request, body); }
            catch (const std::length_error& limit) {
                // The PNG decoder checks aggregate budgets before admission.
                throw std::invalid_argument(limit.what());
            }
        }();
        // Image generation needs the original pixel and position mappings,
        // but context admission counts only the expanded sequence.
        const auto positions = [&] {
            if constexpr (requires { prompt.tokens.size(); }) return prompt.tokens.size();
            else return prompt.size();
        }();
        if (!positions || positions > context - request.max_tokens)
            throw std::invalid_argument("chat context exceeded");
        // A successful open returns a short-write-aware body sink. The
        // generator pushes complete UTF-8 events and reports length stops.
        auto sink = open(request.stream ? "text/event-stream" : "application/json");
        slot.start(std::move(sink), id, model, created, request.stream);
        try {
            const bool truncated = generate(prompt, request.max_tokens, slot);
            slot.finish(truncated);
        } catch (...) {
            // A failed write has already requested a drain. Never issue a
            // second cancel or reuse a slot with unconfirmed completion.
            if (!slot.active()) throw;
            const auto original = std::current_exception();
            try {
                slot.cancel();
            } catch (const std::runtime_error& cancel) {
                // Keep both diagnostics for the launcher and the typed
                // cause for callers. Non-standard exceptions pass through.
                try { std::rethrow_exception(original); }
                catch (const std::exception& cause) {
                    std::throw_with_nested(std::runtime_error(
                        std::string(cause.what()) + "; " + cancel.what()));
                }
            }
            throw;
        }
    }
};
} // namespace kestrel
