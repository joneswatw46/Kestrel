#pragma once

#include "chat_response.hpp"
#include "chat_utf8.hpp"

#include <exception>
#include <functional>
#include <optional>
#include <system_error>
#include <vector>

namespace kestrel {

// One synchronous engine slot. A sink consumes a prefix of the supplied bytes.
// Drain receives the cancellation intent. The resident-step adapter must only
// send "cancel" if waiting for an action, then await "cancelled". After the
// last ID it must instead await "done". Only a confirmed reset returns true.
class ChatDelivery {
public:
    using Sink = std::function<std::size_t(std::string_view)>;
    using Drain = std::function<bool(bool)>;

    explicit ChatDelivery(Drain drain) : drain_(std::move(drain)) {
        if (!drain_) throw std::invalid_argument("missing drain");
    }
    ChatDelivery(const ChatDelivery&) = delete;
    ChatDelivery& operator=(const ChatDelivery&) = delete;
    ~ChatDelivery() { if (response_) close(true); }

    bool ready() const { return ready_; }
    bool active() const { return response_.has_value(); }

    void start(Sink sink, std::string_view id, std::string_view model,
               std::int64_t created, bool stream) {
        if (!ready_) throw std::logic_error("slot not drained");
        if (!sink) throw std::invalid_argument("missing sink");
        response_.emplace(id, model, created, stream);
        sink_ = std::move(sink);
        ready_ = false;
        send([&] { return response_->start(); });
    }

    // A single decoded token may end in the middle of a UTF-8 sequence.
    // Keep text() for callers that already have complete fragments.
    void token_bytes(std::string_view bytes) {
        send([&] {
            auto complete = utf8_.push(bytes);
            return complete.empty() ? std::string{} : response_->text(complete);
        });
    }
    void text(std::string_view value) {
        send([&] {
            utf8_.finish();
            return response_->text(value);
        });
    }
    void tool(std::string id, std::string name) {
        send([&] {
            utf8_.finish();
            auto result = response_->tool(std::move(id), std::move(name));
            argument_utf8_.emplace_back();
            return result;
        });
    }
    void arguments(std::size_t index, std::string_view value) {
        send([&] {
            if (index >= argument_utf8_.size())
                throw std::invalid_argument("argument index out of range");
            argument_utf8_[index].finish();
            return response_->arguments(index, value);
        });
    }

    void argument_bytes(std::size_t index, std::string_view bytes) {
        send([&] {
            if (index >= argument_utf8_.size())
                throw std::invalid_argument("argument index out of range");
            auto complete = argument_utf8_[index].push(bytes);
            if (complete.empty()) return std::string{};
            return response_->arguments(index, complete);
        });
    }
    // Sequential decoders may know that an argument ended before EOS.
    // Other producers can continue interleaving fragments until finish().
    void check_arguments(std::size_t index) {
        ensure_active();
        if (index >= argument_utf8_.size())
            throw std::invalid_argument("argument index out of range");
        argument_utf8_[index].finish();
        simdjson::dom::parser parser;
        response_->check_arguments(index, parser);
    }

    void finish(bool length_limit = false) {
        send([&] {
            utf8_.finish();
            for (auto& utf8 : argument_utf8_) utf8.finish();
            return response_->finish(length_limit);
        });
        if (!close(false)) throw std::runtime_error("completion unconfirmed");
    }
    void cancel() {
        ensure_active();
        if (!close(true)) throw std::runtime_error("cancellation unconfirmed");
    }

private:
    // Reconstructing a system_error from code() and what() would append
    // the platform message twice. Copy the code and retain the typed cause.
    struct UnconfirmedWrite : std::system_error, std::nested_exception {
        std::string message;
        explicit UnconfirmedWrite(const std::system_error& cause)
            : std::system_error(cause), message(std::string(cause.what()) + "; cancellation unconfirmed") {}
        const char* what() const noexcept override { return message.c_str(); }
    };

    Drain drain_;
    ChatUtf8 utf8_;
    std::vector<ChatUtf8> argument_utf8_;
    Sink sink_;
    std::optional<ChatResponse> response_;
    bool ready_ = true, writing_ = false;

    void ensure_active() const {
        if (!response_ || writing_) throw std::logic_error("inactive delivery");
    }

    bool close(bool cancel) noexcept {
        utf8_.cancel();
        argument_utf8_.clear();
        response_.reset();
        sink_ = {};
        try { ready_ = drain_(cancel); }
        catch (...) { ready_ = false; }
        return ready_;
    }

    template<class Encode>
    void send(Encode encode) {
        ensure_active();
        writing_ = true;
        try {
            const auto bytes = encode();
            std::string_view rest(bytes);
            while (!rest.empty()) {
                const auto written = sink_(rest);
                if (!written || written > rest.size()) break;
                rest.remove_prefix(written);
            }
            writing_ = false;
            if (rest.empty()) return;
        } catch (const std::invalid_argument& cause) {
            // Decode errors here close the slot before ChatEndpoint can
            // report a failed cancellation. Keep the typed cause as well.
            writing_ = false;
            if (!close(true))
                std::throw_with_nested(std::runtime_error(
                    std::string(cause.what()) + "; cancellation unconfirmed"));
            throw;
        } catch (const std::system_error& cause) {
            writing_ = false;
            if (!close(true)) throw UnconfirmedWrite(cause);
            throw;
        } catch (...) {
            writing_ = false;
            close(true);
            throw;
        }
        // A bad count has no sink exception to rethrow. Drain once, outside
        // the handlers above, so the diagnostic also reflects slot reuse.
        throw std::runtime_error(close(true) ? "invalid write progress"
            : "invalid write progress; cancellation unconfirmed");
    }
};

} // namespace kestrel
