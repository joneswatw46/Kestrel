#pragma once

#include "chat_response.hpp"
#include "chat_utf8.hpp"

#include <functional>
#include <optional>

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
            return response_->tool(std::move(id), std::move(name));
        });
    }
    void arguments(std::size_t index, std::string_view value) {
        send([&] { return response_->arguments(index, value); });
    }
    void finish(bool length_limit = false) {
        send([&] {
            utf8_.finish();
            return response_->finish(length_limit);
        });
        if (!close(false)) throw std::runtime_error("completion unconfirmed");
    }
    void cancel() {
        ensure_active();
        if (!close(true)) throw std::runtime_error("cancellation unconfirmed");
    }

private:
    Drain drain_;
    ChatUtf8 utf8_;
    Sink sink_;
    std::optional<ChatResponse> response_;
    bool ready_ = true, writing_ = false;

    void ensure_active() const {
        if (!response_ || writing_) throw std::logic_error("inactive delivery");
    }

    bool close(bool cancel) noexcept {
        utf8_.cancel();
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
                if (!written || written > rest.size())
                    throw std::runtime_error("invalid write progress");
                rest.remove_prefix(written);
            }
            writing_ = false;
        } catch (...) {
            writing_ = false;
            close(true);
            throw;
        }
    }
};

} // namespace kestrel
