#include "chat_delivery.hpp"
#include <algorithm>

namespace {
using kestrel::ChatDelivery;

void check(bool ok) {
    if (!ok) throw std::runtime_error("delivery mismatch");
}

template<class F>
void fails(F fn) {
    try { fn(); } catch (const std::exception&) { return; }
    throw std::runtime_error("expected delivery failure");
}

void exercise(bool stream) {
    kestrel::ChatResponse ref("id", "Nano", 1, stream);
    auto expected = ref.start();
    expected += ref.text("好");
    expected += ref.tool("a", "read");
    expected += ref.arguments(0, "{}");
    expected += ref.finish();
    unsigned cancels = 0, done = 0;
    ChatDelivery slot([&](bool cancelled) {
        ++(cancelled ? cancels : done);
        return true;
    });
    std::string out;
    auto run = [&](ChatDelivery::Sink sink) {
        slot.start(std::move(sink), "id", "Nano", 1, stream);
        slot.text("好");
        slot.tool("a", "read");
        slot.arguments(0, "{}");
        slot.finish();
    };
    for (auto limit : {std::size_t(0), expected.size() / 2, expected.size() - 1}) {
        out.clear();
        auto before = cancels;
        fails([&] {
            run([&](std::string_view bytes) {
                if (out.size() == limit && limit) throw std::runtime_error("disconnect");
                auto n = std::min(bytes.size(), limit - out.size());
                out.append(bytes.substr(0, n));
                return n;
            });
        });
        fails([&] { slot.finish(); });
        fails([&] { slot.cancel(); });
        check(out == expected.substr(0, limit) && cancels == before + 1 && slot.ready());
        out.clear();
        run([&](std::string_view bytes) { out += bytes.front(); return 1; });
        fails([&] { slot.finish(); });
        check(out == expected && done == cancels && slot.ready());
    }
}
} // namespace

int main() {
    exercise(true);
    exercise(false);
    auto sink = [](std::string_view bytes) { return bytes.size(); };
    int abandoned = 0;
    {
        ChatDelivery slot([&](bool cancelled) { abandoned += cancelled; return true; });
        slot.start(sink, "id", "Nano", 1, true);
    }
    check(abandoned == 1);
    for (bool cancel : {true, false}) {
        int drains = 0;
        ChatDelivery slot([&](bool requested) {
            if (requested == cancel) ++drains;
            if (requested) throw std::runtime_error("lost acknowledgement");
            return false;
        });
        auto start = [&] { slot.start(sink, "id", "Nano", 1, false); };
        start();
        fails([&] { cancel ? slot.cancel() : slot.finish(); });
        fails(start);
        check(!slot.ready() && drains == 1);
    }
}
