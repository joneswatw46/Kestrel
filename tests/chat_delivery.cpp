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

void split_tokens(bool stream) {
    int cancelled = 0;
    ChatDelivery slot([&](bool cancel) { cancelled += cancel; return true; });
    std::string out;
    auto start = [&] {
        out.clear();
        slot.start([&](std::string_view bytes) { out += bytes; return bytes.size(); },
                   "id", "Nano", 1, stream);
    };
    const std::string word = "讀";
    for (int i = 0; i < 4; ++i) {
        start();
        const auto before = out;
        slot.token_bytes(word.substr(0, 1));
        check(before == out);
        if (i == 0) slot.cancel();
        if (i == 1) fails([&] { slot.finish(); });
        if (i == 2) fails([&] { slot.tool("a", "read"); });
        if (i == 3) fails([&] { slot.token_bytes("x"); });
        check(slot.ready() && cancelled == i + 1 && out == before);
    }
    start();
    for (char c : word) slot.token_bytes(std::string_view(&c, 1));
    slot.finish();
    kestrel::ChatResponse ref("id", "Nano", 1, stream);
    auto expected = ref.start();
    expected += ref.text(word);
    expected += ref.finish();
    check(out == expected && slot.ready() && cancelled == 4);
}

void split_arguments(bool stream) {
    int cancelled = 0;
    ChatDelivery slot([&](bool cancel) { cancelled += cancel; return true; });
    std::string out;
    auto start = [&] {
        out.clear();
        slot.start([&](std::string_view bytes) { out += bytes; return bytes.size(); },
                   "id", "Nano", 1, stream);
    };

    for (int i = 0; i < 4; ++i) {
        start();
        slot.tool("a", "read");
        slot.tool("b", "edit");
        const auto before = out;
        slot.argument_bytes(0, std::string_view("\xE4", 1));
        if (i == 0) slot.cancel();
        if (i == 1) fails([&] { slot.finish(); });
        if (i == 2) fails([&] { slot.arguments(0, "x"); });
        if (i == 3) fails([&] { slot.argument_bytes(2, "x"); });
        check(slot.ready() && cancelled == i + 1 && out == before);
    }

    const std::string argA = "{\"q\":\"中文\"}";
    const std::string argB = "{\"n\":\"🙂\"}";
    start();
    slot.tool("a", "read");
    slot.tool("b", "edit");

    kestrel::ChatResponse ref("id", "Nano", 1, stream);
    auto expected = ref.start();
    expected += ref.tool("a", "read");
    expected += ref.tool("b", "edit");
    check(out == expected);

    auto feed = [&](int index, std::string_view piece, std::string_view emitted) {
        slot.argument_bytes(index, piece);
        if (!emitted.empty()) expected += ref.arguments(index, emitted);
        check(out == expected);
    };

    feed(0, argA.substr(0, 7), "{\"q\":\"");
    feed(1, argB.substr(0, 8), "{\"n\":\"");
    feed(0, argA.substr(7, 2), "中");
    feed(1, argB.substr(8, 4), "🙂\"}");
    feed(0, argA.substr(9, 1), "");
    feed(0, argA.substr(10, 4), "文\"}");

    slot.finish();
    expected += ref.finish();
    check(out == expected && slot.ready() && cancelled == 4);

    start();
    slot.tool("a", "read");
    slot.argument_bytes(0, "{\"q\":\"\xE4");
    fails([&] { slot.finish(true); });
}

void escape_arguments(bool stream) {
    const std::string json =
        R"({"q":"a\"b","bs":"c\\d","nl":"line\nnext","u":"中文😀"})";

    ChatDelivery slot([](bool){ return true; });
    std::string out;
    slot.start([&](std::string_view b){ out += b; return b.size(); },
               "id", "Nano", 1, stream);
    slot.tool("a", "read");
    slot.tool("b", "edit");
    for (std::size_t i = 0; i < json.size(); ++i) {
        slot.argument_bytes(0, json.substr(i, 1));
        slot.argument_bytes(1, json.substr(i, 1));
    }
    slot.finish();
    check(slot.ready());

    ChatDelivery expectedSlot([](bool){ return true; });
    std::string expected;
    expectedSlot.start([&](std::string_view b){ expected += b; return b.size(); },
                       "id", "Nano", 1, stream);
    expectedSlot.tool("a", "read");
    expectedSlot.tool("b", "edit");
    for (std::size_t i = 0; i < json.size(); ) {
        const unsigned char c = static_cast<unsigned char>(json[i]);
        std::size_t len = 1;
        if ((c & 0x80u) == 0x00u) {
            len = 1;
        } else if ((c & 0xE0u) == 0xC0u) {
            len = 2;
        } else if ((c & 0xF0u) == 0xE0u) {
            len = 3;
        } else {
            len = 4;
        }
        std::string piece = json.substr(i, len);
        expectedSlot.arguments(0, piece);
        expectedSlot.arguments(1, piece);
        i += len;
    }
    expectedSlot.finish();
    check(expectedSlot.ready());

    check(out == expected);
}

void reuse_argument_index(bool stream) {
    ChatDelivery slot([](bool) { return true; });
    std::string out;
    auto sink = [&](std::string_view b) {
        out += b;
        return b.size();
    };
    auto fresh = [&] {
        kestrel::ChatResponse ref("id", "Nano", 1, stream);
        std::string s;
        s += ref.start();
        s += ref.tool("a", "read");
        s += ref.arguments(0, "{}");
        s += ref.finish();
        return s;
    };
    const std::string_view bad("\xE4\xB8", 2);
    const std::string_view incomplete("{\"x\":\"中文\"");
    check(slot.ready());
    slot.start(sink, "id", "Nano", 1, stream);
    check(!slot.ready());
    slot.tool("a", "read");
    slot.argument_bytes(0, bad);
    slot.cancel();
    check(slot.ready());
    slot.start(sink, "id", "Nano", 1, stream);
    check(!slot.ready());
    slot.tool("a", "read");
    slot.argument_bytes(0, incomplete);
    slot.finish(true);
    out.clear();
    check(slot.ready());
    slot.start(sink, "id", "Nano", 1, stream);
    check(!slot.ready());
    slot.tool("a", "read");
    slot.argument_bytes(0, "{}");
    slot.finish();
    check(out == fresh());
}

void invalid_argument_isolation(bool stream) {
    int drains = 0;
    int cancels = 0;
    std::string out;
    kestrel::ChatDelivery slot([&](bool cancel) {
        ++drains;
        if (cancel) ++cancels;
        return true;
    });
    auto sink = [&](std::string_view bytes) -> std::size_t {
        out.append(bytes);
        return bytes.size();
    };
    auto check = [](bool ok) {
        if (!ok) throw std::runtime_error("delivery mismatch");
    };

    slot.start(sink, "id", "Nano", 1, stream);
    slot.tool("a", "read");
    slot.tool("b", "write");
    slot.argument_bytes(0, "{}");
    slot.argument_bytes(1, "{");

    bool rejected = false;
    try {
        slot.finish();
    } catch (const std::exception&) {
        rejected = true;
    }
    check(rejected);
    check(drains == 1 && cancels == 1);
    check(out.find("[DONE]") == std::string::npos);
    check(slot.ready());
    check(!slot.active());

    out.clear();
    slot.start(sink, "id", "Nano", 1, stream);
    slot.tool("a", "read");
    slot.argument_bytes(0, "{}");
    slot.finish();

    std::string expected;
    kestrel::ChatResponse fresh("id", "Nano", 1, stream);
    expected += fresh.start();
    expected += fresh.tool("a", "read");
    expected += fresh.arguments(0, "{}");
    expected += fresh.finish();

    check(out == expected);
    check(drains == 2 && cancels == 1);
}

void failed_argument_drain(bool stream) {
    auto scenario = [&](bool throw_on_cancel) {
        int drains = 0;
        int cancels = 0;
        std::string out;

        kestrel::ChatDelivery slot([&](bool cancel) {
            ++drains;
            if (!cancel) return true;
            ++cancels;
            if (throw_on_cancel) throw std::runtime_error("drain failed");
            return false;
        });
        auto sink = [&](std::string_view bytes) -> std::size_t {
            out.append(bytes);
            return bytes.size();
        };

        slot.start(sink, "id", "Nano", 1, stream);
        slot.tool("a", "read");
        slot.argument_bytes(0, "[]");

        fails([&] { slot.finish(); });
        fails([&] { slot.start(sink, "id", "Nano", 1, stream); });

        check(drains == 1 && cancels == 1);
        check(!slot.active());
        check(out.find("[DONE]") == std::string::npos);
        if (!stream) check(out.empty());
    };

    scenario(false);
    scenario(true);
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
void interrupted_arguments(bool stream) {
    int drains = 0;
    std::string out;
    bool fail = false;
    int phase = 0;

    kestrel::ChatDelivery slot([&](bool) {
        ++drains;
        return true;
    });

    auto sink = [&](std::string_view bytes) -> std::size_t {
        if (!fail || phase == 2) {
            out.append(bytes);
            return bytes.size();
        }
        if (phase == 0) {
            phase = 1;
            out.append(bytes.substr(0, 1));
            return bytes.empty() ? 0 : 1;
        }
        phase = 2;
        return 0;
    };

    slot.start(sink, "id", "Nano", 1, stream);
    slot.tool("a", "read");
    slot.tool("b", "write");

    if (stream) {
        fail = true;
        fails([&] { slot.argument_bytes(0, R"({"old":0})"); });
    } else {
        slot.arguments(0, R"({"old":0})");
        slot.arguments(1, R"({"old":1})");
        fail = true;
        fails([&] { slot.finish(); });
    }

    check(drains == 1);
    check(slot.ready());
    check(!slot.active());

    out.clear();
    slot.start(sink, "id", "Nano", 1, stream);
    slot.tool("a", "read");
    slot.tool("b", "write");

    const std::string_view a = R"({"new":0})";
    const std::string_view b = R"({"new":1})";

    if (stream) {
        slot.argument_bytes(0, a);
        slot.argument_bytes(1, b);
    } else {
        slot.arguments(0, a);
        slot.arguments(1, b);
    }
    slot.finish();

    std::string expected;
    kestrel::ChatResponse fresh("id", "Nano", 1, stream);
    expected += fresh.start();
    expected += fresh.tool("a", "read");
    expected += fresh.tool("b", "write");
    expected += fresh.arguments(0, a);
    expected += fresh.arguments(1, b);
    expected += fresh.finish();

    check(out == expected);
    check(drains == 2);
}

} // namespace

int main() {
    interrupted_arguments(false);
    interrupted_arguments(true);
    failed_argument_drain(false);
    failed_argument_drain(true);
    invalid_argument_isolation(false);
    invalid_argument_isolation(true);
    reuse_argument_index(true);
    reuse_argument_index(false);
    escape_arguments(false);
    escape_arguments(true);
    split_tokens(true);
    split_tokens(false);
    split_arguments(true);
    split_arguments(false);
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
