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

void repeated_tool_id(bool stream) {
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

    std::string expected;

    out.clear();
    kestrel::ChatResponse r1("req-1", "Nano-A", 101, stream);
    slot.start(sink, "req-1", "Nano-A", 101, stream);
    expected += r1.start();
    slot.tool("shared", "read");
    expected += r1.tool("shared", "read");
    slot.tool("aux", "stat");
    expected += r1.tool("aux", "stat");
    slot.arguments(0, "{\"shared\":\"one\"}");
    expected += r1.arguments(0, "{\"shared\":\"one\"}");
    slot.arguments(1, "{\"aux\":2}");
    expected += r1.arguments(1, "{\"aux\":2}");
    slot.finish();
    expected += r1.finish();
    check(out == expected);
    check(drains == 1 && cancels == 0);

    out.clear();
    expected.clear();
    kestrel::ChatResponse r2("req-2", "Nano-B", 202, stream);
    slot.start(sink, "req-2", "Nano-B", 202, stream);
    expected += r2.start();
    slot.tool("aux", "touch");
    expected += r2.tool("aux", "touch");
    slot.tool("shared", "write");
    expected += r2.tool("shared", "write");
    slot.arguments(0, "{\"aux\":true}");
    expected += r2.arguments(0, "{\"aux\":true}");
    slot.arguments(1, "{\"shared\":\"二\",\"n\":3}");
    expected += r2.arguments(1, "{\"shared\":\"二\",\"n\":3}");
    slot.finish();
    expected += r2.finish();
    check(out == expected);
    check(drains == 2 && cancels == 0);

    out.clear();
    expected.clear();
    kestrel::ChatResponse r3("req-3", "Nano-C", 303, stream);
    slot.start(sink, "req-3", "Nano-C", 303, stream);
    expected += r3.start();
    slot.tool("shared", "exec");
    expected += r3.tool("shared", "exec");
    slot.tool("aux", "close");
    expected += r3.tool("aux", "close");
    slot.arguments(0, "{\"shared\":[4,5]}");
    expected += r3.arguments(0, "{\"shared\":[4,5]}");
    slot.arguments(1, "{\"aux\":null}");
    expected += r3.arguments(1, "{\"aux\":null}");
    slot.finish();
    expected += r3.finish();
    check(out == expected);
    check(drains == 3 && cancels == 0);
}

template<class F>
void expect_invalid_progress(bool confirmed, F write) {
    try {
        write();
    } catch (const std::runtime_error& error) {
        check(std::string_view(error.what()) == (confirmed ? "invalid write progress"
            : "invalid write progress; cancellation unconfirmed"));
        return;
    }
    throw std::runtime_error("expected invalid write progress");
}

void short_write_drain_failure(bool stream) {
    int drains = 0;
    int cancel_drains = 0;
    int armed_calls = 0;
    bool armed = false;
    std::string out;

    ChatDelivery slot([&](bool cancel) {
        ++drains;
        if (!cancel) return true;
        ++cancel_drains;
        throw std::runtime_error("drain failed");
    });

    auto sink = [&](std::string_view bytes) -> std::size_t {
        if (!armed) {
            out.append(bytes);
            return bytes.size();
        }
        ++armed_calls;
        if (armed_calls == 1) {
            out.append(bytes.substr(0, 1));
            return 1;
        }
        return 0;
    };

    slot.start(sink, "id", "Nano", 1, stream);
    slot.tool("a", "read");
    if (!stream) slot.argument_bytes(0, "{}");

    armed = true;
    expect_invalid_progress(false, [&] {
        if (stream) slot.arguments(0, "{}");
        else slot.finish();
    });

    check(armed_calls == 2);
    check(drains == 1 && cancel_drains == 1);
    check(!slot.ready());
    check(!slot.active());
    check(out.find("[DONE]") == std::string::npos);
    fails([&] { slot.start(sink, "id", "Nano", 1, stream); });
}

void interleaved_length(bool stream) {
    int drains = 0, cancels = 0;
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
    const std::string_view tail("\xE4\xB8", 2);
    for (std::size_t bad = 0; bad < 2; ++bad) {
        out.clear();
        slot.start(sink, "id", "Nano", 1, stream);
        slot.tool("a", "read");
        slot.tool("b", "write");
        slot.argument_bytes(bad, tail);
        slot.argument_bytes(1 - bad, "{}");
        const auto before = out.size();
        fails([&] { slot.finish(true); });
        check(out.size() == before);
        check(out.find("[DONE]") == std::string::npos);
        check(drains == static_cast<int>(bad * 2 + 1));
        check(cancels == static_cast<int>(bad + 1));
        check(slot.ready() && !slot.active());
        out.clear();
        slot.start(sink, "id", "Nano", 1, stream);
        slot.tool("a", "read");
        slot.tool("b", "write");
        slot.argument_bytes(0, "{}");
        slot.argument_bytes(1, "{}");
        slot.finish();
        std::string expected;
        kestrel::ChatResponse ref("id", "Nano", 1, stream);
        expected += ref.start();
        expected += ref.tool("a", "read");
        expected += ref.tool("b", "write");
        expected += ref.arguments(0, "{}");
        expected += ref.arguments(1, "{}");
        expected += ref.finish();
        check(out == expected);
        check(drains == static_cast<int>(bad * 2 + 2));
        check(cancels == static_cast<int>(bad + 1));
    }
}

void invalid_progress(bool stream) {
    auto run = [&](bool confirmed) {
        int drains = 0, cancels = 0, phase = 0;
        std::string out;
        kestrel::ChatDelivery slot([&](bool cancel) {
            ++drains;
            if (cancel) ++cancels;
            return cancel ? confirmed : true;
        });
        auto sink = [&](std::string_view b) -> std::size_t {
            if (phase == 0 &&
                (!stream || b.find("[DONE]") != std::string_view::npos)) {
                phase = 1;
                out.push_back(b.front());
                return 1;
            }
            if (phase == 1) {
                phase = 2;
                return b.size() + 1;
            }
            out.append(b);
            return b.size();
        };
        auto fresh = [&] {
            kestrel::ChatResponse ref("id", "Nano", 1, stream);
            std::string result;
            result += ref.start();
            result += ref.tool("a", "read");
            result += ref.arguments(0, "{}");
            result += ref.finish();
            return result;
        };
        const auto expected = fresh();
        slot.start(sink, "id", "Nano", 1, stream);
        slot.tool("a", "read");
        slot.argument_bytes(0, "{\"old\":1}");
        expect_invalid_progress(confirmed, [&] { slot.finish(); });
        check(phase == 2);
        check(drains == 1 && cancels == 1);
        check(!slot.active());
        check(out != expected);
        check(!stream ? out.size() == 1
                      : out.find("[DONE]") == std::string_view::npos);
        if (confirmed) {
            check(slot.ready());
            out.clear();
            slot.start(sink, "id", "Nano", 1, stream);
            slot.tool("a", "read");
            slot.argument_bytes(0, "{}");
            slot.finish();
            check(out == expected);
            check(drains == 2 && cancels == 1);
        } else {
            check(!slot.ready());
            fails([&] { slot.start(sink, "id", "Nano", 1, stream); });
            fails([&] { slot.tool("a", "read"); });
            fails([&] { slot.argument_bytes(0, "{}"); });
            check(drains == 1 && cancels == 1);
        }
    };
    run(true);
    run(false);
}

void duplicate_call_recovery(bool stream) {
    int drains = 0, cancels = 0;
    std::string out;
    kestrel::ChatDelivery slot([&](bool cancel) { ++drains; cancels += cancel; return true; });
    auto sink = [&](std::string_view b) { out.append(b); return b.size(); };
    slot.start(sink, "id", "Nano", 1, stream);
    slot.tool("a", "read");
    slot.tool("b", "read");
    slot.argument_bytes(0, "{}");
    slot.argument_bytes(1, "\xE4\xB8");
    fails([&] { slot.tool("a", "read"); });
    check(drains == 1 && cancels == 1);
    check(slot.ready() && !slot.active());
    check(out.find("[DONE]") == std::string::npos);
    out.clear();
    slot.start(sink, "id", "Nano", 1, stream);
    slot.tool("b", "read");
    slot.tool("a", "read");
    slot.argument_bytes(0, "{}");
    slot.argument_bytes(1, "{}");
    slot.finish();
    kestrel::ChatResponse ref("id", "Nano", 1, stream);
    std::string expected;
    expected += ref.start();
    expected += ref.tool("b", "read");
    expected += ref.tool("a", "read");
    expected += ref.arguments(0, "{}");
    expected += ref.arguments(1, "{}");
    expected += ref.finish();
    check(out == expected);
    check(drains == 2 && cancels == 1);
}

void reentrant_tool_sink(bool stream) {
    int drains = 0;
    int cancels = 0;
    std::string out;
    bool armed = false;
    bool attempted = false;
    const std::string object = "{\"query\":\"ok\"}";

    ChatDelivery slot([&](bool cancel) {
        ++drains;
        cancels += cancel ? 1 : 0;
        return true;
    });

    auto sink = [&](std::string_view bytes) -> std::size_t {
        check(!bytes.empty());
        out.push_back(bytes.front());
        if (armed && !attempted) {
            attempted = true;
            fails([&] { slot.cancel(); });
            fails([&] { slot.argument_bytes(0, "{\"query\":\"bad\"}"); });
        }
        return 1;
    };

    slot.start(sink, "id", "Nano", 1, stream);
    slot.tool("call", "lookup");
    armed = true;
    slot.argument_bytes(0, object);
    check(drains == 0);

    slot.finish();

    check(attempted);
    check(drains == 1);
    check(cancels == 0);
    check(slot.ready());
    check(!slot.active());

    kestrel::ChatResponse expected("id", "Nano", 1, stream);
    std::string intact;
    intact += expected.start();
    intact += expected.tool("call", "lookup");
    intact += expected.arguments(0, object);
    intact += expected.finish();
    check(out == intact);
}

void drain_reentry(bool stream) {
    int drains = 0;
    int cancels = 0;
    std::string out;
    std::size_t mark = 0;

    auto sink = [&](std::string_view bytes) {
        out.append(bytes);
        return bytes.size();
    };

    ChatDelivery slot([&](bool cancel) {
        ++drains;
        cancels += cancel ? 1 : 0;
        if (cancel) {
            check(!slot.active());
            check(!slot.ready());
            check(out.size() == mark);
            fails([&] { slot.start(sink, "id", "Nano", 1, stream); });
            fails([&] { slot.argument_bytes(0, "\xE4\xB8\xAD"); });
            check(out.size() == mark);
        }
        return true;
    });

    slot.start(sink, "id", "Nano", 1, stream);
    slot.tool("call", "lookup");
    slot.argument_bytes(0, "\xE4\xB8");
    mark = out.size();

    slot.cancel();
    check(slot.ready());
    check(!slot.active());

    out.clear();
    slot.start(sink, "id", "Nano", 1, stream);
    slot.tool("call", "lookup");
    slot.argument_bytes(0, "{\"query\":\"\xE4\xB8\xAD\"}");
    slot.finish();

    kestrel::ChatResponse expected("id", "Nano", 1, stream);
    std::string wanted;
    wanted += expected.start();
    wanted += expected.tool("call", "lookup");
    wanted += expected.arguments(0, "{\"query\":\"\xE4\xB8\xAD\"}");
    wanted += expected.finish();

    check(out == wanted);
    check(drains == 2);
    check(cancels == 1);
}

void failed_final_drain(bool stream) {
    int drains = 0;
    int cancels = 0;
    std::string out;
    auto sink = [&](std::string_view bytes) -> std::size_t {
        out.append(bytes);
        return bytes.size();
    };

    std::size_t mark = 0;
    {
        kestrel::ChatDelivery slot([&](bool cancel) {
            ++drains;
            cancels += cancel ? 1 : 0;
            return false;
        });

        slot.start(sink, "id", "Nano", 1, stream);
        slot.tool("call", "lookup");
        slot.argument_bytes(0, "{\"query\":\"ok\"}");
        fails([&] { slot.finish(); });

        check(drains == 1);
        check(cancels == 0);
        check(!slot.active());
        check(!slot.ready());

        mark = out.size();
        fails([&] { slot.start(sink, "id", "Nano", 1, stream); });
        check(!slot.active());
        check(out.size() == mark);
        check(drains == 1);
        check(cancels == 0);
    }

    check(out.size() == mark);
    check(drains == 1);
    check(cancels == 0);
}

void pending_indices_replay(bool stream) {
    for (int mode = 0; mode < 2; ++mode) {
        int drains = 0, cancels = 0;
        std::string out;
        kestrel::ChatDelivery slot([&](bool cancel) {
            ++drains;
            cancels += cancel;
            return true;
        });
        auto sink = [&](std::string_view b) { out.append(b); return b.size(); };

        slot.start(sink, "id", "Nano", 1, stream);
        slot.tool("a", "read");
        slot.tool("b", "edit");
        const auto snapshot = out;
        slot.argument_bytes(0, "\xE4\xB8");
        slot.argument_bytes(1, "\xE5\xBD");
        check(out == snapshot);

        fails([&] {
            if (mode == 0) slot.argument_bytes(2, "\xF0");
            else slot.arguments(2, "{}");
        });
        check(out == snapshot);
        check(drains == 1 && cancels == 1);
        check(slot.ready() && !slot.active());

        out.clear();
        slot.start(sink, "id", "Nano", 1, stream);
        slot.tool("b", "edit");
        slot.tool("a", "read");
        slot.argument_bytes(1, "{\"alpha\":1}");
        slot.argument_bytes(0, "{\"beta\":2}");
        slot.finish();

        kestrel::ChatResponse ref("id", "Nano", 1, stream);
        std::string expected;
        expected += ref.start();
        expected += ref.tool("b", "edit");
        expected += ref.tool("a", "read");
        expected += ref.arguments(1, "{\"alpha\":1}");
        expected += ref.arguments(0, "{\"beta\":2}");
        expected += ref.finish();
        check(out == expected);
        check(drains == 2 && cancels == 1);
        check(slot.ready() && !slot.active());
    }
}

void abandoned_tools(bool stream) {
    for (int mode = 0; mode < 3; ++mode) {
        int drains = 0;
        bool cancel_seen = false;
        std::string out;
        std::string snapshot;

        auto sink = [&](std::string_view bytes) -> std::size_t {
            out.append(bytes);
            return bytes.size();
        };

        {
            kestrel::ChatDelivery slot([&](bool cancel) -> bool {
                ++drains;
                cancel_seen = cancel;
                if (mode == 0) return true;
                if (mode == 1) return false;
                throw std::runtime_error("drain failure");
            });

            slot.start(sink, "id", "model", 1, stream);
            slot.tool("call-a", "read");
            slot.tool("call-b", "write");
            snapshot = out;

            slot.argument_bytes(0, "\xE4\xB8");
            slot.argument_bytes(1, "\xE5\xBD");

            check(slot.active());
            check(drains == 0);
        }

        check(out == snapshot);
        check(drains == 1);
        check(cancel_seen);
    }
}

void failed_sink_reset(bool stream) {
    struct SinkError : std::system_error {
        SinkError() : std::system_error(std::make_error_code(std::errc::io_error), "custom sink") {}
    };
    const SinkError original;
    int cancels = 0;
    ChatDelivery slot([&](bool cancel) { cancels += cancel; return false; });
    bool drop = false, nested = false;
    slot.start([&](std::string_view bytes) {
        if (drop) throw original;
        return bytes.size();
    }, "id", "Nano", 1, stream);
    slot.tool("a", "read");
    drop = true;
    try {
        slot.arguments(0, "{}");
        slot.finish();
    } catch (const std::system_error& error) {
        check(error.code() == original.code());
        check(error.what() == std::string(original.what()) + "; cancellation unconfirmed");
        try { std::rethrow_if_nested(error); }
        catch (const SinkError& cause) {
            nested = cause.code() == original.code() && std::string_view(cause.what()) == original.what();
        }
    }
    check(nested && cancels == 1 && !slot.active() && !slot.ready());
}

void throwing_sink_recovery(bool stream) {
    for (int mode = 0; mode < 2; ++mode) {
        const bool reject = mode == 1;
        const std::string original = "transport write failed";
        int drains = 0, cancels = 0, bad_calls = 0;
        std::string out;

        kestrel::ChatDelivery slot([&](bool cancel) -> bool {
            ++drains;
            if (cancel) ++cancels;
            if (reject && cancel) throw std::runtime_error("drain failed too");
            return true;
        });

        auto bad_sink = [&](std::string_view bytes) -> std::size_t {
            check(!bytes.empty());
            ++bad_calls;
            if (bad_calls == 1) {
                out.push_back(bytes.front());
                return 1;
            }
            throw std::runtime_error(original);
        };

        bool caught = false;
        try {
            slot.start(bad_sink, "id", "Nano", 1, stream);
            if (!stream) {
                slot.text("old");
                slot.finish();
            }
        } catch (const std::runtime_error& error) {
            caught = true;
            check(std::string(error.what()) == original);
        }

        check(caught);
        check(bad_calls == 2);
        check(out.size() == 1);
        check(drains == 1 && cancels == 1);
        check(!slot.active());
        check(slot.ready() == !reject);

        if (reject) {
            fails([&] { slot.start(bad_sink, "id", "Nano", 1, stream); });
            check(out.size() == 1);
            check(bad_calls == 2);
            check(drains == 1 && cancels == 1);
            check(!slot.active() && !slot.ready());
        } else {
            out.clear();
            auto sink = [&](std::string_view bytes) -> std::size_t {
                out.append(bytes);
                return bytes.size();
            };

            slot.start(sink, "id2", "Nano", 2, stream);
            slot.text("plain");
            slot.finish();

            kestrel::ChatResponse expected("id2", "Nano", 2, stream);
            std::string wanted;
            wanted += expected.start();
            wanted += expected.text("plain");
            wanted += expected.finish();

            check(out == wanted);
            check(bad_calls == 2);
            check(drains == 2 && cancels == 1);
            check(slot.ready() && !slot.active());
        }
    }
}

void length_then_replay(bool stream) {
    int normal_drains = 0;
    int cancel_drains = 0;
    std::string out;
    kestrel::ChatDelivery slot([&](bool cancel) {
        if (cancel) ++cancel_drains;
        else ++normal_drains;
        return true;
    });
    auto sink = [&](std::string_view bytes) -> std::size_t {
        out.append(bytes);
        return bytes.size();
    };
    const std::string_view incomplete = "{\"a\":";
    for (std::size_t bad = 0; bad < 2; ++bad) {
        const int normal_before = normal_drains;
        const int cancel_before = cancel_drains;
        out.clear();
        slot.start(sink, "id", "Nano", 1, stream);
        slot.tool("a", "read");
        slot.tool("b", "write");
        slot.argument_bytes(bad, incomplete);
        slot.argument_bytes(1 - bad, "{}");
        slot.finish(true);
        check(slot.ready() && !slot.active());
        check(out.find("\"finish_reason\":\"tool_calls\"") == std::string::npos);
        check(normal_drains == normal_before + 1);
        check(cancel_drains == cancel_before);
        std::string expected;
        kestrel::ChatResponse ref("id", "Nano", 1, stream);
        expected += ref.start();
        expected += ref.tool("a", "read");
        expected += ref.tool("b", "write");
        expected += ref.arguments(bad, incomplete);
        expected += ref.arguments(1 - bad, "{}");
        expected += ref.finish(true);
        check(out == expected);

        out.clear();
        slot.start(sink, "id", "Nano", 1, stream);
        slot.tool("b", "write");
        slot.tool("a", "read");
        slot.argument_bytes(0, "{}");
        slot.argument_bytes(1, "{}");
        slot.finish();
        check(slot.ready() && !slot.active());
        check(normal_drains == normal_before + 2);
        check(cancel_drains == cancel_before);
        std::string replay_expected;
        kestrel::ChatResponse replay_ref("id", "Nano", 1, stream);
        replay_expected += replay_ref.start();
        replay_expected += replay_ref.tool("b", "write");
        replay_expected += replay_ref.tool("a", "read");
        replay_expected += replay_ref.arguments(0, "{}");
        replay_expected += replay_ref.arguments(1, "{}");
        replay_expected += replay_ref.finish();
        check(out == replay_expected);
        fails([&] { slot.finish(); });
        check(slot.ready() && !slot.active());
        check(normal_drains == normal_before + 2);
        check(cancel_drains == cancel_before);
    }
    check(normal_drains == 4);
    check(cancel_drains == 0);
}

void switch_transport_after_cancel(bool stream) {
    std::vector<int> drains;
    std::string oldOut, fresh;
    kestrel::ChatDelivery slot([&](bool cancel) {
        drains.push_back(cancel ? 1 : 0);
        return true;
    });
    auto oldSink = [&](std::string_view bytes) -> std::size_t {
        oldOut.append(bytes);
        return bytes.size();
    };
    auto sink = [&](std::string_view bytes) -> std::size_t {
        fresh.append(bytes);
        return bytes.size();
    };
    slot.start(oldSink, "id", "Nano", 1, stream);
    slot.tool("a", "read");
    slot.tool("b", "write");
    slot.argument_bytes(0, "\xE4\xB8");
    slot.argument_bytes(1, "\xE4\xB8");
    slot.cancel();
    const std::string snapshot = oldOut;
    check(oldOut.find("[DONE]") == std::string::npos);
    check(oldOut.find("\"finish_reason\":\"") == std::string::npos);
    if (!stream) check(oldOut.empty());
    check(!slot.active() && slot.ready());
    fails([&] { slot.cancel(); });
    check(drains == std::vector<int>{1});
    slot.start(sink, "id", "Nano", 1, !stream);
    const auto before = fresh.size();
    slot.token_bytes("\xE4\xB8");
    check(fresh.size() == before);
    slot.token_bytes("\xAD");
    slot.finish();
    std::string expected;
    kestrel::ChatResponse ref("id", "Nano", 1, !stream);
    expected += ref.start();
    expected += ref.text("\xE4\xB8\xAD");
    expected += ref.finish();
    check(fresh == expected);
    check(oldOut == snapshot);
    check(drains == std::vector<int>{1, 0});
    check(slot.ready() && !slot.active());
}

void reject_metadata_then_replay(bool stream) {
    int drains = 0;
    bool canceled = false;
    std::size_t writes = 0;
    std::string out;
    ChatDelivery slot([&](bool cancel) { ++drains; canceled = cancel; return true; });
    auto sink = [&](std::string_view bytes) -> std::size_t {
        out.append(bytes);
        ++writes;
        return bytes.size();
    };
    auto reject = [&](auto fn) {
        fails(fn);
        check(slot.ready() && !slot.active());
        check(writes == 0 && drains == 0);
    };
    reject([&] { slot.start({}, "id", "model", 0, stream); });
    reject([&] { slot.start(sink, "", "model", 0, stream); });
    reject([&] { slot.start(sink, "id", "", 0, stream); });
    reject([&] { slot.start(sink, "id", "model", -1, stream); });
    reject([&] { slot.start(sink, "\xE4\xB8", "model", 0, stream); });
    reject([&] { slot.start(sink, "id", "\xE4\xB8", 0, stream); });
    out.clear();
    const std::string id = "i\"d", model = "m\"odel";
    const std::string_view text = R"(say "hi" \ ok)";
    slot.start(sink, id, model, 0, stream);
    slot.text(text);
    slot.finish();
    std::string expected;
    kestrel::ChatResponse ref(id, model, 0, stream);
    expected += ref.start();
    expected += ref.text(text);
    expected += ref.finish();
    check(out == expected);
    check(slot.ready() && !slot.active());
    check(drains == 1 && !canceled);
}

void bad_tool_name_replay(bool stream) {
    int drains = 0, cancels = 0;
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
    const std::string_view tail("\xE4\xB8", 2);

    slot.start(sink, "id", "Nano", 1, stream);
    slot.tool("a", "read");
    slot.argument_bytes(0, tail);
    const auto before = out.size();
    fails([&] { slot.tool("b", std::string(tail)); });
    check(out.size() == before);
    check(out.find("[DONE]") == std::string::npos);
    check(slot.ready() && !slot.active());
    check(drains == 1 && cancels == 1);

    out.clear();
    slot.start(sink, "id", "Nano", 1, stream);
    slot.tool("b", "write");
    slot.argument_bytes(0, "{}");
    slot.finish();
    std::string expected;
    kestrel::ChatResponse ref("id", "Nano", 1, stream);
    expected += ref.start();
    expected += ref.tool("b", "write");
    expected += ref.arguments(0, "{}");
    expected += ref.finish();
    check(out == expected);
    check(drains == 2 && cancels == 1);
}

void short_write_reentry_replay(bool stream) {
    int drains = 0;
    int cancelled = 0;
    bool attempted = false;
    bool start_reentry_failed = false;
    bool cancel_reentry_failed = false;
    int drains_at_reentry = -1;
    std::string first_out;

    ChatDelivery slot([&](bool cancel) {
        ++drains;
        cancelled += cancel ? 1 : 0;
        return true;
    });

    auto short_sink = [&](std::string_view bytes) -> std::size_t {
        if (!attempted) {
            attempted = true;
            try {
                slot.start([](std::string_view) { return std::size_t{0}; },
                           "reentry", "model", 0, stream);
            } catch (...) {
                start_reentry_failed = true;
            }
            try {
                slot.cancel();
            } catch (...) {
                cancel_reentry_failed = true;
            }
            drains_at_reentry = drains;
            first_out.push_back(bytes.front());
            return 1;
        }
        return 0;
    };

    if (stream) {
        fails([&] {
            slot.start(short_sink, "id", "model", 42, true);
        });
    } else {
        slot.start(short_sink, "id", "model", 42, false);
        slot.text("ok");
        fails([&] {
            slot.finish();
        });
    }

    check(attempted);
    check(start_reentry_failed);
    check(cancel_reentry_failed);
    check(drains_at_reentry == 0);
    check(drains == 1);
    check(cancelled == 1);
    check(first_out.size() == 1);
    check(slot.ready());
    check(!slot.active());

    std::string normal_out;
    slot.start([&](std::string_view bytes) -> std::size_t {
        normal_out.append(bytes.data(), bytes.size());
        return bytes.size();
    }, "id", "model", 42, !stream);
    slot.text("ok");
    slot.finish();

    kestrel::ChatResponse expected("id", "model", 42, !stream);
    std::string expected_bytes;
    expected_bytes += expected.start();
    expected_bytes += expected.text("ok");
    expected_bytes += expected.finish();

    check(normal_out == expected_bytes);
    check(drains == 2);
    check(cancelled == 1);
    check(slot.ready());
    check(!slot.active());
}

void second_escape_replay(bool stream) {
    int drains = 0, cancels = 0;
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

    slot.start(sink, "id", "Nano", 1, stream);
    slot.tool("a", "read");
    slot.arguments(0, "{}");
    slot.tool("b", "write");
    slot.arguments(1, "{\"x\":\"abc\\");

    const auto before = out.size();
    fails([&] { slot.finish(); });
    check(out.size() == before);
    check(out.find("[DONE]") == std::string::npos);
    check(slot.ready() && !slot.active());
    check(drains == 1 && cancels == 1);

    out.clear();
    slot.start(sink, "id", "Nano", 1, stream);
    slot.tool("a", "read");
    slot.arguments(0, "{}");
    slot.tool("b", "write");
    slot.arguments(1, "{\"x\":\"ok\"}");
    slot.finish();

    std::string expected;
    kestrel::ChatResponse ref("id", "Nano", 1, stream);
    expected += ref.start();
    expected += ref.tool("a", "read");
    expected += ref.arguments(0, "{}");
    expected += ref.tool("b", "write");
    expected += ref.arguments(1, "{\"x\":\"ok\"}");
    expected += ref.finish();

    check(out == expected);
    check(drains == 2 && cancels == 1);
    check(slot.ready() && !slot.active());
}

void cross_index_isolation(bool stream) {
    int drains = 0;
    int cancels = 0;
    std::string first;
    std::string second;

    kestrel::ChatDelivery slot([&](bool cancel) {
        ++drains;
        if (cancel) ++cancels;
        return true;
    });

    auto first_sink = [&](std::string_view bytes) -> std::size_t {
        first.append(bytes);
        return bytes.size();
    };
    auto second_sink = [&](std::string_view bytes) -> std::size_t {
        second.append(bytes);
        return bytes.size();
    };

    slot.start(first_sink, "id", "Nano", 1, stream);
    slot.tool("a", "read");
    slot.arguments(0, "{\"a\":\"one\"}");
    slot.tool("b", "write");
    slot.arguments(1, "{\"b\":\"two\"}");
    slot.arguments(0, "{}");

    const std::size_t before = first.size();
    fails([&] { slot.finish(); });
    check(first.size() == before);
    check(first.find("[DONE]") == std::string::npos);
    check(drains == 1 && cancels == 1);
    check(slot.ready() && !slot.active());

    const std::string unchanged = first;
    slot.start(second_sink, "id", "Nano", 1, !stream);
    slot.tool("b", "write");
    slot.arguments(0, "{\"b\":\"fresh\"}");
    slot.tool("a", "read");
    slot.arguments(1, "{\"a\":\"distinct\"}");
    slot.finish();

    std::string expected;
    kestrel::ChatResponse ref("id", "Nano", 1, !stream);
    expected += ref.start();
    expected += ref.tool("b", "write");
    expected += ref.arguments(0, "{\"b\":\"fresh\"}");
    expected += ref.tool("a", "read");
    expected += ref.arguments(1, "{\"a\":\"distinct\"}");
    expected += ref.finish();

    check(first == unchanged);
    check(second == expected);
    check(drains == 2 && cancels == 1);
    check(slot.ready() && !slot.active());
}

void throwing_final_ack(bool stream) {
    int drains = 0;
    int cancels = 0;
    std::string out;

    auto sink = [&](std::string_view bytes) -> std::size_t {
        out.append(bytes);
        return bytes.size();
    };

    std::size_t accepted = 0;
    {
        kestrel::ChatDelivery slot([&](bool cancel) {
            ++drains;
            cancels += cancel ? 1 : 0;
            if (!cancel) throw std::runtime_error("non-cancel drain threw");
            return true;
        });

        slot.start(sink, "id", "Nano", 1, stream);
        slot.tool("call", "lookup");
        slot.argument_bytes(0, "{\"query\":\"ok\"}");
        fails([&] { slot.finish(); });

        check(!slot.active());
        check(!slot.ready());
        check(drains == 1);
        check(cancels == 0);

        kestrel::ChatResponse expected_response("id", "Nano", 1, stream);
        std::string expected;
        expected += expected_response.start();
        expected += expected_response.tool("call", "lookup");
        expected += expected_response.arguments(0, "{\"query\":\"ok\"}");
        expected += expected_response.finish();
        check(out == expected);

        accepted = out.size();
        std::string rejected_out;
        auto rejected_sink = [&](std::string_view bytes) -> std::size_t {
            rejected_out.append(bytes);
            return bytes.size();
        };
        fails([&] {
            slot.start(rejected_sink, "id", "Nano", 1, !stream);
        });
        check(rejected_out.empty());
        check(out.size() == accepted);
        check(!slot.active());
        check(!slot.ready());
        check(drains == 1);
        check(cancels == 0);
    }

    check(out.size() == accepted);
    check(drains == 1);
    check(cancels == 0);
}

void empty_text_after_tool_cancel(bool stream) {
    std::vector<int> drains;
    std::string oldOut;
    kestrel::ChatDelivery slot([&](bool cancel) {
        drains.push_back(cancel ? 1 : 0);
        return true;
    });
    auto oldSink = [&](std::string_view bytes) -> std::size_t {
        oldOut.append(bytes);
        return bytes.size();
    };
    slot.start(oldSink, "id", "Nano", 1, stream);
    slot.tool("a", "read");
    slot.argument_bytes(0, "\xE4\xB8");
    slot.cancel();
    const std::string snapshot = oldOut;
    check(oldOut.find("[DONE]") == std::string::npos);
    check(oldOut.find("\"finish_reason\":\"") == std::string::npos);
    if (!stream) check(oldOut.empty());
    check(slot.ready() && !slot.active());
    fails([&] { slot.cancel(); });

    std::string fresh;
    auto sink = [&](std::string_view bytes) -> std::size_t {
        fresh.append(bytes);
        return bytes.size();
    };
    slot.start(sink, "id", "Nano", 1, !stream);

    const auto before = fresh.size();
    slot.token_bytes("");
    check(fresh.size() == before);

    slot.text("");
    const auto afterEmpty = fresh.size();
    slot.token_bytes("\xE4\xB8");
    check(fresh.size() == afterEmpty);
    slot.token_bytes("");
    check(fresh.size() == afterEmpty);
    slot.token_bytes("\xAD");
    slot.finish();

    std::string expected;
    kestrel::ChatResponse ref("id", "Nano", 1, !stream);
    expected += ref.start();
    expected += ref.text("");
    expected += ref.text("\xE4\xB8\xAD");
    expected += ref.finish();

    check(fresh == expected);
    check(oldOut == snapshot);
    check(drains == std::vector<int>{1, 0});
    check(slot.ready() && !slot.active());
}

void invalid_tool_transport_retry(bool stream) {
    int drains = 0, cancels = 0;
    std::string out, retry;
    kestrel::ChatDelivery slot([&](bool cancel) {
        ++drains;
        if (cancel) ++cancels;
        return true;
    });
    slot.start([&](std::string_view bytes) -> std::size_t {
        out.append(bytes);
        return bytes.size();
    }, "id", "Nano", 1, stream);
    slot.tool("a", "read");
    slot.arguments(0, "{}");
    const std::string prefix = out;
    fails([&] { slot.tool("b", ""); });
    check(out == prefix);
    check(slot.ready() && !slot.active());
    check(drains == 1 && cancels == 1);

    slot.start([&](std::string_view bytes) -> std::size_t {
        retry.append(bytes);
        return bytes.size();
    }, "id", "Nano", 1, !stream);
    slot.tool("b", "write");
    slot.arguments(0, "{}");
    slot.tool("a", "read");
    slot.arguments(1, "{}");
    slot.finish();

    std::string expected;
    kestrel::ChatResponse ref("id", "Nano", 1, !stream);
    expected += ref.start();
    expected += ref.tool("b", "write");
    expected += ref.arguments(0, "{}");
    expected += ref.tool("a", "read");
    expected += ref.arguments(1, "{}");
    expected += ref.finish();
    check(retry == expected);
    check(out == prefix);
    check(slot.ready());
    check(drains == 2 && cancels == 1);
}

void interleaved_slot_cancel(bool stream) {
    std::vector<int> firstDrain, secondDrain;
    std::string firstOut, secondOut, fresh;
    kestrel::ChatDelivery first([&](bool cancel) {
        firstDrain.push_back(cancel ? 1 : 0);
        return true;
    });
    kestrel::ChatDelivery second([&](bool cancel) {
        secondDrain.push_back(cancel ? 1 : 0);
        return true;
    });
    auto firstSink = [&](std::string_view bytes) -> std::size_t {
        firstOut.append(bytes);
        return bytes.size();
    };
    auto secondSink = [&](std::string_view bytes) -> std::size_t {
        secondOut.append(bytes);
        return bytes.size();
    };
    auto freshSink = [&](std::string_view bytes) -> std::size_t {
        fresh.append(bytes);
        return bytes.size();
    };

    first.start(firstSink, "id", "Nano", 1, stream);
    second.start(secondSink, "id", "Nano", 1, !stream);
    first.tool("call", "read");
    second.tool("call", "read");
    first.argument_bytes(0, "\xE4\xB8");
    second.argument_bytes(0, "\xF0\x9F");

    const std::string oldFirst = firstOut;
    const std::string oldSecond = secondOut;

    first.cancel();
    check(!first.active() && first.ready());
    check(second.active() && !second.ready());
    check(firstDrain == std::vector<int>{1});
    check(secondDrain.empty());
    check(firstOut == oldFirst && secondOut == oldSecond);
    fails([&] { first.cancel(); });

    first.start(freshSink, "id", "Nano", 1, stream);
    first.tool("call", "read");
    first.arguments(0, "{\"ok\":true}");
    first.finish();

    check(second.active() && !second.ready());
    check(firstOut == oldFirst && secondOut == oldSecond);
    check(firstDrain == std::vector<int>{1, 0});

    std::string expected;
    kestrel::ChatResponse reference("id", "Nano", 1, stream);
    expected += reference.start();
    expected += reference.tool("call", "read");
    expected += reference.arguments(0, "{\"ok\":true}");
    expected += reference.finish();
    check(fresh == expected);

    second.cancel();
    check(firstDrain == std::vector<int>{1, 0});
    check(secondDrain == std::vector<int>{1});
    check(first.ready() && !first.active());
    check(second.ready() && !second.active());
    check(firstOut == oldFirst && secondOut == oldSecond);
    check(fresh == expected);
}

void partial_final_write(bool stream) {
    int drains = 0;
    int cancelled = 0;
    bool armed = false;
    bool allowed_one = false;
    std::string captured;

    kestrel::ChatDelivery slot([&](bool cancel) {
        ++drains;
        if (cancel) ++cancelled;
        return true;
    });

    auto sink = [&](std::string_view bytes) -> std::size_t {
        if (!armed) {
            captured.append(bytes.data(), bytes.size());
            return bytes.size();
        }
        if (!allowed_one) {
            allowed_one = true;
            captured.push_back(bytes.front());
            return 1;
        }
        return 0;
    };

    slot.start(sink, "id", "model", 42, stream);
    slot.text("ok");

    armed = true;
    fails([&] { slot.finish(); });

    kestrel::ChatResponse expected("id", "model", 42, stream);
    std::string expected_bytes;
    expected_bytes += expected.start();
    expected_bytes += expected.text("ok");
    expected_bytes += expected.finish().substr(0, 1);

    check(allowed_one);
    check(captured == expected_bytes);
    check(drains == 1);
    check(cancelled == 1);
    check(slot.ready());
    check(!slot.active());

    std::string recovered;
    slot.start([&](std::string_view bytes) -> std::size_t {
        recovered.append(bytes.data(), bytes.size());
        return bytes.size();
    }, "id", "model", 42, stream);
    slot.text("ok");
    slot.finish();

    kestrel::ChatResponse expected_full("id", "model", 42, stream);
    std::string expected_full_bytes;
    expected_full_bytes += expected_full.start();
    expected_full_bytes += expected_full.text("ok");
    expected_full_bytes += expected_full.finish();

    check(recovered == expected_full_bytes);
    check(drains == 2);
    check(cancelled == 1);
    check(slot.ready());
    check(!slot.active());
}

void failed_cancel_peer(bool stream) {
    std::vector<int> firstDrain, secondDrain;
    std::string firstOut, secondOut;

    kestrel::ChatDelivery first([&](bool cancel) {
        firstDrain.push_back(cancel ? 1 : 0);
        return false;
    });
    kestrel::ChatDelivery second([&](bool cancel) {
        secondDrain.push_back(cancel ? 1 : 0);
        return true;
    });

    auto firstSink = [&](std::string_view bytes) -> std::size_t {
        firstOut.append(bytes);
        return bytes.size();
    };
    auto secondSink = [&](std::string_view bytes) -> std::size_t {
        secondOut.append(bytes);
        return bytes.size();
    };

    first.start(firstSink, "id", "Nano", 1, stream);
    second.start(secondSink, "id", "Nano", 1, !stream);
    first.tool("call", "read");
    second.tool("call", "read");

    const std::string_view prefix = "{\"q\":\"";
    const std::string_view partial = "\xF0\x9F";

    first.argument_bytes(0, prefix);
    second.argument_bytes(0, prefix);
    first.argument_bytes(0, partial);
    second.argument_bytes(0, partial);

    const std::string firstBefore = firstOut;
    const std::string secondBefore = secondOut;

    fails([&] { first.cancel(); });
    check(!first.active() && !first.ready());
    check(firstDrain == std::vector<int>{1});
    fails([&] { first.start(firstSink, "id", "Nano", 1, stream); });
    check(!first.active() && !first.ready());

    check(second.active() && !second.ready());
    check(secondDrain.empty());
    check(firstOut == firstBefore && secondOut == secondBefore);
    check(firstDrain == std::vector<int>{1});

    second.argument_bytes(0, "\x98\x80");
    second.argument_bytes(0, "\"}");
    second.finish();

    std::string expected;
    kestrel::ChatResponse reference("id", "Nano", 1, !stream);
    expected += reference.start();
    expected += reference.tool("call", "read");
    expected += reference.arguments(0, prefix);
    expected += reference.arguments(0, "\xF0\x9F\x98\x80");
    expected += reference.arguments(0, "\"}");
    expected += reference.finish();

    check(firstOut == firstBefore);
    check(firstOut != secondOut);
    check(secondOut == expected);
    check(firstDrain == std::vector<int>{1});
    check(secondDrain == std::vector<int>{0});
    check(first.ready() == false && !first.active());
    check(second.ready() && !second.active());
}

void unfinished_both_length(bool stream) {
    std::vector<int> drains;
    std::string failedOut, retryOut;
    kestrel::ChatDelivery slot([&](bool cancel) {
        drains.push_back(cancel ? 1 : 0);
        return true;
    });

    auto failedSink = [&](std::string_view bytes) -> std::size_t {
        failedOut.append(bytes.data(), bytes.size());
        return bytes.size();
    };
    auto retrySink = [&](std::string_view bytes) -> std::size_t {
        retryOut.append(bytes.data(), bytes.size());
        return bytes.size();
    };

    slot.start(failedSink, "first", "Nano", 1, stream);
    slot.tool("first-id", "read");
    slot.tool("second-id", "write");
    slot.argument_bytes(0, "\xE4\xB8");
    slot.argument_bytes(1, "\xF0\x9F");

    const std::string beforeFailure = failedOut;
    fails([&] { slot.finish(true); });

    check(failedOut == beforeFailure);
    check(drains == std::vector<int>{1});
    check(slot.ready() && !slot.active());

    slot.start(retrySink, "first", "Nano", 1, stream);
    slot.tool("second-id", "write");
    slot.tool("first-id", "read");
    slot.argument_bytes(0, "{\"path\":\"second\"}");
    slot.argument_bytes(1, "{\"path\":\"first\"}");
    slot.finish();

    check(drains == std::vector<int>{1, 0});
    check(slot.ready() && !slot.active());

    std::string expected;
    kestrel::ChatResponse reference("first", "Nano", 1, stream);
    expected += reference.start();
    expected += reference.tool("second-id", "write");
    expected += reference.tool("first-id", "read");
    expected += reference.arguments(0, "{\"path\":\"second\"}");
    expected += reference.arguments(1, "{\"path\":\"first\"}");
    expected += reference.finish();

    check(retryOut == expected);
}

void short_argument_throw(bool stream) {
    std::string failed;
    std::string retry;
    std::string fresh;
    int armedCalls = 0;
    int cancels = 0;
    int completions = 0;
    bool armed = false;

    kestrel::ChatDelivery slot([&](bool cancel) {
        if (cancel) ++cancels;
        else ++completions;
        return true;
    });

    auto failedSink = [&](std::string_view bytes) -> std::size_t {
        if (!armed) {
            failed.append(bytes);
            return bytes.size();
        }
        ++armedCalls;
        if (armedCalls == 1) {
            failed.append(bytes.substr(0, 1));
            return 1;
        }
        throw std::runtime_error("argument slice failure");
    };
    auto retrySink = [&](std::string_view bytes) -> std::size_t {
        retry.append(bytes);
        return bytes.size();
    };
    auto freshSink = [&](std::string_view bytes) -> std::size_t {
        fresh.append(bytes);
        return bytes.size();
    };

    slot.start(failedSink, "req", "Nano", 1, true);
    slot.tool("call", "read");
    armed = true;

    const std::size_t before = failed.size();
    bool threw = false;
    try {
        slot.arguments(0, "{}");
    } catch (const std::runtime_error&) {
        threw = true;
    }

    check(threw);
    check(armedCalls == 2);
    check(failed.size() == before + 1);
    check(slot.ready() && !slot.active());
    check(cancels == 1);
    check(completions == 0);

    slot.start(retrySink, "req", "Nano", 1, stream);
    slot.tool("call", "read");
    slot.arguments(0, "{\"ok\":true}");
    slot.finish();

    check(cancels == 1);
    check(completions == 1);
    check(slot.ready() && !slot.active());

    kestrel::ChatResponse reference("req", "Nano", 1, stream);
    fresh += reference.start();
    fresh += reference.tool("call", "read");
    fresh += reference.arguments(0, "{\"ok\":true}");
    fresh += reference.finish();
    check(retry == fresh);
    check(failed.size() == before + 1);
}

void two_tool_retry(bool stream) {
    int cancels = 0;
    bool done = false;
    kestrel::ChatDelivery delivery([&](bool cancel) {
        if (cancel) ++cancels;
        else done = true;
        return true;
    });

    std::string bytes;
    bool armed = false;
    bool cut = false;
    auto sink = [&](std::string_view value) -> std::size_t {
        if (!armed) {
            bytes.append(value);
            return value.size();
        }
        if (!cut) {
            cut = true;
            bytes.append(value.substr(0, 1));
            return 1;
        }
        return 0;
    };

    delivery.start(sink, "resp", "model", 42, true);
    delivery.tool("tool-a", "read");
    delivery.tool("tool-b", "write");
    delivery.arguments(0, "{\"x\":0}");

    armed = true;
    bool failed = false;
    try {
        delivery.arguments(1, "{\"y\":1}");
    } catch (const std::exception&) {
        failed = true;
    }
    if (!failed || cancels != 1 || done || !delivery.ready())
        throw std::runtime_error("expected one cancel and ready slot");

    armed = false;
    cut = false;
    bytes.clear();

    delivery.start(sink, "resp", "model", 42, stream);
    delivery.tool("tool-b", "read");
    delivery.tool("tool-a", "write");
    delivery.arguments(0, "{\"y\":1}");
    delivery.arguments(1, "{\"x\":0}");
    delivery.finish();

    kestrel::ChatResponse fresh("resp", "model", 42, stream);
    std::string expected;
    expected += fresh.start();
    expected += fresh.tool("tool-b", "read");
    expected += fresh.tool("tool-a", "write");
    expected += fresh.arguments(0, "{\"y\":1}");
    expected += fresh.arguments(1, "{\"x\":0}");
    expected += fresh.finish();

    if (bytes != expected)
        throw std::runtime_error("retry bytes mismatch");
}

} // namespace

void interleave_short_sinks(bool stream) {
    auto require = [](bool ok) { if (!ok) throw std::runtime_error("interleave mismatch"); };
    int drainA = 0, drainB = 0;
    bool cancelA = false, cancelB = false;
    std::string outA, outB;
    kestrel::ChatDelivery a([&](bool cancel) {
        ++drainA;
        cancelA = cancel;
        return true;
    });
    kestrel::ChatDelivery b([&](bool cancel) {
        ++drainB;
        cancelB = cancel;
        return true;
    });
    bool armed = false, accepted = false;
    auto sinkA = [&](std::string_view bytes) -> std::size_t {
        if (!armed) {
            outA.push_back(bytes.front());
            return 1;
        }
        if (!accepted) {
            accepted = true;
            outA.push_back(bytes.front());
            return 1;
        }
        return 0;
    };
    auto sinkB = [&](std::string_view bytes) -> std::size_t {
        outB.push_back(bytes.front());
        return 1;
    };
    a.start(sinkA, "a", "m", 1, stream);
    b.start(sinkB, "b", "m", 1, stream);
    a.tool("call", "read");
    b.tool("call", "read");
    armed = true;
    accepted = false;
    bool argFailed = false;
    try { a.arguments(0, "{}"); } catch (...) { argFailed = true; }
    require(argFailed == stream);
    b.arguments(0, "{}");
    b.finish();
    if (!stream) {
        bool finishFailed = false;
        try { a.finish(); } catch (...) { finishFailed = true; }
        require(finishFailed);
    }
    require(drainA == 1);
    require(drainB == 1);
    require(cancelA && !cancelB);
    require(a.ready() && !a.active());
    require(b.ready() && !b.active());
    kestrel::ChatResponse ra("a", "m", 1, stream);
    std::string prefix;
    prefix += ra.start();
    prefix += ra.tool("call", "read");
    std::string arg = ra.arguments(0, "{}");
    if (stream) prefix += arg.substr(0, 1);
    std::string fin = ra.finish();
    if (!stream) prefix += fin.substr(0, 1);
    require(outA == prefix);
    kestrel::ChatResponse rb("b", "m", 1, stream);
    std::string full;
    full += rb.start();
    full += rb.tool("call", "read");
    full += rb.arguments(0, "{}");
    full += rb.finish();
    require(outB == full);
}

void final_sink_and_drain_throw(bool stream) {
    struct WriteError {};
    struct DrainError {};
    int cancels = 0;
    std::string output;
    bool throwOnFinish = false;
    {
        kestrel::ChatDelivery delivery([&](bool cancel) {
            if (!cancel) return true;
            ++cancels;
            throw DrainError{};
        });
        auto sink = [&](std::string_view bytes) -> std::size_t {
            if (throwOnFinish) throw WriteError{};
            output.append(bytes);
            return bytes.size();
        };
        delivery.start(sink, "id", "model", 1, stream);
        delivery.tool("call", "read");
        delivery.arguments(0, "{\"ok\":true}");
        const std::string beforeFinish = output;
        throwOnFinish = true;
        bool caughtWriteError = false;
        try {
            delivery.finish();
        } catch (const WriteError&) {
            caughtWriteError = true;
        }
        check(caughtWriteError);
        check(cancels == 1);
        check(!delivery.active());
        check(!delivery.ready());
        check(output == beforeFinish);
        fails([&] { delivery.start(sink, "id", "model", 1, stream); });
        check(cancels == 1);
        check(!delivery.ready());
    }
    check(cancels == 1);
}

void partial_to_complete_retry(bool stream) {
    using kestrel::ChatDelivery;
    using kestrel::ChatResponse;
    std::vector<int> drains;
    std::string out;
    ChatDelivery slot([&](bool cancel) {
        drains.push_back(cancel ? 1 : 0);
        return true;
    });
    auto sink = [&](std::string_view bytes) -> std::size_t {
        out.append(bytes);
        return bytes.size();
    };
    slot.start(sink, "req", "model", 42, stream);
    slot.tool("a", "tool_a");
    slot.tool("b", "tool_b");
    slot.argument_bytes(1, "\xE4\xB8");
    slot.arguments(0, R"({"first":true})");
    const std::string written = out;
    fails([&] { slot.arguments(1, R"({"second":true})"); });
    check(out == written);
    check(drains == std::vector<int>{1});
    check(!slot.active());
    check(slot.ready());
    out.clear();
    slot.start(sink, "req", "model", 42, !stream);
    slot.tool("a", "tool_a");
    slot.tool("b", "tool_b");
    slot.arguments(0, R"({"first":true})");
    slot.arguments(1, R"({"second":true})");
    slot.finish();
    check(drains == std::vector<int>{1, 0});
    ChatResponse ref("req", "model", 42, !stream);
    std::string expected;
    expected += ref.start();
    expected += ref.tool("a", "tool_a");
    expected += ref.tool("b", "tool_b");
    expected += ref.arguments(0, R"({"first":true})");
    expected += ref.arguments(1, R"({"second":true})");
    expected += ref.finish();
    check(out == expected);
}

void cross_index_short_sinks(bool stream) {
    int drainA = 0;
    int drainB = 0;
    bool cancelA = false;
    bool cancelB = false;
    std::string outA;
    std::string outB;

    kestrel::ChatDelivery a([&](bool cancel) {
        ++drainA;
        cancelA = cancel;
        return true;
    });
    kestrel::ChatDelivery b([&](bool cancel) {
        ++drainB;
        cancelB = cancel;
        return true;
    });

    bool failA = false;
    int acceptedA = 0;
    auto sinkA = [&](std::string_view bytes) -> std::size_t {
        if (!failA) {
            outA.push_back(bytes.front());
            return 1;
        }
        if (acceptedA < 3) {
            outA.push_back(bytes.front());
            ++acceptedA;
            return 1;
        }
        return 0;
    };
    auto sinkB = [&](std::string_view bytes) -> std::size_t {
        outB.push_back(bytes.front());
        return 1;
    };

    std::string_view payloadA0 = R"({"slot":"a","arg":0})";
    std::string_view payloadA1 = R"({"slot":"a","arg":1})";
    std::string_view payloadB0 = R"({"slot":"b","arg":0})";
    std::string_view payloadB1 = R"({"slot":"b","arg":1})";

    a.start(sinkA, "slot-a", "model", 1, stream);
    b.start(sinkB, "slot-b", "model", 2, stream);

    a.tool("call-a0", "tool-a0");
    a.tool("call-a1", "tool-a1");
    b.tool("call-b0", "tool-b0");
    b.tool("call-b1", "tool-b1");

    a.arguments(0, payloadA0);
    b.arguments(1, payloadB1);

    failA = true;
    if (stream) {
        fails([&] { a.arguments(1, payloadA1); });
    } else {
        a.arguments(1, payloadA1);
        check(a.active());
    }

    b.arguments(0, payloadB0);
    b.finish();

    if (!stream) {
        fails([&] { a.finish(); });
    }

    check(drainA == 1);
    check(drainB == 1);
    check(cancelA);
    check(!cancelB);
    check(a.ready());
    check(!a.active());
    check(b.ready());
    check(!b.active());

    kestrel::ChatResponse refA("slot-a", "model", 1, stream);
    std::string expectedA;
    expectedA += refA.start();
    expectedA += refA.tool("call-a0", "tool-a0");
    expectedA += refA.tool("call-a1", "tool-a1");
    expectedA += refA.arguments(0, payloadA0);
    std::string argA1 = refA.arguments(1, payloadA1);
    if (stream) {
        expectedA.append(argA1.data(), 3);
    } else {
        std::string finishA = refA.finish();
        expectedA.append(finishA.data(), 3);
    }
    check(outA == expectedA);

    kestrel::ChatResponse refB("slot-b", "model", 2, stream);
    std::string expectedB;
    expectedB += refB.start();
    expectedB += refB.tool("call-b0", "tool-b0");
    expectedB += refB.tool("call-b1", "tool-b1");
    expectedB += refB.arguments(1, payloadB1);
    expectedB += refB.arguments(0, payloadB0);
    expectedB += refB.finish();
    check(outB == expectedB);
}

void peer_after_drain_exception(bool stream) {
    int drainA = 0, drainB = 0;
    bool cancelA = false, cancelB = false;
    kestrel::ChatDelivery first([&](bool cancel) {
        ++drainA;
        cancelA = cancel;
        if (cancel) throw std::runtime_error("drain");
        return true;
    });
    kestrel::ChatDelivery second([&](bool cancel) {
        ++drainB;
        cancelB = cancel;
        return true;
    });
    std::string output;
    auto discard = [](std::string_view bytes) { return bytes.size(); };
    auto sink = [&](std::string_view bytes) {
        output.append(bytes);
        return bytes.size();
    };
    first.start(discard, "first", "model-a", 1, stream);
    second.start(sink, "second", "model-b", 2, stream);
    second.tool("call", "read");
    second.argument_bytes(0, "{\"text\":\"\xE4\xB8");
    fails([&] { first.cancel(); });
    check(!first.ready());
    check(!first.active());
    second.argument_bytes(0, "\x96\"}");
    second.finish();
    check(!first.active());
    fails([&] { first.start(discard, "first", "model-a", 1, stream); });
    check(drainA == 1 && cancelA);
    check(drainB == 1 && !cancelB);
    kestrel::ChatResponse expected("second", "model-b", 2, stream);
    std::string bytes;
    bytes += expected.start();
    bytes += expected.tool("call", "read");
    bytes += expected.arguments(0, "{\"text\":\"");
    bytes += expected.arguments(0, "\xE4\xB8\x96\"}");
    bytes += expected.finish();
    check(output == bytes);
}

void round_trip_argument_retry(bool stream) {
    std::vector<int> drains;
    std::string out;
    kestrel::ChatDelivery slot([&](bool cancel) {
        drains.push_back(cancel ? 1 : 0);
        return true;
    });
    auto sink = [&](std::string_view bytes) -> std::size_t {
        out.append(bytes);
        return bytes.size();
    };
    for (int attempt = 0; attempt < 3; ++attempt) {
        const bool mode = attempt == 1 ? !stream : stream;
        out.clear();
        slot.start(sink, "req", "model", 42, mode);
        slot.tool("call", "fn");
        if (attempt == 0) {
            slot.argument_bytes(0, "\xF0\x9F");
            fails([&] { slot.finish(); });
            check(!slot.active());
            check(slot.ready());
            continue;
        }
        const std::string payload = attempt == 1 ? R"({"a":1})" : R"({"b":2})";
        slot.arguments(0, payload);
        slot.finish();
        check(slot.ready());
        kestrel::ChatResponse ref("req", "model", 42, mode);
        std::string expected;
        expected += ref.start();
        expected += ref.tool("call", "fn");
        expected += ref.arguments(0, payload);
        expected += ref.finish();
        check(out == expected);
    }
    check(drains == std::vector<int>{1, 0, 0});
}

void cancel_during_peer_write(bool stream) {
    std::vector<int> first_drains, peer_drains;
    std::string peer_out; bool first_write = true;
    kestrel::ChatDelivery first([&](bool cancel) {
        first_drains.push_back(cancel ? 1 : 0);
        if (cancel) throw std::runtime_error("drain failed");
        return true;
    }), peer([&](bool cancel) { peer_drains.push_back(cancel ? 1 : 0); return true; });
    first.start([](std::string_view bytes) -> std::size_t { return bytes.size(); }, "first", "model", 42, stream);
    peer.start([&](std::string_view bytes) -> std::size_t {
        peer_out.append(bytes);
        if (first_write) {
            first_write = false;
            fails([&] { first.cancel(); });
        }
        return bytes.size();
    }, "peer", "model", 42, stream);
    peer.text("plain reply");
    peer.finish();
    kestrel::ChatResponse reply("peer", "model", 42, stream);
    std::string expected = reply.start(); expected += reply.text("plain reply"); expected += reply.finish();
    check(peer_out == expected);
    check(first_drains == std::vector<int>{1}); check(!first.ready());
    check(peer_drains == std::vector<int>{0});
}

void reverse_index_reuse(bool stream) {
    std::vector<int> drains;
    std::string out;
    kestrel::ChatDelivery slot([&](bool cancel) {
        drains.push_back(cancel ? 1 : 0);
        return true;
    });
    auto sink = [&](std::string_view bytes) -> std::size_t {
        out.append(bytes);
        return bytes.size();
    };
    slot.start(sink, "req", "model", 42, stream);
    slot.tool("id-a", "tool");
    slot.tool("id-b", "tool");
    slot.arguments(1, R"({"round":1,"index":1})");
    slot.arguments(0, R"({"round":1,"index":0})");
    slot.finish();
    kestrel::ChatResponse first("req", "model", 42, stream);
    std::string expected;
    expected += first.start();
    expected += first.tool("id-a", "tool");
    expected += first.tool("id-b", "tool");
    expected += first.arguments(1, R"({"round":1,"index":1})");
    expected += first.arguments(0, R"({"round":1,"index":0})");
    expected += first.finish();
    check(out == expected);
    check(drains == std::vector<int>{0});
    out.clear();
    slot.start(sink, "req", "model", 42, stream);
    slot.tool("id-b", "tool");
    slot.tool("id-a", "tool");
    slot.arguments(1, R"({"round":2,"index":1})");
    slot.arguments(0, R"({"round":2,"index":0})");
    slot.finish();
    kestrel::ChatResponse second("req", "model", 42, stream);
    expected.clear();
    expected += second.start();
    expected += second.tool("id-b", "tool");
    expected += second.tool("id-a", "tool");
    expected += second.arguments(1, R"({"round":2,"index":1})");
    expected += second.arguments(0, R"({"round":2,"index":0})");
    expected += second.finish();
    check(out == expected);
    check(drains == std::vector<int>{0, 0});
}

void both_slots_pending_reset(bool stream) {
    std::vector<int> drainsA;
    std::vector<int> drainsB;
    std::string outA;
    std::string outB;

    kestrel::ChatDelivery slotA([&](bool cancel) {
        drainsA.push_back(cancel ? 1 : 0);
        return true;
    });
    kestrel::ChatDelivery slotB([&](bool cancel) {
        drainsB.push_back(cancel ? 1 : 0);
        return true;
    });

    auto sinkA = [&](std::string_view bytes) -> std::size_t {
        outA.append(bytes);
        return bytes.size();
    };
    auto sinkB = [&](std::string_view bytes) -> std::size_t {
        outB.append(bytes);
        return bytes.size();
    };

    slotA.start(sinkA, "old-a", "model", 42, stream);
    slotA.tool("a1", "tool_a1");
    slotA.tool("a2", "tool_a2");
    slotB.start(sinkB, "old-b", "model", 42, stream);
    slotB.tool("b1", "tool_b1");
    slotB.tool("b2", "tool_b2");

    const std::string toolsA = outA;
    const std::string toolsB = outB;

    slotA.argument_bytes(0, "\xE4");
    slotB.argument_bytes(1, "\xE4");
    check(outA == toolsA);
    check(outB == toolsB);

    slotA.cancel();
    check(outA == toolsA);
    check(drainsA == std::vector<int>{1});
    fails([&] { slotA.finish(); });
    check(outA == toolsA);
    check(slotB.active());
    check(!slotB.ready());

    outA.clear();
    slotA.start(sinkA, "fresh-a", "model", 43, stream);
    slotA.token_bytes("fresh-A");
    check(slotA.active());

    slotB.cancel();
    check(outB == toolsB);
    check(drainsB == std::vector<int>{1});
    fails([&] { slotB.finish(); });
    check(outB == toolsB);
    check(slotA.active());

    slotA.token_bytes("-done");
    slotA.finish();
    check(drainsA == std::vector<int>{1, 0});

    outB.clear();
    slotB.start(sinkB, "fresh-b", "model", 44, stream);
    slotB.token_bytes("fresh-B");
    slotB.finish();
    check(drainsB == std::vector<int>{1, 0});

    kestrel::ChatResponse refA("fresh-a", "model", 43, stream);
    std::string expectedA;
    expectedA += refA.start();
    expectedA += refA.text("fresh-A");
    expectedA += refA.text("-done");
    expectedA += refA.finish();
    check(outA == expectedA);

    kestrel::ChatResponse refB("fresh-b", "model", 44, stream);
    std::string expectedB;
    expectedB += refB.start();
    expectedB += refB.text("fresh-B");
    expectedB += refB.finish();
    check(outB == expectedB);
}

void short_sink_transport_roundtrip(bool stream) {
    std::vector<int> drains;
    std::string out;
    std::size_t budget = static_cast<std::size_t>(-1);
    kestrel::ChatDelivery slot([&](bool cancel) {
        drains.push_back(cancel ? 1 : 0);
        return true;
    });
    auto sink = [&](std::string_view bytes) -> std::size_t {
        if (budget == 0) return 0;
        const std::size_t take =
            bytes.size() < budget ? bytes.size() : budget;
        out.append(bytes.substr(0, take));
        budget -= take;
        return take;
    };

    slot.start(sink, "req", "model", 42, stream);
    slot.tool("call-a", "alpha");
    slot.tool("call-b", "beta");
    slot.arguments(0, R"({"i":0})");

    const std::size_t before_failure = out.size();
    budget = 1;
    fails([&] {
        slot.arguments(1, R"({"j":1})");
        slot.finish();
    });

    check(out.size() == before_failure + 1);
    check(!slot.active());
    check(slot.ready());
    check(drains.size() == 1);
    check(drains[0] == 1);

    for (int attempt = 0; attempt < 2; ++attempt) {
        const bool mode = attempt == 0 ? !stream : stream;
        const std::string payload0 =
            attempt == 0 ? R"({"a":10})" : R"({"a":20})";
        const std::string payload1 =
            attempt == 0 ? R"({"b":11})" : R"({"b":21})";

        out.clear();
        budget = static_cast<std::size_t>(-1);
        slot.start(sink, "req", "model", 42, mode);
        slot.tool("call-a", "alpha");
        slot.tool("call-b", "beta");
        slot.arguments(0, payload0);
        slot.arguments(1, payload1);
        slot.finish();

        check(!slot.active());
        check(slot.ready());

        kestrel::ChatResponse expected("req", "model", 42, mode);
        std::string bytes;
        bytes += expected.start();
        bytes += expected.tool("call-a", "alpha");
        bytes += expected.tool("call-b", "beta");
        bytes += expected.arguments(0, payload0);
        bytes += expected.arguments(1, payload1);
        bytes += expected.finish();
        check(out == bytes);
    }

    check(drains.size() == 3);
    check(drains[0] == 1);
    check(drains[1] == 0);
    check(drains[2] == 0);
}

void refused_reset_peer_reuse(bool stream) {
    std::vector<int> first_drains, peer_drains;
    std::string out;
    auto peer_sink = [&](std::string_view bytes) -> std::size_t { out.append(bytes); return bytes.size(); };
    auto plain_sink = [](std::string_view bytes) -> std::size_t { return bytes.size(); };
    kestrel::ChatDelivery first([&](bool cancel) { first_drains.push_back(cancel); return false; });
    kestrel::ChatDelivery peer([&](bool cancel) { peer_drains.push_back(cancel); return true; });
    first.start(plain_sink, "req", "model", 42, stream);
    first.tool("tool", "fn");
    first.argument_bytes(0, "\xF0\x9F");
    peer.start(peer_sink, "req", "model", 42, stream);
    peer.tool("tool", "fn");
    peer.argument_bytes(0, "\xF0\x9F");
    fails([&] { first.cancel(); });
    check(!first.ready()); check(!first.active());
    fails([&] { first.start(plain_sink, "req", "model", 42, stream); });
    peer.cancel();
    check(peer.ready()); check(!peer.active());
    out.clear();
    const std::string payload = R"({"fresh":true})";
    peer.start(peer_sink, "req", "model", 42, !stream);
    peer.tool("tool", "fn");
    peer.arguments(0, payload);
    peer.finish();
    kestrel::ChatResponse expected_response("req", "model", 42, !stream);
    std::string expected;
    expected += expected_response.start();
    expected += expected_response.tool("tool", "fn");
    expected += expected_response.arguments(0, payload);
    expected += expected_response.finish();
    check(out == expected);
    check(first_drains == std::vector<int>{1});
    check(peer_drains == std::vector<int>{1, 0});
}

void swap_cancel_replay(bool stream) {
    std::vector<int> drains;
    std::string out;
    kestrel::ChatDelivery slot([&](bool cancel) { drains.push_back(cancel ? 1 : 0); return true; });
    auto sink = [&](std::string_view bytes) -> std::size_t { out.append(bytes); return bytes.size(); };
    slot.start(sink, "req", "model", 42, stream);
    slot.tool("call-a", "tool"); slot.tool("call-b", "tool");
    slot.arguments(0, R"({"a":1})"); slot.arguments(1, R"({"b":2})");
    slot.finish();
    out.clear();
    slot.start(sink, "req", "model", 42, stream);
    slot.tool("call-b", "tool"); slot.tool("call-a", "tool");
    slot.argument_bytes(1, "\xF0\x9F");
    slot.cancel();
    check(slot.ready());
    fails([&] { slot.finish(); });
    out.clear();
    slot.start(sink, "req", "model", 42, stream);
    slot.tool("call-b", "tool"); slot.tool("call-a", "tool");
    slot.arguments(1, R"({"v":"b"})"); slot.arguments(0, R"({"v":"a"})");
    slot.finish();
    kestrel::ChatResponse ref("req", "model", 42, stream);
    std::string expected = ref.start();
    expected += ref.tool("call-b", "tool"); expected += ref.tool("call-a", "tool");
    expected += ref.arguments(1, R"({"v":"b"})"); expected += ref.arguments(0, R"({"v":"a"})");
    expected += ref.finish();
    check(out == expected);
    check(drains == std::vector<int>{0, 1, 0});
}

void reuse_id_new_tool_name(bool stream) {
    std::vector<bool> drains;
    std::string out;
    kestrel::ChatDelivery slot([&](bool cancel) { drains.push_back(cancel); return true; });
    auto sink = [&](std::string_view bytes) -> std::size_t { out.append(bytes); return bytes.size(); };
    slot.start(sink, "req", "model", 42, stream);
    slot.tool("call", "old_name");
    slot.argument_bytes(0, "\xF0\x9F");
    slot.cancel();
    check(slot.ready());
    fails([&] { slot.cancel(); });
    const std::string payload = "{\"v\":\"\xE2\x82\xAC\"}";
    const std::size_t cut = payload.rfind("\xE2\x82\xAC") + 2;
    out.clear();
    slot.start(sink, "req", "model", 42, stream);
    slot.tool("call", "fresh_name");
    slot.argument_bytes(0, std::string_view(payload).substr(0, cut));
    slot.argument_bytes(0, std::string_view(payload).substr(cut));
    slot.finish();
    check(slot.ready());
    kestrel::ChatResponse reference("req", "model", 42, stream);
    std::string expected;
    expected += reference.start();
    expected += reference.tool("call", "fresh_name");
    expected += reference.arguments(0, std::string_view(payload).substr(0, cut - 2));
    expected += reference.arguments(0, std::string_view(payload).substr(cut - 2));
    expected += reference.finish();
    check(out == expected);
    check(drains == std::vector<bool>{true, false});
}

int main() {
    reuse_id_new_tool_name(false);
    reuse_id_new_tool_name(true);
    swap_cancel_replay(false);
    swap_cancel_replay(true);
    refused_reset_peer_reuse(false);
    refused_reset_peer_reuse(true);
    short_sink_transport_roundtrip(false);
    short_sink_transport_roundtrip(true);
    both_slots_pending_reset(false);
    both_slots_pending_reset(true);
    reverse_index_reuse(false);
    reverse_index_reuse(true);
    cancel_during_peer_write(false);
    cancel_during_peer_write(true);
    round_trip_argument_retry(false);
    round_trip_argument_retry(true);
    peer_after_drain_exception(false);
    peer_after_drain_exception(true);
    cross_index_short_sinks(false);
    cross_index_short_sinks(true);
    partial_to_complete_retry(false);
    partial_to_complete_retry(true);
    final_sink_and_drain_throw(false);
    final_sink_and_drain_throw(true);
    interleave_short_sinks(false);
    interleave_short_sinks(true);
    two_tool_retry(false);
    two_tool_retry(true);
    short_argument_throw(false);
    short_argument_throw(true);
    unfinished_both_length(false);
    unfinished_both_length(true);
    failed_cancel_peer(false);
    failed_cancel_peer(true);
    partial_final_write(false);
    partial_final_write(true);
    interleaved_slot_cancel(false);
    interleaved_slot_cancel(true);
    invalid_tool_transport_retry(false);
    invalid_tool_transport_retry(true);
    empty_text_after_tool_cancel(false);
    empty_text_after_tool_cancel(true);
    throwing_final_ack(false);
    throwing_final_ack(true);
    cross_index_isolation(false);
    cross_index_isolation(true);
    second_escape_replay(false);
    second_escape_replay(true);
    short_write_reentry_replay(false);
    short_write_reentry_replay(true);
    bad_tool_name_replay(false);
    bad_tool_name_replay(true);
    reject_metadata_then_replay(false);
    reject_metadata_then_replay(true);
    switch_transport_after_cancel(false);
    switch_transport_after_cancel(true);
    length_then_replay(false);
    length_then_replay(true);
    failed_sink_reset(false);
    failed_sink_reset(true);
    throwing_sink_recovery(false);
    throwing_sink_recovery(true);
    abandoned_tools(false);
    abandoned_tools(true);
    pending_indices_replay(false);
    pending_indices_replay(true);
    failed_final_drain(false);
    failed_final_drain(true);
    drain_reentry(false);
    drain_reentry(true);
    reentrant_tool_sink(false);
    reentrant_tool_sink(true);
    duplicate_call_recovery(false);
    duplicate_call_recovery(true);
    invalid_progress(false);
    invalid_progress(true);
    interleaved_length(false);
    interleaved_length(true);
    short_write_drain_failure(false);
    short_write_drain_failure(true);
    repeated_tool_id(false);
    repeated_tool_id(true);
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
