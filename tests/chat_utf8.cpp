// tests/chat_utf8.cpp
#include "chat_utf8.hpp"
#include <iostream>
#include <string>
#include <string_view>
using namespace std;
using namespace kestrel;
template <class F> static bool throws(F&& f) {
    try {
        f();
    } catch (const invalid_argument&) {
        return true;
    } catch (...) {
        return false;
    }
    return false;
}
int main() {
    int fail = 0;
    auto chk = [&](bool ok, const char* name) {
        if (!ok) {
            cout << "FAIL " << name << "\n";
            ++fail;
        }
    };
    string zh = "\xE4\xB8\xAD", emoji = "\xF0\x9F\x98\x80";
    {
        ChatUtf8 c;
        string got;
        for (unsigned char b : zh) {
            char x = (char)b;
            got += c.push(string_view(&x, 1));
        }
        chk(got == zh, "zh-byte");
        c.finish();
    }
    {
        ChatUtf8 c;
        string got;
        for (unsigned char b : emoji) {
            char x = (char)b;
            got += c.push(string_view(&x, 1));
        }
        chk(got == emoji, "emoji-byte");
        c.finish();
    }
    {
        ChatUtf8 c;
        string s = "A" + zh + emoji + "Z", got;
        for (size_t i = 0; i < s.size();) {
            size_t n = s.size() - i < 3 ? s.size() - i : 3;
            got += c.push(string_view(s.data() + i, n));
            i += n;
        }
        chk(got == s, "mixed");
        c.finish();
    }
    {
        ChatUtf8 c;
        string p = c.push("\xF0\x9F\x98");
        chk(p.empty(), "trunc");
        chk(throws([&] { c.finish(); }), "finish");
    }
    {
        ChatUtf8 c;
        c.push("\xE4\xB8");
        c.cancel();
        string r = c.push("ok");
        chk(r == "ok", "cancel");
        c.finish();
    }
    auto bad = [&](string_view s) {
        ChatUtf8 c;
        return throws([&] { c.push(s); });
    };
    chk(bad("\x80"), "start");
    chk(bad("\xF5"), "lead");
    chk(bad("\xC0"), "overlong");
    chk(bad("\xE0\x80"), "overlong-part");
    chk(bad("\xED\xA0"), "surrogate-part");
    chk(bad("\xF4\x90"), "max-part");
    chk(bad("\xE2\x28"), "cont-part");
    {
        unsigned cp_count = 0;
        ChatUtf8 chat;

        for (unsigned cp = 0; cp <= 0x10FFFFu; ++cp) {
            if (cp >= 0xD800u && cp <= 0xDFFFu) continue;
            ++cp_count;

            char buf[4];
            int len;

            if (cp <= 0x7Fu) {
                buf[0] = static_cast<char>(cp);
                len = 1;
            } else if (cp <= 0x7FFu) {
                buf[0] = static_cast<char>(0xC0u | (cp >> 6));
                buf[1] = static_cast<char>(0x80u | (cp & 0x3Fu));
                len = 2;
            } else if (cp <= 0xFFFFu) {
                buf[0] = static_cast<char>(0xE0u | (cp >> 12));
                buf[1] = static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu));
                buf[2] = static_cast<char>(0x80u | (cp & 0x3Fu));
                len = 3;
            } else {
                buf[0] = static_cast<char>(0xF0u | (cp >> 18));
                buf[1] = static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu));
                buf[2] = static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu));
                buf[3] = static_cast<char>(0x80u | (cp & 0x3Fu));
                len = 4;
            }

            string_view raw(buf, static_cast<size_t>(len));

            if (len == 1) {
                chat.cancel();
                string out = chat.push(raw);
                chk(string_view(out) == raw, "single-byte push did not restore codepoint");
                try {
                    chat.finish();
                } catch (const invalid_argument&) {
                    chk(false, "single-byte finish rejected complete codepoint");
                }
            } else {
                for (int cut = 1; cut < len; ++cut) {
                    chat.cancel();

                    string first = chat.push(raw.substr(0u, static_cast<size_t>(cut)));
                    chk(first.empty(), "split prefix produced output");

                    string second = chat.push(raw.substr(static_cast<size_t>(cut)));
                    chk(string_view(second) == raw, "split suffix did not restore codepoint");

                    try {
                        chat.finish();
                    } catch (const invalid_argument&) {
                        chk(false, "split finish rejected complete codepoint");
                    }
                }
            }
        }

        chk(cp_count == 1112064u, "unexpected tested codepoint count");
    }
    cout << (fail ? "FAIL " : "PASS ") << fail << "\n";
    return fail ? 1 : 0;
}
