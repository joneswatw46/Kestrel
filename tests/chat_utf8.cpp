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
    cout << (fail ? "FAIL " : "PASS ") << fail << "\n";
    return fail ? 1 : 0;
}
