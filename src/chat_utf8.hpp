// src/chat_utf8.hpp
#pragma once
#include <simdjson.h>
#include <stdexcept>
#include <string>
#include <string_view>
namespace kestrel {
class ChatUtf8 {
    std::string pending_;
    [[noreturn]] static void bad() { throw std::invalid_argument("invalid UTF-8"); }
    static void check(const std::string& s, size_t i, size_t n) {
        unsigned char b = (unsigned char)s[i];
        for (size_t k = 1; k < n && i + k < s.size(); ++k) {
            unsigned char c = (unsigned char)s[i + k];
            if (c < 0x80 || c > 0xBF)
                bad();
            if (k == 1) {
                if ((b == 0xE0 && c < 0xA0) || (b == 0xED && c >= 0xA0) ||
                    (b == 0xF0 && c < 0x90) || (b == 0xF4 && c >= 0x90))
                    bad();
            }
        }
    }

public:
    std::string push(std::string_view bytes) {
        pending_.append(bytes);
        std::string out;
        size_t i = 0;
        while (i < pending_.size()) {
            unsigned char b = (unsigned char)pending_[i];
            if (b <= 0x7F) {
                out.push_back((char)b);
                ++i;
                continue;
            }
            if (b <= 0xBF)
                bad();
            size_t n;
            if (b >= 0xC2 && b <= 0xDF)
                n = 2;
            else if (b >= 0xE0 && b <= 0xEF)
                n = 3;
            else if (b >= 0xF0 && b <= 0xF4)
                n = 4;
            else
                bad();
            check(pending_, i, n);
            if (pending_.size() - i < n)
                break;
            out.append(pending_, i, n);
            i += n;
        }
        pending_.erase(0, i);
        if (!simdjson::validate_utf8(out.data(), out.size()))
            bad();
        return out;
    }
    void finish() {
        if (!pending_.empty())
            bad();
    }
    void cancel() noexcept { pending_.clear(); }
};
} // namespace kestrel
