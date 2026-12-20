#include "image_pixels.hpp"

#include <iostream>
#include <limits>
#include <stdexcept>

int main() {
    // Every invocation exercises rejection followed by a valid request in-process.
    const std::uint8_t rgb[] = {1, 2, 3};
    auto rejected = [&](int w, int h, int channels) {
        try {
            kestrel::nano_image_pixels(w, h, channels, rgb);
            return false;
        } catch (const std::invalid_argument&) {
            return true;
        }
    };
    constexpr auto max = std::numeric_limits<int>::max();
    if (!rejected(0, 1, 3) || !rejected(1, -1, 3) || !rejected(3, 1, 1) ||
        !rejected(1, 1, 4) || !rejected(max, max, 4)) return 1;

    int width, height, channels;
    std::size_t length;
    if (!(std::cin >> width >> height >> channels >> length) || std::cin.get() != '\n' ||
        length > 64 * 1024 * 1024) return 2;  // Test protocol only.
    std::vector<std::uint8_t> bytes(length);
    if (!std::cin.read(reinterpret_cast<char*>(bytes.data()), length)) return 2;
    try {
        auto image = kestrel::nano_image_pixels(width, height, channels, bytes);
        const auto& layout = image.layout;
        std::cout << layout.width << ' ' << layout.height;
        for (int token : layout.tokens) std::cout << ' ' << token;
        std::cout << '\n';
        std::cout.write(reinterpret_cast<const char*>(image.chw.data()),
                        image.chw.size() * sizeof(float));
        return std::cout ? 0 : 3;
    } catch (const std::invalid_argument&) {
        return 4;
    }
}
