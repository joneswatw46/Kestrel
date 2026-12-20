#include "image_layout.hpp"

#include <iostream>
#include <stdexcept>

int main() {
    int width, height;
    while (std::cin >> width >> height) {
        try {
            auto layout = kestrel::nano_image_layout(width, height);
            std::cout << layout.width << ' ' << layout.height;
            for (int token : layout.tokens) std::cout << ' ' << token;
            std::cout << '\n';
        } catch (const std::invalid_argument&) {
            std::cout << "invalid\n";
        }
    }
    return std::cin.eof() ? 0 : 1;
}
