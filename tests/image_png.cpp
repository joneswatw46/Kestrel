#include "image_png.hpp"

#include <iostream>
#include <stdexcept>
#include <string>

// A stream of synthetic batches allows rejection and recovery in one process.
int main() {
    using namespace kestrel;
    std::size_t count;
    PngLimits limits{};
    while (std::cin >> count >> limits.images >> limits.encoded_bytes
                    >> limits.decoded_bytes >> limits.chw_bytes) {
        std::vector<std::vector<std::uint8_t>> backing(count);
        std::vector<PngBytes> files;
        for (auto& buffer : backing) {
            std::size_t length;
            if (!(std::cin >> length) || std::cin.get() != '\n') return 2;
            buffer.resize(length);
            if (!std::cin.read(reinterpret_cast<char*>(buffer.data()), length)) return 2;
            files.emplace_back(buffer);
        }
        try {
            const auto images = decode_png_batch(files, limits);
            std::cout << images.size() << '\n';
            for (const auto& image : images) {
                std::cout << image.width << ' ' << image.height << ' ' << image.channels << '\n';
                std::cout.write(reinterpret_cast<const char*>(image.pixels.data()), image.pixels.size());
            }
        } catch (const std::invalid_argument&) {
            std::cout << "invalid\n";
        } catch (const std::length_error&) {
            std::cout << "limit\n";
        }
    }
    return std::cin.eof() && std::cout ? 0 : 1;
}
