#include "image_prompt.hpp"

#include <iostream>
#include <stdexcept>

namespace {
using namespace bench;
using Bytes = std::vector<std::uint8_t>;

template<class E, class F> void reject(F check) {
    try {
        check();
    } catch (const E&) {
        return;
    }
    throw std::runtime_error("expected rejection");
}

void failures(const std::filesystem::path& root, std::vector<Content> chunks, ImageLimits limits) {
    for (auto field : {&ImageLimits::images, &ImageLimits::source_bytes,
                       &ImageLimits::chw_bytes, &ImageLimits::tokens}) {
        auto short_by_one = limits;
        --(short_by_one.*field);
        reject<std::length_error>([&] { encode_image_prompt(root, chunks, short_by_one); });
    }
    auto bad = chunks;
    std::get<DecodedImage>(bad[1]).channels = 4;
    reject<std::invalid_argument>([&] { encode_image_prompt(root, bad, limits); });
    auto prompt = encode_image_prompt(root, chunks, limits);
    auto corrupt = [&](auto change) {
        auto copy = prompt;
        change(copy);
        reject<std::invalid_argument>([&] { validate_image_prompt(copy, chunks); });
    };
    corrupt([](auto& p) { p.tokens[p.images[0].begin + 2] = 12; });
    corrupt([](auto& p) { p.tokens[p.images[1].begin] = 1000; });
    corrupt([](auto& p) { p.tokens.push_back(10); });
    corrupt([](auto& p) { p.tokens.resize(p.images[1].begin + 1); });
    corrupt([](auto& p) { ++p.images[0].begin; });
    corrupt([](auto& p) { p.images[1].positions.pop_back(); });
    corrupt([](auto& p) { p.images[0].positions.push_back(0); });
    corrupt([](auto& p) { ++p.images[1].positions[0]; });
    corrupt([](auto& p) { p.images[0].pixels.chw.pop_back(); });
    corrupt([](auto& p) { std::swap(p.images[0], p.images[1]); });
    corrupt([](auto& p) { p.images.pop_back(); });
    std::swap(chunks[0], chunks[1]);  // Same dimensions and markers, different source bytes.
    reject<std::invalid_argument>([&] { validate_image_prompt(prompt, chunks); });
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 4) return 2;
    std::vector<bench::Content> chunks;
    std::vector<Bytes> buffers;
    bench::ImageLimits limits{0, 0, 0, std::stoull(argv[2])};
    for (int i = 3; i < argc; ++i) {
        std::string_view part = argv[i];
        if (!part.starts_with('@')) {
            chunks.emplace_back(part);
            continue;
        }
        const int w = part == "@C" ? 28 : part == "@M" ? 1540 : 29;
        const int h = part == "@C" ? 29 : part == "@M" ? 1540 : 28;
        const int c = part == "@D" ? 4 : 3;
        auto& bytes = buffers.emplace_back(w * h * c);
        for (std::size_t j = 0; j < bytes.size(); ++j)
            bytes[j] = static_cast<std::uint8_t>(j * 37 + part.at(1));
        chunks.emplace_back(bench::DecodedImage{w, h, c, bytes});
        auto layout = kestrel::nano_image_layout(w, h);
        ++limits.images;
        limits.source_bytes += bytes.size();
        limits.chw_bytes += 3 * layout.width * layout.height * sizeof(float);
    }
    if (argc == 5 && std::string_view(argv[3]) == "@A" && std::string_view(argv[4]) == "@B")
        failures(argv[1], chunks, limits);
    auto prompt = bench::encode_image_prompt(argv[1], chunks, limits);
    for (auto id : prompt.tokens) std::cout << id << ' ';
    std::cout << '\n';
    for (const auto& entry : prompt.images) {
        std::cout << entry.source << ' ' << entry.begin << ' ' << entry.sha256;
        for (auto position : entry.positions) std::cout << ' ' << position;
        std::cout << '\n';
        const auto& chw = entry.pixels.chw;
        std::cout.write(reinterpret_cast<const char*>(chw.data()), chw.size() * sizeof(float));
    }
    return std::cout ? 0 : 1;
}
