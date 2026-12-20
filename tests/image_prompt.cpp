#include "image_prompt.hpp"
#ifdef KESTREL_PNG
#include "png_prompt.hpp"
#endif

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
    corrupt([](auto& p) { p.images[0].patches.pop_back(); });
    corrupt([](auto& p) { ++p.images[0].patches[0].row; });
    corrupt([](auto& p) { ++p.images[0].patches[0].column; });
    corrupt([](auto& p) { p.images[0].patches[2].token = p.images[0].positions[0]; });
    corrupt([](auto& p) { std::swap(p.images[0].patches, p.images[1].patches); });
    corrupt([](auto& p) { std::swap(p.images[0], p.images[1]); });
    corrupt([](auto& p) { p.images.pop_back(); });
    std::swap(chunks[0], chunks[1]);  // Same dimensions and markers, different source bytes.
    reject<std::invalid_argument>([&] { validate_image_prompt(prompt, chunks); });
}

#ifdef KESTREL_PNG
ImagePrompt from_png(const std::filesystem::path& root, const std::vector<Content>& chunks,
                     ImageLimits limits, bool check_failures) {
    std::vector<Bytes> buffers;
    std::vector<PngContent> compressed;
    std::size_t encoded = 0;
    for (const auto& part : chunks) {
        if (const auto* text = std::get_if<std::string_view>(&part)) {
            compressed.emplace_back(*text);
            continue;
        }
        std::size_t n;
        if (!(std::cin >> n) || std::cin.get() != '\n') throw std::runtime_error("missing PNG");
        auto& file = buffers.emplace_back(n);
        if (!std::cin.read(reinterpret_cast<char*>(file.data()), n))
            throw std::runtime_error("short PNG");
        encoded += n;
        compressed.emplace_back(kestrel::PngBytes(file));
    }
    if (check_failures) {
        reject<std::length_error>([&] { encode_png_prompt(root, compressed, limits, encoded - 1); });
        for (auto field : {&ImageLimits::images, &ImageLimits::source_bytes,
                           &ImageLimits::chw_bytes, &ImageLimits::tokens}) {
            auto short_by_one = limits;
            --(short_by_one.*field);
            reject<std::length_error>([&] { encode_png_prompt(root, compressed, short_by_one, encoded); });
        }
        buffers[1].back() ^= 1;
        reject<std::invalid_argument>([&] { encode_png_prompt(root, compressed, limits, encoded); });
        buffers[1].back() ^= 1;
    }
    return encode_png_prompt(root, compressed, limits, encoded);
}
#endif
} // namespace

int main(int argc, char** argv) {
#ifdef KESTREL_PNG
    const bool png = argc > 1 && std::string_view(argv[1]) == "--png";
    if (png) {
        ++argv;
        --argc;
    }
#endif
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
        const int w = part == "@C" ? 28 : part == "@M" ? 1540 :
                      part == "@S" || part == "@N" ? 1 : part == "@W" ? 3080 :
                      part == "@R" ? 123 : part == "@V" ? 57 : 29;
        const int h = part == "@C" ? 29 : part == "@M" ? 1540 :
                      part == "@S" ? 1 : part == "@N" ? 1309 : part == "@V" ? 123 :
                      part == "@W" || part == "@R" ? 57 : 28;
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
    const bool probe = argc == 5 && std::string_view(argv[3]) == "@A" && std::string_view(argv[4]) == "@B";
    bench::ImagePrompt prompt;
#ifdef KESTREL_PNG
    if (png) {
        prompt = from_png(argv[1], chunks, limits, probe);
    } else
#endif
    {
        if (probe) failures(argv[1], chunks, limits);
        prompt = bench::encode_image_prompt(argv[1], chunks, limits);
    }
    for (auto id : prompt.tokens) std::cout << id << ' ';
    std::cout << '\n';
    for (const auto& entry : prompt.images) {
        std::cout << entry.source << ' ' << entry.begin << ' ' << entry.sha256;
        for (auto position : entry.positions) std::cout << ' ' << position;
        std::cout << '\n';
        for (const auto& patch : entry.patches)
            std::cout << patch.row << ' ' << patch.column << ' ' << patch.token << ' ';
        std::cout << '\n';
        const auto& chw = entry.pixels.chw;
        std::cout.write(reinterpret_cast<const char*>(chw.data()), chw.size() * sizeof(float));
    }
    return std::cout ? 0 : 1;
}
