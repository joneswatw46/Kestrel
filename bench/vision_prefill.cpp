#include "vision_prefill.hpp"
#include "png_prompt.hpp"
#include "vision_budget.hpp"
#include "vision_patch.hpp"

#include <algorithm>
#include <fstream>
#include <stdexcept>
#include <utility>

namespace bench {
std::vector<ImagePrompt> image_requests(const std::filesystem::path& root,
                                        std::span<char*> parts, std::size_t token_limit, bool history) {
    // Bound the entire command, including prompts on both sides of a reset.
    constexpr std::size_t mib = 1U << 20;
    ImageLimits remaining{8, 64 * mib, 64 * mib, token_limit};
    std::size_t encoded = 32 * mib;
    std::vector<ImagePrompt> prompts;
    std::vector<kestrel::Bytes> files;
    std::vector<PngContent> chunks;
    auto finish = [&] {
        auto& prompt = prompts.emplace_back(encode_png_prompt(root, chunks, remaining, 32 * mib));
        for (const auto& image : prompt.images) {
            --remaining.images;
            remaining.source_bytes -= std::size_t(image.width) * image.height * image.channels;
            remaining.chw_bytes -= image.pixels.chw.size() * sizeof(float);
        }
        chunks.clear();
        files.clear();
    };
    for (std::string_view arg : parts) {
        if (arg == "reset") {
            finish();
        } else if (arg.starts_with("text:")) {
            chunks.emplace_back(arg.substr(5));
        } else if (history && arg.starts_with("reply:")) {
            chunks.emplace_back(AssistantReply{arg.substr(6)});
        } else if (arg.starts_with("png:")) {
            if (files.size() >= remaining.images) throw std::length_error("image count exceeded");
            std::filesystem::path path(arg.substr(4));
            const auto size = std::filesystem::file_size(path);
            if (!size || size > encoded) throw std::length_error("invalid PNG file size");
            auto& file = files.emplace_back(size);
            std::ifstream input(path, std::ios::binary);
            if (!input.read(reinterpret_cast<char*>(file.data()), size) || input.peek() != EOF)
                throw std::runtime_error("cannot read complete PNG");
            encoded -= size;
            chunks.emplace_back(kestrel::PngBytes(file));
        } else {
            throw std::invalid_argument(history ? "expected text:TEXT, png:PATH, reply:TEXT or reset"
                                                : "expected text:TEXT, png:PATH or reset");
        }
    }
    finish();
    return prompts;
}

ImageRows::ImageRows(const kestrel::Checkpoint& cp, const ImagePrompt& prompt,
                     std::uint64_t resident_reserve, vision::Weights::Lookup resident)
    : by_position(prompt.tokens.size(), nullptr) {
    using device::check;
    constexpr auto row_bytes = VisionBudget::row_bytes;
    std::size_t largest = 0, rows = 0;
    for (const auto& image : prompt.images) {
        const auto& layout = image.pixels.layout;
        const auto patches = std::size_t(layout.width / 14) * (layout.height / 14);
        if (image.positions.size() * 4 != patches || image.pixels.chw.size() != patches * 588)
            throw std::invalid_argument("invalid image projection size");
        largest = std::max(largest, patches);
        rows += image.positions.size();
    }
    if (!rows || rows != std::size_t(std::count(prompt.tokens.begin(), prompt.tokens.end(), 10)))
        throw std::invalid_argument("invalid image placeholder count");
    const VisionBudget budget(rows, largest, resident_reserve);
    std::size_t available, total;
    check(cudaMemGetInfo(&available, &total));
    budget.check(available, bool(resident));
    storage = std::make_unique<device::Buffer>(budget.projection);
    std::size_t next = 0;
    for (const auto& image : prompt.images) {
        for (auto pos : image.positions) {
            if (pos >= by_position.size() || prompt.tokens[pos] != 10 || by_position[pos])
                throw std::invalid_argument("invalid image placeholder");
            by_position[pos] = reinterpret_cast<float*>(storage->ptr + next++ * row_bytes);
        }
    }

    // Reserve workspace before the loader checks its protected free budget.
    device::Buffer pixels(budget.pixels);
    device::Buffer features(budget.features);
    device::Buffer planes(budget.planes);
    vision::Weights weights(cp, {budget.weight_ceiling, budget.reserve}, {}, std::move(resident));
    weights.use(nullptr, [&](const auto& views) {
        auto* dst = storage->ptr;
        for (const auto& image : prompt.images) {
            const auto& input = image.pixels;
            const int w = input.layout.width, h = input.layout.height;
            auto* x = reinterpret_cast<float*>(features.ptr);
            auto* work = reinterpret_cast<float*>(planes.ptr);
            check(cudaMemcpy(pixels.ptr, input.chw.data(), input.chw.size() * sizeof(float),
                             cudaMemcpyHostToDevice));
            vision::patch_conv(views, reinterpret_cast<float*>(pixels.ptr), w, h, x, nullptr,
                               vision::PatchPrecision::bf16);
            vision::patch_pre_norm(views, x, (w / 14) * (h / 14), nullptr);
            for (int i = 0; i < vision::encoder_depth; ++i)
                vision::encoder_layer(views, i, x, h / 14, w / 14, work, nullptr);
            auto result = vision::project(views, x, h / 14, w / 14, work, nullptr);
            const auto bytes = image.positions.size() * row_bytes;
            check(cudaMemcpyAsync(dst, result.output, bytes, cudaMemcpyDeviceToDevice, nullptr));
            dst += bytes;
        }
    });
}
} // namespace bench
