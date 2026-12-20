#include "image_pixels.hpp"
#include "vision_patch.hpp"

#include <algorithm>
#include <iostream>
#include <string_view>

int main(int argc, char** argv) try {
    using device::check;
    const bool pre = argc == 3 && std::string_view(argv[1]) == "--pre";
    if (argc != 2 && !pre)
        throw std::invalid_argument("usage: kestrel-patch-test [--pre] CHECKPOINT");
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, 0));
    if (prop.major != 12 || prop.minor != 0) throw std::runtime_error("requires SM120");
    kestrel::Checkpoint cp(argv[pre ? 2 : 1]);
    const auto& filter = cp.at("vision_encoder.patch_conv.weight");
    if (filter.dtype != "BF16" || filter.shape != std::vector<std::uint64_t>{2048, 3, 14, 14})
        throw std::runtime_error("unexpected patch convolution");
    if (pre && cp.at("vision_encoder.ln_pre.weight").shape != std::vector<std::uint64_t>{2048})
        throw std::runtime_error("unexpected pre-norm scale");
    int count;
    if (!(std::cin >> count) || count < 1 || count > 8) return 2;
    std::vector<kestrel::ImagePixels> batch;
    std::size_t capacity = 0;
    for (int i = 0; i < count; ++i) {
        int w, h;
        if (!(std::cin >> w >> h) || std::cin.get() != '\n' ||
            w < 1 || h < 1 || w > 1540 || h > 1540) return 2;
        kestrel::Bytes rgb(w * h * 3);
        if (!std::cin.read(reinterpret_cast<char*>(rgb.data()), rgb.size())) return 2;
        batch.push_back(kestrel::nano_image_pixels(w, h, 3, rgb));
        capacity = std::max(capacity, batch.back().chw.size());
    }
    if (std::cin.peek() != EOF) return 2;

    // Reuse the same device workspace across different shapes and orderings.
    device::Buffer input(capacity * sizeof(float));
    device::Buffer output(capacity / (3 * 14 * 14) * 2048 * sizeof(float));
    vision::Weights weights(cp, {3'340'763'136ULL, 1'878'470'656ULL});
    weights.use(nullptr, [&](const auto& views) {
        for (const auto& image : batch) {
            const int w = image.layout.width, h = image.layout.height;
            check(cudaMemcpy(input.ptr, image.chw.data(), image.chw.size() * sizeof(float),
                             cudaMemcpyHostToDevice));
            auto* values = reinterpret_cast<float*>(output.ptr);
            const int patches = (w / 14) * (h / 14);
            std::vector<float> features(patches * 2048);
            auto trace = [&] {
                check(cudaMemcpy(features.data(), output.ptr, features.size() * sizeof(float),
                                 cudaMemcpyDeviceToHost));
                std::cout.write(reinterpret_cast<const char*>(features.data()),
                                features.size() * sizeof(float));
            };
            vision::patch_conv(views, reinterpret_cast<float*>(input.ptr), w, h, values, nullptr,
                               pre ? vision::PatchPrecision::bf16 : vision::PatchPrecision::reference);
            trace();
            if (pre) {
                vision::patch_pre_norm(views, values, patches, nullptr);
                trace();
            }
        }
    });
    std::cout.flush();
    return std::cout ? 0 : 3;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
