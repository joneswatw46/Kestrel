#include "image_pixels.hpp"
#include "vision_patch.hpp"

#include <algorithm>
#include <iostream>

int main(int argc, char** argv) try {
    using device::check;
    if (argc != 2) throw std::invalid_argument("usage: kestrel-patch-test CHECKPOINT");
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, 0));
    if (prop.major != 12 || prop.minor != 0) throw std::runtime_error("requires SM120");
    kestrel::Checkpoint cp(argv[1]);
    const auto& filter = cp.at("vision_encoder.patch_conv.weight");
    if (filter.dtype != "BF16" || filter.shape != std::vector<std::uint64_t>{2048, 3, 14, 14})
        throw std::runtime_error("unexpected patch convolution");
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
            vision::patch_conv(views, reinterpret_cast<float*>(input.ptr), w, h,
                               reinterpret_cast<float*>(output.ptr), nullptr);
            std::vector<float> features((w / 14) * (h / 14) * 2048);
            check(cudaMemcpy(features.data(), output.ptr, features.size() * sizeof(float),
                             cudaMemcpyDeviceToHost));
            std::cout.write(reinterpret_cast<const char*>(features.data()),
                            features.size() * sizeof(float));
        }
    });
    std::cout.flush();
    return std::cout ? 0 : 3;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
