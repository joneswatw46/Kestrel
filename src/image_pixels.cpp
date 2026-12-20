#include "image_pixels.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace kestrel {
namespace {
struct Filter {
    int index[4];
    float weight[4];
};

std::vector<Filter> filters(int source, int target, bool narrow) {
    std::vector<Filter> axis(target);
    constexpr float a = -0.75f;
    for (int i = 0; i < target; ++i) {
        double center = (i + 0.5) * source / target - 0.5;
        if (narrow) center = static_cast<float>(center);
        const int base = static_cast<int>(std::floor(center));
        Filter& f = axis[i];
        float sum = 0;
        for (int k = 0; k < 4; ++k) {
            const int pos = base - 1 + k;
            // Replicate the border, but evaluate distances before clamping.
            f.index[k] = std::clamp(pos, 0, source - 1);
            if (k == 3) {
                f.weight[k] = 1 - sum;
                break;
            }
            const float t = static_cast<float>(std::abs(center - pos));
            f.weight[k] = t <= 1 ? ((a + 2) * t - (a + 3)) * t * t + 1
                                 : ((a * t - 5 * a) * t + 8 * a) * t - 4 * a;
            sum += f.weight[k];
        }
    }
    return axis;
}

int over_white(int color, int alpha) {
    return (color * alpha + 255 * (255 - alpha) + 127) / 255;
}
} // namespace

ImagePixels nano_image_pixels(int width, int height, int channels,
                              std::span<const std::uint8_t> pixels) {
    if (channels != 3 && channels != 4) throw std::invalid_argument("expected RGB or RGBA");
    ImagePixels image{nano_image_layout(width, height), {}};
    if (std::uint64_t(width) * height * channels != pixels.size())
        throw std::invalid_argument("invalid packed image length");

    // With the pinned processor's default IPP settings a source dimension
    // smaller than the cubic footprint changes coordinate precision on BOTH axes.
    const bool narrow = std::min(width, height) < 4;
    const int w = image.layout.width, h = image.layout.height;
    const auto xs = filters(width, w, narrow), ys = filters(height, h, narrow);
    constexpr float mean[] = {0.48145466f, 0.4578275f, 0.40821073f};
    constexpr float deviation[] = {0.26862954f, 0.26130258f, 0.27577711f};
    image.chw.resize(3 * h * w);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            float rgb[3]{};
            for (int j = 0; j < 4; ++j) {
                float row[3]{};
                const auto start = std::size_t(ys[y].index[j]) * width;
                for (int i = 0; i < 4; ++i) {
                    const auto offset = (start + xs[x].index[i]) * channels;
                    const auto* p = pixels.data() + offset;
                    for (int c = 0; c < 3; ++c) {
                        const int value = channels == 4 ? over_white(p[c], p[3]) : p[c];
                        row[c] += xs[x].weight[i] * value;
                    }
                }
                for (int c = 0; c < 3; ++c) rgb[c] += ys[y].weight[j] * row[c];
            }
            // Preserve fractional values and cubic overshoot through normalization.
            for (int c = 0; c < 3; ++c)
                image.chw[(c * h + y) * w + x] = (rgb[c] / 255.f - mean[c]) / deviation[c];
        }
    }
    return image;
}
} // namespace kestrel
