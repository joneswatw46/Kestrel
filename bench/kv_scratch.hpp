#pragma once

#include <cstdint>

namespace device {
// Same layout for host admission and SM120. Keep staging separate so a bad
// head cannot publish partial context. Reuse only after stream completion.
struct ShortKvScratch {
    float context[4096];
    int valid[16];
};

struct SelectedKvScratch {
    ShortKvScratch attention;
    std::uint32_t rows[2048];
    int valid;
};
} // namespace device
