#include "../bench/l4_rank.cuh"
#include <cstdio>

int main() {
    struct Key { unsigned char codes[128]; float scale; };
    std::vector<Key> rows(256);
    float q[516] = {};
    q[0] = 1; q[128] = -1; q[512] = 1; q[513] = -1;
    for (int i = 0; i < 256; ++i) {
        rows[i].codes[0] = i;
        rows[i].scale = .125f;
    }
    l4::Buffer buffer;
    auto scores = buffer.scores(rows, q, nullptr);
    for (int i = 0; i < 256; ++i) {
        if ((i & 127) == 127) {
            if (std::isfinite(scores[i])) return 1;
            continue;
        }
        int e = (i >> 3) & 15;
        double v = e ? (1 + (i & 7) / 8.) * std::exp2(e - 7) : (i & 7) / 512.;
        if (scores[i] != (i >= 128 ? -v : v) * .125 / std::sqrt(512.)) return 2;
    }
    rows[0].scale = 0;
    rows[1].codes[127] = 127;
    auto bad = buffer.scores(rows, q, nullptr);
    if (std::isfinite(bad[0]) || std::isfinite(bad[1])) return 3;
    std::puts("PASS L4 CUDA independent E4M3 codes=256 injected=2");
}
