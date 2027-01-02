#include "exl3_dense_case.hpp"
#include "basalt/kernels/exl3_prompt.hpp"
#include <array>
#include <stdexcept>
#include <string>

namespace pc = basalt::kernels::exl3_core;
struct Nano : DenseNano {
    int ex_gu_type = 166, ex_d_type = 166;
    bool exl3_v8 = false;
};

static void require(bool ok, int line) {
    if (!ok) throw std::runtime_error("prefill dispatch line " + std::to_string(line));
}
#define CHECK(x) require((x), __LINE__)

int main() {
    Nano g;
    for (int sm : {89, 120, 121})
        for (int sms : {64, 65, 128})
            for (bool native : {false, true})
                for (bool uniform : {false, true})
                    CHECK(pc::prompt_enabled(sm, sms, native, uniform, g, nullptr, nullptr) ==
                          (sm == 120 && sms > 64 && native && uniform));
    for (auto strategy : {"pipeline", "strided", "fused", "fused2", "unknown", "tile", "gemm"})
        CHECK(!pc::prompt_enabled(120, 65, true, true, g, strategy, nullptr));
    for (auto grouped : {"0", "1", "on"})
        CHECK(!pc::prompt_enabled(120, 65, true, true, g, nullptr, grouped));
    auto eligible = [&] { return pc::prompt_enabled(120, 65, true, true, g, "", ""); };
    g.exl3_v8 = true;
    CHECK(!eligible());
    g = {};
    g.ex_d_type = 168;
    CHECK(!eligible());
    g = {};
    g.n_embd--;
    CHECK(!eligible());
    g = {};
    g.clamp = INFINITY;
    CHECK(!eligible());
    const char* modes[] = {nullptr, "short", "pipeline", "both", "unknown"};
    for (int i = 0; i < 5; ++i)
        for (int r : {-1, 0, 1, 256, 257, 321, 511, 512, 8192})
            CHECK(pc::prompt_rows(pc::parse(modes[i]), r) ==
                  (r > 0 && (i == 3 || (i == 1 && r <= 256) || (i == 2 && r > 256))));

    alignas(16) char w[32]{};
    auto* bank = reinterpret_cast<void*>(uintptr_t(0x10000000));
    CHECK(pc::separate(w, 16, w + 16, 16));
    CHECK(!pc::separate(w + 15, 16, w, 16));
    for (int count : {1, 3, 4}) {
        const int k = count == 1 ? 6144 : 3072;
        int widths[] = {3072, 9216, 4608, 1536};
        if (count == 3) widths[0] = 4096, widths[1] = widths[2] = 256;
        basalt::kernels::Exl3DenseSlice s[4]{};
        int out = 0;
        for (int j = 0; j < count; ++j) {
            s[j] = {w, w, w, 174, widths[j]};
            out += widths[j];
        }
        const size_t need = size_t(k) * out * 2;
        const size_t largest = size_t(k) * (count == 4 ? 9216 : widths[0]) * 2;
        // Retain the full historical GDP layout checks even though the
        // product must decline it, including when the bank has ample room.
        auto ok = [&] {
            const bool fits = pc::prompt_layout(k, out, count, s, bank, need, largest);
            CHECK(pc::prompt_projection(k, out, count, s, bank, need, largest) == (fits && count != 4));
            return fits;
        };
        CHECK(pc::prompt_projection(k, out, count, s, bank, 256u << 20, 54u << 20) == (count != 4));
        CHECK(!pc::prompt_layout(k, out, count, s, bank, need - 1, largest));
        CHECK(!pc::prompt_layout(k, out, count, s, bank, need, largest - 1));
        CHECK(!pc::prompt_layout(k, out, count, s, w, need, largest));
        CHECK(!pc::prompt_layout(k, out, count, s, w + 1, need, largest));
        CHECK(!pc::prompt_layout(k, out + 1, count, s, bank, need, largest));
        CHECK(ok());
        CHECK(!pc::prompt_projection(k, out, count, s, bank, need - 1, largest));
        CHECK(!pc::prompt_projection(k, out, count, s, bank, need, largest - 1));
        CHECK(!pc::prompt_projection(k, out, count, s, w, need, largest));
        CHECK(!pc::prompt_projection(k, out, count, s, w + 1, need, largest));
        CHECK(!pc::prompt_projection(k, out + 1, count, s, bank, need, largest));
        auto& last = s[count - 1];
        last.type = count == 1 ? 39 : 170;
        CHECK(!ok());
        last.type = 174;
        last.n_out -= 128;
        CHECK(!ok());
        last.n_out += 128;
        last.svh = nullptr;
        CHECK(!ok());
        last.svh = w;
        last.trellis = w + 2;
        CHECK(!ok());
    }
}
