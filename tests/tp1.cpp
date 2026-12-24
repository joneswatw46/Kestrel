#include "tp1.hpp"
#include "fp8_scales.hpp"
#include "kv_capacity.hpp"
#include "vision_budget.hpp"

#include <array>
#include <stdexcept>
#include <string_view>

namespace {
void check(bool ok) {
    if (!ok) throw std::runtime_error("TP1 contract violation");
}

template<class Error, class F>
void rejects(F run, std::string_view message = {}) {
    try {
        run();
    } catch (const Error& error) {
        if (!message.empty()) check(message == error.what());
        return;
    }
    throw std::runtime_error("unexpected acceptance");
}
} // namespace

int main() {
    {
        std::array<std::uint8_t, 12> good{};
        const float vals[] = {1.0f, 0.5f, 0.25f};
        std::memcpy(good.data(), vals, sizeof(vals));
        check(bench::valid_fp8_scales(good));
        std::array<std::uint8_t, 4> bad{};
        for (float v : {0.0f, -1.0f, 3.0f,
                        std::numeric_limits<float>::quiet_NaN(),
                        std::numeric_limits<float>::infinity()}) {
            std::memcpy(bad.data(), &v, sizeof(v));
            check(!bench::valid_fp8_scales(bad));
        }
        check(!bench::valid_fp8_scales(std::span<const std::uint8_t>(good).first(3)));
        check(!bench::valid_fp8_scales(std::span<const std::uint8_t>{}));
    }
    kestrel::Tp1 single;
    rejects<std::invalid_argument>([] { kestrel::Tp1{1, 1}; });
    rejects<std::invalid_argument>([] { kestrel::Tp1{-1, 1}; });
    rejects<std::invalid_argument>([] { kestrel::Tp1{0, 0}; });
    rejects<std::invalid_argument>([] { kestrel::Tp1{0, 2}; });
    std::array<int, 3> values{9, -5, 12};
    for (auto n : {0, 1, 3}) {
        auto part = std::span<int>(values).first(n);
        auto sum = single.all_reduce_sum(part);
        auto gathered = single.all_gather(std::span<const int>(part));
        check(sum.data() == part.data() && sum.size() == part.size());
        check(gathered.data() == part.data() && gathered.size() == part.size());
    }
    check(values == std::array<int, 3>{9, -5, 12});
    using Budget = kestrel::DeviceBudget;
    constexpr auto limit = std::numeric_limits<std::uint64_t>::max();
    check(Budget{63'283'851'710, 5, 7, 11}.required() == 63'283'851'733);
    check(Budget{limit - 3, 1, 1, 1}.required() == limit);
    rejects<std::overflow_error>([] { Budget{limit, 1, 0, 0}.required(); });
    rejects<std::overflow_error>([] { Budget{1, 0, limit, 0}.required(); });
    rejects<std::overflow_error>([] { Budget{limit - 2, 1, 1, 1}.required(); });

    // Two images of 4 and 16 patches share scratch but retain all five rows.
    const bench::VisionBudget vision(5, 16);
    check(vision.projection == 61'440 && vision.pixels == 37'632);
    check(vision.features == 131'072 && vision.planes == 786'432);
    constexpr auto peak = 3'340'763'136ULL + 1'878'470'656ULL + 1'016'576;
    check(vision.peak().required() == peak);
    vision.check(peak);
    rejects<std::length_error>([&] { vision.check(peak - 1); }, "insufficient vision budget");
    rejects<std::overflow_error>([] { bench::VisionBudget{limit, 4}; });
    rejects<std::overflow_error>([] { bench::VisionBudget{1, limit}; });
    rejects<std::overflow_error>([] { bench::VisionBudget{limit / 12288, 4}.peak(); });

    // Pinned Nano prefix, compared with the recorded workspace in startup-lora.md.
    kestrel::PrefixWorkspace prefix{247'296, 256, 35'424, 0};
    check(prefix.required<float>(3, 1, 1) == 3'111'296);
    check(prefix.required<float>(2, 0, 1) == 3'111'296);
    check(prefix.required<float>(4, 1, 1) == 3'111'296 + 247'296 * 4);
    check(prefix.required<float>(3, 2, 3) == 3'111'296 + 5 * 2 * 256 * 4);
    check(prefix.required<double>(32, 8, 2048) == 130'700'032);
    // All 28 text MoEs stay allocated. Each has 141,312 bytes of doubles
    // and one Routing<double> with ten int IDs and ten weights.
    const auto session = prefix.required<double>(32, 8, 2048);
    constexpr std::uint64_t aligned = 63'300'000'000, reserve = 256ULL << 20;
    // The six-token prompt in resident.py uses six KV rows for one prediction.
    // Four predictions feed back three IDs. A replay after reset reuses the rows.
    bench::KvCapacity kv(2048);
    auto prompt_workspace = [&] {
        const auto bytes = prefix.required<double>(32, 8, kv.rows());
        return kestrel::resident_budget<double>(aligned, bytes, 28, 120, reserve).workspace;
    };
    kv.include(6, 1);
    check(prompt_workspace() == 69'845'024);
    kv.include(6, 4);
    check(prompt_workspace() == 69'943'328);
    kv.include(6, 4);
    check(prompt_workspace() == 69'943'328);

    const auto resident = kestrel::resident_budget<double>(aligned, session, 28, 120, reserve);
    check(resident.weights == aligned && resident.adapter == 0 && resident.reserve == reserve);
    check(resident.workspace == 136'757'280);
    check(resident.required() == aligned + 136'757'280 + reserve);
    const auto required = resident.required();
    rejects<std::runtime_error>([&] { resident.check_resident_capacity(required - 1); },
                                "insufficient VRAM for resident layout");
    resident.check_resident_capacity(required);
    rejects<std::runtime_error>([&] { resident.check_resident_reserve(reserve - 1); },
                                "insufficient VRAM to preserve resident reservation");
    resident.check_resident_reserve(reserve);
    rejects<std::overflow_error>([] {
        Budget{limit - 2, 1, 1, 1}.check_resident_capacity(limit);
    }, "VRAM budget overflow");
    check(kestrel::resident_budget<float>(0, 0, 1, 80, 0).required() ==
          1'048'576 + 70'656 + 80);
    check(kestrel::resident_budget<double>(limit - 2'097'152, 0, 0, 0, 0).required() == limit);
    rejects<std::overflow_error>([] {
        kestrel::resident_budget<double>(0, 0, 1, limit, 0);
    });
    rejects<std::overflow_error>([] {
        kestrel::resident_budget<double>(0, 0, limit / 141'432 + 1, 120, 0);
    });
    rejects<std::overflow_error>([] {
        kestrel::resident_budget<double>(0, limit, 1, 120, 0);
    });
    rejects<std::overflow_error>([] {
        kestrel::resident_budget<double>(limit - 2'097'152, 0, 0, 0, 1).required();
    });
    prefix.probe_values = 4 * 16'896;
    check(prefix.required<float>(3, 1, 1) == 3'111'296 + 270'336);
    check(prefix.required<double>(32, 8, 2048) == 130'700'032 + 270'336);
    check(kestrel::resident_budget<double>(aligned, prefix.required<double>(32, 8, 2048),
          28, 120, reserve).required() == resident.required() + 270'336);
    rejects<std::overflow_error>([&] { prefix.required<float>(limit, 1, 1); });
    rejects<std::overflow_error>([&] { prefix.required<float>(3, 1, limit); });
    // The individual buffers fit, but the sum does not.
    prefix.other_values = limit / sizeof(float);
    rejects<std::overflow_error>([&] { prefix.required<float>(3, 1, 1); });
}
