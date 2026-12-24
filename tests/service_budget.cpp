#include "service_budget.hpp"
#include <iostream>

namespace {
void check(bool ok) {
    if (!ok) throw std::logic_error("incorrect service budget");
}
template<class E> void rejects(auto call) {
    try { call(); } catch (const E&) { return; }
    throw std::logic_error("expected rejection");
}

void check_budget_error_priority(std::string_view pattern) {
    constexpr uint64_t weights = 63283852200ULL;
    constexpr uint64_t reserve = 268435456ULL;
    const auto single_total =
        bench::service_budget(pattern, weights, 33, 1ULL, 0ULL, reserve).device.required();
    const uint64_t slots = (1ULL << 31) / 48ULL;
    const uint64_t expected =
        weights + reserve + slots * (single_total - weights - reserve);
    check(bench::service_budget(pattern, weights, 33, slots, 0ULL, reserve).device.required() == expected);
    rejects<std::out_of_range>([&] {
        bench::service_budget(pattern, weights, 33, slots + 1ULL, 0ULL, reserve);
    });
    rejects<std::overflow_error>([&] {
        bench::service_budget(pattern, weights, 33, slots + 1ULL, UINT64_MAX, reserve);
    });
    check(bench::service_budget(pattern, weights, 33, slots, 0ULL, reserve).device.required() == expected);
}

void check_projected_service(std::string_view pattern) {
    constexpr uint64_t slots = 6;
    const uint64_t weights = 63283852200ULL;
    const uint64_t extra = 8192;
    const uint64_t reserve_bytes = 256ULL << 20;

    for (uint64_t context : {uint64_t{524288}, uint64_t{1048576}}) {
        const uint64_t data_per_slot = (context / 16) * 83456ULL;
        const uint64_t table_per_slot = 4ULL * (context / 16);
        const uint64_t per_slot =
            69681184ULL + 16452ULL + 24644ULL + 4ULL * context +
            data_per_slot + table_per_slot;

        const uint64_t expected_pages = slots * data_per_slot;
        const uint64_t expected_tables = slots * table_per_slot;
        const uint64_t expected_total =
            weights + extra + reserve_bytes + slots * per_slot;

        const auto projected = bench::project_service_budget(
            pattern, weights, context, slots, extra, reserve_bytes);

        check(projected.pages == expected_pages);
        check(projected.tables == expected_tables);
        check(projected.delta == slots * 32ULL * 247296ULL * 8ULL);
        check(projected.per_slot == per_slot);
        check(projected.device.required() == expected_total);

        projected.device.check_resident_capacity(expected_total);
        rejects<std::runtime_error>([&] {
            projected.device.check_resident_capacity(expected_total - 1);
        });

        rejects<std::out_of_range>([&] {
            bench::service_budget(
                pattern, weights, context, slots, extra, reserve_bytes);
        });
    }
}
}

int main() {
    std::string pattern;
    for (int i = 0; i < 32; ++i) pattern += i < 28 ? "ME" : "M-";
    pattern += "********";
    check_projected_service(pattern);
    check_budget_error_priority(pattern);
    constexpr std::uint64_t weights = 63283852200ULL, reserve = 256ULL << 20;
    const auto project = [&](std::size_t context, std::uint64_t n, std::uint64_t extra = 0) {
        return bench::service_budget(pattern, weights, context, n, extra, reserve);
    };
    for (auto n : {1u, 2u, 4u, 6u}) {
        auto b = project(262144, n, 8192);
        check(b.pages == 1367343104ULL * n && b.tables == 65536ULL * n);
        check(b.delta == 63307776ULL * n);
        check(b.per_slot == 69681184ULL + 16452 + 24644 + 1048576 + 1367343104 + 65536);
        auto bytes = weights + reserve + 8192 + n * b.per_slot;
        check(b.device.required() == bytes);
        b.device.check_resident_capacity(bytes);
        rejects<std::runtime_error>([&]{ b.device.check_resident_capacity(bytes-1); });
        b.device.check_resident_reserve(reserve);
        rejects<std::runtime_error>([&]{ b.device.check_resident_reserve(reserve-1); });
    }
    check(project(16, 2).pages == 2 * 83456);
    check(project(17, 2).pages == 4 * 83456);
    // Each slot rounds up independently, including the partial second page.
    // Match the shared-pool ceiling used for mixed context lengths.
    constexpr uint64_t pool_pages = (uint64_t{1} << 31) / 16;
    for (auto length : {17u, 262144u, 524288u, 1048576u}) {
        const auto slots = pool_pages / ((length + 15) / 16);
        auto uniform = [&](uint64_t n) {
            return bench::project_service_budget(pattern, weights, length, n, 0, reserve);
        };
        check(uniform(slots).pages == pool_pages * 83456);
        rejects<std::out_of_range>([&]{ uniform(slots + 1); });
        if (length <= 262144) {
            check(project(length, slots).pages == pool_pages * 83456);
            rejects<std::out_of_range>([&]{ project(length, slots + 1); });
        }
    }
    check(project(1024, 6).tables == 6 * 256 && project(1025, 6).tables == 6 * 512);
    check(project(2049, 1).per_slot - project(2048, 1).per_slot == 83456 + 256 + 2049 * 4);
    rejects<std::out_of_range>([&]{ project(0, 1); });
    rejects<std::out_of_range>([&]{ project(262145, 1); });
    rejects<std::invalid_argument>([&]{ project(1, 0); });
    rejects<std::invalid_argument>([&]{ bench::service_budget("M*", weights, 1, 1, 0, reserve); });
    auto reordered = pattern;
    std::swap(reordered[0], reordered[1]);
    rejects<std::invalid_argument>([&]{ bench::service_budget(reordered, weights, 1, 1, 0, reserve); });
    rejects<std::overflow_error>([&]{ project(1, UINT64_MAX); });
    rejects<std::overflow_error>([&]{ project(1, 1, UINT64_MAX - project(1, 1).per_slot); });
    std::map<std::string, kestrel::Tensor> tensors;
    auto& scale = tensors["layers.12.experts.0.w1.weight_scale"];
    scale.dtype = "U8";
    scale.shape = {4096, 24};
    bench::check_expert_tiles(tensors);
    scale.shape[1] = 25;
    rejects<std::invalid_argument>([&]{ bench::check_expert_tiles(tensors); });
    scale.shape = {UINT64_MAX, 24};
    rejects<std::invalid_argument>([&]{ bench::check_expert_tiles(tensors); });
    std::cout << "six-slot estimate bytes=" << project(262144, 6).device.required() << '\n';
}
