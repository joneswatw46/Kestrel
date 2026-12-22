#include "context_plan.hpp"
#include <array>
#include <iostream>

namespace {
void check(bool ok) {
    if (!ok) throw std::logic_error("context plan mismatch");
}
template<class Error> void rejects(std::string_view why, auto call) {
    try { call(); }
    catch (const Error& e) {
        if (std::string_view(e.what()).find(why) == std::string_view::npos) throw;
        return;
    }
    throw std::logic_error("missing context rejection");
}
}

int main() {
    using namespace kestrel;
    using namespace bench;
    constexpr size_t quarter = 262144, half = 524288, full = 1048576;
    // Synthetic position capabilities, never an assertion about the Nano model.
    constexpr ContextLimits limits{quarter, full, full, full, full};
    constexpr DeviceBudget shared{63283852200ULL, 0, 0, 256ULL << 20};
    std::string pattern;
    for (int i = 0; i < 32; ++i) pattern += i < 28 ? "ME" : "M-";
    pattern += "********";
    const auto plan = [&](std::span<const SlotDemand> slots, uint64_t free = UINT64_MAX) {
        return project_context(pattern, limits, slots, shared, free);
    };
    for (auto n : {quarter, half, full}) {
        const std::array slots{SlotDemand{n-33, 32, 1, 0}};
        const auto projected = plan(slots);
        const auto f = page_footprint(n);
        check(f.data == uint64_t(n) * 5216 && f.table == n / 4);
        check(projected.promised_pages == n / 16 && projected.allocated_pages == n / 16 - 2);
        const auto exact = shared.required() + 69681184 + 16452 + 24644 + f.data + f.table + n*4;
        check(plan(slots, exact).budget.required() == exact);
        rejects<std::runtime_error>("VRAM", [&]{ plan(slots, exact-1); });
        std::cout << n << " positions estimated bytes=" << exact << '\n';
        size_t next = n - 33;
        check(visit_prefill_window(n, next, 32, 1, 9, [&](PrefillChunk c) {
            check(c.position == next && c.count && c.count <= 9 && next%16 + c.count <= 16);
            next += c.count;
            return true;
        }));
        check(next == n-1);
        int emits = 0;
        auto cancel = [&](auto) { ++emits; return false; };
        rejects<std::out_of_range>("output", [&]{ visit_prefill_window(n,n-33,32,2,9,cancel); });
        check(emits == 0 && !visit_prefill_window(n,n-33,32,1,9,cancel) && emits == 1);
        rejects<std::out_of_range>("model", [&]{ ContextLimits{n,0,n,n,n}.check(n+1); });
        ContextLimits{n,0,n,n,n}.check(n);
        const auto last = projected_location(7, n-1, n);
        check(last.page == n/16-1);
        const auto last_byte = uint64_t{last.page} * 83456 + last.offsets.back() + 3;
        check(last_byte == f.data-1);
        rejects<std::out_of_range>("outside", [&]{ projected_location(7,n,n); });
    }
    check(page_footprint(full).data > UINT32_MAX);
    check(page_footprint(full-1).count == 65536 && page_footprint(full+1).count == 65537);
    rejects<std::out_of_range>("index", []{ page_footprint(uint64_t{1} << 32); });
    rejects<std::out_of_range>("prompt", []{ reserved_positions(full,1,SIZE_MAX,1); });
    rejects<std::out_of_range>("output", []{ reserved_positions(full,1,1,SIZE_MAX); });
    rejects<std::out_of_range>("committed", []{ reserved_positions(full,SIZE_MAX,1,1); });
    rejects<std::out_of_range>("length", []{ locate(7,full-1,full); });
    rejects<std::out_of_range>("position", [&]{ ContextLimits{quarter,full,half,full,full}.check(half+1); });
    rejects<std::out_of_range>("path", [&]{ ContextLimits{full,0,full,quarter,full}.check(half); });
    rejects<std::out_of_range>("service", [&]{ ContextLimits{full,0,full,full,half}.check(full); });
    rejects<std::invalid_argument>("unknown", [&]{ ContextLimits{0,full,full,full,full}.check(1); });
    rejects<std::invalid_argument>("extension", [&]{ ContextLimits{full,half,full,full,full}.check(1); });
    rejects<std::out_of_range>("Nano", [&]{ service_budget(pattern,shared.weights,half,1,0,0); });
    rejects<std::out_of_range>("logical", [&]{ pageCount(full); });
    std::array<SlotDemand, 6> six{};
    six.fill({0, 0, 0, quarter});
    const auto base = plan(six);
    check(base.promised_pages == 98304 && base.allocated_pages == 0);
    check(base.budget.required() == 72181364632ULL);
    six[0] = {0, full-1, 1, quarter};
    rejects<std::runtime_error>("VRAM", [&]{ plan(six,base.budget.required()); });
    const std::array mixed{SlotDemand{0,full-1,1,0}, SlotDemand{15,1,1,0}, SlotDemand{0,0,0,quarter}};
    check(plan(mixed).promised_pages == 65536 + 2 + 16384);
    std::vector<SlotDemand> many(4097, {0,0,0,full});
    rejects<std::out_of_range>("physical", [&]{ plan(many); });
    // Shared pool: the final addressable row is INT_MAX. A single additional
    // promised position needs a new page even if the slot is still idle.
    for (auto n : {half, full}) {
        constexpr uint64_t rows = uint64_t{1} << 31;
        many.assign(rows / n, {0,0,0,n});
        check(plan(many).promised_pages == rows / kPageTokens);
        many.push_back({0,0,0,1});
        rejects<std::out_of_range>("physical", [&]{ plan(many); });
    }
}
