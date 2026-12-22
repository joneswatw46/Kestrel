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

namespace {
void check_prefix_capacity(std::string_view pattern) {
    using namespace bench;
    using namespace kestrel;

    const ContextLimits limits{262144,1048576,1048576,1048576,1048576};
    const DeviceBudget shared{63283852200ULL,4096,0,268435456ULL};
    const std::array<SlotDemand,3> slots{
        SlotDemand{15,1,1,0},
        SlotDemand{0,0,0,524288},
        SlotDemand{1048576,0,1,0}
    };
    auto required = [&](size_t n, uint64_t free_bytes) {
        return project_context(pattern, limits, std::span{slots}.first(n), shared, free_bytes)
            .budget.required();
    };

    const uint64_t exact = required(2, UINT64_MAX);
    check(required(1, exact - 1) < exact - 1);
    check(required(2, exact) == exact);
    rejects<std::runtime_error>("VRAM", [&] { required(3, exact - 1); });
    rejects<std::out_of_range>("model", [&] { required(3, exact); });
    check(required(2, exact) == exact);
}

void check_mixed_budget(std::string_view pattern)
{
    using namespace bench;
    using namespace kestrel;

    ContextLimits limits{262144,1048576,1048576,1048576,1048576};

    std::array<SlotDemand, 3> base{
        SlotDemand{15,1,1,0},
        SlotDemand{0,0,0,524288},
        SlotDemand{1048543,32,1,262144}
    };

    constexpr uint64_t expected_total = 71972377248ULL;
    constexpr uint64_t expected_weights = 63283852200ULL;
    constexpr uint64_t expected_adapter = 4096ULL;
    constexpr uint64_t expected_workspace = 8420085496ULL;
    constexpr uint64_t expected_reserve = 268435456ULL;
    constexpr uint64_t expected_allocated_pages = 65535ULL;
    constexpr uint64_t expected_promised_pages = 98306ULL;

    for (int i = 0; i < 3; ++i) {
        std::array<SlotDemand, 3> slots{};
        for (int j = 0; j < 3; ++j) {
            slots[j] = base[(i + j) % 3];
        }

        DeviceBudget shared_short{
            63283852200ULL, 4096ULL, 8192ULL, 256ULL << 20
        };
        rejects<std::runtime_error>("VRAM", [&] {
            (void)project_context(
                pattern, limits, slots, shared_short, expected_total - 1);
        });

        DeviceBudget shared_exact{
            63283852200ULL, 4096ULL, 8192ULL, 256ULL << 20
        };
        auto result = project_context(
            pattern, limits, slots, shared_exact, expected_total);

        check(result.budget.weights == expected_weights);
        check(result.budget.adapter == expected_adapter);
        check(result.budget.workspace == expected_workspace);
        check(result.budget.reserve == expected_reserve);
        check(result.budget.required() == expected_total);
        check(result.allocated_pages == expected_allocated_pages);
        check(result.promised_pages == expected_promised_pages);
    }
}

void check_idle_guarantee(std::string_view pattern) {
    constexpr kestrel::DeviceBudget shared{63283852200ULL, 0, 0, 256ULL << 20};

    for (size_t n : {size_t{524288}, size_t{1048576}}) {
        bench::SlotDemand slots[]{{1, 1, 1, 0}, {0, 0, 0, n}};

        auto project = [&](const bench::ContextLimits& limits) {
            return bench::project_context(pattern, limits, slots, shared, UINT64_MAX);
        };

        rejects<std::out_of_range>("model context", [&] {
            (void)project(bench::ContextLimits{n - 1, 0, n, n, n});
        });
        rejects<std::out_of_range>("position encoding", [&] {
            (void)project(bench::ContextLimits{n, 0, n - 1, n, n});
        });
        rejects<std::out_of_range>("execution path", [&] {
            (void)project(bench::ContextLimits{n, 0, n, n - 1, n});
        });
        rejects<std::out_of_range>("service context", [&] {
            (void)project(bench::ContextLimits{n, 0, n, n, n - 1});
        });

        const auto result = project(bench::ContextLimits{n, 0, n, n, n});
        check(result.promised_pages == n / 16 + 1);
        check(result.allocated_pages == 1);
    }
}

void check_fragmented_pool(std::string_view pattern) {
    const bench::ContextLimits limits{262144, 1048576, 1048576, 1048576, 1048576};
    const kestrel::DeviceBudget shared{63283852200ULL, 0, 0, 256ULL << 20};

    std::vector<bench::SlotDemand> slots;
    slots.reserve(2049);
    for (int i = 0; i < 2047; ++i) {
        slots.push_back({0, 0, 0, 1048576});
    }
    slots.push_back({524271, 0, 2, 0});
    slots.push_back({524271, 0, 2, 0});

    const auto initial =
        bench::project_context(pattern, limits, slots, shared, UINT64_MAX);
    check(initial.allocated_pages == 65534ULL);
    check(initial.promised_pages == 134217728ULL);

    slots.back().generation += 16;
    rejects<std::out_of_range>("physical", [&] {
        bench::project_context(pattern, limits, slots, shared, UINT64_MAX);
    });

    slots.back().generation -= 16;
    const auto retried =
        bench::project_context(pattern, limits, slots, shared, UINT64_MAX);
    check(retried.allocated_pages == 65534ULL);
    check(retried.promised_pages == 134217728ULL);
}

void check_large_offsets() {
    constexpr std::uint64_t literal_layers = 8;
    constexpr std::uint64_t literal_tokens_per_page = 16;
    constexpr std::uint64_t literal_page_bytes = 83456;
    constexpr std::uint64_t literal_len = 1048576;
    constexpr std::uint64_t boundary = 4294967296ULL;
    constexpr std::array<std::uint64_t, 6> literal_vec_bytes{
        256ULL, 256ULL, 128ULL, 4ULL, 4ULL, 4ULL};
    constexpr std::array<std::uint64_t, 6> literal_part_offsets{
        0ULL, 32768ULL, 65536ULL, 81920ULL, 82432ULL, 82944ULL};

    const std::uint64_t straddling_page = boundary / literal_page_bytes;
    check(straddling_page * literal_page_bytes < boundary);
    check(boundary < (straddling_page + 1ULL) * literal_page_bytes);

    const std::array<std::uint64_t, 3> pages{
        straddling_page - 1ULL, straddling_page, straddling_page + 1ULL};

    bool saw_below_boundary = false;
    bool saw_above_boundary = false;
    bool saw_last_byte_before_boundary = false;
    bool saw_boundary_byte = false;

    for (const std::uint64_t expected_page : pages) {
        const std::uint64_t page_base = expected_page * literal_page_bytes;
        const std::uint64_t page_end = page_base + literal_page_bytes;

        for (std::uint64_t layer = 0; layer < literal_layers; ++layer) {
            for (std::uint64_t local = 0;
                 local < literal_tokens_per_page; ++local) {
                const std::uint64_t token =
                    expected_page * literal_tokens_per_page + local;
                const std::uint64_t slot =
                    layer * literal_tokens_per_page + local;

                const kestrel::Placement placement =
                    kestrel::projected_location(
                        static_cast<std::size_t>(layer),
                        static_cast<std::size_t>(token),
                        static_cast<std::size_t>(literal_len));

                check(static_cast<std::uint64_t>(placement.page) ==
                      expected_page);

                for (std::size_t part = 0; part < literal_vec_bytes.size();
                     ++part) {
                    const std::uint64_t expected_start =
                        literal_part_offsets[part] +
                        slot * literal_vec_bytes[part];
                    const std::uint64_t actual_start =
                        static_cast<std::uint64_t>(placement.offsets[part]);
                    const std::uint64_t expected_end =
                        expected_start + literal_vec_bytes[part];
                    const std::uint64_t absolute_start =
                        page_base + expected_start;
                    const std::uint64_t absolute_end =
                        page_base + expected_end;

                    check(actual_start == expected_start);
                    check(expected_end <= literal_page_bytes);
                    check(actual_start + literal_vec_bytes[part] <=
                          literal_page_bytes);
                    check(absolute_start >= page_base);
                    check(absolute_end <= page_end);

                    if (absolute_end <= boundary) saw_below_boundary = true;
                    if (absolute_start > boundary) saw_above_boundary = true;
                    if (absolute_end == boundary)
                        saw_last_byte_before_boundary = true;
                    if (absolute_start == boundary) saw_boundary_byte = true;
                }
            }
        }
    }

    check(saw_below_boundary);
    check(saw_above_boundary);
    check(saw_last_byte_before_boundary);
    check(saw_boundary_byte);
}

void check_prefill_resume() {
    constexpr size_t prompt = 32;
    constexpr size_t output = 1;
    constexpr size_t chunkLimit = 9;
    const std::array<size_t, 5> expectedCounts{1, 9, 7, 9, 6};
    const std::array<size_t, 2> limits{524288, 1048576};

    for (const size_t limit : limits) {
        const size_t start = limit - 33;

        std::vector<size_t> expectedPositions;
        expectedPositions.reserve(expectedCounts.size());
        size_t end = start;
        for (const size_t count : expectedCounts) {
            expectedPositions.push_back(end);
            end += count;
        }

        check(end == limit - output);
        check(end + output == limit);

        for (size_t reject = 1; reject < expectedCounts.size(); ++reject) {
            size_t calls = 0;
            const bool interrupted = kestrel::visit_prefill_window(
                limit, start, prompt, output, chunkLimit,
                [&](const kestrel::PrefillChunk& chunk) -> bool {
                    const size_t index = calls++;
                    if (index >= expectedCounts.size()) {
                        check(false);
                        return false;
                    }
                    check(index < expectedPositions.size());
                    check(chunk.position == expectedPositions[index]);
                    check(chunk.count == expectedCounts[index]);
                    return index != reject;
                });

            check(!interrupted);
            check(calls == reject + 1);

            size_t committedCount = 0;
            for (size_t index = 0; index < reject; ++index) {
                committedCount += expectedCounts[index];
            }

            const size_t retryPosition = start + committedCount;
            const size_t remainingPrompt = prompt - committedCount;
            check(retryPosition == expectedPositions[reject]);
            check(retryPosition + remainingPrompt + output == limit);

            size_t retryCalls = 0;
            const bool retryOk = kestrel::visit_prefill_window(
                limit, retryPosition, remainingPrompt, output, chunkLimit,
                [&](const kestrel::PrefillChunk& chunk) -> bool {
                    const size_t index = reject + retryCalls++;
                    if (index >= expectedCounts.size()) {
                        check(false);
                        return false;
                    }
                    check(index < expectedPositions.size());
                    check(chunk.position == expectedPositions[index]);
                    check(chunk.count == expectedCounts[index]);
                    return true;
                });

            check(retryOk);
            check(retryCalls == expectedCounts.size() - reject);
        }
    }
}
}

int main() {
    check_large_offsets();
    check_prefill_resume();
    using namespace kestrel;
    using namespace bench;
    constexpr size_t quarter = 262144, half = 524288, full = 1048576;
    // Synthetic position capabilities, never an assertion about the Nano model.
    constexpr ContextLimits limits{quarter, full, full, full, full};
    constexpr DeviceBudget shared{63283852200ULL, 0, 0, 256ULL << 20};
    std::string pattern;
    for (int i = 0; i < 32; ++i) pattern += i < 28 ? "ME" : "M-";
    pattern += "********";
    check_fragmented_pool(pattern);
    check_prefix_capacity(pattern);
    check_mixed_budget(pattern);
    check_idle_guarantee(pattern);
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
        // A later invalid slot must not obscure the first capacity failure.
        const std::array with_tail{slots[0], SlotDemand{full, 0, 1, 0}};
        rejects<std::runtime_error>("VRAM", [&]{ plan(with_tail, exact-1); });
        rejects<std::out_of_range>("model", [&]{ plan(with_tail, exact); });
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
        many.push_back({full,0,1,0});
        rejects<std::out_of_range>("physical", [&]{ plan(many); });
    }
}
