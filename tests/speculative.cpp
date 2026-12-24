#include "speculative.hpp"
#include "draft_controller.hpp"
#include "draft_replay.hpp"

#include <algorithm>
#include <array>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

namespace {
using kestrel::decode_round;
using Ids = std::vector<int>;

void check(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

// A stateful KV-only stand-in. No draft head, recurrent state or Nano IDs.
// The next prediction depends on the entire cache, including its position.
struct KV {
    Ids keys{4, 8};
    Ids values{7, 3};
    bool operator==(const KV&) const = default;
    int next() const {
        int id = 1;
        for (std::size_t i = 0; i < keys.size(); ++i)
            id = (id * 7 + keys[i] + values[i]) % 31;
        return id;
    }
    void append(int id) {
        keys.push_back(id);
        values.push_back((id + static_cast<int>(values.size())) % 31);
    }
};

struct Target {
    KV cache;
    int batches = 0, steps = 0;
    bool sampling = false, malformed = false, fail_commit = false;
    int vocab_size() const { return 31; }
    bool can_verify_greedy() const { return !sampling; }
    int ordinary() {
        ++steps;
        const int id = sampling ? (cache.next() + 1) % 31 : cache.next();
        cache.append(id);
        return id;
    }
    struct Trial {
        Target& owner;
        KV branch;
        Ids scores;
        const Ids& predictions() const { return scores; }
        void commit(std::size_t keep, std::optional<int> extra) {
            branch.keys.resize(owner.cache.keys.size() + keep);
            branch.values.resize(owner.cache.values.size() + keep);
            if (extra) branch.append(*extra);
            if (owner.fail_commit) throw std::runtime_error("cancelled");
            owner.cache = std::move(branch);
        }
    };
    Trial stage(std::span<const int> tokens) {
        ++batches;
        Trial trial{*this, cache, {cache.next()}};
        for (int token : tokens) {
            trial.branch.append(token);
            trial.scores.push_back(trial.branch.next());
        }
        if (malformed) trial.scores.pop_back();
        return trial;
    }
};

Ids sequential(Target& model, std::size_t n) {
    Ids result;
    while (result.size() < n) result.push_back(model.ordinary());
    return result;
}

void controller() {
    using namespace std::chrono_literals;
    kestrel::CpuController cpu;
    check(!cpu.suggest(4), "need ordinary baseline");
    cpu.observe({0, 0, 1, 100ns});
    check(cpu.suggest(4) == 1, "initial probe");
    cpu.observe({1, 1, 2, 90ns});
    check(cpu.suggest(4) == 2 && cpu.suggest(1) == 1, "grow within cap");
    cpu.observe({2, 2, 3, 150ns});
    check(cpu.suggest(8) == 3, "grow again");
    cpu.observe({3, 2, 3, 180ns});
    check(cpu.suggest(8) == 2, "shrink after refusal");
    cpu.observe({2, 2, 3, 600ns});
    check(!cpu.suggest(8), "too expensive even with full acceptance");
    for (int i = 0; i < 4; ++i) cpu.observe({0, 0, 1, 100ns});
    check(cpu.suggest(4) == 1, "probe after cooldown");
    cpu.observe({1, 0, 1, 20ns});
    check(!cpu.suggest(8), "low acceptance overrides apparent savings");
    // Same accepted token and bonus, different time per committed ID.
    // Check both strict boundaries used before the next streamed group.
    for (auto [elapsed, next] : {std::pair{189ns, 2u}, {190ns, 1u},
                                 {199ns, 1u}, {200ns, 0u}}) {
        kestrel::CpuController probe;
        probe.observe({0, 0, 1, 100ns});
        check(probe.suggest(3) == 1, "seed adaptive stream");
        probe.observe({1, 1, 2, elapsed});
        check(probe.suggest(3) == next, "adaptive stream cost boundary");
    }
    struct Oversized final : kestrel::DepthController {
        void observe(kestrel::RoundCost) noexcept override {}
        std::size_t suggest(std::size_t) const noexcept override { return 42; }
    };
    check(!kestrel::safe_depth(Oversized{}, 2), "untrusted policy cap");
}

// Offer exactly the same committed prediction as stage(), without an MTP head.
struct PeekKV : Target {
    std::size_t staged = 0;
    bool can_reject_first(int id) const { return id != cache.next(); }
    Trial stage(std::span<const int> tokens) {
        staged += tokens.size();
        return Target::stage(tokens);
    }
};

void equivalence() {
    int cases = 0;
    for (std::size_t length : {1, 2, 3, 5, 8}) {
        for (std::size_t keep = 0; keep <= length; ++keep) {
            for (std::size_t budget : {length, length + 1}) {
                Target target, baseline, source;
                auto input = sequential(source, length);
                if (keep < length) input[keep] = (input[keep] + 1) % 31;
                const auto r = decode_round(target, [&](std::size_t n) {
                    check(n == length, "unbounded proposal");
                    return input;
                }, budget, length);
                check(r.accepted == keep && r.proposed == length, "wrong prefix");
                check(r.tokens == sequential(baseline, std::min(keep + 1, budget)), "greedy IDs");
                check(target.batches == 1 && !target.steps, "expected one batch");
                check(target.cache == baseline.cache, "rejected KV leaked");
                PeekKV peek;
                const auto fast = decode_round(peek, [&](auto) { return input; }, budget, length);
                check(fast.proposed == r.proposed && fast.accepted == r.accepted &&
                      fast.tokens == r.tokens && peek.cache == baseline.cache &&
                      peek.staged == (keep ? length : 0), "KV first rejection");
                const auto continuation = sequential(baseline, 6);
                check(sequential(target, 6) == continuation, "continuation");
                check(sequential(peek, 6) == continuation, "KV first rejection continuation");
                ++cases;
            }
        }
    }
    std::cout << "KV equivalence cases=" << cases << '\n';
}

void boundaries() {
    Target target, baseline;
    auto forbidden = [](std::size_t) -> Ids { throw std::runtime_error("unexpected draft"); };
    check(decode_round(target, forbidden, 0, 4).tokens.empty(), "zero budget");
    check(decode_round(target, {}, 9, 4).tokens == sequential(baseline, 1), "no source");
    check(decode_round(target, forbidden, 2, 0).tokens == sequential(baseline, 1), "disabled");
    check(decode_round(target, [](auto){ return Ids{}; }, 9, 3).tokens ==
          sequential(baseline, 1), "declined");
    target.sampling = baseline.sampling = true;
    check(decode_round(target, forbidden, 9, 3).tokens == sequential(baseline, 1), "sampling");
    check(!target.batches && target.steps == 4 && target.cache == baseline.cache, "bypass");

    for (bool match : {false, true}) {
        Target model, ref;
        const int eos = ref.ordinary();
        auto r = decode_round(model, [&](auto) {
            return Ids{match ? eos : (eos + 1) % 31, 9, 3};
        }, 4, 3, eos);
        check(r.tokens == Ids{eos} && r.accepted == std::size_t(match) &&
              model.cache == ref.cache, "EOS correction or accepted EOS");
    }
    Target short_run, ref;
    auto r = decode_round(short_run, [&](auto limit) {
        check(limit == 1, "remaining");
        return Ids{ref.ordinary()};
    }, 1, 8);
    check(r.accepted == 1 && r.tokens.size() == 1 && short_run.cache == ref.cache, "bonus overflow");
}

void failures() {
    for (int i = 0; i < 5; ++i) {
        Target m, ref;
        m.malformed = i == 3;
        m.fail_commit = i == 4;
        bool caught = false;
        try {
            decode_round(m, [&](auto) {
                if (i == 0) return Ids{1, 2, 3};
                return Ids{i == 1 ? -1 : i == 2 ? 31 : 7};
            }, 2, 2);
        } catch (const std::invalid_argument&) {
            caught = i < 4;
        } catch (const std::runtime_error&) {
            caught = i == 4;
        }
        check(caught && m.cache == ref.cache && m.batches == (i >= 3), "failure isolation");
        check(sequential(m, 6) == sequential(ref, 6), "resume after failure");
    }
}

void first_rejection_boundaries() {
    struct Stale : PeekKV {
        bool can_reject_first(int) const { return true; }
    } stale;
    const KV clean;
    try {
        decode_round(stale, [&](auto) { return Ids{clean.next()}; }, 1, 1);
        check(false, "accepted contradictory rejection");
    } catch (const std::logic_error&) {}
    check(stale.cache == clean, "stale rejection committed");

    // Validate the entire in-budget draft before using the first mismatch.
    PeekKV kv;
    const int wrong = (clean.next() + 1) % kv.vocab_size();
    try {
        decode_round(kv, [&](auto) { return Ids{wrong, -1}; }, 2, 2);
        check(false, "ignored invalid suffix");
    } catch (const std::invalid_argument&) {}
    check(!kv.batches && kv.cache == clean, "staged invalid suffix");
    kv.malformed = true;
    try {
        decode_round(kv, [&](auto) { return Ids{wrong}; }, 1, 1);
        check(false, "accepted missing boundary ID");
    } catch (const std::invalid_argument&) {}
    check(kv.batches == 1 && kv.cache == clean, "committed malformed trial");

    for (const bool terminal : {false, true}) {
        Ids writes;
        const int prediction = terminal ? 2 : 7;
        bench::ReplayTarget target{prediction, 31, [&](int id) {
            writes.push_back(id);
            return 9;
        }, [] {}, [&] { writes.clear(); }};
        bench::PolicyTarget policy{target, 2, true};
        const auto round = decode_round(policy, [&](auto) {
            return terminal ? Ids{7, 8} : Ids{2, 8};
        }, 2, 2, 2);
        check(round.tokens == Ids{prediction} && !round.accepted &&
              round.proposed == (terminal ? 2u : 1u) && !target.active &&
              writes == (terminal ? Ids{} : Ids{7}) && target.prediction == (terminal ? 2 : 9),
              "EOS first rejection");
    }
}

void replay_failures() {
    using bench::ReplayTarget;
    static_assert(!std::is_copy_constructible_v<ReplayTarget::Trial>);
    static_assert(!std::is_move_constructible_v<ReplayTarget::Trial>);
    const Ids prefix{34, 1073, 2731, 14852}, draft{1376, 3236, 1046};
    const Ids predictions{3236, 6040, 3515};
    struct Cancelled {};
    struct RestoreError {};
    for (int stop = 0; stop <= 6; ++stop) {
        Ids cache = prefix, saved;
        int writes = 0;
        ReplayTarget target{1376, 262144, [&](int id) {
            cache.push_back(id);
            if (++writes == stop) throw Cancelled{};
            return predictions.at(cache.size() - prefix.size() - 1);
        }, [&] { saved = cache; }, [&] { cache = saved; }};
        try {
            auto trial = target.stage(draft);
            if (stop) trial.commit(2, 6040);
            check(!stop, "missing cancellation");
            try {
                target.stage(draft);
                check(false, "overwrote snapshot");
            } catch (const std::logic_error&) {}
        } catch (const Cancelled&) {
            check(stop && writes == stop, "unexpected cancellation");
        }
        check(cache == prefix && target.prediction == 1376, "uncommitted replay");
        const auto round = decode_round(target, [&](auto) { return draft; }, 4, 3);
        check(round.accepted == 2 && round.tokens == Ids{1376, 3236, 6040} &&
              cache == Ids{34, 1073, 2731, 14852, 1376, 3236, 6040} &&
              target.prediction == 3515, "dirty replay retry");
    }
    // Restoration may fail explicitly, on discard, or while unwinding a write.
    for (int failure = 0; failure < 3; ++failure) {
        int writes = 0, saves = 0, restores = 0;
        ReplayTarget target{1376, 262144, [&](int) {
            if (++writes == 2 && failure == 2) throw Cancelled{};
            return 3236;
        }, [&] { ++saves; }, [&] { ++restores; throw RestoreError{}; }};
        try {
            auto trial = target.stage(draft);
            if (!failure) trial.commit(2, 6040);
            check(failure == 1, "expected failure");
        } catch (const RestoreError&) {
            check(failure == 0, "masked cancellation");
        } catch (const Cancelled&) {
            check(failure == 2, "unexpected cancellation");
        }
        try {
            target.ordinary();
            check(false, "continued after failed restore");
        } catch (const RestoreError&) {}
        try {
            target.stage(draft);
            check(false, "reused failed snapshot");
        } catch (const RestoreError&) {}
        check(saves == 1 && restores == 1 && writes == (failure == 2 ? 2 : 3),
              "mutated failed target");
    }
    std::cout << "replay discard/cancel+retry=7 restore failures=3\n";
}

void ordinary_failures() {
    // An ordinary step has no trial snapshot. A failed write or its sync
    // may have advanced the cache without returning a token to the caller.
    struct Failure { int site; };
    const Ids proposal{1063};
    for (int site : {1, 2}) {
        Ids cache;
        int saves = 0;
        bool inject = true;
        auto make_target = [&] {
            bench::ReplayTarget target{4360, 262144, [&](int id) {
                cache.push_back(id);
                if (inject && site == 1) throw Failure{site};
                return id == 4360 ? 1063 : 2;
            }, [&] { ++saves; }, [&] { cache.resize(1); }};
            target.synchronize = [&] {
                if (inject && site == 2) throw Failure{site};
            };
            return target;
        };
        auto target = make_target();
        auto expect_failure = [&](auto action) {
            try {
                action();
                check(false, "continued after failed ordinary step");
            } catch (const Failure& error) {
                check(error.site == site, "lost ordinary failure");
            }
        };
        expect_failure([&] { target.ordinary(); });
        inject = false;
        expect_failure([&] { target.ordinary(); });
        expect_failure([&] { target.stage(proposal); });
        expect_failure([&] { target.can_verify_greedy(); });
        check(cache == Ids{4360} && !saves && !target.plain.count,
              "failed ordinary step mutated on retry");

        cache.clear();
        auto fresh = make_target();
        check(fresh.ordinary() == 4360 && fresh.plain.count == 1, "ordinary reset");
        auto trial = fresh.stage(proposal);
        trial.commit(1, std::nullopt);
        check(cache == Ids{4360, 1063} && saves == 1 && fresh.prediction == 2,
              "trial after ordinary reset");
    }
}

// A phase may change the cache before its completion fence fails. For a
// partial hit, exercise both a single two-row fence and one fence per row.
void partial_sync_failures() {
    struct Failure { std::size_t fence; };
    const Ids prefix{34}, proposal{4360, 2}, answer{4360, 1063};
    int retries = 0, blocked = 0, double_faults = 0;
    // S = save, B = batch, 1/2 = individual proposals, R = restore,
    // P = replay, C = correction. A failed discard has its own error.
    for (std::string path : {"SBRPC", "S12RPC"}) {
        for (std::size_t stop = 0; stop < path.size(); ++stop) {
            const bool discard = path[stop] != 'S' && path[stop] != 'R';
            for (bool fail_discard : {false, true}) {
                if (fail_discard && !discard) continue;
                Ids cache = prefix, saved;
                std::string operations;
                std::size_t fences = 0;
                auto write = [&](int id) {
                    cache.push_back(id);
                    return id == 4360 ? 1063 : 2;
                };
                bench::ReplayTarget target{4360, 262144, [&](int id) {
                    check(!operations.empty(), "missing snapshot");
                    if (id == 4360) operations += operations.back() == 'R' ? 'P' : '1';
                    else if (id == 1063) operations += 'C';
                    else if (id == 2) operations += '2';
                    else check(false, "unexpected partial-hit row");
                    return write(id);
                }, [&] {
                    operations += 'S';
                    saved = cache;
                }, [&] {
                    operations += 'R';
                    cache = saved;
                }};
                if (path[1] == 'B') target.batch = [&](auto ids, auto emit) {
                    operations += 'B';
                    check(std::ranges::equal(ids, proposal), "unexpected trial rows");
                    for (int id : ids) emit(write(id));
                };
                target.synchronize = [&] {
                    ++fences;
                    check(operations.size() == fences, "missing phase fence");
                    if (fences == stop + 1 || (fail_discard && fences == stop + 2))
                        throw Failure{fences};
                };
                bench::PolicyTarget policy{target, 2};
                auto run = [&] { return decode_round(policy, [&](auto) { return proposal; }, 3, 2, 2); };
                auto expect = [&](std::size_t fence, auto action) {
                    try {
                        action();
                        check(false, "missing partial-hit sync failure");
                    } catch (const Failure& e) {
                        check(e.fence == fence, "wrong partial-hit sync failure");
                    }
                };
                expect(stop + 1, run);
                auto expected = path.substr(0, stop + 1);
                if (discard) expected += 'R';
                const bool unusable = fail_discard || path[stop] == 'R';
                if (unusable) {
                    // The bytes look restored, but completion is unknown.
                    expect(expected.size(), [&] { target.ordinary(); });
                    expect(expected.size(), [&] { target.stage(proposal); });
                    expect(expected.size(), [&] { target.can_verify_greedy(); });
                    ++blocked;
                    if (fail_discard) ++double_faults;
                }
                check(!target.active && cache == prefix && target.prediction == 4360 &&
                      operations == expected && fences == expected.size(), "partial-hit unwind");
                // Only completed phases count, including a successful discard.
                auto completed = path.substr(0, stop);
                if (discard && !fail_discard) completed += 'R';
                auto count = [&](char op) {
                    return std::size_t(std::count(completed.begin(), completed.end(), op));
                };
                check(target.snapshot.count == count('S') && target.batch_calls == count('B') &&
                      target.batch_rows == 2 * count('B') &&
                      target.stage_rows.count == target.batch_rows + count('1') + count('2') &&
                      target.rollback.count == count('R') && target.replay.count == count('P') &&
                      target.correction.count == 0 && !target.bonus.count && !target.plain.count,
                      "counted incomplete partial-hit phase");
                if (unusable) continue;
                check(!target.state_error, "recoverable sync failure disabled retry");
                const auto round = run();
                check(round.accepted == 1 && round.proposed == 2 && round.tokens == answer &&
                      cache == Ids{34, 4360, 1063} && target.prediction == 2 && !target.active &&
                      operations == expected + path && fences == operations.size(), "partial-hit sync retry");
                ++retries;
            }
        }
    }
    std::cout << "partial sync retries=" << retries << " blocked=" << blocked
              << " double failures=" << double_faults << '\n';
}

void batch_boundaries() {
    using bench::ReplayTarget;
    struct Cancelled {};
    const Ids prefix{34}, candidates{1073, 2731, 14852};
    const Ids expected{1073, 2731, 14852, 1376};
    Ids cache = prefix;
    ReplayTarget target{1073, 262144, [&](int id) {
        cache.push_back(id);
        return 3236;
    }, [] {}, [&] { cache = prefix; }};
    for (int fault = 0; fault <= 3; ++fault) {
        target.batch = [&](auto ids, auto emit) {
            cache.insert(cache.end(), ids.begin(), ids.end());
            if (fault == 1) throw Cancelled{};
            emit(2731);
            if (fault == 2) return;
            emit(14852);
            emit(1376);
            if (fault == 3) emit(3236);
        };
        try {
            auto trial = target.stage(candidates);
            check(fault == 0 && trial.predictions() == expected, "batch alignment");
        } catch (const Cancelled&) {
            check(fault == 1, "unexpected abort");
        } catch (const std::logic_error&) {
            check(fault == 2 || fault == 3, "unexpected length");
        }
        target.require_ready();
        check(cache == prefix && target.prediction == 1073, "batch restore");
    }
    target.batch = [&](auto ids, auto emit) {
        cache.insert(cache.end(), ids.begin(), ids.end());
        for (std::size_t i = 1; i <= ids.size(); ++i) emit(expected[i]);
    };
    for (std::size_t n : {2, 3}) {
        auto trial = target.stage(std::span(candidates).first(n));
        check(trial.predictions() == Ids(expected.begin(), expected.begin()+n+1), "short batch");
    }
    const kestrel::DraftSource source = [&](auto) { return candidates; };
    bench::interrupt_trials(target, source, 3, 4, -1);
    check(cache == prefix && target.prediction == 1073, "batch interruption");
    const auto result = decode_round(target, source, 4, 3);
    check(result.tokens == expected && cache == Ids{34, 1073, 2731, 14852, 1376} &&
          target.prediction == 3236, "batch bonus or next seed");
    std::cout << "batch 18->22 predictions=1073,2731,14852,1376 next=3236 errors=3 retry=ok\n";
}

void answer_boundary() {
    struct Capture : std::stringbuf {
        std::string delivered;
        int sync() override {
            delivered = str();
            return 0;
        }
    } buffer;
    struct Redirect {
        std::streambuf* original;
        ~Redirect() { std::cout.rdbuf(original); }
    } redirect{std::cout.rdbuf(&buffer)};
    kestrel::CpuController controller;
    int consumed = 0;
    bench::ReplayTarget target{1, 10, [](int id) { return id + 1; }, [] {}, [] {}};
    bench::replay_policy(target, controller, {}, "off", 3, 3, -1, consumed);
    check(buffer.delivered == "1 2 3\n", "answer still buffered at request boundary");

    struct Cancelled {};
    target.consume = [](int id) {
        if (id == 4) throw Cancelled{};
        return id + 1;
    };
    try {
        bench::replay_policy(target, controller, {}, "off", 3, 3, -1, consumed);
        check(false, "missing cancellation");
    } catch (const Cancelled&) {
        check(buffer.str() == "1 2 3\n", "partial answer after cancellation");
    }
}

void commit_stream() {
    struct Capture : std::stringbuf {
        std::vector<std::string> groups;
        int sync() override {
            if (str().size() != 0 && (groups.empty() || str() != groups.back()))
                groups.push_back(str());
            return 0;
        }
    };
    struct Redirect {
        std::streambuf* old;
        ~Redirect() { std::cout.rdbuf(old); }
    };
    // The target predicts position+1 even on the rejected branch. A match
    // after the first mismatch must not extend the published prefix.
    using Groups = std::vector<std::string>;
    auto run = [](Ids draft, int count, int eos, Groups expected,
                  int interrupt = 0, int fail_sync = 0) {
        Capture buffer;
        Redirect redirect{std::cout.rdbuf(&buffer)};
        int position = 0, saved = 0, consumed = 0, syncs = 0;
        bench::ReplayTarget target{1, 32, [&](int) { return ++position + 1; },
            [&] { saved = position; }, [&] { position = saved; }};
        target.interrupt_after = interrupt;
        kestrel::CpuController controller;
        bool cancelled = false;
        try {
            bench::replay_policy(target, controller, draft, "fixed", 3, count, eos,
                consumed, std::nullopt, {}, [&] {
                    check(!target.active && position == consumed, "uncommitted group");
                    check(buffer.groups.size() == std::size_t(syncs), "late flush");
                    if (++syncs == fail_sync) throw bench::ReplayTarget::Interrupted{};
                });
        } catch (const bench::ReplayTarget::Interrupted&) {
            cancelled = true;
        }
        check(cancelled == bool(interrupt || fail_sync), "stream interruption");
        check(buffer.groups == expected && buffer.str() == (expected.empty() ? "" : expected.back()),
              "wrong group or leaked suffix");
        check(position == consumed && !target.active, "stream rollback");
        if (interrupt) check(position == 1 && target.prediction == 2, "cancelled trial retained");
    };
    run({}, 1, -1, {"1\n"});
    run({}, 7, 1, {"1\n"});
    run({}, 7, 2, {"1 2\n"});
    run({2,3,4}, 6, -1, {"1 ", "1 2 3 4 5 6\n"});
    run({2,3,4}, 7, 3, {"1 ", "1 2 3\n"});
    run({2,9,4}, 7, 3, {"1 ", "1 2 3\n"});
    run({9,3,4}, 6, -1, {"1 ", "1 2 ", "1 2 3 4 5 6\n"});
    run({2,9,4}, 6, -1, {"1 ", "1 2 3 ", "1 2 3 4 5 6\n"});
    for (int stop = 1; stop <= 5; ++stop) run({2,9,4}, 6, -1, {"1 "}, stop);
    run({}, 3, -1, {}, 0, 1);
    run({}, 3, -1, {"1 "}, 0, 2);
    std::cout << "stream groups=8 interrupted=5 sync failures=2\n";
}

void timing_boundaries() {
    for (int keep = 0; keep <= 3; ++keep) {
        for (int remaining : {3, 4}) {
            int position = 0, syncs = 0;
            bench::ReplayTarget target{1, 10, [&](int) { return ++position + 1; },
                                       [] {}, [&] { position = 0; }};
            target.synchronize = [&] { ++syncs; };
            auto result = decode_round(target, [&](auto) {
                Ids ids{1, 2, 3};
                if (keep < 3) ids[keep] = 9;
                return ids;
            }, remaining, 3);
            const bool rejected = keep < 3;
            const auto replay = rejected ? std::size_t(keep) : 0;
            const bool bonus = !rejected && remaining == 4;
            check(result.accepted == std::size_t(keep) && position == std::min(remaining, keep + 1),
                  "timed commit");
            check(target.snapshot.count == 1 && target.stage_rows.count == 3 &&
                  target.rollback.count == rejected && target.replay.count == replay &&
                  target.correction.count == rejected && target.bonus.count == bonus &&
                  target.plain.count == 0 && syncs == 4 + 2 * rejected + int(replay) + bonus,
                  "phase counts");
            const int next = target.ordinary();
            check(next == position && target.plain.count == 1, "timed ordinary");
        }
    }
    std::cout << "timing accepted=0..3 clipped+bonus=8\n";
}

// One clock tick per simulated ns. Deliberately put a large sync delay
// between groups. That delay must never enter the controller observations.
struct StreamClock {
    using Time = std::chrono::time_point<StreamClock, std::chrono::nanoseconds>;
    static inline Time current{};
    static Time now() { return current; }
};

void cpu_stream() {
    using namespace std::chrono_literals;
    // EVD-087 single-step proposals, not a simulation of recursive MTP.
    const Ids ids{34, 1073, 2731, 14852, 1376, 3236, 6040, 3515, 1418, 1097, 1419, 4784};
    const Ids draft{1073, 2731, 14852, 1376, 3236, 1418, 1063, 1418, 1097, 1419};
    for (bool stream : {false, true}) {
        for (auto seed : {100ns, 101ns, 106ns, 100ns}) {
            std::ostringstream output, report;
            struct Redirect {
                std::streambuf *out, *err;
                ~Redirect() { std::cout.rdbuf(out); std::cerr.rdbuf(err); }
            } redirect{std::cout.rdbuf(output.rdbuf()), std::cerr.rdbuf(report.rdbuf())};
            Ids cache, saved;
            int consumed = 0;
            bench::ReplayTarget target{ids.front(), 262144, [&](int id) {
                StreamClock::current += cache.empty() ? seed : 100ns;
                cache.push_back(id);
                return ids.at(cache.size());
            }, [&] { saved = cache; }, [&] { cache = saved; }};
            kestrel::CpuController controller;
            std::function<void()> flush;
            if (stream) flush = [&] { StreamClock::current += 1ms; };
            bench::replay_policy<StreamClock>(target, controller, draft, "cpu", 3,
                                              ids.size(), 2, consumed, std::nullopt, {}, flush);
            check(output.str() == "34 1073 2731 14852 1376 3236 6040 3515 1418 1097 1419 4784\n",
                  "adaptive stream output");
            check(consumed == 11 && cache == Ids(ids.begin(), ids.end()-1) &&
                  target.prediction == ids.back(), "adaptive stream rollback");
            const auto next = seed == 100ns ? 0 : seed == 101ns ? 1 : 2;
            const auto text = report.str();
            check(text.find(" depths=0,1," + std::to_string(next) + ",") != std::string::npos,
                  "first adaptive decision after acceptance");
            if (std::getenv("KESTREL_CPU_TRACE")) {
                const auto prefix = " cpu_rounds=0:0:0:0:1:" + std::to_string(seed.count()) +
                                    ",3:1:1:1:2:200,3:" + std::to_string(next) + ":";
                check(text.find(prefix) != std::string::npos, "wrong controller inputs");
                redirect.err->sputn(text.data(), text.size());
            } else {
                check(text.find("cpu_rounds=") == std::string::npos, "unexpected CPU trace");
            }
        }
    }
}

// Match the four branches of mtp_eos.py with a deterministic live callback.
// Each target write takes 10 ns, including the write that triggers a stop.
void eos_costs() {
    using namespace std::chrono_literals;
    for (const Ids& draft : {Ids{2,3,9}, Ids{2,3}, Ids{9,3,1}, Ids{3,4}}) {
        const std::size_t anchor = draft.front() == 3 ? 1 : 0;
        for (bool stream : {false, true}) {
            StreamClock::current = {};
            Ids cache, saved;
            int consumed = 0;
            bench::ReplayTarget model{1, 32, [&](int id) {
                StreamClock::current += 10ns;
                cache.push_back(id);
                return int(cache.size()) + 1;
            }, [&] { saved = cache; }, [&] { cache = saved; }};
            model.batch = [&](auto ids, auto emit) {
                for (int id : ids) emit(model.consume(id));
            };
            kestrel::CpuController controller;
            std::function<void()> publish;
            if (stream) publish = [] {};
            bench::replay_policy<StreamClock>(model, controller, {}, anchor ? "at=1" : "at=0",
                draft.size(), 8, 4, consumed, anchor, [&](auto n) {
                    check(n == draft.size() && cache.size() == anchor + 1, "wrong retry seed");
                    StreamClock::current += 100ns;
                    return draft;
                }, publish);
            model.require_ready();
            check(consumed == 3 && cache == Ids{1,2,3} && model.prediction == 4,
                  "wrong EOS state after live trial");
        }
    }
}

// Emit the actual anchored diagnostics for two requests without loading Nano.
// The oracle supplies committed IDs only, never predictions on rejected rows.
void interrupted_pairs(std::string_view mode) {
    using namespace std::chrono_literals;
    const bool switching = mode != "--interrupted-pairs";
    std::size_t length, anchor, depth;
    bool live;
    while (std::cin >> std::ws && !std::cin.eof()) {
        check(bool(std::cin >> length >> anchor >> depth >> live) && length > 1 &&
              anchor < length - 1 && depth >= 1 && depth <= 3, "bad interruption case");
        Ids ids(length), draft(depth);
        for (int& id : ids) std::cin >> id;
        for (int& id : draft) std::cin >> id;
        check(bool(std::cin), "short interruption case");
        auto count = length + (mode != "--switch-limit" && ids.back() == 2);
        if (mode == "--switch-budget")
            check(bool(std::cin >> count) && count >= length && (count == length || ids.back() == 2),
                  "invalid output budget");
        Ids cache, saved;
        for (std::size_t request : {0, 1}) {
            if (switching && request) {
                check(bool(std::cin >> anchor) && anchor < length - 1, "bad retry anchor");
                for (int& id : draft) std::cin >> id;
                check(bool(std::cin), "short retry draft");
            }
            check(depth <= count - anchor - 2, "anchored draft exceeds output budget");
            const auto policy = "at=" + std::to_string(anchor);
            cache.clear();
            Ids writes, proposed;
            bench::DraftRequests requests;
            int consumed = 0;
            bench::ReplayTarget model{ids.front(), 262144, [&](int id) {
                StreamClock::current += 10ns;
                if (switching) writes.push_back(id);
                cache.push_back(id);
                return cache.size() < length && std::equal(cache.begin(), cache.end(), ids.begin())
                    ? ids[cache.size()] : -1;
            }, [&] { saved = cache; }, [&] { cache = saved; }};
            model.request = request;
            kestrel::DraftSource source;
            if (live) {
                // LiveDraft stops at EOS even when the requested window is longer.
                const auto eos = std::find(draft.begin(), draft.end(), 2);
                const Ids window(draft.begin(), eos == draft.end() ? eos : eos + 1);
                model.batch = [&](auto tokens, auto emit) {
                    for (int token : tokens) emit(model.consume(token));
                };
                source = [&, window](auto n) {
                    check(n == depth && cache.size() == anchor + 1, "retry position");
                    if (switching) requests.depths.push_back(n);
                    StreamClock::current += request ? 101ns : 100ns;
                    if (switching) proposed.insert(proposed.end(), window.begin(), window.end());
                    return window;
                };
            }
            kestrel::CpuController controller;
            const bool cancel = switching && request == 0;
            bench::replay_policy<StreamClock>(model, controller, draft, policy, depth,
                count, 2, consumed, anchor, source, {}, cancel);
            model.require_ready();
            const auto end = cancel ? anchor + 1 : length - 1;
            check(consumed == int(end) && model.prediction == ids[end] &&
                  cache == Ids(ids.begin(), ids.begin() + end), "interrupted continuation");
            if (switching) {
                requests.print(request);
                std::cerr << "writes";
                for (int id : writes) std::cerr << ' ' << id;
                std::cerr << "\ndrafts";
                for (int id : proposed) std::cerr << ' ' << id;
                std::cerr << '\n';
            }
        }
    }
}

void replay_eos() {
    // After the seed, predict 2, 3 and EOS. Exercise accepted, corrected
    // and bonus EOS with room left in the request.
    constexpr int eos = 4;
    for (const Ids& proposal : {Ids{2,3,4,9}, Ids{2,3,9}, Ids{2,3}}) {
        for (bool stream : {false, true}) {
            std::ostringstream output;
            struct Redirect {
                std::streambuf* old;
                ~Redirect() { std::cout.rdbuf(old); }
            } redirect{std::cout.rdbuf(output.rdbuf())};
            Ids cache, saved;
            int snapshots = 0, consumed = 0;
            bench::ReplayTarget target{1, 32, [&](int id) {
                cache.push_back(id);
                return int(cache.size()) + 1;
            }, [&] { ++snapshots; saved = cache; }, [&] { cache = saved; }};
            if (stream) target.batch = [&](auto ids, auto emit) {
                for (int id : ids) emit(target.consume(id));
            };
            kestrel::CpuController controller;
            std::function<void()> flush;
            if (stream) flush = [&] { check(!target.active && consumed == int(cache.size()),
                                            "early EOS publication"); };
            bench::replay_policy(target, controller, proposal, "fixed", proposal.size(),
                                 8, eos, consumed, std::nullopt, {}, flush);
            check(output.str() == "1 2 3 4\n", "terminal output");
            check(consumed == 3 && cache == Ids{1,2,3} && target.prediction == eos,
                  "EOS consumed as a KV row");
            check(target.ordinary() == eos && cache == Ids{1,2,3,4} && target.prediction == 5,
                  "continuation did not consume EOS exactly once");

            cache = {1};
            target.prediction = 2;
            snapshots = 0;
            bench::interrupt_trials(target, [&](auto) { return proposal; },
                                    proposal.size(), 6, eos);
            // One discarded trial, then each staged row and any replay.
            check(snapshots == (proposal.size() == 2 ? 3 : 6) && !target.interrupt_after &&
                  cache == Ids{1} && target.prediction == 2, "EOS interrupted writes");
        }
    }
    std::cout << "replay EOS accepted/corrected/bonus, stream+line, interruption+resume=ok\n";
}

// Challenge a copy of the completed controller with the start of a second
// answer. The first proposal matches and the target supplies a bonus. Stop
// at the first different decision, before the two histories can diverge.
void check_reset_probe(const kestrel::CpuController& previous, int previous_ns,
                       bool matched_before_eos) {
    for (int trial : {50, 94, 95, 100}) {
        auto diverges = [&](int seed) {
            kestrel::CpuController fresh, stale = previous;
            for (auto* policy : {&fresh, &stale})
                policy->observe({0, 0, 1, std::chrono::nanoseconds(seed)});
            check(fresh.suggest(3) == 1, "cold probe");
            if (stale.suggest(3) != 1) return true;
            for (auto* policy : {&fresh, &stale})
                policy->observe({1, 1, 2, std::chrono::nanoseconds(2 * trial)});
            return fresh.suggest(3) != stale.suggest(3);
        };
        // Matching 4360 before an early EOS changes the last feedback:
        // at 50 ns the controller retains a partial hit, at 95 ns a full
        // one-step hit. The old 106 ns probe alone then misses the former.
        const bool partial = matched_before_eos && previous_ns == 50;
        const bool single = matched_before_eos && previous_ns == 95;
        const bool same = diverges(100);
        const bool shifted = diverges(trial == 100 ? 106 : trial);
        const bool expected = partial ? trial >= 95 : single ? trial == 100 : previous_ns != 100;
        check(same == expected, "unchanged seed control");
        check(shifted == !(partial && trial == 100), "shifted seed control");
        check(same || shifted, "missed controller reuse");
    }
}

// Replay the recorded one-step proposals at their original offsets. After
// a mismatch the discarded branch has no reference logits. Poison it until
// restore, and validate the cache separately from the printed answer.
void recorded_boundaries(const Ids& draft, const Ids& ids, bool adaptive,
                         bool paired = false, bool tail = false) {
    using namespace std::chrono_literals;
    check(ids.size() == draft.size() + 1 && ids.back() == 2, "missing terminal EOS");
    const bool trace = paired || (adaptive && std::getenv("KESTREL_CPU_TRACE"));
    std::ostringstream output, log;
    struct Redirect {
        std::streambuf *out, *err;
        ~Redirect() { std::cout.rdbuf(out); std::cerr.rdbuf(err); }
    } redirect{std::cout.rdbuf(output.rdbuf()), std::cerr.rdbuf(log.rdbuf())};
    for (std::size_t limit = tail ? ids.size() : 1; limit <= ids.size() + 2; ++limit) {
        const auto budget = limit == ids.size() + 2 ? 1024 : limit;
        const auto n = std::min(budget, ids.size());
        std::ostringstream expected;
        for (std::size_t i = 0; i < n; ++i) expected << ids[i] << (i+1 == n ? '\n' : ' ');
        // Trial writes include discarded rows, replay and corrections. Test
        // either side of the growth threshold and the tie with ordinary cost.
        constexpr std::array trial_ns{50, 94, 95, 100};
        for (std::size_t i = 0; i < trial_ns.size(); ++i) {
            const auto trial = std::chrono::nanoseconds(trial_ns[i]);
            const auto depth = adaptive ? 3 : i;
            for (int arm = 0; arm < (paired ? 4 : 2); ++arm) {
                const bool stream = arm % 2;
                const bool reject_first = arm >= 2;
                output.str({});
                log.str({});
                StreamClock::current = {};
                Ids cache;
                std::ostringstream physical;
                std::size_t saved = 0, restores = 0;
                int consumed = 19; // Already-prefilled image prompt.
                bool wrong = false;
                bench::ReplayTarget model{ids.front(), 262144, [&](int token) {
                    StreamClock::current += model.active ? trial : 100ns;
                    if (trace) physical << cache.size() << ':' << token << ',';
                    wrong |= token != ids.at(cache.size());
                    cache.push_back(token);
                    if (wrong) return -1;
                    return cache.size() == ids.size() ? 777 : ids.at(cache.size());
                }, [&] {
                    check(!wrong, "saved a rejected branch");
                    saved = cache.size();
                    if (trace) physical << saved << ":save,";
                }, [&] {
                    ++restores;
                    cache.resize(saved);
                    wrong = false;
                    if (trace) physical << cache.size() << ":restore,";
                }};
                model.batch = [&](auto tokens, auto emit) {
                    for (int token : tokens) emit(model.consume(token));
                };
                auto committed = [&] {
                    check(!model.active && !wrong && consumed == 19 + int(cache.size()) &&
                          cache.size() < n && model.prediction == ids.at(cache.size()),
                          "wrong committed boundary");
                };
                std::function<void()> flush;
                if (stream) flush = [&] { committed(); StreamClock::current += 1ms; };
                if (paired) model.synchronize = [] {}; // Count phases without advancing StreamClock.
                kestrel::CpuController controller;
                const auto policy = adaptive ? "cpu" : (depth ? "fixed" : "off");
                bench::replay_policy<StreamClock>(model, controller, draft, policy,
                    depth, budget, 2, consumed, std::nullopt, {}, flush, false, reject_first);
                check(output.str() == expected.str(), "recorded answer");
                committed();
                if (adaptive && !stream && ids.size() == 372 && budget >= ids.size()) {
                    const auto end = draft.size();
                    const bool matched = draft[end - 3] == ids[end - 2] &&
                                         draft[end - 2] == 2 && draft.back() == 3;
                    check_reset_probe(controller, trial_ns[i], matched);
                }
                check(cache.size() == n-1 && model.ordinary() == ids[n-1] &&
                      cache.size() == n && std::equal(cache.begin(), cache.end(), ids.begin()),
                      "wrong continuation after recorded answer");
                if (trace) {
                    std::ostringstream row;
                    row << "budget=" << budget << " trial_ns=" << trial.count()
                        << " restores=" << restores << " physical=" << physical.str();
                    if (paired) row << " reject_first=" << reject_first;
                    row << ' ' << log.str();
                    const auto text = row.str();
                    redirect.err->sputn(text.data(), text.size());
                }
            }
        }
    }
}

// In prefix.cu the target advances a whole batch before the draft records
// the first row. Interrupt each emit, replay and extra write, then retry
// immediately on the same target. Only the canonical prefix has known logits.
void recorded_interruptions(const Ids& draft, const Ids& ids, bool reject_first_miss = false) {
    check(ids.size() >= 4 && ids.size() == draft.size() + 1 && ids.back() == 2,
          "invalid interruption panel");
    std::size_t windows = 0, stops = 0, split = 0, before_first = 0;
    std::size_t skipped = 0, saved_rows = 0;
    auto exercise = [&](std::size_t pos, const Ids& proposal, std::size_t remaining) {
        const auto depth = proposal.size();
        std::size_t keep = 0;
        while (keep < depth && proposal[keep] == ids.at(pos + keep)) ++keep;
        const auto count = std::min({remaining, keep + 1, ids.size() - pos});
        const auto committed = std::min(count, ids.size() - pos - 1);
        const bool skip = reject_first_miss && !keep;
        const auto staged = skip ? 0 : depth;
        const bool rewind = keep < staged || pos + keep == ids.size();
        const auto writes = committed + (rewind ? staged : 0);
        skipped += skip;
        saved_rows += depth - staged;
        const Ids prefix(ids.begin(), ids.begin() + pos);
        const Ids answer(ids.begin() + pos, ids.begin() + pos + count);
        ++windows;
        // Stop zero models a failed projection after target advance but
        // before even the first draft history entry is recorded.
        for (std::size_t stop = 0; stop <= writes; ++stop) {
            Ids target = prefix, history = prefix;
            bool wrong = false;
            bool fail_projection = stop == 0;
            struct ProjectionError {};
            auto project = [&] {
                if (std::exchange(fail_projection, false)) throw ProjectionError{};
            };
            auto advance = [&](int id) {
                wrong |= id != ids.at(target.size());
                target.push_back(id);
                if (wrong) return -1;
                return target.size() < ids.size() ? ids[target.size()] : 777;
            };
            using Sizes = std::pair<std::size_t, std::size_t>;
            std::vector<Sizes> rollbacks;
            bench::ReplayTarget model{ids[pos], 262144, [&](int id) {
                const int next = advance(id);
                project();
                history.push_back(id);
                return next;
            }, [&] {
                check(target == prefix && history == prefix, "dirty snapshot");
            }, [&] {
                rollbacks.emplace_back(target.size() - pos, history.size() - pos);
                target.resize(pos);
                history.resize(pos);
                wrong = false;
            }};
            model.batch = [&](auto tokens, auto emit) {
                Ids predictions;
                for (int token : tokens) predictions.push_back(advance(token));
                project();
                for (std::size_t i = 0; i < tokens.size(); ++i) {
                    history.push_back(tokens[i]);
                    emit(predictions[i]);
                }
            };
            bench::PolicyTarget policy{model, 2, reject_first_miss};
            model.synchronize = [] {};
            auto step = [&] {
                return decode_round(policy, [&](auto) { return proposal; }, remaining, depth, 2);
            };
            model.interrupt_after = stop;
            try {
                step();
                check(false, "missed recorded interruption");
            } catch (const ProjectionError&) {
                check(stop == 0, "unexpected projection error");
                ++before_first;
            } catch (const bench::ReplayTarget::Interrupted&) {
                check(stop > 0, "unexpected row interruption");
            }
            model.require_ready();
            check(!model.interrupt_after && !wrong && model.prediction == ids[pos] &&
                  target == prefix && history == prefix, "dirty interrupted history");
            std::vector<Sizes> expected;
            const bool replaying = rewind && stop > staged;
            if (replaying) expected.emplace_back(staged, staged);
            const auto rows = replaying ? stop - staged : stop;
            // With no staged rows the first projection is the correction.
            // It has already advanced the target before recording history.
            const auto first_write = skip ? 1 : staged;
            expected.emplace_back(stop < first_write ? first_write : rows, rows);
            check(rollbacks == expected, "wrong interrupted cursors");
            stops += stop > 0;
            split += stop > 0 && stop < staged;

            const auto previous = model.stage_rows.count;
            const auto retry = step();
            check(model.stage_rows.count - previous == staged, "wrong retry stage width");
            if (skip)
                check(model.correction.count == 1 + (stop != 0) && !model.bonus.count &&
                      !model.batch_calls && !model.plain.count, "wrong first rejection accounting");
            if (rewind) expected.emplace_back(staged, staged);
            check(rollbacks == expected && retry.tokens == answer && retry.accepted == keep &&
                  retry.proposed == depth && target.size() == pos + committed &&
                  target == history && model.prediction == ids.at(target.size()),
                  "wrong recorded retry");
            check(model.ordinary() == ids[pos + committed] && target.size() == pos + committed + 1 &&
                  history == target && std::equal(target.begin(), target.end(), ids.begin()) &&
                  model.prediction == (target.size() < ids.size() ? ids[target.size()] : 777),
                  "wrong interrupted continuation");
        }
    };
    // No trial starts from a prediction that is already EOS.
    for (std::size_t pos = 1; pos + 1 < ids.size(); ++pos) {
        for (std::size_t depth = 1; depth <= 3 && pos + depth <= ids.size(); ++depth) {
            const auto first = draft.begin() + pos - 1;
            const Ids proposal(first, first + depth);
            exercise(pos, proposal, depth);
            exercise(pos, proposal, ids.size() + 1 - pos);
        }
    }
    // The recorded triple starts with a mismatch. Also cover correction
    // and bonus EOS at the same position with controlled ordinary IDs.
    const auto tail = ids.size() - 3;
    exercise(tail, {ids[tail], ids[tail + 1], 1073}, 4);
    exercise(tail, {ids[tail], ids[tail + 1]}, 4);
    check(before_first == windows, "missing projection failures");
    if (reject_first_miss) {
        check(skipped && saved_rows, "no first rejections");
        if (ids.size() == 372)
            check(windows == 2220 && skipped == 642 && saved_rows == 1284 &&
                  stops == 5282 && split == 1577, "first rejection interruption coverage");
        std::cout << "recorded first rejection windows=" << windows << " stops=" << stops
                  << " split=" << split << " before_first=" << before_first
                  << " skipped=" << skipped << " saved_rows=" << saved_rows << " continuation=ok\n";
        return;
    }
    if (ids.size() == 372)
        check(windows == 2220 && stops == 6566 && split == 2219, "recorded interruption coverage");
    std::cout << "recorded retry windows=" << windows << " stops=" << stops
              << " split=" << split << " before_first=" << before_first << " continuation=ok\n";
}

// A caller-side trace can be correct even if observe() never received
// the final cost. Capture the actual input without allocating in noexcept.
template<std::size_t Budget>
struct ObservedCpu : kestrel::DepthController {
    kestrel::CpuController cpu;
    std::array<kestrel::RoundCost, Budget> received{};
    std::size_t count = 0;
    std::size_t suggest(std::size_t limit) const noexcept override {
        return cpu.suggest(limit);
    }
    void observe(kestrel::RoundCost cost) noexcept override {
        if (count < received.size()) received[count] = cost;
        ++count;
        cpu.observe(cost);
    }
};

// Replay the recorded proposals through the live callback. Distinguish
// target commit, synchronization and the bytes flushed to the consumer.
void recorded_stream_failures(const Ids& draft, const Ids& ids, bool reject_first = false,
                              bool corrected_tail = false) {
    using namespace std::chrono_literals;
    enum class Fault { none, advance, trial, sync, write, flush, phase, discard, restore };
    struct DiscardFailure {};
    // A per-operation fence precedes commit. The publication fence in
    // Fault::sync follows both commit and the controller observation.
    enum class Phase { plain, save, write, restore };
    struct Fence {
        Phase phase;
        std::size_t sent, groups, writes;
    };
    struct Output : std::streambuf {
        std::string bytes;
        std::size_t flushed = 0, reject_byte = 0;
        bool reject_flush = false;
        // Two rejected attempts can leave exactly the same byte prefix as one.
        // Observe the streambuf calls even if the caller clears the stream state.
        bool failed = false, retried = false;
        bool reject(bool fault) {
            retried |= failed;
            failed |= fault;
            return failed;
        }
        int_type overflow(int_type c) override {
            if (traits_type::eq_int_type(c, traits_type::eof())) return traits_type::not_eof(c);
            if (reject(bytes.size() + 1 == reject_byte)) return traits_type::eof();
            bytes.push_back(traits_type::to_char_type(c));
            return c;
        }
        int sync() override {
            if (reject(reject_flush)) return -1;
            flushed = bytes.size();
            return 0;
        }
    };
    struct Redirect {
        std::streambuf *out, *err;
        ~Redirect() { std::cout.rdbuf(out); std::cerr.rdbuf(err); }
    };
    struct Counts {
        std::size_t writes = 0, groups = 0, bytes = 0, terminal = 0;
        bool operator==(const Counts&) const = default;
    };
    if (corrected_tail)
        check(draft.back() == 3 && ids.back() == 2, "expected incorrect terminal draft");
    Ids cache;
    const Ids other{35, 42, 2}, other_draft{42, 2};
    Counts cases;
    std::vector<Fence> plan;
    std::size_t restore_failures = 0, dirty_rows = 0, wrong_suffixes = 0;
    auto request = [&](const Ids& proposals, const Ids& answer, std::string_view policy,
                       Fault fault = Fault::none, std::size_t stop = 0,
                       std::chrono::nanoseconds price = 94ns, bool record = false) {
        // Reset the model slot and open a new output channel per request.
        // Never append a second answer to a failed, unterminated line.
        cache.clear();
        StreamClock::current = {};
        Output out;
        if (fault == Fault::write) out.reject_byte = stop;
        std::ostringstream log;
        Redirect redirect{std::cout.rdbuf(&out), std::cerr.rdbuf(log.rdbuf())};
        Counts counts;
        std::size_t snapshot = 0, sent = 0;
        // Reconstruct the current trial from the requested proposal and target
        // prefix. An identical answer can hide a stale, discarded last row.
        std::size_t base = 0, staged = 0, expected_writes = 0, restores = 0, reports = 0;
        std::size_t proposed = 0, keep = 0;
        bool rewind = false, batching = false, write_failed = false;
        int consumed = 19;
        bool wrong = false;
        Phase phase = Phase::plain;
        bench::ReplayTarget model{answer.front(), 262144, [&](int id) {
            phase = model.active ? Phase::write : Phase::plain;
            if (model.active) {
                const auto index = counts.writes - base;
                const bool replay = rewind && index >= staged;
                const auto offset = snapshot + index - (replay ? staged : 0);
                check(index < expected_writes && cache.size() == offset && restores == replay,
                      "wrong stream trial order");
                check(id == (index < staged ? proposals.at(offset - 1) : answer.at(offset)),
                      "wrong stream trial token");
                if (offset + 1 == answer.size()) {
                    // Pin the two distinct snapshots from the independent
                    // recorded trace, including the discarded CPU suffix.
                    if (answer.size() == 372) {
                        const bool discarded = policy == "fixed"
                            ? !reject_first && !counts.terminal
                            : price == 50ns;
                        check(snapshot == (discarded ? 369 : 370), "wrong terminal snapshot");
                    }
                    ++counts.terminal;
                }
            }
            counts.writes += model.active;
            StreamClock::current += model.active ? price : 100ns;
            wrong |= id != answer.at(cache.size());
            cache.push_back(id);
            if (model.active) {
                if (fault == Fault::advance && counts.writes == stop)
                    throw bench::ReplayTarget::Interrupted{};
                if (!batching) ++reports;
            }
            if (wrong) return -1;
            return cache.size() == answer.size() ? 777 : answer.at(cache.size());
        }, [&] {
            phase = Phase::save;
            check(!wrong && sent == cache.size() && reports == counts.writes, "dirty stream snapshot");
            snapshot = cache.size();
        }, [&] {
            phase = Phase::restore;
            ++restores;
            if (write_failed && fault == Fault::restore) throw DiscardFailure{};
            cache.resize(snapshot);
            wrong = false;
        }};
        model.batch = [&](auto tokens, auto emit) {
            Ids predictions;
            batching = true;
            for (int token : tokens) predictions.push_back(model.consume(token));
            batching = false;
            for (int next : predictions) {
                ++reports;
                emit(next);
            }
        };
        if (fault == Fault::trial) model.interrupt_after = stop;
        std::size_t fences = 0;
        const bool dirty = fault == Fault::restore;
        const bool fail_discard = fault == Fault::discard || dirty;
        const bool phase_fault = fault == Fault::phase || fail_discard;
        if (phase_fault) model.synchronize = [&] {
            ++fences;
            if (fail_discard && fences == stop + 1) {
                check(phase == Phase::restore && cache.size() == sent && !wrong,
                      "missing discard after failed stream write");
                throw DiscardFailure{};
            }
            if (fences != stop) return;
            const auto& point = plan.at(stop - 1);
            check(phase == point.phase && sent == point.sent && counts.groups == point.groups &&
                  counts.writes == point.writes && reports == point.writes, "misplaced phase failure");
            write_failed = phase == Phase::write;
            throw bench::ReplayTarget::Interrupted{};
        };
        ObservedCpu<372> controller;
        const auto source = [&](std::size_t n) {
            check(!cache.empty() && cache.size() - 1 + n <= proposals.size(), "invalid live offset");
            const auto first = proposals.begin() + (cache.size() - 1);
            // Keep returning the entire requested span. Independently stop
            // counting candidates at the first EOS, including that EOS.
            proposed = 0;
            while (proposed < n) {
                ++proposed;
                if (first[proposed - 1] == 2) break;
            }
            keep = 0;
            while (keep < proposed && first[keep] == answer.at(cache.size() + keep)) ++keep;
            base = counts.writes;
            restores = 0;
            staged = reject_first && !keep ? 0 : proposed;
            rewind = keep < staged || cache.size() + keep == answer.size();
            const auto written = std::min(keep + 1, answer.size() - 1 - cache.size());
            expected_writes = written + (rewind ? staged : 0);
            return Ids(first, first + n);
        };
        std::string expected;
        std::size_t previous = 0;
        auto committed = [&] {
            model.require_ready();
            check(!wrong && consumed == 19 + int(cache.size()) &&
                  model.prediction == answer.at(cache.size()), "wrong stream state");
        };
        auto sync = [&] {
            committed();
            check(counts.writes == base + expected_writes && reports == counts.writes &&
                  restores == std::size_t(rewind), "incomplete stream trial");
            if (record) {
                // Derive the fences from the requested window and prefix,
                // without enabling timing or reading target phase counters.
                auto add = [&](Phase kind, std::size_t writes) {
                    plan.push_back({kind, sent, counts.groups, writes});
                };
                if (!proposed) add(Phase::plain, counts.writes);
                else {
                    add(Phase::save, base);
                    if (staged) add(Phase::write, base + staged);
                    if (rewind) add(Phase::restore, base + staged);
                    for (auto n = staged; n < expected_writes; ++n) add(Phase::write, base + n + 1);
                }
            }
            // In the partial-hit panel the final group is "4360 1063 2\n".
            // Even if publication fails, both body rows have committed, EOS
            // is pending and the previous flush excludes the entire group.
            if (answer.size() == 372 && cache.size() == 371 &&
                proposals[368] == 4360 && proposals[369] == 2) {
                check(sent == 369 && out.flushed == 1959 && snapshot == 369 &&
                      proposed == 2 && keep == 1 && counts.writes == base + 4 &&
                      restores == 1 && model.prediction == 2, "partial EOS publication boundary");
            }
            if (policy == "cpu") {
                check(controller.count == counts.groups + 1, "missing stream observation");
                const auto& cost = controller.received.at(counts.groups);
                const auto elapsed = proposed ? price * int(expected_writes) : 100ns;
                check(cost.proposed == proposed && cost.accepted == keep &&
                      cost.committed == std::min(keep + 1, answer.size() - sent) &&
                      cost.elapsed == elapsed, "wrong stream observation");
            }
            proposed = keep = 0;
            check(bool(std::cout), "continued after failed output");
            check(out.bytes == expected, "bytes written before sync");
            check(out.flushed == expected.size(), "previous group not flushed");
            check(sent < cache.size(), "empty stream group");
            ++counts.groups;
            if (fault == Fault::sync && counts.groups == stop) throw bench::ReplayTarget::Interrupted{};
            out.reject_flush = fault == Fault::flush && counts.groups == stop;
            previous = expected.size();
            while (sent < cache.size()) expected += std::to_string(answer.at(sent++)) + " ";
            if (sent + 1 == answer.size()) expected += std::to_string(answer.back()) + "\n";
            StreamClock::current += 1ms;
        };
        try {
            bench::replay_policy<StreamClock>(model, controller, {}, policy, 3,
                answer.size() + 1, 2, consumed, std::nullopt, source, sync, false, reject_first);
            check(fault == Fault::none && sent + 1 == answer.size(), "missing stream interruption");
            check(!log.str().empty(), "missing completion report");
        } catch (const bench::ReplayTarget::Interrupted&) {
            if (phase_fault) {
                const auto failed = plan.at(stop - 1).phase;
                const bool plain = failed == Phase::plain;
                const bool poisoned = plain || failed == Phase::restore || fail_discard;
                // A failed restore action never reaches its fence. In this
                // case the slot still contains the uncommitted physical rows.
                const auto expected_fences = stop + (failed == Phase::write && !dirty);
                check(!model.active && bool(model.state_error) == poisoned &&
                      fences == expected_fences && consumed == 19 + int(sent) &&
                      (dirty ? cache.size() > sent : cache.size() == sent + plain),
                      "wrong recovery after phase failure");
                if (fail_discard) {
                    // The caller saw Interrupted. Subsequent uses must see
                    // the failed discard, even if the cache bytes look clean.
                    auto blocked = [&](auto use) {
                        try {
                            use();
                            check(false, "reused stream target after failed discard");
                        } catch (const DiscardFailure&) {}
                    };
                    blocked([&] { model.ordinary(); });
                    blocked([&] { model.stage(proposals); });
                    blocked([&] { model.can_verify_greedy(); });
                    // Budget one can publish the pending prediction without
                    // entering ordinary() or stage(). Check the policy entry.
                    blocked([&] {
                        bench::replay_policy<StreamClock>(model, controller, {}, policy, 3,
                            1, 2, consumed, std::nullopt, source,
                            [] { check(false, "published poisoned prediction"); });
                    });
                    check(!model.active && model.prediction == answer.at(sent) &&
                          counts.writes == plan.at(stop - 1).writes && fences == expected_fences &&
                          consumed == 19 + int(sent), "failed discard moved stream state");
                } else if (poisoned) {
                    try {
                        model.require_ready();
                        check(false, "reused failed stream target");
                    } catch (const bench::ReplayTarget::Interrupted&) {}
                } else committed();
            } else if (fault == Fault::trial || fault == Fault::advance) {
                // An emit may fail after the entire batch has already been
                // written. A failed advance has not reported the current row.
                const bool emitting = fault == Fault::trial;
                const bool replay = rewind && stop > base + staged;
                const auto advanced = emitting ? std::max(stop, base + staged) : stop;
                const auto reported = emitting ? stop : (stop <= base + staged ? base : stop - 1);
                check(!model.interrupt_after && cache.size() == sent && snapshot == sent &&
                      base < stop && counts.writes == advanced && reports == reported &&
                      restores == 1 + std::size_t(replay), "wrong stream interruption boundary");
            } else {
                check(fault == Fault::sync && counts.groups == stop && cache.size() > sent,
                      "sync failure lost committed rows");
            }
            check(expected.find('\n') == std::string::npos, "premature final group");
        } catch (const DiscardFailure&) {
            check(false, "discard replaced the original stream failure");
        } catch (const std::runtime_error& error) {
            if (std::string_view(error.what()) != "policy output failed") throw;
            check(!std::cout && sent == cache.size() && out.flushed == previous,
                  "advanced beyond failed output");
            if (fault == Fault::write) {
                check(previous < stop && stop <= expected.size(), "missed short write");
                expected.resize(stop - 1);
            } else {
                check(fault == Fault::flush && counts.groups == stop, "missed flush failure");
            }
        }
        if (!phase_fault) committed();
        check(controller.count == (policy == "cpu" ? counts.groups : 0),
              "interrupted work trained the controller");
        if (fault != Fault::none) check(log.str().empty(), "failed request reported completion");
        check(out.failed == (fault == Fault::write || fault == Fault::flush), "wrong output failure");
        check(!out.retried, "reused failed stream");
        if (dirty) {
            const auto writes = counts.writes - base;
            const bool replay = rewind && writes > staged;
            const auto pending = writes - (replay ? staged : 0);
            check(sent && sent + pending <= answer.size() && restores == 1 + std::size_t(replay) &&
                  snapshot == sent && cache.size() == sent + pending, "wrong uncommitted length");
            const auto first = writes == staged ? proposals.begin() + (sent - 1) : answer.begin() + sent;
            check(std::equal(cache.begin(), cache.begin() + sent, answer.begin()) &&
                  std::equal(cache.begin() + sent, cache.end(), first), "wrong uncommitted suffix");
            ++restore_failures;
            dirty_rows += pending;
            wrong_suffixes += wrong;
        } else {
            check(std::equal(cache.begin(), cache.end(), answer.begin()), "wrong stream prefix");
        }
        check(out.bytes == expected, "wrong published bytes");
        if (fault != Fault::write && fault != Fault::flush)
            check(out.flushed == expected.size(), "unflushed stream prefix");
        counts.bytes = out.bytes.size();
        return counts;
    };
    std::size_t double_failures = 0;
    auto sweep_phases = [&](const Ids& proposals, std::string_view policy, auto price,
                            const Counts& control) {
        plan.clear();
        auto run = [&] { return request(proposals, ids, policy, Fault::none, 0, price); };
        check(request(proposals, ids, policy, Fault::none, 0, price, true) == control &&
              plan.size() >= control.groups, "phase reference");
        for (std::size_t i = 1; i <= plan.size(); ++i) {
            auto interrupt = [&](Fault fault) {
                request(proposals, ids, policy, fault, i, price);
                request(other_draft, other, "cpu");
                check(run() == control, "phase retry changed work");
            };
            interrupt(Fault::phase);
            // Only writes in an open trial require a discard on failure.
            if (plan[i - 1].phase == Phase::write) {
                interrupt(Fault::discard);
                interrupt(Fault::restore);
                ++double_failures;
            }
        }
        return plan.size();
    };
    std::size_t phase_stops = 0;
    for (auto policy : {"off", "fixed", "cpu"}) {
        const auto reference = request(draft, ids, policy);
        check(reference.groups && (reference.writes != 0) == (std::string_view(policy) != "off"),
              "missing live coverage");
        // The recorded (non-callback) trace at budget 373 independently
        // counts the discarded writes. Never lose an interruption point
        // merely because the callback failed to execute a correction.
        if (ids.size() == 372) {
            const std::string_view mode = policy;
            if (mode == "fixed")
                check(reference.groups == 149 && reference.writes == (reject_first ? 531 : 660) &&
                      reference.terminal == (reject_first ? 1 : 2),
                      "fixed stream writes");
            if (mode == "cpu")
                check(reference.groups == 265 && reference.writes == (reject_first ? 236 : 286) &&
                      reference.terminal == 1,
                      "adaptive stream writes");
        }
        auto sweep = [&](Fault fault, std::size_t count) {
            for (std::size_t i = 1; i <= count; ++i) {
                request(draft, ids, policy, fault, i);
                request(other_draft, other, "cpu");
                const auto again = request(draft, ids, policy);
                check(again == reference, "retry changed work");
            }
        };
        if (corrected_tail) sweep(Fault::advance, reference.writes);
        sweep(Fault::trial, reference.writes);
        sweep(Fault::sync, reference.groups);
        sweep(Fault::write, reference.bytes);
        sweep(Fault::flush, reference.groups);
        phase_stops += sweep_phases(draft, policy, 94ns, reference);
        cases.writes += reference.writes;
        cases.groups += reference.groups;
        cases.bytes += reference.bytes;
        cases.terminal += reference.terminal;
    }
    if (ids.size() == 372)
        check(cases.writes == (reject_first ? 767 : 946) &&
              cases.groups == 785 && cases.bytes == 5913,
              "recorded stream coverage");
    if (corrected_tail) {
        if (ids.size() == 372)
            check(cases.terminal == (reject_first ? 2 : 3), "terminal stream trial coverage");
        std::cout << "corrected tail advances=" << cases.writes
                  << " terminal visits=" << cases.terminal << ' ';
    }
    if (reject_first) std::cout << "first rejection ";
    std::cout << "stream trial stops=" << cases.writes << " sync failures=" << cases.groups
              << " short writes=" << cases.bytes << " flush failures=" << cases.groups
              << " next+retry=" << cases.writes * (corrected_tail ? 2 : 1)
                                 + 2 * cases.groups + cases.bytes << '\n';
    auto report = [&](std::string_view name, std::size_t stops) {
        std::cout << name << " phase stops=" << stops << " double failures=" << double_failures
                  << " restore failures=" << restore_failures << " dirty rows=" << dirty_rows
                  << " wrong suffixes=" << wrong_suffixes << '\n';
        check(restore_failures == double_failures, "missing restore failures");
        double_failures = restore_failures = dirty_rows = wrong_suffixes = 0;
    };
    report("precommit", phase_stops);
    if (corrected_tail && ids.size() == 372) {
        // With a 50 ns trial the final proposal occurs only in a rejected
        // suffix at offset 369. The last ordinary step follows in cooldown.
        // Switch to the same answer with a correct EOS and a different cost
        // before retrying. Printed IDs cannot distinguish these requests.
        auto accepted = draft;
        accepted.back() = 2;
        const Counts backoff{reject_first ? 334u : 382u, 220, 1971, reject_first ? 0u : 1u};
        const Counts hit{reject_first ? 236u : 286u, 265, 1971, 1};
        check(request(draft, ids, "cpu", Fault::none, 0, 50ns) == backoff, "cooldown control");
        auto retry = [&](Fault fault, std::size_t stop) {
            request(draft, ids, "cpu", fault, stop, 50ns);
            check(request(accepted, ids, "cpu") == hit, "accepted EOS after cooldown");
            check(request(draft, ids, "cpu", Fault::none, 0, 50ns) == backoff, "cooldown retry");
        };
        for (auto fault : {Fault::advance, Fault::trial})
            for (std::size_t i = 1; i <= backoff.writes; ++i) retry(fault, i);
        for (auto fault : {Fault::sync, Fault::flush})
            for (auto group : {backoff.groups - 1, backoff.groups}) retry(fault, group);
        retry(Fault::write, backoff.bytes - 1); // EOS digit
        retry(Fault::write, backoff.bytes);     // newline
        std::cout << "cooldown first_reject=" << reject_first << " trial stops=" << backoff.writes
                  << " switch+retry=" << 2 * backoff.writes + 6 << '\n';

        // The draft now predicts EOS instead of the penultimate target ID.
        // No policy may stage the suffix. The last target ID remains pending.
        auto premature = draft;
        premature[premature.size() - 2] = 2;
        auto partial = premature;
        partial[partial.size() - 3] = ids[ids.size() - 3];
        std::size_t early_stops = 0, normal_stops = 0;
        std::size_t partial_stops = 0, first_stops = 0, partial_phases = 0;
        for (std::string_view policy : {"fixed", "cpu"}) {
            for (auto price : {50ns, 94ns}) {
                Counts expected;
                if (policy == "fixed") expected = {reject_first ? 529u : 658u, 149, 1971, 0};
                else if (price == 50ns) expected = {reject_first ? 334u : 381u, 220, 1971, 0};
                else expected = {reject_first ? 234u : 285u, 265, 1971, 0};
                auto run = [&] { return request(premature, ids, policy, Fault::none, 0, price); };
                check(run() == expected, "early EOS control");
                for (auto fault : {Fault::advance, Fault::trial}) {
                    request(premature, ids, policy, fault, expected.writes, price);
                    request(other_draft, other, "cpu");
                    check(run() == expected, "early EOS retry");
                }

                // Change only the proposal suffix, in both directions.
                // Neither the printed answer nor the prefix after a reset
                // distinguishes an accepted EOS from a premature one.
                const Counts normal = policy == "fixed"
                    ? Counts{reject_first ? 531u : 660u, 149, 1971, reject_first ? 1u : 2u}
                    : (price == 50ns ? backoff : hit);
                check(request(accepted, ids, policy, Fault::none, 0, price) == normal,
                      "normal EOS control");
                auto switch_after = [&](const Ids& first, Counts before,
                                        const Ids& second, Counts after) {
                    auto sweep = [&](Fault fault, std::size_t end) {
                        for (std::size_t i = 1; i <= end; ++i) {
                            request(first, ids, policy, fault, i, price);
                            check(request(second, ids, policy, Fault::none, 0, price) == after,
                                  "wrong work after EOS switch");
                            check(request(first, ids, policy, Fault::none, 0, price) == before,
                                  "wrong work after EOS retry");
                        }
                    };
                    sweep(Fault::advance, before.writes);
                    sweep(Fault::trial, before.writes);
                    sweep(Fault::sync, before.groups);
                    sweep(Fault::write, before.bytes);
                    sweep(Fault::flush, before.groups);
                    return 2 * (before.writes + before.groups) + before.bytes;
                };
                early_stops += switch_after(premature, expected, accepted, normal);
                normal_stops += switch_after(accepted, normal, premature, expected);

                // At 94 ns the CPU never requests offset 369. At 50 ns
                // and fixed depth three it stages [4360, EOS], restores,
                // replays 4360 and corrects to 1063. Include all four writes
                // and reports in the sweep, then reverse the same switch.
                if (policy == "cpu" && price == 94ns) continue;
                const Counts split = policy == "fixed"
                    ? Counts{reject_first ? 531u : 657u, 148, 1971, 0}
                    : Counts{reject_first ? 337u : 382u, 219, 1971, 0};
                check(request(partial, ids, policy, Fault::none, 0, price) == split,
                      "partial EOS control");
                partial_phases += sweep_phases(partial, policy, price, split);
                partial_stops += switch_after(partial, split, premature, expected);
                first_stops += switch_after(premature, expected, partial, split);
            }
        }
        std::cout << "early EOS first_reject=" << reject_first << " controls=4 last-write retries=8\n";
        report("partial EOS", partial_phases);
        std::cout << "EOS switch first_reject=" << reject_first << " early stops=" << early_stops
                  << " normal stops=" << normal_stops << " partial stops=" << partial_stops
                  << " first miss stops=" << first_stops << '\n';
    }
}

// Use the same history as LiveDraft, substituting tagged rows for CUDA
// tensors. Keep the tags across rollback so stale entries stay observable.
struct TaggedDraft : bench::DraftHistory {
    static constexpr std::size_t prompt = 19;
    // The prompt pair differs only at token zero. No shifted token (p+1)
    // identifies which target state supplied row p.
    struct Tag { int token = -1; bool recursive = false; int first = -1; };
    std::array<Tag, prompt + 12> tags{};

    void verify(const Ids& cache, std::size_t depth, const std::array<int, 3>& window,
                const Ids& expected) {
        check(tokens.size() == prompt + cache.size() &&
              std::equal(cache.begin(), cache.end(), tokens.begin() + prompt), "draft position");
        const auto seed = prompt + cache.size() - 2;
        const auto actual = generate(depth, 2, [&](std::size_t row, int token) {
            tags.at(row) = {token, false, tokens.front()};
        }, [&](std::size_t row, int token, bool recursive) {
            if (row == seed) {
                for (std::size_t i = 0; i < seed; ++i)
                    check(!tags[i].recursive && tags[i].token == tokens[i + 1] &&
                          tags[i].first == tokens.front(), "stale draft row");
            }
            check(recursive == (row != seed) &&
                  token == (recursive ? expected.at(row - seed - 1) : cache.back()), "draft source");
            tags.at(row) = {token, recursive, tokens.front()};
            return window.at(row - seed);
        });
        check(actual == expected && valid == seed + 1, "draft frontier");
    }
};

// With one plain step left, both a fresh controller and one in cooldown
// suggest zero before the seed and one afterwards. Probe copies at the
// backoff and growth boundaries so an old ordinary cost is visible too.
bool cold_controller(const kestrel::CpuController& cpu) {
    if (cpu.suggest(3) != 0) return false;
    auto probe = [&](int seed, int trial, std::size_t expected) {
        auto copy = cpu;
        copy.observe({0, 0, 1, std::chrono::nanoseconds(seed)});
        if (copy.suggest(3) != 1) return false;
        copy.observe({1, 1, 2, std::chrono::nanoseconds(2 * trial)});
        return copy.suggest(3) == expected;
    };
    return probe(80, 80, 0) && probe(120, 114, 1);
}

// Supply either scripted depths or per-write times for the real CPU policy.
// Both modes use the same proposals, target and rollback checks.
void recursive_paths(std::string_view mode, bool reject_first_miss) {
    const bool cooldown = mode == "--recursive-cooldown";
    const bool reset = cooldown || mode == "--recursive-reset";
    const bool retry = reset || mode == "--recursive-retry";
    const bool early_eos = retry || mode == "--recursive-eos";
    const bool adaptive = mode != "--recursive-paths";
    constexpr std::size_t budget = 12;
    auto length = budget;
    if (early_eos)
        check(bool(std::cin >> length) && length >= 1 && length <= budget, "bad EOS length");
    Ids ids(length);
    for (int& id : ids) std::cin >> id;
    if (early_eos)
        check(std::find(ids.begin(), ids.end(), 2) == ids.end() - 1, "expected final EOS");
    std::array<std::array<int, 3>, 10> windows;
    for (auto& row : windows)
        for (int& id : row) std::cin >> id;
    check(bool(std::cin), "missing recursive panel");
    struct Script : kestrel::DepthController {
        std::string depths;
        std::size_t index = 0;
        std::size_t suggest(std::size_t) const noexcept override {
            return index < depths.size() ? depths[index] - '0' : 0;
        }
        void observe(kestrel::RoundCost) noexcept override { ++index; }
    } script;
    // LiveDraft outlives a request. The controller and target do not.
    TaggedDraft history;
    // Vary only the first prompt token, keeping every shifted ID identical.
    int prompt_tag = 1000;
    struct Cancelled {};
    while (std::cin >> std::ws && !std::cin.eof()) {
        ObservedCpu<budget> cpu;
        std::size_t stop = 0;
        if (retry) check(bool(std::cin >> stop), "missing retry stop");
        int first = prompt_tag, seed_ns = 100;
        prompt_tag = 3000 - prompt_tag;
        if (reset)
            check(bool(std::cin >> first >> seed_ns) && seed_ns > 0, "missing reset seed");
        std::array<int, 4> costs{};
        std::size_t proposal = 0;
        int write_ns = adaptive ? 100 : 1;
        if (adaptive) {
            for (int& ns : costs)
                check(bool(std::cin >> ns) && ns > 0, "missing recursive cost");
        } else {
            check(bool(std::cin >> script.depths), "missing recursive path");
        }
        script.index = 0;
        Ids cache;
        std::ostringstream physical;
        int consumed = TaggedDraft::prompt;
        history.rewind(0);
        history.tokens.push_back(first);
        for (int i = 1; i < consumed; ++i) history.tokens.push_back(1000 + i);
        if (adaptive) {
            write_ns = seed_ns;
            check(cold_controller(cpu.cpu), "warm CPU before reset seed");
        }
        std::ostringstream requests;
        std::size_t saved = 0, writes = 0, restores = 0, snapshots = 0, requests_made = 0;
        bool wrong = false;
        bench::ReplayTarget model{ids.front(), 262144, [&](int token) {
            StreamClock::current += std::chrono::nanoseconds(write_ns);
            ++writes;
            physical << cache.size() << ':' << token << ',';
            wrong |= token != ids.at(cache.size());
            cache.push_back(token);
            history.tokens.push_back(token);
            return wrong || cache.size() == ids.size() ? -1 : ids.at(cache.size());
        }, [&] { saved = cache.size(); ++snapshots; }, [&] {
            ++restores;
            cache.resize(saved);
            history.rewind(TaggedDraft::prompt + saved);
            wrong = false;
        }};
        model.batch = [&](auto tokens, auto emit) {
            for (int token : tokens) emit(model.consume(token));
        };
        // Enable phase counters on complete answers. The host clock is
        // synthetic, so the wall-clock phase durations aren't comparable.
        if (!early_eos && std::getenv("KESTREL_ROUND_TIMING")) model.synchronize = [] {};
        auto source = [&](std::size_t n) {
            ++requests_made;
            if (adaptive) write_ns = costs.at(proposal++);
            const auto& window = windows.at(cache.size() - 1);
            check(n <= window.size(), "recursive depth");
            Ids result(window.begin(), window.begin() + n);
            if (early_eos) {
                // Like LiveDraft, stop generating (and charging) at EOS.
                // Record the request before clipping, independently of the controller.
                const auto end = std::find(result.begin(), result.end(), 2);
                if (end != result.end()) result.erase(end + 1, result.end());
                requests << cache.size() << ':' << n << ':' << result.size() << ',';
                StreamClock::current += std::chrono::nanoseconds(10 * result.size());
            }
            history.verify(cache, n, window, result);
            return result;
        };
        auto committed = [&] {
            // A trial includes discarded rows, replay and correction. Only
            // after publishing the group can the next ordinary step begin.
            if (adaptive) write_ns = 100;
            check(!model.active && !wrong && consumed == 19 + int(cache.size()) &&
                  model.prediction == ids.at(cache.size()) &&
                  std::equal(cache.begin(), cache.end(), ids.begin()), "recursive commit");
            check(snapshots == requests_made && history.tokens.size() == std::size_t(consumed) &&
                  history.tokens.front() == first &&
                  std::equal(cache.begin(), cache.end(), history.tokens.begin() + TaggedDraft::prompt),
                  "draft commit or snapshot mismatch");
            // The rejection has been charged, but the current group has
            // not reached the caller. Cancel here or after a plain step.
            if (cooldown) {
                if (stop && cache.size() == stop) {
                    check(!cold_controller(cpu.cpu), "missed controller reuse in cooldown");
                    std::cerr << "next=" << cpu.suggest(3) << ' ';
                    throw Cancelled{};
                }
                return;
            }
            // Probe between groups, before replay_policy times its next
            // decision. The interrupted work must not train the controller.
            if (stop && cache.size() == 6) {
                const auto depth = kestrel::safe_depth(cpu, 3);
                check(depth == 3 && cpu.count == 3, "expected two all-hit rounds");
                bench::PolicyTarget trial{model, 2, reject_first_miss};
                model.interrupt_after = stop;
                try {
                    decode_round(trial, source, budget - 1 - cache.size(), depth, 2);
                    check(false, "missing recursive interruption");
                } catch (const bench::ReplayTarget::Interrupted&) {
                    model.require_ready();
                }
                check(cache.size() == 6 && !wrong && model.prediction == ids[6] &&
                      history.tokens.size() == std::size_t(consumed) &&
                      history.valid + 1 == history.tokens.size() &&
                      std::equal(cache.begin(), cache.end(), history.tokens.begin() + TaggedDraft::prompt),
                      "interrupted draft rewind");
                if (reset) throw Cancelled{};
                --proposal; // Retry the same window at the same per-write rate.
                write_ns = 100;
                stop = 0;
            }
        };
        auto& controller = adaptive ? static_cast<kestrel::DepthController&>(cpu) : script;
        try {
            bench::replay_policy<StreamClock>(model, controller, {}, "cpu", 3, budget,
                                              2, consumed, std::nullopt, source, committed,
                                              false, reject_first_miss);
            check(!stop && (adaptive || script.index == script.depths.size()) &&
                  cache.size() + 1 == length, "recursive length");
        } catch (const Cancelled&) {
            // Do not complete or retry this answer before resetting. Its
            // already published prefix has no terminal newline.
            std::cerr << "cancelled=" << stop << ' ';
        }
        if (early_eos || (adaptive && model.synchronize)) {
            check(cpu.count <= cpu.received.size(), "extra CPU observations");
            std::cerr << "observed=";
            for (std::size_t i = 0; i < cpu.count; ++i) {
                const auto& cost = cpu.received[i];
                std::cerr << cost.proposed << ':' << cost.accepted << ':' << cost.committed
                          << ':' << cost.elapsed.count() << ',';
            }
            if (early_eos) std::cerr << " requests=" << requests.str();
            std::cerr << ' ';
        }
        std::cerr << "writes=" << writes << " restores=" << restores
                  << " physical=" << physical.str() << '\n';
        if (!stop) check(model.ordinary() == ids.back() && cache == ids, "recursive continuation");
    }
}

// A recorded row can verify the next ID up to the first mismatch. No
// measured target state exists for the suffix of a wrong proposal here.
struct NanoReplay {
    std::span<const int> rows;
    std::size_t committed = 0;
    int vocab_size() const { return 262144; }
    bool can_verify_greedy() const { return true; }
    int ordinary() { throw std::runtime_error("unexpected replay fallback"); }
    struct Trial {
        NanoReplay& model;
        std::array<int, 4> ids;
        const auto& predictions() const { return ids; }
        void commit(std::size_t keep, std::optional<int> extra) {
            check(keep <= model.rows.size(), "replay commit outside window");
            if (extra) check(keep < model.rows.size() && *extra == model.rows[keep], "correction");
            model.committed = keep + extra.has_value();
        }
    };
    Trial stage(std::span<const int> input) {
        check(input.size() == rows.size(), "replay length");
        // The three-token budget excludes a bonus. Poison that unused row.
        return {*this, {rows[0], rows[1], rows[2], -1}};
    }
};

// EVD-087/088 use independently recorded single-step proposals at the
// correct history. Only rows through the first mismatch are causally valid.
void nano_windows(std::span<const int> draft, std::span<const int> target) {
    check(draft.size() >= 8 && target.size() == draft.size() + 1, "bad panel");
    std::array<int, 4> histogram{};
    int overcount = 0, late = 0;
    for (std::size_t i = 0; i + 3 <= draft.size(); ++i) {
        const auto proposals = draft.subspan(i, 3);
        const auto expected = target.subspan(i + 1, 3);
        NanoReplay model{expected};
        const auto round = decode_round(model, [&](auto) {
            return Ids(proposals.begin(), proposals.end());
        }, 3, 3, 2);
        const auto keep = round.accepted;
        check(round.tokens.size() == std::min(keep + 1, proposals.size()) &&
              round.tokens.size() == model.committed &&
              std::equal(round.tokens.begin(), round.tokens.end(), expected.begin()),
              "wrong Nano committed prefix");
        ++histogram.at(keep);
        int hits = 0;
        for (int j = 0; j < 3; ++j) hits += proposals[j] == expected[j];
        if (hits > int(keep)) ++overcount;
        late += hits - int(keep);
        if (i == 0 || (i >= 3 && i <= 5))
            check(keep == (i == 0 ? 3 : 5 - i), "anchor 18/21/22/23");
    }
    if (draft.size() == 371)
        check(histogram == std::array<int, 4>{107, 75, 49, 138} &&
              overcount == 150 && late == 199, "EVD-087 histogram");
    std::cout << "Nano recorded windows=" << draft.size()-2 << " prefix[0..3]=";
    for (auto n : histogram) std::cout << n << ' ';
    std::cout << "overcount=" << overcount << " late=" << late << '\n';
}
} // namespace

int main(int argc, char** argv) try {
    if (argc == 2 && (std::string_view(argv[1]) == "--interrupted-pairs" ||
                      std::string_view(argv[1]) == "--switch-pairs" ||
                      std::string_view(argv[1]) == "--switch-budget" ||
                      std::string_view(argv[1]) == "--switch-limit")) {
        interrupted_pairs(argv[1]);
        return 0;
    }
    if (argc == 2 && std::string_view(argv[1]) == "--eos-costs") {
        eos_costs();
        return 0;
    }
    const bool reject_first_miss = argc == 3 && std::string_view(argv[2]) == "--reject-first";
    if ((argc == 2 || reject_first_miss) &&
                     (std::string_view(argv[1]) == "--recursive-paths" ||
                      std::string_view(argv[1]) == "--recursive-cpu" ||
                      std::string_view(argv[1]) == "--recursive-eos" ||
                      std::string_view(argv[1]) == "--recursive-retry" ||
                      std::string_view(argv[1]) == "--recursive-cooldown" ||
                      std::string_view(argv[1]) == "--recursive-reset")) {
        recursive_paths(argv[1], reject_first_miss);
        return 0;
    }
    if (argc == 2 && (std::string_view(argv[1]) == "--replay-paired" ||
                      std::string_view(argv[1]) == "--replay-tail")) {
        // Also accept short synthetic EOS controls. The driver pins the
        // recorded long panel independently before supplying it here.
        std::size_t size = 0;
        std::cin >> size;
        check(size >= 2 && size <= 372, "bad panel size");
        Ids draft(size - 1), target(size);
        for (auto& v : draft) std::cin >> v;
        for (auto& v : target) std::cin >> v;
        check(bool(std::cin), "incomplete panel");
        std::cin >> std::ws;
        check(std::cin.eof(), "extra panel data");
        const bool tail = std::string_view(argv[1]) == "--replay-tail";
        for (bool adaptive : {false, true})
            recorded_boundaries(draft, target, adaptive, true, tail);
        return 0;
    }
    if (argc == 2 && (std::string_view(argv[1]) == "--replay" ||
                      std::string_view(argv[1]) == "--replay-cpu")) {
        const bool adaptive = std::string_view(argv[1]) == "--replay-cpu";
        Ids draft(371), target(372);
        for (auto& v : draft) std::cin >> v;
        for (auto& v : target) std::cin >> v;
        check(bool(std::cin), "incomplete panel");
        std::cin >> std::ws;
        check(std::cin.eof(), "extra panel data");
        nano_windows(draft, target);
        recorded_boundaries(draft, target, adaptive);
        if (!adaptive) {
            recorded_interruptions(draft, target);
            recorded_interruptions(draft, target, true);
            recorded_stream_failures(draft, target);
            recorded_stream_failures(draft, target, true);
            check(draft.back() == 2, "unexpected recorded EOS proposal");
            draft.back() = 3;
            recorded_stream_failures(draft, target, false, true);
            recorded_stream_failures(draft, target, true, true);
        }
        std::cout << "recorded budgets=1..373,1024 "
                  << (adaptive ? "CPU" : "depths=0..3") << " line+stream continuation=ok\n";
        return 0;
    }
    check(argc == 1, "unexpected arguments");
    nano_windows(Ids{1073, 2731, 14852, 1376, 3236, 1418, 1063, 1418, 1097, 1419, 4784},
                 Ids{34, 1073, 2731, 14852, 1376, 3236, 6040, 3515, 1418, 1097, 1419, 4784});
    equivalence();
    controller();
    boundaries();
    failures();
    first_rejection_boundaries();
    replay_failures();
    ordinary_failures();
    partial_sync_failures();
    batch_boundaries();
    timing_boundaries();
    answer_boundary();
    commit_stream();
    cpu_stream();
    replay_eos();
    recorded_interruptions({1073, 1001, 35, 2}, {34, 1073, 1000, 35, 2});
    recorded_interruptions({1073, 1001, 35, 2}, {34, 1073, 1000, 35, 2}, true);
    recorded_stream_failures({1073, 1001, 35, 2}, {34, 1073, 1000, 35, 2});
    recorded_stream_failures({1074, 1001, 35, 2}, {34, 1073, 1000, 35, 2}, true);
    for (bool early : {false, true})
        recorded_stream_failures({1074, 1000, 35, 3}, {34, 1073, 1000, 35, 2}, early, true);
    recorded_boundaries({1073, 1001, 35, 1002, 2}, {34, 1073, 1000, 35, 1002, 2}, false);
    // At depth two the last trial accepts both 35 and EOS, then replays 35.
    recorded_boundaries({1073, 1001, 35, 2}, {34, 1073, 1000, 35, 2}, true);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
