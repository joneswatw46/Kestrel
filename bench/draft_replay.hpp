#pragma once

#include "draft_controller.hpp"
#include "speculative.hpp"

#include <cstdlib>
#include <exception>
#include <iostream>
#include <string_view>
#include <utility>

namespace bench {
// Cross-anchor cancellation only. Keep the limits received at the source,
// since an early EOS can make different requests produce identical rows.
struct DraftRequests {
    std::vector<std::size_t> depths;
    void print(std::size_t request) const {
        std::cerr << "draft_requests=" << request << " limits=";
        for (auto depth : depths) std::cerr << depth << ',';
        std::cerr << '\n';
    }
};

// Draft row p uses target state p with token p+1. The caller owns the
// tensors. Share the cursor and source selection with the host replay.
struct DraftHistory {
    std::vector<int> tokens;
    std::size_t valid = 0;

    void rewind(std::size_t keep) {
        if (keep > tokens.size()) throw std::logic_error("missing target history");
        tokens.resize(keep);
        valid = std::min(valid, keep ? keep - 1 : 0);
    }

    template<class Append, class Step>
    std::vector<int> generate(std::size_t depth, int eos, Append append, Step step) {
        if (tokens.size() < 2 || !depth) throw std::out_of_range("invalid live draft window");
        const auto seed = tokens.size() - 2;
        for (; valid < seed; ++valid)
            append(valid, tokens[valid + 1]);
        std::vector<int> ids;
        ids.reserve(depth);
        int token = tokens.back();
        for (std::size_t i = 0; i < depth; ++i) {
            token = step(seed + i, token, i != 0);
            ids.push_back(token);
            if (token == eos) break;
        }
        // Even a correct recursive prediction used a different hidden state.
        valid = seed + 1;
        return ids;
    }
};

// One request. Batch and ordinary steps share the same rollback boundary.
struct ReplayTarget {
    int prediction, vocabulary;
    std::function<int(int)> consume;
    std::function<void()> save, restore;
    // The device has one snapshot. Never overwrite it during an open trial
    // or reuse a cache after an unprotected write or restoration failed.
    bool active = false;
    std::exception_ptr state_error{};
    using Emit = std::function<void(int)>;
    std::function<void(std::span<const int>, const Emit&)> batch{};
    std::size_t batch_calls = 0, batch_rows = 0;
    // Optional, per request. Count completed rows (operations for snapshots).
    // In particular a device-to-device copy can return before it finishes.
    struct Phase {
        std::size_t count = 0;
        std::chrono::nanoseconds elapsed{};
        void print(std::string_view name) const {
            std::cerr << ' ' << name << "_count=" << count
                      << ' ' << name << "_ns=" << elapsed.count();
        }
    };
    std::function<void()> synchronize{};
    Phase plain{}, snapshot{}, stage_rows{}, rollback{}, replay{}, correction{}, bonus{};
    template<class F>
    void measure(Phase& phase, std::size_t count, F&& action) {
        if (!synchronize) return action();
        using Clock = std::chrono::steady_clock;
        const auto begin = Clock::now();
        action();
        synchronize();
        phase.elapsed += std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - begin);
        phase.count += count;
    }
    struct Interrupted {};
    std::size_t interrupt_after = 0;
    // Identical prompts on either side of reset produce identical counters.
    // Only the indexed diagnostic adds the request ordinal to both records.
    std::size_t request = 0;
    void print_trial_request() const {
        const auto* mode = std::getenv("KESTREL_INTERRUPT_TRIALS");
        if (mode && std::string_view(mode) == "indexed")
            std::cerr << " request=" << request;
    }
    void wrote() {
        if (interrupt_after && !--interrupt_after) throw Interrupted{};
    }
    void require_ready() const {
        if (state_error) std::rethrow_exception(state_error);
        if (active) throw std::logic_error("trial already active");
    }
    bool can_verify_greedy() const { require_ready(); return true; }
    int vocab_size() const { return vocabulary; }
    int ordinary() {
        require_ready();
        const int id = prediction;
        try {
            measure(plain, 1, [&] { prediction = consume(id); });
        } catch (...) {
            // No snapshot covers an ordinary step. Either consume or its
            // synchronization may fail after the cache has already advanced.
            state_error = std::current_exception();
            throw;
        }
        return id;
    }
    class Trial {
        ReplayTarget& target;
        std::span<const int> input;
        std::vector<int> output;
        bool pending = true;

        void finish() noexcept {
            pending = false;
            target.active = false;
        }
        void rewind() {
            try {
                target.measure(target.rollback, 1, target.restore);
            } catch (...) {
                target.state_error = std::current_exception();
                finish();
                throw;
            }
        }
        void discard() noexcept {
            if (!pending) return;
            try {
                rewind();
                finish();
            } catch (...) {
                // rewind recorded the failure. Preserve any original exception.
            }
        }
    public:
        Trial(ReplayTarget& owner, std::span<const int> ids)
            : target(owner), input(ids), output{owner.prediction} {
            target.require_ready();
            output.reserve(input.size() + 1);
            target.measure(target.snapshot, 1, target.save);
            target.active = true;
            try {
                const auto emit = [&](int next) {
                    output.push_back(next);
                    target.wrote();
                };
                if (target.batch && input.size() > 1) {
                    target.measure(target.stage_rows, input.size(), [&] { target.batch(input, emit); });
                    if (output.size() != input.size() + 1)
                        throw std::logic_error("incomplete target batch");
                    ++target.batch_calls;
                    target.batch_rows += input.size();
                } else {
                    for (int id : input)
                        target.measure(target.stage_rows, 1, [&] { emit(target.consume(id)); });
                }
            } catch (...) {
                discard(); // A failed constructor has no Trial destructor.
                throw;
            }
        }
        Trial(const Trial&) = delete;
        Trial& operator=(const Trial&) = delete;
        ~Trial() { discard(); }
        const auto& predictions() const { return output; }
        void commit(std::size_t keep, std::optional<int> extra) {
            if (!pending) throw std::logic_error("trial already closed");
            try {
                if (keep > input.size()) throw std::out_of_range("trial prefix");
                if (keep < input.size()) {
                    rewind();
                    for (int id : input.first(keep)) {
                        target.measure(target.replay, 1, [&] { target.consume(id); });
                        target.wrote();
                    }
                }
                int next = output[keep];
                if (extra) {
                    // A zero-row trial only commits a first-token correction.
                    const bool correcting = input.empty() || keep < input.size();
                    auto& phase = correcting ? target.correction : target.bonus;
                    target.measure(phase, 1, [&] { next = target.consume(*extra); });
                    target.wrote();
                }
                target.prediction = next;
                finish();
            } catch (...) {
                discard();
                throw;
            }
        }
    };
    Trial stage(std::span<const int> input) {
        return Trial(*this, input);
    }
};

// Nano returns the terminal prediction without advancing the target or
// draft history. Keep decode_round's published IDs and acceptance counts.
struct PolicyTarget {
    ReplayTarget& target;
    int eos;
    bool reject_first_miss = false;
    bool can_reject_first(int id) const {
        return reject_first_miss && id != target.prediction;
    }
    int vocab_size() const { return target.vocab_size(); }
    bool can_verify_greedy() const { return target.can_verify_greedy(); }
    int ordinary() { return target.ordinary(); }
    struct Trial {
        ReplayTarget::Trial rows;
        int eos;
        const auto& predictions() const { return rows.predictions(); }
        std::size_t consumed_prefix(std::size_t keep) const {
            return keep && predictions()[keep - 1] == eos ? keep - 1 : keep;
        }
        void commit(std::size_t keep, std::optional<int> extra) {
            // An accepted EOS is already staged. Rewind and replay only
            // its prefix. A correction or bonus EOS has not been written.
            if (extra == eos) extra.reset();
            rows.commit(consumed_prefix(keep), extra);
        }
    };
    Trial stage(std::span<const int> ids) { return {target.stage(ids), eos}; }
};

// Diagnostic only. Exercise every completed write in the same anchored
// trial, including the replay and correction, before the real commit.
inline bool interrupt_trials(ReplayTarget& target, const kestrel::DraftSource& source,
                             std::size_t depth, std::size_t remaining, int eos) {
    PolicyTarget policy{target, eos};
    const auto limit = std::min(depth, remaining);
    if (!limit) return false;
    auto draft = source(limit);
    if (draft.empty()) return false;
    if (draft.size() > limit) throw std::invalid_argument("draft exceeds requested length");
    const auto terminal = std::find(draft.begin(), draft.end(), eos);
    if (terminal != draft.end()) draft.erase(terminal + 1, draft.end());
    std::size_t writes = draft.size();
    {
        auto trial = policy.stage(draft);
        const auto keep = trial.consumed_prefix(kestrel::greedy_prefix(draft, trial.predictions()));
        if (keep < draft.size()) writes += keep;
        if (keep < remaining && trial.predictions()[keep] != eos) ++writes;
    } // Discard without committing.
    target.require_ready();
    for (std::size_t stop = 1; stop <= writes; ++stop) {
        target.interrupt_after = stop;
        try {
            kestrel::decode_round(policy, source, remaining, depth, eos);
            throw std::runtime_error("trial interruption not reached");
        } catch (const ReplayTarget::Interrupted&) {
            target.require_ready();
        } catch (...) {
            target.interrupt_after = 0;
            throw;
        }
    }
    std::cerr << "discarded=1 interrupted=" << writes;
    target.print_trial_request();
    std::cerr << '\n';
    return true;
}

template<class Clock = std::chrono::steady_clock>
inline void replay_policy(ReplayTarget& target, kestrel::DepthController& controller,
                          std::span<const int> ids,
                          std::string_view policy, std::size_t cap,
                          std::size_t count, int eos, int& consumed,
                          std::optional<std::size_t> anchor = std::nullopt,
                          const kestrel::DraftSource& live = {},
                          const std::function<void()>& finish_group = {},
                          bool cancel_after_trials = false,
                          bool reject_first_miss = false) {
    using Ns = std::chrono::nanoseconds;
    target.require_ready();
    if (cancel_after_trials && (!anchor || !live || finish_group || target.request ||
                               !std::getenv("KESTREL_INTERRUPT_TRIALS")))
        throw std::invalid_argument("expected unstreamed first live trial");
    PolicyTarget model{target, eos, reject_first_miss};
    // Keep the exact controller inputs. Commit timestamps include flushing
    // and synchronization, so they cannot reconstruct these intervals.
    struct Decision {
        std::size_t limit, requested;
        kestrel::RoundCost cost;
    };
    const bool trace_cpu = policy == "cpu" && std::getenv("KESTREL_CPU_TRACE");
    std::vector<Decision> history;
    if (trace_cpu) history.reserve(count);
    const auto start = Clock::now();
    std::vector<int> answer;
    answer.reserve(count);
    Ns decisions{}, drafting{}, verification{};
    std::size_t proposed = 0, accepted = 0;
    std::vector<std::size_t> depths;
    std::vector<std::size_t> keeps;
    // Only a successful commit can publish IDs. A failed later round leaves
    // a prefix without a newline, never a second copy or a complete answer.
    std::vector<std::pair<std::size_t, Ns>> commits;
    std::size_t sent = 0;
    auto publish = [&](bool last) {
        if (finish_group) {
            finish_group();
            commits.emplace_back(answer.size(), std::chrono::duration_cast<Ns>(
                Clock::now().time_since_epoch()));
        }
        for (; sent < answer.size(); ++sent)
            std::cout << answer[sent] << (last && sent + 1 == answer.size() ? '\n' : ' ');
        std::cout.flush();
        if (!std::cout) throw std::runtime_error("policy output failed");
    };
    // The first target prediction seeds MTP. The last ID, as in --image-answer,
    // is returned without consuming another KV row.
    while (answer.size() + 1 < count && target.prediction != eos) {
        // A recursive sequence is valid only at its original seed. Never
        // recycle the suffix after rejection as a fresh proposal.
        const bool seeded = !answer.empty() && (!anchor || answer.size() == *anchor + 1);
        const auto pos = anchor || !seeded ? 0 : answer.size() - 1;
        const auto remaining = count - 1 - answer.size();
        const auto available = live ? remaining : ids.size() - std::min(pos, ids.size());
        const auto limit = seeded ? std::min({remaining, cap, available}) : 0;
        const auto before = Clock::now();
        std::size_t depth = 0;
        if (anchor || policy == "fixed") depth = limit;
        if (policy == "cpu") depth = kestrel::safe_depth(controller, limit);
        const auto decided = Clock::now();
        const kestrel::DraftSource source = [&](std::size_t n) {
            if (live) {
                const auto begin = Clock::now();
                auto draft = live(n);
                drafting += std::chrono::duration_cast<Ns>(Clock::now() - begin);
                return draft;
            }
            const auto prefix = ids.subspan(pos, n);
            return std::vector<int>(prefix.begin(), prefix.end());
        };
        // The timed interval also covers discarded and interrupted trials.
        // Subtract every live proposal in it from verification exactly once.
        const auto previous_draft = drafting;
        if (anchor && depth && std::getenv("KESTREL_INTERRUPT_TRIALS")) {
            const bool interrupted = interrupt_trials(target, source, depth, remaining, eos);
            // A cross-seed diagnostic resets directly from the last rollback.
            // Do not repair the cache by finishing this answer or expose its prefix.
            if (cancel_after_trials) {
                if (!interrupted) throw std::runtime_error("missing interruption draft");
                return;
            }
        }
        const auto round = kestrel::decode_round(model, source, remaining, depth, eos);
        const auto verified = Clock::now();
        if (round.proposed)
            verification += std::chrono::duration_cast<Ns>(verified - decided) - (drafting - previous_draft);
        if (policy == "cpu") {
            const kestrel::RoundCost cost{round.proposed, round.accepted, round.tokens.size(),
                                          std::chrono::duration_cast<Ns>(verified - before)};
            controller.observe(cost);
            decisions += std::chrono::duration_cast<Ns>((decided - before) + (Clock::now() - verified));
            if (trace_cpu) history.push_back({limit, depth, cost});
        }
        depths.push_back(round.proposed);
        if (target.synchronize) keeps.push_back(round.accepted);
        proposed += round.proposed;
        accepted += round.accepted;
        consumed += int(round.tokens.size()) - int(round.tokens.back() == eos);
        answer.insert(answer.end(), round.tokens.begin(), round.tokens.end());
        if (answer.back() == eos) break;
        // A terminal prediction needs no more work. Include it in this
        // round's final flush, even when it is an unconsumed EOS.
        if (finish_group && answer.size() + 1 < count && target.prediction != eos)
            publish(false);
    }
    if (cancel_after_trials) throw std::runtime_error("interruption anchor not reached");
    if (answer.empty() || answer.back() != eos) answer.push_back(target.prediction);
    const auto elapsed = std::chrono::duration_cast<Ns>(Clock::now() - start);
    if (finish_group) publish(true);
    std::cerr << "policy=" << policy << " decode_ns=" << elapsed.count()
              << " decision_ns=" << decisions.count() << " calls=" << depths.size()
              << " proposed=" << proposed << " accepted=" << accepted << " depths=";
    for (auto depth : depths) std::cerr << depth << ',';
    if (trace_cpu) {
        std::cerr << " cpu_rounds=";
        for (auto [limit, requested, cost] : history)
            std::cerr << limit << ':' << requested << ':' << cost.proposed << ':'
                      << cost.accepted << ':' << cost.committed << ':' << cost.elapsed.count() << ',';
    }
    if (target.synchronize) {
        std::cerr << " keeps=";
        for (auto keep : keeps) std::cerr << keep << ',';
        target.plain.print("plain");
        target.snapshot.print("snapshot");
        target.stage_rows.print("stage");
        target.rollback.print("rollback");
        target.replay.print("replay");
        target.correction.print("correction");
        target.bonus.print("bonus");
    }
    if (live) std::cerr << " draft_ns=" << drafting.count()
                        << " verify_ns=" << verification.count()
                        << " batch_calls=" << target.batch_calls
                        << " batch_rows=" << target.batch_rows;
    if (anchor) target.print_trial_request();
    if (finish_group) {
        std::cerr << " commits=";
        for (const auto& [end, stamp] : commits)
            std::cerr << end << ':' << stamp.count() << ',';
    }
    std::cerr << '\n';
    if (!finish_group) publish(true);
}
} // namespace bench
