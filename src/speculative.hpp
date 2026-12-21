#pragma once

#include <algorithm>
#include <cstddef>
#include <functional>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

namespace kestrel {

// A source builds a disposable branch from the last committed prefix. It can
// decline by returning no tokens. Never advance persistent state here.
using DraftSource = std::function<std::vector<int>(std::size_t limit)>;

struct DecodeRound {
    std::vector<int> tokens;
    std::size_t proposed = 0;
    std::size_t accepted = 0;
};

// predictions[0] is the next ID at the committed boundary. The last ID is
// the bonus after the whole draft. After a mismatch all later rows are stale.
inline std::size_t greedy_prefix(std::span<const int> draft,
                                 std::span<const int> predictions) {
    if (predictions.empty() || predictions.size() - 1 != draft.size())
        throw std::invalid_argument("expected one prediction per proposal plus a bonus");
    std::size_t keep = 0;
    while (keep < draft.size() && draft[keep] == predictions[keep]) ++keep;
    return keep;
}

// The target owns its decoding policy and state. stage() runs one causal
// batch in isolation. The returned trial exposes predictions() and atomically
// commits a prefix plus an optional replacement/bonus. Destruction discards
// uncommitted state, including on errors. ordinary() commits one normal step.
template<class Target>
DecodeRound decode_round(Target& target, const DraftSource& source,
                         std::size_t remaining, std::size_t draft_limit,
                         std::optional<int> eos = std::nullopt) {
    if (remaining == 0) return {};
    if (!source || !draft_limit || !target.can_verify_greedy())
        return {{target.ordinary()}};

    const auto limit = std::min(remaining, draft_limit);
    auto draft = source(limit);
    if (draft.empty()) return {{target.ordinary()}};
    if (draft.size() > limit)
        throw std::invalid_argument("draft exceeds requested length");
    if (eos) {
        const auto stop = std::find(draft.begin(), draft.end(), *eos);
        if (stop != draft.end()) draft.erase(stop + 1, draft.end());
    }
    const auto valid = [&](int id) { return id >= 0 && id < target.vocab_size(); };
    if (!std::all_of(draft.begin(), draft.end(), valid))
        throw std::invalid_argument("draft token outside target vocabulary");

    // A target that already knows the next greedy ID can reject the
    // entire draft without evaluating it. Still open a transaction for
    // the correction. A zero-input trial must return its boundary ID.
    std::span<const int> inputs(draft);
    if constexpr (requires { target.can_reject_first(draft.front()); }) {
        if (target.can_reject_first(draft.front())) inputs = {};
    }
    auto trial = target.stage(inputs);
    const auto& predictions = trial.predictions();
    const auto keep = greedy_prefix(inputs, predictions);
    if (inputs.empty() && predictions[0] == draft.front())
        throw std::logic_error("first rejection contradicts committed prediction");
    // Keep the entire input alive until the trial has finished consuming it.
    DecodeRound result{{draft.begin(), draft.begin() + keep}, draft.size(), keep};
    std::optional<int> next;
    if (keep < remaining && (!keep || draft[keep - 1] != eos)) {
        next = predictions[keep];
        if (!valid(*next)) throw std::runtime_error("invalid target prediction");
        result.tokens.push_back(*next);
    }
    trial.commit(keep, next);
    return result;
}

} // namespace kestrel
