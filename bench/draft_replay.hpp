#pragma once

#include "draft_controller.hpp"
#include "speculative.hpp"

#include <iostream>
#include <string_view>

namespace bench {
// Single-request diagnostic. The recorded proposal source is a lookup, not
// an online MTP call. GPU rows are evaluated serially inside one trial.
struct ReplayTarget {
    int prediction, vocabulary;
    std::function<int(int)> consume;
    std::function<void()> save, restore;
    bool can_verify_greedy() const { return true; }
    int vocab_size() const { return vocabulary; }
    int ordinary() {
        const int id = prediction;
        prediction = consume(id);
        return id;
    }
    struct Trial {
        ReplayTarget& target;
        std::span<const int> input;
        std::vector<int> output;
        const auto& predictions() const { return output; }
        void commit(std::size_t keep, std::optional<int> extra) {
            if (keep < input.size()) {
                target.restore();
                for (int id : input.first(keep)) target.consume(id);
            }
            target.prediction = extra ? target.consume(*extra) : output[keep];
        }
    };
    Trial stage(std::span<const int> input) {
        save();
        Trial trial{*this, input, {prediction}};
        for (int id : input) trial.output.push_back(consume(id));
        return trial;
    }
};

inline void replay_policy(ReplayTarget& target, kestrel::DepthController& controller,
                          std::span<const int> ids,
                          std::string_view policy, std::size_t cap,
                          std::size_t count, int eos, int& consumed,
                          std::optional<std::size_t> anchor = std::nullopt) {
    using Clock = std::chrono::steady_clock;
    using Ns = std::chrono::nanoseconds;
    const auto start = Clock::now();
    std::vector<int> answer;
    answer.reserve(count);
    Ns decisions{};
    std::size_t proposed = 0, accepted = 0;
    std::vector<std::size_t> depths;
    // The first target prediction seeds MTP. The last ID, as in --image-answer,
    // is returned without consuming another KV row.
    while (answer.size() + 1 < count && target.prediction != eos) {
        // A recursive sequence is valid only at its original seed. Never
        // recycle the suffix after rejection as a fresh proposal.
        const auto pos = anchor ? (answer.size() == *anchor + 1 ? 0 : ids.size())
                                : (answer.empty() ? ids.size() : answer.size() - 1);
        const auto remaining = count - 1 - answer.size();
        const auto limit = pos < ids.size() ? std::min({remaining, cap, ids.size() - pos}) : 0;
        const auto before = Clock::now();
        std::size_t depth = 0;
        if (anchor || policy == "fixed") depth = limit;
        if (policy == "cpu") depth = kestrel::safe_depth(controller, limit);
        const auto decided = Clock::now();
        const auto round = kestrel::decode_round(target, [&](std::size_t n) {
            const auto prefix = ids.subspan(pos, n);
            return std::vector<int>(prefix.begin(), prefix.end());
        }, remaining, depth, eos);
        const auto verified = Clock::now();
        if (policy == "cpu") {
            controller.observe({round.proposed, round.accepted, round.tokens.size(),
                                std::chrono::duration_cast<Ns>(verified - before)});
            decisions += std::chrono::duration_cast<Ns>((decided - before) + (Clock::now() - verified));
        }
        depths.push_back(depth);
        proposed += round.proposed;
        accepted += round.accepted;
        consumed += int(round.tokens.size());
        answer.insert(answer.end(), round.tokens.begin(), round.tokens.end());
        if (answer.back() == eos) break;
    }
    if (answer.empty() || answer.back() != eos) answer.push_back(target.prediction);
    const auto elapsed = std::chrono::duration_cast<Ns>(Clock::now() - start);
    std::cerr << "policy=" << policy << " decode_ns=" << elapsed.count()
              << " decision_ns=" << decisions.count() << " calls=" << depths.size()
              << " proposed=" << proposed << " accepted=" << accepted << " depths=";
    for (auto depth : depths) std::cerr << depth << ',';
    std::cerr << '\n';
    for (std::size_t i = 0; i < answer.size(); ++i)
        std::cout << answer[i] << (i + 1 == answer.size() ? '\n' : ' ');
}
} // namespace bench
