// Linked only into the SM120 interleaving test. The text session is live,
// with its KV and recurrent state at the last acknowledged position.
#include "vision_weights.hpp"

#include <algorithm>
#include <iostream>

namespace {
std::size_t available() {
    std::size_t free, total;
    device::check(cudaMemGetInfo(&free, &total));
    return free;
}
struct Cancelled {};
} // namespace

void test_vision_between_tokens(const kestrel::Checkpoint& cp, int step) {
    // Measured single allocation on the pinned RTX PRO 5000. Protect all
    // remaining free memory, including room for the as-yet unused MTP group.
    constexpr std::size_t ceiling = 3'340'763'136ULL;
    constexpr std::size_t mtp_payload = 1'878'470'656ULL;
    device::Buffer sample(64);
    const auto base = available();
    if (base < ceiling + mtp_payload) throw std::runtime_error("insufficient trial headroom");
    const auto floor = base - ceiling + (step == 0);
    vision::Weights weights(cp, {ceiling, floor});
    std::string name;
    std::size_t debit = 0;
    try {
        weights.use(nullptr, [&](const vision::Views& views) {
            const auto free = available();
            if (!step || free < floor || free >= base)
                throw std::runtime_error("invalid vision admission");
            debit = base - free;
            const auto& [key, view] = *views.rbegin();
            if (view.bytes < 64) throw std::runtime_error("unexpected sample size");
            name = key;
            device::check(cudaMemcpyAsync(sample.ptr, view.data, 64, cudaMemcpyDeviceToDevice));
            if (step == 1) throw Cancelled{};
        });
        if (step != 2) throw std::runtime_error("expected refusal or cancellation");
    } catch (const std::length_error& e) {
        if (step != 0 || std::string(e.what()) != "insufficient vision budget") throw;
    } catch (const Cancelled&) {
        if (step != 1) throw;
    }
    if (step) {
        const auto expected = cp.read(name);
        kestrel::Bytes actual(64);
        device::check(cudaMemcpy(actual.data(), sample.ptr, actual.size(), cudaMemcpyDeviceToHost));
        if (!std::equal(actual.begin(), actual.end(), expected.begin()))
            throw std::runtime_error("vision consumer output changed");
    }
    if (available() != base) throw std::runtime_error("vision debit survived text boundary");
    std::cerr << "vision step=" << step << " base=" << base << " floor=" << floor
              << " debit=" << debit << " restored=" << available() << '\n';
}
