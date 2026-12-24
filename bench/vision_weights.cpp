#include "vision_weights.hpp"

#include <exception>
#include <utility>

namespace vision {
namespace {
using device::check;
std::size_t available() {
    std::size_t free, total;
    check(cudaMemGetInfo(&free, &total));
    return free;
}

struct Completion {
    cudaEvent_t event{};
    Completion() { check(cudaEventCreateWithFlags(&event, cudaEventDisableTiming)); }
    ~Completion() { cudaEventDestroy(event); }
    Completion(const Completion&) = delete;
};
} // namespace

Weights::Weights(const kestrel::Checkpoint& cp, Budget limits, Reader source, Lookup lookup)
    : checkpoint(cp), budget(limits), reader(std::move(source)), resident(std::move(lookup)) {
    if (reader && resident) throw std::invalid_argument("conflicting vision weight sources");
}

void Weights::load() {
    const auto before = available();
    if (before < budget.protected_free ||
        (!resident && (budget.ceiling < payload || budget.ceiling > before - budget.protected_free)))
        throw std::length_error("insufficient vision budget");

    Views pending;
    std::size_t bytes = 0, encoder = 0;
    for (const auto& [name, tensor] : checkpoint.tensors()) {
        const auto family = name.substr(0, name.find('.'));
        if (family != "vision_encoder" && family != "patch_merger" &&
            family != "vision_language_adapter" && family != "pre_mm_projector_norm") continue;
        if (tensor.dtype != "BF16" || !tensor.size || tensor.size > payload - bytes)
            throw std::runtime_error("unexpected vision tensor: " + name);
        pending.emplace(name, View{nullptr, tensor.size});
        bytes += tensor.size;
        if (family == "vision_encoder") encoder += tensor.size;
    }
    if (pending.size() != 276 || bytes != payload || encoder != 3'274'215'424ULL)
        throw std::runtime_error("incomplete Nano vision group");

    std::unique_ptr<device::Buffer> block;
    if (resident) {
        for (auto& [name, target] : pending) {
            target.data = resident(name);
            if (!target.data) throw std::runtime_error("missing resident vision tensor: " + name);
        }
    } else {
        block = std::make_unique<device::Buffer>(payload);
        const auto after = available();
        if (after < before - budget.ceiling || after < budget.protected_free)
            throw std::length_error("vision allocation exceeds reservation");
        auto* dest = block->ptr;
        for (auto& [name, target] : pending) {
            auto data = reader ? reader(name) : checkpoint.read(name);
            if (data.size() != target.bytes) throw std::runtime_error("short vision read: " + name);
            target.data = dest;
            check(cudaMemcpy(dest, data.data(), data.size(), cudaMemcpyHostToDevice));
            dest += data.size();
        }
    }
    // The whole group must coexist, including the earliest writes. A check
    // immediately after each copy cannot catch later overwrites.
    for (const auto& [name, target] : pending) {
        kestrel::Bytes mirror(target.bytes);
        check(cudaMemcpy(mirror.data(), target.data, target.bytes, cudaMemcpyDeviceToHost));
        if (mirror != checkpoint.read(name))
            throw std::runtime_error("vision readback mismatch: " + name);
    }
    storage = std::move(block);
    views.swap(pending);
}

void Weights::use(cudaStream_t stream, const std::function<void(const Views&)>& submit) {
    Completion completion;
    {
        std::lock_guard lock(mutex);
        if (failed) throw std::runtime_error("vision stream failed to drain");
        if (!users) load();
        ++users;
    }
    std::exception_ptr error;
    try {
        submit(views);
    } catch (...) {
        error = std::current_exception();
    }

    // Hold the lock during the last drain so new arrivals cannot observe
    // pointers that are about to be retired.
    auto status = cudaEventRecord(completion.event, stream);
    std::unique_lock lock(mutex);
    if (users > 1) lock.unlock();
    if (status == cudaSuccess) status = cudaEventSynchronize(completion.event);
    const auto drained = status == cudaSuccess ? cudaSuccess : cudaStreamSynchronize(stream);
    if (!lock.owns_lock()) lock.lock();
    if (drained != cudaSuccess) failed = true;
    if (--users == 0 && !failed) {
        views.clear();
        storage.reset();
    }
    check(drained);
    check(status);
    if (error) std::rethrow_exception(error);
}
} // namespace vision
