#pragma once
#include "fp8_scales.hpp"

#include <stdexcept>
#include <string>

namespace device {
// Keep the native, linear MXFP4 scales consumed by expert_project.
// The sink must finish consuming each borrowed chunk before returning.
inline void upload_resident(const auto& cp, const auto& layout, auto copy) {
    // The checkpoint map is keyed by name. Follow the validated shard/offset order.
    const auto& tensors = cp.tensors();
    const auto order = layout.source_order();
    if (order.size() != tensors.size())
        throw std::runtime_error("resident tensor count mismatch");
    for (const auto& name : order) {
        const auto& tensor = tensors.at(name);
        const auto base = layout.offset(name);
        if (base > layout.bytes || !tensor.size || tensor.size > layout.bytes - base)
            throw std::runtime_error("resident tensor out of bounds: " + name);
        std::uint64_t done = 0;
        cp.read_chunks(name, std::size_t{4} << 20,
            [&](std::uint64_t offset, std::span<const std::uint8_t> piece) {
                if (offset != done || piece.empty() || piece.size() > tensor.size - done)
                    throw std::runtime_error("invalid resident chunk: " + name);
                if (name.ends_with(".qscale_weight") &&
                    (tensor.dtype != "F32" || !bench::valid_fp8_scales(piece)))
                    throw std::runtime_error("invalid FP8 scale value: " + name);
                if (name.ends_with(".router_biases") &&
                    (tensor.dtype != "F32" || !bench::valid_f32_values(piece, [](float) { return true; })))
                    throw std::runtime_error("invalid router bias: " + name);
                copy(base + offset, piece);
                done += piece.size();
            });
        if (done != tensor.size) throw std::runtime_error("incomplete resident tensor: " + name);
    }
}
} // namespace device

#if defined(__CUDACC__) || defined(__CUDA__)
#include "device.hpp"
#include "resident_layout.hpp"

namespace device {
// The immutable layout must be built from cp and outlive all resident views.
class Resident {
    const bench::ResidentLayout& layout;
    Buffer storage;
public:
    Resident(const kestrel::Checkpoint& cp, const bench::ResidentLayout& plan)
        : layout(plan), storage(plan.bytes) {
        upload_resident(cp, layout, [&](std::uint64_t offset, std::span<const std::uint8_t> piece) {
            check(cudaMemcpy(storage.ptr + offset, piece.data(), piece.size(), cudaMemcpyHostToDevice));
        });
    }
    Resident(const kestrel::Checkpoint&, bench::ResidentLayout&&) = delete;

    const std::uint8_t* at(const std::string& name) const {
        return storage.ptr + layout.offset(name);
    }
};
} // namespace device
#endif
