#pragma once
#include "native.hpp"
#include "resident.hpp"
#include "device.hpp"
#include <cstring>

namespace sm120_native {
using namespace kestrel::native;

// Adapt to a device descriptor table, not a second packed weight allocation.
// Entries borrow from the immutable resident buffer for the full session.
class Table {
    device::Buffer storage{table_bytes};
public:
    const Expert* at(unsigned slot) const {
        if (slot >= routed_layers) throw std::out_of_range("Native layer");
        return reinterpret_cast<const Expert*>(storage.ptr) + slot * expert_count;
    }
    Table(const kestrel::Checkpoint& cp, const device::Resident& resident) {
        std::vector<Expert> entries;
        entries.reserve(routed_layers * expert_count);
        const auto& pattern = cp.layer_pattern();
        for (size_t pos = 1; pos < pattern.size(); ++pos) {
            if (pattern[pos] != 'E') continue;
            const auto prefix = "layers." + std::to_string(pos-1) + ".experts.";
            for (unsigned id = 0; id < expert_count; ++id) {
                auto view = [&](Projection p) {
                    const auto name = prefix + std::to_string(id) +
                        (p == Projection::expand ? ".w1.weight" : ".w2.weight");
                    const auto& w = cp.at(name);
                    validate_pair(name, p, w, cp.at(w.scale));
                    return ExpertView{resident.at(name), resident.at(w.scale)};
                };
                entries.push_back({view(Projection::expand),view(Projection::reduce)});
            }
        }
        if (entries.size() * sizeof(Expert) != table_bytes)
            throw std::runtime_error("incomplete expert table");
        device::check(cudaMemcpy(storage.ptr, entries.data(), table_bytes, cudaMemcpyHostToDevice));
    }

    size_t audit(const kestrel::Checkpoint& cp, const device::Resident& resident) const {
        std::vector<Expert> copy(routed_layers * expert_count);
        device::check(cudaMemcpy(copy.data(), storage.ptr, table_bytes, cudaMemcpyDeviceToHost));
        // Walk in execution order. Check every descriptor and round-trip two
        // boundary experts' actual bytes independently from the checkpoint.
        size_t bytes = table_bytes;
        unsigned slot = 0;
        for (int layer = 0; layer < 71; ++layer) {
            if (cp.layer_pattern().at(layer+1) != 'E') continue;
            for (unsigned id = 0; id < expert_count; ++id) {
                const auto& entry = copy.at(slot*expert_count + id);
                for (int p : {1,2}) {
                    const auto name = "layers." + std::to_string(layer) + ".experts." +
                                      std::to_string(id) + ".w" + std::to_string(p) + ".weight";
                    auto check = [&](const std::string& key, const std::uint8_t* ptr) {
                        if (ptr != resident.at(key)) throw std::runtime_error("bad view: "+key);
                        if ((slot == 0 && id == 0) ||
                            (slot+1 == routed_layers && id+1 == expert_count)) {
                            auto original = cp.read(key);
                            kestrel::Bytes actual(original.size());
                            device::check(cudaMemcpy(actual.data(), ptr, actual.size(), cudaMemcpyDeviceToHost));
                            bytes += actual.size();
                            if (actual != original) throw std::runtime_error("weight mismatch: "+key);
                        }
                    };
                    auto v = p == 1 ? entry.expand : entry.reduce;
                    check(name, v.packed);
                    check(name+"_scale", v.scales);
                }
            }
            ++slot;
        }
        if (slot != routed_layers) throw std::runtime_error("invalid table depth");
        return bytes;
    }
};
} // namespace sm120_native
