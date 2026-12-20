#pragma once

#include "checkpoint.hpp"
#include "device.hpp"

#include <functional>
#include <memory>
#include <mutex>

namespace vision {
struct View {
    const std::uint8_t* data;
    std::size_t bytes;
};
using Views = std::map<std::string, View>;

// One SM120 device, one immutable checkpoint (must outlive this object).
// The caller reserves the ceiling separately from other outstanding commitments.
class Weights {
public:
    static constexpr std::size_t payload = 3'339'231'232ULL;
    struct Budget {
        std::size_t ceiling;
        std::size_t protected_free;
    };
    using Reader = std::function<kestrel::Bytes(const std::string&)>;
    Weights(const kestrel::Checkpoint&, Budget, Reader upload_source = {});

    // Submit only to this stream. Do not retain views after the callback.
    // Concurrent calls share one verified copy. Return waits for device use,
    // including work submitted before an exception or cancellation.
    void use(cudaStream_t stream, const std::function<void(const Views&)>& submit);

private:
    const kestrel::Checkpoint& checkpoint;
    Budget budget;
    Reader reader;
    std::mutex mutex;
    std::unique_ptr<device::Buffer> storage;
    Views views;
    std::size_t users = 0;
    bool failed = false;

    void load();
};
} // namespace vision
