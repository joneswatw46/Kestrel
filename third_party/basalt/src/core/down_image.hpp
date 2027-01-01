#pragma once

#include "basalt/platform/file.hpp"

#include <cstdint>
#include <memory>
#include <string>

namespace basalt::core {

// One optional derived image of a complete, uniform RAM layer. Keep [up | down]
// interleaved so a hit replaces exactly the same aligned reads in the load plan.
// The engine's canonical row-major image remains the source of truth.
class DownImage {
public:
    DownImage(const std::string& source, int fd, const std::string& identity, int layer,
              uint64_t offset, int experts, int width, int hidden, uint64_t stride);

    const std::shared_ptr<const platform::OpenedFile>& file() const { return file_; }

    // Called once after all pieces have landed and before registration or seed.
    // Cache failures are recoverable. A failed source read is fatal.
    bool prepare(uint8_t* data);

private:
    std::string path_, identity_, receipt_;
    int source_;
    uint64_t offset_;
    int experts_, width_, hidden_;
    uint64_t stride_;
    std::shared_ptr<const platform::OpenedFile> file_;

    bool publish(const uint8_t* data, const std::string& digest) const;
};

}  // namespace basalt::core
