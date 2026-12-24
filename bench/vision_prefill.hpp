#pragma once

#include "image_prompt.hpp"
#include "vision_weights.hpp"

#include <filesystem>

namespace bench {
std::vector<ImagePrompt> image_requests(const std::filesystem::path& root,
                                        std::span<char*> parts, std::size_t token_limit,
                                        bool history = false);

// A prompt owns its projection rows after the encoder workspace is released.
class ImageRows {
    std::unique_ptr<device::Buffer> storage;
    std::vector<const float*> by_position;
public:
    ImageRows(const kestrel::Checkpoint& cp, const ImagePrompt& prompt, std::uint64_t resident_reserve = 0,
              vision::Weights::Lookup resident = {});
    const float* at(std::size_t position) const { return by_position.at(position); }
};
} // namespace bench
