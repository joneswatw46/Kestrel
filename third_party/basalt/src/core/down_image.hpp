#pragma once

#include "basalt/platform/file.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace basalt::core {

// Only the engine's content-addressed destination gets a cleanup scope.
// Arbitrary exporters and source files never acquire one.
struct ExpertCacheScope {
    std::string root, content_id;
    int model_layers = 0;
    std::vector<std::string> sources;
};

class ExpertCacheDirectory;

// A single native engine file. Row consumers bind it before mmap or device
// placement. Only complete private layers can opt into the column layout.
class DownImage {
public:
    using ReadRow = std::function<bool(int layer, int expert, uint8_t* dst, std::string& err)>;
    using Permute = void (*)(uint8_t*, int, int);

    DownImage(std::string path, std::string identity, int layers, int experts, int width, int hidden,
              uint64_t stride, ReadRow read, ExpertCacheScope scope = {});
    ~DownImage();

    // A miss reads verified source tensors into an unpublished temporary.
    // The loader reads that descriptor with its ordinary I/O policy.
    bool open(bool columns, std::string& err);
    const std::shared_ptr<const platform::OpenedFile>& file() const { return file_; }
    bool reused() const { return reused_; }

    // One call per completed layer, before pinning. Only the joined reader
    // may publish, after all layer checks and ordered seeds have succeeded.
    bool prepare(int layer, uint8_t* data, Permute permute);
    bool finish(std::string& err);

private:
    struct Pending;
    std::unique_ptr<ExpertCacheDirectory> directory_;
    std::unique_ptr<Pending> pending_;
    std::string path_, identity_, digests_;
    int layers_, experts_, width_, hidden_;
    uint64_t stride_;
    ReadRow read_;
    std::shared_ptr<const platform::OpenedFile> file_;
    bool reused_ = false;
    struct Layer {
        const uint8_t* data = nullptr;
        bool repaired = false;
    };
    std::vector<Layer> ready_;

    bool valid(bool compare = false);
    bool verify_payload(int fd, int layer = -1) const;
    bool cleanup(bool verified, std::string& err);
    bool publish(std::string& err);
};

}  // namespace basalt::core
