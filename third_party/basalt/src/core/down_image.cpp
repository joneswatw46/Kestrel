#include "down_image.hpp"

#include "basalt/core/startup_timing.hpp"
#include "basalt/kernels/cpu/mxfp4_avx512.hpp"

#include <openssl/sha.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <stdexcept>
#include <thread>
#include <unistd.h>
#include <vector>

namespace basalt::core {
namespace {

// A unique sibling for each writer. Never open the destination for writing,
// even on a rebuild. A killed writer can only leave an unreferenced temp.
class PendingFile {
public:
    explicit PendingFile(const std::string& path) : name_(path + ".tmp.XXXXXX"), fd_(mkostemp(name_.data(), O_CLOEXEC)) {}
    ~PendingFile() {
        if (fd_ >= 0) ::close(fd_);
        if (fd_ >= 0 && !name_.empty()) ::unlink(name_.c_str());
    }
    PendingFile(const PendingFile&) = delete;
    PendingFile& operator=(const PendingFile&) = delete;

    bool write(const std::string& path, const void* data, uint64_t bytes) {
        if (fd_ < 0 || !platform::pwrite_all(fd_, data, bytes, 0) || !platform::sync_fd(fd_)) return false;
        if (::rename(name_.c_str(), path.c_str()) != 0) return false;
        name_.clear();
        return true;
    }
    int fd() const { return fd_; }

private:
    std::string name_;
    int fd_;
};

// Work within a completed layer. Never run at the expense of ordering the
// tier's slot mutations. Joining also fences every digest before comparison.
template<class Fn>
bool parallel_experts(int count, Fn fn) {
    std::atomic<int> next{0};
    std::atomic<bool> failed{false};
    auto run = [&] {
        try {
            for (int e; !failed && (e = next.fetch_add(1)) < count;) fn(e);
        } catch (...) {
            failed = true;
        }
    };
    std::vector<std::jthread> pool;
    const int threads = std::min(count, std::clamp((int) std::thread::hardware_concurrency() / 2, 1, 12));
    try {
        for (int t = 1; t < threads; ++t) pool.emplace_back(run);
    } catch (const std::system_error&) {
        // Thread limit. The calling reader can finish the entire layer.
    }
    run();
    pool.clear();
    return !failed;
}

}  // namespace

DownImage::DownImage(const std::string& source, int fd, const std::string& identity, int layer,
                     uint64_t offset, int experts, int width, int hidden, uint64_t stride)
    : source_(fd), offset_(offset), experts_(experts), width_(width), hidden_(hidden), stride_(stride) {
    const uint64_t down = (uint64_t) width * (hidden / 32) * 17;
    if (!kernels::cpu::mxfp4_sparse_down_fits(width, hidden) || experts <= 0 || stride != 2 * down ||
        stride > (UINT64_MAX - offset) / experts)
        throw std::invalid_argument("invalid W_down image geometry");

    const kestrel::startup::Stage timer{"w_down_cache"};
    // Resolve OpenSSL's SHA-256 provider once before any reader fans out.
    // A host-only load need not have run the model verifier first. Without
    // a digest provider the optional cache must neither be read nor written.
    static const bool sha_ready = [] {
        unsigned char probe[SHA256_DIGEST_LENGTH];
        return SHA256(nullptr, 0, probe) != nullptr;
    }();
    std::string original;
    if (sha_ready && !source.empty() && !identity.empty() && platform::file_identity(fd, original)) {
        path_ = source + ".wd1." + std::to_string(layer);
        identity_ = "Kestrel MXFP4 up+colmajor-down v1\n" + identity + "\n" + original + "\n" +
                    std::to_string(layer) + " " + std::to_string(offset) + " " + std::to_string(experts) + " " +
                    std::to_string(width) + " " + std::to_string(hidden) + " " + std::to_string(stride) + "\n";
        auto image = platform::OpenedFile::open(path_);
        auto stamp = platform::OpenedFile::open(path_ + ".receipt");
        std::string instance;
        if (image && stamp && image->size() == stride * experts && image->identity(instance)) {
            const auto prefix = identity_ + instance + "\n";
            receipt_.resize((size_t) experts * SHA256_DIGEST_LENGTH);
            std::string header(prefix.size(), '\0');
            if (stamp->size() == prefix.size() + receipt_.size() &&
                platform::pread_all(stamp->fd(), header.data(), header.size(), 0) && header == prefix &&
                platform::pread_all(stamp->fd(), receipt_.data(), receipt_.size(), header.size()))
                file_ = std::move(image);
        }
    }
    timer.finish(file_ ? "reuse" : "build");
}

bool DownImage::publish(const uint8_t* data, const std::string& digest) const {
    PendingFile image(path_);
    if (!image.write(path_, data, stride_ * experts_)) return false;
    // Bind the receipt to this open inode *after* rename (ctime changes).
    // A crash between renames or competing writers produces a miss, never
    // an accepted partial image. Only the canonical source can rebuild it.
    std::string instance;
    if (!platform::file_identity(image.fd(), instance)) return false;
    const std::string record = identity_ + instance + "\n" + digest;
    const std::string path = path_ + ".receipt";
    return PendingFile(path).write(path, record.data(), record.size());
}

bool DownImage::prepare(uint8_t* data) {
    std::string digest((size_t) experts_ * SHA256_DIGEST_LENGTH, '\0');
    const auto hash = [&](int e) {
        if (!SHA256(data + e * stride_, stride_, (unsigned char*) digest.data() + e * SHA256_DIGEST_LENGTH))
            throw std::runtime_error("W_down SHA-256 failed");
    };
    if (file_) {
        const kestrel::startup::Stage check{"w_down_verify"};
        if (!parallel_experts(experts_, hash)) return false;
        if (digest == receipt_) {
            check.finish("reuse");
            kestrel::startup::Stage{"w_down_permute"}.finish("reuse");
            return true;
        }
        check.finish("build");
        // Same-size damage or mutation after the metadata check. Discard
        // *all* the landed bytes, including the untransformed up planes.
        const kestrel::startup::Stage retry{"w_down_repair"};
        if (!platform::pread_all(source_, data, stride_ * experts_, offset_)) return false;
        retry.finish();
    }

    const kestrel::startup::Stage down{"w_down_permute"};
    if (!parallel_experts(experts_, [&](int e) {
            kernels::cpu::mxfp4_permute_down_colmajor(data + e * stride_ + stride_ / 2, width_, hidden_);
        })) return false;
    down.finish("build");
    if (!path_.empty()) {
        const kestrel::startup::Stage write{"w_down_write"};
        const bool saved = parallel_experts(experts_, hash) && publish(data, digest);
        if (!saved) std::fprintf(stderr, "cannot persist W_down layer, using prepared RAM copy\n");
        write.finish(saved ? "build" : "failed");
    }
    return true;
}

}  // namespace basalt::core
