#include "down_image.hpp"
#include "expert_cache_dir.hpp"

#include "basalt/core/startup_timing.hpp"

#include <openssl/sha.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <stdexcept>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace basalt::core {
namespace {

constexpr size_t kSha = SHA256_DIGEST_LENGTH;

bool digest(const void* data, size_t bytes, char* dst) {
    return SHA256(static_cast<const unsigned char*>(data), bytes, reinterpret_cast<unsigned char*>(dst)) != nullptr;
}

bool safe_target(const std::string& name) {
    struct stat st{};
    if (::lstat(name.c_str(), &st) != 0) return errno == ENOENT;
    // A concurrent atomic replacement can leave the sampled inode
    // unlinked by the time lstat returns.
    return S_ISREG(st.st_mode) && st.st_nlink <= 1;
}

bool names_file(const std::string& path, int fd) {
    struct stat entry{}, opened{};
    return ::lstat(path.c_str(), &entry) == 0 && ::fstat(fd, &opened) == 0 &&
           S_ISREG(entry.st_mode) && entry.st_nlink == 1 &&
           entry.st_dev == opened.st_dev && entry.st_ino == opened.st_ino;
}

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

// Only the private temporary is ever opened for writing. Keep its descriptor
// through rename so a competing writer cannot trick us into certifying its file.
struct DownImage::Pending {
    std::string name;
    int fd;
    explicit Pending(const std::string& path) : name(path + ".tmp.XXXXXX"), fd(::mkstemp(name.data())) {
        // The advisory hold is on the temporary itself. Another loader
        // can reap an abandoned sibling without disturbing a live writer.
        if (fd >= 0 && (::fcntl(fd, F_SETFD, FD_CLOEXEC) != 0 || ::flock(fd, LOCK_EX | LOCK_NB) != 0)) {
            if (names_file(name, fd)) ::unlink(name.c_str());
            ::close(fd);
            fd = -1;
        }
    }
    ~Pending() {
        if (fd >= 0 && !name.empty() && names_file(name, fd)) ::unlink(name.c_str());
        if (fd >= 0) ::close(fd);
    }
    bool commit(const std::string& path) {
        if (!platform::sync_fd(fd) || !names_file(name, fd) || !safe_target(path) ||
            ::rename(name.c_str(), path.c_str()) != 0) return false;
        name.clear();
        return true;
    }
};

DownImage::DownImage(std::string path, std::string identity, int layers, int experts, int width, int hidden,
                     uint64_t stride, ReadRow read, ExpertCacheScope scope)
    : path_(std::move(path)), identity_(std::move(identity)), layers_(layers), experts_(experts), width_(width),
      hidden_(hidden), stride_(stride), read_(std::move(read)) {
    if (!scope.root.empty()) directory_ = std::make_unique<ExpertCacheDirectory>(std::move(scope), identity_);
}

DownImage::~DownImage() = default;

bool DownImage::valid(bool compare) {
    if (!file_ || file_->size() != stride_ * experts_ * layers_ || !names_file(path_, file_->fd()) ||
        !safe_target(path_ + ".mapping")) return false;
    std::string instance;
    if (!file_->identity(instance)) return false;
    const auto prefix = identity_ + instance + "\n";
    const auto stamp = platform::OpenedFile::open(path_ + ".mapping");
    if (!stamp || stamp->size() != prefix.size() + digests_.size() + kSha) return false;
    std::string record(stamp->size(), '\0');
    char sum[kSha];
    if (!platform::pread_all(stamp->fd(), record.data(), record.size(), 0) ||
        record.compare(0, prefix.size(), prefix) != 0 ||
        !digest(record.data(), record.size() - kSha, sum) ||
        record.compare(record.size() - kSha, kSha, sum, kSha) != 0) return false;
    if (compare) return record.compare(prefix.size(), digests_.size(), digests_) == 0;
    std::memcpy(digests_.data(), record.data() + prefix.size(), digests_.size());
    return true;
}

// Verify the persisted bytes, not just the buffers supplied to pwrite.
// A lone v1 layer uses local offsets and the matching slice of the v2 digests.
bool DownImage::verify_payload(int fd, int layer) const {
    const kestrel::startup::Stage timer{"w_down_readback"};
    const int count = layer < 0 ? layers_ : 1;
    const size_t first = layer < 0 ? 0 : size_t(layer) * experts_;
    struct stat st{};
    std::string before, after;
    bool ok = layer < layers_ && ::fstat(fd, &st) == 0 && uint64_t(st.st_size) == count * stride_ * experts_ &&
              platform::file_identity(fd, before);
    for (int l = 0; ok && l < count; ++l) {
        ok = parallel_experts(experts_, [&](int e) {
            const size_t i = size_t(l) * experts_ + e;
            std::vector<uint8_t> blob(stride_);
            char sum[kSha];
            if (!platform::pread_all(fd, blob.data(), stride_, i * stride_) ||
                !digest(blob.data(), stride_, sum) ||
                std::memcmp(sum, digests_.data() + (first + i) * kSha, kSha) != 0)
                throw std::runtime_error("native expert readback mismatch");
        });
    }
    ok = ok && platform::file_identity(fd, after) && after == before;
    timer.finish(ok ? "reuse" : "failed");
    return ok;
}

bool DownImage::cleanup(bool verified, std::string& err) {
    if (!directory_) return true;
    const kestrel::startup::Stage timer{"w_down_cleanup"};
    // A row hit has no pipeline digest pass. Pay for a readback only when
    // there are actually old files to collect.
    bool superseded = false;
    const bool cleaned = directory_->cleanup([&] {
        if ((verified || verify_payload(file_->fd())) && valid(true)) return true;
        // A competing rename can unlink our descriptor and change its
        // ctime during readback. Never sweep on behalf of a new inode.
        // Columns already passed RAM verification. Recheck detached rows.
        struct stat st{};
        superseded = ::fstat(file_->fd(), &st) == 0 && st.st_nlink == 0 &&
                     (verified || verify_payload(file_->fd()));
        return false;
    }, [&](int layer, int fd) {
        return !ready_.empty() && verify_payload(fd, layer);
    });
    const bool ok = cleaned || superseded;
    if (!ok) err = "cannot verify or retire old native expert cache";
    timer.finish(ok ? "reuse" : "failed");
    return ok;
}

bool DownImage::publish(std::string& err) {
    // Keep the previous layout and its receipt intact until the entire
    // replacement is on disk and every expert has passed SHA-256 readback.
    if (!platform::sync_fd(pending_->fd) || !verify_payload(pending_->fd)) {
        err = "cannot verify new native expert cache";
        return false;
    }
    // Neither an old row-only mapping nor an interrupted/racing publish
    // matches this version, layout and exact post-rename file identity.
    // Keep in-process builders from interleaving the two renames. Other
    // processes remain safe through the instance check on every open.
    static std::mutex publishers;
    std::lock_guard guard(publishers);
    Pending stamp(path_ + ".mapping");
    std::string instance;
    if (stamp.fd < 0 || (directory_ && !directory_->current()) ||
        !safe_target(path_ + ".mapping") || !pending_->commit(path_) ||
        !platform::file_identity(pending_->fd, instance)) {
        err = "cannot publish native expert cache";
        return false;
    }
    std::string record = identity_ + instance + "\n" + digests_;
    char sum[kSha];
    if (!digest(record.data(), record.size(), sum) ||
        !platform::pwrite_all(stamp.fd, record.data(), record.size(), 0) ||
        !platform::pwrite_all(stamp.fd, sum, kSha, record.size()) || !stamp.commit(path_ + ".mapping")) {
        err = "cannot publish native expert receipt";
        return false;
    }
    pending_.reset();
    if (!valid(true)) {
        err = "published native expert cache failed validation";
        return false;
    }
    return cleanup(true, err);
}

bool DownImage::open(bool columns, std::string& err) {
    const kestrel::startup::Stage timer{"expert_cache"};
    const kestrel::startup::Stage select{"w_down_cache"};
    // Resolve the OpenSSL provider before starting any hashing workers.
    static const bool sha_ready = [] { char probe[kSha]; return digest(nullptr, 0, probe); }();
    if (!sha_ready || file_ || (directory_ && !directory_->bind(path_)) ||
        path_.empty() || identity_.empty() || !read_ || layers_ <= 0 || experts_ <= 0 ||
        width_ <= 0 || hidden_ <= 0 || width_ % 32 || hidden_ % 32 ||
        stride_ != uint64_t(width_) * (hidden_ / 32) * 34 || stride_ > uint64_t(INT64_MAX) / layers_ / experts_ ||
        !safe_target(path_) || !safe_target(path_ + ".mapping")) {
        err = "invalid native expert cache destination or geometry";
        return false;
    }
    identity_ = std::string(columns ? "MXFP4 up+colmajor-down v2\n" : "MXFP4 up+row-down v2\n") + identity_ + "\n" +
                std::to_string(layers_) + " " + std::to_string(experts_) + " " + std::to_string(width_) + " " +
                std::to_string(hidden_) + " " + std::to_string(stride_) + "\n";
    if (columns) ready_.resize(layers_);
    digests_.resize(size_t(layers_) * experts_ * kSha);
    file_ = platform::OpenedFile::open(path_);
    reused_ = valid();
    if (columns) select.finish(reused_ ? "reuse" : "build");
    if (reused_) {
        if (!columns && !cleanup(false, err)) return false;
        timer.finish("reuse");
        return true;
    }

    // A v1 stamp attests neither layout nor payload. Regenerate from the
    // verified inputs instead of trusting old bytes, even at the right size.
    file_.reset();
    pending_ = std::make_unique<Pending>(path_);
    if (pending_->fd < 0) {
        err = "cannot create native expert cache";
        return false;
    }
    for (int l = 0; l < layers_; ++l) {
        std::vector<std::string> errors(experts_);
        if (!parallel_experts(experts_, [&](int e) {
                const size_t index = size_t(l) * experts_ + e;
                std::vector<uint8_t> blob(stride_);
                if (!read_(l, e, blob.data(), errors[e]) ||
                    !digest(blob.data(), stride_, digests_.data() + index * kSha) ||
                    !platform::pwrite_all(pending_->fd, blob.data(), stride_, index * stride_))
                    throw std::runtime_error("native expert build");
            })) {
            err = "cannot materialize native expert cache";
            for (const auto& error : errors)
                if (!error.empty()) { err = error; break; }
            return false;
        }
    }
    file_ = platform::OpenedFile::open(pending_->name);
    std::string actual, expected;
    if (!file_ || !file_->identity(actual) || !platform::file_identity(pending_->fd, expected) || actual != expected) {
        err = "cannot bind native expert temporary";
        return false;
    }
    if (!columns && !publish(err)) return false;
    timer.finish("build");
    return true;
}

bool DownImage::prepare(int l, uint8_t* data, Permute permute) {
    if (!data || !permute || l < 0 || size_t(l) >= ready_.size() || ready_[l].data) return false;
    const size_t first = size_t(l) * experts_;
    char* expected = digests_.data() + first * kSha;
    std::string actual(size_t(experts_) * kSha, '\0');
    auto hash = [&](int e) {
        if (!digest(data + e * stride_, stride_, actual.data() + e * kSha))
            throw std::runtime_error("native expert SHA-256");
    };
    const kestrel::startup::Stage check{"w_down_verify"};
    if (!parallel_experts(experts_, hash)) return false;
    const bool damaged = std::memcmp(actual.data(), expected, actual.size()) != 0;
    check.finish(damaged ? "build" : "reuse");
    if (damaged) {
        // Mutation after open: discard both planes, never permute damaged
        // columns or seed from a mixture of old and rebuilt bytes.
        const kestrel::startup::Stage repair{"w_down_repair"};
        if (!parallel_experts(experts_, [&](int e) {
                std::string err;
                if (!read_(l, e, data + e * stride_, err)) throw std::runtime_error(err);
            })) return false;
        repair.finish();
    }
    const kestrel::startup::Stage down{"w_down_permute"};
    if (!reused_ || damaged) {
        if (!parallel_experts(experts_, [&](int e) {
                permute(data + e * stride_ + stride_ / 2, width_, hidden_);
            })) return false;
        down.finish("build");
        const kestrel::startup::Stage write{"w_down_write"};
        // Disjoint completed layers overwrite only their own part of the
        // unpublished temporary. On a hit no writer ever touches the input.
        if (!parallel_experts(experts_, [&](int e) {
                hash(e);
                // The original up plane already occupies its final range,
                // unless this layer had to be regenerated after damage.
                const uint64_t skip = damaged ? 0 : stride_ / 2;
                if (pending_ && !platform::pwrite_all(pending_->fd, data + e * stride_ + skip, stride_ - skip,
                                                      (first + e) * stride_ + skip))
                    throw std::runtime_error("native expert layer write");
            })) {
            write.finish("failed");
            return false;
        }
        std::memcpy(expected, actual.data(), actual.size());
        write.finish("build");
    } else {
        down.finish("reuse");
    }
    ready_[l] = {data, damaged};
    return true;
}

bool DownImage::finish(std::string& err) {
    bool repair = false;
    for (const auto& layer : ready_) {
        if (!layer.data) {
            err = "incomplete native expert image";
            return false;
        }
        repair |= layer.repaired;
    }
    if (!pending_ && !repair) return cleanup(true, err);
    const kestrel::startup::Stage commit{"w_down_publish"};
    if (!pending_) {
        // A late bad digest on a hit needs a new inode. The entire verified
        // image is now resident, so no second source read is necessary.
        pending_ = std::make_unique<Pending>(path_);
        const uint64_t bytes = stride_ * experts_;
        for (int l = 0; l < layers_; ++l) {
            if (pending_->fd < 0 || !platform::pwrite_all(pending_->fd, ready_[l].data, bytes, l * bytes)) {
                err = "cannot repair native expert image";
                commit.finish("failed");
                return false;
            }
        }
        auto replacement = platform::OpenedFile::open(pending_->name);
        std::string actual, expected;
        if (!replacement || !replacement->identity(actual) || !platform::file_identity(pending_->fd, expected) ||
            actual != expected) {
            err = "cannot bind repaired native expert cache";
            commit.finish("failed");
            return false;
        }
        file_ = std::move(replacement);
    }
    const bool ok = publish(err);
    commit.finish(ok ? "build" : "failed");
    return ok;
}

}  // namespace basalt::core
