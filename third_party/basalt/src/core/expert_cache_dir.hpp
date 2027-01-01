#pragma once

#include "down_image.hpp"

#include <cerrno>
#include <dirent.h>
#include <fcntl.h>
#include <filesystem>
#include <memory>
#include <string_view>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>

namespace basalt::core {

// A cleanup capability for one engine-owned filename in one pinned directory.
// Never derive the allowed directory from the file we are about to remove.
class ExpertCacheDirectory {
    struct Fd {
        int value = -1;
        explicit Fd(int fd) : value(fd) {}
        ~Fd() { if (value >= 0) ::close(value); }
        Fd(const Fd&) = delete;
        Fd& operator=(const Fd&) = delete;
    };

    ExpertCacheScope scope_;
    std::string base_, legacy_;
    Fd dir_{-1};
    std::vector<struct stat> sources_;

    static bool same(const struct stat& a, const struct stat& b) {
        return a.st_dev == b.st_dev && a.st_ino == b.st_ino;
    }

    static int open_root(const std::filesystem::path& root) {
        if (root.empty()) return -1;
        // Resolve ancestor symlinks and ".." according to the filesystem.
        // Do not let a redirected cache leaf grant permission to sweep its
        // target. Match the configured directory to the pinned descriptor.
        auto leaf = root;
        while (leaf.has_relative_path() && (leaf.filename().empty() || leaf.filename() == "."))
            leaf = leaf.parent_path();
        if (leaf.empty()) leaf = ".";
        struct stat configured{}, pinned{};
        if (::lstat(leaf.c_str(), &configured) != 0 || !S_ISDIR(configured.st_mode)) return -1;
        std::error_code ec;
        const auto resolved = std::filesystem::canonical(root, ec);
        if (ec || !resolved.is_absolute()) return -1;
        // Walking an ancestor should need search permission only. Open
        // the pinned leaf for reading separately when enumerating it.
#ifdef O_PATH
        constexpr int flags = O_DIRECTORY | O_PATH | O_CLOEXEC | O_NOFOLLOW;
#else
        constexpr int flags = O_DIRECTORY | O_RDONLY | O_CLOEXEC | O_NOFOLLOW;
#endif
        Fd dir(::open("/", flags));
        for (const auto& part : resolved.relative_path()) {
            if (part.empty() || part == ".") continue;
            if (part == ".." || part.extension() == ".kestrel" || part.extension() == ".basalt") return -1;
            if (dir.value < 0) return -1;
            const int next = ::openat(dir.value, part.c_str(), flags);
            if (next < 0) return -1;
            ::close(dir.value);
            dir.value = next;
            struct stat st{};
            if (::fstatat(next, "kestrel.manifest", &st, AT_SYMLINK_NOFOLLOW) == 0 || errno != ENOENT) return -1;
        }
        if (::fstat(dir.value, &pinned) != 0 || !same(configured, pinned)) return -1;
        return std::exchange(dir.value, -1);
    }

    bool protected_file(const struct stat& st) const {
        for (const auto& source : sources_)
            if (same(st, source)) return true;
        return false;
    }

    // Older versions used mkstemp siblings and, before that, a fixed .tmp
    // for the complete row image. Reject guessed suffixes and prefix matches.
    bool temporary(std::string_view name) const {
        if (!name.starts_with(base_)) return false;
        name.remove_prefix(base_.size());
        if (name == ".tmp") return true;
        const auto pos = name.rfind(".tmp.");
        if (pos == name.npos || name.size() - pos != 11) return false;
        for (char c : name.substr(pos + 5))
            if (!(('0' <= c && c <= '9') || ('A' <= c && c <= 'Z') || ('a' <= c && c <= 'z'))) return false;
        name = name.substr(0, pos);
        if (name.empty() || name == ".mapping") return true;
        if (!name.starts_with(".wd1.")) return false;
        if (name.ends_with(".receipt")) name.remove_suffix(8);
        for (int l = 0; l < scope_.model_layers; ++l)
            if (name == ".wd1." + std::to_string(l)) return true;
        return false;
    }

    // Refuse links (including hard links), foreign ownership and aliases
    // of even a symlinked source shard. Engine temporaries are private 0600.
    int candidate(const std::string& name) const {
        struct stat st{};
        if (::fstatat(dir_.value, name.c_str(), &st, AT_SYMLINK_NOFOLLOW) != 0 ||
            !S_ISREG(st.st_mode) || st.st_nlink != 1 || st.st_uid != ::geteuid() ||
            (st.st_mode & 0777) != 0600 || protected_file(st)) return -1;
        Fd fd(::openat(dir_.value, name.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC | O_NOFOLLOW));
        struct stat opened{};
        if (fd.value < 0 || ::fstat(fd.value, &opened) != 0 || !same(st, opened) ||
            ::flock(fd.value, LOCK_EX | LOCK_NB) != 0) return -1;
        return std::exchange(fd.value, -1);
    }

    bool discard(const std::string& name, int fd) const {
        struct stat opened{}, current{};
        if (::fstat(fd, &opened) != 0 || ::fstatat(dir_.value, name.c_str(), &current, AT_SYMLINK_NOFOLLOW) != 0 ||
            !same(opened, current) || current.st_nlink != 1 || !S_ISREG(current.st_mode)) return true;
        return ::unlinkat(dir_.value, name.c_str(), 0) == 0 || errno == ENOENT;
    }

public:
    explicit ExpertCacheDirectory(ExpertCacheScope scope, const std::string& identity)
        : scope_(std::move(scope)), base_("native-experts-" + scope_.content_id + ".bin"),
          legacy_("Kestrel MXFP4 up+colmajor-down v1\n" + identity + "\n") {}

    bool bind(std::string& path) {
        namespace fs = std::filesystem;
        if (scope_.content_id.size() != 64 || scope_.content_id.find_first_not_of("0123456789abcdef") != std::string::npos ||
            fs::path(scope_.root) / base_ != fs::path(path) || scope_.model_layers <= 0) return false;
        dir_.value = open_root(scope_.root);
        if (dir_.value < 0) return false;
        struct stat st{};
        if (::fstatat(dir_.value, "kestrel.manifest", &st, AT_SYMLINK_NOFOLLOW) == 0 || errno != ENOENT) return false;
        for (const auto& src : scope_.sources) {
            if (::stat(src.c_str(), &st) != 0) return false;
            sources_.push_back(st);
        }
        for (const auto& name : {base_, base_ + ".mapping"})
            if (::fstatat(dir_.value, name.c_str(), &st, AT_SYMLINK_NOFOLLOW) == 0 && protected_file(st)) return false;
        // Keep the loader's existing file API and mkstemp, anchored to the
        // same open directory even if the cache path is later redirected.
        path = "/proc/self/fd/" + std::to_string(dir_.value) + "/" + base_;
        return true;
    }

    bool current() const {
        Fd now(open_root(scope_.root));
        struct stat a{}, b{};
        return now.value >= 0 && ::fstat(now.value, &a) == 0 && ::fstat(dir_.value, &b) == 0 && same(a, b) &&
               ::fstatat(now.value, "kestrel.manifest", &a, AT_SYMLINK_NOFOLLOW) != 0 && errno == ENOENT;
    }

    template<class Verify, class Orphan>
    bool cleanup(Verify verify, Orphan orphan) const {
        if (!current()) return false;
        Fd now(::openat(dir_.value, ".", O_RDONLY | O_CLOEXEC | O_DIRECTORY));
        if (now.value < 0) return false;
        DIR* entries = ::fdopendir(now.value);
        if (!entries) return false;
        now.value = -1;
        const auto close = [](DIR* d) { ::closedir(d); };
        std::unique_ptr<DIR, decltype(close)> owner(entries, close);
        std::vector<std::string> temps;
        bool legacy = false;
        errno = 0;
        while (const auto* entry = ::readdir(entries)) {
            std::string_view name(entry->d_name);
            if (!name.starts_with(base_)) continue;
            if (temporary(name)) temps.emplace_back(name);
            else if (name.substr(base_.size()).starts_with(".wd1.")) legacy = true;
        }
        if (errno != 0) return false;
        if (!legacy && temps.empty()) return true;
        if (!verify() || !current()) return false;
        for (const auto& name : temps) {
            Fd fd(candidate(name));
            if (fd.value >= 0 && !discard(name, fd.value)) return false;
        }
        for (int l = 0; legacy && l < scope_.model_layers; ++l) {
            const auto name = base_ + ".wd1." + std::to_string(l);
            Fd data(candidate(name)), stamp(candidate(name + ".receipt"));
            // The v1 header names the model, original inode, layer tuple
            // and published layer inode, followed by binary SHA-256 values.
            // A stale receipt cannot authorize deletion of a swapped file.
            char buf[2048];
            const auto n = stamp.value < 0 ? -1 : platform::pread(stamp.value, buf, sizeof(buf), 0);
            const std::string_view header(buf, n > 0 ? size_t(n) : 0);
            const bool recognized = header.starts_with(legacy_);
            if (data.value >= 0) {
                std::string instance;
                const auto source_end = header.find('\n', legacy_.size());
                const auto geometry_end = source_end == header.npos ? header.npos : header.find('\n', source_end + 1);
                const bool matches = recognized && geometry_end != header.npos &&
                    header.substr(source_end + 1).starts_with(std::to_string(l) + " ") &&
                    platform::file_identity(data.value, instance) &&
                    header.substr(geometry_end + 1).starts_with(instance + "\n");
                // A crash can leave data alone. Require byte equality then.
                if ((matches || orphan(l, data.value)) && !discard(name, data.value)) return false;
            }
            if (recognized && !discard(name + ".receipt", stamp.value)) return false;
        }
        return true;
    }
};

}  // namespace basalt::core
