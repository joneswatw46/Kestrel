#include "plan.hpp"
#include <algorithm>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <limits>
#include <openssl/evp.h>
#include <set>
#include <sstream>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>

namespace bench {
namespace {
constexpr uint64_t limit = 64ULL << 20; // local selection cache, not a model pack

string hash_text(std::string_view text) {
    return digest({reinterpret_cast<const std::uint8_t*>(text.data()), text.size()});
}

bool shard_name(const string& s) {
    return s.starts_with("consolidated-") && s.ends_with(".safetensors") &&
           s.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789-.") == string::npos;
}

bool valid(const fs::path& root, const Matrix& m) {
    auto fits = [&](const Range& range) {
        if (!shard_name(range.shard)) return false;
        auto size = fs::file_size(root / range.shard);
        return range.start <= size && range.bytes <= size - range.start;
    };
    if (!m.rows || !m.groups || m.rows > std::numeric_limits<uint64_t>::max() / 64 / m.groups)
        return false;
    auto blocks = m.rows * m.groups;
    return (!m.mx || (m.rows % 128 == 0 && m.groups % 4 == 0)) &&
           m.weight.bytes == blocks * (m.mx ? 16 : 64) &&
           m.scale.bytes == blocks * (m.mx ? 1 : 4) && fits(m.weight) && fits(m.scale);
}
} // namespace

string digest(std::span<const std::uint8_t> data) {
    unsigned char bytes[EVP_MAX_MD_SIZE];
    unsigned n = 0;
    if (EVP_Digest(data.data(), data.size(), bytes, &n, EVP_sha256(), nullptr) != 1 || n != 32)
        throw std::runtime_error("SHA-256 failed");
    std::ostringstream out;
    for (unsigned i = 0; i < n; ++i)
        out << std::hex << std::setw(2) << std::setfill('0') << unsigned(bytes[i]);
    return out.str();
}

// A local invalidation hint for a trusted, externally verified, immutable snapshot.
// Include ctime as well as mtime to catch same-length edits with restored timestamps.
string identity(const fs::path& root, const string& mode, const string& revision,
                const std::vector<string>& names) {
    std::ostringstream id;
    id << "kestrel-cpu-rank0-tp1-cute128x4-v1" << mode << std::quoted(revision)
       << std::quoted(fs::canonical(root).string()) << names.size();
    for (const auto& name : names) id << std::quoted(name);
    std::set<string> files{"params.json", "consolidated.safetensors.index.json"};
    for (const auto& entry : fs::directory_iterator(root)) {
        auto name = entry.path().filename().string();
        if (shard_name(name)) files.insert(name);
    }
    for (const auto& name : files) {
        struct stat s{};
        if (::stat((root / name).c_str(), &s) || !S_ISREG(s.st_mode))
            throw std::runtime_error("missing source: " + name);
#ifdef __APPLE__
        auto mt = s.st_mtimespec, ct = s.st_ctimespec;
#else
        auto mt = s.st_mtim, ct = s.st_ctim;
#endif
        id << std::quoted(name) << s.st_dev << ':' << s.st_ino << ':' << s.st_size
           << ':' << mt.tv_sec << ':' << mt.tv_nsec << ':' << ct.tv_sec << ':' << ct.tv_nsec;
    }
    return hash_text(id.str());
}

Plan select(const fs::path& root, const std::vector<string>& names) {
    kestrel::Checkpoint checkpoint(root);
    Plan result;
    for (const auto& name : names) {
        const auto& w = checkpoint.at(name);
        if (w.scale.empty()) throw std::runtime_error("expected scaled weight: " + name);
        const auto& s = checkpoint.at(w.scale);
        Matrix m{w.dtype == "U8", s.shape.at(0), s.shape.at(1),
                 {w.shard, w.offset, w.size}, {s.shard, s.offset, s.size}};
        if (!valid(root, m)) throw std::runtime_error("unsupported tile shape: " + name);
        result.matrices.push_back(std::move(m));
    }
    return result;
}

bool read_blob(const fs::path& file, const string& key, string& data, uint64_t& bytes) {
    // Size and data must come from the same open file across atomic replacements.
    std::ifstream in(file, std::ios::binary | std::ios::ate);
    if (!in || in.tellg() < 128 || in.tellg() > std::streamoff(limit)) return false;
    data.resize(static_cast<size_t>(in.tellg()));
    in.seekg(0);
    in.read(data.data(), data.size());
    bytes = in.gcount();
    if (!in || data.compare(64, 64, key) || data.compare(0, 64, hash_text(std::string_view(data).substr(64))))
        return false;
    return true;
}

bool restore(const fs::path& file, const string& key, const fs::path& root,
             size_t count, bool tiled, Plan& plan, uint64_t& bytes) {
    string data;
    if (!read_blob(file, key, data, bytes)) return false;
    auto end = data.find('\n', 128);
    if (end == string::npos) return false;
    std::istringstream fields(data.substr(128, end - 128));
    Plan candidate;
    size_t remaining = data.size() - end - 1;
    for (size_t i = 0; i < count; ++i) {
        Matrix m{};
        auto& w = m.weight;
        auto& s = m.scale;
        if (!(fields >> m.mx >> m.rows >> m.groups >> w.shard >> w.start >> w.bytes
                     >> s.shard >> s.start >> s.bytes) || !valid(root, m)) return false;
        if (tiled && m.mx) {
            if (s.bytes > remaining) return false;
            remaining -= s.bytes;
        }
        candidate.matrices.push_back(std::move(m));
    }
    if (remaining || !(fields >> std::ws).eof()) return false;
    candidate.tiled.assign(data.begin() + end + 1, data.end());
    plan = std::move(candidate);
    return true;
}

size_t publish(const fs::path& file, const string& key, const Plan& plan) {
    std::ostringstream fields;
    fields << key;
    for (const auto& m : plan.matrices) {
        fields << ' ' << m.mx << ' ' << m.rows << ' ' << m.groups;
        for (const auto* r : {&m.weight, &m.scale})
            fields << ' ' << r->shard << ' ' << r->start << ' ' << r->bytes;
    }
    string body = fields.str() + '\n';
    body.append(plan.tiled.begin(), plan.tiled.end());
    return write_blob(file, body);
}

size_t write_blob(const fs::path& file, const string& body) {
    if (64 + body.size() > limit) throw std::runtime_error("selection cache exceeds 64 MiB");
    string data = hash_text(body) + body;
    string tmp = file.string() + ".tmp.XXXXXX";
    int fd = ::mkstemp(tmp.data());
    if (fd < 0) throw std::runtime_error("cannot create cache temporary file");
    size_t pos = 0;
    while (pos < data.size()) {
        auto n = ::write(fd, data.data() + pos, data.size() - pos);
        if (n <= 0) break;
        pos += n;
    }
    bool ok = pos == data.size() && ::fsync(fd) == 0;
    if (::close(fd) || !ok || ::rename(tmp.c_str(), file.c_str())) {
        ::unlink(tmp.c_str());
        throw std::runtime_error("cannot publish cache");
    }
    return data.size();
}
// Physical CuTe order [N/128, G/4, 32, 4, 4], G = logical K/32.
// Leave the packed E2M1 byte stream untouched.
Bytes tile(const Bytes& linear, size_t groups) {
    Bytes result(linear.size());
    for (size_t i = 0; i < linear.size(); i += 4) {
        const auto row = i / groups;
        const auto group = i % groups;
        const auto out = (row / 128 * (groups / 4) + group / 4) * 512
                       + (row % 32) * 16 + (row % 128 / 32) * 4;
        std::copy_n(linear.data() + i, 4, result.data() + out);
    }
    return result;
}
} // namespace bench
