// Fixed-revision, single-rank device loader. No inference or weight conversion.
#include "device.hpp"
#include "tp1.hpp"
#include "plan.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <sys/resource.h>

namespace bench {
namespace {
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}
constexpr char revision[] = "8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07";
constexpr size_t total = 63283851710ULL, scale_size = 98304;
constexpr size_t staging = 64 << 20, per_page = 256;
struct Entry {
    string name;
    Range source;
    size_t groups; // MXFP4 scales only
    size_t dest;
};

void require(bool value, const string& msg) {
    if (!value) throw std::runtime_error(msg);
}

struct Stats {
    uint64_t read = 0, cache_read = 0, written = 0, pages = 0, sent = 0;
    double io = 0, cache = 0, publish = 0, layout = 0, h2d = 0;
    bool restore(const fs::path& p, const string& key, string& data) {
        auto t = Clock::now();
        uint64_t n = 0;
        bool ok = read_blob(p, key, data, n);
        cache_read += n;
        cache += elapsed(t);
        return ok;
    }
    void save(const fs::path& p, const string& body) {
        auto t = Clock::now();
        written += write_blob(p, body);
        publish += elapsed(t);
    }
};

std::vector<Entry> index(const fs::path& root, const fs::path& file, const string& key,
                         bool use, bool& hit, Stats& stats) {
    std::vector<Entry> entries;
    string data;
    hit = use && stats.restore(file, key, data);
    if (hit) {
        std::istringstream stream(data.substr(128));
        Entry e{};
        while (stream >> e.name >> e.source.shard >> e.source.start >> e.source.bytes >> e.groups)
            entries.push_back(e);
        require(stream.eof(), "malformed cached index");
    } else {
        kestrel::Checkpoint model(root);
        for (const auto& [name, t] : model.tensors()) {
            size_t groups = name.ends_with(".weight_scale") ? t.shape.at(1) : 0;
            entries.push_back({name, {t.shard, t.offset, t.size}, groups, 0});
        }
        std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) {
            return std::tie(a.source.shard, a.source.start) < std::tie(b.source.shard, b.source.start);
        });
    }
    require(entries.size() == 60861, "unexpected checkpoint size");
    size_t bytes = 0, scales = 0, next = 0, shards = 0;
    string current;
    for (auto& e : entries) {
        const auto& r = e.source;
        if (current != r.shard) {
            if (shards) require(fs::file_size(root / current) == next, "truncated shard");
            current = r.shard;
            require(++shards <= 4 && current == "consolidated-0000" + std::to_string(shards)
                    + "-of-00004.safetensors", "unexpected shard");
            next = r.start;
        }
        require(r.bytes && r.bytes <= total - bytes && r.start == next &&
                r.start <= total, "invalid extent");
        if (e.groups) {
            require(r.bytes == scale_size && (e.groups == 24 || e.groups == 128), "bad tile");
            ++scales;
        }
        next += r.bytes;
        e.dest = bytes;
        bytes += r.bytes;
    }
    require(bytes == total && scales == 29696 && shards == 4 &&
            fs::file_size(root / current) == next, "incomplete checkpoint");
    if (use && !hit) {
        std::ostringstream out;
        out << key;
        for (const auto& e : entries)
            out << e.name << ' ' << e.source.shard << ' ' << e.source.start << ' '
                << e.source.bytes << ' ' << e.groups << '\n';
        stats.save(file, out.str());
    }
    return entries;
}

class Sources {
    fs::path root;
    std::map<string, std::ifstream> files;
public:
    explicit Sources(fs::path dir) : root(std::move(dir)) {}
    void read(const Range& r, uint8_t* dst, size_t offset, size_t n) {
        auto& f = files[r.shard];
        if (!f.is_open()) {
            f.exceptions(std::ios::failbit | std::ios::badbit);
            f.open(root / r.shard, std::ios::binary);
        }
        f.seekg(r.start + offset);
        f.read(reinterpret_cast<char*>(dst), n);
    }
};

// Each page contains only complete scale matrices. A damaged page is rebuilt
// from the original shard, without consuming any bytes from that page.
struct Scales {
    fs::path dir;
    string key;
    Stats& stats;
    size_t count = 0;
    string data;
    bool hit = false;

    void next(const Entry& e, Sources& src, uint8_t* out) {
        auto i = count % per_page;
        auto page = std::to_string(count / per_page);
        auto file = dir / ("scales-" + page + ".kplan");
        if (!i) {
            string id = key + page;
            auto tag = digest({reinterpret_cast<const uint8_t*>(id.data()), id.size()});
            hit = stats.restore(file, tag, data) && data.size() == 128 + per_page * scale_size;
            if (hit) ++stats.pages;
            else data = tag;
        }
        if (hit) {
            std::memcpy(out, data.data() + 128 + i * scale_size, scale_size);
        } else {
            Bytes raw(scale_size);
            auto t = Clock::now();
            src.read(e.source, raw.data(), 0, scale_size);
            stats.io += elapsed(t);
            stats.read += scale_size;
            t = Clock::now();
            auto result = tile(raw, e.groups);
            stats.layout += elapsed(t);
            std::memcpy(out, result.data(), result.size());
            data.append(reinterpret_cast<const char*>(out), scale_size);
            if (i + 1 == per_page) stats.save(file, data);
        }
        ++count;
    }
};

void upload(const std::vector<Entry>& entries, Sources& src, uint8_t* gpu, uint8_t* buf,
            Scales* scales, Stats& stats) {
    size_t used = 0;
    auto flush = [&] {
        if (!used) return;
        auto t = Clock::now();
        device::check(cudaMemcpy(gpu + stats.sent, buf, used, cudaMemcpyHostToDevice));
        device::check(cudaDeviceSynchronize());
        stats.h2d += elapsed(t);
        stats.sent += used;
        used = 0;
    };
    Bytes raw(scale_size);
    for (const auto& e : entries) {
        if (e.groups) {
            if (used + scale_size > staging) flush();
            if (scales) scales->next(e, src, buf + used);
            else {
                auto t = Clock::now();
                src.read(e.source, raw.data(), 0, scale_size);
                stats.io += elapsed(t);
                stats.read += scale_size;
                t = Clock::now();
                auto result = tile(raw, e.groups);
                stats.layout += elapsed(t);
                std::memcpy(buf + used, result.data(), scale_size);
            }
            used += scale_size;
            continue;
        }
        for (size_t pos = 0; pos < e.source.bytes;) {
            if (used == staging) flush();
            size_t n = std::min(staging - used, e.source.bytes - pos);
            auto t = Clock::now();
            src.read(e.source, buf + used, pos, n);
            stats.io += elapsed(t);
            stats.read += n;
            used += n;
            pos += n;
        }
    }
    flush();
    require(stats.sent == total, "short upload");
}

void verify_all(const std::vector<Entry>& entries, Sources& src, uint8_t* gpu, uint8_t* buf) {
    Bytes expected(staging);
    for (const auto& e : entries) {
        for (size_t pos = 0; pos < e.source.bytes;) {
            auto n = std::min(staging, e.source.bytes - pos);
            src.read(e.source, expected.data(), pos, n);
            device::check(cudaMemcpy(buf, gpu + e.dest + pos, n, cudaMemcpyDeviceToHost));
            if (e.groups) {
                size_t p = 0;
                for (size_t block = 0; block < n; block += 128 * e.groups)
                    for (size_t g = 0; g < e.groups; g += 4)
                        for (size_t lane = 0; lane < 32; ++lane)
                            for (size_t stripe = 0; stripe < 128; stripe += 32) {
                                size_t linear = block + (lane + stripe) * e.groups + g;
                                if (std::memcmp(buf + p, expected.data() + linear, 4))
                                    throw std::runtime_error("scale mismatch " + e.name);
                                p += 4;
                            }
            } else if (std::memcmp(buf, expected.data(), n)) {
                throw std::runtime_error("weight mismatch " + e.name);
            }
            pos += n;
        }
    }
}

void experts(const std::vector<Entry>& entries, Sources& src, uint8_t* gpu) {
    auto find = [&](const string& name) -> const Entry& {
        for (const auto& e : entries) if (e.name == name) return e;
        throw std::runtime_error("missing " + name);
    };
    for (string name : {"layers.12.experts.0.w1.weight", "layers.12.experts.0.w2.weight",
                        "mtp_layers.0.experts.511.w2.weight"}) {
        auto& w = find(name);
        auto& s = find(name + "_scale");
        require(w.source.bytes == scale_size * 16 && s.groups, "invalid expert");
        Bytes weights(w.source.bytes), scales(scale_size);
        src.read(w.source, weights.data(), 0, weights.size());
        src.read(s.source, scales.data(), 0, scales.size());
        device::verify(gpu + w.dest, gpu + s.dest, weights.data(), scales.data(),
                       scale_size / s.groups, s.groups);
    }
}

uint64_t storage_bytes() {
    std::ifstream io("/proc/self/io");
    string field;
    uint64_t value;
    while (io >> field >> value) if (field == "read_bytes:") return value;
    throw std::runtime_error("requires Linux process I/O accounting");
}

void run(const fs::path& root, const fs::path& dir, const string& mode) {
    require(mode == "A" || mode == "B" || mode == "C", "expected A, B or C");
    const auto initial_io = storage_bytes();
    auto start = Clock::now();
    Stats stats;
    auto source_id = [&] { return identity(root, "full-sm120-v1-" + mode, revision, {}); };
    auto key = source_id();
    bool hit;
    auto entries = index(root, dir / ("full-" + mode + ".kplan"), key, mode != "A", hit, stats);
    auto index_ms = elapsed(start);
    auto t = Clock::now();
    device::init();
    size_t free, capacity;
    device::check(cudaMemGetInfo(&free, &capacity));
    // Preserve the original strict headroom independently of pinned host staging.
    constexpr size_t device_reserve = 64 << 20;
    const kestrel::DeviceBudget budget{total, 0, 0, device_reserve};
    require(free > budget.required(), "insufficient VRAM");
    device::Buffer gpu(total);
    uint8_t* pinned = nullptr;
    device::check(cudaMallocHost(&pinned, staging));
    std::unique_ptr<uint8_t, decltype(&cudaFreeHost)> buf(pinned, cudaFreeHost);
    auto init_ms = elapsed(t);
    Sources src(root);
    Scales pages{dir, key, stats, 0, {}, false};
    upload(entries, src, gpu.ptr, pinned, mode == "C" ? &pages : nullptr, stats);
    require(source_id() == key, "source changed");
    auto ready_ms = elapsed(start);
    size_t remaining;
    device::check(cudaMemGetInfo(&remaining, &capacity));
    struct rusage ru{};
    require(!getrusage(RUSAGE_SELF, &ru), "getrusage");
    std::cout << "mode=" << mode << " hit=" << hit << " pages=" << stats.pages
              << " index_ms=" << index_ms << " init_ms=" << init_ms << " io_ms=" << stats.io
              << " cache_ms=" << stats.cache << " publish_ms=" << stats.publish
              << " layout_ms=" << stats.layout << " h2d_ms=" << stats.h2d << " ready_ms=" << ready_ms
              << " payload=" << stats.read << " cache_read=" << stats.cache_read
              << " written=" << stats.written << " sent=" << stats.sent
              << " rss_kib=" << ru.ru_maxrss << " free_before=" << free
              << " free_after=" << remaining << " capacity=" << capacity
              << " storage_read=" << storage_bytes() - initial_io << std::endl;
    experts(entries, src, gpu.ptr);
    verify_all(entries, src, gpu.ptr, pinned);
    require(source_id() == key, "source changed during verification");
    std::cout << "exact_values=9437184 verified_bytes=" << total << std::endl;
}
} // namespace
} // namespace bench

int main(int argc, char** argv) try {
    if (argc == 2 && std::string(argv[1]) == "--self-test") device::self_test();
    else if (argc == 5 && std::string(argv[4]) == bench::revision)
        bench::run(argv[1], argv[2], argv[3]);
    else throw std::invalid_argument("usage: kestrel-sm120 ROOT CACHE A|B|C PINNED_REVISION");
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
