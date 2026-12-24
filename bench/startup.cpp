#include "startup.hpp"
#include "tp1.hpp"
#include "device.hpp"
#include "plan.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <fstream>
#include <iostream>
#include <limits>
#include <set>
#include <string_view>

namespace startup {
namespace fs = std::filesystem;
using namespace std;
using device::check;

namespace {
constexpr size_t mib = 1 << 20;
constexpr array<unsigned, 3> chunks{4, 16, 64};

unsigned number(string_view arg) {
    unsigned n{};
    auto end = arg.data() + arg.size();
    auto [p, ec] = from_chars(arg.data(), end, n);
    if (ec != errc{} || p != end) throw invalid_argument("invalid MiB count");
    return n;
}

string hash_bytes(const void* ptr, size_t size) {
    return bench::digest({static_cast<const uint8_t*>(ptr), size});
}

string cache_key(const fs::path& root, const cudaDeviceProp& gpu,
                 const optional<kestrel::Lora>& adapter, unsigned reserve, int driver) {
    vector<string> names{hash_bytes(gpu.uuid.bytes, sizeof(gpu.uuid.bytes)), gpu.name,
                         to_string(driver), to_string(CUDART_VERSION), to_string(reserve),
                         to_string(gpu.totalGlobalMem)};
    if (adapter) {
        names.push_back(hash_bytes(adapter->a.data(), adapter->a.size() * sizeof(float)));
        names.push_back(hash_bytes(adapter->b.data(), adapter->b.size() * sizeof(float)));
        names.push_back(hash_bytes(&adapter->scale, sizeof(float)));
    }
    const auto exe = fs::canonical("/proc/self/exe");
    names.push_back(exe.string());
    names.push_back(to_string(fs::file_size(exe)));
    names.push_back(to_string(fs::last_write_time(exe).time_since_epoch().count()));
    return bench::identity(root, "prefix-chunk-v1", "8b1fcd46", names);
}

uint64_t host_available() {
    ifstream input("/proc/meminfo");
    string line;
    while (getline(input, line)) {
        if (line.starts_with("MemAvailable:")) return stoull(line.substr(13)) * 1024;
    }
    throw runtime_error("missing host MemAvailable");
}

void check_budget(uint64_t available, uint64_t required, const char* label) {
    if (required > available)
        throw runtime_error(string("insufficient ") + label + " required_bytes=" +
            to_string(required) + " available_bytes=" + to_string(available) +
            " deficit_bytes=" + to_string(required - available) +
            " (free capacity or reduce the requested reservation)");
}

// Fixed-size sample through the same pageable read/copy path as real weights.
// Rotate the order and compare medians. A small difference favors less RAM.
unsigned calibrate(const fs::path& root, kestrel::Tensor t) {
    t.size = chunks.back() * mib;
    device::Buffer dst(t.size);
    Upload input{root, {}};
    array<array<double, 3>, 3> times{};
    for (int pass = -1; pass < 3; ++pass) {
        for (int i = 0; i < 3; ++i) {
            const int idx = (i + pass + 3) % 3;
            input.staging.resize(chunks[idx] * mib);
            auto start = chrono::steady_clock::now();
            input.copy(t, dst.ptr);
            check(cudaDeviceSynchronize());
            if (pass >= 0)
                times[idx][pass] = chrono::duration<double, milli>(chrono::steady_clock::now() - start).count();
        }
    }
    double best = numeric_limits<double>::max();
    for (size_t i = 0; i < chunks.size(); ++i) {
        sort(times[i].begin(), times[i].end());
        cerr << "probe_mib=" << chunks[i] << " median_ms=" << times[i][1] << '\n';
        best = min(best, times[i][1]);
    }
    for (size_t i = 0; i < chunks.size(); ++i)
        if (times[i][1] <= best * 1.05) return chunks[i];
    throw runtime_error("no valid calibration");
}
} // namespace

int Options::parse(int argc, char** argv) {
    int i = 1;
    set<string_view> seen;
    while (i < argc) {
        string_view key(argv[i]);
        if (key != "--auto" && key != "--lora" && key != "--chunk-mib" && key != "--reserve-mib")
            break;
        if (!seen.insert(key).second || i + 1 >= argc || !*argv[i + 1])
            throw invalid_argument("invalid or duplicate startup option");
        const char* arg = argv[i + 1];
        if (key == "--auto") cache = arg;
        if (key == "--lora") adapter = arg;
        if (key == "--reserve-mib") reserve_mib = number(arg);
        if (key == "--chunk-mib") {
            chunk_mib = number(arg);
            if (find(chunks.begin(), chunks.end(), chunk_mib) == chunks.end())
                throw invalid_argument("choose --chunk-mib 4, 16 or 64");
        }
        i += 2;
    }
    enabled = !seen.empty();
    return i;
}

void Upload::copy(const kestrel::Tensor& t, uint8_t* dest) {
    ifstream in(root / t.shard, ios::binary);
    in.exceptions(ios::badbit | ios::failbit);
    in.seekg(t.offset);
    for (uint64_t at = 0; at < t.size;) {
        auto n = min<uint64_t>(t.size - at, staging.size());
        in.read(reinterpret_cast<char*>(staging.data()), n);
        check(cudaMemcpy(dest + at, staging.data(), n, cudaMemcpyHostToDevice));
        at += n;
    }
}

Upload configure(const Options& options, const fs::path& root,
                 const kestrel::Checkpoint& cp, const cudaDeviceProp& gpu,
                 const optional<kestrel::Lora>& adapter, uint64_t work_bytes) {
    if (gpu.integrated) throw runtime_error("shared memory needs a separate capacity model");
    int driver;
    check(cudaDriverGetVersion(&driver));
    size_t free, total;
    check(cudaMemGetInfo(&free, &total));
    const auto ram = host_available();
    const auto& table = cp.at("tok_embeddings.weight");
    if (table.size < chunks.back() * mib) throw runtime_error("short embedding table");
    uint64_t weights = table.size;
    for (const auto& [name, t] : cp.tensors()) {
        if (name.starts_with("layers.") && name.size() > 9 && name[7] >= '0' &&
            name[7] <= '4' && name[8] == '.' && t.dtype == "BF16") {
            if (t.size > total || weights > total - t.size) throw runtime_error("oversized prefix");
            weights += t.size;
        }
    }
    const uint64_t lora = adapter ? adapter->device_bytes() : 0;
    const uint64_t reserve = options.reserve_mib * mib;
    const kestrel::DeviceBudget budget{weights, lora, work_bytes, reserve};
    cerr << "scope=prefix gpu=" << gpu.name << " sm=" << gpu.major << gpu.minor
         << " driver_api=" << driver << " host_available=" << ram << " total=" << total
         << " free=" << free << " weights=" << weights << " lora=" << lora
         << " workspace=" << work_bytes << " reserve=" << reserve << '\n';
    check_budget(free, budget.required(), "VRAM");
    unsigned chunk = options.chunk_mib;
    string mode = chunk ? "manual" : "default";
    if (!chunk && !options.cache.empty()) {
        auto key = cache_key(root, gpu, adapter, options.reserve_mib, driver);
        auto file = options.cache / (key + ".kprofile");
        string data;
        uint64_t bytes{};
        if (bench::read_blob(file, key, data, bytes)) {
            for (auto n : chunks)
                if (data.substr(128) == to_string(n)) chunk = n;
        }
        if (chunk) mode = "hit";
        else {
            check_budget(ram, chunks.back() * mib, "host RAM");
            chunk = calibrate(root, table);
            mode = "measured";
            try {
                fs::create_directories(options.cache);
                bench::write_blob(file, key + to_string(chunk));
            } catch (const exception& e) {
                cerr << "profile not saved: " << e.what() << '\n';
            }
        }
    }
    if (!chunk) chunk = chunks.front();
    check_budget(ram, chunk * mib, "host RAM");
    check(cudaMemGetInfo(&free, &total));
    check_budget(free, budget.required(), "VRAM");
    cerr << "profile=" << mode << " chunk_mib=" << chunk << '\n';
    return {root, kestrel::Bytes(chunk * mib)};
}
} // namespace startup
