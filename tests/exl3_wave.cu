// Physical launch and numerical A/B for the swizzled K2=6 down projection.
#include "exl3_core_ab.hpp"
#include "exl3_report.hpp"
#include <cuda.h>

#include <initializer_list>
#include <map>
#include <random>
#include <string>

namespace {
namespace tile = basalt::kernels::exl3_tile;
namespace bk = basalt::kernels;
using exl3_ab::check;
using exl3_ab::require;
using exl3_test::report;
constexpr int k = 4096, n = 768, rounds = 8;
constexpr const char* names[] = {"separate", "combined"};

template<class T>
struct Buffer {
    T* data = nullptr;
    explicit Buffer(size_t count) { check(cudaMalloc(&data, count * sizeof(T))); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { cudaFree(data); }
    void upload(const std::vector<T>& v) {
        check(cudaMemcpy(data, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
};

void driver(CUresult rc) { require(rc == CUDA_SUCCESS, "graph driver query"); }

struct Case {
    const char* label;
    tile::Schedule all;
    std::array<tile::Schedule, 5> separate;
    std::map<int, tile::Segment> expected;
    int first, end;
    int experts = 0;

    Case(const char* name, std::array<int, 5> counts, int offset = 0,
         std::initializer_list<int> runs = {})
        : label(name), first(offset), end(offset) {
        auto add = [&](int rows) {
            all.add(experts++, end, rows);
            end += rows;
        };
        for (int rows : runs) add(rows);
        for (int i = 0; i < 5; ++i)
            for (int j = 0; j < counts[i]; ++j)
                add(64 * i + (j % 3 == 0 ? (i ? 1 : 25) : j % 3 == 1 ? 64 : 63));
        for (int i = 0; i < 5; ++i) {
            separate[i].buckets[i] = all.buckets[i];
            for (const auto& b : all.buckets[i])
                for (int j = 0; j < b.size; ++j) {
                    const auto s = b.segments[j];
                    require(expected.emplace(s.start, s).second, "duplicate input");
                }
        }
    }

    // Read the actual by-value launch arguments. Graph enumeration order
    // is unspecified. Compare the union by absolute start, not node index.
    void inspect(cudaGraph_t graph, int v, int launches, int mixed) const {
        size_t count = 0;
        check(cudaGraphGetNodes(graph, nullptr, &count));
        require(count == size_t(launches), "physical launch count");
        std::vector<cudaGraphNode_t> nodes(count);
        check(cudaGraphGetNodes(graph, nodes.data(), &count));
        auto pending = expected;
        int waves = 0;
        for (auto node : nodes) {
            CUDA_KERNEL_NODE_PARAMS p{};
            driver(cuGraphKernelNodeGetParams(node, &p));
            if (!p.func) driver(cuKernelGetFunction(&p.func, p.kern));
            const char* symbol = nullptr;
            driver(cuFuncGetName(&symbol, p.func));
            size_t offset = 0, bytes = 0;
            driver(cuFuncGetParamInfo(p.func, 1, &offset, &bytes));
            require(bytes == sizeof(tile::Bucket), "unexpected page ABI");
            const void* arg = p.kernelParams ? p.kernelParams[1] : nullptr;
            if (!arg && p.extra) {
                const unsigned char* buffer = nullptr;
                size_t size = 0;
                for (auto** item = p.extra; *item != CU_LAUNCH_PARAM_END; item += 2) {
                    if (*item == CU_LAUNCH_PARAM_BUFFER_POINTER)
                        buffer = static_cast<const unsigned char*>(item[1]);
                    if (*item == CU_LAUNCH_PARAM_BUFFER_SIZE)
                        size = *static_cast<const size_t*>(item[1]);
                }
                require(buffer && offset + bytes <= size, "packed argument bounds");
                arg = buffer + offset;
            }
            require(arg, "missing page argument");
            tile::Bucket page;
            std::memcpy(&page, arg, sizeof(page));
            require(page.size > 0 && page.size <= tile::kPage && p.gridDimX == 6 &&
                    p.gridDimY == unsigned(page.size) && p.gridDimZ == 1 &&
                    p.blockDimX == 512 && p.blockDimY == 1 && p.blockDimZ == 1, "node geometry");
            int prior = 5, largest = 0;
            unsigned mask = 0;
            for (int i = 0; i < page.size; ++i) {
                const auto s = page.segments[i];
                const auto it = pending.find(s.start);
                require(it != pending.end() && it->second.count == s.count && it->second.expert == s.expert,
                        "incorrect or duplicate launch argument");
                pending.erase(it);
                const int strips = (s.count + 63) / 64;
                require(strips <= prior, "page order");
                prior = strips;
                largest = std::max(strips, largest);
                mask |= 1u << (strips - 1);
            }
            const bool wave = (mask & (mask - 1)) != 0;
            waves += wave;
            const std::string kernel = wave ? "wave_down" :
                "pipelined_productILi" + std::to_string(64 * largest) + "ELb0ELb1E";
            require(std::strstr(symbol, kernel.c_str()) && p.sharedMemBytes == 59392u + 8192u * largest,
                    "symbol or dynamic shared mismatch");
            int regs, local, shared, active;
            driver(cuFuncGetAttribute(&regs, CU_FUNC_ATTRIBUTE_NUM_REGS, p.func));
            driver(cuFuncGetAttribute(&local, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, p.func));
            driver(cuFuncGetAttribute(&shared, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, p.func));
            driver(cuOccupancyMaxActiveBlocksPerMultiprocessor(&active, p.func, 512, p.sharedMemBytes));
            require(regs <= 128 && active >= 1 && p.sharedMemBytes <= 98 * 1024, "SM budget");
            report("EXL3 wave node case=%s path=%s symbol=%s mask=%x grid=6x%d block=512 dynamic_B=%u "
                   "static_B=%d regs=%d local_B=%d blocks_sm=%d\n", label, names[v], symbol, mask, page.size,
                   p.sharedMemBytes, shared, regs, local, active);
        }
        require(pending.empty() && waves == mixed, "mixed coverage");
    }

    void run(cudaStream_t st, int original, int combined, int mixed) const {
        constexpr int type = 166;
        const size_t down = bk::cpu::exl3_matrix_bytes(type, n, k);
        const size_t bytes = bk::cpu::exl3_gateless_blob_bytes(type, type, n, k);
        // Eight distinct complete synthetic blobs bound memory across long schedules.
        std::mt19937 rng(181);
        Buffer<uint16_t> blobs(8 * bytes / 2);
        std::vector<uint16_t> data(8 * bytes / 2);
        for (size_t i = 0; i < data.size(); ++i)
            data[i] = i % (bytes / 2) < down ? uint16_t(rng()) :
                bk::f16_from_f32((rng() & 1 ? 1.f : -1.f) * (64 + rng() % 32) / 1024.f);
        blobs.upload(data);
        std::vector<const void*> ptrs;
        for (int i = 0; i < experts; ++i) ptrs.push_back(blobs.data + (i % 8) * (bytes / 2));
        Buffer<const void*> table(ptrs.size());
        table.upload(ptrs);
        Buffer<int32_t> dst(end);
        std::vector<int32_t> ids(end, 0);
        for (int r = first; r < end; ++r) ids[r] = end - 1 - r;
        dst.upload(ids);
        Buffer<uint16_t> hidden(size_t(end) * k);
        std::vector<uint16_t> chunk(256 * k);
        for (int r = first; r < end; r += 256) {
            const int size = std::min(256, end - r) * k;
            for (int j = 0; j < size; ++j)
                chunk[j] = bk::f16_from_f32((int(rng() % 2048) - 1024) / 1024.f);
            check(cudaMemcpy(hidden.data + size_t(r) * k, chunk.data(), size * 2, cudaMemcpyHostToDevice));
        }
        const size_t values = size_t(end - first) * n;
        Buffer<float> output(values + 2 * exl3_ab::Output::guard);
        const exl3_ab::Output out{output.data, values, st};
        const tile::Product p{table.data, nullptr, nullptr, dst.data, nullptr, hidden.data, out.data(),
                              down, 2 * down, 16.f};
        auto submit = [&](int v) {
            if (v) tile::swizzled_project(p, all, false, st);
            else for (int i = 0; i < 5; ++i)
                if (!all.buckets[i].empty()) tile::swizzled_project(p, separate[i], false, st);
        };
        std::vector<float> ref;
        for (int v : {0, 1}) {
            out.poison();
            submit(v);
            if (v) exl3_ab::identical(ref, out.read());
            else ref = out.read();
            cudaGraph_t graph{};
            check(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            submit(v);
            check(cudaStreamEndCapture(st, &graph));
            inspect(graph, v, v ? combined : original, v ? mixed : 0);
            cudaGraphExec_t exec{};
            check(cudaGraphInstantiate(&exec, graph, 0));
            for (int i = 0; i < 2; ++i) {
                out.poison();
                check(cudaGraphLaunch(exec, st));
                exl3_ab::identical(ref, out.read());
            }
            check(cudaGraphExecDestroy(exec));
            check(cudaGraphDestroy(graph));
            report("EXL3 wave check case=%s path=%s first=%d end=%d segments=%zu nodes=%d mixed=%d "
                   "values=%zu direct=ok replays=2 bits=ok finite=ok guards=ok\n",
                   label, names[v], first, end, expected.size(), v ? combined : original, v ? mixed : 0, values);
        }

        cudaEvent_t a{}, b{};
        check(cudaEventCreate(&a));
        check(cudaEventCreate(&b));
        std::array<float, rounds> ms[2]{};
        for (int v : {0, 1}) submit(v);
        check(cudaStreamSynchronize(st));
        for (int r = 0; r < rounds; ++r) {
            for (int j = 0; j < 2; ++j) {
                const int v = (r + j) % 2;
                check(cudaEventRecord(a, st));
                submit(v);
                check(cudaEventRecord(b, st));
                check(cudaEventSynchronize(b));
                check(cudaEventElapsedTime(&ms[v][r], a, b));
                require(std::isfinite(ms[v][r]) && ms[v][r] > 0, "timing");
            }
        }
        check(cudaEventDestroy(a));
        check(cudaEventDestroy(b));
        for (int r = 0; r < rounds; ++r)
            for (int j = 0; j < 2; ++j) {
                const int v = (r + j) % 2;
                report("EXL3 wave sample case=%s path=%s round=%d order=%d ms=%.9g\n",
                       label, names[v], r + 1, j + 1, ms[v][r]);
            }
        for (int v : {0, 1}) {
            std::sort(ms[v].begin(), ms[v].end());
            report("EXL3 wave timing case=%s path=%s rounds=8 median_ms=%.9g\n", label, names[v],
                   (ms[v][3] + ms[v][4]) * 0.5);
        }
    }
};
}  // namespace

int main() try {
    int count = 0;
    const auto rc = cudaGetDeviceCount(&count);
    if (rc == cudaErrorNoDevice || rc == cudaErrorInsufficientDriver) return 77;
    check(rc);
    if (!count) return 77;
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, 0));
    if (prop.major != 12 || prop.minor != 0 || prop.multiProcessorCount <= 64) return 77;
    require(tile::swizzled_ready(), "swizzled opt-in");
    cudaStream_t st{};
    check(cudaStreamCreate(&st));
    Case("single", {22}).run(st, 1, 1, 0);
    Case("small", {32, 3, 2}).run(st, 3, 1, 1);
    Case("large", {35, 12, 5, 1, 2}).run(st, 5, 1, 1);
    Case("skew", {16, 5, 9, 2, 3}).run(st, 5, 1, 1);
    // Ten top-k slots, each split between two experts with complementary runs.
    Case("batch512", {}, 0, {25,487, 64,448, 65,447, 128,384, 129,383,
                             192,320, 193,319, 256,256, 257,255, 321,191}).run(st, 5, 1, 1);
    Case("pages", {481, 2, 1, 1, 1}, 65530).run(st, 6, 2, 1);
    Case("split", {479, 2, 1, 1, 1}).run(st, 5, 2, 1);
    Case("long", {1, 1, 1, 1, 1}, 0, {65793}).run(st, 5, 1, 1);
    check(cudaStreamDestroy(st));
    report("EXL3 wave complete cases=8 paths=2 rounds=8\n");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "EXL3 wave error: %s\n", e.what());
    return 1;
}
