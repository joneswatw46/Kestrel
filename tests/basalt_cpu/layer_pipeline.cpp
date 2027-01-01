#include "core/down_image.hpp"
#include "basalt/core/loader.hpp"
#include "core/layer_pipeline.hpp"
#include "basalt/kernels/cpu/mxfp4_avx512.hpp"

#include <array>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <latch>
#include <stdexcept>
#include <thread>

namespace fs = std::filesystem;
using namespace basalt;
namespace {
using Bytes = std::vector<uint8_t>;
constexpr int width = 256, hidden = 256, experts = 2;
constexpr size_t stride = width * hidden / 32 * 17 * 2;

void check(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

void flip(const fs::path& path, size_t pos) {
    std::fstream io(path, std::ios::binary | std::ios::in | std::ios::out);
    io.seekg(pos);
    int byte = io.get();
    check(byte >= 0, "flip position");
    io.seekp(pos);
    io.put((char) (byte ^ 1));
    check(io.good(), "flip byte");
}

Bytes read(int fd) {
    Bytes data(stride * experts);
    check(platform::pread_all(fd, data.data(), data.size(), 0), "read layer");
    return data;
}

Bytes reference(int fd) {
    Bytes data = read(fd);
    for (int i = 0; i < experts; ++i)
        kernels::cpu::mxfp4_permute_down_colmajor(data.data() + i * stride + stride / 2, width, hidden);
    return data;
}

void test_image(const std::string& path, const std::string& identity, bool fixture) {
    const auto file = platform::OpenedFile::open(path);
    check(file && file->size() == stride * experts, "source size");
    const int fd = file->fd();
    const Bytes original = read(fd);
    const Bytes expected = reference(fd);
    check(expected != original, "nontrivial permutation");
    const std::string image = path + ".wd1.0", receipt = image + ".receipt";
    auto open = [&] { return core::DownImage(path, fd, identity, 0, 0, experts, width, hidden, stride); };
    auto load = [&](bool hit) {
        auto entry = open();
        check(bool(entry.file()) == hit, "unexpected cache selection");
        core::LoadPlan plan;
        core::Loader loader(3);
        core::LayerPipeline pipeline(1);
        Bytes data(expected.size());
        int calls = 0;
        const auto& source = hit ? entry.file() : file;
        core::LoadItem item;
        item.file = plan.file_fd(source->fd(), source);
        item.expert = true;
        item.ready = std::make_shared<std::function<void()>>([&] {
            pipeline.complete(0, [&] { return entry.prepare(data.data()); }, [&](int) {
                ++calls;
                return data == expected;
            });
        });
        // Reverse the file order to keep the two tasks separate.
        item.bytes = stride;
        for (int i : {1, 0}) {
            item.off = i * stride;
            item.host = data.data() + item.off;
            plan.add(item);
        }
        plan.after_reads([&](std::string& err) { return pipeline.finish(err); });
        std::string err;
        check(loader.run(plan, err, true) && calls == 1 && data == expected, "prepared bytes");
        if (fixture) std::cout.write((const char*) data.data(), data.size());
    };

    if (!fixture) {
        // Exercise parallel first use of the digest provider and competing
        // cold publishers. Either a matching pair or a clean miss is safe.
        constexpr int writers = 8;
        std::latch planned(writers);
        std::vector<std::jthread> jobs;
        std::array<int, writers> ok{};
        for (int i = 0; i < writers; ++i) {
            jobs.emplace_back([&, i] {
                auto entry = open();
                Bytes data = original;
                planned.arrive_and_wait();
                ok[i] = !entry.file() && entry.prepare(data.data()) && data == expected;
            });
        }
        jobs.clear();
        for (int result : ok) check(result, "concurrent cold writer");
        load(bool(open().file()));
    } else {
        load(false);
    }
    load(true);
    flip(image, stride - 1);
    load(false);
    if (fixture) return;

    fs::resize_file(image, stride);
    load(false);
    fs::resize_file(image, stride * experts + 1);
    load(false);
    for (size_t position : {std::string("Kestrel MXFP4 up+colmajor-down v").size(), size_t(8),
                            std::string("Kestrel MXFP4 up+colmajor-down v1\n").size()}) {
        flip(receipt, position);
        load(false);
    }
    check(!core::DownImage(path, fd, identity + "other", 0, 0, experts, width, hidden, stride).file(),
          "content binding");
    check(!core::DownImage(path, fd, identity, 0, 0, experts, width / 2, hidden * 2, stride).file(),
          "layout binding");

    // Last digest corrupt despite unchanged image stamp. Also change the
    // payload of an already-open hit, after the initial metadata check.
    flip(receipt, fs::file_size(receipt) - 1);
    load(true);
    auto stale = open();
    check(bool(stale.file()), "receipt repair");
    flip(image, 3);
    Bytes data = read(stale.file()->fd());
    check(data != expected && stale.prepare(data.data()) && data == expected, "late damage");
    load(true);

    fs::remove(receipt);
    std::ofstream(image + ".tmp.abandoned") << "partial";
    load(false);
    // A failed receipt rename leaves no valid pair. Cache is optional.
    fs::remove(receipt);
    fs::create_directory(receipt);
    load(false);
    check(!open().file(), "unpublished image");
    fs::remove(receipt);
    load(false);
    load(true);
    check(read(fd) == original, "source changed");
    for (const auto& p : fs::directory_iterator(fs::path(path).parent_path()))
        check(p.path().string().find(".tmp.") == std::string::npos || p.path() == image + ".tmp.abandoned",
              "temp leak");
}

void test_short_read(const std::string& path) {
    core::LoadPlan plan;
    core::LoadItem item;
    item.file = plan.file(path);
    Bytes bytes(stride * (experts + 1));
    bool completed = false;
    item.ready = std::make_shared<std::function<void()>>([&] { completed = true; });
    item.bytes = stride;
    for (int i : {0, 2}) {
        item.off = i * stride;
        item.host = bytes.data() + item.off;
        plan.add(item);
    }
    std::string error;
    check(!core::Loader(2).run(plan, error, true) && !completed && !error.empty(), "short read");
}

// Hold the next read behind the first layer's seed. Running completions
// only after the file pass would never release the second span.
void test_overlap(const std::string& path) {
    core::LoadPlan plan;
    core::LayerPipeline pipeline(2);
    const int source = plan.file(path);
    std::array<Bytes, 2> data{Bytes(stride), Bytes(stride)};
    auto second = std::make_shared<core::HostSpan>(data[1].data());
    int next = 0;
    for (int l : {0, 1}) {
        core::LoadItem item;
        item.file = source;
        item.expert = true;
        item.off = l * stride;
        item.bytes = stride;
        item.host = data[l].data();
        if (l) item.span = second;
        item.ready = std::make_shared<std::function<void()>>([&, l] {
            pipeline.complete(l, [] { return true; }, [&](int layer) {
                if (layer == 0) second->backed(data[1].data());
                return layer == next++;
            });
        });
        plan.add(item);
    }
    plan.after_reads([&](std::string& err) { return pipeline.finish(err); });
    std::string error;
    check(core::Loader(2).run(plan, error, true) && next == 2, "read/seed overlap");
}

void test_pipeline() {
    std::string err;
    core::LayerPipeline pipe(4);
    std::array<int, 4> data{};
    std::vector<int> order;
    std::latch later(1), seeded(1);
    auto seed = [&](int l) {
        check(data[l] == l + 1, "incomplete layer");
        order.push_back(l);
        if (l == 1) seeded.count_down();
        return true;
    };
    auto place = [&](int l) {
        pipe.complete(l, [&] { data[l] = l + 1; return true; }, seed);
    };
    std::jthread first([&] { later.wait(); place(0); });
    std::jthread second([&] { place(1); later.count_down(); seeded.wait(); place(2); });
    place(3);
    first.join();
    second.join();
    check(pipe.finish(err) && order == std::vector<int>({0, 1, 2, 3}), "ordered seed");

    for (int fault = 0; fault < 5; ++fault) {
        core::LayerPipeline failed(2);
        int calls = 0;
        if (fault != 0)
            failed.complete(0, [&] {
                if (fault == 1) throw std::runtime_error("prepare");
                return fault != 2;
            }, [&](int) {
                ++calls;
                if (fault == 4) throw std::runtime_error("copy");
                return false;
            });
        failed.complete(1, [] { return true; }, [&](int) { ++calls; return true; });
        check(!failed.finish(err) && !err.empty() && calls == (fault >= 3), "propagate failure");
    }
}
}  // namespace

int main(int argc, char** argv) {
    if (argc == 2) {
        std::ifstream mapping(std::string(argv[1]) + ".mapping");
        std::string id((std::istreambuf_iterator<char>(mapping)), {});
        check(!id.empty(), "missing fixture identity");
        test_image(argv[1], id, true);
        return 0;
    }
    test_pipeline();
    std::string temp = (fs::temp_directory_path() / "layers.XXXXXX").string();
    check(mkdtemp(temp.data()) != nullptr, "temp directory");
    const auto path = temp + "/source";
    {
        std::ofstream out(path, std::ios::binary);
        for (size_t i = 0; i < stride * experts; ++i) out.put((char) (i * 37 + i / 51));
    }
    test_image(path, std::string(64, 'a'), false);
    test_short_read(path);
    test_overlap(path);
    fs::remove_all(temp);
}
