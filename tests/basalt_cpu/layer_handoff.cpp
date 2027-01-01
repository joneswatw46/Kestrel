// Exercise the production host loader and cache. A seed here only inspects RAM.
#include "basalt/core/loader.hpp"
#include "core/down_image.hpp"
#include "core/layer_pipeline.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <semaphore>
#include <stdexcept>
#include <thread>

namespace {
using namespace basalt::core;
namespace fs = std::filesystem;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

// With a single reader, holding the first completion until the next range
// lands distinguishes a real handoff from moving the timer or postprocessing
// the whole plan. A short final range must not publish a partial layer.
void exercise(const fs::path& file, bool short_read, bool fail_seed) {
    const std::array<uint8_t, 5> input{1, 2, 3, 4, 5};
    std::ofstream(file, std::ios::binary).write(reinterpret_cast<const char*>(input.data()), input.size());
    std::array<uint8_t, 6> landed{};
    std::array<uint8_t, 2> copy{};
    const auto reader = std::this_thread::get_id();
    std::binary_semaphore started{0}, landed_next{0};
    bool overlap = false, inline_pin = false, finished = false, published = false;
    LayerPipeline pipeline(2);
    std::vector<int> seeds;
    LoadPlan plan;
    LoadItem item;
    item.file = plan.file(file.string());
    item.expert = true;
    item.bytes = 1;
    auto layer = [&](int l) {
        item.independent = true;
        item.ready = std::make_shared<std::function<void()>>([&, l] {
            pipeline.complete(l, [&] {
                if (l == 0) {
                    started.release();
                    overlap = std::this_thread::get_id() != reader &&
                              landed_next.try_acquire_for(std::chrono::seconds(5));
                }
                return landed[3 * l] == input[3 * l] && landed[3 * l + 1] == input[3 * l + 1];
            }, [&](int n) {
                seeds.push_back(n);
                return !fail_seed;
            });
            finished = true;
        });
        for (int i : {1, 0}) { // two distinct tasks sharing one completion
            item.off = 3 * l + i;
            item.host = landed.data() + item.off;
            plan.add(item);
        }
    };
    layer(0);
    item.independent = false;
    item.off = 2;
    item.host = &landed[2];
    item.ready = std::make_shared<std::function<void()>>([&] {
        inline_pin = std::this_thread::get_id() == reader && started.try_acquire_for(std::chrono::seconds(5));
        landed_next.release();
    });
    plan.add(item);
    if (short_read) {
        item.independent = true;
        item.ready = std::make_shared<std::function<void()>>([] { std::abort(); });
        for (int i : {3, 5}) {
            item.off = i;
            item.host = &landed[i];
            plan.add(item);
        }
    } else {
        layer(1);
    }
    LoadItem mirror;
    mirror.from = landed.data();
    mirror.host = copy.data();
    mirror.bytes = copy.size();
    plan.add(mirror);
    plan.after_reads([&](std::string& err) {
        published = true;
        return finished && pipeline.finish(err);
    });
    LoadPlan combined;
    combined.append(plan);
    std::string err;
    const bool ok = Loader(1).run(combined, err, true);
    check(finished && overlap && inline_pin, "reader stalled or completion not drained");
    check(published == !short_read, "published after short read");
    if (short_read || fail_seed) {
        check(!ok && !err.empty() && seeds == std::vector<int>{0} && copy[0] == 0, "failure crossed barrier");
    } else {
        check(ok && seeds == std::vector<int>{0, 1} && copy[0] == 1 && copy[1] == 2, "order or memory round");
    }
}

// Race the last pieces of many groups. A layer cannot seed until both
// pieces land, even when the reader reaches the last layer first.
void parallel(const fs::path& file) {
    constexpr int count = 29;
    LayerPipeline pipeline(count);
    LoadPlan plan;
    std::array<std::array<uint8_t, 2>, count> data{};
    int next = 0;
    LoadItem item;
    item.file = plan.file(file.string());
    item.independent = item.expert = true;
    item.bytes = 1;
    for (int l = count - 1; l >= 0; --l) {
        item.ready = std::make_shared<std::function<void()>>([&, l] {
            pipeline.complete(l, [&] { return data[l][0] == 1 && data[l][1] == 2; },
                              [&](int n) { return n == next++; });
        });
        for (int i : {1, 0}) {
            item.host = &data[l][i];
            item.off = i;
            plan.add(item);
        }
    }
    plan.after_reads([&](std::string& err) { return pipeline.finish(err); });
    std::string err;
    check(Loader(8).run(plan, err, true) && next == count, "lost or reordered layer");
}

// A same-size mutation after open must be repaired before the seed callback,
// even when verification runs off the reader. Fail closed if the source fails.
void damage(const fs::path& file, bool repair) {
    constexpr size_t stride = 32 * 34;
    using Blob = std::array<uint8_t, stride>;
    bool readable = true;
    auto source = [&](int, int, uint8_t* dst, std::string&) {
        std::fill_n(dst, stride, 7);
        return readable;
    };
    auto permute = [](uint8_t* p, int, int) { ++p[0]; };
    std::string err;
    Blob expected{}, actual{};
    {
        DownImage build(file.string(), "fixture", 1, 1, 32, 32, stride, source);
        check(build.open(true, err) && !build.reused(), "cache miss");
        check(basalt::platform::pread_all(build.file()->fd(), expected.data(), stride, 0) &&
              build.prepare(0, expected.data(), permute) && build.finish(err), "build cache");
    }
    DownImage hit(file.string(), "fixture", 1, 1, 32, 32, stride, source);
    check(hit.open(true, err) && hit.reused(), "cache hit");
    {
        std::fstream io(file, std::ios::in | std::ios::out | std::ios::binary);
        check(bool(io.seekp(stride - 1).put(9).flush()), "inject corruption");
    }
    readable = repair;
    LayerPipeline pipeline(1);
    LoadPlan plan;
    bool seeded = false;
    LoadItem item;
    item.independent = item.expert = true;
    item.file = plan.file_fd(hit.file()->fd(), hit.file());
    item.host = actual.data();
    item.bytes = stride;
    item.ready = std::make_shared<std::function<void()>>([&] {
        pipeline.complete(0, [&] { return hit.prepare(0, actual.data(), permute); },
                          [&](int) { seeded = true; return expected == actual; });
    });
    plan.add(item);
    plan.after_reads([&](std::string& e) { return pipeline.finish(e) && hit.finish(e); });
    check(Loader(1).run(plan, err, true) == repair && seeded == repair, "damaged layer reached seed");
}
}  // namespace

int main() {
    std::string temp = (fs::temp_directory_path() / "handoff.XXXXXX").string();
    check(mkdtemp(temp.data()) != nullptr, "temporary directory");
    exercise(temp + "/bytes", false, false);
    exercise(temp + "/bytes", true, false);
    exercise(temp + "/bytes", false, true);
    parallel(temp + "/bytes");
    damage(temp + "/repair", true);
    damage(temp + "/reject", false);
    fs::remove_all(temp);
}
