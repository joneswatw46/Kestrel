#include "core/down_image.hpp"
#ifdef KESTREL_FIXTURES
#include "models/mistral5/native_pack.hpp"
#endif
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

template<class Make>
void test_image(const std::string& path, Make make, bool fixture) {
    const auto old = platform::OpenedFile::open(path);
    check(old && old->size() == stride * experts, "source size");
    const Bytes original = read(old->fd());
    const Bytes expected = reference(old->fd());
    check(expected != original, "nontrivial permutation");
    const std::string receipt = path + ".mapping";
    std::string err;
    auto load = [&](bool hit, bool late_damage = false) {
        auto entry = make();
        check(entry && entry->open(true, err), "open image");
        check(entry->reused() == hit, "unexpected cache selection");
        if (late_damage) flip(path, 3);
        core::LoadPlan plan;
        core::Loader loader(3);
        core::LayerPipeline pipeline(1);
        Bytes data(expected.size());
        int calls = 0;
        core::LoadItem item;
        item.file = plan.file_fd(entry->file()->fd(), entry->file());
        item.expert = true;
        item.ready = std::make_shared<std::function<void()>>([&] {
            pipeline.complete(0, [&] {
                return entry->prepare(0, data.data(), kernels::cpu::mxfp4_permute_down_colmajor);
            }, [&](int) {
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
        plan.after_reads([&](std::string& error) { return pipeline.finish(error) && entry->finish(error); });
        check(loader.run(plan, err, true) && calls == 1 && data == expected, "prepared bytes");
        check(fs::file_size(path) == expected.size() && read(entry->file()->fd()) == expected, "bound file");
        check(read(platform::OpenedFile::open(path)->fd()) == expected, "published layout");
        if (fixture) std::cout.write((const char*) data.data(), data.size());
    };
    if (!fixture) {
        // Incomplete work cannot publish even after the temporary exists.
        auto interrupted = make();
        check(interrupted->open(true, err) && !interrupted->finish(err), "partial publish");
        check(read(platform::OpenedFile::open(path)->fd()) == original, "premature replacement");
        interrupted.reset();

        // Exercise competing cold publishers and parallel digest startup.
        constexpr int writers = 4;
        std::latch planned(writers);
        std::vector<std::jthread> jobs;
        std::array<int, writers> ok{};
        for (int i = 0; i < writers; ++i) {
            jobs.emplace_back([&, i] {
                auto entry = make();
                std::string error;
                bool opened = entry->open(true, error);
                planned.arrive_and_wait();
                if (!opened || entry->reused()) return;
                auto data = read(entry->file()->fd());
                ok[i] = entry->prepare(0, data.data(), kernels::cpu::mxfp4_permute_down_colmajor) &&
                        data == expected && entry->finish(error);
            });
        }
        jobs.clear();
        for (int result : ok) check(result, "concurrent cold writer");
        auto probe = make();
        check(probe->open(true, err), "competing writers");
        load(probe->reused());
    } else {
        load(false);
    }
    load(true);
    flip(path, stride - 1);
    load(false);
    if (fixture) return;

    fs::resize_file(path, stride);
    load(false);
    fs::resize_file(path, stride * experts + 1);
    load(false);
    for (size_t pos : {std::string("MXFP4 up+colmajor-down v").size(), size_t(4),
                       std::string("MXFP4 up+colmajor-down v2\n").size()}) {
        flip(receipt, pos);
        load(false);
    }
    flip(receipt, fs::file_size(receipt) - 1);
    load(false);
    fs::resize_file(receipt, 5);
    load(false);
    load(true, true);
    load(true);
    for (bool hit : {false, true}) {
        auto rows = make();
        check(rows->open(false, err) && rows->reused() == hit && read(rows->file()->fd()) == original,
              "column to row fallback");
    }
    load(false);
    load(true);
    fs::remove(receipt);
    std::ofstream(path + ".tmp.abandoned") << "partial";
    load(false);
    {
        auto failed = make();
        fs::remove(receipt);
        check(failed->open(true, err), "open before failed rename");
        auto data = read(failed->file()->fd());
        fs::create_directory(receipt);
        check(failed->prepare(0, data.data(), kernels::cpu::mxfp4_permute_down_colmajor) &&
              !failed->finish(err), "publish failure");
        fs::remove(receipt);
    }
    load(false);
    load(true);
    check(read(old->fd()) == original, "prior open descriptor changed");
    for (const auto& p : fs::directory_iterator(fs::path(path).parent_path()))
        check(p.path().string().find(".tmp.") == std::string::npos || p.path() == path + ".tmp.abandoned",
              "temp leak");
}

void private_file(const std::string& path, const std::string& bytes) {
    std::ofstream out(path, std::ios::binary);
    out << bytes;
    out.close();
    check(out.good(), "write private test file");
    fs::permissions(path, fs::perms::owner_read | fs::perms::owner_write);
}

void test_cleanup(const std::string& temp, const std::string& source) {
    const std::string root = temp + "/cache", outside = temp + "/outside";
    fs::create_directory(root);
    fs::create_directory(outside);
    const std::string id(64, 'c'), name = "native-experts-" + id + ".bin";
    const std::string path = root + "/" + name, other = outside + "/" + name;
    const auto file = platform::OpenedFile::open(source);
    const Bytes rows = read(file->fd()), columns = reference(file->fd());
    const auto raw = temp + "/alias.safetensors";
    const auto raw_target = path + ".tmp.sOurCe";
    private_file(raw_target, "source via alias");
    fs::create_symlink(raw_target, raw);
    const std::string pack = temp + "/model.kestrel", packed = pack + "/native-experts.bin";
    fs::create_directory(pack);
    private_file(packed, "pack input");
    private_file(pack + "/kestrel.manifest", "fixture");
    core::ExpertCacheScope scope{root, id, 2, {source, raw, packed}};
    bool fail = false;
    auto make = [&](const std::string& dest, const core::ExpertCacheScope& policy) {
        return std::make_unique<core::DownImage>(dest, id, 1, experts, width, hidden, stride,
            [&](int, int e, uint8_t* data, std::string&) {
                return !fail && platform::pread_all(file->fd(), data, stride, e * stride);
            }, policy);
    };
    auto image = [&] { return make(path, scope); };
    std::string err;
    const std::string legacy = path + ".wd1.0";
    const std::string receipt = "Kestrel MXFP4 up+colmajor-down v1\n" + id + "\n";
    private_file(path, std::string(rows.begin(), rows.end()));
    private_file(path + ".mapping", id);
    private_file(legacy, std::string(columns.begin(), columns.end()));
    auto old_receipt = [&](const std::string& layer, int index) {
        std::string instance;
        check(platform::OpenedFile::open(layer)->identity(instance), "old identity");
        private_file(layer + ".receipt", receipt + "source\n" + std::to_string(index) + " 0 2 256 256 69632\n" +
                     instance + "\n" + std::string(64, '\0'));
    };
    old_receipt(legacy, 0);
    // The inactive drafter can also have an obsolete image.
    private_file(path + ".wd1.1", "old drafter");
    old_receipt(path + ".wd1.1", 1);
    const std::vector<std::string> abandoned{".tmp", ".tmp.abc123", ".mapping.tmp.dEf456",
                                             ".wd1.0.tmp.123ABC", ".wd1.1.receipt.tmp.456DEF"};
    for (const auto& tail : abandoned) private_file(path + tail, "abandoned");
    const auto foreign = root + "/native-experts-" + std::string(64, 'd') + ".bin.tmp.abc123";
    for (const auto& keep : {foreign, other + ".tmp.abc123", path + ".tmp.abc123.pack", path + ".wd1.10",
                              path + ".tmp.abandoned", path + ".tmp.AA.kestrel", path + ".tmp.random.basalt"})
        private_file(keep, "unrelated");
    fs::create_symlink(other + ".tmp.abc123", path + ".tmp.oUT123");
    fs::create_symlink(packed, path + ".wd1.0.tmp.pAcK01");
    fs::create_hard_link(source, path + ".tmp.hArD01");
    fs::create_directory(path + ".tmp.Folder");
    auto intact = [&] {
        check(fs::exists(legacy) && fs::exists(legacy + ".receipt"), "premature v1 cleanup");
        for (const auto& tail : abandoned) check(fs::exists(path + tail), "premature temp cleanup");
        check(read(platform::OpenedFile::open(path)->fd()) == rows, "previous layout lost");
    };
    const auto prepare = [&](core::DownImage& entry, Bytes& data) {
        data = read(entry.file()->fd());
        check(entry.prepare(0, data.data(), kernels::cpu::mxfp4_permute_down_colmajor) && data == columns,
              "cleanup layer ready");
    };
    fail = true;
    check(!image()->open(true, err), "failed source build");
    fail = false;
    intact();
    {
        auto entry = image();
        check(entry->open(true, err) && !entry->reused(), "upgrade miss");
        Bytes data;
        prepare(*entry, data);
        // Damage the freshly written temporary after the pipeline has
        // already verified and seeded its RAM copy.
        for (const auto& p : fs::directory_iterator(root)) {
            auto current = platform::OpenedFile::open(p.path());
            std::string a, b;
            if (current && current->identity(a) && entry->file()->identity(b) && a == b) flip(p.path(), stride - 1);
        }
        check(!entry->finish(err), "bad disk image published");
    }
    intact();
    check(!make(other, scope)->open(true, err), "outside cache directory");
    for (const auto& dir : {pack, temp + "/alias-cache", temp + "/alias-cache/.", temp + "/model.basalt"}) {
        if (dir == temp + "/alias-cache") fs::create_directory_symlink(outside, dir);
        if (dir == temp + "/model.basalt") fs::create_directory(dir);
        auto bad = scope;
        bad.root = dir;
        check(!make(dir + "/" + name, bad)->open(true, err), "unsafe cache root accepted");
    }
    {
        auto active = image(), entry = image();
        check(active->open(true, err) && entry->open(true, err), "two builders");
        Bytes data;
        prepare(*entry, data);
        intact();
        check(entry->finish(err), "verified upgrade");
        for (const auto& tail : abandoned) check(!fs::exists(path + tail), "stale temp survived");
        for (const auto& tail : {".wd1.0", ".wd1.0.receipt", ".wd1.1", ".wd1.1.receipt"})
            check(!fs::exists(path + tail), "v1 file survived upgrade");
        // The other pending writer still has to be able to rename its file.
        prepare(*active, data);
        check(active->finish(err), "live temporary was collected");
    }
    private_file(legacy, "old");
    old_receipt(legacy, 0);
    private_file(legacy, "unrelated replacement");
    {
        auto entry = image();
        check(entry->open(true, err), "open after layer replaced");
        Bytes data;
        prepare(*entry, data);
        check(entry->finish(err) && fs::exists(legacy), "stale receipt removed wrong file");
    }
    // An interrupted upgrade can leave cleanup outstanding on a cache hit.
    private_file(legacy, std::string(columns.begin(), columns.end()));
    private_file(path + ".tmp.abc123", "orphan");
    auto hit = image();
    check(hit->open(true, err) && hit->reused() && fs::exists(legacy), "cleanup before hit verified");
    Bytes data;
    prepare(*hit, data);
    check(hit->finish(err) && !fs::exists(legacy) && !fs::exists(path + ".tmp.abc123"), "missed hit cleanup");
    // Model planning may receive a trailing slash, parent references or
    // a symlinked HOME. All must bind the same real cache directory.
    fs::create_directory_symlink(temp, temp + "/home-link");
    for (const auto& dir : {root + "/", outside + "/../cache", temp + "/home-link/cache"}) {
        auto alias = scope;
        alias.root = dir;
        auto reader = make((fs::path(dir) / name).string(), alias);
        check(reader->open(true, err) && reader->reused(), "equivalent cache root rejected");
        prepare(*reader, data);
        check(reader->finish(err), "equivalent cache root cleanup");
    }
    // Replacing a column image with rows does not invalidate verified
    // readers of the unlinked column descriptor. Only the new generation
    // can authorize cleanup of entries that appeared after publication.
    auto old_reader = image();
    check(old_reader->open(true, err) && old_reader->reused(), "open concurrent reader");
    prepare(*old_reader, data);
    check(image()->open(false, err), "concurrent row replacement");
    private_file(path + ".tmp.abc123", "new generation");
    check(old_reader->finish(err) && read(old_reader->file()->fd()) == columns &&
          fs::exists(path + ".tmp.abc123"), "replaced reader failed or swept newer generation");
    check(image()->open(false, err) && !fs::exists(path + ".tmp.abc123"), "row placement cleanup");
    check(fs::exists(source) && read(file->fd()) == rows && fs::exists(raw) && fs::exists(packed), "source removed");
    check(fs::is_symlink(path + ".tmp.oUT123") && fs::is_symlink(path + ".wd1.0.tmp.pAcK01") &&
          fs::equivalent(source, path + ".tmp.hArD01") && fs::is_directory(path + ".tmp.Folder"),
          "link or subdirectory removed");
    for (const auto& keep : {foreign, other + ".tmp.abc123", path + ".tmp.abc123.pack", path + ".wd1.10",
                              path + ".tmp.abandoned", path + ".tmp.AA.kestrel", path + ".tmp.random.basalt"})
        check(fs::exists(keep), "unrelated file removed");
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
#ifdef KESTREL_FIXTURES
    if (argc == 3) {
        namespace nano = basalt::models::mistral5;
        nano::Pack pack;
        std::string err;
        if (!nano::open_native(argv[1], pack, err)) throw std::runtime_error(err);
        const auto& shard = pack.native.src.begin()->second.shard;
        check(!nano::native_expert_image(pack, shard, err), "source alias");
        // Only operate on engine paths in this synthetic fixture tree.
        const fs::path root = nano::native_engine_cache_root(pack.native.root);
        const auto base = fs::path(argv[2]).parent_path();
        check(root == base / "plan" || root == base / "home" / ".kestrel", "fixture cache root");
        fs::create_directories(root);
        const auto dest = (root / ("native-experts-" + pack.native.content_id + ".bin")).string();
        const auto stamp = std::string(argv[2]) + ".mapping";
        fs::rename(argv[2], dest);
        fs::rename(stamp, dest + ".mapping");
        private_file(dest + ".tmp.AbC456", "abandoned engine temporary");
        test_image(dest, [&] { return nano::native_expert_image(pack, dest, err); }, true);
        check(!fs::exists(dest + ".tmp.AbC456"), "native cache did not clean its temporary");
        fs::rename(dest, argv[2]);
        fs::rename(dest + ".mapping", stamp);
        return 0;
    }
#else
    (void) argc;
    (void) argv;
#endif
    test_pipeline();
    std::string temp = (fs::temp_directory_path() / "layers.XXXXXX").string();
    check(mkdtemp(temp.data()) != nullptr, "temp directory");
    const auto path = temp + "/source";
    {
        std::ofstream out(path, std::ios::binary);
        for (size_t i = 0; i < stride * experts; ++i) out.put((char) (i * 37 + i / 51));
    }
    const auto source = platform::OpenedFile::open(path);
    const auto cache = temp + "/native-experts.bin";
    fs::copy_file(path, cache);
    std::string id(64, 'a');
    std::ofstream(cache + ".mapping") << id;  // legacy stamp
    int w = width, h = hidden;
    bool fail_read = false;
    auto make = [&] {
        return std::make_shared<core::DownImage>(cache, id, 1, experts, w, h, stride,
            [&](int, int e, uint8_t* dst, std::string&) {
                return !fail_read && platform::pread_all(source->fd(), dst, stride, e * stride);
            });
    };
    test_image(cache, make, false);
    std::string err;
    id[0] = 'b';
    auto miss = make();
    check(miss->open(true, err) && !miss->reused(), "different content id");
    miss.reset();
    id[0] = 'a';
    w /= 2;
    h *= 2;
    miss = make();
    check(miss->open(true, err) && !miss->reused(), "different geometry");
    miss.reset();
    fail_read = true;
    check(!make()->open(true, err), "propagate source failure");
    fail_read = false;
    fs::remove(cache);
    fs::create_symlink(path, cache);
    check(!make()->open(true, err) && fs::is_symlink(cache), "symlink destination");
    fs::remove(cache);
    fs::create_hard_link(path, cache);
    check(!make()->open(true, err) && fs::equivalent(cache, path), "hard link destination");
    test_cleanup(temp, path);
    test_short_read(path);
    test_overlap(path);
    fs::remove_all(temp);
}
