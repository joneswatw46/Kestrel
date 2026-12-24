#include "full_index.hpp"
#include "resident_layout.hpp"
#include "resident.hpp"
#include <iostream>

using namespace bench;
using namespace bench::full_index;

namespace {
struct NativeSource {
    const std::map<string, kestrel::Tensor>& table;
    std::vector<string>& reads;
    enum Fault { none, short_read, gap, io_error } fault = none;
    const auto& tensors() const { return table; }
    void read_chunks(const string& name, size_t chunk, auto sink) const {
        if (!chunk) throw std::logic_error("zero upload chunk size");
        reads.push_back(name);
        const auto& tensor = table.at(name);
        for (size_t offset = 0; offset < tensor.size; offset += chunk) {
            if (offset && fault == short_read) return;
            if (offset && fault == io_error) throw std::ios_base::failure("read failed");
            // Give successive chunks distinct bytes to expose stale tail copies.
            Bytes bytes(std::min<size_t>(chunk, tensor.size - offset),
                        static_cast<std::uint8_t>(name.front() + offset / chunk));
            const auto at = offset && fault == gap ? offset + 1 : offset;
            sink(at, std::span<const std::uint8_t>(bytes));
        }
    }
};

template<class F>
void reject(const char* test, F run) {
    try {
        run();
    } catch (const std::runtime_error&) {
        return;
    }
    throw std::runtime_error(string("accepted ") + test);
}

void check_chunk_retry() {
    // The second shard starts with a full chunk followed by a two-byte tail.
    constexpr size_t chunk = 4u << 20;
    const std::map<string, kestrel::Tensor> tensors{
        {"head", {"a", "BF16", {1}, 80, 2, {}}},
        {"large", {"b", "BF16", {chunk / 2 + 1}, 112, chunk + 2, {}}},
        {"tail", {"b", "BF16", {1}, 114 + chunk, 2, {}}}};
    const auto plan = resident_detail::build(tensors, 3, 2, chunk + 6, 0);
    std::vector<string> reads;
    NativeSource source{tensors, reads};
    Bytes output(plan.bytes);
    auto upload = [&] {
        reads.clear();
        std::fill(output.begin(), output.end(), 0);
        device::upload_resident(source, plan, [&](uint64_t at, auto piece) {
            if (at > output.size() || piece.size() > output.size() - at)
                throw std::logic_error("copy out of bounds");
            std::copy(piece.begin(), piece.end(), output.begin() + at);
        });
    };
    Bytes expected{'h', 'h', 0, 0};
    expected.insert(expected.end(), chunk, 'l');
    expected.resize(chunk + 10, 0);
    for (auto fault : {NativeSource::short_read, NativeSource::gap, NativeSource::io_error}) {
        source.fault = fault;
        reject("broken second shard", upload);
        if (reads != std::vector<string>{"head", "large"} || output != expected)
            throw std::runtime_error("read or copied past broken chunk");
    }
    source.fault = NativeSource::none;
    upload();
    expected[chunk + 4] = expected[chunk + 5] = 'm';
    expected[chunk + 8] = expected[chunk + 9] = 't';
    if (reads != std::vector<string>{"head", "large", "tail"} || output != expected)
        throw std::runtime_error("incomplete resident retry after chunk failure");
}
} // namespace

int main() try {
    check_chunk_retry();
    // The two shards use different header lengths. A scale may precede
    // its own weight or be stored in another shard.
    const string rows =
        "embedding a 80 8 0\n"
        "layers.0.experts.0.w1.weight a 88 1572864 0\n"
        "layers.0.experts.0.w2.weight_scale a 1572952 98304 128\n"
        "layers.0.experts.0.w1.weight_scale b 112 98304 24\n"
        "layers.0.experts.0.w2.weight b 98416 1572864 0\n";
    const Range shards[] = {{"a", 80, 1671176}, {"b", 112, 1671168}};
    auto valid = parse(rows, 5);
    layout(valid, shards, 3342344, 2);
    const size_t offsets[] = {0, 8, 1572872, 1671176, 1769480};
    for (size_t i = 0; i < valid.size(); ++i)
        if (valid[i].dest != offsets[i]) throw std::runtime_error("wrong destination");
    if (valid[3].source.start != 112 || valid[3].groups != 24 || valid[2].groups != 128)
        throw std::runtime_error("wrong scale layout");

    // Name order differs from source order. Only the device offsets gain
    // padding, including where a new shard follows a two-byte tensor.
    std::map<string, kestrel::Tensor> native{
        {"z", {"a", "BF16", {3}, 80, 6, {}}},
        {"a", {"a", "F32", {1}, 86, 4, {}}},
        {"y", {"a", "BF16", {1}, 90, 2, {}}},
        {"b", {"b", "F32", {1}, 112, 4, {}}}};
    auto resident = resident_detail::build(native, 4, 2, 16, 0);
    if (resident.bytes != 20 || resident.offsets.at("z") != 0 ||
        resident.offsets.at("a") != 8 || resident.offsets.at("y") != 12 ||
        resident.offsets.at("b") != 16 || native.at("a").offset != 86)
        throw std::runtime_error("wrong resident alignment");

    std::vector<string> reads;
    NativeSource source{native, reads};
    reject("partial upload", [&] {
        device::upload_resident(source, resident, [](uint64_t at, auto) {
            if (at == 8) throw std::runtime_error("copy failed");
        });
    });
    if (reads != std::vector<string>{"z", "a"})
        throw std::runtime_error("resident upload did not stop in source order");
    reads.clear();
    Bytes output(resident.bytes, 0);
    device::upload_resident(source, resident, [&](uint64_t at, auto piece) {
        std::copy(piece.begin(), piece.end(), output.begin() + at);
    });
    if (reads != std::vector<string>{"z", "a", "y", "b"} ||
        output != Bytes{'z','z','z','z','z','z',0,0,'a','a','a','a','y','y',0,0,'b','b','b','b'})
        throw std::runtime_error("wrong resident upload order or bytes after retry");
    auto incomplete = resident;
    incomplete.order.pop_back();
    reads.clear();
    reject("partial resident plan", [&] {
        device::upload_resident(source, incomplete, [](auto, auto) {});
    });
    if (!reads.empty()) throw std::runtime_error("incomplete plan read native data");
    reject("missing resident tensor", [&] { resident_detail::build(native, 5, 2, 16, 0); });
    reject("missing resident shard", [&] { resident_detail::build(native, 4, 3, 16, 0); });
    reject("missing resident scale", [&] { resident_detail::build(native, 4, 2, 16, 1); });
    reject("resident source gap", [&] {
        auto gap = native;
        ++gap.at("a").offset;
        resident_detail::build(gap, 4, 2, 16, 0);
    });
    reject("resident padding overflow", [] {
        std::map<string, kestrel::Tensor> huge{
            {"x", {"a", "BF16", {}, 0, UINT64_MAX - 1, {}}},
            {"y", {"b", "U8", {}, 0, 1, {}}}};
        resident_detail::build(huge, 2, 2, UINT64_MAX, 0);
    });
    const string expert = "layers.0.experts.0.w1.weight";
    const std::map<string, kestrel::Tensor> paired{
        {expert, {"b", "U8", {4096, 384}, 112, 1572864, expert + "_scale"}},
        {expert + "_scale", {"a", "U8", {4096, 24}, 80, 98304, {}}}};
    auto linear = resident_detail::build(paired, 2, 2, 1671168, 1);
    if (linear.bytes != 1671168 || linear.offsets.at(expert + "_scale") != 0 ||
        linear.offsets.at(expert) != 98304)
        throw std::runtime_error("wrong resident expert layout");

    // A valid hit skips native metadata. Syntax and layout failures both
    // discard the whole cached candidate before reading the original once.
    auto check_load = [&](std::string_view cached, bool expect_hit) {
        int reads = 0;
        bool hit = !expect_hit;
        auto entries = load(cached, 5, shards, 3342344, 2, hit, [&] {
            ++reads;
            return parse(rows, 5);
        });
        if (hit != expect_hit || reads != (expect_hit ? 0 : 1))
            throw std::runtime_error("incorrect cache fallback");
        for (size_t i = 0; i < entries.size(); ++i)
            if (entries[i].dest != offsets[i] || entries[i].name != valid[i].name)
                throw std::runtime_error("wrong restored index");
    };
    check_load(rows, true);
    check_load({}, false);
    check_load(rows + "tail", false);
    auto stale = rows;
    stale.replace(stale.find("embedding"), 9, "incorrect");
    stale.replace(stale.find("98416"), 5, "98415");
    check_load(stale, false);
    bool hit = true;
    reject("invalid native layout after cache miss", [&] {
        load(stale, 5, shards, 3342344, 2, hit, [&] { return parse(stale, 5); });
    });
    reject("wrong native tensor count", [&] {
        load({}, 6, shards, 3342344, 2, hit, [&] { return valid; });
    });
    reject("native I/O failure", [&] {
        load(stale, 5, shards, 3342344, 2, hit, []() -> std::vector<Entry> {
            throw std::runtime_error("source unreadable");
        });
    });
    if (hit) throw std::runtime_error("failed rebuild reported a hit");

    const Range small[] = {{"a", 80, 8}};
    auto tiny = parse("x a 80 8 0\n", 1);
    layout(tiny, small, 8, 0);
    reject("duplicate shard payload", [] {
        const Range repeated[] = {{"a", 8, 8}, {"a", 8, 8}};
        auto entries = parse("x a 8 8 0\ny a 8 8 0\n", 2);
        layout(entries, repeated, 16, 0);
    });
    reject("overflowing shard payload", [] {
        const Range huge[] = {{"a", UINT64_MAX, 1}};
        auto entries = parse("x a 18446744073709551615 1 0\n", 1);
        layout(entries, huge, 1, 0);
    });

    reject("trailing partial row", [&] { parse(rows + "tail b 1", 5); });
    reject("extra row", [&] { parse(rows + "tail b 1 1 0\n", 5); });
    reject("missing row", [&] { parse(rows, 6); });
    reject("short row", [] { parse("a file 0 1\n", 1); });
    reject("missing newline", [] { parse("a file 0 1 0", 1); });
    reject("overflow", [] { parse("a file 18446744073709551616 1 0\n", 1); });
    reject("signed integer", [] { parse("a file 10 -1 0\n", 1); });
    reject("merged records", [] { parse("a\nb file 0 1 0\n", 1); });
    auto bad = [&](const char* test, auto mutate) {
        reject(test, [&] {
            auto entries = valid;
            mutate(entries);
            layout(entries, shards, 3342344, 2);
        });
    };
    bad("duplicate", [](auto& e) { e[0].name = e[1].name; });
    bad("orphan", [](auto& e) { e[1].name = "layers.0.experts.1.w1.weight"; });
    bad("wrong groups", [](auto& e) { e[2].groups = 24; });
    bad("missing groups", [](auto& e) { e[3].groups = 0; });
    bad("misclassified scale", [](auto& e) { e[0].groups = 128; });
    bad("header overlap", [](auto& e) { --e[0].source.start; });
    bad("hole", [](auto& e) { ++e[1].source.start; });
    bad("overlap", [](auto& e) { --e[2].source.start; });
    bad("wrong shard", [](auto& e) { e[3].source.shard = "a"; });
    bad("empty", [](auto& e) { e[0].source.bytes = 0; });
    bad("oversize", [](auto& e) { e.back().source.bytes = UINT64_MAX; });
    bad("missing tail", [](auto& e) { e.pop_back(); });
    bad("unconsumed tail", [](auto& e) { e.push_back(e.front()); });
    reject("wrong total", [&] { layout(valid, shards, 3342343, 2); });
    reject("wrong scale count", [&] { layout(valid, shards, 3342344, 1); });
    std::cout << "TP1 full index passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
