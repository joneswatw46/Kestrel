#include "models/mistral5/native_pack.hpp"
#include "models/museglimmer/native_pack.hpp"

#include "load_order.hpp"
#include "native_start.hpp"

#include <iostream>
#include <string>
#include <type_traits>

namespace nano = basalt::models::mistral5;
namespace muse = basalt::models::museglimmer;

template<class T> void list(const T& values) {
    for (const auto& v : values) std::cout << ' ' << v;
    std::cout << '\n';
}

template<class Pack>
bool run(const std::string& path, const std::string& dest, std::string& err) {
    int calls = 0;
    auto counted = [&](const std::string& source, Pack& pack, std::string& error) {
        ++calls;
        return open_native(source, pack, error);
    };
    int64_t vocab = 0;
    std::shared_ptr<kestrel::NativeStart> start;
    if (!kestrel::prepare_native<Pack>(path, start, vocab, err, counted)) return false;
    if (dest == "--pause") {
        std::cout << "prepared" << std::endl;
        if (std::cin.get() != '\n') return false;
    }
    const auto request_copy = start;
    start.reset();
    Pack p;
    if (!kestrel::take_native(request_copy, path, p, err, counted)) return false;
    if (dest == "--pause") return true;
    std::string consumed;
    if (vocab <= 0 || p.geo.n_vocab != vocab ||
        kestrel::take_native(request_copy, path, p, consumed, counted) || calls != 1) {
        err = "native pack was not transferred exactly once";
        return false;
    }
    if constexpr (std::is_same_v<Pack, nano::Pack>) {
        std::cout << p.native.kernel << ' ' << p.native.mapping << ' ' << p.geo.exl3_v8 << '\n';
        for (const auto& e : p.experts) {
            std::cout << e.gu_type << ' ' << e.d_type << ' ' << e.offset << ' ' << e.blob_bytes << '\n';
            list(e.expert_gu_type);
            list(e.expert_up_type);
            list(e.expert_d_type);
            list(e.expert_off);
            list(e.expert_bytes);
        }
        if (!native_write_experts(p, dest + ".experts", err) ||
            !native_write_experts(p, dest + ".experts", err)) return false;
    } else {
        std::cout << p.native.selected.kernel << ' ' << p.native.mapping.name << '\n';
    }
    list(p.native.load_order);
    for (const auto& [name, t] : p.tensors) {
        std::cout << name << ' ' << t.type << ' ' << t.offset << ' ' << t.bytes;
        list(t.shape);
    }
    for (const auto& [name, rec] : p.native.recipes) {
        std::cout << name << ' ' << int(rec.kind) << ' ' << rec.type << ' ' << rec.cols;
        if constexpr (std::is_same_v<Pack, nano::Pack>) std::cout << ' ' << rec.pad_to;
        else std::cout << ' ' << rec.slice << ' ' << rec.slices << ' ' << rec.full_k;
        list(rec.srcs);
        list(rec.rows);
    }
    return native_materialize_dense(p, dest, err) && native_materialize_dense(p, dest, err);
}

struct CountingHash {
    static inline size_t calls = 0;
    size_t operator()(std::string_view name) const noexcept {
        ++calls;
        return std::hash<std::string_view>{}(name);
    }
};

static bool linear_index() {
    constexpr size_t n = 100000;
    std::vector<std::string> names;
    for (size_t i = 0; i < n; ++i) names.push_back("tensor." + std::to_string(i));
    kestrel::startup::Window a, b;
    a.include(10, 30);
    b.include(15, 40);
    a.merge(b);
    a.report("dense_read");
    const kestrel::BasicLoadOrderIndex<CountingHash> order(names);
    for (size_t i = 0; i < n; ++i)
        if (order.position(names[i]) != static_cast<int>(i)) return false;
    return order.ordered(names) && !order.ordered({names[1], names[0]}) &&
           !order.contains("missing") && CountingHash::calls >= n && CountingHash::calls < 16 * n;
}

int main(int argc, char** argv) {
    if (argc == 1) return linear_index() ? 0 : 1;
    if (argc != 3) return 2;
    std::string err;
    const bool ok = muse::is_official_dir(argv[1]) ? run<muse::Pack>(argv[1], argv[2], err)
                                                   : run<nano::Pack>(argv[1], argv[2], err);
    if (!ok) std::cerr << err << '\n';
    return ok ? 0 : 1;
}
