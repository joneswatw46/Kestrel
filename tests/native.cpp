#include "native.hpp"
#include "native_prefill.hpp"
#include "native_curve.hpp"
#include "native_metrics.hpp"
#include <sstream>
#include <iostream>
#include <limits>

using namespace kestrel;
using namespace kestrel::native;
static void check(bool ok) {
    if (!ok) throw std::runtime_error("native contract");
}
static void reject(auto op) {
    try { op(); } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("unsafe contract accepted");
}
static void prefill_contract() {
    using Tile = DeltaTile<3072,9216,4608,1536,24,3>;
    struct { int wq=1, wk=2, wv=3, gate=4, decay=5, beta=6; } layer;
    check(projection_pitch(8, 3072, 0) == 3072);
    reject([] { projection_pitch(2, 16, 15); });
    reject([] { projection_pitch(3, 1, INT_MAX); });
    reject([] { projection_pitch(2, 0, 0); });
    for (int n=2; n<=max_chunk; ++n) {
        const auto count = std::size_t(n)*20064;
        std::vector<double> buf(count+2, -1);
        int calls=0, row=0;
        auto fill = [&](int id, double* p, int size, int pitch) {
            check(++calls == id);
            for (int i=0; i<n; ++i)
                for (int j=0; j<size; ++j) {
                    auto& x = p[i*projection_pitch(n,size,pitch)+j];
                    check(x == -1);
                    x = i*10 + id;
                }
        };
        auto advance = [&](double* qkv, double* gate, double* terms, double* dst) {
            check(calls == 6);
            for (int j=0; j<16896; ++j)
                check(qkv[j] == row*10 + (j<3072 ? 1 : j<12288 ? 2 : 3));
            for (int j=0; j<96; ++j) check(terms[j] == row*10 + (j<24 ? 5 : 6));
            for (int j=0; j<1536; ++j) {
                check(gate[j] == row*10+4 && dst[j] == -1);
                dst[j] = row;
            }
            ++row;
        };
        auto run = [&](int rows, std::size_t capacity) {
            return Tile::run(rows, buf.data()+1, capacity, layer, fill, advance);
        };
        reject([&] { run(n,count-1); });
        reject([&] { run(1,count); });
        reject([&] { run(9,9*20064); });
        double* result = run(n,count);
        check(row == n && buf.front() == -1 && buf.back() == -1);
        for (int j=0; j<n*1536; ++j) check(result[j] == j/1536);
    }
}
int main() {
    prefill_contract();
    using sm120_native::Sample;
    using namespace std::chrono_literals;
    Sample s;
    s.token(s.start+25ms);
    s.token(s.start+50ms);
    std::ostringstream pair;
    s.write(pair,0,8,1,8,16,2);
    check(pair.str().find("decode_tps=") == std::string::npos);
    s.token(s.start+75ms);
    std::ostringstream full;
    s.write(full,1,9,2,8,24,3);
    check(full.str().find("ttft_ms=25 prefill_inclusive_tps=360 decode_intervals=2 decode_ms=50 decode_tps=40 ") != std::string::npos);
    try { s.write(full,1,9,2,8,23,3); return 1; } catch (const std::logic_error&) {}
    try { s.write(full,1,9,1,8,24,3); return 1; } catch (const std::logic_error&) {}
    std::string pattern(8, '*');
    for (int i = 0; i < 32; ++i) pattern += i < 4 ? "M-" : "ME";
    const DeviceBudget budget{100,0,40,10};
    auto config = [&](int minor, bool shared, std::uint64_t bytes) {
        return configure(12, minor, shared, pattern, 12, budget, bytes, 10, 20);
    };
    const auto base = table_bytes + 160;
    check(config(0,false,base+20).chunk == 1);
    check(config(0,false,base+159).chunk == 7);
    check(config(0,false,base+160).budget.required() == base+160);
    check(config(0,false,base+999).chunk == max_chunk);
    std::vector<int> curve_ids(curve_limit,42);
    require_request(curve_ids,1,false,Tp1{},true);
    reject([&]{ require_request(curve_ids,1,false); });
    reject([&]{ require_request(curve_ids,2,false,Tp1{},true); });
    curve_ids.push_back(1);
    reject([&]{ require_request(curve_ids,1,false,Tp1{},true); });
    check(configure(12,0,false,pattern,8192,budget,base+160,10,20,true).chunk==8);
    reject([&]{ configure(12,0,false,pattern,8193,budget,base+160,10,20,true); });
    {
        bench::CurveRank rank;
        constexpr size_t count = kDsaTopK+1;
        std::vector<std::uint8_t> pages(totalPageBytes(count));
        for (size_t i=0;i<count;++i) {
            const auto loc = locate(7,i,count);
            auto* page = pages.data()+loc.page*kPageBytes;
            const float scale=1;
            std::memcpy(page+loc.offsets[5],&scale,sizeof(scale));
            if (i+1==count) page[loc.offsets[2]]=0x38;
        }
        rank.query[0]=1;
        rank.heads[0]=1;
        rank.ranked.resize(kDsaTopK);
        rank.ranked[0]=count-1;
        std::iota(rank.ranked.begin()+1,rank.ranked.end(),0u);
        rank.verify(pages,7,count);
        rank.ranked[0]=0;
        try { rank.verify(pages,7,count); return 1; } catch (const std::runtime_error&) {}
    }
    try { config(0,false,base+19); return 1; } catch (const std::runtime_error&) {}
    try { config(1,false,base+160); return 1; } catch (const std::runtime_error&) {}
    reject([&]{ config(0,true,base+160); });
    std::swap(pattern[0],pattern[9]);
    reject([&]{ config(0,false,base+160); });
    pattern.clear();
    reject([&]{ config(0,false,base+160); });
    const int ids[]{0,262143};
    require_request(ids, 2047, false);
    reject([&]{ require_request(ids, 2048, false); });
    reject([&]{ require_request(ids, 0, false); });
    reject([&]{ require_request({}, 1, false); });
    reject([&]{ require_request(ids, 1, true); });
    reject([&]{ require_request(ids, 1, false, Tp1{0,2}); });
    for (int id : {-1,262144}) reject([&]{ require_request({&id,1}, 1, false); });
    check(best({5,7},{5,3}).id == 3 && best({6,7},{5,3}).id == 7);
    for (auto p : {Projection::expand, Projection::reduce}) {
        auto s = shape(p);
        std::string n = p == Projection::expand ? "e.w1.weight" : "e.w2.weight";
        Tensor w{"a","U8",{s.rows,s.packed_stride()},0,1572864,n+"_scale"};
        Tensor scale{"a","U8",{s.rows,s.scale_stride()},0,98304,{}};
        validate_pair(n,p,w,scale);
        auto bad = w;
        bad.dtype = "BF16";
        reject([&]{ validate_pair(n,p,bad,scale); });
        bad = w;
        bad.shape[0]++;
        reject([&]{ validate_pair(n,p,bad,scale); });
        bad = w;
        bad.scale = "other";
        reject([&]{ validate_pair(n,p,bad,scale); });
        scale.size--;
        reject([&]{ validate_pair(n,p,w,scale); });
    }
    try {
        matrix(Tensor{"a","BF16",{UINT32_MAX,UINT32_MAX},0,0,{}},
               "BF16", UINT32_MAX, UINT32_MAX);
        return 1;
    } catch (const std::overflow_error&) {}
    std::cout << "Native contracts OK\n";
}
