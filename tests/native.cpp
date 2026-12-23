#include "native.hpp"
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
int main() {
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
