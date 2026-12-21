#include "tp1.hpp"

#include <array>
#include <stdexcept>

namespace {
void check(bool ok) {
    if (!ok) throw std::runtime_error("TP1 contract violation");
}

template<class Error, class F>
void rejects(F run) {
    try {
        run();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error("unexpected acceptance");
}
} // namespace

int main() {
    kestrel::Tp1 single;
    rejects<std::invalid_argument>([] { kestrel::Tp1{1, 1}; });
    rejects<std::invalid_argument>([] { kestrel::Tp1{-1, 1}; });
    rejects<std::invalid_argument>([] { kestrel::Tp1{0, 0}; });
    rejects<std::invalid_argument>([] { kestrel::Tp1{0, 2}; });
    std::array<int, 3> values{9, -5, 12};
    for (auto n : {0, 1, 3}) {
        auto part = std::span<int>(values).first(n);
        auto sum = single.all_reduce_sum(part);
        auto gathered = single.all_gather(std::span<const int>(part));
        check(sum.data() == part.data() && sum.size() == part.size());
        check(gathered.data() == part.data() && gathered.size() == part.size());
    }
    check(values == std::array<int, 3>{9, -5, 12});
    using Budget = kestrel::DeviceBudget;
    constexpr auto limit = std::numeric_limits<std::uint64_t>::max();
    check(Budget{63'283'851'710, 5, 7, 11}.required() == 63'283'851'733);
    check(Budget{limit - 3, 1, 1, 1}.required() == limit);
    rejects<std::overflow_error>([] { Budget{limit, 1, 0, 0}.required(); });
    rejects<std::overflow_error>([] { Budget{1, 0, limit, 0}.required(); });
    rejects<std::overflow_error>([] { Budget{limit - 2, 1, 1, 1}.required(); });
}
