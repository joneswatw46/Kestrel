#pragma once

#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace kestrel {

// A non-owning index into an immutable KIR order. Keep the vector as the sole
// authority for traversal and serialization. First occurrence wins, like find().
template<class Hash = std::hash<std::string_view>>
class BasicLoadOrderIndex {
public:
    explicit BasicLoadOrderIndex(const std::vector<std::string>& order) {
        positions_.reserve(order.size());
        for (size_t i = 0; i < order.size(); ++i) positions_.emplace(order[i], i);
    }
    BasicLoadOrderIndex(std::vector<std::string>&&) = delete;

    bool contains(std::string_view name) const { return positions_.count(name) != 0; }
    int position(std::string_view name) const {
        const auto it = positions_.find(name);
        return it == positions_.end() ? -1 : static_cast<int>(it->second);
    }
    bool ordered(const std::vector<std::string>& names) const {
        int last = -1;
        for (const auto& name : names) {
            const int at = position(name);
            if (at <= last) return false;
            last = at;
        }
        return true;
    }

private:
    std::unordered_map<std::string_view, size_t, Hash> positions_;
};

using LoadOrderIndex = BasicLoadOrderIndex<>;

}  // namespace kestrel
