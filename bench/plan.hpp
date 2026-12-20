#pragma once
#include "checkpoint.hpp"

namespace bench {
namespace fs = std::filesystem;
using kestrel::Bytes;
using std::size_t;
using std::string;
using std::uint64_t;

struct Range {
    string shard;
    uint64_t start, bytes;
};
struct Matrix {
    bool mx;
    uint64_t rows, groups;
    Range weight, scale;
};
struct Plan {
    std::vector<Matrix> matrices;
    Bytes tiled;
};

string digest(std::span<const std::uint8_t> data);
Bytes tile(const Bytes& linear, size_t groups);
bool read_blob(const fs::path& file, const string& key, string& data, uint64_t& bytes);
size_t write_blob(const fs::path& file, const string& body);
string identity(const fs::path& root, const string& mode, const string& revision,
                const std::vector<string>& names);
Plan select(const fs::path& root, const std::vector<string>& names);
bool restore(const fs::path& file, const string& key, const fs::path& root,
             size_t count, bool tiled, Plan& plan, uint64_t& bytes);
size_t publish(const fs::path& file, const string& key, const Plan& plan);
} // namespace bench
