#pragma once

#include "plan.hpp"

#include <cstdint>
#include <filesystem>
#include <istream>
#include <map>
#include <string>
#include <vector>

namespace kestrel::muse {

inline constexpr int kTypeF32 = 0;
inline constexpr int kTypeBF16 = 30;
inline constexpr int kTypeNvfp4Planes = 45;
inline constexpr int kTypeMxfp8 = 46;

struct LiveTensor {
    std::string shard;
    std::string dtype;
    std::vector<std::uint64_t> shape;
    std::uint64_t offset = 0;
    std::uint64_t size = 0;
    std::string root;
    std::string source;
};

struct Recipe {
    enum class Kind { Copy, Nvfp4Planes, Scalar, Mxfp8Blocks, Cat } kind = Kind::Copy;
    std::vector<std::string> srcs;
    std::vector<std::int64_t> rows;
    std::int64_t cols = 0;
    int type = 0;
    std::uint64_t bytes = 0;
    std::vector<std::uint64_t> shape;
    int slice = -1;
    int slices = 0;
    std::int64_t full_k = 0;
};

struct NativeIndex {
    std::string root;
    std::string assistant_root;
    std::map<std::string, LiveTensor> live;
    std::map<std::string, KirTensor> kir;
    std::map<std::string, Recipe> recipes;
    LayoutMapping mapping;
    SelectedKernel selected;
    std::vector<std::string> load_order;
    std::string content_id;
    bool dflash = false;
};

bool is_official_dir(const std::filesystem::path& path);
bool index_shards(const std::filesystem::path& root, std::map<std::string, LiveTensor>& live,
                  std::string& err);
bool index_assistant_shard(const std::filesystem::path& root, std::map<std::string, LiveTensor>& live,
                           std::string& err);
bool match_kir(const std::map<std::string, LiveTensor>& live,
               const std::map<std::string, KirTensor>& kir, std::string& err);
bool bind_text_recipes(NativeIndex& ix, std::string& err);
bool realize(const NativeIndex& ix, const std::string& name, std::vector<std::uint8_t>& out,
             std::string& err);
bool open_native_index(const std::filesystem::path& root, const std::filesystem::path& cache,
                       NativeIndex& ix, std::string& err, bool pin_official = true);

std::int64_t pad128(std::int64_t n);
std::uint64_t planes_bytes(std::int64_t rows, std::int64_t K);
std::uint64_t mx8_bytes(std::int64_t rows, std::int64_t K);

struct DenseSlot {
    std::uint64_t bytes = 0;
    std::uint64_t offset = 0;
};

// Reuse a materialized dense image only when the index names every tensor once.
bool reuse_dense_index(std::istream& idx, const std::string& identity,
                       std::map<std::string, DenseSlot>& tensors, std::uint64_t expect,
                       std::string& err);

}  // namespace kestrel::muse
