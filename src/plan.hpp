#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace kestrel {

// Kernel/layout/context defaults read from execution.kplan after identity verify.
struct PlanDefaults {
    std::string kernel;
    std::string mapping;
    std::string layout_id;
    std::string context;
    std::string rewrite;
    std::map<std::string, std::string> kernels;
    int sm = 0;
    int tp = 0;
    int rank = 0;
};

// Implemented kernel path selected from execution.kplan defaults.
struct SelectedKernel {
    std::string family;
    std::string kernel;
    std::map<std::string, std::string> kernels;
};

// One model.kir tensor record. Runtime load maps live shards from these fields.
struct KirTensor {
    std::string shard;
    std::string dtype;
    std::vector<std::uint64_t> shape;
    std::uint64_t offset = 0;
    std::uint64_t size = 0;
    std::string encoding;
    std::string format;
    std::string layout_path;
    std::string source;
};

// Mapping selected from model.kir / execution.kplan layout identity.
struct LayoutMapping {
    std::string name;
    std::string nibble_pairing;
    std::string restore;
    std::string rewrite;
    int group_values = 0;
    bool remap_nibbles = false;
    std::vector<std::string> load_order;
    std::vector<std::string> source_order;
    std::vector<std::string> expert_roles;
    std::vector<std::vector<std::string>> concat_sources;
};

// Product gate for model.lock / model.kir / execution.kplan.
// pin_official requires the seven files to match tests/sm120.sha256.
// Mock / CPU fixture checks may set pin_official false and still require
// the three files, revision, lock hashes, SM120, rank 0, kernel names,
// and a layout identity the engine can map.
bool verify_startup_plan(const std::filesystem::path& model_dir,
                         const std::filesystem::path& cache_dir,
                         bool pin_official,
                         std::string& err);

// Capture the inputs to one native start. Recheck before transferring its
// bound pack from the adapter to the model, even on a warm cache hit.
using NativeInputCheck = std::function<bool(std::string&)>;
NativeInputCheck watch_native_inputs(const std::filesystem::path& root, std::string& err);

// First load measures the checkpoint and writes the three plan files when
// they are all missing. If any plan file already exists, this is a no-op
// and the caller must verify. A mismatch is never rewritten.
bool ensure_startup_plan(const std::filesystem::path& model_dir,
                         const std::filesystem::path& cache_dir,
                         bool pin_official,
                         std::string& err,
                         const std::string& python = {});

// Shared native verification gate for both model families.
bool verify_native_start(const std::filesystem::path& model_dir,
                         const std::filesystem::path& cache_dir,
                         bool pin_official, std::string& err);

// Read the recorded layout and select the engine mapping. Fails when the
// identity is missing or the engine has no mapping for it.
bool load_layout_mapping(const std::filesystem::path& model_dir,
                         const std::filesystem::path& cache_dir,
                         LayoutMapping& mapping,
                         std::string& err);

// Read per-tensor KIR records used to map official native bytes. Unknown
// formats, missing shard/offset/size, or an empty inventory fail here.
bool load_kir_tensors(const std::filesystem::path& model_dir,
                      const std::filesystem::path& cache_dir,
                      std::map<std::string, KirTensor>& tensors,
                      std::string& err);

// After identity/layout verify, read kernel/layout/context defaults from
// execution.kplan. There is no full autotuner.
bool load_kplan_defaults(const std::filesystem::path& model_dir,
                         const std::filesystem::path& cache_dir,
                         PlanDefaults& defaults,
                         std::string& err);

// Select the implemented kernel path named by kplan defaults. An unimplemented
// default fails closed before GPU.
bool select_kplan_kernel(const PlanDefaults& defaults,
                         SelectedKernel& selected,
                         std::string& err);

// Walk model.kir load_order and require every tensor's format and layout path.
// Swapped or incomplete order fails before GPU. visited is the load sequence.
bool follow_kir_load_order(const std::filesystem::path& model_dir,
                           const LayoutMapping& mapping,
                           const std::map<std::string, KirTensor>& tensors,
                           std::vector<std::string>& visited,
                           std::string& err);

bool is_kestrel_pack(const std::filesystem::path& root);

std::filesystem::path default_plan_cache();

// True when KESTREL_UNPINNED_WEIGHTS is set to a value other than empty or 0.
bool unpinned_weights_env();

// Unpinned launches refuse a cache (or model dir) whose model.lock still names official hashes.
bool refuse_unpinned_official_cache(const std::filesystem::path& model_dir,
                                    const std::filesystem::path& cache_dir,
                                    std::string& err);

// Read model.kir content_id after the plan has been verified.
bool load_kir_content_id(const std::filesystem::path& model_dir,
                         const std::filesystem::path& cache_dir,
                         std::string& content_id,
                         std::string& err);

// Native dense index reuse requires the recorded content_id and matching image size.
bool native_dense_index_matches(const std::string& index_text,
                                const std::string& content_id,
                                std::uint64_t file_size,
                                std::uint64_t expect_size);

}  // namespace kestrel
