#pragma once

#include <filesystem>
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
    int sm = 0;
    int tp = 0;
    int rank = 0;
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

// First load measures the checkpoint and writes the three plan files when
// they are all missing. If any plan file already exists, this is a no-op
// and the caller must verify. A mismatch is never rewritten.
bool ensure_startup_plan(const std::filesystem::path& model_dir,
                         const std::filesystem::path& cache_dir,
                         bool pin_official,
                         std::string& err,
                         const std::string& python = {});

// Read the recorded layout and select the engine mapping. Fails when the
// identity is missing or the engine has no mapping for it.
bool load_layout_mapping(const std::filesystem::path& model_dir,
                         const std::filesystem::path& cache_dir,
                         LayoutMapping& mapping,
                         std::string& err);

// After identity/layout verify, read kernel/layout/context defaults from
// execution.kplan. There is no full autotuner.
bool load_kplan_defaults(const std::filesystem::path& model_dir,
                         const std::filesystem::path& cache_dir,
                         PlanDefaults& defaults,
                         std::string& err);

std::filesystem::path default_plan_cache();

}  // namespace kestrel
