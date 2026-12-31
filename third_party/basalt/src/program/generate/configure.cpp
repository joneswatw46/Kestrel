#include "run.hpp"
#include "session_model.hpp"
#include "../cli/gpu.hpp"
#include "../cli/startup.hpp"

#include "basalt/log.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/models/builtin.hpp"
#include "basalt/program/gpu_select.hpp"
#include "basalt/program/options.hpp"
#include "models/mistral5/native_pack.hpp"
#include "models/museglimmer/native_pack.hpp"

#include <memory>
#include <optional>
#include <vector>

namespace basalt::program::generate {

namespace cli = basalt::program::cli;

int run(int argc, char** argv) {
    basalt::models::register_builtin_models();
    std::unique_ptr<basalt::program::CommonOptions> options;
    const basalt::model::ModelAdapter* adapter = nullptr;
    if (const auto code = cli::start(argc, argv, options, adapter)) return *code;
    basalt::program::CommonOptions& common = *options;
    // Intermediate plan is the load gate. Check it before any CUDA device query or config.
    if (!common.model.empty()) {
        const std::string& model = common.model;
        const bool basalt_pack = model.size() >= 7 && model.compare(model.size() - 7, 7, ".basalt") == 0;
        if (basalt_pack) {
            basalt::log::error("basalt generate", "refusing .basalt pack");
            return 2;
        }
        if (basalt::models::mistral5::is_native_nano_dir(model)) {
            std::string perr;
            if (!basalt::models::mistral5::verify_native_plan(model, perr)) {
                basalt::log::error("basalt generate", "%s", perr.c_str());
                return 2;
            }
        } else if (basalt::models::museglimmer::is_official_dir(model)) {
            std::string perr;
            if (!basalt::models::museglimmer::verify_native_plan(model, perr)) {
                basalt::log::error("basalt generate", "%s", perr.c_str());
                return 2;
            }
        }
    }
    // ---- the GPUs: chosen before any CUDA call, which then sees only them, the main card as device 0
    std::vector<basalt::program::GpuCard> chosen_cards;
    if (const auto code = cli::select_gpus(common, chosen_cards, adapter)) return *code;
    // ---- where every loader reads from: the sections of the .basalt file
    if (const auto code = cli::prepare_model_process(common)) return *code;
    if (adapter == nullptr) {
        basalt::log::error("basalt generate", "--model FILE.basalt is required");
        return 2;
    }
    if (const std::optional<int> code = adapter->run(common, chosen_cards)) return *code;
    return run_session_model(common, *adapter);
}

}
