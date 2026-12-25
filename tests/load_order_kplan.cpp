// CPU contract: native load follows KIR load_order, and kplan defaults select
// the implemented kernel. Swapped order or an unimplemented kernel fails closed.
#include "plan.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "load-order kplan: %s\n", what);
        std::exit(1);
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: kestrel-load-order-kplan-test MODEL_DIR\n");
        return 2;
    }
    const fs::path root = argv[1];
    std::string err;
    kestrel::LayoutMapping mapping;
    if (!kestrel::load_layout_mapping(root, {}, mapping, err)) {
        std::fprintf(stderr, "load-order kplan: fixture mapping must load: %s\n", err.c_str());
        return 1;
    }
    std::map<std::string, kestrel::KirTensor> tensors;
    if (!kestrel::load_kir_tensors(root, {}, tensors, err)) {
        std::fprintf(stderr, "load-order kplan: fixture KIR tensors must load: %s\n", err.c_str());
        return 1;
    }
    std::vector<std::string> visited;
    check(kestrel::follow_kir_load_order(root, mapping, tensors, visited, err),
          "load must follow the recorded KIR load_order");
    check(visited == mapping.load_order, "visited sequence is the KIR load_order");
    check(!visited.empty() && visited.front() == mapping.load_order.front(),
          "load starts at the first KIR load_order tensor");

    auto swapped = mapping;
    check(swapped.load_order.size() >= 2, "fixture load_order has at least two tensors");
    std::swap(swapped.load_order[0], swapped.load_order[1]);
    check(!kestrel::follow_kir_load_order(root, swapped, tensors, visited, err),
          "swapped load_order must fail");
    check(err.find("load_order") != std::string::npos, "swapped order names load_order");

    kestrel::PlanDefaults defaults;
    check(kestrel::load_kplan_defaults(root, {}, defaults, err), "kplan defaults must load");
    kestrel::SelectedKernel selected;
    check(kestrel::select_kplan_kernel(defaults, selected, err),
          "recorded kplan default must select the implemented kernel");
    check(selected.kernel == defaults.kernel, "selected kernel is the recorded default");
    if (selected.family == "mistral5") {
        check(selected.kernels["experts"] == "basalt.mistral5.mxfp4", "Nano experts kernel");
        check(selected.kernels["projections"] == "basalt.mistral5.bf16", "Nano projections kernel");
    } else {
        check(selected.family == "museglimmer", "Muse family");
        check(selected.kernels["mlp"] == "basalt.museglimmer.nvfp4", "Muse MLP kernel");
        check(selected.kernels["attention"] == "basalt.museglimmer.w4a16-nvfp4",
              "Muse attention kernel");
    }

    auto bad = defaults;
    bad.kernel = "kestrel-basalt/unimplemented/fp4";
    check(!kestrel::select_kplan_kernel(bad, selected, err),
          "unimplemented kernel default must fail closed");
    check(err.find("unimplemented kernel") != std::string::npos,
          "unimplemented kernel is named");

    std::printf("load-order kplan cpu checks passed family=%s kernel=%s tensors=%zu\n",
                selected.family.c_str(), defaults.kernel.c_str(), mapping.load_order.size());
    return 0;
}
