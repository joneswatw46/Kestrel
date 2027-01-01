#include "plan.hpp"
#include "../third_party/basalt/include/basalt/core/startup_timing.hpp"
#include "nano_exl3.hpp"

#include <filesystem>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

#include <charconv>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <unistd.h>

namespace fs = std::filesystem;

static constexpr const char* kOfficial[] = {
    "consolidated-00001-of-00004.safetensors",
    "consolidated-00002-of-00004.safetensors",
    "consolidated-00003-of-00004.safetensors",
    "consolidated-00004-of-00004.safetensors",
    "consolidated.safetensors.index.json",
    "params.json",
    "tekken.json",
};

static constexpr const char* kMuseOfficial[] = {
    "config.json",
    "hf_quant_config.json",
    "qat_quantization_spec.json",
    "model.safetensors.index.json",
    "model-00001-of-00005.safetensors",
    "model-00002-of-00005.safetensors",
    "model-00003-of-00005.safetensors",
    "model-00004-of-00005.safetensors",
    "model-00005-of-00005.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
};

static bool is_muse_nvfp4_dir(const fs::path& root) {
    return fs::is_regular_file(root / "config.json") &&
           fs::is_regular_file(root / "hf_quant_config.json");
}

#ifndef KESTREL_SOURCE_DIR
#define KESTREL_SOURCE_DIR "."
#endif

static bool ends_with(std::string_view value, std::string_view suffix) {
    return value.size() >= suffix.size() &&
           value.substr(value.size() - suffix.size()) == suffix;
}

static void refuse(const std::string& message) {
    throw std::runtime_error(message);
}

static void check_token(std::string_view token) {
    if (ends_with(token, ".basalt") || token.find(".basalt/") != std::string_view::npos)
        refuse("refusing .basalt pack");
    if (token == "--mxfp8" || token == "--convert" || token == "--convert-mxfp8")
        refuse("refusing converted-pack or load-time MXFP8 startup");
    if (token == "serve")
        refuse("refusing .basalt serve PACK startup");
}

static constexpr int kMinContext = 1024;
static constexpr int kOfficialMaxContext = 1048576;

static bool flag_takes_value(std::string_view arg) {
    return arg == "--expert-cache" || arg == "--pool-workers" ||
           arg == "--tune-prompt-tokens" || arg == "--tune-timeout" || arg == "--tune-budget" ||
           arg == "--kv" || arg == "--kv-resident" ||
           arg == "--model-dir" || arg == "--host" || arg == "--port" || arg == "--engine-bin" ||
           arg == "--python" || arg == "--spec" || arg == "--max-tokens" || arg == "--max-context" ||
           arg == "--slots" || arg == "--script" || arg == "--cache" || arg == "--assistant" ||
           arg == "--convert-kestrel-out";
}

static int bounded_count(std::string_view arg, const std::string& value, int lo, int hi) {
    int n = 0;
    const auto end = value.data() + value.size();
    const auto result = std::from_chars(value.data(), end, n);
    if (result.ec != std::errc{} || result.ptr != end || n < lo || n > hi)
        refuse(std::string(arg) + " requires an integer " + std::to_string(lo) + ".." + std::to_string(hi));
    return n;
}

static int parse_max_context(const std::string& value) {
    if (value.empty()) refuse("--max-context needs an integer");
    char* end = nullptr;
    errno = 0;
    const long parsed = std::strtol(value.c_str(), &end, 10);
    if (errno != 0 || end == value.c_str() || *end != '\0')
        refuse("--max-context needs an integer");
    if (parsed < kMinContext || parsed > kOfficialMaxContext)
        refuse("--max-context is outside 1,024 .. 1,048,576");
    return static_cast<int>(parsed);
}

static std::string find_python(const std::string& given) {
    if (!given.empty()) return given;
    if (const char* env = std::getenv("KESTREL_PYTHON"); env && *env) return env;
    return "python3";
}

static std::string find_service() {
    if (const char* env = std::getenv("KESTREL_TEXT_SERVICE"); env && *env) return env;
    const fs::path compiled = fs::path(KESTREL_SOURCE_DIR) / "text" / "server.py";
    if (fs::is_regular_file(compiled)) return compiled.string();
    refuse("text service server.py is missing");
    return {};
}

static std::string find_engine(const std::string& given, const char* argv0) {
    if (!given.empty()) return given;
    if (const char* env = std::getenv("KESTREL_ENGINE_BIN"); env && *env) return env;
    std::error_code ec;
    const fs::path self = fs::weakly_canonical(fs::path(argv0), ec);
    const fs::path sibling = (ec ? fs::path(argv0) : self).parent_path() / "basalt";
    if (fs::is_regular_file(sibling)) return sibling.string();
    return {};
}

int main(int argc, char** argv) try {
    const kestrel::startup::Stage launch{"launcher"};
    std::string model_dir, host = "127.0.0.1", port = "8080", engine_bin, python, spec, assistant;
    std::string max_tokens = "128", max_context, slots, script, cache, kv, kv_resident;
    std::string experts, workers, prompt, timeout, budget;
    bool auto_tune = false, check_only = false, mock_engine = false, vision = false, spec_given = false;
    bool unpinned_weights = false, convert_kestrel = false;
    std::string convert_out;
    long spec_value = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        check_token(arg);
        if (arg == "--help") {
            std::cout << "kestrel --model-dir DIR [--assistant DIR] [--cache DIR] [--host H] [--port P] [--spec N] [--check]\n"
                         "         [--max-context N] [--max-tokens N] [--slots N] [--mock-engine] [--vision]\n"
                         "         [--unpinned-weights] [--auto-tune] [--kv FORMAT] [--kv-resident MODE]\n"
                         "         [--convert-kestrel] [--convert-kestrel-out DIR.kestrel]\n"
                         "         --model-dir may be a verified .kestrel pack. --cache DIR.kestrel converts on first load.\n"
                         "         --unpinned-weights requires --cache DIR and refuses an official weights cache.\n"
                         "         [--tune-prompt-tokens N] [--tune-timeout SEC] [--tune-budget N]\n"
                         "         Nano only: [--expert-cache auto|N] [--pool-workers N]\n"
                         "         Nano: fp8 only, resident 0 or host. Muse: fp16 (default), fp8, int8, nvfp4,\n"
                         "         resident 0, host or auto. Default resident 0 (VRAM).\n"
                         "         [--engine-bin BIN] [--python PY]\n"
                         "         Nano enables --spec 2 when the native MTP head is present; --spec 0 turns it off.\n"
                         "         Muse --spec is 0..16. Omitted is 16 with a verified --assistant, else 0.\n"
                         "         --slots is 1..64. Default 1 keeps single-slot serve; --slots 6 runs 6 concurrent requests.\n";
            return 0;
        }
        if (arg == "--auto-tune") {
            auto_tune = true;
            continue;
        }
        if (arg == "--check") {
            check_only = true;
            continue;
        }
        if (arg == "--mock-engine") {
            mock_engine = true;
            continue;
        }
        if (arg == "--vision") {
            vision = true;
            continue;
        }
        if (arg == "--unpinned-weights") {
            unpinned_weights = true;
            continue;
        }
        if (arg == "--convert-kestrel") {
            convert_kestrel = true;
            continue;
        }
        if (arg == "--serve") continue;
        if (flag_takes_value(arg)) {
            if (i + 1 >= argc) refuse(std::string("missing ") + std::string(arg));
            const std::string value = argv[++i];
            check_token(value);
            if (arg == "--model-dir") model_dir = value;
            else if (arg == "--host") host = value;
            else if (arg == "--port") port = value;
            else if (arg == "--engine-bin") engine_bin = value;
            else if (arg == "--python") python = value;
            else if (arg == "--spec") {
                spec = value;
                spec_given = true;
            }
            else if (arg == "--max-tokens") max_tokens = value;
            else if (arg == "--max-context") {
                parse_max_context(value);
                max_context = value;
            }
            else if (arg == "--kv" || arg == "--kv-resident") {
                auto& option = arg == "--kv" ? kv : kv_resident;
                if (value.empty()) refuse(std::string(arg) + " needs a value");
                if (!option.empty()) refuse(std::string(arg) + " specified twice");
                option = value;
            }
            else if (arg == "--expert-cache" || arg == "--pool-workers" ||
                     arg == "--tune-prompt-tokens" || arg == "--tune-timeout" || arg == "--tune-budget") {
                auto& option = arg == "--expert-cache" ? experts : arg == "--pool-workers" ? workers :
                               arg == "--tune-prompt-tokens" ? prompt : arg == "--tune-timeout" ? timeout : budget;
                if (!option.empty()) refuse(std::string(arg) + " specified twice");
                if (arg == "--expert-cache" && value != "auto") bounded_count(arg, value, 0, 2147483647);
                if (arg == "--pool-workers") bounded_count(arg, value, 0, 1024);
                if (arg == "--tune-timeout") bounded_count(arg, value, 1, 86400);
                if (arg == "--tune-budget") bounded_count(arg, value, 2, 24);
                if (arg == "--tune-prompt-tokens") bounded_count(arg, value, 0, kOfficialMaxContext - 26);
                option = value;
            }
            else if (arg == "--slots") {
                if (value.empty()) refuse("--slots needs an integer");
                slots = value;
            }
            else if (arg == "--script") script = value;
            else if (arg == "--cache") cache = value;
            else if (arg == "--assistant") assistant = value;
            else if (arg == "--convert-kestrel-out") convert_out = value;
            continue;
        }
        refuse(std::string("unknown argument: ") + std::string(arg));
    }
    if (model_dir.empty() && !cache.empty() && ends_with(fs::path(cache).filename().string(), ".kestrel"))
        model_dir = cache;
    if (model_dir.empty()) refuse("need --model-dir DIR");
    fs::path root = model_dir;
    if (!fs::is_directory(root)) refuse("model directory missing");
    if (fs::exists(root / "model.basalt") || ends_with(root.filename().string(), ".basalt"))
        refuse("refusing .basalt pack");
    const bool kestrel_pack = kestrel::is_kestrel_pack(root);
    const bool muse = is_muse_nvfp4_dir(root);
    const bool nano_exl3 = !muse && kestrel::is_nano_exl3_dir(root);
    if (muse && (!experts.empty() || !workers.empty()))
        refuse("--expert-cache and --pool-workers are Nano only");
    if ((auto_tune || !max_context.empty()) && !prompt.empty() && std::stoi(prompt) + 26 >
        (max_context.empty() ? 8192 : parse_max_context(max_context)))
        refuse("--tune-prompt-tokens must leave 26 tokens within --max-context");
    if (!kv.empty() && kv != "fp8" && !(muse && (kv == "fp16" || kv == "int8" || kv == "nvfp4")))
        refuse(muse ? "Muse --kv requires fp16, fp8, int8 or nvfp4" : "native Nano --kv requires fp8");
    if (!kv_resident.empty() && kv_resident != "0" && kv_resident != "host" && !(muse && kv_resident == "auto"))
        refuse(muse ? "Muse --kv-resident requires 0, host or auto" : "Nano --kv-resident requires 0 or host");
    if (kestrel_pack) {
        if (!fs::is_regular_file(root / "kestrel.manifest"))
            refuse("incomplete .kestrel pack: missing kestrel.manifest");
    } else if (muse) {
        for (const char* name : kMuseOfficial) {
            if (!fs::is_regular_file(root / name))
                refuse(std::string("missing official Muse NVFP4 file: ") + name);
        }
    } else if (nano_exl3) {
        std::string exl3_err;
        if (!kestrel::require_nano_exl3_files(root, exl3_err)) refuse(exl3_err);
    } else {
        for (const char* name : kOfficial) {
            if (!fs::is_regular_file(root / name))
                refuse(std::string("missing official file: ") + name);
        }
    }
    for (const auto& entry : fs::directory_iterator(root)) {
        if (ends_with(entry.path().filename().string(), ".basalt"))
            refuse("refusing .basalt pack");
    }
    if (!slots.empty()) {
        char* end = nullptr;
        errno = 0;
        const long parsed = std::strtol(slots.c_str(), &end, 10);
        if (errno != 0 || end == slots.c_str() || *end != '\0' || parsed < 1 || parsed > 64)
            refuse("--slots must be an integer 1 .. 64");
    }
    if (spec_given) {
        if (spec.empty()) refuse("--spec needs an integer");
        char* end = nullptr;
        errno = 0;
        const long parsed = std::strtol(spec.c_str(), &end, 10);
        if (errno != 0 || end == spec.c_str() || *end != '\0' || parsed < 0)
            refuse("--spec must be a non-negative integer");
        if (is_muse_nvfp4_dir(root) && parsed > 16)
            refuse("--spec is outside 0 .. 16");
        if (!muse && parsed > 4) refuse("--spec is outside 0 .. 4");
        spec_value = parsed;
    }
    if (!assistant.empty()) {
        if (!muse) refuse("--assistant is only valid with an official Muse directory");
        if (!fs::is_directory(assistant)) refuse("assistant directory missing");
        if (setenv("KESTREL_ASSISTANT", fs::absolute(assistant).string().c_str(), 1) != 0)
            refuse("cannot export KESTREL_ASSISTANT");
    } else if (kestrel_pack && fs::is_directory(root / "assistant")) {
        if (setenv("KESTREL_ASSISTANT", fs::absolute(root / "assistant").string().c_str(), 1) != 0)
            refuse("cannot export packed assistant");
    } else {
        unsetenv("KESTREL_ASSISTANT");
    }
    if (unpinned_weights && cache.empty() && !kestrel_pack)
        refuse("--unpinned-weights requires --cache DIR");
    const fs::path cache_dir = cache.empty() ? kestrel::default_plan_cache() : fs::path(cache);
    if (unpinned_weights) {
        std::string cache_err;
        if (!kestrel::refuse_unpinned_official_cache(root, cache_dir, cache_err)) refuse(cache_err);
        if (setenv("KESTREL_UNPINNED_WEIGHTS", "1", 1) != 0)
            refuse("cannot export KESTREL_UNPINNED_WEIGHTS");
    } else {
        unsetenv("KESTREL_UNPINNED_WEIGHTS");
    }
    if (!cache_dir.empty()) {
        const std::string cache_abs = fs::absolute(cache_dir).string();
        if (setenv("KESTREL_CACHE", cache_abs.c_str(), 1) != 0)
            refuse("cannot export KESTREL_CACHE for the engine");
    }
    const std::string py = find_python(python);
    std::string plan_err;
    // Mock engine is a CPU fixture path. GPU / official --check still pin the seven-file recipe.
    // --unpinned-weights skips that pin and verifies the lock written for the actual files.
    // Verify once in this process. Later same-process calls re-stat and skip while identity is unchanged.
    const bool pin_official = !mock_engine && !unpinned_weights;
    if (convert_kestrel || !convert_out.empty()) {
        const fs::path dest = convert_out.empty() ? cache_dir : fs::path(convert_out);
        if (dest.empty() || !ends_with(dest.filename().string(), ".kestrel"))
            refuse("--convert-kestrel requires --cache DIR.kestrel");
        const std::string cache_abs = fs::absolute(dest).string();
        if (setenv("KESTREL_CACHE", cache_abs.c_str(), 1) != 0)
            refuse("cannot export KESTREL_CACHE for conversion");
        if (!kestrel::ensure_startup_plan(root, dest, pin_official, plan_err, py)) refuse(plan_err);
        if (!kestrel::verify_startup_plan(dest, dest, pin_official, plan_err)) refuse(plan_err);
        std::cout << "converted .kestrel pack verified\n";
        return 0;
    }
    const kestrel::startup::Stage verify{"launcher_verify"};
    if (!kestrel::ensure_startup_plan(root, cache_dir, pin_official, plan_err, py)) refuse(plan_err);
    if (kestrel::is_kestrel_pack(cache_dir) && fs::is_regular_file(cache_dir / "kestrel.manifest")
        && !kestrel::is_kestrel_pack(root))
        root = cache_dir;
    if (!kestrel::verify_startup_plan(root, cache_dir, pin_official, plan_err)) refuse(plan_err);
    verify.finish();
    kestrel::PlanDefaults defaults;
    if (!kestrel::load_kplan_defaults(root, cache_dir, defaults, plan_err)) refuse(plan_err);
    kestrel::SelectedKernel selected;
    if (!kestrel::select_kplan_kernel(defaults, selected, plan_err)) refuse(plan_err);
    if (is_muse_nvfp4_dir(root) ? selected.family != "museglimmer" : selected.family != "mistral5")
        refuse("unimplemented kernel default: " + selected.kernel);
    const bool have_assistant = !assistant.empty() || fs::is_directory(root / "assistant") ||
                                (std::getenv("KESTREL_ASSISTANT") && *std::getenv("KESTREL_ASSISTANT"));
    if (spec_given && is_muse_nvfp4_dir(root) && spec_value >= 2 && !have_assistant)
        refuse("Muse --spec >= 2 needs a verified assistant directory");
    // Python checks the routing floor against the verified active Nano layers.
    const bool check_geometry = check_only && !experts.empty() && experts != "auto" && std::stoi(experts) > 0;
    if (check_only && !check_geometry) {
        if (!kv.empty()) std::cout << "requested --kv " << kv << '\n';
        if (!kv_resident.empty()) std::cout << "requested --kv-resident " << kv_resident << '\n';
        if (is_muse_nvfp4_dir(root))
            std::cout << (unpinned_weights
                              ? "accepted Muse directory; intermediate plan verified; Muse text service ready\n"
                              : "accepted official Muse directory; intermediate plan verified; Muse text service ready\n");
        else if (nano_exl3)
            std::cout << (unpinned_weights
                              ? "accepted Nano EXL3 directory; intermediate plan verified; text service ready\n"
                              : "accepted Nano EXL3 directory; intermediate plan verified; text service ready\n");
        else
            std::cout << (unpinned_weights
                              ? "accepted directory; intermediate plan verified; text service ready\n"
                              : "accepted official directory; intermediate plan verified; text service ready\n");
        return 0;
    }

    const std::string service = find_service();
    std::vector<std::string> args = {py, "-B", service, "--model-dir", fs::absolute(root).string(),
                                     "--host", host, "--port", port,
                                     "--max-tokens", max_tokens};
    if (check_geometry) args.push_back("--check");
    if (auto_tune) args.push_back("--auto-tune");
    if (!experts.empty()) args.insert(args.end(), {"--expert-cache", experts});
    if (!workers.empty()) args.insert(args.end(), {"--pool-workers", workers});
    if (!prompt.empty()) args.insert(args.end(), {"--tune-prompt-tokens", prompt});
    if (!timeout.empty()) args.insert(args.end(), {"--tune-timeout", timeout});
    if (!budget.empty()) args.insert(args.end(), {"--tune-budget", budget});
    if (!max_context.empty()) args.insert(args.end(), {"--max-context", max_context});
    if (spec_given) {
        args.push_back("--spec");
        args.push_back(spec);
    }
    if (!slots.empty()) {
        args.push_back("--slots");
        args.push_back(slots);
    }
    if (!assistant.empty()) {
        args.push_back("--assistant");
        args.push_back(fs::absolute(assistant).string());
    }
    if (!kv.empty()) args.insert(args.end(), {"--kv", kv});
    if (!kv_resident.empty()) args.insert(args.end(), {"--kv-resident", kv_resident});
    if (vision) args.push_back("--vision");
    if (!cache_dir.empty()) {
        args.push_back("--cache");
        args.push_back(fs::absolute(cache_dir).string());
    }
    if (unpinned_weights) args.push_back("--unpinned-weights");
    if (mock_engine) {
        args.push_back("--mock-engine");
        if (!script.empty()) {
            args.push_back("--script");
            args.push_back(script);
        }
    } else if (!check_geometry) {
        const std::string engine = find_engine(engine_bin, argv[0]);
        if (engine.empty()) {
            if (is_muse_nvfp4_dir(root))
                refuse("need --engine-bin BIN for native Muse serve");
            refuse("need --engine-bin BIN for the official text service");
        }
        args.push_back("--engine-bin");
        args.push_back(engine);
    }
    std::vector<char*> cargs;
    cargs.reserve(args.size() + 1);
    for (auto& a : args) cargs.push_back(a.data());
    cargs.push_back(nullptr);
    launch.finish();
    execvp(cargs[0], cargs.data());
    refuse(std::string("cannot start text service: ") + std::strerror(errno));
    return 2;
} catch (const std::exception& error) {
    std::cerr << "kestrel: " << error.what() << '\n';
    return 2;
}
