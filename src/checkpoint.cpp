#include "checkpoint.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cerrno>
#include <charconv>
#include <fstream>
#include <limits>
#include <set>
#include <simdjson.h>
#include <stdexcept>
#include <string_view>
#include <system_error>

namespace kestrel {
namespace {
namespace dom = simdjson::dom;
namespace fs = std::filesystem;
using std::string;
using std::uint64_t;
constexpr uint64_t max_json = 100'000'000;

void require(bool ok, const string& message) {
    if (!ok) throw std::runtime_error(message);
}

std::ifstream open_file(const fs::path& path) {
    require(fs::is_regular_file(path), "missing file: " + path.string());
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        const int error = errno;
        if (error == EMFILE || error == ENFILE)
            throw std::system_error(error, std::generic_category(), "descriptor limit: " + path.string());
    }
    file.exceptions(std::ios::failbit | std::ios::badbit);
    return file;
}

void unique_keys(dom::element value, unsigned depth = 0) {
    require(depth < 64, "JSON too deep");
    if (value.is_object()) {
        std::set<std::string_view> keys;
        for (auto object = value.get_object().value(); auto [key, child] : object) {
            require(keys.insert(key).second, "duplicate key: " + string(key));
            unique_keys(child, depth + 1);
        }
    } else if (value.is_array()) {
        for (auto array = value.get_array().value(); auto child : array) unique_keys(child, depth + 1);
    }
}

dom::element parse(dom::parser& parser, std::ifstream& file, uint64_t size) {
    require(size > 0 && size <= max_json, "invalid JSON length");
    string data(size, '\0');
    file.read(data.data(), size);
    dom::element result = parser.parse(data).value();
    require(result.is_object(), "expected JSON object");
    unique_keys(result);
    return result;
}

dom::element metadata(dom::parser& parser, const fs::path& path) {
    auto file = open_file(path);
    return parse(parser, file, fs::file_size(path));
}

string pattern_from(const fs::path& root) {
    dom::parser parser;
    auto params = metadata(parser, root / "params.json");
    auto q = params["quantization"].value();
    require(params["moe"]["experts_fake_quant"].get_string().value() == "mxfp4" &&
            params["converted"]["PackMxfp4RoutedExperts"].get_bool().value() &&
            q["qscheme_weight"].get_string().value() == "BLOCK" &&
            q["qformat_weight"].get_string().value() == "fp8_e4m3" &&
            q["use_ue8m0_for_qscales"].get_bool().value() &&
            q["quantize_attn_projections"].get_bool().value() &&
            q["quantize_indexer_q_projection"].get_bool().value() &&
            q["block_size_out"].get_uint64().value() == 1 &&
            q["block_size_in"].get_uint64().value() == 32, "unsupported quantization");
    string pattern(params["hybrid_layer_pattern"].get_string().value());
    require(!pattern.empty() && pattern.size() == params["n_layers"].get_uint64().value() &&
            pattern.find_first_not_of("M-E*") == string::npos, "invalid layer pattern");
    return pattern;
}

uint64_t width(const string& dtype) {
    if (dtype == "U8") return 1;
    if (dtype == "BF16") return 2;
    if (dtype == "F32") return 4;
    throw std::runtime_error("unsupported dtype: " + dtype);
}

Tensor describe(dom::element entry, const string& shard, uint64_t base, uint64_t payload) {
    Tensor t{shard, string(entry["dtype"].get_string().value()), {}, 0, 0, {}};
    t.size = width(t.dtype);
    for (auto shape = entry["shape"].get_array().value(); auto dim : shape) {
        auto n = dim.get_uint64().value();
        require(n && n <= std::numeric_limits<uint64_t>::max() / t.size, "invalid shape");
        t.size *= n;
        t.shape.push_back(n);
    }
    auto offsets = entry["data_offsets"].get_array().value();
    require(offsets.size() == 2, "invalid offsets");
    uint64_t start{}, end{};
    require(!offsets.at(0).get_uint64().get(start) && !offsets.at(1).get_uint64().get(end),
            "invalid unsigned offset");
    require(start <= end && end <= payload && end - start == t.size, "invalid tensor extent");
    t.offset = base + start;
    return t;
}

bool scaled_projection(const string& name, const string& pattern) {
    if (name == "mtp_linear.weight" || name.ends_with(".shared_experts.w1.weight") ||
        name.ends_with(".shared_experts.w2.weight") || name.ends_with(".ffn.ffn.w1.weight") ||
        name.ends_with(".ffn.ffn.w2.weight")) return true;

    if (!name.starts_with("layers.") && !name.starts_with("mtp_layers.")) return false;
    auto start = name.find('.') + 1;
    auto end = name.find('.', start);
    require(end != string::npos, "invalid layer: " + name);
    auto role = name.substr(end + 1);
    if (role != "attention.wq.weight" && role != "attention.wk.weight" &&
        role != "attention.wv.weight" && role != "attention.wo.weight" &&
        role != "attention.indexer.wq_b.weight") return false;
    if (name.starts_with("mtp_layers.")) return true;
    std::size_t layer{};
    auto [ptr, ec] = std::from_chars(name.data() + start, name.data() + end, layer);
    require(ec == std::errc{} && ptr == name.data() + end && layer < pattern.size(),
            "invalid layer: " + name);
    return pattern[layer] == '*';
}

void pair_scales(std::map<string, Tensor>& table, const string& pattern) {
    std::set<string> unused;
    for (const auto& [name, t] : table)
        if (name.ends_with(".weight_scale") || name.ends_with(".qscale_weight"))
            unused.insert(name);

    for (auto& [name, t] : table) {
        if (name.ends_with(".weight_scale") || name.ends_with(".qscale_weight")) continue;
        bool expert = name.find(".experts.") != string::npos;
        require(expert == (t.dtype == "U8"), "unexpected expert encoding: " + name);
        if (expert) {
            require(name.ends_with(".w1.weight") || name.ends_with(".w2.weight"),
                    "unsupported expert: " + name);
            t.scale = name + "_scale";
        } else if (scaled_projection(name, pattern)) {
            require(t.dtype == "BF16", "expected BF16: " + name);
            t.scale = name.substr(0, name.size() - 6) + "qscale_weight";
        } else continue;

        require(unused.erase(t.scale) == 1, "missing scale: " + t.scale);
        const auto& scale = table.at(t.scale);
        uint64_t group = expert ? 16 : 32;
        require(scale.dtype == (expert ? "U8" : "F32") && t.shape.size() == 2 &&
                scale.shape.size() == 2 && scale.shape[0] == t.shape[0] &&
                t.shape[1] % group == 0 && scale.shape[1] == t.shape[1] / group,
                "incompatible scale: " + t.scale);
    }
    if (!unused.empty()) throw std::runtime_error("orphan scale: " + *unused.begin());
}
} // namespace

Checkpoint::Checkpoint(fs::path root) : root_(std::move(root)), pattern_(pattern_from(root_)) {
    dom::parser parser;
    auto index = metadata(parser, root_ / "consolidated.safetensors.index.json");
    auto expected = index["metadata"]["total_size"].get_uint64().value();
    std::map<string, string> locations;
    std::set<string> shards;
    for (auto weights = index["weight_map"].get_object().value(); auto [key, value] : weights) {
        string shard(value.get_string().value());
        require(!key.empty() && key.find_first_of("\t\n\r\0", 0, 4) == string::npos,
                "invalid tensor name");
        locations.emplace(key, shard);
        shards.insert(shard);
    }
    require(!shards.empty(), "empty index");
    // Require the complete numbered set before opening any index-supplied path.
    auto digits = [](std::size_t n) {
        require(n <= 99999, "too many shards");
        return std::to_string(100000 + n).substr(1);
    };
    std::size_t number = 0;
    for (const auto& shard : shards)
        require(shard == "consolidated-" + digits(++number) + "-of-" +
                         digits(shards.size()) + ".safetensors", "invalid shard name or count");
    uint64_t total = 0;
    for (const auto& shard : shards) {
        auto file = open_file(root_ / shard);
        auto size = fs::file_size(root_ / shard);
        unsigned char prefix[8];
        file.read(reinterpret_cast<char*>(prefix), 8);
        uint64_t length = 0;
        for (int i = 7; i >= 0; --i) length = (length << 8) | prefix[i];
        require(size >= 8 && length <= size - 8, "invalid header: " + shard);
        auto base = length + 8;
        auto payload = size - base;
        require(payload <= expected - total, "payload exceeds total_size");
        total += payload;
        dom::parser header_parser;
        auto header = parse(header_parser, file, length);
        std::vector<std::pair<uint64_t, uint64_t>> intervals;
        for (auto object = header.get_object().value(); auto [key, entry] : object) {
            if (key == "__metadata__") {
                for (auto fields = entry.get_object().value(); auto item : fields)
                    require(item.value.is_string(), "invalid shard metadata");
                continue;
            }
            string name(key);
            require(locations.contains(name) && locations.at(name) == shard,
                    "index mismatch: " + name);
            auto tensor = describe(entry, shard, base, payload);
            intervals.emplace_back(tensor.offset, tensor.size);
            tensors_.emplace(name, std::move(tensor));
        }
        std::sort(intervals.begin(), intervals.end());
        auto cursor = base;
        for (auto [offset, bytes] : intervals) {
            require(offset == cursor, "gap or overlap: " + shard);
            cursor += bytes;
        }
        require(cursor == size, "unindexed data: " + shard);
    }
    require(tensors_.size() == locations.size() && total == expected, "incomplete index or total_size");
    pair_scales(tensors_, pattern_);
}

Lora read_lora(const fs::path& directory) {
    dom::parser config_parser;
    auto config = metadata(config_parser, directory / "adapter_config.json");
    constexpr auto model = "mistralai/NemoChonk-Nano-95B-A7B-Preview";
    constexpr auto revision = "8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07";
    require(config["peft_type"].get_string().value() == "LORA" &&
            config["base_model_name_or_path"].get_string().value() == model &&
            config["revision"].get_string().value() == revision, "LoRA base or revision mismatch");
    const uint64_t rank = config["r"].get_uint64().value();
    require(rank && rank <= 256, "invalid LoRA rank");
    const double alpha = config["lora_alpha"].get_double().value();
    const float scale = static_cast<float>(alpha / rank);
    require(scale > 0 && std::isfinite(scale), "invalid LoRA scale");
    constexpr auto target = "layers.0.attention.wq";
    auto targets = config["target_modules"].get_array().value();
    require(targets.size() == 1 && targets.at(0).get_string().value() == target,
            "unsupported LoRA target");
    for (auto fields = config.get_object().value(); auto [name, value] : fields) {
        if (name == "peft_type" || name == "base_model_name_or_path" || name == "revision" ||
            name == "r" || name == "lora_alpha" || name == "target_modules" ||
            name == "inference_mode" || name == "lora_dropout" || name == "task_type" ||
            name == "init_lora_weights" || name == "peft_version") continue;
        if (name == "bias" && value.get_string().value() == "none") continue;
        if (value.is_null() || (value.is_bool() && !value.get_bool().value()) ||
            (value.is_array() && value.get_array().value().size() == 0) ||
            (value.is_object() && value.get_object().value().size() == 0)) continue;
        throw std::runtime_error("unsupported LoRA option: " + string(name));
    }

    const auto path = directory / "adapter_model.safetensors";
    auto file = open_file(path);
    const auto size = fs::file_size(path);
    unsigned char prefix[8];
    file.read(reinterpret_cast<char*>(prefix), sizeof(prefix));
    uint64_t n = 0;
    for (int i = 7; i >= 0; --i) n = (n << 8) | prefix[i];
    require(size >= 8 && n <= size - 8 && n <= (1 << 20), "invalid adapter header");
    dom::parser parser;
    auto header = parse(parser, file, n);
    const auto payload = size - 8 - n;
    std::map<string, Tensor> pair;
    const string stem = "base_model.model." + string(target) + ".lora_";
    for (auto fields = header.get_object().value(); auto [name, entry] : fields) {
        if (name == "__metadata__") {
            for (auto tags = entry.get_object().value(); auto item : tags)
                require(item.value.is_string(), "invalid adapter metadata");
            continue;
        }
        require(name == stem + "A.weight" || name == stem + "B.weight", "unknown adapter matrix");
        pair.emplace(name, describe(entry, "", 8 + n, payload));
    }
    require(pair.size() == 2, "missing LoRA A/B pair");
    auto& a = pair.at(stem + "A.weight");
    auto& b = pair.at(stem + "B.weight");
    require(a.shape == std::vector<uint64_t>{rank, 3072} &&
            b.shape == std::vector<uint64_t>{3072, rank} && a.dtype == b.dtype &&
            (a.dtype == "F32" || a.dtype == "BF16"), "incompatible LoRA shape or dtype");
    require(a.size + b.size == payload &&
            (a.offset + a.size == b.offset || b.offset + b.size == a.offset),
            "gap or overlap in adapter");
    auto decode = [&](const Tensor& t) {
        file.seekg(t.offset);
        Bytes data(t.size);
        file.read(reinterpret_cast<char*>(data.data()), t.size);
        std::vector<float> out;
        out.reserve(rank * 3072);
        unsigned stride = t.dtype == "BF16" ? 2 : 4;
        for (size_t i = 0; i < data.size(); i += stride) {
            uint32_t bits = 0;
            for (unsigned j = 0; j < stride; ++j)
                bits |= uint32_t(data[i + j]) << (8 * (4 - stride + j));
            float v = std::bit_cast<float>(bits);
            require(std::isfinite(v), "nonfinite LoRA value");
            out.push_back(v);
        }
        return out;
    };
    return {decode(a), decode(b), static_cast<unsigned>(rank), scale};
}

const Tensor& Checkpoint::at(const string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) throw std::runtime_error("unknown tensor: " + name);
    return it->second;
}

Bytes Checkpoint::read(const string& name) const {
    const auto& t = at(name);
    auto file = open_file(root_ / t.shard);
    file.seekg(t.offset);
    Bytes data(t.size);
    file.read(reinterpret_cast<char*>(data.data()), t.size);
    return data;
}

void Checkpoint::read_chunks(const string& name, std::size_t chunk_bytes,
                             const std::function<void(std::uint64_t, std::span<const std::uint8_t>)>& sink) const {
    require(chunk_bytes != 0, "chunk_bytes must be nonzero");
    const auto& t = at(name);
    auto file = open_file(root_ / t.shard);
    file.seekg(t.offset);
    Bytes buffer(std::min<std::uint64_t>(t.size, chunk_bytes));
    std::uint64_t offset = 0;
    while (offset < t.size) {
        const std::size_t piece =
            static_cast<std::size_t>(std::min<std::uint64_t>(t.size - offset, chunk_bytes));
        file.read(reinterpret_cast<char*>(buffer.data()), static_cast<std::streamsize>(piece));
        sink(offset, std::span<const std::uint8_t>(buffer.data(), piece));
        offset += piece;
    }
}
} // namespace kestrel
