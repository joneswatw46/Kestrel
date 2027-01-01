// Packed .kestrel weight images. Format version 2 stores realized tensors
// without the original safetensors shards.
#pragma once

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <system_error>
#include <vector>

namespace kestrel {
namespace fs = std::filesystem;

struct PackedTensor {
    std::string image;
    std::string dtype;
    std::vector<std::uint64_t> shape;
    std::uint64_t offset = 0;
    std::uint64_t bytes = 0;
};

inline bool read_text_file(const fs::path& path, std::string& text) {
    std::ifstream in(path);
    if (!in) return false;
    text.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    return true;
}

inline bool manifest_has(const std::string& text, const std::string& needle) {
    return text.find(needle) != std::string::npos;
}

inline int kestrel_pack_version(const fs::path& root) {
    std::string text;
    if (!read_text_file(root / "kestrel.manifest", text)) return 0;
    if (!manifest_has(text, "\"format\":\"kestrel\"")) return 0;
    const std::string key = "\"format_version\":";
    const auto at = text.find(key);
    if (at == std::string::npos) return 0;
    try {
        return std::stoi(text.substr(at + key.size()));
    } catch (...) {
        return 0;
    }
}

inline std::string kestrel_pack_family(const fs::path& root) {
    std::string text;
    if (!read_text_file(root / "kestrel.manifest", text)) return {};
    const std::string key = "\"family\":\"";
    const auto at = text.find(key);
    if (at == std::string::npos) return {};
    const auto start = at + key.size();
    const auto end = text.find('"', start);
    if (end == std::string::npos) return {};
    return text.substr(start, end - start);
}

inline bool is_converted_only_pack(const fs::path& root) {
    std::error_code ec;
    return fs::is_regular_file(root / "kestrel.manifest", ec) && kestrel_pack_version(root) >= 2;
}

inline bool parse_shape(const std::string& text, std::vector<std::uint64_t>& shape) {
    shape.clear();
    if (text == "-") return true;
    std::stringstream in(text);
    std::string part;
    while (std::getline(in, part, ',')) {
        if (part.empty()) return false;
        try {
            shape.push_back(std::stoull(part));
        } catch (...) {
            return false;
        }
    }
    return true;
}

inline bool read_packed_index(const fs::path& root, const std::string& image,
                              std::map<std::string, PackedTensor>& out, std::string& err) {
    const fs::path idx_path = root / (image + ".idx");
    const fs::path image_path = root / image;
    std::error_code ec;
    if (!fs::is_regular_file(image_path, ec) || !fs::is_regular_file(idx_path, ec)) {
        err = "incomplete .kestrel pack: missing " + image;
        return false;
    }
    const auto image_size = fs::file_size(image_path, ec);
    if (ec) {
        err = "cannot stat " + image;
        return false;
    }
    std::ifstream in(idx_path);
    std::string magic, named;
    if (!(in >> magic >> named) || magic != "kestrel-weights-v2" || named != image) {
        err = "packed weight index is not kestrel-weights-v2: " + image;
        return false;
    }
    std::string name, dtype, shape_text;
    std::uint64_t offset = 0, bytes = 0;
    while (in >> name >> offset >> bytes >> dtype >> shape_text) {
        PackedTensor tensor;
        tensor.image = image;
        tensor.dtype = dtype;
        tensor.offset = offset;
        tensor.bytes = bytes;
        if (!parse_shape(shape_text, tensor.shape)) {
            err = "packed weight index shape is invalid: " + name;
            return false;
        }
        if (offset > image_size || bytes > image_size - offset) {
            err = "packed weight index is out of range: " + name;
            return false;
        }
        if (!out.emplace(name, std::move(tensor)).second) {
            err = "packed weight index repeats " + name;
            return false;
        }
    }
    if (out.empty()) {
        err = "packed weight index is empty: " + image;
        return false;
    }
    return true;
}

inline bool index_converted_pack(const fs::path& root, const std::string& family,
                                 std::map<std::string, PackedTensor>& tensors, std::string& err) {
    tensors.clear();
    if (family == "muse-nvfp4") {
        if (!read_packed_index(root, "muse-native-dense.bin", tensors, err)) return false;
    } else if (family == "nano-mxfp4" || family == "nano-exl3") {
        if (!read_packed_index(root, "native-dense.bin", tensors, err)) return false;
        std::map<std::string, PackedTensor> experts;
        if (!read_packed_index(root, "native-experts.bin", experts, err)) return false;
        for (auto& [name, tensor] : experts) {
            if (!tensors.emplace(name, std::move(tensor)).second) {
                err = "packed weight index repeats " + name;
                return false;
            }
        }
    } else {
        err = "unknown .kestrel family";
        return false;
    }
    return true;
}

inline bool index_converted_assistant(const fs::path& root, std::map<std::string, PackedTensor>& tensors,
                                      std::string& err) {
    return read_packed_index(root, "native-assistant.bin", tensors, err);
}

}  // namespace kestrel
