// CPU check: a converted-only .kestrel pack indexes without original safetensors.
#include "kestrel_weights.hpp"

#include <fstream>
#include <iostream>
#include <map>
#include <string>

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: kestrel-pack-weights-test PACK TENSOR\n";
        return 2;
    }
    const std::filesystem::path pack = argv[1];
    const std::string want = argv[2];
    if (!kestrel::is_converted_only_pack(pack)) {
        std::cerr << "not a converted-only .kestrel pack\n";
        return 1;
    }
    const std::string family = kestrel::kestrel_pack_family(pack);
    std::map<std::string, kestrel::PackedTensor> tensors;
    std::string err;
    if (!kestrel::index_converted_pack(pack, family, tensors, err)) {
        std::cerr << err << "\n";
        return 1;
    }
    if (family == "muse-nvfp4" && std::filesystem::is_regular_file(pack / "native-assistant.bin")) {
        std::map<std::string, kestrel::PackedTensor> assistant;
        if (!kestrel::index_converted_assistant(pack, assistant, err)) {
            std::cerr << err << "\n";
            return 1;
        }
        for (auto& [name, tensor] : assistant) tensors.emplace(name, std::move(tensor));
    }
    const auto it = tensors.find(want);
    if (it == tensors.end()) {
        std::cerr << "packed tensor missing: " << want << "\n";
        return 1;
    }
    std::ifstream in(pack / it->second.image, std::ios::binary);
    if (!in) {
        std::cerr << "cannot open " << it->second.image << "\n";
        return 1;
    }
    in.seekg(static_cast<std::streamoff>(it->second.offset));
    std::string bytes(static_cast<size_t>(it->second.bytes), '\0');
    in.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    if (static_cast<std::uint64_t>(in.gcount()) != it->second.bytes) {
        std::cerr << "short packed tensor read\n";
        return 1;
    }
    std::cout << "family " << family << " tensors " << tensors.size()
              << " bytes " << it->second.bytes << "\n";
    return 0;
}
