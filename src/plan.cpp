#include "plan.hpp"
#include "../third_party/basalt/include/basalt/core/startup_timing.hpp"
#include "load_order.hpp"
#include "nano_exl3.hpp"

#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <algorithm>
#include <iostream>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <string_view>
#include <unordered_set>
#include <vector>

#include <openssl/evp.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#ifndef KESTREL_SOURCE_DIR
#define KESTREL_SOURCE_DIR "."
#endif

namespace kestrel {
namespace fs = std::filesystem;

namespace {

constexpr const char* kRepo = "mistralai/NemoChonk-Nano-95B-A7B-Preview";
constexpr const char* kRev = "8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07";
constexpr const char* kKernel = "kestrel-basalt/mistral5/bf16-mxfp4";

constexpr const char* kOfficial[] = {
    "consolidated-00001-of-00004.safetensors",
    "consolidated-00002-of-00004.safetensors",
    "consolidated-00003-of-00004.safetensors",
    "consolidated-00004-of-00004.safetensors",
    "consolidated.safetensors.index.json",
    "params.json",
    "tekken.json",
};

constexpr const char* kMuseOfficial[] = {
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

constexpr const char* kMuseAssistantOfficial[] = {
    "config.json",
    "hf_quant_config.json",
    "model.safetensors",
    "model.safetensors.index.json",
};

constexpr const char* kMuseKernel = "kestrel-basalt/museglimmer/nvfp4-mixed";

bool is_muse_nvfp4_dir(const fs::path& root) {
    std::error_code ec;
    return fs::is_regular_file(root / "config.json", ec) &&
           fs::is_regular_file(root / "hf_quant_config.json", ec);
}

constexpr const char* kOfficialSha[] = {
    "f7a6ffbcbe96242076b318ede8d13e9e38564722a32408d8518a8120ba25ba3e",
    "6b7d762f3d42c0814af95b8072eeb80cf6fdf84bce5a11872cc76d8d7b5f156e",
    "c223213ae9037270e62d21d140c9df7dea0811c7f7cd5586b2cb1eeb59e3e1c5",
    "259048d286b6ba23b26c9664336be73976a7d9f296ac975420152c9a26b5bf54",
    "9e0350894488e0523c593261ce9a952fb89ef2c8b086ad75cba7943c848bd36c",
    "71eac6d54e6636845b090254b840e7950992e0be5ff4a0fe0ef5e8fa03b4a297",
    "27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c",
};

constexpr const char* kMuseOfficialSha[] = {
    "9d3946613433099a0ef754071e75d04ffec69cc844d839bd2c91602bc9fa869e",
    "40ee23b2b9371dd31100261f0e070316a8b95f3e7675224fc7716bebe1fc87d8",
    "aac15dad631f6ffce224498f9621789baa22209c10be31049cac835bb39d32bf",
    "a2fa2095e1b2ee844f0f03075c9672191a03893433689fe7b1b77197707e309a",
    "577b775ce43d7b3d25bc5e4ee0e7d816ec7ad5c0c9228e1381c6c8bb4c426ebc",
    "902df414111bb503977d1f9b37543d4bd4e97790344dfe4729e61f0952cb383d",
    "e7f1b594a42bf44e5777fd34736b5825ce87b7625dbc70d1577d95623d8dfddd",
    "8d18a0b35eaf0d2d4a0cb6d1bc4a5b5642e4659ae7e1e5b275006110d1aa8b4b",
    "331a47e37b049a1bc10e1c37bcc30ae8558046618ec048a491d5fac7f3fad32b",
    "c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d",
    "69a5398d64dd4b539c8dda2cd66a36397950241d6846acd3e24c75ef3586137f",
};

constexpr const char* kPlanFiles[] = {"model.lock", "model.kir", "execution.kplan"};
constexpr const char* kHashReceipt = "hash.receipt";

bool fail(std::string& err, const std::string& message) {
    err = message;
    return false;
}

bool require_muse_files(const fs::path& root, std::string& err) {
    std::error_code ec;
    for (const char* name : kMuseOfficial) {
        if (!fs::is_regular_file(root / name, ec))
            return fail(err, std::string("missing official Muse NVFP4 file: ") + name);
    }
    return true;
}

// Product startup hashes the seven official files before GPU config.
// OpenSSL SHA-256 uses SHA-NI when the CPU provides it.
std::string hex_sha256(const unsigned char* bytes, unsigned n) {
    static constexpr char digits[] = "0123456789abcdef";
    std::string out(n * 2, '0');
    for (unsigned i = 0; i < n; ++i) {
        out[i * 2] = digits[bytes[i] >> 4];
        out[i * 2 + 1] = digits[bytes[i] & 15];
    }
    return out;
}

std::string sha256_bytes(std::string_view data) {
    unsigned char bytes[EVP_MAX_MD_SIZE];
    unsigned n = 0;
    if (EVP_Digest(data.data(), data.size(), bytes, &n, EVP_sha256(), nullptr) != 1 || n != 32)
        return {};
    return hex_sha256(bytes, n);
}

bool sha256_file(const fs::path& path, std::string& hex, std::string& err) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return fail(err, "cannot read " + path.string());
    EVP_MD_CTX* ctx = EVP_MD_CTX_new();
    if (!ctx) return fail(err, "SHA-256 failed");
    if (EVP_DigestInit_ex(ctx, EVP_sha256(), nullptr) != 1) {
        EVP_MD_CTX_free(ctx);
        return fail(err, "SHA-256 failed");
    }
    std::vector<char> buf(8 << 20);
    while (in) {
        in.read(buf.data(), (std::streamsize)buf.size());
        const auto n = in.gcount();
        if (n > 0 && EVP_DigestUpdate(ctx, buf.data(), (size_t)n) != 1) {
            EVP_MD_CTX_free(ctx);
            return fail(err, "SHA-256 failed");
        }
    }
    if (!in.eof()) {
        EVP_MD_CTX_free(ctx);
        return fail(err, "cannot read " + path.string());
    }
    unsigned char bytes[EVP_MAX_MD_SIZE];
    unsigned n = 0;
    if (EVP_DigestFinal_ex(ctx, bytes, &n) != 1 || n != 32) {
        EVP_MD_CTX_free(ctx);
        return fail(err, "SHA-256 failed");
    }
    EVP_MD_CTX_free(ctx);
    hex = hex_sha256(bytes, n);
    return true;
}

struct FileIdentity {
    unsigned long long dev = 0;
    unsigned long long ino = 0;
    unsigned long long size = 0;
    long long mtime_ns = 0;
    long long ctime_ns = 0;
};

long long timespec_ns(long long sec, long nsec) {
    return sec * 1000000000LL + nsec;
}

bool file_identity(const fs::path& path, FileIdentity& out, std::string& err) {
    struct stat st {};
    if (stat(path.c_str(), &st) != 0) return fail(err, "cannot stat " + path.filename().string());
    if (!S_ISREG(st.st_mode)) return fail(err, "not a regular file: " + path.filename().string());
    out.dev = (unsigned long long)st.st_dev;
    out.ino = (unsigned long long)st.st_ino;
    out.size = (unsigned long long)st.st_size;
#ifdef __APPLE__
    out.mtime_ns = timespec_ns(st.st_mtimespec.tv_sec, st.st_mtimespec.tv_nsec);
    out.ctime_ns = timespec_ns(st.st_ctimespec.tv_sec, st.st_ctimespec.tv_nsec);
#else
    out.mtime_ns = timespec_ns(st.st_mtim.tv_sec, st.st_mtim.tv_nsec);
    out.ctime_ns = timespec_ns(st.st_ctim.tv_sec, st.st_ctim.tv_nsec);
#endif
    return true;
}

bool same_identity(const FileIdentity& a, const FileIdentity& b) {
    return a.dev == b.dev && a.ino == b.ino && a.size == b.size &&
           a.mtime_ns == b.mtime_ns && a.ctime_ns == b.ctime_ns;
}

bool timestamps_are_coarse(const FileIdentity& identity) {
    return identity.mtime_ns % 1000000000LL == 0 && identity.ctime_ns % 1000000000LL == 0;
}

void log_plan_phase(const std::string& message) {
    std::cerr << "kestrel-plan: " << message << '\n';
}

double elapsed_ms(const std::chrono::steady_clock::time_point& started) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
}

struct ProcessVerifyState {
    std::string model;
    std::string cache;
    bool pin_official = false;
    bool unpinned = false;
    std::string assistant;
    std::vector<FileIdentity> identities;
    std::vector<FileIdentity> plan_identities;
    std::map<std::string, std::string> hashes;
    bool valid = false;
};

std::mutex g_process_verify_mu;
ProcessVerifyState g_process_verify;

std::string resolved_root(const fs::path& model_dir);

std::string process_assistant_key() {
    if (const char* assistant = std::getenv("KESTREL_ASSISTANT"); assistant && *assistant)
        return resolved_root(assistant);
    return {};
}

bool collect_process_identities(const fs::path& model_dir, std::vector<FileIdentity>& out, std::string& err) {
    out.clear();
    std::error_code ec;
    if (is_kestrel_pack(model_dir) && fs::is_regular_file(model_dir / "kestrel.manifest", ec)) {
        FileIdentity manifest;
        if (!file_identity(model_dir / "kestrel.manifest", manifest, err)) return false;
        out.push_back(manifest);
        std::vector<fs::path> files;
        for (const auto& entry : fs::recursive_directory_iterator(model_dir, ec)) {
            if (!entry.is_regular_file(ec)) continue;
            const std::string name = entry.path().filename().string();
            if (name == "kestrel.manifest" || name == "hash.receipt" || (!name.empty() && name[0] == '.'))
                continue;
            files.push_back(entry.path());
        }
        std::sort(files.begin(), files.end());
        for (const fs::path& file : files) {
            FileIdentity identity;
            if (!file_identity(file, identity, err)) return false;
            out.push_back(identity);
        }
        return true;
    }
    if (is_muse_nvfp4_dir(model_dir)) {
        for (const char* name : kMuseOfficial) {
            FileIdentity identity;
            if (!file_identity(model_dir / name, identity, err)) return false;
            out.push_back(identity);
        }
        const std::string assistant = process_assistant_key();
        if (!assistant.empty()) {
            for (const char* name : kMuseAssistantOfficial) {
                FileIdentity identity;
                if (!file_identity(fs::path(assistant) / name, identity, err)) return false;
                out.push_back(identity);
            }
        }
        return true;
    }
    if (is_nano_exl3_dir(model_dir)) {
        for (const std::string& name : nano_exl3_files(model_dir)) {
            if (!fs::is_regular_file(model_dir / name, ec))
                return fail(err, std::string("missing Nano EXL3 file: ") + name);
            FileIdentity identity;
            if (!file_identity(model_dir / name, identity, err)) return false;
            out.push_back(identity);
        }
        return true;
    }
    for (const char* name : kOfficial) {
        if (!fs::is_regular_file(model_dir / name, ec))
            return fail(err, std::string("missing official file: ") + name);
        FileIdentity identity;
        if (!file_identity(model_dir / name, identity, err)) return false;
        out.push_back(identity);
    }
    return true;
}

bool same_identity_list(const std::vector<FileIdentity>& a, const std::vector<FileIdentity>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (!same_identity(a[i], b[i])) return false;
    return true;
}

bool try_reuse_process_verify(const fs::path& model_dir, const fs::path& cache_dir, bool pin_official,
                              const std::vector<FileIdentity>& identities,
                              std::map<std::string, std::string>* hashes = nullptr) {
    std::lock_guard<std::mutex> lock(g_process_verify_mu);
    if (!g_process_verify.valid) return false;
    if (g_process_verify.model != resolved_root(model_dir)) return false;
    if (g_process_verify.cache != (cache_dir.empty() ? std::string() : resolved_root(cache_dir)))
        return false;
    if (g_process_verify.pin_official != pin_official) return false;
    if (g_process_verify.unpinned != unpinned_weights_env()) return false;
    if (g_process_verify.assistant != process_assistant_key()) return false;
    if (!same_identity_list(g_process_verify.identities, identities)) {
        g_process_verify.valid = false;
        return false;
    }
    for (const FileIdentity& identity : identities) {
        if (timestamps_are_coarse(identity)) return false;
    }
    if (hashes) *hashes = g_process_verify.hashes;
    return true;
}

void remember_process_verify(const fs::path& model_dir, const fs::path& cache_dir, bool pin_official,
                             const std::vector<FileIdentity>& identities,
                             const std::map<std::string, std::string>& hashes = {},
                             const std::vector<FileIdentity>& plan_identities = {}) {
    std::lock_guard<std::mutex> lock(g_process_verify_mu);
    g_process_verify.model = resolved_root(model_dir);
    g_process_verify.cache = cache_dir.empty() ? std::string() : resolved_root(cache_dir);
    g_process_verify.pin_official = pin_official;
    g_process_verify.unpinned = unpinned_weights_env();
    g_process_verify.assistant = process_assistant_key();
    g_process_verify.identities = identities;
    g_process_verify.plan_identities = plan_identities;
    g_process_verify.hashes = hashes;
    g_process_verify.valid = true;
}

fs::path find_plan_dir(const fs::path& model_dir, const fs::path& cache_dir, std::string& err);

bool collect_plan_identities(const fs::path& plan_dir, std::vector<FileIdentity>& out, std::string& err) {
    for (const char* name : kPlanFiles) {
        FileIdentity identity;
        if (!file_identity(plan_dir / name, identity, err)) return false;
        out.push_back(identity);
    }
    return true;
}

bool process_plan_identities_match(const fs::path& model_dir, const fs::path& cache_dir) {
    std::string err;
    const fs::path plan_dir = find_plan_dir(model_dir, cache_dir, err);
    if (plan_dir.empty()) return false;
    std::vector<FileIdentity> current;
    if (!collect_plan_identities(plan_dir, current, err)) return false;
    std::lock_guard<std::mutex> lock(g_process_verify_mu);
    return g_process_verify.valid && same_identity_list(g_process_verify.plan_identities, current);
}

std::string resolved_root(const fs::path& model_dir) {
    std::error_code ec;
    const fs::path resolved = fs::weakly_canonical(model_dir, ec);
    return (ec ? fs::absolute(model_dir) : resolved).string();
}

bool read_file(const fs::path& path, std::string& text, std::string& err) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return fail(err, "cannot read " + path.string());
    text.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    return true;
}

struct Json {
    enum Type { NUL, BOOL, NUM, STR, ARR, OBJ } type = NUL;
    bool b = false;
    std::string s;
    std::vector<Json> a;
    std::map<std::string, Json> o;
};

struct Parser {
    const char* p;
    const char* end;
    std::string err;
    bool allow_floats = false;

    void ws() {
        while (p < end && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) ++p;
    }

    bool value(Json& out, int depth) {
        if (depth > 32) {
            err = "JSON too deep";
            return false;
        }
        ws();
        if (p >= end) {
            err = "truncated JSON";
            return false;
        }
        if (*p == '{') return object(out, depth);
        if (*p == '[') return array(out, depth);
        if (*p == '"') {
            out.type = Json::STR;
            return string(out.s);
        }
        if (*p == 't' || *p == 'f') {
            out.type = Json::BOOL;
            if (end - p >= 4 && std::strncmp(p, "true", 4) == 0) {
                out.b = true;
                p += 4;
                return true;
            }
            if (end - p >= 5 && std::strncmp(p, "false", 5) == 0) {
                out.b = false;
                p += 5;
                return true;
            }
            err = "invalid JSON bool";
            return false;
        }
        if (*p == 'n') {
            if (end - p >= 4 && std::strncmp(p, "null", 4) == 0) {
                out.type = Json::NUL;
                p += 4;
                return true;
            }
            err = "invalid JSON null";
            return false;
        }
        if (*p == '-' || (*p >= '0' && *p <= '9')) {
            out.type = Json::NUM;
            const char* start = p;
            if (*p == '-') ++p;
            if (p >= end || *p < '0' || *p > '9') {
                err = "invalid JSON number";
                return false;
            }
            if (*p == '0') ++p;
            else
                while (p < end && *p >= '0' && *p <= '9') ++p;
            const bool fraction = p < end && *p == '.';
            const bool exponent = p < end && (*p == 'e' || *p == 'E');
            if ((fraction || exponent) && !allow_floats) {
                err = "JSON floats are not used in the execution plan";
                return false;
            }
            if (fraction) {
                ++p;
                if (p >= end || *p < '0' || *p > '9') {
                    err = "invalid JSON number";
                    return false;
                }
                while (p < end && *p >= '0' && *p <= '9') ++p;
            }
            if (p < end && (*p == 'e' || *p == 'E')) {
                ++p;
                if (p < end && (*p == '+' || *p == '-')) ++p;
                if (p >= end || *p < '0' || *p > '9') {
                    err = "invalid JSON number";
                    return false;
                }
                while (p < end && *p >= '0' && *p <= '9') ++p;
            }
            out.s.assign(start, p);
            return true;
        }
        err = "invalid JSON value";
        return false;
    }

    bool hex4(uint32_t& out) {
        if (end - p < 4) {
            err = "truncated JSON unicode escape";
            return false;
        }
        out = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = *p++;
            out <<= 4;
            if (c >= '0' && c <= '9') out |= (uint32_t)(c - '0');
            else if (c >= 'a' && c <= 'f') out |= (uint32_t)(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') out |= (uint32_t)(c - 'A' + 10);
            else {
                err = "invalid JSON unicode escape";
                return false;
            }
        }
        return true;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7f) out.push_back((char)cp);
        else if (cp <= 0x7ff) {
            out.push_back((char)(0xc0 | (cp >> 6)));
            out.push_back((char)(0x80 | (cp & 0x3f)));
        } else if (cp <= 0xffff) {
            out.push_back((char)(0xe0 | (cp >> 12)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3f)));
            out.push_back((char)(0x80 | (cp & 0x3f)));
        } else {
            out.push_back((char)(0xf0 | (cp >> 18)));
            out.push_back((char)(0x80 | ((cp >> 12) & 0x3f)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3f)));
            out.push_back((char)(0x80 | (cp & 0x3f)));
        }
    }

    bool string(std::string& out) {
        if (p >= end || *p != '"') {
            err = "expected JSON string";
            return false;
        }
        ++p;
        out.clear();
        while (p < end) {
            const unsigned char c = (unsigned char)*p++;
            if (c == '"') return true;
            if (c == '\\') {
                if (p >= end) break;
                const char e = *p++;
                if (e == '"' || e == '\\' || e == '/') out.push_back(e);
                else if (e == 'b') out.push_back('\b');
                else if (e == 'f') out.push_back('\f');
                else if (e == 'n') out.push_back('\n');
                else if (e == 'r') out.push_back('\r');
                else if (e == 't') out.push_back('\t');
                else if (e == 'u') {
                    uint32_t cp = 0;
                    if (!hex4(cp)) return false;
                    if (cp >= 0xd800 && cp <= 0xdbff) {
                        if (end - p < 6 || p[0] != '\\' || p[1] != 'u') {
                            err = "unpaired JSON unicode surrogate";
                            return false;
                        }
                        p += 2;
                        uint32_t low = 0;
                        if (!hex4(low)) return false;
                        if (low < 0xdc00 || low > 0xdfff) {
                            err = "unpaired JSON unicode surrogate";
                            return false;
                        }
                        cp = 0x10000 + ((cp - 0xd800) << 10) + (low - 0xdc00);
                    } else if (cp >= 0xdc00 && cp <= 0xdfff) {
                        err = "unpaired JSON unicode surrogate";
                        return false;
                    }
                    append_utf8(out, cp);
                } else {
                    err = "invalid JSON escape";
                    return false;
                }
            } else if (c < 0x20) {
                err = "invalid JSON string";
                return false;
            } else {
                out.push_back((char)c);
            }
        }
        err = "truncated JSON string";
        return false;
    }

    bool object(Json& out, int depth) {
        out.type = Json::OBJ;
        ++p;
        ws();
        if (p < end && *p == '}') {
            ++p;
            return true;
        }
        while (p < end) {
            ws();
            std::string key;
            if (!string(key)) return false;
            if (out.o.count(key)) {
                err = "duplicate JSON field";
                return false;
            }
            ws();
            if (p >= end || *p != ':') {
                err = "expected ':'";
                return false;
            }
            ++p;
            Json child;
            if (!value(child, depth + 1)) return false;
            out.o.emplace(std::move(key), std::move(child));
            ws();
            if (p < end && *p == ',') {
                ++p;
                continue;
            }
            if (p < end && *p == '}') {
                ++p;
                return true;
            }
            err = "expected ',' or '}'";
            return false;
        }
        err = "truncated JSON object";
        return false;
    }

    bool array(Json& out, int depth) {
        out.type = Json::ARR;
        ++p;
        ws();
        if (p < end && *p == ']') {
            ++p;
            return true;
        }
        while (p < end) {
            Json child;
            if (!value(child, depth + 1)) return false;
            out.a.push_back(std::move(child));
            ws();
            if (p < end && *p == ',') {
                ++p;
                continue;
            }
            if (p < end && *p == ']') {
                ++p;
                return true;
            }
            err = "expected ',' or ']'";
            return false;
        }
        err = "truncated JSON array";
        return false;
    }
};

bool parse_json(const std::string& text, Json& out, std::string& err) {
    Parser ps{text.data(), text.data() + text.size(), {}};
    if (!ps.value(out, 0)) return fail(err, ps.err);
    ps.ws();
    if (ps.p != ps.end) return fail(err, "trailing JSON data");
    return true;
}

const Json* field(const Json& obj, const char* key) {
    if (obj.type != Json::OBJ) return nullptr;
    auto it = obj.o.find(key);
    return it == obj.o.end() ? nullptr : &it->second;
}

bool as_string(const Json* v, std::string& out) {
    if (!v || v->type != Json::STR) return false;
    out = v->s;
    return true;
}

bool as_int(const Json* v, long long& out) {
    if (!v || v->type != Json::NUM) return false;
    char* end = nullptr;
    out = std::strtoll(v->s.c_str(), &end, 10);
    return end && *end == 0;
}

bool as_u64(const Json* v, std::uint64_t& out) {
    long long n = 0;
    if (!as_int(v, n) || n < 0) return false;
    out = (std::uint64_t)n;
    return true;
}

std::string canonical_sha_map(const std::map<std::string, std::string>& hashes) {
    std::string out = "{";
    bool first = true;
    for (const auto& [name, sha] : hashes) {
        if (!first) out += ",";
        first = false;
        out += "\"";
        out += name;
        out += "\":\"";
        out += sha;
        out += "\"";
    }
    out += "}";
    return out;
}

bool ends_with(std::string_view value, std::string_view suffix) {
    return value.size() >= suffix.size() && value.substr(value.size() - suffix.size()) == suffix;
}

bool refuse_basalt(const fs::path& root, std::string& err) {
    const std::string text = root.string();
    if (ends_with(text, ".basalt") || text.find(".basalt/") != std::string::npos ||
        ends_with(root.filename().string(), ".basalt"))
        return fail(err, "refusing .basalt pack");
    std::error_code ec;
    if (fs::exists(root / "model.basalt", ec)) return fail(err, "refusing .basalt pack");
    if (fs::is_directory(root, ec)) {
        for (const auto& entry : fs::directory_iterator(root, ec)) {
            if (ends_with(entry.path().filename().string(), ".basalt"))
                return fail(err, "refusing .basalt pack");
        }
    }
    return true;
}

bool has_plan_files(const fs::path& dir) {
    std::error_code ec;
    for (const char* name : kPlanFiles)
        if (!fs::is_regular_file(dir / name, ec)) return false;
    return true;
}

bool any_plan_file(const fs::path& model_dir, const fs::path& cache_dir) {
    std::error_code ec;
    for (const char* name : kPlanFiles) {
        if (fs::is_regular_file(model_dir / name, ec)) return true;
        if (!cache_dir.empty() && fs::is_regular_file(cache_dir / name, ec)) return true;
    }
    return false;
}

fs::path find_first_load_script() {
    if (const char* env = std::getenv("KESTREL_FIRST_LOAD"); env && *env) return env;
    const fs::path compiled = fs::path(KESTREL_SOURCE_DIR) / "tools" / "first_load.py";
    if (fs::is_regular_file(compiled)) return compiled;
    return {};
}

fs::path find_inspect_bin() {
    if (const char* env = std::getenv("KESTREL_INSPECT"); env && *env) return env;
    std::error_code ec;
    const fs::path self = fs::read_symlink("/proc/self/exe", ec);
    if (!ec) {
        const fs::path sibling = self.parent_path() / "kestrel-inspect";
        if (fs::is_regular_file(sibling)) return sibling;
    }
    const fs::path built = fs::path(KESTREL_SOURCE_DIR) / "build" / "kestrel-inspect";
    if (fs::is_regular_file(built)) return built;
    return {};
}

std::string find_python_bin(const std::string& given) {
    if (!given.empty()) return given;
    if (const char* env = std::getenv("KESTREL_PYTHON"); env && *env) return env;
    return "python3";
}

bool run_first_load(const fs::path& model_dir, const fs::path& cache_dir, bool pin_official,
                    const std::string& python_bin, std::string& err, bool verify_only = false) {
    const fs::path script = find_first_load_script();
    if (script.empty()) return fail(err, "first-load helper is missing");
    const std::string python = find_python_bin(python_bin);
    const fs::path inspect = find_inspect_bin();
    std::vector<std::string> args = {python, "-B", script.string(), "--model-dir",
                                     fs::absolute(model_dir).string()};
    if (!cache_dir.empty()) {
        args.push_back("--cache");
        args.push_back(fs::absolute(cache_dir).string());
    }
    if (!inspect.empty()) {
        args.push_back("--inspect");
        args.push_back(inspect.string());
    }
    if (pin_official) args.push_back("--pin-official");
    else if (unpinned_weights_env()) args.push_back("--unpinned");
    if (verify_only) args.push_back("--verify");
    if (const char* assistant = std::getenv("KESTREL_ASSISTANT"); assistant && *assistant) {
        args.push_back("--assistant");
        args.push_back(assistant);
    }

    int pipefd[2];
    if (pipe(pipefd) != 0) return fail(err, "cannot start first-load helper");
    const pid_t pid = fork();
    if (pid < 0) {
        close(pipefd[0]);
        close(pipefd[1]);
        return fail(err, "cannot start first-load helper");
    }
    if (pid == 0) {
        close(pipefd[0]);
        dup2(pipefd[1], STDERR_FILENO);
        close(pipefd[1]);
        std::vector<char*> cargs;
        cargs.reserve(args.size() + 1);
        for (auto& arg : args) cargs.push_back(arg.data());
        cargs.push_back(nullptr);
        execvp(cargs[0], cargs.data());
        _exit(127);
    }
    close(pipefd[1]);
    std::string output;
    char buf[512];
    while (true) {
        const ssize_t n = read(pipefd[0], buf, sizeof(buf));
        if (n < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (n == 0) break;
        output.append(buf, (size_t)n);
    }
    close(pipefd[0]);
    int status = 0;
    pid_t waited;
    do {
        waited = waitpid(pid, &status, 0);
    } while (waited < 0 && errno == EINTR);
    if (waited < 0) return fail(err, "first-load helper failed");
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        while (!output.empty() && (output.back() == '\n' || output.back() == '\r')) output.pop_back();
        const auto prefix = std::string("first-load: ");
        if (output.rfind(prefix, 0) == 0) output.erase(0, prefix.size());
        return fail(err, output.empty() ? "first-load helper failed" : output);
    }
    return true;
}

fs::path find_plan_dir(const fs::path& model_dir, const fs::path& cache_dir, std::string& err) {
    if (has_plan_files(model_dir)) return model_dir;
    if (!cache_dir.empty() && has_plan_files(cache_dir)) return cache_dir;
    for (const char* name : kPlanFiles) {
        std::error_code ec;
        if (!fs::is_regular_file(model_dir / name, ec) &&
            (cache_dir.empty() || !fs::is_regular_file(cache_dir / name, ec))) {
            fail(err, std::string("missing ") + name);
            return {};
        }
    }
    fail(err, "missing model.lock, model.kir, or execution.kplan");
    return {};
}

void dump_json(const Json& v, std::string& out) {
    switch (v.type) {
        case Json::NUL: out += "null"; return;
        case Json::BOOL: out += v.b ? "true" : "false"; return;
        case Json::NUM: out += v.s; return;
        case Json::STR: {
            out += '"';
            for (unsigned char c : v.s) {
                if (c == '"' || c == '\\') {
                    out += '\\';
                    out += (char)c;
                } else if (c < 0x20) {
                    static constexpr char hex[] = "0123456789abcdef";
                    out += "\\u00";
                    out += hex[c >> 4];
                    out += hex[c & 15];
                } else {
                    out += (char)c;
                }
            }
            out += '"';
            return;
        }
        case Json::ARR: {
            out += '[';
            for (size_t i = 0; i < v.a.size(); ++i) {
                if (i) out += ',';
                dump_json(v.a[i], out);
            }
            out += ']';
            return;
        }
        case Json::OBJ: {
            out += '{';
            bool first = true;
            for (const auto& [key, child] : v.o) {
                if (!first) out += ',';
                first = false;
                Json key_json;
                key_json.type = Json::STR;
                key_json.s = key;
                dump_json(key_json, out);
                out += ':';
                dump_json(child, out);
            }
            out += '}';
            return;
        }
    }
}

Json json_num(long long value) {
    Json out;
    out.type = Json::NUM;
    out.s = std::to_string(value);
    return out;
}

Json json_unum(unsigned long long value) {
    Json out;
    out.type = Json::NUM;
    out.s = std::to_string(value);
    return out;
}

Json json_str(const std::string& value) {
    Json out;
    out.type = Json::STR;
    out.s = value;
    return out;
}

bool receipt_row_matches(const Json& row, const FileIdentity& identity, std::string& sha) {
    if (row.type != Json::OBJ) return false;
    long long dev = 0, ino = 0, size = 0, mtime_ns = 0, ctime_ns = 0;
    if (!as_int(field(row, "dev"), dev) || (unsigned long long)dev != identity.dev) return false;
    if (!as_int(field(row, "ino"), ino) || (unsigned long long)ino != identity.ino) return false;
    if (!as_int(field(row, "size"), size) || (unsigned long long)size != identity.size) return false;
    if (!as_int(field(row, "mtime_ns"), mtime_ns) || mtime_ns != identity.mtime_ns) return false;
    if (!as_int(field(row, "ctime_ns"), ctime_ns) || ctime_ns != identity.ctime_ns) return false;
    return as_string(field(row, "sha256"), sha) && sha.size() == 64;
}

bool try_reuse_hash_receipt(const fs::path& plan_dir, const fs::path& model_dir,
                            const FileIdentity identities[7],
                            std::map<std::string, std::string>& actual) {
    for (size_t i = 0; i < 7; ++i) {
        if (timestamps_are_coarse(identities[i])) return false;
    }
    std::string raw, err;
    if (!read_file(plan_dir / kHashReceipt, raw, err)) return false;
    Json receipt;
    if (!parse_json(raw, receipt, err) || receipt.type != Json::OBJ) return false;
    long long schema = 0;
    std::string root;
    if (!as_int(field(receipt, "schema"), schema) || schema != 1) return false;
    if (!as_string(field(receipt, "root"), root) || root != resolved_root(model_dir)) return false;
    const Json* files = field(receipt, "files");
    if (!files || files->type != Json::OBJ || files->o.size() != 7) return false;
    actual.clear();
    for (size_t i = 0; i < 7; ++i) {
        const Json* row = field(*files, kOfficial[i]);
        std::string sha;
        if (!row || !receipt_row_matches(*row, identities[i], sha)) return false;
        actual[kOfficial[i]] = sha;
    }
    return true;
}

bool write_hash_receipt(const fs::path& plan_dir, const fs::path& model_dir,
                        const std::map<std::string, std::string>& hashes,
                        const FileIdentity identities[7], std::string& err) {
    Json receipt;
    receipt.type = Json::OBJ;
    receipt.o["schema"] = json_num(1);
    receipt.o["root"] = json_str(resolved_root(model_dir));
    Json files;
    files.type = Json::OBJ;
    for (size_t i = 0; i < 7; ++i) {
        FileIdentity current;
        if (!file_identity(model_dir / kOfficial[i], current, err)) return false;
        if (!same_identity(current, identities[i])) return fail(err, "source changed during hash");
        auto it = hashes.find(kOfficial[i]);
        if (it == hashes.end()) return fail(err, std::string("missing hash: ") + kOfficial[i]);
        Json row;
        row.type = Json::OBJ;
        row.o["dev"] = json_unum(identities[i].dev);
        row.o["ino"] = json_unum(identities[i].ino);
        row.o["size"] = json_unum(identities[i].size);
        row.o["mtime_ns"] = json_num(identities[i].mtime_ns);
        row.o["ctime_ns"] = json_num(identities[i].ctime_ns);
        row.o["sha256"] = json_str(it->second);
        files.o[kOfficial[i]] = std::move(row);
    }
    receipt.o["files"] = std::move(files);
    std::string raw;
    dump_json(receipt, raw);
    const fs::path dest = plan_dir / kHashReceipt;
    std::string tmpl = (plan_dir / (std::string(kHashReceipt) + ".XXXXXX")).string();
    std::vector<char> tmp_buf(tmpl.begin(), tmpl.end());
    tmp_buf.push_back('\0');
    const int fd = mkstemp(tmp_buf.data());
    if (fd < 0) return fail(err, "cannot write hash receipt");
    const fs::path tmp = tmp_buf.data();
    {
        FILE* out = fdopen(fd, "wb");
        if (!out) {
            close(fd);
            std::error_code ec;
            fs::remove(tmp, ec);
            return fail(err, "cannot write hash receipt");
        }
        const bool wrote = fwrite(raw.data(), 1, raw.size(), out) == raw.size();
        if (fclose(out) != 0 || !wrote) {
            std::error_code ec;
            fs::remove(tmp, ec);
            return fail(err, "cannot write hash receipt");
        }
    }
    std::error_code ec;
    fs::rename(tmp, dest, ec);
    if (ec) {
        fs::remove(tmp, ec);
        return fail(err, "cannot publish hash receipt");
    }
    return true;
}

bool official_digests(const fs::path& model_dir, const fs::path& plan_dir,
                      std::map<std::string, std::string>& actual, bool& reused,
                      FileIdentity identities[7], std::string& err) {
    for (size_t i = 0; i < 7; ++i) {
        if (!file_identity(model_dir / kOfficial[i], identities[i], err)) return false;
    }
    const auto started = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> lock(g_process_verify_mu);
        std::vector<FileIdentity> process_ids(identities, identities + 7);
        if (g_process_verify.valid && g_process_verify.model == resolved_root(model_dir) &&
            same_identity_list(g_process_verify.identities, process_ids) &&
            g_process_verify.hashes.size() == 7) {
            bool coarse = false;
            for (const FileIdentity& identity : process_ids) {
                if (timestamps_are_coarse(identity)) coarse = true;
            }
            if (!coarse) {
                actual = g_process_verify.hashes;
                reused = true;
                char buf[96];
                std::snprintf(buf, sizeof(buf), "process hash reused %.3f ms", elapsed_ms(started));
                log_plan_phase(buf);
                return true;
            }
        }
    }
    reused = try_reuse_hash_receipt(plan_dir, model_dir, identities, actual);
    if (reused) {
        char buf[96];
        std::snprintf(buf, sizeof(buf), "receipt reused %.3f ms", elapsed_ms(started));
        log_plan_phase(buf);
        return true;
    }
    actual.clear();
    for (size_t i = 0; i < 7; ++i) {
        std::string hex;
        if (!sha256_file(model_dir / kOfficial[i], hex, err)) return false;
        actual[kOfficial[i]] = hex;
        FileIdentity after;
        if (!file_identity(model_dir / kOfficial[i], after, err)) return false;
        if (!same_identity(identities[i], after)) return fail(err, "source changed during hash");
    }
    char buf[96];
    std::snprintf(buf, sizeof(buf), "rehashed %.3f ms", elapsed_ms(started));
    log_plan_phase(buf);
    return true;
}

bool as_string_array(const Json* v, std::vector<std::string>& out) {
    if (!v || v->type != Json::ARR || v->a.empty()) return false;
    out.clear();
    for (const Json& item : v->a) {
        std::string s;
        if (!as_string(&item, s) || s.empty()) return false;
        out.push_back(s);
    }
    return true;
}

bool muse_implemented_format(const std::string& fmt);

bool select_muse_layout_mapping(const Json& kir, const Json& plan, LayoutMapping& mapping, std::string& err) {
    const Json* layout = field(kir, "layout");
    const Json* plan_layout = field(plan, "layout");
    if (!layout || layout->type != Json::OBJ) return fail(err, "model.kir missing layout identity");
    if (!plan_layout || plan_layout->type != Json::OBJ)
        return fail(err, "execution.kplan missing layout identity");
    std::string kir_dump, plan_dump;
    dump_json(*layout, kir_dump);
    dump_json(*plan_layout, plan_dump);
    if (kir_dump != plan_dump)
        return fail(err, "execution.kplan layout identity does not match model.kir");
    std::string kir_id, plan_id;
    if (!as_string(field(kir, "layout_id"), kir_id) || !as_string(field(plan, "layout_id"), plan_id))
        return fail(err, "layout identity mismatch: missing layout_id");
    const std::string expect = sha256_bytes(kir_dump);
    if (kir_id != expect || plan_id != expect)
        return fail(err, "layout identity mismatch: layout_id");
    std::string rewrite, recipe, recorded_mapping;
    if (!as_string(field(*layout, "rewrite"), rewrite) || rewrite != "none")
        return fail(err, "layout identity mismatch: rewrite is not native");
    if (!as_string(field(kir, "recipe"), recipe) || recipe != "muse-glimmer-nvfp4")
        return fail(err, "model.kir recipe is not official Muse NVFP4");
    if (!as_string(field(plan, "mapping"), recorded_mapping) || recorded_mapping != "official-muse-nvfp4-mixed")
        return fail(err, "layout identity mismatch: execution.kplan mapping");
    mapping.name = recorded_mapping;
    mapping.rewrite = rewrite;
    mapping.restore = "none";
    mapping.group_values = 16;
    if (!as_string_array(field(*layout, "source_order"), mapping.source_order) ||
        !as_string_array(field(*layout, "load_order"), mapping.load_order))
        return fail(err, "layout identity mismatch: tensor/load order");
    return true;
}

bool require_muse_tensor_formats(const Json& kir, const Json& plan, std::string& err) {
    const Json* tensors = field(kir, "tensors");
    if (!tensors || tensors->type != Json::OBJ || tensors->o.empty())
        return fail(err, "layout identity mismatch: model.kir missing per-tensor formats");
    const Json* layout = field(kir, "layout");
    const Json* recorded = layout ? field(*layout, "tensor_formats") : nullptr;
    if (!recorded || recorded->type != Json::OBJ || recorded->o.empty())
        return fail(err, "layout identity mismatch: layout missing per-tensor formats");
    if (recorded->o.size() != tensors->o.size())
        return fail(err, "layout identity mismatch: per-tensor format inventory does not match tensors");
    const Json* plan_layout = field(plan, "layout");
    const Json* plan_formats = plan_layout ? field(*plan_layout, "tensor_formats") : nullptr;
    if (!plan_formats || plan_formats->type != Json::OBJ)
        return fail(err, "layout identity mismatch: execution.kplan missing per-tensor formats");
    std::string recorded_dump, plan_dump;
    dump_json(*recorded, recorded_dump);
    dump_json(*plan_formats, plan_dump);
    if (recorded_dump != plan_dump)
        return fail(err, "layout identity mismatch: execution.kplan per-tensor formats do not match model.kir");
    std::map<std::string, bool> seen;
    for (const auto& [name, row] : tensors->o) {
        if (row.type != Json::OBJ)
            return fail(err, "layout identity mismatch: tensor " + name + " is not an object");
        std::string fmt, path;
        if (!as_string(field(row, "format"), fmt) || fmt.empty())
            return fail(err, "layout identity mismatch: tensor " + name + " is missing a format");
        if (!muse_implemented_format(fmt))
            return fail(err, "unknown format " + fmt + " on " + name);
        if (!as_string(field(row, "layout_path"), path) || path.empty())
            return fail(err, "layout identity mismatch: tensor " + name + " layout path does not match format " + fmt);
        const Json* ident = field(*recorded, name.c_str());
        std::string ident_fmt, ident_path;
        if (!ident || ident->type != Json::OBJ ||
            !as_string(field(*ident, "format"), ident_fmt) || ident_fmt != fmt ||
            !as_string(field(*ident, "layout_path"), ident_path) || ident_path != path)
            return fail(err, "layout identity mismatch: tensor " + name + " format record disagrees with layout identity");
        seen[fmt] = true;
    }
    if (!seen["NVFP4"] || !seen["W4A16_NVFP4"] || !seen["MXFP8"] || !seen["BF16"])
        return fail(err, "mixed Muse checkpoint is missing NVFP4, W4A16_NVFP4, MXFP8, or BF16");
    return true;
}

bool select_layout_mapping(const Json& kir, const Json& plan, LayoutMapping& mapping, std::string& err) {
    std::string recipe;
    if (as_string(field(kir, "recipe"), recipe) && recipe == "muse-glimmer-nvfp4")
        return select_muse_layout_mapping(kir, plan, mapping, err);
    const Json* layout = field(kir, "layout");
    const Json* plan_layout = field(plan, "layout");
    if (!layout || layout->type != Json::OBJ) return fail(err, "model.kir missing layout identity");
    if (!plan_layout || plan_layout->type != Json::OBJ)
        return fail(err, "execution.kplan missing layout identity");
    std::string kir_dump, plan_dump;
    dump_json(*layout, kir_dump);
    dump_json(*plan_layout, plan_dump);
    if (kir_dump != plan_dump)
        return fail(err, "execution.kplan layout identity does not match model.kir");
    std::string kir_id, plan_id;
    if (!as_string(field(kir, "layout_id"), kir_id) || !as_string(field(plan, "layout_id"), plan_id))
        return fail(err, "layout identity mismatch: missing layout_id");
    const std::string expect = sha256_bytes(kir_dump);
    if (kir_id != expect || plan_id != expect)
        return fail(err, "layout identity mismatch: layout_id");

    const Json* mx = field(*layout, "mxfp4");
    const Json* restore = field(*layout, "restore");
    const Json* blob = field(*layout, "expert_blob");
    std::string rewrite, encoding, nibble_layout, pairing, scale_place, scale_dtype;
    std::string contract, math, output, restore_place, blob_place, blob_nibble;
    long long group = 0, axis = 0, restore_group = 0, block_bytes = 0;
    if (!as_string(field(*layout, "rewrite"), rewrite) || rewrite != "none")
        return fail(err, "layout identity mismatch: rewrite is not native");
    if (!mx || mx->type != Json::OBJ ||
        !as_string(field(*mx, "encoding"), encoding) || encoding != "MXFP4-E2M1" ||
        !as_string(field(*mx, "nibble_layout"), nibble_layout) || nibble_layout != "adjacent" ||
        !as_string(field(*mx, "nibble_pairing"), pairing) ||
        !as_string(field(*mx, "scale_placement"), scale_place) || scale_place != "sidecar" ||
        !as_string(field(*mx, "scale_dtype"), scale_dtype) || scale_dtype != "UE8M0")
        return fail(err, "layout identity mismatch: MXFP4 packing");
    if (!as_int(field(*layout, "group_values"), group) || group != 32 ||
        !as_int(field(*layout, "group_axis"), axis) || axis != 1)
        return fail(err, "layout identity mismatch: group geometry");
    if (!restore || restore->type != Json::OBJ ||
        !as_string(field(*restore, "contract"), contract) || contract != "official.qscale_weight" ||
        !as_string(field(*restore, "math"), math) || math != "div-e4m3-mul" ||
        !as_string(field(*restore, "output"), output) || output != "BF16" ||
        !as_string(field(*restore, "scale_placement"), restore_place) || restore_place != "sidecar" ||
        !as_int(field(*restore, "group_values"), restore_group) || restore_group != 32)
        return fail(err, "layout identity mismatch: restore contract");
    if (!blob || blob->type != Json::OBJ ||
        !as_string(field(*blob, "scale_placement"), blob_place) || blob_place != "block-start" ||
        !as_string(field(*blob, "nibble_layout"), blob_nibble) || blob_nibble != "ggml-split" ||
        !as_int(field(*blob, "block_bytes"), block_bytes) || block_bytes != 17)
        return fail(err, "layout identity mismatch: expert blob packing");
    const Json* roles = field(*blob, "roles");
    std::vector<std::string> expert_roles;
    if (!as_string_array(roles, expert_roles) || expert_roles != std::vector<std::string>{"w1", "w2"})
        return fail(err, "layout identity mismatch: expert blob roles");
    const Json* concat = field(*layout, "concat_order");
    if (!concat || concat->type != Json::ARR || concat->a.empty())
        return fail(err, "layout identity mismatch: concat order");
    mapping.concat_sources.clear();
    for (const Json& recipe : concat->a) {
        if (recipe.type != Json::OBJ) return fail(err, "layout identity mismatch: concat order");
        std::vector<std::string> sources;
        if (!as_string_array(field(recipe, "sources"), sources))
            return fail(err, "layout identity mismatch: concat order");
        mapping.concat_sources.push_back(std::move(sources));
    }
    if (!as_string_array(field(*layout, "source_order"), mapping.source_order) ||
        !as_string_array(field(*layout, "load_order"), mapping.load_order))
        return fail(err, "layout identity mismatch: tensor/load order");

    mapping.nibble_pairing = pairing;
    mapping.restore = contract;
    mapping.rewrite = rewrite;
    mapping.group_values = (int)group;
    mapping.expert_roles = expert_roles;
    if (pairing == "low-nibble-even") {
        mapping.name = "official-nano-mxfp4-low-nibble";
        mapping.remap_nibbles = false;
    } else if (pairing == "high-nibble-even") {
        mapping.name = "remap-mxfp4-high-nibble";
        mapping.remap_nibbles = true;
    } else {
        return fail(err, "layout identity mismatch: no engine mapping for nibble pairing");
    }
    std::string recorded_mapping;
    if (!as_string(field(plan, "mapping"), recorded_mapping) || recorded_mapping != mapping.name)
        return fail(err, "layout identity mismatch: execution.kplan mapping");
    if (const Json* nibble = field(kir, "nibble_order")) {
        std::string stamped;
        if (!as_string(nibble, stamped))
            return fail(err, "layout identity mismatch: model.kir nibble_order disagrees with measured layout");
        if (stamped == "low-first") stamped = "low-nibble-even";
        else if (stamped == "high-first") stamped = "high-nibble-even";
        if (stamped != pairing)
            return fail(err, "layout identity mismatch: model.kir nibble_order disagrees with measured layout");
    }
    if (const Json* stamped_group = field(kir, "group_values")) {
        long long value = 0;
        if (!as_int(stamped_group, value) || value != group)
            return fail(err, "layout identity mismatch: model.kir group_values disagrees with measured layout");
    }
    return true;
}

bool implemented_format(const std::string& fmt) {
    return fmt == "MXFP4-E2M1" || fmt == "BF16+FP8-qscale" || fmt == "BF16" ||
           fmt == "F32" || fmt == "UE8M0" || fmt == "F32-pow2";
}

bool muse_implemented_format(const std::string& fmt) {
    return fmt == "NVFP4" || fmt == "W4A16_NVFP4" || fmt == "MXFP8" ||
           fmt == "BF16" || fmt == "F32";
}

std::string layout_path_for(const std::string& fmt, const std::string& pairing) {
    if (fmt == "MXFP4-E2M1") {
        if (pairing == "high-nibble-even") return "mxfp4-adjacent-sidecar-high-nibble";
        return "mxfp4-adjacent-sidecar";
    }
    if (fmt == "BF16+FP8-qscale") return "qscale-restore-bf16";
    if (fmt == "BF16") return "bf16-native";
    if (fmt == "F32") return "f32-native";
    if (fmt == "UE8M0") return "ue8m0-sidecar";
    if (fmt == "F32-pow2") return "f32-pow2-sidecar";
    return {};
}

std::string muse_layout_path_for(const std::string& fmt) {
    if (fmt == "NVFP4") return "nvfp4-e2m1-block16";
    if (fmt == "W4A16_NVFP4") return "w4a16-nvfp4-block16";
    if (fmt == "MXFP8") return "mxfp8-e4m3-block32";
    if (fmt == "BF16") return "bf16-native";
    if (fmt == "F32") return "f32-native";
    return {};
}

using TensorLookup = std::unordered_map<std::string_view, const KirTensor*>;

bool parse_params_json(const fs::path& model_dir, Json& params) {
    std::string text, err;
    if (!read_file(model_dir / "params.json", text, err)) return false;
    Parser ps{text.data(), text.data() + text.size(), {}, true};
    if (!ps.value(params, 0)) return false;
    ps.ws();
    return ps.p == ps.end && params.type == Json::OBJ;
}

bool measure_nano_load_order(const Json& params, const TensorLookup& tensors,
                             const std::vector<std::string>& source_order,
                             std::vector<std::string>& load) {
    load.clear();
    std::string pattern;
    long long n_layers = 0;
    if (!as_string(field(params, "hybrid_layer_pattern"), pattern) ||
        !as_int(field(params, "n_layers"), n_layers) || n_layers <= 0 ||
        (long long)pattern.size() != n_layers)
        return false;
    std::unordered_set<std::string_view> added;
    added.reserve(tensors.size());
    load.reserve(tensors.size());
    auto add = [&](const std::string& name) {
        const auto it = tensors.find(name);
        // Borrow from the inventory, never from a temporary generated name.
        if (it != tensors.end() && added.insert(it->first).second) load.push_back(name);
    };
    static const char* sdsa_qkv[] = {
        "attention.wq.weight", "attention.wk.weight", "attention.wv.weight"};
    static const char* sdsa_kw[] = {
        "attention.indexer.wk.weight", "attention.indexer.weights_proj.weight"};
    static const char* gdp_in[] = {
        "attention.wq.weight", "attention.wk.weight", "attention.wv.weight",
        "attention.wo_gate.weight"};
    static const char* gdp_ab[] = {
        "attention.w_decay.weight", "attention.w_beta.weight"};
    static const char* gdp_conv[] = {
        "attention.q_conv1d.weight", "attention.k_conv1d.weight",
        "attention.v_conv1d.weight"};
    auto add_layer = [&](const std::string& prefix, char letter) {
        if (letter == '-') {
            add(prefix + "ffn_norm.weight");
            add(prefix + "ffn.ffn.w1.weight");
            add(prefix + "ffn.ffn.w2.weight");
        } else {
            add(prefix + "attention_norm.weight");
            if (letter == 'M') {
                for (const char* src : gdp_in) add(prefix + src);
                for (const char* src : gdp_ab) add(prefix + src);
                for (const char* src : gdp_conv) add(prefix + src);
                add(prefix + "attention.wo.weight");
            } else if (letter == '*') {
                for (const char* src : sdsa_qkv) add(prefix + src);
                add(prefix + "attention.wo.weight");
                add(prefix + "attention.indexer.wq_b.weight");
                for (const char* src : sdsa_kw) add(prefix + src);
            }
        }
        if (letter == 'M' || letter == 'E' || letter == '*') {
            add(prefix + "gate.weight");
            long long n_expert = 0;
            const Json* moe = field(params, "moe");
            if (moe && as_int(field(*moe, "num_experts"), n_expert) && n_expert > 0) {
                for (long long expert = 0; expert < n_expert; ++expert) {
                    add(prefix + "experts." + std::to_string(expert) + ".w1.weight");
                    add(prefix + "experts." + std::to_string(expert) + ".w2.weight");
                }
            }
        }
    };
    for (long long i = 0; i < n_layers; ++i)
        add_layer("layers." + std::to_string(i) + ".", pattern[(size_t)i]);
    const Json* mtp = field(params, "mtp");
    long long mtp_layers = 0;
    if (mtp && mtp->type == Json::OBJ && as_int(field(*mtp, "n_layers"), mtp_layers) && mtp_layers > 0)
        add_layer("mtp_layers.0.", '*');
    add("norm.weight");
    add("tok_embeddings.weight");
    add("output.weight");
    for (const std::string& name : source_order) add(name);
    return !load.empty();
}

bool require_tensor_formats(const Json& kir, const Json& plan, const LayoutMapping& mapping,
                            std::string& err) {
    const Json* tensors = field(kir, "tensors");
    if (!tensors || tensors->type != Json::OBJ || tensors->o.empty())
        return fail(err, "layout identity mismatch: model.kir missing per-tensor formats");
    const Json* layout = field(kir, "layout");
    const Json* recorded = layout ? field(*layout, "tensor_formats") : nullptr;
    if (!recorded || recorded->type != Json::OBJ || recorded->o.empty())
        return fail(err, "layout identity mismatch: layout missing per-tensor formats");
    if (recorded->o.size() != tensors->o.size())
        return fail(err, "layout identity mismatch: per-tensor format inventory does not match tensors");
    const Json* plan_layout = field(plan, "layout");
    const Json* plan_formats = plan_layout ? field(*plan_layout, "tensor_formats") : nullptr;
    if (!plan_formats || plan_formats->type != Json::OBJ)
        return fail(err, "layout identity mismatch: execution.kplan missing per-tensor formats");
    std::string recorded_dump, plan_dump;
    dump_json(*recorded, recorded_dump);
    dump_json(*plan_formats, plan_dump);
    if (recorded_dump != plan_dump)
        return fail(err, "layout identity mismatch: execution.kplan per-tensor formats do not match model.kir");

    std::map<std::string, bool> seen;
    bool has_mxfp4 = false, has_bf16 = false;
    for (const auto& [name, row] : tensors->o) {
        if (row.type != Json::OBJ)
            return fail(err, "layout identity mismatch: tensor " + name + " is not an object");
        std::string fmt, path;
        if (!as_string(field(row, "format"), fmt) || fmt.empty())
            return fail(err, "layout identity mismatch: tensor " + name + " is missing a format");
        if (!implemented_format(fmt))
            return fail(err, "layout identity mismatch: unknown format " + fmt + " on " + name);
        if (const Json* encoding = field(row, "encoding")) {
            std::string encoded;
            if (!as_string(encoding, encoded) || encoded != fmt)
                return fail(err, "layout identity mismatch: unknown format " +
                            (encoded.empty() ? std::string("encoding") : encoded) + " on " + name);
            if (!implemented_format(encoded))
                return fail(err, "layout identity mismatch: unknown format " + encoded + " on " + name);
        }
        if (!as_string(field(row, "layout_path"), path) || path != layout_path_for(fmt, mapping.nibble_pairing))
            return fail(err, "layout identity mismatch: tensor " + name + " layout path does not match format " + fmt);
        const Json* ident = field(*recorded, name.c_str());
        std::string ident_fmt, ident_path;
        if (!ident || ident->type != Json::OBJ ||
            !as_string(field(*ident, "format"), ident_fmt) || ident_fmt != fmt ||
            !as_string(field(*ident, "layout_path"), ident_path) || ident_path != path)
            return fail(err, "layout identity mismatch: tensor " + name + " format record disagrees with layout identity");
        const Json* tensor_layout = field(row, "layout");
        if (fmt == "MXFP4-E2M1") {
            std::string pairing, scale_place;
            const Json* mx = layout ? field(*layout, "mxfp4") : nullptr;
            std::string expect_pairing, expect_place;
            if (!tensor_layout || tensor_layout->type != Json::OBJ || !mx ||
                !as_string(field(*tensor_layout, "nibble_pairing"), pairing) ||
                !as_string(field(*mx, "nibble_pairing"), expect_pairing) || pairing != expect_pairing ||
                !as_string(field(*tensor_layout, "scale_placement"), scale_place) ||
                !as_string(field(*mx, "scale_placement"), expect_place) || scale_place != expect_place)
                return fail(err, "layout identity mismatch: tensor " + name + " MXFP4 layout does not match identity");
            has_mxfp4 = true;
        }
        if (fmt == "BF16+FP8-qscale") {
            std::string math, expect_math;
            const Json* restore = layout ? field(*layout, "restore") : nullptr;
            if (!tensor_layout || tensor_layout->type != Json::OBJ || !restore ||
                !as_string(field(*tensor_layout, "math"), math) ||
                !as_string(field(*restore, "math"), expect_math) || math != expect_math)
                return fail(err, "layout identity mismatch: tensor " + name + " restore math does not match identity");
            has_bf16 = true;
        }
        if (fmt == "BF16") has_bf16 = true;
        seen[fmt] = true;
    }
    const Json* formats = layout ? field(*layout, "formats") : nullptr;
    if (!formats || formats->type != Json::ARR || formats->a.size() != seen.size())
        return fail(err, "layout identity mismatch: layout format list does not match per-tensor formats");
    std::map<std::string, bool> listed;
    for (const Json& item : formats->a) {
        std::string fmt;
        if (!as_string(&item, fmt) || !seen[fmt] || listed[fmt])
            return fail(err, "layout identity mismatch: layout format list does not match per-tensor formats");
        listed[fmt] = true;
    }
    if (listed.size() != seen.size())
        return fail(err, "layout identity mismatch: layout format list does not match per-tensor formats");
    const bool observed_mixed = seen.size() > 1;
    if (const Json* mixed = layout ? field(*layout, "mixed") : nullptr) {
        if (mixed->type != Json::BOOL || mixed->b != observed_mixed)
            return fail(err, "layout identity mismatch: layout mixed flag does not match per-tensor formats");
    }
    if (observed_mixed && (!has_mxfp4 || !has_bf16))
        return fail(err, "layout identity mismatch: mixed checkpoint is missing MXFP4 or BF16 tensors");
    return true;
}

bool read_kplan_defaults(const Json& plan, PlanDefaults& defaults, std::string& err) {
    const Json* raw = field(plan, "defaults");
    if (!raw || raw->type != Json::OBJ)
        return fail(err, "execution.kplan missing kernel/layout/context defaults");
    long long sm = 0, tp = 0, rank = -1;
    std::string values, rewrite, context, kernel, mapping, layout_id;
    if (!as_int(field(*raw, "sm"), sm) || sm != 120 ||
        !as_int(field(*raw, "tp"), tp) || tp != 1 ||
        !as_int(field(*raw, "rank"), rank) || rank != 0)
        return fail(err, "execution.kplan defaults are not SM120 TP1 rank 0");
    if (!as_string(field(*raw, "values"), values) || values != "native" ||
        !as_string(field(*raw, "rewrite"), rewrite) || rewrite != "none")
        return fail(err, "execution.kplan defaults refuse MXFP8 rewrite");
    if (!as_string(field(*raw, "context"), context) || context != "sm120-tp1-rank0")
        return fail(err, "execution.kplan context default is not sm120-tp1-rank0");
    if (!as_string(field(*raw, "kernel"), kernel) || kernel.empty())
        return fail(err, "execution.kplan missing kernel default");
    if (kernel.find("mxfp8") != std::string::npos)
        return fail(err, "execution.kplan kernel default refuses MXFP8 rewrite");
    if (kernel != kKernel && kernel != kMuseKernel && kernel != kNanoExl3Kernel &&
        kernel != kNanoExl3KernelUniform)
        return fail(err, "unimplemented kernel default: " + kernel);
    const Json* kernels = field(*raw, "kernels");
    defaults.kernels.clear();
    if (!kernels || kernels->type != Json::OBJ)
        return fail(err, "execution.kplan kernel defaults are not the native mixed path");
    for (const auto& [key, value] : kernels->o) {
        std::string name;
        if (!as_string(&value, name) || name.empty())
            return fail(err, "execution.kplan kernel defaults are not the native mixed path");
        defaults.kernels[key] = name;
    }
    if (kernel == kNanoExl3Kernel || kernel == kNanoExl3KernelUniform) {
        std::string experts, projections, gdp, output, restore;
        if (!as_string(field(*kernels, "experts"), experts) || experts != "basalt.mistral5.exl3" ||
            !as_string(field(*kernels, "projections"), projections) || projections != "basalt.mistral5.exl3" ||
            !as_string(field(*kernels, "gdp"), gdp) || gdp != "basalt.mistral5.exl3" ||
            !as_string(field(*kernels, "output"), output) || output != "basalt.mistral5.exl3" ||
            !as_string(field(*kernels, "restore"), restore) || restore != "none")
            return fail(err, "unimplemented kernel default: " + kernel);
    } else if (kernel == kMuseKernel) {
        std::string mlp, attention, embed, output, vision_mxfp8, vision_w4a16, rewrite_kernel;
        if (!as_string(field(*kernels, "mlp"), mlp) || mlp != "basalt.museglimmer.nvfp4" ||
            !as_string(field(*kernels, "attention"), attention) ||
            attention != "basalt.museglimmer.w4a16-nvfp4" ||
            !as_string(field(*kernels, "embed"), embed) || embed != "basalt.museglimmer.w4a16-nvfp4" ||
            !as_string(field(*kernels, "output"), output) || output != "basalt.museglimmer.w4a16-nvfp4" ||
            !as_string(field(*kernels, "vision_mxfp8"), vision_mxfp8) ||
            vision_mxfp8 != "basalt.museglimmer.mxfp8" ||
            !as_string(field(*kernels, "vision_w4a16"), vision_w4a16) ||
            vision_w4a16 != "basalt.museglimmer.w4a16-nvfp4" ||
            !as_string(field(*kernels, "rewrite"), rewrite_kernel) || rewrite_kernel != "none")
            return fail(err, "unimplemented kernel default: " + kernel);
    } else {
        std::string experts, projections, gdp, output, restore;
        if (!as_string(field(*kernels, "experts"), experts) || experts != "basalt.mistral5.mxfp4" ||
            !as_string(field(*kernels, "projections"), projections) || projections != "basalt.mistral5.bf16" ||
            !as_string(field(*kernels, "gdp"), gdp) || gdp != "basalt.mistral5.bf16" ||
            !as_string(field(*kernels, "output"), output) || output != "basalt.mistral5.bf16" ||
            !as_string(field(*kernels, "restore"), restore) || restore != "official.qscale_weight")
            return fail(err, "unimplemented kernel default: " + kernel);
    }
    std::string plan_mapping, plan_layout;
    if (!as_string(field(*raw, "mapping"), mapping) ||
        !as_string(field(plan, "mapping"), plan_mapping) || mapping != plan_mapping)
        return fail(err, "execution.kplan mapping default does not match the plan");
    if (!as_string(field(*raw, "layout_id"), layout_id) ||
        !as_string(field(plan, "layout_id"), plan_layout) || layout_id != plan_layout)
        return fail(err, "execution.kplan layout default does not match the plan");
    defaults.kernel = kernel;
    defaults.mapping = mapping;
    defaults.layout_id = layout_id;
    defaults.context = context;
    defaults.rewrite = rewrite;
    defaults.sm = (int)sm;
    defaults.tp = (int)tp;
    defaults.rank = (int)rank;
    return true;
}

}  // namespace

fs::path default_plan_cache() {
    if (const char* env = std::getenv("KESTREL_CACHE"); env && *env) return env;
    return {};
}

bool is_kestrel_pack(const fs::path& root) {
    std::error_code ec;
    if (fs::is_regular_file(root / "kestrel.manifest", ec)) return true;
    const std::string name = root.filename().string();
    const std::string suffix = ".kestrel";
    return fs::is_directory(root, ec) && name.size() >= suffix.size() &&
           name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0;
}

bool verify_native_start(const fs::path& root, const fs::path& cache, bool pinned, std::string& err) {
    const startup::Stage stage{"native_verify"};
    if (!ensure_startup_plan(root, cache, pinned, err) ||
        !verify_startup_plan(root, cache, pinned, err)) return false;
    stage.finish();
    return true;
}

NativeInputCheck watch_native_inputs(const fs::path& root, std::string& err) {
    const auto cache = default_plan_cache();
    const auto assistant = process_assistant_key();
    const bool unpinned = unpinned_weights_env();
    // Muse may also discover an adjacent assistant without an explicit
    // launch option. The pack walk covers embedded assistants, but an
    // explicit assistant can still provide the DFlash config externally.
    auto inputs = [root, assistant](std::vector<FileIdentity>& out, std::string& config_hash,
                                    std::string& error) {
        if (!refuse_basalt(root, error) || !collect_process_identities(root, out, error)) return false;
        if (is_kestrel_pack(root) && !assistant.empty() && is_muse_nvfp4_dir(root)) {
            if (!refuse_basalt(assistant, error)) return false;
            // Only the opener decides whether a drafter config is required.
            // Pack verification does not cover an external config, so compare
            // its contents even when stat cannot distinguish two writes.
            const fs::path config = fs::path(assistant) / "config.json";
            std::error_code ec;
            if (fs::is_regular_file(config, ec)) {
                FileIdentity identity;
                if (!file_identity(config, identity, error) ||
                    !sha256_file(config, config_hash, error)) return false;
                out.push_back(identity);
            } else if (ec && ec != std::errc::no_such_file_or_directory) {
                return fail(error, "cannot inspect assistant configuration");
            }
        }
        if (assistant.empty() && !is_kestrel_pack(root) && is_muse_nvfp4_dir(root) &&
            fs::is_directory(root / "assistant")) {
            if (!refuse_basalt(root / "assistant", error)) return false;
            for (const auto name : kMuseAssistantOfficial) {
                FileIdentity identity;
                if (!file_identity(root / "assistant" / name, identity, error)) return false;
                out.push_back(identity);
            }
        }
        return true;
    };
    std::vector<FileIdentity> sources, plans;
    std::string config_hash;
    if (!inputs(sources, config_hash, err)) return {};
    const fs::path plan = find_plan_dir(root, cache, err);
    if (plan.empty() || !collect_plan_identities(plan, plans, err)) return {};
    return [=](std::string& error) {
        std::vector<FileIdentity> current, current_plans;
        std::string current_config_hash;
        if (!refuse_basalt(plan, error) ||
            (!cache.empty() && !refuse_basalt(cache, error)) ||
            (!assistant.empty() && !refuse_basalt(assistant, error))) return false;
        if (default_plan_cache() != cache || process_assistant_key() != assistant ||
            unpinned_weights_env() != unpinned || find_plan_dir(root, cache, error) != plan ||
            !inputs(current, current_config_hash, error))
            return fail(error, "source changed during native startup");
        if (current_config_hash != config_hash)
            return fail(error, "source changed during native startup: assistant configuration");
        if (!same_identity_list(sources, current) ||
            !collect_plan_identities(plan, current_plans, error) || !same_identity_list(plans, current_plans))
            return fail(error, "source changed during native startup");
        // An official plan can appear in the other directory without
        // changing the identities of the plan we actually opened.
        if (unpinned && !is_kestrel_pack(root) &&
            !refuse_unpinned_official_cache(root, cache, error)) return false;
        // Respect the verifier's conservative rule on coarse filesystems.
        if (std::any_of(sources.begin(), sources.end(), timestamps_are_coarse) ||
            std::any_of(plans.begin(), plans.end(), timestamps_are_coarse))
            return verify_startup_plan(root, cache, !unpinned, error);
        return true;
    };
}

bool ensure_startup_plan(const fs::path& model_dir, const fs::path& cache_dir, bool pin_official,
                         std::string& err, const std::string& python) {
    err.clear();
    if (!refuse_basalt(model_dir, err)) return false;
    std::error_code ec;
    if (!fs::is_directory(model_dir, ec)) return fail(err, "model directory missing");
    if (is_kestrel_pack(model_dir) || (!cache_dir.empty() && is_kestrel_pack(cache_dir) &&
                                      fs::is_regular_file(cache_dir / "kestrel.manifest", ec))) {
        const fs::path pack = is_kestrel_pack(model_dir) ? model_dir : cache_dir;
        if (!cache_dir.empty() && !refuse_basalt(cache_dir, err)) return false;
        std::vector<FileIdentity> pack_identities;
        std::string identity_err;
        if (is_kestrel_pack(model_dir) &&
            collect_process_identities(pack, pack_identities, identity_err) &&
            try_reuse_process_verify(pack, cache_dir, pin_official, pack_identities))
            return true;
        return run_first_load(model_dir, cache_dir, pin_official, python, err);
    }
    if (!cache_dir.empty()) {
        const std::string cache_name = cache_dir.filename().string();
        if (cache_name.size() >= 8 && cache_name.compare(cache_name.size() - 8, 8, ".kestrel") == 0)
            return run_first_load(model_dir, cache_dir, pin_official, python, err);
    }
    if (is_muse_nvfp4_dir(model_dir)) {
        if (!require_muse_files(model_dir, err)) return false;
    } else if (is_nano_exl3_dir(model_dir)) {
        if (!require_nano_exl3_files(model_dir, err)) return false;
    } else {
        for (const char* name : kOfficial) {
            if (!fs::is_regular_file(model_dir / name, ec))
                return fail(err, std::string("missing official file: ") + name);
        }
    }
    if (!refuse_basalt(model_dir, err)) return false;
    if (unpinned_weights_env() && !refuse_unpinned_official_cache(model_dir, cache_dir, err))
        return false;
    if (has_plan_files(model_dir) || (!cache_dir.empty() && has_plan_files(cache_dir)))
        return true;
    if (any_plan_file(model_dir, cache_dir)) return true;
    return run_first_load(model_dir, cache_dir, pin_official, python, err);
}

bool verify_startup_plan(const fs::path& model_dir, const fs::path& cache_dir, bool pin_official,
                         std::string& err) {
    err.clear();
    const auto started = std::chrono::steady_clock::now();
    if (!refuse_basalt(model_dir, err)) return false;
    std::error_code ec;
    if (!fs::is_directory(model_dir, ec)) return fail(err, "model directory missing");
    if (is_kestrel_pack(model_dir) || (!cache_dir.empty() &&
                                      fs::is_regular_file(cache_dir / "kestrel.manifest", ec))) {
        const fs::path pack = is_kestrel_pack(model_dir) ? model_dir : cache_dir;
        if (!cache_dir.empty() && !refuse_basalt(cache_dir, err)) return false;
        std::vector<FileIdentity> pack_identities;
        std::string identity_err;
        const bool have_pack = is_kestrel_pack(model_dir) &&
            collect_process_identities(pack, pack_identities, identity_err);
        if (have_pack && try_reuse_process_verify(pack, cache_dir, pin_official, pack_identities)) {
            char buf[96];
            std::snprintf(buf, sizeof(buf), "process verify reused %.3f ms", elapsed_ms(started));
            log_plan_phase(buf);
            return true;
        }
        if (!run_first_load(model_dir, cache_dir, pin_official, {}, err, true)) return false;
        if (have_pack) {
            std::vector<FileIdentity> after;
            std::string after_err;
            if (!collect_process_identities(pack, after, after_err) ||
                !same_identity_list(pack_identities, after))
                return fail(err, "source changed during hash");
            remember_process_verify(pack, cache_dir, pin_official, after);
        }
        char buf[96];
        std::snprintf(buf, sizeof(buf), "verify %.3f ms", elapsed_ms(started));
        log_plan_phase(buf);
        return true;
    }
    std::vector<FileIdentity> process_identities;
    std::string identity_err;
    const bool have_identities = collect_process_identities(model_dir, process_identities, identity_err);
    const bool process_hit = have_identities &&
        try_reuse_process_verify(model_dir, cache_dir, pin_official, process_identities);
    if (process_hit) {
        char buf[96];
        std::snprintf(buf, sizeof(buf), "process verify reused %.3f ms", elapsed_ms(started));
        log_plan_phase(buf);
    }
    if (is_muse_nvfp4_dir(model_dir)) {
        if (!require_muse_files(model_dir, err)) return false;
        if (!refuse_basalt(model_dir, err)) return false;
        if (unpinned_weights_env() && !refuse_unpinned_official_cache(model_dir, cache_dir, err))
            return false;
        if (process_hit && process_plan_identities_match(model_dir, cache_dir)) {
            std::string plan_err;
            const fs::path plan_dir = find_plan_dir(model_dir, cache_dir, plan_err);
            if (plan_dir.empty())
                return fail(err, plan_err.empty() ? "missing model.lock, model.kir, or execution.kplan"
                                                  : plan_err);
            if (!refuse_basalt(plan_dir, err)) return false;
            char buf[96];
            std::snprintf(buf, sizeof(buf), "verify %.3f ms", elapsed_ms(started));
            log_plan_phase(buf);
            return true;
        }
        if (!run_first_load(model_dir, cache_dir, pin_official, {}, err, true)) return false;
        if (have_identities) {
            std::vector<FileIdentity> after;
            std::string after_err;
            if (!collect_process_identities(model_dir, after, after_err) ||
                !same_identity_list(process_identities, after))
                return fail(err, "source changed during hash");
            std::string plan_err;
            const fs::path plan_dir = find_plan_dir(model_dir, cache_dir, plan_err);
            std::vector<FileIdentity> plan_identities;
            if (!plan_dir.empty()) collect_plan_identities(plan_dir, plan_identities, plan_err);
            remember_process_verify(model_dir, cache_dir, pin_official, after, {}, plan_identities);
        }
        char buf[96];
        std::snprintf(buf, sizeof(buf), "verify %.3f ms", elapsed_ms(started));
        log_plan_phase(buf);
        return true;
    }
    if (is_nano_exl3_dir(model_dir)) {
        if (!require_nano_exl3_files(model_dir, err)) return false;
        if (!refuse_basalt(model_dir, err)) return false;
        if (process_hit && process_plan_identities_match(model_dir, cache_dir)) {
            if (!cache_dir.empty() && !refuse_basalt(cache_dir, err)) return false;
            std::string plan_err;
            const fs::path plan_dir = find_plan_dir(model_dir, cache_dir, plan_err);
            if (plan_dir.empty() || !refuse_basalt(plan_dir, err))
                return fail(err, plan_dir.empty() ? "missing model.lock, model.kir, or execution.kplan" : err);
            char buf[96];
            std::snprintf(buf, sizeof(buf), "verify %.3f ms", elapsed_ms(started));
            log_plan_phase(buf);
            return true;
        }
        if (!run_first_load(model_dir, cache_dir, pin_official, {}, err, true)) return false;
        if (have_identities) {
            std::vector<FileIdentity> after;
            std::string after_err;
            if (!collect_process_identities(model_dir, after, after_err) ||
                !same_identity_list(process_identities, after))
                return fail(err, "source changed during hash");
            std::string plan_err;
            const fs::path plan_dir = find_plan_dir(model_dir, cache_dir, plan_err);
            std::vector<FileIdentity> plan_identities;
            if (!plan_dir.empty()) collect_plan_identities(plan_dir, plan_identities, plan_err);
            remember_process_verify(model_dir, cache_dir, pin_official, after, {}, plan_identities);
        }
        char buf[96];
        std::snprintf(buf, sizeof(buf), "verify %.3f ms", elapsed_ms(started));
        log_plan_phase(buf);
        return true;
    }
    for (const char* name : kOfficial) {
        if (!fs::is_regular_file(model_dir / name, ec))
            return fail(err, std::string("missing official file: ") + name);
    }
    if (!refuse_basalt(model_dir, err)) return false;

    const fs::path plan_dir = find_plan_dir(model_dir, cache_dir, err);
    if (plan_dir.empty()) return false;
    if (!refuse_basalt(plan_dir, err)) return false;

    std::map<std::string, std::string> actual;
    bool reused = false;
    FileIdentity identities[7];
    if (!official_digests(model_dir, plan_dir, actual, reused, identities, err)) return false;
    if (unpinned_weights_env() && !refuse_unpinned_official_cache(model_dir, cache_dir, err))
        return false;

    std::string lock_raw, kir_raw, plan_raw;
    if (!read_file(plan_dir / "model.lock", lock_raw, err)) return false;
    if (!read_file(plan_dir / "model.kir", kir_raw, err)) return false;
    if (!read_file(plan_dir / "execution.kplan", plan_raw, err)) return false;

    Json lock, kir, plan;
    if (!parse_json(lock_raw, lock, err)) return fail(err, "model.lock: " + err);
    if (!parse_json(kir_raw, kir, err)) return fail(err, "model.kir: " + err);
    if (!parse_json(plan_raw, plan, err)) return fail(err, "execution.kplan: " + err);
    if (lock.type != Json::OBJ) return fail(err, "model.lock is not an object");
    if (kir.type != Json::OBJ) return fail(err, "model.kir is not an object");
    if (plan.type != Json::OBJ) return fail(err, "execution.kplan is not an object");
    const Json* unpinned_flag = field(lock, "unpinned");
    const bool lock_unpinned = unpinned_flag && unpinned_flag->type == Json::BOOL && unpinned_flag->b;
    if (pin_official && lock_unpinned)
        return fail(err, "unpinned plan cannot be used by a pinned launch");
    if (unpinned_weights_env() && !lock_unpinned)
        return fail(err, "pinned plan cannot be used by an unpinned launch");
    if (pin_official) {
        for (size_t i = 0; i < 7; ++i) {
            if (actual[kOfficial[i]] != kOfficialSha[i])
                return fail(err, std::string("unverified copy: SHA-256 mismatch: ") + kOfficial[i]);
        }
    }

    std::string revision, repo, ir_sha;
    if (!as_string(field(lock, "revision"), revision) || revision != kRev)
        return fail(err, "wrong revision");
    if (const Json* repo_v = field(lock, "repo"); repo_v && (!as_string(repo_v, repo) || repo != kRepo))
        return fail(err, "wrong revision");
    if (!as_string(field(lock, "ir_sha256"), ir_sha) || ir_sha != sha256_bytes(kir_raw))
        return fail(err, "hash mismatch: model.kir");

    const Json* sha = field(lock, "sha256");
    if (!sha || sha->type != Json::OBJ) return fail(err, "model.lock missing sha256");
    if (sha->o.size() != 7) return fail(err, "model.lock sha256 must name the seven official files");
    for (const auto& [name, hex] : actual) {
        std::string locked;
        if (!as_string(field(*sha, name.c_str()), locked) || locked != hex)
            return fail(err, "hash mismatch: " + name);
        if (pin_official) {
            bool known = false;
            for (size_t i = 0; i < 7; ++i)
                if (name == kOfficial[i] && locked == kOfficialSha[i]) known = true;
            if (!known) return fail(err, "unverified copy: SHA-256 mismatch: " + name);
        }
    }

    std::string content_id;
    if (!as_string(field(kir, "content_id"), content_id) || content_id != sha256_bytes(canonical_sha_map(actual)))
        return fail(err, "hash mismatch: model.kir content_id");

    std::string plan_rev, kernel, lock_sha, mode;
    long long sm = 0, rank = -1, tp = 0;
    if (!as_string(field(plan, "revision"), plan_rev) || plan_rev != kRev)
        return fail(err, "wrong revision");
    if (!as_int(field(plan, "sm"), sm) || sm != 120) return fail(err, "execution.kplan is not SM120");
    if (!as_int(field(plan, "rank"), rank) || rank != 0) return fail(err, "execution.kplan rank is not 0");
    if (!as_int(field(plan, "tp"), tp) || tp != 1) return fail(err, "execution.kplan tp is not 1");
    if (!as_string(field(plan, "kernel"), kernel) || kernel != kKernel)
        return fail(err, "execution.kplan kernel names are not the native BF16/MXFP4 path");
    if (kernel.find("mxfp8") != std::string::npos)
        return fail(err, "execution.kplan kernel names refuse MXFP8 rewrite");
    const Json* kernels = field(plan, "kernels");
    std::string experts, projections, gdp, output, restore;
    if (!kernels || kernels->type != Json::OBJ ||
        !as_string(field(*kernels, "experts"), experts) || experts != "basalt.mistral5.mxfp4" ||
        !as_string(field(*kernels, "projections"), projections) || projections != "basalt.mistral5.bf16" ||
        !as_string(field(*kernels, "gdp"), gdp) || gdp != "basalt.mistral5.bf16" ||
        !as_string(field(*kernels, "output"), output) || output != "basalt.mistral5.bf16" ||
        !as_string(field(*kernels, "restore"), restore) || restore != "official.qscale_weight")
        return fail(err, "execution.kplan kernel names are not the native BF16/MXFP4 path");
    if (!as_string(field(plan, "lock_sha256"), lock_sha) || lock_sha != sha256_bytes(lock_raw))
        return fail(err, "hash mismatch: model.lock");
    if (!as_string(field(plan, "mode"), mode) || (mode != "A" && mode != "B" && mode != "C"))
        return fail(err, "execution.kplan mode is invalid");
    std::string values;
    if (const Json* values_v = field(plan, "values"); values_v && (!as_string(values_v, values) || values != "native"))
        return fail(err, "execution.kplan values must stay native");
    LayoutMapping mapping;
    if (!select_layout_mapping(kir, plan, mapping, err)) return false;
    if (!require_tensor_formats(kir, plan, mapping, err)) return false;
    PlanDefaults defaults;
    if (!read_kplan_defaults(plan, defaults, err)) return false;
    for (size_t i = 0; i < 7; ++i) {
        FileIdentity current;
        if (!file_identity(model_dir / kOfficial[i], current, err)) return false;
        if (!same_identity(current, identities[i])) return fail(err, "source changed during hash");
    }
    if (!reused) {
        std::string receipt_err;
        if (!write_hash_receipt(plan_dir, model_dir, actual, identities, receipt_err) &&
            receipt_err != "cannot write hash receipt" &&
            receipt_err != "cannot publish hash receipt")
            return fail(err, receipt_err);
    }
    std::vector<FileIdentity> remembered(identities, identities + 7);
    std::vector<FileIdentity> plan_identities;
    std::string plan_ident_err;
    collect_plan_identities(plan_dir, plan_identities, plan_ident_err);
    remember_process_verify(model_dir, cache_dir, pin_official, remembered, actual, plan_identities);
    char verify_buf[96];
    std::snprintf(verify_buf, sizeof(verify_buf), "verify %.3f ms", elapsed_ms(started));
    log_plan_phase(verify_buf);
    return true;
}

bool load_layout_mapping(const fs::path& model_dir, const fs::path& cache_dir,
                         LayoutMapping& mapping, std::string& err) {
    err.clear();
    const fs::path cache = cache_dir.empty() ? default_plan_cache() : cache_dir;
    const fs::path plan_dir = find_plan_dir(model_dir, cache, err);
    if (plan_dir.empty()) return false;
    std::string kir_raw, plan_raw;
    if (!read_file(plan_dir / "model.kir", kir_raw, err)) return false;
    if (!read_file(plan_dir / "execution.kplan", plan_raw, err)) return false;
    Json kir, plan;
    if (!parse_json(kir_raw, kir, err)) return fail(err, "model.kir: " + err);
    if (!parse_json(plan_raw, plan, err)) return fail(err, "execution.kplan: " + err);
    if (!select_layout_mapping(kir, plan, mapping, err)) return false;
    std::string recipe;
    if (as_string(field(kir, "recipe"), recipe) && recipe == "muse-glimmer-nvfp4") {
        if (!require_muse_tensor_formats(kir, plan, err)) return false;
    } else if (!require_tensor_formats(kir, plan, mapping, err)) {
        return false;
    }
    PlanDefaults defaults;
    return read_kplan_defaults(plan, defaults, err);
}

bool load_kir_tensors(const fs::path& model_dir, const fs::path& cache_dir,
                      std::map<std::string, KirTensor>& tensors, std::string& err) {
    err.clear();
    tensors.clear();
    const fs::path cache = cache_dir.empty() ? default_plan_cache() : cache_dir;
    const fs::path plan_dir = find_plan_dir(model_dir, cache, err);
    if (plan_dir.empty()) return false;
    std::string kir_raw;
    if (!read_file(plan_dir / "model.kir", kir_raw, err)) return false;
    Json kir;
    if (!parse_json(kir_raw, kir, err)) return fail(err, "model.kir: " + err);
    std::string recipe;
    const bool muse = as_string(field(kir, "recipe"), recipe) && recipe == "muse-glimmer-nvfp4";
    const Json* rows = field(kir, "tensors");
    if (!rows || rows->type != Json::OBJ || rows->o.empty())
        return fail(err, "model.kir missing per-tensor records");
    for (const auto& [name, row] : rows->o) {
        if (row.type != Json::OBJ)
            return fail(err, "KIR tensor " + name + " is not an object");
        KirTensor rec;
        if (!as_string(field(row, "shard"), rec.shard) || rec.shard.empty())
            return fail(err, "KIR tensor " + name + " is missing a shard");
        if (rec.shard.find('/') != std::string::npos || rec.shard.find('\\') != std::string::npos)
            return fail(err, "KIR tensor " + name + " shard is not a file name");
        if (!as_string(field(row, "dtype"), rec.dtype) || rec.dtype.empty())
            return fail(err, "KIR tensor " + name + " is missing a dtype");
        const Json* shape = field(row, "shape");
        if (!shape || shape->type != Json::ARR)
            return fail(err, "KIR tensor " + name + " is missing a shape");
        for (const Json& dim : shape->a) {
            std::uint64_t value = 0;
            if (!as_u64(&dim, value) || value == 0)
                return fail(err, "KIR tensor " + name + " has an invalid shape");
            rec.shape.push_back(value);
        }
        if (!as_u64(field(row, "offset"), rec.offset))
            return fail(err, "KIR tensor " + name + " is missing an offset");
        if (!as_u64(field(row, "size"), rec.size) || rec.size == 0)
            return fail(err, "KIR tensor " + name + " is missing a size");
        as_string(field(row, "encoding"), rec.encoding);
        as_string(field(row, "format"), rec.format);
        as_string(field(row, "layout_path"), rec.layout_path);
        as_string(field(row, "source"), rec.source);
        if (muse && rec.source.empty()) rec.source = "target";
        if (muse && rec.source != "target" && rec.source != "assistant")
            return fail(err, "KIR tensor " + name + " source role is not target|assistant");
        const std::string& fmt = !rec.format.empty() ? rec.format : rec.encoding;
        if (fmt.empty() || !(muse ? muse_implemented_format(fmt) : implemented_format(fmt)))
            return fail(err, "unknown format on KIR tensor " + name);
        if (!rec.encoding.empty() && rec.encoding != fmt)
            return fail(err, "KIR tensor " + name + " encoding does not match format");
        if (rec.layout_path.empty())
            return fail(err, "KIR tensor " + name + " is missing a layout path");
        tensors.emplace(name, std::move(rec));
    }
    return true;
}

bool load_kplan_defaults(const fs::path& model_dir, const fs::path& cache_dir,
                         PlanDefaults& defaults, std::string& err) {
    err.clear();
    const fs::path cache = cache_dir.empty() ? default_plan_cache() : cache_dir;
    const fs::path plan_dir = find_plan_dir(model_dir, cache, err);
    if (plan_dir.empty()) return false;
    std::string plan_raw;
    if (!read_file(plan_dir / "execution.kplan", plan_raw, err)) return false;
    Json plan;
    if (!parse_json(plan_raw, plan, err)) return fail(err, "execution.kplan: " + err);
    return read_kplan_defaults(plan, defaults, err);
}

bool select_kplan_kernel(const PlanDefaults& defaults, SelectedKernel& selected, std::string& err) {
    err.clear();
    selected = SelectedKernel{};
    if (defaults.rewrite != "none")
        return fail(err, "execution.kplan defaults refuse MXFP8 rewrite");
    if (defaults.kernel == kNanoExl3Kernel || defaults.kernel == kNanoExl3KernelUniform) {
        const auto experts = defaults.kernels.find("experts");
        const auto projections = defaults.kernels.find("projections");
        const auto gdp = defaults.kernels.find("gdp");
        const auto output = defaults.kernels.find("output");
        const auto restore = defaults.kernels.find("restore");
        if (experts == defaults.kernels.end() || experts->second != "basalt.mistral5.exl3" ||
            projections == defaults.kernels.end() || projections->second != "basalt.mistral5.exl3" ||
            gdp == defaults.kernels.end() || gdp->second != "basalt.mistral5.exl3" ||
            output == defaults.kernels.end() || output->second != "basalt.mistral5.exl3" ||
            restore == defaults.kernels.end() || restore->second != "none")
            return fail(err, "unimplemented kernel default: " + defaults.kernel);
        selected.family = "mistral5";
        selected.kernel = defaults.kernel;
        selected.kernels = defaults.kernels;
        return true;
    }
    if (defaults.kernel == kKernel) {
        const auto experts = defaults.kernels.find("experts");
        const auto projections = defaults.kernels.find("projections");
        const auto gdp = defaults.kernels.find("gdp");
        const auto output = defaults.kernels.find("output");
        const auto restore = defaults.kernels.find("restore");
        if (experts == defaults.kernels.end() || experts->second != "basalt.mistral5.mxfp4" ||
            projections == defaults.kernels.end() || projections->second != "basalt.mistral5.bf16" ||
            gdp == defaults.kernels.end() || gdp->second != "basalt.mistral5.bf16" ||
            output == defaults.kernels.end() || output->second != "basalt.mistral5.bf16" ||
            restore == defaults.kernels.end() || restore->second != "official.qscale_weight")
            return fail(err, "unimplemented kernel default: " + defaults.kernel);
        selected.family = "mistral5";
        selected.kernel = defaults.kernel;
        selected.kernels = defaults.kernels;
        return true;
    }
    if (defaults.kernel == kMuseKernel) {
        const auto mlp = defaults.kernels.find("mlp");
        const auto attention = defaults.kernels.find("attention");
        const auto embed = defaults.kernels.find("embed");
        const auto output = defaults.kernels.find("output");
        const auto vision_mxfp8 = defaults.kernels.find("vision_mxfp8");
        const auto vision_w4a16 = defaults.kernels.find("vision_w4a16");
        const auto rewrite = defaults.kernels.find("rewrite");
        if (mlp == defaults.kernels.end() || mlp->second != "basalt.museglimmer.nvfp4" ||
            attention == defaults.kernels.end() ||
            attention->second != "basalt.museglimmer.w4a16-nvfp4" ||
            embed == defaults.kernels.end() || embed->second != "basalt.museglimmer.w4a16-nvfp4" ||
            output == defaults.kernels.end() || output->second != "basalt.museglimmer.w4a16-nvfp4" ||
            vision_mxfp8 == defaults.kernels.end() || vision_mxfp8->second != "basalt.museglimmer.mxfp8" ||
            vision_w4a16 == defaults.kernels.end() ||
            vision_w4a16->second != "basalt.museglimmer.w4a16-nvfp4" ||
            rewrite == defaults.kernels.end() || rewrite->second != "none")
            return fail(err, "unimplemented kernel default: " + defaults.kernel);
        selected.family = "museglimmer";
        selected.kernel = defaults.kernel;
        selected.kernels = defaults.kernels;
        return true;
    }
    return fail(err, "unimplemented kernel default: " + defaults.kernel);
}

bool follow_kir_load_order(const fs::path& model_dir, const LayoutMapping& mapping,
                           const std::map<std::string, KirTensor>& tensors,
                           std::vector<std::string>& visited, std::string& err) {
    err.clear();
    visited.clear();
    if (mapping.load_order.empty())
        return fail(err, "layout identity mismatch: missing load_order");
    const bool muse = mapping.name == "official-muse-nvfp4-mixed";
    TensorLookup by_name;
    by_name.reserve(tensors.size());
    for (const auto& [name, rec] : tensors) by_name.emplace(name, &rec);
    const LoadOrderIndex order(mapping.load_order);
    visited.reserve(mapping.load_order.size());
    for (const std::string& name : mapping.load_order) {
        if (order.position(name) != static_cast<int>(visited.size()))
            return fail(err, "layout identity mismatch: load_order repeats " + name);
        const auto it = by_name.find(name);
        if (it == by_name.end())
            return fail(err, "layout identity mismatch: load_order names missing tensor " + name);
        const KirTensor& rec = *it->second;
        const std::string& fmt = !rec.format.empty() ? rec.format : rec.encoding;
        if (fmt.empty() || !(muse ? muse_implemented_format(fmt) : implemented_format(fmt)))
            return fail(err, "unknown format on KIR tensor " + name);
        const std::string expect = muse ? muse_layout_path_for(fmt)
                                        : layout_path_for(fmt, mapping.nibble_pairing);
        if (expect.empty() || rec.layout_path != expect)
            return fail(err, "layout identity mismatch: tensor " + name +
                        " layout path does not match format " + fmt);
        visited.push_back(name);
    }
    if (visited.size() != tensors.size())
        return fail(err, "layout identity mismatch: load_order does not name every KIR tensor");
    for (const auto& sources : mapping.concat_sources) {
        bool present = false;
        for (const std::string& src : sources)
            if (by_name.count(src)) present = true;
        if (!present) continue;
        int last = -1;
        for (const std::string& src : sources) {
            const int at = order.position(src);
            if (at < 0)
                return fail(err, "layout identity mismatch: load_order missing concat source " + src);
            if (at < last)
                return fail(err, "layout identity mismatch: load_order concat order");
            last = at;
        }
    }
    if (!mapping.expert_roles.empty()) {
        std::map<std::string, int> role_at;
        for (size_t i = 0; i < mapping.expert_roles.size(); ++i)
            role_at[mapping.expert_roles[i]] = (int)i;
        std::unordered_map<std::string, int> last_role;
        for (const std::string& name : visited) {
            const auto experts = name.find(".experts.");
            if (experts == std::string::npos) continue;
            std::string role;
            if (name.size() > 10 && name.compare(name.size() - 10, 10, ".w1.weight") == 0) role = "w1";
            else if (name.size() > 10 && name.compare(name.size() - 10, 10, ".w2.weight") == 0) role = "w2";
            else continue;
            const auto role_it = role_at.find(role);
            if (role_it == role_at.end())
                return fail(err, "layout identity mismatch: expert blob roles");
            const std::string key = name.substr(0, name.size() - 10);
            const int prev = last_role.count(key) ? last_role[key] : -1;
            if (role_it->second < prev)
                return fail(err, "layout identity mismatch: load_order expert role order");
            last_role[key] = role_it->second;
        }
    }
    Json params;
    std::vector<std::string> expect;
    if (!muse && parse_params_json(model_dir, params) &&
        measure_nano_load_order(params, by_name, mapping.source_order, expect)) {
        if (visited != expect)
            return fail(err, "layout identity mismatch: load_order does not match the measured assembly order");
    } else if (visited != mapping.source_order) {
        return fail(err, "layout identity mismatch: load_order does not match source_order");
    }
    return true;
}

bool unpinned_weights_env() {
    const char* value = std::getenv("KESTREL_UNPINNED_WEIGHTS");
    return value && *value && std::string(value) != "0";
}

bool lock_sha_matches(const Json& lock, const char* const* names, const char* const* hashes, size_t n) {
    const Json* sha = field(lock, "sha256");
    if (!sha || sha->type != Json::OBJ || sha->o.size() != n) return false;
    for (size_t i = 0; i < n; ++i) {
        std::string locked;
        if (!as_string(field(*sha, names[i]), locked) || locked != hashes[i]) return false;
    }
    return true;
}

bool directory_holds_official_lock(const fs::path& directory, bool muse) {
    std::error_code ec;
    if (directory.empty() || !fs::is_regular_file(directory / "model.lock", ec)) return false;
    std::string raw, err;
    if (!read_file(directory / "model.lock", raw, err)) return false;
    Json lock;
    if (!parse_json(raw, lock, err) || lock.type != Json::OBJ) return false;
    if (muse) return lock_sha_matches(lock, kMuseOfficial, kMuseOfficialSha, 11);
    return lock_sha_matches(lock, kOfficial, kOfficialSha, 7);
}

bool directory_holds_pinned_exl3_lock(const fs::path& directory) {
    std::error_code ec;
    if (directory.empty() || !fs::is_regular_file(directory / "model.lock", ec)) return false;
    std::string raw, err;
    if (!read_file(directory / "model.lock", raw, err)) return false;
    Json lock;
    if (!parse_json(raw, lock, err) || lock.type != Json::OBJ) return false;
    std::string format;
    if (!as_string(field(lock, "format"), format) || format != "exl3") return false;
    const Json* unpinned = field(lock, "unpinned");
    return !(unpinned && unpinned->type == Json::BOOL && unpinned->b);
}

bool refuse_unpinned_official_cache(const fs::path& model_dir, const fs::path& cache_dir,
                                    std::string& err) {
    err.clear();
    const bool muse = is_muse_nvfp4_dir(model_dir);
    const bool exl3 = !muse && is_nano_exl3_dir(model_dir);
    const bool cache_hit = !cache_dir.empty() && (exl3 ? directory_holds_pinned_exl3_lock(cache_dir)
                                                       : directory_holds_official_lock(cache_dir, muse));
    const bool model_hit = exl3 ? directory_holds_pinned_exl3_lock(model_dir)
                                : directory_holds_official_lock(model_dir, muse);
    if (cache_hit || model_hit)
        return fail(err, "refusing --unpinned-weights on an official weights cache");
    return true;
}

bool load_kir_content_id(const fs::path& model_dir, const fs::path& cache_dir,
                         std::string& content_id, std::string& err) {
    err.clear();
    content_id.clear();
    const fs::path cache = cache_dir.empty() ? default_plan_cache() : cache_dir;
    const fs::path plan_dir = find_plan_dir(model_dir, cache, err);
    if (plan_dir.empty()) return false;
    std::string kir_raw;
    if (!read_file(plan_dir / "model.kir", kir_raw, err)) return false;
    Json kir;
    if (!parse_json(kir_raw, kir, err)) return fail(err, "model.kir: " + err);
    if (!as_string(field(kir, "content_id"), content_id) || content_id.size() != 64)
        return fail(err, "model.kir content_id is not a SHA-256");
    return true;
}

bool native_dense_index_matches(const std::string& index_text, const std::string& content_id,
                                std::uint64_t file_size, std::uint64_t expect_size) {
    if (content_id.size() != 64 || file_size != expect_size || expect_size == 0) return false;
    std::istringstream in(index_text);
    std::string tag, recorded;
    if (!(in >> tag >> recorded) || tag != "identity" || recorded != content_id) return false;
    return true;
}

}  // namespace kestrel
