#include "plan.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string_view>
#include <vector>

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

constexpr const char* kOfficialSha[] = {
    "f7a6ffbcbe96242076b318ede8d13e9e38564722a32408d8518a8120ba25ba3e",
    "6b7d762f3d42c0814af95b8072eeb80cf6fdf84bce5a11872cc76d8d7b5f156e",
    "c223213ae9037270e62d21d140c9df7dea0811c7f7cd5586b2cb1eeb59e3e1c5",
    "259048d286b6ba23b26c9664336be73976a7d9f296ac975420152c9a26b5bf54",
    "9e0350894488e0523c593261ce9a952fb89ef2c8b086ad75cba7943c848bd36c",
    "71eac6d54e6636845b090254b840e7950992e0be5ff4a0fe0ef5e8fa03b4a297",
    "27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c",
};

constexpr const char* kPlanFiles[] = {"model.lock", "model.kir", "execution.kplan"};

bool fail(std::string& err, const std::string& message) {
    err = message;
    return false;
}

// Compact SHA-256. Product startup hashes the seven official files before GPU config.
struct Sha256 {
    uint64_t bitlen = 0;
    uint32_t state[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                         0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    uint8_t buf[64]{};
    size_t fill = 0;

    static uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

    void compress(const uint8_t block[64]) {
        static constexpr uint32_t K[64] = {
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
            0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
            0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
            0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
            0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
            0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
            0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t)block[i * 4] << 24 | (uint32_t)block[i * 4 + 1] << 16 |
                   (uint32_t)block[i * 4 + 2] << 8 | (uint32_t)block[i * 4 + 3];
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + S1 + ch + K[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            h = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
        }
        state[0] += a;
        state[1] += b;
        state[2] += c;
        state[3] += d;
        state[4] += e;
        state[5] += f;
        state[6] += g;
        state[7] += h;
    }

    void update(const uint8_t* data, size_t n) {
        bitlen += (uint64_t)n * 8;
        while (n) {
            const size_t take = std::min(n, 64 - fill);
            std::memcpy(buf + fill, data, take);
            fill += take;
            data += take;
            n -= take;
            if (fill == 64) {
                compress(buf);
                fill = 0;
            }
        }
    }

    std::string hex() {
        uint8_t block[64];
        std::memcpy(block, buf, fill);
        block[fill++] = 0x80;
        if (fill > 56) {
            while (fill < 64) block[fill++] = 0;
            compress(block);
            fill = 0;
        }
        while (fill < 56) block[fill++] = 0;
        for (int i = 7; i >= 0; --i) block[fill++] = (uint8_t)(bitlen >> (i * 8));
        compress(block);
        static constexpr char digits[] = "0123456789abcdef";
        std::string out(64, '0');
        for (int i = 0; i < 8; ++i) {
            for (int b = 0; b < 4; ++b) {
                const uint8_t v = (uint8_t)(state[i] >> (24 - b * 8));
                out[i * 8 + b * 2] = digits[v >> 4];
                out[i * 8 + b * 2 + 1] = digits[v & 15];
            }
        }
        return out;
    }
};

std::string sha256_bytes(std::string_view data) {
    Sha256 h;
    h.update(reinterpret_cast<const uint8_t*>(data.data()), data.size());
    return h.hex();
}

bool sha256_file(const fs::path& path, std::string& hex, std::string& err) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return fail(err, "cannot read " + path.string());
    Sha256 h;
    std::vector<char> buf(8 << 20);
    while (in) {
        in.read(buf.data(), (std::streamsize)buf.size());
        const auto n = in.gcount();
        if (n > 0) h.update(reinterpret_cast<const uint8_t*>(buf.data()), (size_t)n);
    }
    if (!in.eof()) return fail(err, "cannot read " + path.string());
    hex = h.hex();
    return true;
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
            if (p < end && *p == '.') {
                err = "JSON floats are not used in the execution plan";
                return false;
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
                    const std::string& python_bin, std::string& err) {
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

bool select_layout_mapping(const Json& kir, const Json& plan, LayoutMapping& mapping, std::string& err) {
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
    if (!as_string(field(*raw, "kernel"), kernel) || kernel != kKernel)
        return fail(err, "execution.kplan kernel default is not the native BF16/MXFP4 path");
    if (kernel.find("mxfp8") != std::string::npos)
        return fail(err, "execution.kplan defaults refuse MXFP8 rewrite");
    const Json* kernels = field(*raw, "kernels");
    std::string experts, projections, restore;
    if (!kernels || kernels->type != Json::OBJ ||
        !as_string(field(*kernels, "experts"), experts) || experts != "basalt.mistral5.mxfp4" ||
        !as_string(field(*kernels, "projections"), projections) || projections != "basalt.mistral5.bf16" ||
        !as_string(field(*kernels, "restore"), restore) || restore != "official.qscale_weight")
        return fail(err, "execution.kplan kernel defaults are not the native mixed path");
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

bool ensure_startup_plan(const fs::path& model_dir, const fs::path& cache_dir, bool pin_official,
                         std::string& err, const std::string& python) {
    err.clear();
    if (!refuse_basalt(model_dir, err)) return false;
    std::error_code ec;
    if (!fs::is_directory(model_dir, ec)) return fail(err, "model directory missing");
    for (const char* name : kOfficial) {
        if (!fs::is_regular_file(model_dir / name, ec))
            return fail(err, std::string("missing official file: ") + name);
    }
    if (!refuse_basalt(model_dir, err)) return false;
    if (has_plan_files(model_dir) || (!cache_dir.empty() && has_plan_files(cache_dir)))
        return true;
    if (any_plan_file(model_dir, cache_dir)) return true;
    return run_first_load(model_dir, cache_dir, pin_official, python, err);
}

bool verify_startup_plan(const fs::path& model_dir, const fs::path& cache_dir, bool pin_official,
                         std::string& err) {
    err.clear();
    if (!refuse_basalt(model_dir, err)) return false;
    std::error_code ec;
    if (!fs::is_directory(model_dir, ec)) return fail(err, "model directory missing");
    for (const char* name : kOfficial) {
        if (!fs::is_regular_file(model_dir / name, ec))
            return fail(err, std::string("missing official file: ") + name);
    }
    if (!refuse_basalt(model_dir, err)) return false;

    const fs::path plan_dir = find_plan_dir(model_dir, cache_dir, err);
    if (plan_dir.empty()) return false;
    if (!refuse_basalt(plan_dir, err)) return false;

    std::map<std::string, std::string> actual;
    for (size_t i = 0; i < 7; ++i) {
        std::string hex;
        if (!sha256_file(model_dir / kOfficial[i], hex, err)) return false;
        actual[kOfficial[i]] = hex;
        if (pin_official && hex != kOfficialSha[i])
            return fail(err, std::string("unverified copy: SHA-256 mismatch: ") + kOfficial[i]);
    }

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
    if (!require_tensor_formats(kir, plan, mapping, err)) return false;
    PlanDefaults defaults;
    return read_kplan_defaults(plan, defaults, err);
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

}  // namespace kestrel
