#include "image_png.hpp"
#include "image_layout.hpp"

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <new>
#include <stdexcept>
#include <string_view>
#include <zlib.h>

namespace kestrel {
namespace {
[[noreturn]] void invalid() { throw std::invalid_argument("invalid or unsupported PNG"); }

std::uint32_t big_endian(PngBytes b) {
    return (std::uint32_t(b[0]) << 24) | (std::uint32_t(b[1]) << 16) |
           (std::uint32_t(b[2]) << 8) | b[3];
}

void charge(std::size_t& remaining, std::uint64_t amount) {
    if (amount > remaining) throw std::length_error("PNG batch budget exceeded");
    remaining -= amount;
}

struct Header {
    int width, height, channels;
    PngBytes idats;  // Contiguous, already checked chunks, including their framing.
};

Header inspect(PngBytes file, PngLimits& limits) {
    constexpr std::uint8_t signature[]{137, 80, 78, 71, 13, 10, 26, 10};
    charge(limits.encoded_bytes, file.size());
    if (file.size() < 8 || !std::equal(signature, signature + 8, file.begin())) invalid();
    auto tail = file.subspan(8);
    Header h{};
    bool key = false, exif = false, closed = false;
    while (tail.size() >= 12) {
        const std::size_t n = big_endian(tail);
        if (n > 0x7fffffff || n > tail.size() - 12) invalid();
        const std::string_view type(reinterpret_cast<const char*>(tail.data() + 4), 4);
        const auto data = tail.subspan(8, n);
        if (crc32(0, tail.data() + 4, n + 4) != big_endian(tail.subspan(8 + n))) invalid();
        if (!h.width) {
            if (type != "IHDR" || n != 13 || data[8] != 8 ||
                (data[9] != 2 && data[9] != 6) || data[10] || data[11] || data[12]) invalid();
            const auto w = big_endian(data), height = big_endian(data.subspan(4));
            if (!w || !height || w > 0x7fffffff || height > 0x7fffffff) invalid();
            h.width = static_cast<int>(w);
            h.height = static_cast<int>(height);
            h.channels = data[9] == 2 ? 3 : 4;
            charge(limits.decoded_bytes, std::uint64_t(w) * height * h.channels);
            const auto layout = nano_image_layout(h.width, h.height);
            charge(limits.chw_bytes, 3 * layout.width * layout.height * sizeof(float));
        } else if (type == "IDAT") {
            if (closed) invalid();
            if (h.idats.empty()) h.idats = tail.first(n + 12);
            else h.idats = PngBytes(h.idats.data(), h.idats.size() + n + 12);
        } else if (type == "IEND") {
            if (n || tail.size() != 12 || h.idats.empty()) invalid();
            return h;
        } else {
            if (!h.idats.empty()) closed = true;
            // Match the pinned RGB path: no key expansion or orientation transform.
            if (type == "tRNS") {
                if (key || closed || h.channels != 3 || n != 6 || data[0] || data[2] || data[4])
                    invalid();
                key = true;
            } else if (type == "eXIf") {
                if (exif || !n) invalid();
                exif = true;
            } else {
                // Skip opaque ancillary data only. Never read compressed metadata.
                for (char c : type)
                    if (!(('A' <= c && c <= 'Z') || ('a' <= c && c <= 'z'))) invalid();
                if (type[0] < 'a' || type[2] > 'Z' || type == "acTL" ||
                    type == "fcTL" || type == "fdAT") invalid();
            }
        }
        tail = tail.subspan(n + 12);
    }
    invalid();
}

class Stream {
    z_stream z{};
    PngBytes chunks;
    bool ended = false;

    void feed() {
        while (!z.avail_in && !chunks.empty()) {
            z.avail_in = big_endian(chunks);
            z.next_in = const_cast<Bytef*>(chunks.data() + 8);
            chunks = chunks.subspan(std::size_t(z.avail_in) + 12);
        }
    }

public:
    explicit Stream(PngBytes input) : chunks(input) {
        const int status = inflateInit(&z);
        if (status == Z_MEM_ERROR) throw std::bad_alloc();
        if (status != Z_OK) throw std::runtime_error("cannot initialize PNG inflate");
    }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    ~Stream() { inflateEnd(&z); }

    // At the end, give inflate one byte of room to detect excess output even
    // when the trailer arrives separately from the last complete scanline.
    void read(std::span<std::uint8_t> out, bool trailer = false) {
        while (!out.empty() && !ended) {
            feed();
            const auto n = std::min<std::size_t>(out.size(), std::numeric_limits<uInt>::max());
            z.next_out = out.data();
            z.avail_out = static_cast<uInt>(n);
            const int status = inflate(&z, Z_NO_FLUSH);
            if (status == Z_MEM_ERROR) throw std::bad_alloc();
            if (status != Z_OK && status != Z_STREAM_END) invalid();
            ended = status == Z_STREAM_END;
            out = out.subspan(n - z.avail_out);
        }
        if (trailer) {
            feed();
            if (!ended || out.empty() || z.avail_in) invalid();
        } else if (!out.empty()) invalid();
    }
};

int paeth(int a, int b, int c) {
    const int p = a + b - c;
    const int da = std::abs(p - a), db = std::abs(p - b), dc = std::abs(p - c);
    if (da <= db && da <= dc) return a;
    return db <= dc ? b : c;
}

PngImage decode(const Header& h) {
    Stream stream(h.idats);
    const auto stride = std::size_t(h.width) * h.channels;
    PngImage result{h.width, h.height, h.channels, {}};
    result.pixels.resize(stride * h.height);
    std::uint8_t tag[1];
    std::span<std::uint8_t> previous;
    for (int y = 0; y < h.height; ++y) {
        stream.read(tag);
        if (tag[0] > 4) invalid();
        auto row = std::span(result.pixels).subspan(y * stride, stride);
        stream.read(row);
        for (std::size_t x = 0; tag[0] && x < stride; ++x) {
            const bool left = x >= std::size_t(h.channels);
            const int a = left ? row[x - h.channels] : 0;
            const int b = y ? previous[x] : 0;
            const int c = y && left ? previous[x - h.channels] : 0;
            const int delta = tag[0] == 1 ? a : tag[0] == 2 ? b :
                              tag[0] == 3 ? (a + b) / 2 : paeth(a, b, c);
            row[x] = static_cast<std::uint8_t>(row[x] + delta);
        }
        previous = row;
    }
    stream.read(tag, true);
    return result;
}
} // namespace

std::vector<PngImage> decode_png_batch(std::span<const PngBytes> files, PngLimits limits) {
    if (files.empty()) throw std::invalid_argument("missing PNG");
    charge(limits.images, files.size());
    std::vector<Header> headers;
    for (auto file : files) headers.push_back(inspect(file, limits));
    std::vector<PngImage> images;
    for (const auto& h : headers) images.push_back(decode(h));
    return images;
}
} // namespace kestrel
