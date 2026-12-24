// The first layers of a GGUF as a file of their own, as they are or with the weights unpacked to 16 or 32 bits.
// Two engines that disagree on a whole model can be compared on its first layers, and with weights that need no decoding.
#pragma once
#include "gguf.hpp"

#include <algorithm>
#include <fstream>

namespace any {

inline uint16_t to_half(float f) {   // to the nearest, ties to even
    uint32_t b;
    std::memcpy(&b, &f, 4);
    const uint32_t sign = b >> 16 & 0x8000, e = b >> 23 & 255, m = b & 0x7fffff;
    if (e == 255) return uint16_t(sign | 0x7c00 | (m ? 0x200 : 0));
    const int h = int(e) - 112;
    if (h >= 31) return uint16_t(sign | 0x7c00);
    uint32_t v = h > 0 ? uint32_t(h) << 10 | m >> 13 : 0, rest = m & 0x1fff, middle = 0x1000;
    if (h <= 0) {
        if (h < -10) return uint16_t(sign);
        const uint32_t full = m | 0x800000, shift = uint32_t(14 - h);
        v = full >> shift; rest = full & ((1u << shift) - 1); middle = 1u << (shift - 1);
    }
    if (rest > middle || (rest == middle && (v & 1))) ++v;
    return uint16_t(sign | v);
}

// layers 0: all of them. unpack: "", "f16" or "f32".
inline void cut(const std::string& from, const std::string& to, uint32_t layers, const std::string& unpack) {
    need(unpack.empty() || unpack == "f16" || unpack == "f32", "weights unpack to f16 or f32");
    const File in(from);
    const std::string arch = in.word("general.architecture");
    const auto had = uint32_t(in.number(arch + ".block_count", 0));
    need(had, "the file does not say how many layers it has");
    if (!layers) layers = had;
    need(layers <= had, "the model has fewer layers than that");

    const uint8_t* p = in.start() + 8;
    std::string head(reinterpret_cast<const char*>(in.start()), 8);
    const auto bytes = [&](const void* v, size_t n) { head.append(static_cast<const char*>(v), n); };
    const auto number = [&](auto v) { bytes(&v, sizeof v); };
    const auto size_of = [](uint32_t type) -> size_t { return type == 0 || type == 1 || type == 7 ? 1 : type == 2 || type == 3 ? 2 : type >= 10 ? 8 : 4; };
    const auto tensors = at<uint64_t>(p), values = at<uint64_t>(p + 8);
    p += 16;
    // Qwen4's word table goes with the layer that reads it, and stays as packed as it is: unpacked it would be several times as big.
    const std::string words = "per_layer_token_embd.weight";
    const auto read_by = uint32_t(in.number(arch + ".ple.layers", 0));
    const auto holds = [&](const std::string& name) {
        if (name == words) return layers > read_by;
        return name.compare(0, 4, "blk.") || uint32_t(std::stoul(name.substr(4))) < layers;
    };
    uint64_t kept = 0;
    for (const auto& [name, t] : in.tensors) kept += holds(name);
    number(kept); number(values);
    // File has read this header once already, so its lengths are good.
    for (uint64_t i = 0; i < values; ++i) {
        const uint8_t* start = p;
        const auto n = at<uint64_t>(p);
        const std::string key(reinterpret_cast<const char*>(p + 8), size_t(n));
        p += 8 + n;
        const auto type = at<uint32_t>(p);
        p += 4;
        const uint8_t* value = p;
        if (type == 8) p += 8 + at<uint64_t>(p);
        else if (type == 9) {
            const auto inner = at<uint32_t>(p);
            const auto count = at<uint64_t>(p + 4);
            p += 12;
            if (inner == 8) for (uint64_t k = 0; k < count; ++k) p += 8 + at<uint64_t>(p);
            else {
                const uint8_t* items = p;
                p += count * size_of(inner);
                // One value a layer. The word tables' lists are not: their lengths could only match by chance.
                if (count == had && layers < had && !key.compare(0, arch.size() + 1, arch + ".") && key.compare(arch.size() + 1, 4, "ple.")) {
                    bytes(start, size_t(value - start));
                    number(inner); number(uint64_t(layers));
                    bytes(items, layers * size_of(inner));
                    continue;
                }
            }
        } else p += size_of(type);
        // Drafting layers sit at the end, so a cut model has none.
        const bool counts = key == arch + ".block_count", drafts = key == arch + ".nextn_predict_layers", dense = key == arch + ".leading_dense_block_count";
        if (layers < had && type == 4 && (counts || drafts || dense)) {
            bytes(start, size_t(value - start));
            number(counts ? layers : drafts ? 0u : (std::min)(layers, at<uint32_t>(value)));
        } else bytes(start, size_t(p - start));
    }
    const uint64_t align = uint64_t(in.number("general.alignment", 32));
    struct Item { const Tensor* t; bool open; };
    std::vector<Item> items;
    uint64_t offset = 0;
    const uint32_t wide = unpack == "f16" ? 2 : 4;
    for (uint64_t i = 0; i < tensors; ++i) {
        const auto n = at<uint64_t>(p);
        const std::string name(reinterpret_cast<const char*>(p + 8), size_t(n));
        const auto dims = at<uint32_t>(p + 8 + n);
        const uint8_t* start = p;
        p += 8 + n + 4 + 8 * dims + 12;
        if (!holds(name)) continue;
        const Tensor* t = in.find(name);
        const bool open = !unpack.empty() && name != words && t->shape.size() > 1 && t->format->id != Q::F32 && !(wide == 2 && t->format->id == Q::F16);
        bytes(start, size_t(8 + n + 4 + 8 * dims));
        number(open ? uint32_t(wide == 2 ? 1 : 0) : uint32_t(t->ggml));
        number(offset);
        const uint64_t size = (open ? t->row() * wide : t->row_bytes()) * t->rows();
        offset += (size + align - 1) / align * align;
        items.push_back({t, open});
    }
    head.resize((head.size() + align - 1) / align * align, '\0');

    std::ofstream out(to, std::ios::binary);
    out.write(head.data(), std::streamsize(head.size()));
    std::vector<float> full;
    std::vector<uint16_t> halves;
    for (const auto& [t, open] : items) {
        const uint64_t line = t->row_bytes(), block = (std::max)(uint64_t(1), (uint64_t(16) << 20) / line);
        uint64_t written = 0;
        for (uint64_t r = 0; r < t->rows(); r += block) {
            const uint64_t n = (std::min)(block, t->rows() - r);
            const void* data = t->data + r * line;
            uint64_t size = n * line;
            if (open) {
                full.resize(size_t(n * t->row()));
                for (uint64_t k = 0; k < n; ++k) decode_row(t->format->id, t->data + (r + k) * line, full.data() + k * t->row(), t->row());
                data = full.data();
                size = full.size() * 4;
                if (wide == 2) {
                    halves.resize(full.size());
                    std::transform(full.begin(), full.end(), halves.begin(), to_half);
                    data = halves.data();
                    size = halves.size() * 2;
                }
            }
            out.write(static_cast<const char*>(data), std::streamsize(size));
            written += size;
        }
        const std::string zeros(size_t((align - written % align) % align), '\0');
        out.write(zeros.data(), std::streamsize(zeros.size()));
    }
    out.close();
    need(bool(out), "the new file could not be written, is the drive full?");
}

}  // namespace any
