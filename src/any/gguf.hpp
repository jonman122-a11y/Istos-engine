// Read a GGUF file, and turn its weights into layouts that any GPU can read four bytes at a time.
//
// Metadata stays data: model.hpp builds the network from it. Every weight format is decoded in groups of 32 values.
// decode_row() is the CPU reference for the shaders in weights.glsl and reads the file's own layout.
#pragma once
#define WIN32_LEAN_AND_MEAN
#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#include "grids.h"
#include "half.hpp"
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace any {

inline void need(bool ok, const std::string& what) { if (!ok) throw std::runtime_error(what); }

// ------------------------------------------------------------------------------------------------ formats
enum class Q { F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS,
               IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, Bad };
struct Format {
    Q id; int ggml; const char* name;
    uint32_t block, bytes;    // in the file: values and bytes of one block
    uint32_t unit, words;     // on the GPU: values and 32-bit words of one unit
};
inline const std::vector<Format>& formats() {
    static const std::vector<Format> all = {
        {Q::F32, 0, "F32", 1, 4, 32, 32},       {Q::F16, 1, "F16", 1, 2, 32, 16},      {Q::BF16, 30, "BF16", 1, 2, 32, 16},
        {Q::Q4_0, 2, "Q4_0", 32, 18, 64, 9},    {Q::Q4_1, 3, "Q4_1", 32, 20, 32, 5},   {Q::Q5_0, 6, "Q5_0", 32, 22, 64, 11},
        {Q::Q5_1, 7, "Q5_1", 32, 24, 32, 6},    {Q::Q8_0, 8, "Q8_0", 32, 34, 256, 68},  {Q::Q2_K, 10, "Q2_K", 256, 84, 256, 21},
        {Q::Q3_K, 11, "Q3_K", 256, 110, 256, 28}, {Q::Q4_K, 12, "Q4_K", 256, 144, 256, 36}, {Q::Q5_K, 13, "Q5_K", 256, 176, 256, 44},
        {Q::Q6_K, 14, "Q6_K", 256, 210, 256, 53}, {Q::IQ4_NL, 20, "IQ4_NL", 32, 18, 64, 9}, {Q::IQ4_XS, 23, "IQ4_XS", 256, 136, 256, 34},
        {Q::IQ1_S, 19, "IQ1_S", 256, 50, 256, 13}, {Q::IQ1_M, 29, "IQ1_M", 256, 56, 256, 14}, {Q::IQ2_XXS, 16, "IQ2_XXS", 256, 66, 256, 17},
        {Q::IQ2_XS, 17, "IQ2_XS", 256, 74, 256, 19}, {Q::IQ2_S, 22, "IQ2_S", 256, 82, 256, 21},
        {Q::IQ3_XXS, 18, "IQ3_XXS", 256, 98, 256, 25}, {Q::IQ3_S, 21, "IQ3_S", 256, 110, 256, 28},
    };
    return all;
}
inline const Format* format(int ggml) {
    for (const auto& f : formats()) if (f.ggml == ggml) return &f;
    return nullptr;
}

template <class T> T at(const uint8_t* p) { T v; std::memcpy(&v, p, sizeof v); return v; }
inline constexpr int8_t kNonlinear[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// The codebooks of IQ1 to IQ3 (grids.h). Value j of entry i.
inline constexpr uint32_t kGridIq1[] = {GRID_IQ1}, kGridIq2xxs[] = {GRID_IQ2_XXS}, kGridIq2xs[] = {GRID_IQ2_XS},
                          kGridIq2s[] = {GRID_IQ2_S}, kGridIq3xxs[] = {GRID_IQ3_XXS}, kGridIq3s[] = {GRID_IQ3_S};
static_assert(std::size(kGridIq1) == GRID_IQ1_WORDS && std::size(kGridIq2xxs) == GRID_IQ2_XXS_WORDS && std::size(kGridIq2xs) == GRID_IQ2_XS_WORDS);
static_assert(std::size(kGridIq2s) == GRID_IQ2_S_WORDS && std::size(kGridIq3xxs) == GRID_IQ3_XXS_WORDS && std::size(kGridIq3s) == GRID_IQ3_S_WORDS);
inline uint32_t entry(const uint32_t* grid, uint32_t i) { return grid[i >> 1] >> 16 * (i & 1) & 0xffff; }
inline int iq1(uint32_t i, uint32_t j) { return int(entry(kGridIq1, i) >> 2 * j & 3) - 1; }
inline int iq2(const uint32_t* grid, uint32_t i, uint32_t j) { const int c = entry(grid, i) >> 2 * j & 3; return 8 + 17 * c + (c >> 1); }
inline int iq3xxs(uint32_t i, uint32_t j) { const int c = entry(kGridIq3xxs, i) >> 3 * j & 7; return 4 + 8 * c + ((c + 1) >> 3) * 2; }
inline int iq3s(uint32_t i, uint32_t j) { return 2 * int(entry(kGridIq3s, i) >> 3 * j & 7) + 1; }
// All of them as weights.glsl reads them from a buffer, a byte a value: IQ1 moved up by 1, the others by 128.
inline std::vector<uint32_t> grid_bytes() {
    std::vector<uint32_t> all;
    const auto add = [&](size_t words, uint32_t per, const auto& value) {
        for (uint32_t i = 0; i < 2 * words; ++i) for (uint32_t j = 0; j < per; j += 4) {
            uint32_t four = 0;
            for (uint32_t k = 0; k < 4; ++k) four |= uint32_t(value(i, j + k)) << 8 * k;
            all.push_back(four);
        }
    };
    add(GRID_IQ1_WORDS, 8, [](uint32_t i, uint32_t j) { return iq1(i, j) + 1; });
    add(GRID_IQ2_XXS_WORDS, 8, [](uint32_t i, uint32_t j) { return iq2(kGridIq2xxs, i, j) + 128; });
    add(GRID_IQ2_XS_WORDS, 8, [](uint32_t i, uint32_t j) { return iq2(kGridIq2xs, i, j) + 128; });
    add(GRID_IQ2_S_WORDS, 8, [](uint32_t i, uint32_t j) { return iq2(kGridIq2s, i, j) + 128; });
    add(GRID_IQ3_XXS_WORDS, 4, [](uint32_t i, uint32_t j) { return iq3xxs(i, j) + 128; });
    add(GRID_IQ3_S_WORDS, 4, [](uint32_t i, uint32_t j) { return iq3s(i, j) + 128; });
    return all;
}
// Sign tables hold the seven bits of their index and a parity bit on top.
inline uint32_t even(uint32_t signs) { return signs | (uint32_t(std::popcount(signs)) & 1) << 7; }

template <Q q> void decode_blocks(const uint8_t* p, float* out, uint64_t n) {
    const auto low_high = [](const uint8_t* c, int j) { return j < 16 ? c[j] & 15 : c[j - 16] >> 4; };
    const Format* f = nullptr;
    for (const auto& each : formats()) if (each.id == q) f = &each;
    need(f, "unknown weight format");
    for (uint64_t i = 0; i < n; i += f->block, p += f->bytes, out += f->block) {
        for (uint32_t j = 0; j < f->block; ++j) {
            const uint32_t g = j >> 5, e = j & 31;
            float v = 0;
            // One case survives compilation.
            switch (q) {
            case Q::Q4_0: v = half(at<uint16_t>(p)) * float(low_high(p + 2, j) - 8); break;
            case Q::IQ4_NL: v = half(at<uint16_t>(p)) * float(kNonlinear[low_high(p + 2, j)]); break;
            case Q::Q4_1: v = half(at<uint16_t>(p)) * float(low_high(p + 4, j)) + half(at<uint16_t>(p + 2)); break;
            case Q::Q5_0: v = half(at<uint16_t>(p)) * float(int(low_high(p + 6, j) | (at<uint32_t>(p + 2) >> j & 1) << 4) - 16); break;
            case Q::Q5_1: v = half(at<uint16_t>(p)) * float(low_high(p + 8, j) | (at<uint32_t>(p + 4) >> j & 1) << 4) + half(at<uint16_t>(p + 2)); break;
            case Q::Q8_0: v = half(at<uint16_t>(p)) * float(int8_t(p[2 + j])); break;
            case Q::IQ4_XS: {
                const int s = (p[4 + (g >> 1)] >> (4 * (g & 1)) & 15) | (at<uint16_t>(p + 2) >> (2 * g) & 3) << 4;
                v = half(at<uint16_t>(p)) * float(s - 32) * float(kNonlinear[low_high(p + 8 + 16 * g, e)]);
                break;
            }
            case Q::Q4_K: case Q::Q5_K: {
                const uint8_t* s = p + 4;
                const int scale = g < 4 ? s[g] & 63 : (s[4 + g] & 15) | (s[g - 4] >> 6) << 4;
                const int least = g < 4 ? s[4 + g] & 63 : s[4 + g] >> 4 | (s[g] >> 6) << 4;
                const uint8_t* codes = p + (q == Q::Q4_K ? 16 : 48);
                int c = codes[32 * (g >> 1) + e] >> (4 * (g & 1)) & 15;
                if (q == Q::Q5_K) c |= (p[16 + e] >> g & 1) << 4;
                v = half(at<uint16_t>(p)) * float(scale) * float(c) - half(at<uint16_t>(p + 2)) * float(least);
                break;
            }
            case Q::Q6_K: {
                const uint32_t half_block = g >> 2, k = g & 3;
                const int c = (p[64 * half_block + 32 * (k & 1) + e] >> (4 * (k >> 1)) & 15) | (p[128 + 32 * half_block + e] >> (2 * k) & 3) << 4;
                v = half(at<uint16_t>(p + 208)) * float(int8_t(p[192 + (j >> 4)])) * float(c - 32);
                break;
            }
            case Q::Q3_K: {
                const uint32_t s = j >> 4;
                const int scale = ((s < 8 ? p[96 + s] & 15 : p[88 + s] >> 4) | (p[104 + (s & 3)] >> (2 * (s >> 2)) & 3) << 4) - 32;
                const int c = (p[32 + 32 * (g >> 2) + e] >> (2 * (g & 3)) & 3) - ((p[e] >> g & 1) ? 0 : 4);
                v = half(at<uint16_t>(p + 108)) * float(scale) * float(c);
                break;
            }
            case Q::IQ1_S: {
                const uint32_t h = at<uint16_t>(p + 34 + 2 * g), l = e >> 3;
                const uint32_t i = p[2 + 4 * g + l] | (h >> 3 * l & 7) << 8;
                v = half(at<uint16_t>(p)) * float(2 * (h >> 12 & 7) + 1) * (float(iq1(i, e & 7)) + (h >> 15 ? -0.125f : 0.125f));
                break;
            }
            case Q::IQ1_M: {
                uint16_t scales[4];
                std::memcpy(scales, p + 48, 8);
                const uint16_t d = uint16_t(scales[0] >> 12 | (scales[1] >> 12) << 4 | (scales[2] >> 12) << 8 | (scales[3] >> 12) << 12);
                const uint32_t l = e >> 3, high = p[32 + 2 * g + (l >> 1)] >> 4 * (l & 1) & 15;
                const uint32_t i = p[4 * g + l] | (high & 7) << 8;
                const int scale = scales[g >> 1] >> (6 * (g & 1) + 3 * (l >> 1)) & 7;
                v = half(d) * float(2 * scale + 1) * (float(iq1(i, e & 7)) + (high >> 3 ? -0.125f : 0.125f));
                break;
            }
            case Q::IQ2_XXS: {
                const uint32_t signs = at<uint32_t>(p + 6 + 8 * g), l = e >> 3;
                const float a = float(iq2(kGridIq2xxs, p[2 + 8 * g + l], e & 7));
                v = half(at<uint16_t>(p)) * (0.5f + float(signs >> 28)) * 0.25f * (even(signs >> 7 * l & 127) >> (e & 7) & 1 ? -a : a);
                break;
            }
            case Q::IQ2_XS: {
                const uint32_t l = e >> 3, k = at<uint16_t>(p + 2 + 8 * g + 2 * l);
                const float a = float(iq2(kGridIq2xs, k & 511, e & 7));
                v = half(at<uint16_t>(p)) * (0.5f + float(p[66 + g] >> 4 * (l >> 1) & 15)) * 0.25f * (even(k >> 9) >> (e & 7) & 1 ? -a : a);
                break;
            }
            case Q::IQ2_S: {
                const uint32_t l = e >> 3, i = p[2 + 4 * g + l] | (p[66 + g] >> 2 * l & 3) << 8;
                const float a = float(iq2(kGridIq2s, i, e & 7));
                v = half(at<uint16_t>(p)) * (0.5f + float(p[74 + g] >> 4 * (l >> 1) & 15)) * 0.25f * (p[34 + 4 * g + l] >> (e & 7) & 1 ? -a : a);
                break;
            }
            case Q::IQ3_XXS: {
                const uint32_t signs = at<uint32_t>(p + 66 + 4 * g);
                const float a = float(iq3xxs(p[2 + 8 * g + (e >> 2)], e & 3));
                v = half(at<uint16_t>(p)) * (0.5f + float(signs >> 28)) * 0.5f * (even(signs >> 7 * (e >> 3) & 127) >> (e & 7) & 1 ? -a : a);
                break;
            }
            case Q::IQ3_S: {
                const uint32_t i = p[2 + 8 * g + (e >> 2)] | (p[66 + g] >> (e >> 2) & 1) << 8;
                const float a = float(iq3s(i, e & 3));
                v = half(at<uint16_t>(p)) * float(1 + 2 * (p[106 + (g >> 1)] >> 4 * (g & 1) & 15)) * (p[74 + 4 * g + (e >> 3)] >> (e & 7) & 1 ? -a : a);
                break;
            }
            case Q::Q2_K: {
                const uint8_t s = p[j >> 4];
                const int c = p[16 + 32 * (g >> 2) + e] >> (2 * (g & 3)) & 3;
                v = half(at<uint16_t>(p + 80)) * float(s & 15) * float(c) - half(at<uint16_t>(p + 82)) * float(s >> 4);
                break;
            }
            default: throw std::runtime_error("unknown weight format");
            }
            out[j] = v;
        }
    }
}

inline void decode_row(Q q, const uint8_t* p, float* out, uint64_t n) {
    switch (q) {
    case Q::F32: std::memcpy(out, p, n * 4); return;
    case Q::F16: for (uint64_t i = 0; i < n; ++i) out[i] = half(at<uint16_t>(p + 2 * i)); return;
    case Q::BF16: for (uint64_t i = 0; i < n; ++i) out[i] = brain(at<uint16_t>(p + 2 * i)); return;
    #define ANY_CASE(f) case Q::f: decode_blocks<Q::f>(p, out, n); return;
    ANY_CASE(Q4_0) ANY_CASE(Q4_1) ANY_CASE(Q5_0) ANY_CASE(Q5_1) ANY_CASE(Q8_0) ANY_CASE(Q2_K) ANY_CASE(Q3_K)
    ANY_CASE(Q4_K) ANY_CASE(Q5_K) ANY_CASE(Q6_K) ANY_CASE(IQ4_NL) ANY_CASE(IQ4_XS)
    ANY_CASE(IQ1_S) ANY_CASE(IQ1_M) ANY_CASE(IQ2_XXS) ANY_CASE(IQ2_XS) ANY_CASE(IQ2_S) ANY_CASE(IQ3_XXS) ANY_CASE(IQ3_S)
#undef ANY_CASE
    default: throw std::runtime_error("unknown weight format");
    }
}

inline uint32_t row_words(const Format& f, uint64_t n) { return uint32_t((n + f.unit - 1) / f.unit * f.words); }

// One row in GPU form. Nothing is lost: the same bits in an order whose fields start on whole words.
inline void align_row(const Format& f, const uint8_t* p, uint32_t* out, uint64_t n) {
    std::memset(out, 0, size_t(row_words(f, n)) * 4);
    auto* to = reinterpret_cast<uint8_t*>(out);
    if (f.id == Q::Q8_0) {   // Eight blocks: their scales fill 16 bytes, then each block's codes fill 32. Everything lies on 16 bytes.
        for (uint64_t b = 0; b < n / 32; ++b, p += f.bytes) {
            uint8_t* u = to + (b >> 3) * f.words * 4;
            std::memcpy(u + 2 * (b & 7), p, 2);
            std::memcpy(u + 16 + 32 * (b & 7), p + 2, 32);
        }
        return;
    }
    if (f.unit == 64) {   // two blocks share the word that holds their two scales
        const uint32_t bits = f.id == Q::Q5_0 ? 4 : 0, codes = f.bytes - 2 - bits;
        for (uint64_t b = 0; b < n / 32; ++b, p += f.bytes) {
            uint8_t* u = to + (b >> 1) * f.words * 4;
            const uint32_t s = uint32_t(b & 1);
            std::memcpy(u + 2 * s, p, 2);
            if (bits) std::memcpy(u + 4 + 4 * s, p + 2, 4);
            std::memcpy(u + 4 + 2 * bits + codes * s, p + 2 + bits, codes);
        }
        return;
    }
    if (f.block == 1) { std::memcpy(to, p, n * f.bytes); return; }
    // Most of IQ1 to IQ3 open with a half-precision scale: it gets a word to itself, and what follows starts on one.
    if (f.id == Q::IQ1_S || (f.id >= Q::IQ2_XXS && f.id <= Q::IQ3_S)) {
        for (uint64_t b = 0; b < n / f.block; ++b, p += f.bytes) {
            std::memcpy(to + b * f.words * 4, p, 2);
            std::memcpy(to + b * f.words * 4 + 4, p + 2, f.bytes - 2);
        }
        return;
    }
    for (uint64_t b = 0; b < n / f.block; ++b) std::memcpy(to + b * f.words * 4, p + b * f.bytes, f.bytes);
}

// ------------------------------------------------------------------------------------------------ file
struct Value {
    uint32_t type = 0;
    std::string text;
    std::vector<double> numbers;
    std::vector<std::string> texts;
    uint32_t inner = 0;              // of a list: the type of its values, how many, and where the first is
    uint64_t count = 0;
    const uint8_t* first = nullptr;
};
struct Tensor {
    std::string name;
    const Format* format = nullptr;
    int ggml = 0;
    std::vector<uint64_t> shape;   // shape[0] is the row length
    const uint8_t* data = nullptr;
    // The reader has checked that these fit the file, for every format it knows.
    uint64_t row() const { return shape[0]; }
    uint64_t rows() const { uint64_t r = 1; for (size_t i = 1; i < shape.size(); ++i) r *= shape[i]; return r; }
    uint64_t row_bytes() const { need(format, "the weight format of " + name + " is not supported yet"); return shape[0] / format->block * format->bytes; }
};

// Takes the whole pages of a tensor that has been copied to where it is used out of the working set: the file stays mapped,
// and what is read again comes back from the file cache or the file.
inline void give_back(const Tensor& t) {
#ifdef _WIN32
    const uintptr_t page = 4096;
#else
    const uintptr_t page = uintptr_t(sysconf(_SC_PAGESIZE));
#endif
    const uintptr_t from = (uintptr_t(t.data) + page - 1) / page * page, to = (uintptr_t(t.data) + t.row_bytes() * t.rows()) / page * page;
    if (to <= from) return;
#ifdef _WIN32
    VirtualUnlock(reinterpret_cast<void*>(from), to - from);   // of pages that are not locked, this only does that
#else
    madvise(reinterpret_cast<void*>(from), to - from, MADV_DONTNEED);
#endif
}

// The file's bytes in memory. An object of its own, so that they are let go too when File refuses what it reads.
class Mapped {
public:
    explicit Mapped(const std::string& path) {
        try { open_file(path); } catch (...) { close_file(); throw; }
    }
    ~Mapped() { close_file(); }
    Mapped(const Mapped&) = delete;
    Mapped& operator=(const Mapped&) = delete;
    const uint8_t* data() const { return base_; }
    uint64_t size() const { return size_; }

private:
    const uint8_t* base_ = nullptr;
    uint64_t size_ = 0;
#ifdef _WIN32
    HANDLE file_ = INVALID_HANDLE_VALUE, mapping_ = nullptr;
    void open_file(const std::string& path) {
        const int n = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
        std::wstring wide(size_t(n > 0 ? n : 1), L'\0');
        MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wide.data(), n);
        file_ = CreateFileW(wide.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        need(file_ != INVALID_HANDLE_VALUE, "cannot open the model file");
        LARGE_INTEGER size;
        need(GetFileSizeEx(file_, &size), "cannot size the model file");
        size_ = uint64_t(size.QuadPart);
        mapping_ = CreateFileMappingW(file_, nullptr, PAGE_READONLY, 0, 0, nullptr);
        need(mapping_, "cannot map the model file");
        base_ = static_cast<const uint8_t*>(MapViewOfFile(mapping_, FILE_MAP_READ, 0, 0, 0));
        need(base_, "cannot map the model file");
    }
    void close_file() {
        if (base_) UnmapViewOfFile(base_);
        if (mapping_) CloseHandle(mapping_);
        if (file_ != INVALID_HANDLE_VALUE) CloseHandle(file_);
    }
#else
    void open_file(const std::string& path) {
        const int fd = open(path.c_str(), O_RDONLY);
        need(fd >= 0, "cannot open the model file");
        struct stat st{};
        const bool sized = !fstat(fd, &st);
        size_ = sized ? uint64_t(st.st_size) : 0;
        void* p = sized ? mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0) : MAP_FAILED;
        close(fd);
        need(sized, "cannot size the model file");
        need(p != MAP_FAILED, "cannot map the model file");
        base_ = static_cast<const uint8_t*>(p);
    }
    void close_file() { if (base_) munmap(const_cast<uint8_t*>(base_), size_); }
#endif
};

class File {
public:
    std::map<std::string, Value> meta;
    std::map<std::string, Tensor> tensors;

    explicit File(const std::string& path) : mapped_(path), base_(mapped_.data()), size_(mapped_.size()) {
        need(size_ > 24 && !std::memcmp(base_, "GGUF", 4), "not a GGUF file");
        at_ = 4;
        const auto version = take<uint32_t>();
        need(version == 2 || version == 3, "unsupported GGUF version");
        const auto n_tensors = take<uint64_t>(), n_meta = take<uint64_t>();
        need(n_tensors < 1u << 20 && n_meta < 1u << 20, "implausible GGUF header");
        for (uint64_t i = 0; i < n_meta; ++i) {
            const auto key = text();
            Value v;
            v.type = take<uint32_t>();
            read(v, v.type, 0);
            meta.emplace(key, std::move(v));
        }
        std::vector<std::pair<Tensor, uint64_t>> found;
        for (uint64_t i = 0; i < n_tensors; ++i) {
            Tensor t;
            t.name = text();
            const auto dims = take<uint32_t>();
            need(dims >= 1 && dims <= 4, "unsupported tensor rank");
            for (uint32_t d = 0; d < dims; ++d) t.shape.push_back(take<uint64_t>());
            // More numbers than this no file can hold, and up to it no product of sizes overflows.
            uint64_t numbers = 1;
            for (const uint64_t n : t.shape) { need(n && n <= MOST / numbers, "impossible size of " + t.name); numbers *= n; }
            t.ggml = int(take<uint32_t>());
            t.format = format(t.ggml);
            found.emplace_back(std::move(t), take<uint64_t>());
        }
        const double asked = number("general.alignment", 32);
        need(asked >= 1 && asked <= 1 << 20 && std::has_single_bit(uint64_t(asked)), "unusual alignment");
        const uint64_t align = uint64_t(asked), start = (at_ + align - 1) / align * align;
        for (auto& [t, offset] : found) {
            need(start <= size_ && offset <= size_ - start, "the file ends before " + t.name);
            if (t.format) {
                need(t.row() % t.format->block == 0, "partial weight block in " + t.name);
                const uint64_t bytes = t.row_bytes() * t.rows();
                need(bytes <= size_ - start - offset, "the file ends inside " + t.name);
            }
            t.data = base_ + start + offset;
            const auto name = t.name;
            need(tensors.emplace(name, std::move(t)).second, "the file has two weights named " + name);
        }
    }
    File(const File&) = delete;
    File& operator=(const File&) = delete;

    const uint8_t* start() const { return base_; }
    bool has(const std::string& key) const { return meta.count(key) != 0; }
    double number(const std::string& key, double other) const {
        const auto v = meta.find(key);
        return v == meta.end() || v->second.numbers.empty() ? other : v->second.numbers[0];
    }
    std::string word(const std::string& key, const std::string& other = "") const {
        const auto v = meta.find(key);
        return v == meta.end() ? other : v->second.text;
    }
    // A value per layer, whether the file gives one for all or a list.
    double layer(const std::string& key, size_t il, double other) const {
        const auto v = meta.find(key);
        if (v == meta.end() || v->second.numbers.empty()) return other;
        const auto& n = v->second.numbers;
        need(n.size() == 1 || il < n.size(), "the file's list " + key + " is shorter than its layers");
        return n.size() == 1 ? n[0] : n[il];
    }
    const Tensor* find(const std::string& name) const {
        const auto t = tensors.find(name);
        if (t == tensors.end()) return nullptr;
        need(t->second.format, "weight format " + std::to_string(t->second.ggml) + " of " + name + " is not supported yet");
        return &t->second;
    }
    const Tensor& get(const std::string& name) const {
        const auto* t = find(name);
        need(t, "the file has no " + name);
        return *t;
    }

private:
    static constexpr uint64_t MOST = uint64_t(1) << 48;
    const Mapped mapped_;
    const uint8_t* const base_;
    const uint64_t size_;
    uint64_t at_ = 0;
    template <class T> T take() {
        need(size_ - at_ >= sizeof(T), "the GGUF header is cut off");
        T v; std::memcpy(&v, base_ + at_, sizeof v); at_ += sizeof v; return v;
    }
    std::string text() {
        const auto n = take<uint64_t>();
        need(n <= size_ - at_, "the GGUF header is cut off");
        std::string s(reinterpret_cast<const char*>(base_ + at_), size_t(n));
        at_ += n;
        return s;
    }
    void read(Value& v, uint32_t type, int depth) {
        switch (type) {
        case 0: v.numbers.push_back(take<uint8_t>()); break;
        case 1: v.numbers.push_back(take<int8_t>()); break;
        case 2: v.numbers.push_back(take<uint16_t>()); break;
        case 3: v.numbers.push_back(take<int16_t>()); break;
        case 4: v.numbers.push_back(take<uint32_t>()); break;
        case 5: v.numbers.push_back(take<int32_t>()); break;
        case 6: v.numbers.push_back(take<float>()); break;
        case 7: v.numbers.push_back(take<uint8_t>()); break;
        case 8: if (depth) v.texts.push_back(text()); else v.text = text(); break;
        case 9: {
            need(depth < 1, "nested GGUF lists");
            const auto inner = take<uint32_t>();
            const auto n = take<uint64_t>();
            need(n <= size_ - at_, "the GGUF header is cut off");
            v.inner = inner; v.count = n; v.first = base_ + at_;
            for (uint64_t i = 0; i < n; ++i) read(v, inner, depth + 1);
            break;
        }
        case 10: v.numbers.push_back(double(take<uint64_t>())); break;
        case 11: v.numbers.push_back(double(take<int64_t>())); break;
        case 12: v.numbers.push_back(take<double>()); break;
        default: throw std::runtime_error("unknown GGUF value type");
        }
    }
};

}  // namespace any
