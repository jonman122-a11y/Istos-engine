// A matrix of the model packed once, at load, into the form the processor's kernels read (cpu_kernels.hpp).
//
//   Strips  IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S. A weight is value[code] * d * scale[s], the same real number that
//           decode_row gives, and for a block scale that came from a half float the same bits in either order of the products:
//           no product of the three is rounded (at most 11 + 5 + 6 bits).
//   Codes   Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS: the file's own small numbers, a weight
//           in 4 bits or a signed byte, a scale and (some formats) an offset in a signed byte for every 16, and the block's
//           floats. With a = d * float(sa) and b = dm * float(sb), float(value) * a + b, the product rounded and then the sum
//           rounded, is decode_row's weight to the last bit: a is the product decode_row makes before it meets the weight's
//           own number, b its offset (dm is the block's float negated where decode_row subtracts). Where sb is null nothing is
//           to be added: adding 0.0 would turn a weight of -0.0 into +0.0. A block scale that is not a number gives a weight
//           that is not a number in both, but its sign bit can differ.
//
//           format          code                          table       sa            sb         d, dm       groups a block
//           Q4_0            4 bits                        code - 8    1             -          d           2
//           IQ4_NL          4 bits                        kNonlinear  1             -          d           2
//           Q4_1            4 bits                        -           1             1          d, m        2
//           Q5_0            byte, code - 16               -           1             -          d           2
//           Q5_1            byte, 0 to 31                 -           1             1          d, m        2
//           Q8_0            byte                          -           1             -          d           2
//           IQ4_XS          4 bits                        kNonlinear  s - 32        -          d           16
//           Q2_K            4 bits, 0 to 3                -           0 to 15       0 to 15    d, -dmin    16
//           Q3_K            4 bits, 0 to 7                code - 4    -32 to 31     -          d           16
//           Q4_K            4 bits                        -           0 to 63       0 to 63    d, -dmin    16
//           Q5_K            byte, 0 to 31                 -           0 to 63       0 to 63    d, -dmin    16
//           Q6_K            byte, code - 32               -           signed byte   -          d           16
//   Floats  F32 copied, F16 and BF16 widened, which is exact.
//
// Rows are those of the buffer: row r is Weights::row(r). One block of memory a matrix, 64-byte aligned, every part of it
// beginning on a 64-byte line and followed by at least 64 bytes of zeros; rows of codes are filled to their stride with zeros.
#pragma once
#include "cpu_kernels.hpp"
#include "cpu_run.hpp"
#include "gguf.hpp"
#include <algorithm>
#include <array>
#include <cstring>
#include <cstdlib>
#if defined(_M_X64) || defined(__x86_64__)
#include <emmintrin.h>
#endif
#include <initializer_list>
#include <memory>
#include <new>
#ifdef _WIN32
#include <malloc.h>
#endif

namespace any::cpu {

struct Packed {
    enum class Kind { strips, codes, floats } kind = Kind::floats;   // scoped: the parts below have the same names
    Strips strips{};                 // kind == Kind::strips
    Codes codes{};                   // kind == Kind::codes
    const float* floats = nullptr;   // kind == Kind::floats: rows * n0 numbers, 64-byte aligned
    uint64_t rows = 0;
    uint32_t n0 = 0;
    size_t size = 0;                 // bytes of memory held
    void* memory = nullptr;

    Packed() = default;
    Packed(const Packed&) = delete;
    Packed& operator=(const Packed&) = delete;
    ~Packed() {
#ifdef _WIN32
        _aligned_free(memory);
#else
        std::free(memory);
#endif
    }
};

namespace packing {

inline bool is_strips(Q q) { return q == Q::IQ1_M || q == Q::IQ2_XXS || q == Q::IQ2_XS || q == Q::IQ2_S || q == Q::IQ3_XXS || q == Q::IQ3_S; }
inline bool is_floats(Q q) { return q == Q::F32 || q == Q::F16 || q == Q::BF16; }
inline bool has_offsets(Q q) { return q == Q::Q4_1 || q == Q::Q5_1 || q == Q::Q2_K || q == Q::Q4_K || q == Q::Q5_K; }
inline bool is_codes(Q q) {
    switch (q) {
    case Q::Q4_0: case Q::Q4_1: case Q::Q5_0: case Q::Q5_1: case Q::Q8_0: case Q::Q2_K: case Q::Q3_K: case Q::Q4_K: case Q::Q5_K:
    case Q::Q6_K: case Q::IQ4_NL: case Q::IQ4_XS: return true;
    default: return false;
    }
}
// Of a format in codes: whether a weight takes 4 bits (else a signed byte).
inline bool four_bits(Q q) { return q == Q::Q4_0 || q == Q::Q4_1 || q == Q::IQ4_NL || q == Q::IQ4_XS || q == Q::Q2_K || q == Q::Q3_K || q == Q::Q4_K; }
// The 16 values of a format whose 4-bit code is not its value, on a 64-byte line of their own; null for the others.
struct alignas(64) Sixteen { int8_t value[64]; };
inline constexpr Sixteen kValuesNonlinear = {{-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}};
inline constexpr Sixteen kValuesLess8 = {{-8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7}};
inline constexpr Sixteen kValuesLess4 = {{-4, -3, -2, -1, 0, 1, 2, 3}};   // Q3_K has the codes 0 to 7
inline const int8_t* code_values(Q q) {
    return q == Q::IQ4_NL || q == Q::IQ4_XS ? kValuesNonlinear.value : q == Q::Q4_0 ? kValuesLess8.value : q == Q::Q3_K ? kValuesLess4.value : nullptr;
}
inline const Format* format_of(int id) {
    if (id < 0 || id >= int(Q::Bad)) return nullptr;
    for (const auto& f : formats()) if (int(f.id) == id) return &f;
    return nullptr;
}

// Where the parts of a packed matrix lie in its memory. all == 0: no form exists for the matrix.
struct Layout {
    Packed::Kind kind = Packed::Kind::floats;
    size_t first = 0, second = 0, third = 0;   // strips: codes, scales, d. codes: q, sa, d. floats: the numbers
    size_t fourth = 0, fifth = 0;              // codes with offsets: sb, dm
    size_t all = 0;
    size_t stride = 0;                         // bytes
    uint32_t groups = 0, blocks = 0, each = 0, bits = 0, lines = 0, strips = 0;
    bool offsets = false;
};
inline size_t part(size_t bytes) { return ((bytes + 63) & ~size_t(63)) + 64; }
inline Layout layout(const Weights& w) {
    Layout l;
    const Format* f = format_of(w.format);
    if (!f || !w.data || !w.rows || !w.n0 || (!w.only.empty() && !w.n1)) return l;
    const Q q = f->id;
    const size_t rows = size_t(w.rows);
    if (is_floats(q)) {
        l.kind = Packed::Kind::floats;
        l.all = part(rows * w.n0 * 4);
    } else if (is_strips(q)) {
        if (w.n0 % 256 || w.rows % 4 || w.n1 % 4 || w.rows / 4 > 0xffffffffull) return l;
        l.kind = Packed::Kind::strips;
        l.lines = w.n0 / 32;
        l.strips = uint32_t(w.rows / 4);
        const size_t lines = size_t(l.strips) * l.lines;
        l.second = part(lines * 64);
        l.third = l.second + part(lines * 4);
        l.all = l.third + part(lines / 8 * 4 * 2);
    } else if (is_codes(q)) {
        if (w.n0 % 32 || w.n0 % f->block) return l;
        l.kind = Packed::Kind::codes;
        l.groups = w.n0 / 16;
        l.blocks = w.n0 / f->block;
        l.each = f->block / 16;
        l.bits = four_bits(q) ? 4 : 8;
        l.stride = (size_t(w.n0) * l.bits / 8 + 63) & ~size_t(63);
        l.offsets = has_offsets(q);
        const size_t small = part(rows * l.groups), large = part(rows * l.blocks * 4);
        l.second = part(rows * l.stride);
        l.third = l.second + small;
        l.fourth = l.third + large;
        l.fifth = l.fourth + (l.offsets ? small : 0);
        l.all = l.fifth + (l.offsets ? large : 0);
    }
    return l;
}

// ------------------------------------------------------------------------------------------------ strips
inline const Values* values(Q q) {
    static const auto all = [] {
        const auto make = [](std::initializer_list<float> sizes, float (*scale)(float)) {
            Values v{};
            int i = 0;
            for (const float s : sizes) { v.value[i] = s; v.value[8 + i] = -s; ++i; }
            for (int s = 0; s < 16; ++s) v.scale[s] = scale(float(s));
            return v;
        };
        std::array<Values, 4> t{};
        t[0] = make({1, 3, 5, 7, 9, 11, 13, 15}, [](float s) { return 1 + 2 * s; });                // IQ3_S
        t[1] = make({4, 12, 20, 28, 36, 44, 52, 62}, [](float s) { return (0.5f + s) * 0.5f; });    // IQ3_XXS
        t[2] = make({8, 25, 43, 60}, [](float s) { return (0.5f + s) * 0.25f; });                   // IQ2_XXS, IQ2_XS, IQ2_S
        t[3] = make({1, 7, 9}, [](float s) { return (2 * s + 1) * 0.125f; });                       // IQ1_M: eight times the values, an eighth of the scales
        return t;
    }();
    return &all[q == Q::IQ3_S ? 0 : q == Q::IQ3_XXS ? 1 : q == Q::IQ1_M ? 3 : 2];
}

// The block's scale as the half float the file holds; IQ1_M spreads its bits over four words.
inline uint16_t block_scale(Q q, const uint8_t* p) {
    if (q != Q::IQ1_M) return at<uint16_t>(p);
    uint16_t s[4];
    std::memcpy(s, p + 48, 8);
    return uint16_t(s[0] >> 12 | (s[1] >> 12) << 4 | (s[2] >> 12) << 8 | (s[3] >> 12) << 12);
}

// Group g (32 weights) of a block of the file: each weight's code (its size's place in the table, and 8 if negative), and
// the scale codes of the two halves, the first 16 weights in the low half. Each format as its decode_blocks case reads it.
inline void group_codes(Q q, const uint8_t* p, uint32_t g, uint8_t* code, uint8_t& scales) {
    switch (q) {
    case Q::IQ3_S: {
        for (uint32_t k = 0; k < 8; ++k) {
            const uint32_t grid = entry(kGridIq3s, p[2 + 8 * g + k] | (p[66 + g] >> k & 1) << 8), signs = p[74 + 4 * g + (k >> 1)] >> 4 * (k & 1);
            for (uint32_t t = 0; t < 4; ++t) code[4 * k + t] = uint8_t((grid >> 3 * t & 7) | (signs >> t & 1) << 3);
        }
        scales = uint8_t((p[106 + (g >> 1)] >> 4 * (g & 1) & 15) * 17);
        return;
    }
    case Q::IQ3_XXS: {
        const uint32_t all = at<uint32_t>(p + 66 + 4 * g);
        for (uint32_t k = 0; k < 8; ++k) {
            const uint32_t grid = entry(kGridIq3xxs, p[2 + 8 * g + k]), signs = even(all >> 7 * (k >> 1) & 127) >> 4 * (k & 1);
            for (uint32_t t = 0; t < 4; ++t) code[4 * k + t] = uint8_t((grid >> 3 * t & 7) | (signs >> t & 1) << 3);
        }
        scales = uint8_t((all >> 28) * 17);
        return;
    }
    case Q::IQ2_S: {
        for (uint32_t l = 0; l < 4; ++l) {
            const uint32_t grid = entry(kGridIq2s, p[2 + 4 * g + l] | (p[66 + g] >> 2 * l & 3) << 8), signs = p[34 + 4 * g + l];
            for (uint32_t t = 0; t < 8; ++t) code[8 * l + t] = uint8_t((grid >> 2 * t & 3) | (signs >> t & 1) << 3);
        }
        scales = p[74 + g];
        return;
    }
    case Q::IQ2_XS: {
        for (uint32_t l = 0; l < 4; ++l) {
            const uint32_t i = at<uint16_t>(p + 2 + 8 * g + 2 * l), grid = entry(kGridIq2xs, i & 511), signs = even(i >> 9);
            for (uint32_t t = 0; t < 8; ++t) code[8 * l + t] = uint8_t((grid >> 2 * t & 3) | (signs >> t & 1) << 3);
        }
        scales = p[66 + g];
        return;
    }
    case Q::IQ2_XXS: {
        const uint32_t all = at<uint32_t>(p + 6 + 8 * g);
        for (uint32_t l = 0; l < 4; ++l) {
            const uint32_t grid = entry(kGridIq2xxs, p[2 + 8 * g + l]), signs = even(all >> 7 * l & 127);
            for (uint32_t t = 0; t < 8; ++t) code[8 * l + t] = uint8_t((grid >> 2 * t & 3) | (signs >> t & 1) << 3);
        }
        scales = uint8_t((all >> 28) * 17);
        return;
    }
    case Q::IQ1_M: {
        // A weight is iq1 (-1, 0 or 1) plus or minus an eighth: eight times it is -9, -7, -1, 1, 7 or 9.
        for (uint32_t l = 0; l < 4; ++l) {
            const uint32_t high = p[32 + 2 * g + (l >> 1)] >> 4 * (l & 1) & 15, grid = entry(kGridIq1, p[4 * g + l] | (high & 7) << 8);
            const int shift = high >> 3 ? -1 : 1;
            for (uint32_t t = 0; t < 8; ++t) {
                const int v = 8 * (int(grid >> 2 * t & 3) - 1) + shift, size = v < 0 ? -v : v;
                code[8 * l + t] = uint8_t((size == 1 ? 0 : size == 7 ? 1 : 2) | (v < 0 ? 8 : 0));
            }
        }
        const uint32_t both = at<uint16_t>(p + 48 + 2 * (g >> 1)) >> 6 * (g & 1);
        scales = uint8_t((both & 7) | (both >> 3 & 7) << 4);
        return;
    }
    default: need(false, "not a format packed as strips");
    }
}

// What group_codes gives, eight weights a table look-up: every grid entry with its codes a byte each, and the negative bits of
// eight weights (or of seven, the eighth making their number even). MEASURED in CPU.md. group_codes stays as what it is checked by.
struct Wide {
    std::array<uint32_t, 512> three_s{};
    std::array<uint32_t, 256> three_xxs{};
    std::array<uint64_t, 256> two_xxs{}, signs{};
    std::array<uint64_t, 512> two_xs{};
    std::array<uint64_t, 1024> two_s{};
    std::array<uint64_t, 128> even_signs{};
    std::array<uint64_t, 4096> one{};   // IQ1_M: the grid's entry, and 2048 where an eighth is taken away
    Wide() {
        const auto three = [](uint32_t grid) { uint32_t v = 0; for (uint32_t t = 0; t < 4; ++t) v |= (grid >> 3 * t & 7) << 8 * t; return v; };
        const auto two = [](uint32_t grid) { uint64_t v = 0; for (uint32_t t = 0; t < 8; ++t) v |= uint64_t(grid >> 2 * t & 3) << 8 * t; return v; };
        for (uint32_t i = 0; i < 512; ++i) { three_s[i] = three(entry(kGridIq3s, i)); two_xs[i] = two(entry(kGridIq2xs, i)); }
        for (uint32_t i = 0; i < 1024; ++i) two_s[i] = two(entry(kGridIq2s, i));
        for (uint32_t i = 0; i < 256; ++i) {
            three_xxs[i] = three(entry(kGridIq3xxs, i)); two_xxs[i] = two(entry(kGridIq2xxs, i));
            for (uint32_t t = 0; t < 8; ++t) signs[i] |= uint64_t((i >> t & 1) << 3) << 8 * t;
        }
        for (uint32_t i = 0; i < 128; ++i) even_signs[i] = signs[even(i) & 255];
        for (uint32_t i = 0; i < 4096; ++i) for (uint32_t t = 0; t < 8; ++t) {
            const int v = 8 * (int(entry(kGridIq1, i & 2047) >> 2 * t & 3) - 1) + (i >> 11 ? -1 : 1), size = v < 0 ? -v : v;
            one[i] |= uint64_t((size == 1 ? 0 : size == 7 ? 1 : 2) | (v < 0 ? 8 : 0)) << 8 * t;
        }
    }
};
inline const Grids& grids() {
    static const Wide w;
    static const Grids g{w.three_s.data(), w.three_xxs.data(), w.two_s.data(), w.two_xs.data(), w.two_xxs.data(), w.one.data(), w.signs.data(), w.even_signs.data()};
    return g;
}

inline Form form_of(Q q) {
    return q == Q::IQ3_S ? Form::iq3_s : q == Q::IQ3_XXS ? Form::iq3_xxs : q == Q::IQ2_S ? Form::iq2_s : q == Q::IQ2_XS ? Form::iq2_xs : q == Q::IQ2_XXS ? Form::iq2_xxs : Form::iq1_m;
}
// The two scale codes of each of a block's eight groups, a byte a group, as group_codes gives them.
inline uint64_t block_scales(Q q, const uint8_t* p) {
    const auto twice = [](uint64_t v) {   // eight half bytes to eight bytes with that number in both halves
        v = (v | v << 16) & 0x0000ffff0000ffff;
        v = (v | v << 8) & 0x00ff00ff00ff00ff;
        return ((v | v << 4) & 0x0f0f0f0f0f0f0f0f) * 17;
    };
    uint64_t v = 0;
    switch (q) {
    case Q::IQ3_S: return twice(at<uint32_t>(p + 106));
    case Q::IQ2_S: return at<uint64_t>(p + 74);
    case Q::IQ2_XS: return at<uint64_t>(p + 66);
    case Q::IQ3_XXS: for (uint32_t g = 0; g < 8; ++g) v |= uint64_t(p[69 + 4 * g] >> 4) << 4 * g; return twice(v);
    case Q::IQ2_XXS: for (uint32_t g = 0; g < 8; ++g) v |= uint64_t(p[9 + 8 * g] >> 4) << 4 * g; return twice(v);
    default:
        for (uint32_t g = 0; g < 8; ++g) {
            const uint32_t both = at<uint16_t>(p + 48 + 2 * (g >> 1)) >> 6 * (g & 1);
            v |= uint64_t((both & 7) | (both >> 3 & 7) << 4) << 8 * g;
        }
        return v;
    }
}

// The buffer's rows from first to first + 3 as the four streams of one strip.
inline void strip_of(const Weights& w, const Grids& t, const Kernels& kernel, Q q, size_t block_bytes, uint32_t lines, uint64_t first, uint8_t* codes, uint8_t* scales, uint16_t* d) {
    const Form form = form_of(q);
    const uint8_t* row[4];
    for (uint32_t k = 0; k < 4; ++k) { row[k] = w.row(first + k); kernel.unpack(t, form, row[k], lines / 8, block_bytes, codes + 16 * k); }
    for (uint32_t b = 0; b < lines / 8; ++b, scales += 32) {
        uint64_t of[4];
        for (uint32_t k = 0; k < 4; ++k) { const uint8_t* block = row[k] + b * block_bytes; of[k] = block_scales(q, block); d[b * 4 + k] = block_scale(q, block); }
#if defined(_M_X64) || defined(__x86_64__)
        const auto half_of = [&](uint32_t k) { return _mm_unpacklo_epi8(_mm_cvtsi64_si128(int64_t(of[k])), _mm_cvtsi64_si128(int64_t(of[k + 1]))); };
        const __m128i ab = half_of(0), cd = half_of(2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(scales), _mm_unpacklo_epi16(ab, cd));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(scales + 16), _mm_unpackhi_epi16(ab, cd));
#else
        for (uint32_t g = 0; g < 8; ++g) for (uint32_t k = 0; k < 4; ++k) scales[4 * g + k] = uint8_t(of[k] >> 8 * g);
#endif
    }
}
// Strip s: the buffer's rows 4s to 4s + 3.
inline void pack_strip(const Weights& w, Q q, size_t block_bytes, uint32_t lines, size_t s, uint8_t* codes_at, uint8_t* scales_at, uint16_t* d_at) {
    strip_of(w, grids(), kernels(), q, block_bytes, lines, 4 * uint64_t(s), codes_at + s * lines * 64, scales_at + s * lines * 4, d_at + s * (lines / 8) * 4);
}

// ------------------------------------------------------------------------------------------------ codes
// One block of the file (32 or 256 weights): a byte a weight in `code` (0 to 15 for a format of 4 bits, else the signed
// byte), and for each 16 of them sa and, with offsets, sb; the block's d and dm. d * float(sa) is what decode_blocks has
// multiplied before it meets the weight's own number, and dm * float(sb) what it then adds.
inline void block_codes(Q q, const uint8_t* p, uint8_t* code, int8_t* sa, int8_t* sb, float& d, float* dm) {
    const auto nibbles = [](const uint8_t* c, uint8_t* out) {
        for (int j = 0; j < 16; ++j) { out[j] = uint8_t(c[j] & 15); out[j + 16] = uint8_t(c[j] >> 4); }
    };
    const auto fifth = [&](const uint8_t* c, uint32_t high, int minus) {
        for (int j = 0; j < 16; ++j) {
            code[j] = uint8_t(int((c[j] & 15) | (high >> j & 1) << 4) - minus);
            code[j + 16] = uint8_t(int((c[j] >> 4) | (high >> (j + 16) & 1) << 4) - minus);
        }
    };
    switch (q) {
    case Q::Q4_0: case Q::IQ4_NL: d = half(at<uint16_t>(p)); sa[0] = sa[1] = 1; nibbles(p + 2, code); return;
    case Q::Q4_1: d = half(at<uint16_t>(p)); *dm = half(at<uint16_t>(p + 2)); sa[0] = sa[1] = sb[0] = sb[1] = 1; nibbles(p + 4, code); return;
    case Q::Q5_0: d = half(at<uint16_t>(p)); sa[0] = sa[1] = 1; fifth(p + 6, at<uint32_t>(p + 2), 16); return;
    case Q::Q5_1: d = half(at<uint16_t>(p)); *dm = half(at<uint16_t>(p + 2)); sa[0] = sa[1] = sb[0] = sb[1] = 1; fifth(p + 8, at<uint32_t>(p + 4), 0); return;
    case Q::Q8_0: d = half(at<uint16_t>(p)); sa[0] = sa[1] = 1; std::memcpy(code, p + 2, 32); return;
    case Q::IQ4_XS: {
        d = half(at<uint16_t>(p));
        const uint32_t high = at<uint16_t>(p + 2);
        for (uint32_t g = 0; g < 8; ++g) {
            const int s = (p[4 + (g >> 1)] >> (4 * (g & 1)) & 15) | (high >> (2 * g) & 3) << 4;
            sa[2 * g] = sa[2 * g + 1] = int8_t(s - 32);
            nibbles(p + 8 + 16 * g, code + 32 * g);
        }
        return;
    }
    case Q::Q4_K: case Q::Q5_K: {
        d = half(at<uint16_t>(p));
        *dm = -half(at<uint16_t>(p + 2));
        const uint8_t* s = p + 4;
        const uint8_t* codes = p + (q == Q::Q4_K ? 16 : 48);
        for (uint32_t g = 0; g < 8; ++g) {
            const int scale = g < 4 ? s[g] & 63 : (s[4 + g] & 15) | (s[g - 4] >> 6) << 4;
            const int least = g < 4 ? s[4 + g] & 63 : s[4 + g] >> 4 | (s[g] >> 6) << 4;
            sa[2 * g] = sa[2 * g + 1] = int8_t(scale);
            sb[2 * g] = sb[2 * g + 1] = int8_t(least);
            const uint8_t* c = codes + 32 * (g >> 1);
            const uint32_t shift = 4 * (g & 1);
            if (q == Q::Q4_K) for (int e = 0; e < 32; ++e) code[32 * g + e] = uint8_t(c[e] >> shift & 15);
            else for (int e = 0; e < 32; ++e) code[32 * g + e] = uint8_t((c[e] >> shift & 15) | (p[16 + e] >> g & 1) << 4);
        }
        return;
    }
    case Q::Q6_K: {
        d = half(at<uint16_t>(p + 208));
        std::memcpy(sa, p + 192, 16);
        for (uint32_t g = 0; g < 8; ++g) {
            const uint32_t half_block = g >> 2, k = g & 3;
            const uint8_t *low = p + 64 * half_block + 32 * (k & 1), *high = p + 128 + 32 * half_block;
            for (int e = 0; e < 32; ++e) code[32 * g + e] = uint8_t(int((low[e] >> (4 * (k >> 1)) & 15) | (high[e] >> (2 * k) & 3) << 4) - 32);
        }
        return;
    }
    case Q::Q3_K: {
        d = half(at<uint16_t>(p + 108));
        for (uint32_t s = 0; s < 16; ++s)
            sa[s] = int8_t(int((s < 8 ? p[96 + s] & 15 : p[88 + s] >> 4) | (p[104 + (s & 3)] >> (2 * (s >> 2)) & 3) << 4) - 32);
        for (uint32_t g = 0; g < 8; ++g) {
            const uint8_t* c = p + 32 + 32 * (g >> 2);
            for (int e = 0; e < 32; ++e) code[32 * g + e] = uint8_t((c[e] >> (2 * (g & 3)) & 3) | (p[e] >> g & 1) << 2);
        }
        return;
    }
    case Q::Q2_K: {
        d = half(at<uint16_t>(p + 80));
        *dm = -half(at<uint16_t>(p + 82));
        for (uint32_t s = 0; s < 16; ++s) { sa[s] = int8_t(p[s] & 15); sb[s] = int8_t(p[s] >> 4); }
        for (uint32_t g = 0; g < 8; ++g) {
            const uint8_t* c = p + 16 + 32 * (g >> 2);
            for (int e = 0; e < 32; ++e) code[32 * g + e] = uint8_t(c[e] >> (2 * (g & 3)) & 3);
        }
        return;
    }
    default: need(false, "not a format packed as codes");
    }
}

// A row of the file as the kernels read it: `blocks` blocks of f.block weights, their codes two a byte (weight 2i in the
// low half of byte i) or one a byte, filled with zeros to the stride. sb and dm are null for a format without offsets.
inline void pack_row(const Format& f, const uint8_t* from, size_t blocks, uint32_t bits, size_t stride, uint8_t* to, int8_t* sa, int8_t* sb, float* d, float* dm) {
    const size_t per = f.block / 16, bytes = f.block * bits / 8;
    for (size_t i = 0; i < blocks; ++i, from += f.bytes, to += bytes) {
        uint8_t code[256];
        block_codes(f.id, from, bits == 4 ? code : to, sa + i * per, sb ? sb + i * per : nullptr, d[i], dm ? dm + i : nullptr);
        if (bits == 4) for (size_t j = 0; j < bytes; ++j) to[j] = uint8_t(code[2 * j] | code[2 * j + 1] << 4);
    }
    std::memset(to, 0, stride - blocks * bytes);
}

inline void* aligned(size_t bytes) {
#ifdef _WIN32
    void* p = _aligned_malloc(bytes, 64);
#else
    void* p = std::aligned_alloc(64, bytes);
#endif
    if (!p) throw std::bad_alloc();
    return p;
}

}  // namespace packing

// Bytes of memory pack(w) would hold; 0 when it would give null.
inline size_t packed_size(const Weights& w) { return packing::layout(w).all; }

// The matrix as the kernels read it. Null when no form exists for it, and a product then decodes the file's rows as before:
// a format without a packer (IQ1_S), a row that is not a whole number of the format's blocks, of 32 (codes) or of 256
// (strips), and for strips a number of rows, or of rows an expert, that is not a multiple of 4. Throws std::bad_alloc when
// the memory is not to be had.
inline std::shared_ptr<const Packed> pack(const Weights& w, Team& team) {
    using namespace packing;
    const Layout l = layout(w);
    if (!l.all) return nullptr;
    const Format& f = *format_of(w.format);
    const Q q = f.id;
    auto made = std::make_shared<Packed>();
    Packed& p = *made;
    uint8_t* at0 = static_cast<uint8_t*>(aligned(l.all));
    p.memory = at0;
    p.kind = l.kind;
    p.rows = w.rows;
    p.n0 = w.n0;
    p.size = l.all;
    const size_t rows = size_t(w.rows), n0 = w.n0;
    // What follows each part up to the next: zeros.
    const auto close = [&](size_t used_to, size_t part_end) { std::memset(at0 + used_to, 0, part_end - used_to); };

    if (l.kind == Packed::Kind::floats) {
        float* out = reinterpret_cast<float*>(at0);
        p.floats = out;
        close(rows * n0 * 4, l.all);
        const size_t many = (std::max)(size_t(1), size_t(65536) / n0);   // rows a task
        team.each((rows + many - 1) / many, [&](size_t task) {
            for (size_t r = task * many; r < (std::min)(rows, (task + 1) * many); ++r) {
                const uint8_t* from = w.row(r);
                float* to = out + r * n0;
                if (q == Q::F32) std::memcpy(to, from, n0 * 4);
                else if (q == Q::F16) for (size_t i = 0; i < n0; ++i) to[i] = half(at<uint16_t>(from + 2 * i));
                else for (size_t i = 0; i < n0; ++i) to[i] = brain(at<uint16_t>(from + 2 * i));
            }
        });
    } else if (l.kind == Packed::Kind::strips) {
        uint8_t *codes_at = at0, *scales_at = at0 + l.second;
        uint16_t* d_at = reinterpret_cast<uint16_t*>(at0 + l.third);
        const size_t lines = size_t(l.strips) * l.lines;
        p.strips = Strips{codes_at, scales_at, d_at, values(q), l.lines, l.strips};
        close(lines * 64, l.second);
        close(l.second + lines * 4, l.third);
        close(l.third + lines / 8 * 8, l.all);
        const size_t many = (std::max)(size_t(1), size_t(16384) / n0);   // strips a task
        team.each((l.strips + many - 1) / many, [&](size_t task) {
            for (size_t s = task * many; s < (std::min)(size_t(l.strips), (task + 1) * many); ++s)
                pack_strip(w, q, f.bytes, l.lines, s, codes_at, scales_at, d_at);
        });
    } else {
        uint8_t* q_at = at0;
        int8_t *sa_at = reinterpret_cast<int8_t*>(at0 + l.second), *sb_at = l.offsets ? reinterpret_cast<int8_t*>(at0 + l.fourth) : nullptr;
        float *d_at = reinterpret_cast<float*>(at0 + l.third), *dm_at = l.offsets ? reinterpret_cast<float*>(at0 + l.fifth) : nullptr;
        p.codes = Codes{q_at, code_values(q), sa_at, sb_at, d_at, dm_at, w.n0, l.groups, l.blocks, l.each, l.bits, l.stride};
        close(rows * l.stride, l.second);
        close(l.second + rows * l.groups, l.third);
        close(l.third + rows * l.blocks * 4, l.fourth);
        if (l.offsets) {
            close(l.fourth + rows * l.groups, l.fifth);
            close(l.fifth + rows * l.blocks * 4, l.all);
        }
        const size_t many = (std::max)(size_t(1), size_t(65536) / n0);   // rows a task
        team.each((rows + many - 1) / many, [&](size_t task) {
            for (size_t r = task * many; r < (std::min)(rows, (task + 1) * many); ++r)
                pack_row(f, w.row(r), l.blocks, l.bits, l.stride, q_at + r * l.stride, sa_at + r * l.groups, sb_at ? sb_at + r * l.groups : nullptr,
                         d_at + r * l.blocks, dm_at ? dm_at + r * l.blocks : nullptr);
        });
    }
    return made;
}

}  // namespace any::cpu
