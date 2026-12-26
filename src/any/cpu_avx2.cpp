// The processor's kernels for AVX2 with FMA and F16C (cpu_kernels.hpp). Every function gives exactly the bits of
// cpu_scalar.cpp: the sixteen running sums of a result are two registers of eight (sums 0 to 7 and 8 to 15), every fused
// step is one FMA instruction, every other product and sum an instruction of its own. Compiled with /arch:AVX2 (-mavx2
// -mfma -mf16c); the compiler must not fuse a product with a sum by itself here.
//
// What is read: dot reads exactly n floats of each input; rows and floats exactly the n0 / 2 or n0 bytes of a row's codes
// (unaligned loads of 16), its `groups` small scales (and offsets) and its `blocks` floats (and theirs), and the table's
// 16 values; sums whole lines of 64 bytes (aligned loads of 16: the codes must be 16-byte aligned, the form says 64), the
// 32 bytes of scales and the 4 halves of a block of 8 lines. Nothing reads past the end of what the forms describe, so
// no padding is relied on.
#include "cpu_kernels.hpp"

#include <cstring>
#include <immintrin.h>

#if defined(_MSC_VER)
#pragma fp_contract(off)
#endif
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

#if defined(_MSC_VER) && !defined(__clang__)
#define ISTOS_INLINE __forceinline
#define ISTOS_APART __declspec(noinline)
#else
#define ISTOS_INLINE inline __attribute__((always_inline))
#define ISTOS_APART __attribute__((noinline))
#endif

namespace any::cpu {
namespace {

// Sixteen running sums to one number: i and i + 8, then i and i + 4, i + 2, i + 1.
inline float fold(__m256 lo, __m256 hi) {
    const __m256 eight = _mm256_add_ps(lo, hi);
    __m128 v = _mm_add_ps(_mm256_castps256_ps128(eight), _mm256_extractf128_ps(eight, 1));
    v = _mm_add_ps(v, _mm_movehl_ps(v, v));
    return _mm_cvtss_f32(_mm_add_ss(v, _mm_shuffle_ps(v, v, 1)));
}

// A result that is not a number is given as the one quiet NaN 0x7fc00000, in all three sets of kernels. Which of two NaNs
// an instruction passes on depends on the order of its operands, which a compiler chooses, so the sets would otherwise
// differ in the sign and the payload (an input NaN meeting the NaN that infinity times zero makes).
inline float settled(float y) {
    uint32_t bits;
    std::memcpy(&bits, &y, 4);
    if ((bits & 0x7fffffffu) > 0x7f800000u) { bits = 0x7fc00000u; std::memcpy(&y, &bits, 4); }
    return y;
}

// The same for eight numbers.
inline __m256 settled(__m256 y) {
    return _mm256_blendv_ps(y, _mm256_castsi256_ps(_mm256_set1_epi32(0x7fc00000)), _mm256_cmp_ps(y, y, _CMP_UNORD_Q));
}

alignas(32) const int32_t kFirst[16] = {-1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0};
// The first n of eight elements, n from 0 to 8.
inline __m256i first(size_t n) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(kFirst + 8 - n)); }

// One step of eight sums for the first n elements only. The other sums are left as they are, not given a product of
// zeros: a sum can be -0 (a product that rounds to -0 added to +0 fused), and -0 + 0 would make it +0.
inline __m256 step_some(const float* a, const float* b, size_t n, __m256 sum) {
    const __m256i some = first(n);
    const __m256 next = _mm256_fmadd_ps(_mm256_maskload_ps(a, some), _mm256_maskload_ps(b, some), sum);
    return _mm256_blendv_ps(sum, next, _mm256_castsi256_ps(some));
}

float dot(const float* a, const float* b, size_t n) {
    __m256 lo = _mm256_setzero_ps(), hi = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        lo = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), lo);
        hi = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), hi);
    }
    const size_t rest = n - i;
    if (rest >= 8) {
        lo = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), lo);
        if (rest > 8) hi = step_some(a + i + 8, b + i + 8, rest - 8, hi);
    } else if (rest) lo = step_some(a + i, b + i, rest, lo);
    return settled(fold(lo, hi));
}

// Eight weights by their codes, from the table's two halves: bits 0 to 2 of a code choose within a half, bit 3 the half.
// Higher bits of `code` are ignored.
ISTOS_INLINE __m256 weights(__m256i code, __m256 low, __m256 high) {
    return _mm256_blendv_ps(_mm256_permutevar8x32_ps(low, code), _mm256_permutevar8x32_ps(high, code),
                            _mm256_castsi256_ps(_mm256_slli_epi32(code, 28)));
}
// The same where the table's second half is its first negated bit for bit: one lookup, bit 3 flips the sign.
ISTOS_INLINE __m256 weights_mirrored(__m256i code, __m256 low) {
    const __m256i sign = _mm256_slli_epi32(_mm256_srli_epi32(code, 3), 31);
    return _mm256_xor_ps(_mm256_permutevar8x32_ps(low, code), _mm256_castsi256_ps(sign));
}

// d * scale[s] of both halves of a block's 8 lines of 4 streams: lo[4 * line + stream] and hi. q is the block's 32 bytes
// of scales, d its 4 halves.
ISTOS_APART void block_scales(const Values& values, const uint8_t* q, const uint16_t* d, float* lo, float* hi) {
    const __m256 s_low = _mm256_loadu_ps(values.scale), s_high = _mm256_loadu_ps(values.scale + 8);
    const __m128 four = _mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(d)));
    const __m256 whole = _mm256_set_m128(four, four);
    for (uint32_t part = 0; part < 4; ++part) {
        const __m256i at = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q + 8 * part)));
        _mm256_store_ps(lo + 8 * part, _mm256_mul_ps(weights(at, s_low, s_high), whole));
        _mm256_store_ps(hi + 8 * part, _mm256_mul_ps(weights(_mm256_srli_epi32(at, 4), s_low, s_high), whole));
    }
}

// One line of one stream: its 16 bytes of codes c, the line's 32 inputs x, l and h the line's d * scale of the two
// halves, a and b the stream's sums 0 to 7 and 8 to 15.
template <bool Mirrored>
ISTOS_INLINE void stream_line(const uint8_t* c, const float* x, const float* l_at, const float* h_at, __m256 v_low, __m256 v_high, __m256& a, __m256& b) {
    const __m128i bytes = _mm_load_si128(reinterpret_cast<const __m128i*>(c));
    const __m256i c0 = _mm256_cvtepu8_epi32(bytes), c1 = _mm256_cvtepu8_epi32(_mm_unpackhi_epi64(bytes, bytes));
    const __m256i c2 = _mm256_srli_epi32(c0, 4), c3 = _mm256_srli_epi32(c1, 4);
    const __m256 l = _mm256_broadcast_ss(l_at), h = _mm256_broadcast_ss(h_at);
    const __m256 w0 = Mirrored ? weights_mirrored(c0, v_low) : weights(c0, v_low, v_high);
    const __m256 w1 = Mirrored ? weights_mirrored(c1, v_low) : weights(c1, v_low, v_high);
    const __m256 w2 = Mirrored ? weights_mirrored(c2, v_low) : weights(c2, v_low, v_high);
    const __m256 w3 = Mirrored ? weights_mirrored(c3, v_low) : weights(c3, v_low, v_high);
    a = _mm256_fmadd_ps(_mm256_mul_ps(w0, _mm256_loadu_ps(x)), l, a);
    b = _mm256_fmadd_ps(_mm256_mul_ps(w1, _mm256_loadu_ps(x + 8)), l, b);
    a = _mm256_fmadd_ps(_mm256_mul_ps(w2, _mm256_loadu_ps(x + 16)), h, a);
    b = _mm256_fmadd_ps(_mm256_mul_ps(w3, _mm256_loadu_ps(x + 24)), h, b);
}

// Eight lines of the streams k and k + 1: c the block's codes, x its inputs, a and b the four streams' sums. Two streams
// at a time and a function of its own, so that four sums, the table and what a line needs fit the sixteen registers: a
// sum kept in memory waits for its store at every step. The block's codes are read again for the other two streams,
// from the nearest cache.
template <bool Mirrored>
ISTOS_APART void block_pair(const uint8_t* c, const float* x, const float* lo, const float* hi, uint32_t k, const Values& values, __m256* a, __m256* b) {
    const __m256 v_low = _mm256_loadu_ps(values.value), v_high = _mm256_loadu_ps(values.value + 8);
    __m256 a0 = a[k], b0 = b[k], a1 = a[k + 1], b1 = b[k + 1];
    c += 16 * k, lo += k, hi += k;
    for (uint32_t line = 0; line < 8; ++line, c += 64, x += 32, lo += 4, hi += 4) {
        stream_line<Mirrored>(c, x, lo, hi, v_low, v_high, a0, b0);
        stream_line<Mirrored>(c + 16, x, lo + 1, hi + 1, v_low, v_high, a1, b1);
    }
    a[k] = a0, b[k] = b0, a[k + 1] = a1, b[k + 1] = b1;
}

template <bool Mirrored>
inline void sums_as(const Strips& m, const float* x, float* out, uint32_t from, uint32_t to) {
    for (uint32_t s = from; s < to; ++s) {
        const uint8_t *c = m.codes + size_t(s) * m.lines * 64, *q = m.scales + size_t(s) * m.lines * 4;
        const uint16_t* d = m.d + size_t(s) * (m.lines / 8) * 4;
        __m256 a[4], b[4];   // sums 0 to 7 and 8 to 15 of each stream
        for (uint32_t k = 0; k < 4; ++k) a[k] = b[k] = _mm256_setzero_ps();
        for (uint32_t block = 0; block < m.lines; block += 8, c += 512, q += 32, d += 4) {
            alignas(32) float lo[32], hi[32];
            block_scales(*m.values, q, d, lo, hi);
            block_pair<Mirrored>(c, x + size_t(block) * 32, lo, hi, 0, *m.values, a, b);
            block_pair<Mirrored>(c, x + size_t(block) * 32, lo, hi, 2, *m.values, a, b);
        }
        for (uint32_t k = 0; k < 4; ++k) out[4 * size_t(s) + k] = settled(fold(a[k], b[k]));
    }
}

void sums(const Strips& m, const float* x, float* out, uint32_t from, uint32_t to) {
    // The packer's tables are mirrored (cpu_kernels.hpp); any other table takes the two lookups, with the same bits as
    // the plain kernels.
    const __m256i low = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(m.values->value));
    const __m256i high = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(m.values->value + 8));
    const __m256i same = _mm256_cmpeq_epi32(_mm256_xor_si256(low, _mm256_set1_epi32(int(0x80000000u))), high);
    if (_mm256_movemask_epi8(same) == -1) sums_as<true>(m, x, out, from, to);
    else sums_as<false>(m, x, out, from, to);
}

alignas(32) const int32_t kTwice[8] = {0, 0, 1, 1, 2, 2, 3, 3};

// a (or b) of the n groups (1 to 8) from g on of a row, g a multiple of 8: d[group / each] * float(s[group]), one rounded
// product each. s and d are the row's small scales and its blocks' floats. Elements from n on are zero. Reads the n
// bytes of s and the floats of those groups' blocks, no more.
ISTOS_INLINE __m256 group_floats(const int8_t* s, const float* d, uint32_t each, size_t g, size_t n) {
    if (n == 8 && (each == 16 || each == 2)) {
        const __m256 small = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(s + g))));
        const __m256 whole = each == 16 ? _mm256_broadcast_ss(d + g / 16)   // the 8 groups are half a block
                                        : _mm256_permutevar8x32_ps(_mm256_castps128_ps256(_mm_loadu_ps(d + g / 2)),
                                                                   _mm256_load_si256(reinterpret_cast<const __m256i*>(kTwice)));
        return _mm256_mul_ps(whole, small);
    }
    alignas(32) float f[8] = {};
    for (size_t k = 0; k < n; ++k) f[k] = d[(g + k) / each] * float(s[g + k]);
    return _mm256_load_ps(f);
}

// Sixteen signed bytes as floats: the first eight and the others.
ISTOS_INLINE __m256 floats_low(__m128i bytes) { return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes)); }
ISTOS_INLINE __m256 floats_high(__m128i bytes) { return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(bytes, 8))); }

// Two groups of 16 in 4-bit codes, 16 bytes at q, as their values: weight j of the first group in byte j of g0, of the
// second in g1 (weight 2i is the low half of byte i). With a table the codes go through its 16 values.
template <bool Table>
ISTOS_INLINE void pair_values(const uint8_t* q, __m128i table, __m128i& g0, __m128i& g1) {
    const __m128i half = _mm_set1_epi8(15);
    const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q));
    const __m128i low = _mm_and_si128(bytes, half), high = _mm_and_si128(_mm_srli_epi16(bytes, 4), half);
    g0 = _mm_unpacklo_epi8(low, high), g1 = _mm_unpackhi_epi8(low, high);
    if constexpr (Table) g0 = _mm_shuffle_epi8(table, g0), g1 = _mm_shuffle_epi8(table, g1);
}

// How a matrix's codes are read: signed bytes, 4-bit codes that are their own values, 4-bit codes into the table.
enum : int { kBytes = 0, kHalves = 1, kTable = 2 };

// The two groups of 16 from weight `at` of one row (q its codes, a_at their two a) times W inputs: the codes become
// floats once and meet each input. lo and hi are the W results' sums 0 to 7 and 8 to 15.
template <int W, int Kind>
ISTOS_INLINE void pair_step(const uint8_t* q, const float* a_at, const float* const* x, size_t at, __m128i table, __m256* lo, __m256* hi) {
    __m128i g0, g1;
    if constexpr (Kind == kBytes) {
        g0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q + at));
        g1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q + at + 16));
    } else pair_values<Kind == kTable>(q + at / 2, table, g0, g1);
    const __m256 f0 = floats_low(g0), f1 = floats_high(g0), f2 = floats_low(g1), f3 = floats_high(g1);
    const __m256 a0 = _mm256_broadcast_ss(a_at), a1 = _mm256_broadcast_ss(a_at + 1);
    for (int t = 0; t < W; ++t) {
        lo[t] = _mm256_fmadd_ps(_mm256_mul_ps(f0, _mm256_loadu_ps(x[t] + at)), a0, lo[t]);
        hi[t] = _mm256_fmadd_ps(_mm256_mul_ps(f1, _mm256_loadu_ps(x[t] + at + 8)), a0, hi[t]);
        lo[t] = _mm256_fmadd_ps(_mm256_mul_ps(f2, _mm256_loadu_ps(x[t] + at + 16)), a1, lo[t]);
        hi[t] = _mm256_fmadd_ps(_mm256_mul_ps(f3, _mm256_loadu_ps(x[t] + at + 24)), a1, hi[t]);
    }
}

// dot(b of row r, sx, groups) as the plain kernels give it, b made eight groups at a time as it is read. Groups 16k to
// 16k + 7 go to the sums 0 to 7 and the next eight to the others; where a row ends inside eight, the sums past its end
// are left as they are (see step_some).
ISTOS_APART float offsets(const Codes& m, uint32_t r, const float* sx) {
    const int8_t* sb = m.sb + size_t(r) * m.groups;
    const float* dm = m.dm + size_t(r) * m.blocks;
    __m256 sum[2] = {_mm256_setzero_ps(), _mm256_setzero_ps()};
    for (size_t g = 0; g < m.groups; g += 8) {
        const size_t n = m.groups - g < 8 ? m.groups - g : 8;
        const __m256 b = group_floats(sb, dm, m.each, g, n);
        __m256& to = sum[(g >> 3) & 1];
        if (n == 8) to = _mm256_fmadd_ps(b, _mm256_loadu_ps(sx + g), to);
        else {
            const __m256i some = first(n);
            to = _mm256_blendv_ps(to, _mm256_fmadd_ps(b, _mm256_maskload_ps(sx + g, some), to), _mm256_castsi256_ps(some));
        }
    }
    return settled(fold(sum[0], sum[1]));
}

// Row r times W inputs (1 to 4, so that the sums stay in registers), into out[t]. Eight groups at a time: the row's a
// for them is made from its scales and kept on the stack, then their codes are read. A row has an even number of groups
// (n0 is a multiple of 32).
//
// One row at a time, its streams read in order. Rows side by side were measured (two and four, one input, rows of 2048):
// no faster in 4-bit codes, 12 to 20% faster in bytes for a matrix inside the cache, and 15 to 30% slower in both for one
// far outside it, where the rows of a matrix are read. A row's sums wait on each other from a group to the next, which
// bounds one row near four weights a cycle; memory bounds the threads of a product well below that.
template <int W, int Kind>
inline void row_words(const Codes& m, const float* const* x, const float* const* sx, float* out, uint32_t r) {
    const uint8_t* q = m.q + size_t(r) * m.stride;
    const int8_t* sa = m.sa + size_t(r) * m.groups;
    const float* d = m.d + size_t(r) * m.blocks;
    __m256 lo[W], hi[W];
    for (int t = 0; t < W; ++t) lo[t] = hi[t] = _mm256_setzero_ps();
    const __m128i table = Kind == kTable ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(m.values)) : _mm_setzero_si128();
    const uint32_t each = m.each;
    const size_t groups = m.groups;
    for (size_t g = 0; g < groups; g += 8) {
        const size_t n = groups - g < 8 ? groups - g : 8;
        alignas(32) float a[8];
        _mm256_store_ps(a, group_floats(sa, d, each, g, n));
        for (size_t k = 0; k < n; k += 2) pair_step<W, Kind>(q, a + k, x, 16 * (g + k), table, lo, hi);
    }
    for (int t = 0; t < W; ++t) {
        float y = fold(lo[t], hi[t]);
        if (m.sb) y = y + offsets(m, r, sx[t]);
        out[t] = settled(y);
    }
}

// The rows from..to times W inputs (1 to 4), into out[(r - from) * step + t].
template <int W, int Kind>
inline void rows_words(const Codes& m, const float* const* x, const float* const* sx, float* out, size_t step, uint32_t from, uint32_t to) {
    for (uint32_t r = from; r < to; ++r) row_words<W, Kind>(m, x, sx, out + size_t(r - from) * step, r);
}

template <int Kind>
inline void rows_as(const Codes& m, const float* const* x, const float* const* sx, uint32_t words, float* out, uint32_t from, uint32_t to) {
    // More than 4 inputs go in two passes over the rows, each within the registers.
    for (uint32_t t = 0; t < words;) {
        const uint32_t w = words - t > 4 ? 4 : words - t;
        const float* const* xs = x + t;
        const float* const* ss = sx ? sx + t : nullptr;
        switch (w) {
            case 1: rows_words<1, Kind>(m, xs, ss, out + t, words, from, to); break;
            case 2: rows_words<2, Kind>(m, xs, ss, out + t, words, from, to); break;
            case 3: rows_words<3, Kind>(m, xs, ss, out + t, words, from, to); break;
            default: rows_words<4, Kind>(m, xs, ss, out + t, words, from, to); break;
        }
        t += w;
    }
}

void rows(const Codes& m, const float* const* x, const float* const* sx, uint32_t words, float* out, uint32_t from, uint32_t to) {
    if (m.bits != 4) rows_as<kBytes>(m, x, sx, words, out, from, to);
    else if (m.values) rows_as<kTable>(m, x, sx, words, out, from, to);
    else rows_as<kHalves>(m, x, sx, words, out, from, to);
}

// Sixteen weights from their values f0 and f1, the group's a and, where there are offsets, its b.
ISTOS_INLINE void group_out(__m256 f0, __m256 f1, const float* a_at, const float* b_at, float* out) {
    const __m256 a = _mm256_broadcast_ss(a_at);
    __m256 p0 = _mm256_mul_ps(f0, a), p1 = _mm256_mul_ps(f1, a);
    if (b_at) {   // without offsets nothing is added: a product of -0 stays -0
        const __m256 b = _mm256_broadcast_ss(b_at);
        p0 = _mm256_add_ps(p0, b);
        p1 = _mm256_add_ps(p1, b);
    }
    _mm256_storeu_ps(out, settled(p0));
    _mm256_storeu_ps(out + 8, settled(p1));
}

void floats(const Codes& m, uint32_t r, float* out) {
    const uint8_t* q = m.q + size_t(r) * m.stride;
    const int8_t *sa = m.sa + size_t(r) * m.groups, *sb = m.sb ? m.sb + size_t(r) * m.groups : nullptr;
    const float *d = m.d + size_t(r) * m.blocks, *dm = sb ? m.dm + size_t(r) * m.blocks : nullptr;
    const __m128i table = m.bits == 4 && m.values ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(m.values)) : _mm_setzero_si128();
    for (size_t g = 0; g < m.groups; g += 8) {
        const size_t n = m.groups - g < 8 ? m.groups - g : 8;
        alignas(32) float a[8], b[8];
        _mm256_store_ps(a, group_floats(sa, d, m.each, g, n));
        if (sb) _mm256_store_ps(b, group_floats(sb, dm, m.each, g, n));
        for (size_t k = 0; k < n; k += 2) {
            const size_t at = 16 * (g + k);
            __m128i g0, g1;
            if (m.bits != 4) {
                g0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q + at));
                g1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q + at + 16));
            } else if (m.values) pair_values<true>(q + at / 2, table, g0, g1);
            else pair_values<false>(q + at / 2, table, g0, g1);
            group_out(floats_low(g0), floats_high(g0), a + k, sb ? b + k : nullptr, out + at);
            group_out(floats_low(g1), floats_high(g1), a + k + 1, sb ? b + k + 1 : nullptr, out + at + 16);
        }
    }
}

// A group's sum is sixteen additions one after the other, each rounded: nothing to do eight at a time within a group.
// The groups do not wait on each other, and a row has few of them next to its weights.
void group_sums(const float* x, uint32_t groups, float* sx) {
    for (uint32_t g = 0; g < groups; ++g) {
        const float* at = x + size_t(g) * 16;
        __m128 s = _mm_load_ss(at);
        for (int j = 1; j < 16; ++j) s = _mm_add_ss(s, _mm_load_ss(at + j));
        _mm_store_ss(sx + g, s);
    }
}

// The loops between the products. Lengths that sixteen does not divide are rare and go to the plain kernels.
float blend(float* state, const float* own, float open, const float* more, float shared, size_t n) {
    if (n % 16) return scalar_kernels.blend(state, own, open, more, shared, n);
    __m256 q[2] = {_mm256_setzero_ps(), _mm256_setzero_ps()};
    const __m256 a = _mm256_set1_ps(open), b = _mm256_set1_ps(shared);
    for (size_t i = 0; i < n; i += 16) for (int h = 0; h < 2; ++h) {
        const size_t at = i + 8 * h;
        __m256 v = _mm256_add_ps(_mm256_loadu_ps(state + at), _mm256_mul_ps(a, _mm256_loadu_ps(own + at)));
        if (more) v = _mm256_add_ps(v, _mm256_mul_ps(b, _mm256_loadu_ps(more + at)));
        _mm256_storeu_ps(state + at, v);
        q[h] = _mm256_add_ps(q[h], _mm256_mul_ps(v, v));
    }
    return fold(q[0], q[1]);
}

void scaled(const float* x, float scale, const float* w, float* out, uint16_t* halves, size_t n) {
    if (n % 16) return scalar_kernels.scaled(x, scale, w, out, halves, n);
    const __m256 by = _mm256_set1_ps(scale), top = _mm256_set1_ps(65504.0f), low = _mm256_set1_ps(-65504.0f), part = _mm256_set1_ps(1.0f / 32.0f);
    const __m256i whole = _mm256_set1_epi32(0x7f800000), up = _mm256_set1_epi32(0x1000), cut = _mm256_set1_epi32(int(0xffffe000u));
    for (size_t i = 0; i < n; i += 8) {
        const __m256 v = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(x + i), by), _mm256_loadu_ps(w + i));
        _mm256_storeu_ps(out + i, v);
        if (!halves) continue;
        const __m256i odd = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(v), whole), whole);
        const __m256 c = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(v, part), low), top);
        const __m256i bits = _mm256_and_si256(_mm256_add_epi32(_mm256_castps_si256(c), up), cut);
        const __m128i h = _mm256_cvtps_ph(_mm256_castsi256_ps(bits), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m128i which = _mm_packs_epi32(_mm256_castsi256_si128(odd), _mm256_extracti128_si256(odd, 1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(halves + i), _mm_blendv_epi8(h, _mm_set1_epi16(0x7e00), which));
    }
}

void decay(float* s, float keep, const float* k, const float* q, size_t n, float* known, float* said) {
    if (n % 16) return scalar_kernels.decay(s, keep, k, q, n, known, said);
    __m256 a[2] = {_mm256_setzero_ps(), _mm256_setzero_ps()}, b[2] = {_mm256_setzero_ps(), _mm256_setzero_ps()};
    const __m256 by = _mm256_set1_ps(keep);
    for (size_t i = 0; i < n; i += 16) for (int h = 0; h < 2; ++h) {
        const size_t at = i + 8 * h;
        const __m256 v = _mm256_mul_ps(_mm256_loadu_ps(s + at), by);
        _mm256_storeu_ps(s + at, v);
        a[h] = _mm256_add_ps(a[h], _mm256_mul_ps(v, _mm256_loadu_ps(k + at)));
        b[h] = _mm256_add_ps(b[h], _mm256_mul_ps(v, _mm256_loadu_ps(q + at)));
    }
    *known = fold(a[0], a[1]);
    *said = fold(b[0], b[1]);
}

void add(float* s, float step, const float* k, size_t n) {
    if (n % 16) return scalar_kernels.add(s, step, k, n);
    const __m256 by = _mm256_set1_ps(step);
    for (size_t i = 0; i < n; i += 8) _mm256_storeu_ps(s + i, _mm256_add_ps(_mm256_loadu_ps(s + i), _mm256_mul_ps(by, _mm256_loadu_ps(k + i))));
}

// A group of 32 weights at a time, the look-ups as gathers, where that is faster than one after another: 2.1 against 2.8 ns a group of
// IQ3_S, 1.4 against 1.6 of IQ2_S, but 2.8 against 1.7 of IQ3_XXS and 2.2 against 1.2 of IQ2_XXS (MEASURED, 9800X3D, one thread).
void unpack(const Grids& t, Form form, const uint8_t* p, uint32_t blocks, size_t block_bytes, uint8_t* codes) {
    if (form != Form::iq3_s && form != Form::iq2_s) return scalar_kernels.unpack(t, form, p, blocks, block_bytes, codes);
    const auto word = [](const uint8_t* q) { int v; std::memcpy(&v, q, 4); return v; };
    const __m256i spread = _mm256_set_epi64x(0x0303030303030303, 0x0202020202020202, 0x0101010101010101, 0), bit = _mm256_set1_epi64x(int64_t(0x8040201008040201));
    const auto put = [&](__m256i v, int negative, uint8_t* to) {
        const __m256i mine = _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(negative), spread), bit);
        v = _mm256_or_si256(v, _mm256_and_si256(_mm256_cmpeq_epi8(mine, bit), _mm256_set1_epi8(8)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(to), _mm_or_si128(_mm256_castsi256_si128(v), _mm_slli_epi16(_mm256_extracti128_si256(v, 1), 4)));   // no code is above 15
    };
    if (form == Form::iq3_s) {
        for (; blocks; --blocks, p += block_bytes) for (uint32_t g = 0; g < 8; ++g, codes += 64) {
            const __m256i high = _mm256_and_si256(_mm256_sllv_epi32(_mm256_set1_epi32(p[66 + g]), _mm256_setr_epi32(8, 7, 6, 5, 4, 3, 2, 1)), _mm256_set1_epi32(256));
            const __m256i i = _mm256_or_si256(high, _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p + 2 + 8 * g))));
            put(_mm256_i32gather_epi32(reinterpret_cast<const int*>(t.iq3_s), i, 4), word(p + 74 + 4 * g), codes);
        }
        return;
    }
    for (; blocks; --blocks, p += block_bytes) for (uint32_t g = 0; g < 8; ++g, codes += 64) {
        const __m128i high = _mm_and_si128(_mm_srlv_epi32(_mm_set1_epi32(int(p[66 + g]) << 8), _mm_setr_epi32(0, 2, 4, 6)), _mm_set1_epi32(0x300));
        const __m128i i = _mm_or_si128(high, _mm_cvtepu8_epi32(_mm_cvtsi32_si128(word(p + 2 + 4 * g))));
        put(_mm256_i32gather_epi64(reinterpret_cast<const long long*>(t.iq2_s), i, 8), word(p + 34 + 4 * g), codes);
    }
}

}  // namespace

const Kernels avx2_kernels = {"avx2", unpack, dot, sums, rows, floats, group_sums, blend, scaled, decay, add};

}  // namespace any::cpu
