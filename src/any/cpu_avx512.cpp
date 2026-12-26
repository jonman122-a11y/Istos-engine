// The processor's kernels for AVX-512 (F, BW, DQ, VL), compiled with /arch:AVX512 (cpu_kernels.hpp).
//
// Every result has exactly the bits of cpu_scalar.cpp: the sixteen running sums of a row are one register, a fused step is
// one VFMADD, and the sums fold in the header's order. A row's sums depend on the step before, so a single row runs at the
// latency of the fused step; the kernels below therefore advance several rows (or strips, or words) side by side, each with
// its own sums in its own order.
//
// Nothing here reads past what the header names: n0 / 2 or n0 bytes of a row's codes, its `groups` small scales and
// `blocks` floats, the 16 values of a table, n0 floats of an input, `lines` lines of a strip. A length that is not a
// multiple of 16 is read under a mask, which touches no byte outside it.
#include "cpu_kernels.hpp"

#include <cstring>
#include <immintrin.h>

// A product and a sum that the kernels keep apart (Kernels::floats) must not be fused by the compiler: with /fp:contract
// or /fp:fast it would be, and the weights would differ in the last bit from the plain kernels' (MEASURED 2026-12-24).
#if defined(_MSC_VER)
#pragma fp_contract(off)
#endif
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

// The helpers of the rows' loop must be part of it: a call there (which preferring size, at the end of this file, would
// make) puts the sums in memory across it.
#if defined(_MSC_VER) && !defined(__clang__)
#define ISTOS_INLINE __forceinline
#else
#define ISTOS_INLINE inline __attribute__((always_inline))
#endif

namespace any::cpu {
namespace {

// Sixteen running sums to one number: i and i + 8, then i and i + 4, i + 2, i + 1.
inline float total(__m512 s) {
    const __m256 eight = _mm256_add_ps(_mm512_castps512_ps256(s), _mm512_extractf32x8_ps(s, 1));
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

// The same for sixteen numbers.
inline __m512 settled(__m512 y) {
    return _mm512_mask_mov_ps(y, _mm512_cmp_ps_mask(y, y, _CMP_UNORD_Q), _mm512_castsi512_ps(_mm512_set1_epi32(0x7fc00000)));
}

// The mask of the elements left at i of n, at most 16.
inline __mmask16 rest(size_t i, size_t n) { return n - i >= 16 ? __mmask16(0xffff) : __mmask16((1u << (n - i)) - 1u); }

float dot(const float* a, const float* b, size_t n) {
    __m512 s = _mm512_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= n; i += 16) s = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), s);
    if (i < n) {   // the sums past the end keep their value
        const __mmask16 k = rest(i, n);
        s = _mm512_mask3_fmadd_ps(_mm512_maskz_loadu_ps(k, a + i), _mm512_maskz_loadu_ps(k, b + i), s, k);
    }
    return settled(total(s));
}

// One strip at a time: its four streams already overlap, and two strips side by side were no faster (MEASURED 2026-12-24).
void sums(const Strips& m, const float* x, float* out, uint32_t from, uint32_t to) {
    const __m512 values = _mm512_loadu_ps(m.values->value), scale = _mm512_loadu_ps(m.values->scale);
    for (uint32_t s = from; s < to; ++s) {
        const uint8_t *c = m.codes + size_t(s) * m.lines * 64, *q = m.scales + size_t(s) * m.lines * 4;
        const uint16_t* d = m.d + size_t(s) * (m.lines / 8) * 4;
        __m512 a0 = _mm512_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
        for (uint32_t b = 0; b < m.lines; b += 8, q += 32, d += 4) {
            alignas(64) float lo[32], hi[32];   // d * scale[s] of the block's 8 lines, 4 streams each, the table's factor first
            const __m512 whole = _mm512_broadcast_f32x4(_mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(d))));
            for (uint32_t half = 0; half < 2; ++half) {
                // a permute reads the low 4 bits of its index, so the low half of a byte needs no mask
                const __m512i at = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q + 16 * half)));
                _mm512_store_ps(lo + 16 * half, _mm512_mul_ps(_mm512_permutexvar_ps(at, scale), whole));
                _mm512_store_ps(hi + 16 * half, _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(at, 4), scale), whole));
            }
            for (uint32_t g = 0; g < 8; ++g, c += 64) {
                _mm_prefetch(reinterpret_cast<const char*>(c) + 1024, _MM_HINT_T0);
                const __m512 first = _mm512_loadu_ps(x + size_t(b + g) * 32), second = _mm512_loadu_ps(x + size_t(b + g) * 32 + 16);
#define ISTOS_STREAM(k)                                                                                                       \
    {                                                                                                                         \
        const __m512i code = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(c + 16 * k)));               \
        a##k = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_permutexvar_ps(code, values), first), _mm512_set1_ps(lo[4 * g + k]), a##k); \
        a##k = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(code, 4), values), second), _mm512_set1_ps(hi[4 * g + k]), a##k); \
    }
                ISTOS_STREAM(0) ISTOS_STREAM(1) ISTOS_STREAM(2) ISTOS_STREAM(3)
            }
        }
        out[4 * size_t(s)] = settled(total(a0));
        out[4 * size_t(s) + 1] = settled(total(a1));
        out[4 * size_t(s) + 2] = settled(total(a2));
        out[4 * size_t(s) + 3] = settled(total(a3));
    }
}

// a (or b) of the sixteen groups from group j of a row: scale[block] * float(small[group]), one rounded product each. The
// lanes past the row's last group are 0; nothing past `groups` bytes or the row's blocks is read.
ISTOS_INLINE __m512 factors(const float* scale, const int8_t* small, size_t j, size_t groups, uint32_t each) {
    const __mmask16 k = rest(j, groups);
    const __m512 f = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_maskz_loadu_epi8(k, small + j)));
    __m512 d;
    if (each == 16) d = _mm512_set1_ps(scale[j / 16]);
    else if (each == 2) {   // eight blocks, each one twice
        const size_t left = groups - j >= 16 ? 8 : (groups - j) / 2;
        const __m512 eight = _mm512_castps256_ps512(_mm256_maskz_loadu_ps(__mmask8((1u << left) - 1u), scale + j / 2));
        d = _mm512_permutexvar_ps(_mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7), eight);
    } else {
        alignas(64) float w[16];   // no call here, not even one to clear it (ISTOS_INLINE)
        for (size_t i = 0; i < 16; ++i) w[i] = j + i < groups ? scale[(j + i) / each] : 0.0f;
        d = _mm512_load_ps(w);
    }
    return _mm512_mul_ps(d, f);
}

// The values of the sixteen 4-bit codes as floats: the table, or 0 to 15 where there is none.
ISTOS_INLINE __m512 table(const Codes& m) {
    if (m.values) return _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(m.values))));
    return _mm512_setr_ps(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
}

// A group of 16 weights in 4-bit codes, 8 bytes, as floats. Byte i widened to 64 bits and joined with itself 28 bits up
// has its low half in the low 4 bits of lane 2i and its high half in those of lane 2i + 1, and a permute reads only the
// low 4 bits of its index.
ISTOS_INLINE __m512 four(const uint8_t* p, __m512 values) {
    const __m512i z = _mm512_cvtepu8_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p)));
    return _mm512_permutexvar_ps(_mm512_or_si512(z, _mm512_slli_epi64(z, 28)), values);
}

// A group of 16 weights in signed bytes as floats.
ISTOS_INLINE __m512 eight(const uint8_t* p) {
    return _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))));
}

// R rows from row r times W inputs (R up to 8, W up to 8, R W up to 16): R W sets of sixteen sums. Four says the codes are
// of 4 bits. A group's codes become floats once for all the inputs, and the rows' streams of codes advance together. a of
// sixteen groups is made at a time and kept on the stack. While sixteen groups are read, the same stretch of the next R
// rows is asked for (a prefetch reads nothing and cannot fault, also past the matrix): a row is too short a stream for
// the processor to follow by itself, and without this a matrix outside the caches ran at a fifth of the speed
// (MEASURED 2026-12-24: 4-bit rows of 2048, one word, 6.5 against 31 thousand million weights a second). The sums are
// named variables, s<row><word>, because the compiler keeps an array of them in memory and every step would then wait
// for a store; the macros below write out the 64 names and `if constexpr` drops those a shape does not have. For the same
// reason the loop over groups must not be unrolled (the end of this file) and must hold no call (ISTOS_INLINE).
#define ISTOS_WORDS(F, i) F(i, 0) F(i, 1) F(i, 2) F(i, 3) F(i, 4) F(i, 5) F(i, 6) F(i, 7)
#define ISTOS_ALL(F) ISTOS_WORDS(F, 0) ISTOS_WORDS(F, 1) ISTOS_WORDS(F, 2) ISTOS_WORDS(F, 3) ISTOS_WORDS(F, 4) ISTOS_WORDS(F, 5) ISTOS_WORDS(F, 6) ISTOS_WORDS(F, 7)
#define ISTOS_EIGHT(F) F(0) F(1) F(2) F(3) F(4) F(5) F(6) F(7)
template <int R, int W, bool Four>
inline void block(const Codes& m, const float* const* x, const float* const* sx, float* out, uint32_t r) {
    const uint8_t* q = m.q + size_t(r) * m.stride;
    const int8_t* sa = m.sa + size_t(r) * m.groups;
    const float* d = m.d + size_t(r) * m.blocks;
    const size_t stride = m.stride, groups = m.groups, blocks = m.blocks, wide = Four ? 8 : 16;
    const uint32_t each = m.each;
    const __m512 zero = _mm512_setzero_ps(), values = Four ? table(m) : zero;
    alignas(64) float a[8 * 16];
#define ISTOS_SUMS(i, t) __m512 s##i##t = zero;
    ISTOS_ALL(ISTOS_SUMS)
#define ISTOS_INPUT(t) const float* x##t = W > t ? x[t] : nullptr;
    ISTOS_EIGHT(ISTOS_INPUT)
    for (size_t j = 0; j < groups; j += 16) {
#define ISTOS_A(i) \
    if constexpr (R > i) _mm512_store_ps(a + 16 * i, factors(d + i * blocks, sa + i * groups, j, groups, each));
        ISTOS_EIGHT(ISTOS_A)
#define ISTOS_AHEAD(i)                                                                                                        \
    if constexpr (R > i) {                                                                                                    \
        const char* next = reinterpret_cast<const char*>(q) + (R + i) * stride + wide * j;                                    \
        _mm_prefetch(next, _MM_HINT_T0);                                                                                      \
        _mm_prefetch(next + 64, _MM_HINT_T0);                                                                                 \
        if constexpr (!Four) {                                                                                                \
            _mm_prefetch(next + 128, _MM_HINT_T0);                                                                            \
            _mm_prefetch(next + 192, _MM_HINT_T0);                                                                            \
        }                                                                                                                     \
    }
        ISTOS_EIGHT(ISTOS_AHEAD)
        const size_t end = groups - j >= 16 ? j + 16 : groups;
        for (size_t g = j; g < end; ++g) {
#define ISTOS_X(t) const __m512 v##t = W > t ? _mm512_loadu_ps(x##t + 16 * g) : zero;
            ISTOS_EIGHT(ISTOS_X)
#define ISTOS_Q(i)                                                                                                            \
    const __m512 f##i = R > i ? (Four ? four(q + i * stride + wide * g, values) : eight(q + i * stride + wide * g)) : zero;   \
    const __m512 a##i = R > i ? _mm512_set1_ps(a[16 * i + (g - j)]) : zero;
            ISTOS_EIGHT(ISTOS_Q)
#define ISTOS_STEP(i, t) \
    if constexpr (R > i && W > t) s##i##t = _mm512_fmadd_ps(_mm512_mul_ps(f##i, v##t), a##i, s##i##t);
            ISTOS_ALL(ISTOS_STEP)
        }
    }
    if (m.sb) {   // dot(b of the row, sx[t], groups) for the same rows and inputs, side by side, b made as it is read
        const int8_t* sb = m.sb + size_t(r) * m.groups;
        const float* dm = m.dm + size_t(r) * m.blocks;
#define ISTOS_GROUP_SUMS(t) const float* g##t = W > t ? sx[t] : nullptr;
        ISTOS_EIGHT(ISTOS_GROUP_SUMS)
#define ISTOS_DOTS(i, t) __m512 c##i##t = zero;
        ISTOS_ALL(ISTOS_DOTS)
        for (size_t j = 0; j < groups; j += 16) {
            const __mmask16 k = rest(j, groups);
#define ISTOS_SX(t) const __m512 w##t = W > t ? _mm512_maskz_loadu_ps(k, g##t + j) : zero;
            ISTOS_EIGHT(ISTOS_SX)
#define ISTOS_B(i) const __m512 b##i = R > i ? factors(dm + i * blocks, sb + i * groups, j, groups, each) : zero;
            ISTOS_EIGHT(ISTOS_B)
#define ISTOS_DOT(i, t) \
    if constexpr (R > i && W > t) c##i##t = _mm512_mask3_fmadd_ps(b##i, w##t, c##i##t, k);
            ISTOS_ALL(ISTOS_DOT)
        }
#define ISTOS_OUT_B(i, t) \
    if constexpr (R > i && W > t) out[i * W + t] = settled(total(s##i##t) + total(c##i##t));
        ISTOS_ALL(ISTOS_OUT_B)
    } else {
#define ISTOS_OUT(i, t) \
    if constexpr (R > i && W > t) out[i * W + t] = settled(total(s##i##t));
        ISTOS_ALL(ISTOS_OUT)
    }
}

template <int R, int W, bool Four>
void run(const Codes& m, const float* const* x, const float* const* sx, float* out, uint32_t from, uint32_t to) {
    uint32_t r = from;
    for (; r + R <= to; r += R, out += R * W) block<R, W, Four>(m, x, sx, out, r);
    for (; r < to; ++r, out += W) block<1, W, Four>(m, x, sx, out, r);
}

// How many rows go side by side for each number of words (MEASURED 2026-12-24, rows of 2048 in and out of the caches):
// more rows for few words, where a row's fused steps would wait for each other, and never more than 16 sets of sums.
template <bool Four>
void shape(const Codes& m, const float* const* x, const float* const* sx, uint32_t words, float* out, uint32_t from, uint32_t to) {
    switch (words) {
        case 1: run<4, 1, Four>(m, x, sx, out, from, to); break;
        case 2: run<4, 2, Four>(m, x, sx, out, from, to); break;
        case 3: run<4, 3, Four>(m, x, sx, out, from, to); break;
        case 4: run<4, 4, Four>(m, x, sx, out, from, to); break;
        case 5: run<3, 5, Four>(m, x, sx, out, from, to); break;
        case 6: run<2, 6, Four>(m, x, sx, out, from, to); break;
        case 7: run<2, 7, Four>(m, x, sx, out, from, to); break;
        case 8: run<2, 8, Four>(m, x, sx, out, from, to); break;
        default: break;   // the header allows 1 to 8
    }
}

void rows(const Codes& m, const float* const* x, const float* const* sx, uint32_t words, float* out, uint32_t from, uint32_t to) {
    if (m.bits == 4) shape<true>(m, x, sx, words, out, from, to);
    else shape<false>(m, x, sx, words, out, from, to);
}

void floats(const Codes& m, uint32_t r, float* out) {
    const uint8_t* q = m.q + size_t(r) * m.stride;
    const int8_t *sa = m.sa + size_t(r) * m.groups, *sb = m.sb ? m.sb + size_t(r) * m.groups : nullptr;
    const float *d = m.d + size_t(r) * m.blocks, *dm = sb ? m.dm + size_t(r) * m.blocks : nullptr;
    const bool codes = m.bits == 4;
    const size_t groups = m.groups;
    const __m512 values = codes ? table(m) : _mm512_setzero_ps();
    alignas(64) float a[16], b[16];
    for (size_t j = 0; j < groups; j += 16) {
        _mm512_store_ps(a, factors(d, sa, j, groups, m.each));
        if (sb) _mm512_store_ps(b, factors(dm, sb, j, groups, m.each));
        for (size_t g = j; g < groups && g < j + 16; ++g) {
            const __m512 f = codes ? four(q + 8 * g, values) : eight(q + 16 * g);
            const __m512 p = _mm512_mul_ps(f, _mm512_set1_ps(a[g - j]));
            // without offsets nothing is added: a product of -0 stays -0
            _mm512_storeu_ps(out + 16 * g, settled(sb ? _mm512_add_ps(p, _mm512_set1_ps(b[g - j])) : p));
        }
    }
}

// The order is one number after the other within a group, so a group is a chain of scalar additions; the groups are
// independent and the processor overlaps them.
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
    __m512 q = _mm512_setzero_ps();
    const __m512 a = _mm512_set1_ps(open), b = _mm512_set1_ps(shared);
    for (size_t i = 0; i < n; i += 16) {
        __m512 v = _mm512_add_ps(_mm512_loadu_ps(state + i), _mm512_mul_ps(a, _mm512_loadu_ps(own + i)));
        if (more) v = _mm512_add_ps(v, _mm512_mul_ps(b, _mm512_loadu_ps(more + i)));
        _mm512_storeu_ps(state + i, v);
        q = _mm512_add_ps(q, _mm512_mul_ps(v, v));
    }
    return total(q);
}

void scaled(const float* x, float scale, const float* w, float* out, uint16_t* halves, size_t n) {
    if (n % 16) return scalar_kernels.scaled(x, scale, w, out, halves, n);
    const __m512 by = _mm512_set1_ps(scale), top = _mm512_set1_ps(65504.0f), low = _mm512_set1_ps(-65504.0f), part = _mm512_set1_ps(1.0f / 32.0f);
    const __m512i whole = _mm512_set1_epi32(0x7f800000), up = _mm512_set1_epi32(0x1000), cut = _mm512_set1_epi32(int(0xffffe000u));
    for (size_t i = 0; i < n; i += 16) {
        const __m512 v = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(x + i), by), _mm512_loadu_ps(w + i));
        _mm512_storeu_ps(out + i, v);
        if (!halves) continue;
        const __mmask16 odd = _mm512_cmpeq_epi32_mask(_mm512_and_si512(_mm512_castps_si512(v), whole), whole);
        const __m512 c = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v, part), low), top);
        const __m512i bits = _mm512_and_si512(_mm512_add_epi32(_mm512_castps_si512(c), up), cut);
        const __m256i h = _mm512_cvtps_ph(_mm512_castsi512_ps(bits), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(halves + i), _mm256_mask_mov_epi16(h, odd, _mm256_set1_epi16(0x7e00)));
    }
}

void decay(float* s, float keep, const float* k, const float* q, size_t n, float* known, float* said) {
    if (n % 16) return scalar_kernels.decay(s, keep, k, q, n, known, said);
    __m512 a = _mm512_setzero_ps(), b = _mm512_setzero_ps();
    const __m512 by = _mm512_set1_ps(keep);
    for (size_t i = 0; i < n; i += 16) {
        const __m512 v = _mm512_mul_ps(_mm512_loadu_ps(s + i), by);
        _mm512_storeu_ps(s + i, v);
        a = _mm512_add_ps(a, _mm512_mul_ps(v, _mm512_loadu_ps(k + i)));
        b = _mm512_add_ps(b, _mm512_mul_ps(v, _mm512_loadu_ps(q + i)));
    }
    *known = total(a);
    *said = total(b);
}

void add(float* s, float step, const float* k, size_t n) {
    if (n % 16) return scalar_kernels.add(s, step, k, n);
    const __m512 by = _mm512_set1_ps(step);
    for (size_t i = 0; i < n; i += 16) _mm512_storeu_ps(s + i, _mm512_add_ps(_mm512_loadu_ps(s + i), _mm512_mul_ps(by, _mm512_loadu_ps(k + i))));
}

// Gathers of sixteen were not faster than those of eight (cpu_avx2.cpp): 2.6 and 2.1 ns for 32 weights of IQ3_S (MEASURED, 9800X3D).
void unpack(const Grids& t, Form form, const uint8_t* row, uint32_t blocks, size_t block_bytes, uint8_t* codes) { avx2_kernels.unpack(t, form, row, blocks, block_bytes, codes); }

}  // namespace

const Kernels avx512_kernels = {"avx512", unpack, dot, sums, rows, floats, group_sums, blend, scaled, decay, add};

}  // namespace any::cpu

// MSVC generates the templates above here, at the end of the file, with the options in force here. Preferring size keeps
// it from unrolling their loops four times, which leaves no registers for the sums: they would live in memory and every
// fused step would wait for a store (MEASURED 2026-12-24: rows of 2048 at 4 words, 6 against 15 thousand million weights
// a second). Keep this the last thing in the file, and measure again after touching it.
#if defined(_MSC_VER) && !defined(__clang__)
#pragma optimize("s", on)
#endif
