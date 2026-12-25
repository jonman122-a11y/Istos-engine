// The processor's kernels in plain C++ (cpu_kernels.hpp), and the choice among the three sets.
//
// These define every result to the last bit: cpu_avx2.cpp and cpu_avx512.cpp must give exactly these bits. A fused step is
// std::fma (one rounding of p * s + sum); every other product and sum is rounded by itself. This file is compiled without
// vector options, and the compiler must not fuse a product with a sum here by itself (the pragmas below; with GCC or clang
// also keep -ffp-contract=fast and -ffast-math away from it).
#include "cpu_kernels.hpp"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#if defined(_MSC_VER)
#include <intrin.h>
#pragma fp_contract(off)
#elif defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#endif
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

namespace any::cpu {
namespace {

// Sixteen running sums to one number: i and i + 8, then i and i + 4, i + 2, i + 1.
inline float fold(const float* s) {
    float e[8], f[4];
    for (int i = 0; i < 8; ++i) e[i] = s[i] + s[i + 8];
    for (int i = 0; i < 4; ++i) f[i] = e[i] + e[i + 4];
    const float a = f[0] + f[2], b = f[1] + f[3];
    return a + b;
}

// A half float as a float, exactly (every half is a float; a NaN keeps its payload and is made quiet, as VCVTPH2PS does).
inline float widen(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16, e = (h >> 10) & 31u;
    uint32_t m = h & 0x3ffu, bits;
    if (e == 31) bits = sign | 0x7f800000u | (m ? 0x00400000u : 0u) | m << 13;
    else if (e) bits = sign | (e + 112) << 23 | m << 13;
    else if (!m) bits = sign;
    else {
        uint32_t up = 0;   // a denormal half: shift its first set bit to the hidden place
        while (!(m & 0x400u)) { m <<= 1; ++up; }
        bits = sign | (113 - up) << 23 | (m & 0x3ffu) << 13;
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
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

float dot(const float* a, const float* b, size_t n) {
    float s[16] = {};
    for (size_t i = 0; i < n; ++i) s[i & 15] = std::fma(a[i], b[i], s[i & 15]);
    return settled(fold(s));
}

void sums(const Strips& m, const float* x, float* out, uint32_t from, uint32_t to) {
    const float *value = m.values->value, *scale = m.values->scale;
    for (uint32_t s = from; s < to; ++s) {
        const uint8_t *c = m.codes + size_t(s) * m.lines * 64, *q = m.scales + size_t(s) * m.lines * 4;
        const uint16_t* d = m.d + size_t(s) * (m.lines / 8) * 4;
        float a[4][16] = {};
        for (uint32_t line = 0; line < m.lines; ++line, c += 64, q += 4) {
            const float* at = x + size_t(line) * 32;
            for (uint32_t k = 0; k < 4; ++k) {
                const float whole = widen(d[(line / 8) * 4 + k]);
                const float lo = scale[q[k] & 15] * whole, hi = scale[q[k] >> 4] * whole;
                const uint8_t* code = c + 16 * k;
                for (uint32_t j = 0; j < 16; ++j) {
                    const float first = value[code[j] & 15] * at[j], second = value[code[j] >> 4] * at[j + 16];
                    a[k][j] = std::fma(first, lo, a[k][j]);
                    a[k][j] = std::fma(second, hi, a[k][j]);
                }
            }
        }
        for (uint32_t k = 0; k < 4; ++k) out[4 * size_t(s) + k] = settled(fold(a[k]));
    }
}

// Weight i of a row as its value: the 4-bit code (weight 2i in the low half of byte i, 2i + 1 in the high half) or the
// signed byte, through the table where there is one.
inline float value(const Codes& m, const uint8_t* q, size_t i) {
    if (m.bits != 4) return float(int8_t(q[i]));
    const uint32_t code = (q[i >> 1] >> (4 * (i & 1))) & 15u;
    return float(m.values ? int(m.values[code]) : int(code));
}

void rows(const Codes& m, const float* const* x, const float* const* sx, uint32_t words, float* out, uint32_t from, uint32_t to) {
    for (uint32_t r = from; r < to; ++r) {
        const uint8_t* q = m.q + size_t(r) * m.stride;
        const int8_t *sa = m.sa + size_t(r) * m.groups, *sb = m.sb ? m.sb + size_t(r) * m.groups : nullptr;
        const float *d = m.d + size_t(r) * m.blocks, *dm = sb ? m.dm + size_t(r) * m.blocks : nullptr;
        for (uint32_t t = 0; t < words; ++t) {
            const float* xt = x[t];
            float s[16] = {};
            for (uint32_t g = 0; g < m.groups; ++g) {
                const float a = d[g / m.each] * float(sa[g]);
                for (uint32_t j = 0; j < 16; ++j) {
                    const size_t i = size_t(g) * 16 + j;
                    const float p = value(m, q, i) * xt[i];
                    s[j] = std::fma(p, a, s[j]);
                }
            }
            float y = fold(s);
            if (sb) {   // dot(b of the row, sx[t], groups), b made as it is read
                float o[16] = {};
                for (uint32_t g = 0; g < m.groups; ++g) {
                    const float b = dm[g / m.each] * float(sb[g]);
                    o[g & 15] = std::fma(b, sx[t][g], o[g & 15]);
                }
                y = y + settled(fold(o));
            }
            out[size_t(r - from) * words + t] = settled(y);
        }
    }
}

void floats(const Codes& m, uint32_t r, float* out) {
    const uint8_t* q = m.q + size_t(r) * m.stride;
    const int8_t *sa = m.sa + size_t(r) * m.groups, *sb = m.sb ? m.sb + size_t(r) * m.groups : nullptr;
    const float *d = m.d + size_t(r) * m.blocks, *dm = sb ? m.dm + size_t(r) * m.blocks : nullptr;
    for (uint32_t g = 0; g < m.groups; ++g) {
        const float a = d[g / m.each] * float(sa[g]);
        const float b = sb ? dm[g / m.each] * float(sb[g]) : 0.0f;
        for (uint32_t j = 0; j < 16; ++j) {
            const size_t i = size_t(g) * 16 + j;
            const float p = value(m, q, i) * a;
            out[i] = settled(sb ? p + b : p);   // without offsets nothing is added: a product of -0 stays -0
        }
    }
}

void group_sums(const float* x, uint32_t groups, float* sx) {
    for (uint32_t g = 0; g < groups; ++g) {
        float s = x[size_t(g) * 16];
        for (uint32_t j = 1; j < 16; ++j) s = s + x[size_t(g) * 16 + j];
        sx[g] = s;
    }
}

// What the processor has and the system keeps across a switch of threads.
struct Able { bool avx2 = false, avx512 = false; };

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
inline void cpuid(uint32_t leaf, uint32_t sub, uint32_t r[4]) {
    int v[4];
    __cpuidex(v, int(leaf), int(sub));
    for (int i = 0; i < 4; ++i) r[i] = uint32_t(v[i]);
}
inline uint64_t xcr0() { return _xgetbv(0); }
#define ISTOS_X86 1
#elif defined(__x86_64__) || defined(__i386__)
inline void cpuid(uint32_t leaf, uint32_t sub, uint32_t r[4]) { __cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]); }
inline uint64_t xcr0() {
    uint32_t lo, hi;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    return uint64_t(hi) << 32 | lo;
}
#define ISTOS_X86 1
#endif

Able able() {
    Able has;
#ifdef ISTOS_X86
    uint32_t r[4];
    cpuid(0, 0, r);
    const uint32_t leaves = r[0];
    if (leaves < 7) return has;
    cpuid(1, 0, r);
    const uint32_t c1 = r[2];
    const bool osxsave = c1 >> 27 & 1, avx = c1 >> 28 & 1, fma = c1 >> 12 & 1, f16c = c1 >> 29 & 1;
    if (!osxsave || !avx) return has;   // XGETBV itself needs OSXSAVE
    const uint64_t kept = xcr0();
    cpuid(7, 0, r);
    const uint32_t b7 = r[1];
    has.avx2 = (kept & 0x6) == 0x6 && fma && f16c && (b7 >> 5 & 1);
    // F, DQ, BW, VL, and the system keeping the mask registers and both halves of the wide ones. The AVX-512 file also
    // uses FMA and F16C instructions on the narrow registers.
    has.avx512 = has.avx2 && (kept & 0xe6) == 0xe6 && (b7 >> 16 & 1) && (b7 >> 17 & 1) && (b7 >> 30 & 1) && (b7 >> 31 & 1);
#endif
    return has;
}

const Kernels& choose() {
    const Able has = able();
#if defined(_MSC_VER)
#pragma warning(disable : 4996)   // getenv: read once, before any thread of ours changes the environment
#endif
    const char* asked = std::getenv("ISTOS_CPU_KERNELS");
    if (!asked || !*asked) return has.avx512 ? avx512_kernels : has.avx2 ? avx2_kernels : scalar_kernels;
    const std::string want = asked;
    if (want == "scalar") return scalar_kernels;
    if (want == "avx2") {
        if (!has.avx2) throw std::runtime_error("ISTOS_CPU_KERNELS=avx2: this processor or system lacks AVX2, FMA or F16C");
        return avx2_kernels;
    }
    if (want == "avx512") {
        if (!has.avx512) throw std::runtime_error("ISTOS_CPU_KERNELS=avx512: this processor or system lacks AVX-512 (F, BW, DQ, VL)");
        return avx512_kernels;
    }
    throw std::runtime_error("ISTOS_CPU_KERNELS=" + want + ": expected scalar, avx2 or avx512");
}

}  // namespace

const Kernels scalar_kernels = {"scalar", dot, sums, rows, floats, group_sums};

const Kernels& kernels() {
    static const Kernels& chosen = choose();
    return chosen;
}

}  // namespace any::cpu
