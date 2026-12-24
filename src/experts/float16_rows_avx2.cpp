// See float16_rows.hpp. Built with AVX2: nothing here may run before the CPU has been checked.
#include "experts/float16_rows.hpp"

#include <immintrin.h>
#include <math.h>

#include "strata/kernels/cpu/native_expert.hpp"

namespace qe::experts {
namespace {

using strata::kernels::cpu::NativeFmt;

constexpr int kBf16 = 30;
constexpr int kMost = 8;       // tokens a pass over the weights serves
constexpr int kAhead = 2048;   // bytes read ahead of the sums: the CPU's own prefetching stops at every 4 KiB page

template <bool kBrain>
inline __m256 widen(const uint16_t* w) {
    const __m128i v = _mm_loadu_si128((const __m128i*) w);
    if constexpr (kBrain) return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(v), 16));
    else return _mm256_cvtph_ps(v);
}

inline float total(const __m256* a) {
    const __m256 v = _mm256_add_ps(_mm256_add_ps(a[0], a[1]), _mm256_add_ps(a[2], a[3]));
    const __m128 q = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    const __m128 d = _mm_add_ps(q, _mm_movehl_ps(q, q));
    return _mm_cvtss_f32(_mm_add_ss(d, _mm_movehdup_ps(d)));
}

template <bool kBrain, int NT>
inline void row(const uint8_t* weights, int n, const void* const* x, float* out) {
    const uint16_t* w = (const uint16_t*) weights;
    __m256 sum[NT][4];
    for (int t = 0; t < NT; ++t)
        for (int k = 0; k < 4; ++k) sum[t][k] = _mm256_setzero_ps();
    for (int i = 0; i < n; i += 32) {
        _mm_prefetch((const char*) (w + i) + kAhead, _MM_HINT_T0);
        for (int k = 0; k < 4; ++k) {
            const __m256 v = widen<kBrain>(w + i + 8 * k);
            for (int t = 0; t < NT; ++t)
                sum[t][k] = _mm256_fmadd_ps(v, _mm256_loadu_ps((const float*) x[t] + i + 8 * k), sum[t][k]);
        }
    }
    for (int t = 0; t < NT; ++t) out[t] = total(sum[t]);
}

template <bool kBrain, int NT>
void gate_up(const NativeFmt& f, const uint8_t* blob, const void* const* x, float* const* h, int r0, int r1) {
    const int n = (int) f.n_embd;
    float g[NT], u[NT];
    for (int r = r0; r < r1; ++r) {
        row<kBrain, NT>(blob + (size_t) r * f.gu_row, n, x, g);
        row<kBrain, NT>(blob + f.up_off + (size_t) r * f.gu_row, n, x, u);
        for (int t = 0; t < NT; ++t) h[t][r] = (g[t] / (1.f + expf(-g[t]))) * u[t];
    }
}

template <bool kBrain, int NT>
void down(const NativeFmt& f, const uint8_t* blob, const void* const* h, float* const* y, int r0, int r1) {
    float s[NT];
    for (int r = r0; r < r1; ++r) {
        row<kBrain, NT>(blob + f.down_off + (size_t) r * f.d_row, (int) f.n_ff, h, s);
        for (int t = 0; t < NT; ++t) y[t][r] = s[t];
    }
}

template <bool kBrain>
void gate_up_any(const NativeFmt& f, const uint8_t* blob, const void* const* x, int nt, float* const* h, int r0, int r1) {
    switch (nt) {
        case 1: return gate_up<kBrain, 1>(f, blob, x, h, r0, r1);
        case 2: return gate_up<kBrain, 2>(f, blob, x, h, r0, r1);
        case 3: return gate_up<kBrain, 3>(f, blob, x, h, r0, r1);
        case 4: return gate_up<kBrain, 4>(f, blob, x, h, r0, r1);
        case 5: return gate_up<kBrain, 5>(f, blob, x, h, r0, r1);
        case 6: return gate_up<kBrain, 6>(f, blob, x, h, r0, r1);
        case 7: return gate_up<kBrain, 7>(f, blob, x, h, r0, r1);
        default: return gate_up<kBrain, 8>(f, blob, x, h, r0, r1);
    }
}

template <bool kBrain>
void down_any(const NativeFmt& f, const uint8_t* blob, const void* const* h, int nt, float* const* y, int r0, int r1) {
    switch (nt) {
        case 1: return down<kBrain, 1>(f, blob, h, y, r0, r1);
        case 2: return down<kBrain, 2>(f, blob, h, y, r0, r1);
        case 3: return down<kBrain, 3>(f, blob, h, y, r0, r1);
        case 4: return down<kBrain, 4>(f, blob, h, y, r0, r1);
        case 5: return down<kBrain, 5>(f, blob, h, y, r0, r1);
        case 6: return down<kBrain, 6>(f, blob, h, y, r0, r1);
        case 7: return down<kBrain, 7>(f, blob, h, y, r0, r1);
        default: return down<kBrain, 8>(f, blob, h, y, r0, r1);
    }
}

}  // namespace

void float16_gate_up(const NativeFmt& f, const uint8_t* blob, const void* const* x, int nt, float* const* h, int r0, int r1) {
    for (int t = 0; t < nt; t += kMost) {
        const int n = nt - t < kMost ? nt - t : kMost;
        if (f.gu_type == kBf16) gate_up_any<true>(f, blob, x + t, n, h + t, r0, r1);
        else gate_up_any<false>(f, blob, x + t, n, h + t, r0, r1);
    }
}

void float16_down(const NativeFmt& f, const uint8_t* blob, const void* const* h, int nt, float* const* y, int r0, int r1) {
    for (int t = 0; t < nt; t += kMost) {
        const int n = nt - t < kMost ? nt - t : kMost;
        if (f.d_type == kBf16) down_any<true>(f, blob, h + t, n, y + t, r0, r1);
        else down_any<false>(f, blob, h + t, n, y + t, r0, r1);
    }
}

}  // namespace qe::experts
