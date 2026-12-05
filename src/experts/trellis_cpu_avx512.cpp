// See trellis_cpu.hpp. The AVX-512 body (this file is built with AVX-512 enabled; it runs only after
// trellis_cpu_avx512() said yes). The routine is the bench's proj_avx512 (tests/bench/trellis_cpu_bench.cpp), for a
// range of rows and any number of tokens (in groups of 8).
#include "experts/trellis_cpu.hpp"

#include "model/trellis_pack.hpp"

#include <immintrin.h>

namespace qe::experts {

void trellis_proj_rows_avx512(const TrellisProj& p, const float* lutf, const float* x, int T, int ldx, float* y, int ldy,
                              int r0, int r1) {
    const int k = p.k, m = 12 / k, nw = 8 * k, nbits = 256 * k, tc = p.cols / 16;
    constexpr int kMaxT = 8;
    const __m512i lanes = _mm512_set_epi64(7, 6, 5, 4, 3, 2, 1, 0);
    const __m512i step = _mm512_mullo_epi64(lanes, _mm512_set1_epi64(k));
    const __m512i step8 = _mm512_add_epi64(step, _mm512_set1_epi64(8 * k));
    const __m512i c64 = _mm512_set1_epi64(64), mask = _mm512_set1_epi64(0xFFF);
    for (int t0 = 0; t0 < T; t0 += kMaxT) {
        const int nt = T - t0 < kMaxT ? T - t0 : kMaxT;
        const float* xb = x + (size_t) t0 * (size_t) ldx;
        float* yb = y + (size_t) t0 * (size_t) ldy;
        for (int r = r0; r < r1; ++r) {
            __m512 acc[kMaxT];
            for (int tk = 0; tk < nt; ++tk) acc[tk] = _mm512_setzero_ps();
            const int rt = r / 16, rr = r % 16;
            int start0 = (rr * 16 - m + 1) * k;
            if (start0 < 0) start0 += nbits;
            const int w0 = start0 >> 5, s0 = start0 & 31;
            const __m512i s0v = _mm512_set1_epi64(s0);
            const __m512i sh_lo = _mm512_add_epi64(s0v, step), sh_hi = _mm512_add_epi64(s0v, step8);
            const __m512i inv_lo = _mm512_sub_epi64(c64, sh_lo), inv_hi = _mm512_sub_epi64(c64, sh_hi);
            const __m512i bsh_lo = _mm512_sub_epi64(sh_lo, c64), bsh_hi = _mm512_sub_epi64(sh_hi, c64);
            const int wa = w0 % nw, wb = (w0 + 1) % nw, wc = (w0 + 2) % nw, wd = (w0 + 3) % nw;
            for (int ct = 0; ct < tc; ++ct) {
                const uint32_t* t = p.words + ((size_t) rt * (size_t) tc + (size_t) ct) * (size_t) nw;
                const unsigned long long a = (unsigned long long) t[wa] | ((unsigned long long) t[wb] << 32);
                const unsigned long long b = (unsigned long long) t[wc] | ((unsigned long long) t[wd] << 32);
                const __m512i A = _mm512_set1_epi64((long long) a), B = _mm512_set1_epi64((long long) b);
                // lane value = (a >> sh) | (b << (64 - sh)) | (b >> (sh - 64)); out-of-range shift counts give 0
                const __m512i vlo = _mm512_and_si512(_mm512_or_si512(_mm512_or_si512(_mm512_srlv_epi64(A, sh_lo), _mm512_sllv_epi64(B, inv_lo)),
                                                                     _mm512_srlv_epi64(B, bsh_lo)), mask);
                const __m512i vhi = _mm512_and_si512(_mm512_or_si512(_mm512_or_si512(_mm512_srlv_epi64(A, sh_hi), _mm512_sllv_epi64(B, inv_hi)),
                                                                     _mm512_srlv_epi64(B, bsh_hi)), mask);
                const __m512i idx = _mm512_inserti64x4(_mm512_castsi256_si512(_mm512_cvtepi64_epi32(vlo)), _mm512_cvtepi64_epi32(vhi), 1);
                const __m512 wv = _mm512_i32gather_ps(idx, lutf, 4);
                const int c = ct * 16;
                for (int tk = 0; tk < nt; ++tk)
                    acc[tk] = _mm512_fmadd_ps(wv, _mm512_loadu_ps(xb + (size_t) tk * (size_t) ldx + (size_t) c), acc[tk]);
            }
            const float sc = model::fp16_to_float(p.scale[r]);
            for (int tk = 0; tk < nt; ++tk) yb[(size_t) tk * (size_t) ldy + (size_t) r] = _mm512_reduce_add_ps(acc[tk]) * sc;
        }
    }
}

}  // namespace qe::experts
