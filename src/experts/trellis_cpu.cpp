// See trellis_cpu.hpp. Portable part: the CPU check, the scalar routine and the fp16 round trip. Built with the
// project's normal flags; the AVX-512 body lives in trellis_cpu_avx512.cpp.
#include "experts/trellis_cpu.hpp"

#include "model/trellis_pack.hpp"

#include <vector>
#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace qe::experts {

bool trellis_cpu_avx512() {
    static const bool ok = [] {
#if defined(_MSC_VER)
        int r[4];
        __cpuid(r, 0);
        if (r[0] < 7) return false;
        __cpuid(r, 1);
        const bool osxsave = (r[2] & (1 << 27)) != 0;
        if (!osxsave) return false;
        const unsigned long long xcr0 = _xgetbv(0);
        if ((xcr0 & 0xE6) != 0xE6) return false;   // the OS saves the ZMM and opmask state
        __cpuidex(r, 7, 0);
        const bool f = (r[1] & (1 << 16)) != 0, dq = (r[1] & (1 << 17)) != 0, vl = (r[1] & (1 << 31)) != 0;
        return f && dq && vl;
#else
        return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vl");
#endif
    }();
    return ok;
}

namespace {

inline uint32_t fetch_bits(const uint32_t* t, int nwords, int bit) {   // 32 bits from `bit` (wrapping)
    const int w = bit >> 5, s = bit & 31;
    const uint64_t lo = t[w % nwords], hi = t[(w + 1) % nwords];
    return (uint32_t) (((hi << 32) | lo) >> s);
}

void proj_rows_scalar(const TrellisProj& p, const float* lutf, const float* x, int T, int ldx, float* y, int ldy, int r0, int r1) {
    const int k = p.k, m = 12 / k, nw = 8 * k, nbits = 256 * k, tc = p.cols / 16;
    std::vector<float> acc((size_t) T);
    for (int r = r0; r < r1; ++r) {
        std::fill(acc.begin(), acc.end(), 0.0f);
        const int rt = r / 16, rr = r % 16;
        for (int ct = 0; ct < tc; ++ct) {
            const uint32_t* t = p.words + ((size_t) rt * (size_t) tc + (size_t) ct) * (size_t) nw;
            int start = (rr * 16 - m + 1) * k;
            if (start < 0) start += nbits;
            for (int j = 0; j < 16; ++j) {
                const float wv = lutf[fetch_bits(t, nw, (start + j * k) % nbits) & 0xFFFu];
                const int c = ct * 16 + j;
                for (int tk = 0; tk < T; ++tk) acc[(size_t) tk] += wv * x[(size_t) tk * (size_t) ldx + (size_t) c];
            }
        }
        const float sc = model::fp16_to_float(p.scale[r]);
        for (int tk = 0; tk < T; ++tk) y[(size_t) tk * (size_t) ldy + (size_t) r] = acc[(size_t) tk] * sc;
    }
}

// codec int8-row (k = 8; model/trellis_pack.hpp): byte p of a tile is the int8 weight at position p, no code table.
// The same order as proj_rows_scalar: per row, tile by tile, 16 columns each, the row scale at the end.
void proj_rows_int8(const TrellisProj& p, const float* x, int T, int ldx, float* y, int ldy, int r0, int r1) {
    const int tc = p.cols / 16;
    std::vector<float> acc((size_t) T);
    for (int r = r0; r < r1; ++r) {
        std::fill(acc.begin(), acc.end(), 0.0f);
        const int rt = r / 16, rr = r % 16;
        for (int ct = 0; ct < tc; ++ct) {
            const int8_t* q = reinterpret_cast<const int8_t*>(p.words + ((size_t) rt * (size_t) tc + (size_t) ct) * 64) + rr * 16;
            for (int j = 0; j < 16; ++j) {
                const float wv = (float) q[j];
                const int c = ct * 16 + j;
                for (int tk = 0; tk < T; ++tk) acc[(size_t) tk] += wv * x[(size_t) tk * (size_t) ldx + (size_t) c];
            }
        }
        const float sc = model::fp16_to_float(p.scale[r]);
        for (int tk = 0; tk < T; ++tk) y[(size_t) tk * (size_t) ldy + (size_t) r] = acc[(size_t) tk] * sc;
    }
}

}  // namespace

void trellis_proj_rows(const TrellisProj& p, const float* lutf, const float* x, int T, int ldx, float* y, int ldy, int r0, int r1) {
    if (p.k == 8) { proj_rows_int8(p, x, T, ldx, y, ldy, r0, r1); return; }   // int8-row: no table (lutf unused)
    if (trellis_cpu_avx512()) trellis_proj_rows_avx512(p, lutf, x, T, ldx, y, ldy, r0, r1);
    else proj_rows_scalar(p, lutf, x, T, ldx, y, ldy, r0, r1);
}

void trellis_round_fp16_cpu(float* v, int64_t n) {
    for (int64_t i = 0; i < n; ++i) v[i] = model::fp16_to_float(model::float_to_fp16(v[i]));
}

}  // namespace qe::experts
