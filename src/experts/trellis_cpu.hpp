// QTRL1 trellis experts on the CPU: the partner of the GPU trellis kernel for experts that PCIe cannot bring in time.
// The arithmetic is the GPU kernel's (model/trellis_expert.cu): x16 = fp16(x); g, u = scale[r] * sum_c lut[idx] * x16
// in float32; h16 = fp16(g / (1 + exp(-g)) * u); y = down h16. Sums run in another order than on the GPU, so results
// agree to float32 rounding, not bitwise (the same as the served formats' CPU and GPU routines).
// The decode routine is the bench's (tests/bench/trellis_cpu_bench.cpp: proj_avx512): the 16 codes of a tile row from
// a 128-bit slice of the tile's words by variable shifts, one 16-wide gather from the float table, one FMA per token.
#pragma once
#include <cstdint>

namespace qe::experts {

// One projection of one expert: [rows x cols], fp16 row scales, tiles of 16 x 16 as 8k words each.
struct TrellisProj {
    const uint16_t* scale = nullptr;
    const uint32_t* words = nullptr;
    int rows = 0, cols = 0, k = 0;
};

// The CPU has AVX-512 F, DQ and VL (the fast routine); otherwise the portable one runs.
bool trellis_cpu_avx512();

// y[t * ldy + r] = scale[r] * sum_c lut[idx(r, c)] * x[t * ldx + c] for rows r in [r0, r1) and tokens t < T.
// `lutf` is the projection's table as float [4096].
void trellis_proj_rows(const TrellisProj& p, const float* lutf, const float* x, int T, int ldx, float* y, int ldy,
                       int r0, int r1);

// the AVX-512 body (trellis_cpu_avx512.cpp, built with AVX-512 enabled); call only when trellis_cpu_avx512()
void trellis_proj_rows_avx512(const TrellisProj& p, const float* lutf, const float* x, int T, int ldx, float* y,
                              int ldy, int r0, int r1);

// fp16 round trip of n floats in place (round to nearest even, as __float2half)
void trellis_round_fp16_cpu(float* v, int64_t n);

}  // namespace qe::experts
