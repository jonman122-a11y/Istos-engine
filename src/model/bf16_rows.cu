// See bf16_rows.hpp. The arithmetic of each output is vendor/strata's bf16_f32_mmvf_multi_kernel<256>: thread t takes the
// value pairs t, t + 256, ..., two ordered fused steps a pair; then xor sums over a warp and over the eight warps.
#include "model/bf16_rows.hpp"

#include "model/lanes.cuh"

#include <cuda_runtime.h>

#include <cstdlib>
#include <stdexcept>
#include <string>

namespace qe::model {
namespace {

using lanes::moved;
constexpr int N = 2048, R = 4, THREADS = 256, PAIRS = N / 2 / THREADS;

struct Args {
    const float* x;
    const uint16_t *w0, *w1;
    float *y0, *y1;
    int sx, sy0, sy1, rows0, rows1, blocks0;
};

template <int T>
__global__ void __launch_bounds__(THREADS) bf16_rows_kernel(const QE_GRID_CONSTANT Args a) {
    constexpr int SH = T == 1 ? 3 : T == 2 ? 2 : 1;     // the lanes that end up with one row and token: 8, 4 or 2
    __shared__ float part[R][T][THREADS / 32];
    const int t = threadIdx.x, lane = t & 31, own = lane >> 3;
    const bool second = (int) blockIdx.x >= a.blocks0;
    const uint16_t* w = second ? a.w1 : a.w0;
    const int rows = second ? a.rows1 : a.rows0, row0 = ((int) blockIdx.x - (second ? a.blocks0 : 0)) * R;
    uint32_t q[R][PAIRS];
    float2 x[T][PAIRS];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = row0 + (r ^ own);               // the slots in the lane's own order: a step of the sums keeps the first half
        const uint32_t* from = reinterpret_cast<const uint32_t*>(w + (size_t) (row < rows ? row : rows - 1) * N) + t;
#pragma unroll
        for (int p = 0; p < PAIRS; ++p) q[r][p] = __ldg(from + THREADS * p);
    }
#pragma unroll
    for (int k = 0; k < T; ++k)
#pragma unroll
        for (int p = 0; p < PAIRS; ++p) x[k][p] = __ldg(reinterpret_cast<const float2*>(a.x + (size_t) k * a.sx) + t + THREADS * p);
    float v[R][T];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int k = 0; k < T; ++k) v[r][k] = 0.0f;
#pragma unroll
        for (int p = 0; p < PAIRS; ++p) {
            const float w0 = __uint_as_float(q[r][p] << 16), w1 = __uint_as_float(q[r][p] & 0xffff0000u);
#pragma unroll
            for (int k = 0; k < T; ++k) {
                v[r][k] = fmaf(w0, x[k][p].x, v[r][k]);
                v[r][k] = fmaf(w1, x[k][p].y, v[r][k]);
            }
        }
    }
    // the warp sums, lane distances 16 to 1: the first two steps leave a lane with the row that its top bits name, the
    // next with one token
#pragma unroll
    for (int h = R / 2, o = 16; h > 0; h >>= 1, o >>= 1)
#pragma unroll
        for (int r = 0; r < h; ++r)
#pragma unroll
            for (int k = 0; k < T; ++k) v[r][k] += moved(v[r + h][k], o);
    float s;
    if constexpr (T == 1) {
        s = v[0][0];
        s += moved(s, 4);
        s += moved(s, 2);
    } else if constexpr (T == 2) {
        const bool hi = (lane & 4) != 0;
        s = (hi ? v[0][1] : v[0][0]) + moved(hi ? v[0][0] : v[0][1], 4);
        s += moved(s, 2);
    } else {
        const bool h1 = (lane & 4) != 0, h0 = (lane & 2) != 0;
        const float v3 = T == 4 ? v[0][3] : 0.0f;
        const float a0 = (h1 ? v[0][2] : v[0][0]) + moved(h1 ? v[0][0] : v[0][2], 4);
        const float a1 = (h1 ? v3 : v[0][1]) + moved(h1 ? v[0][1] : v3, 4);
        s = (h0 ? a1 : a0) + moved(h0 ? a0 : a1, 2);
    }
    s += moved(s, 1);
    const int tok = (lane & 7) >> SH;
    if ((lane & ((1 << SH) - 1)) == 0 && tok < T) part[own][tok][t >> 5] = s;
    __syncthreads();
    if (t < R * T) {
        const int k = t / R, r = t - k * R;
        if (row0 + r < rows) {
            float e[8];                                 // strata's sum runs over 32 places, the others hold zeros
#pragma unroll
            for (int i = 0; i < 8; ++i) e[i] = part[r][k][i] + 0.0f;
            const float sum = ((e[0] + e[4]) + (e[2] + e[6])) + ((e[1] + e[5]) + (e[3] + e[7]));
            if (second) a.y1[(size_t) k * a.sy1 + row0 + r] = sum;
            else a.y0[(size_t) k * a.sy0 + row0 + r] = sum;
        }
    }
}

}  // namespace

bool bf16_rows_apply(int64_t n_in, int T) {
#if defined(QE_PASCAL)
    (void) n_in; (void) T;
    return false;
#else
    static const bool on = [] { const char* v = std::getenv("QE_BF16_ROWS"); return v == nullptr || v[0] != '0'; }();
    return on && n_in == N && T >= 1 && T <= 4;
#endif
}

void bf16_rows(int T, const float* x, int64_t ldx, int64_t n_in, const Bf16Rows& first, const Bf16Rows* more, void* stream) {
    if (n_in != N || T < 1 || T > 4 || x == nullptr || first.w == nullptr || first.y == nullptr || first.rows < 1 || (ldx & 1) != 0 ||
        (reinterpret_cast<uintptr_t>(x) & 7u) != 0 || (more != nullptr && (more->w == nullptr || more->y == nullptr || more->rows < 1)))
        throw std::invalid_argument("bf16_rows: 1-4 tokens of 2048 inputs, aligned buffers");
    Args a{};
    a.x = x; a.sx = (int) ldx;
    a.w0 = first.w; a.y0 = first.y; a.sy0 = (int) first.ldy; a.rows0 = (int) first.rows; a.blocks0 = (a.rows0 + R - 1) / R;
    if (more != nullptr) { a.w1 = more->w; a.y1 = more->y; a.sy1 = (int) more->ldy; a.rows1 = (int) more->rows; }
    const unsigned blocks = (unsigned) (a.blocks0 + (a.rows1 + R - 1) / R);
    const cudaStream_t s = (cudaStream_t) stream;
    switch (T) {
        case 1: bf16_rows_kernel<1><<<blocks, THREADS, 0, s>>>(a); break;
        case 2: bf16_rows_kernel<2><<<blocks, THREADS, 0, s>>>(a); break;
        case 3: bf16_rows_kernel<3><<<blocks, THREADS, 0, s>>>(a); break;
        default: bf16_rows_kernel<4><<<blocks, THREADS, 0, s>>>(a); break;
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("bf16_rows: ") + cudaGetErrorString(e));
}

}  // namespace qe::model
