// See trellis_gemm.hpp.
#include "model/trellis_gemm.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#ifndef QE_PASCAL
#include <mma.h>
#endif

#include <stdexcept>
#include <string>

namespace qe::model {

namespace {

#ifndef QE_PASCAL
using namespace nvcuda;

constexpr int kBM = 64;    // output features per block
constexpr int kBN = 64;    // input rows per block
constexpr int kThreads = 128;
constexpr int kLd = 24;    // shared row stride in halves (16 + 8: WMMA needs a multiple of 8, the pad spreads banks)

__device__ __forceinline__ uint32_t window12(const uint32_t* t, int start, int words) {
    const int w = start >> 5, s = start & 31;
    const uint64_t lo = t[w];
    const uint64_t hi = t[(w + 1 == words) ? 0 : w + 1];
    return uint32_t((lo | (hi << 32)) >> s) & 0xFFFu;
}

// grid: x = row block of the expert (64 rows), y = feature block (64 features), z = expert of the group
template <int K>
__global__ void __launch_bounds__(kThreads) trellis_gemm_kernel(
        const unsigned long long* __restrict__ blobs, uint64_t seg_off, uint64_t words_off, const int32_t* __restrict__ row_lo,
        const int32_t* __restrict__ row_hi,
        const float* __restrict__ X, const int32_t* __restrict__ x_src, int64_t ldx, float* __restrict__ Y, int64_t ldy,
        int y_col0, int rows, int cols, const __half* __restrict__ lut_g) {
    // K == 8: codec int8-row (trellis_pack.hpp): byte p of a tile is the weight's int8 symbol, exact in fp16; no table
    constexpr int M = 12 / K, WORDS = 8 * K, NBITS = 256 * K;
    __shared__ __half lut[K == 8 ? 1 : 4096];
    __shared__ __align__(32) __half sW[kBM * kLd];        // [feature][column of the slice]
    __shared__ __align__(32) __half sX[kBN * kLd];        // [row][column of the slice]
    __shared__ uint32_t sWords[4][WORDS];                  // the 4 tiles (one per 16 features) of the slice
    __shared__ __align__(32) float sOut[kBM * (kBN + 4)];  // [feature][row]
    const int q = blockIdx.z;
    const int r_lo = row_lo[q], r_hi = row_hi[q];
    const int rb0 = r_lo + blockIdx.x * kBN;
    if (rb0 >= r_hi) return;
    const int nrow = min(kBN, r_hi - rb0);
    const int f0 = blockIdx.y * kBM;
    const int tid = threadIdx.x, warp = tid >> 5;
    if constexpr (K != 8)
        for (int i = tid; i < 4096; i += kThreads) lut[i] = lut_g[i];
    const uint8_t* seg = reinterpret_cast<const uint8_t*>(blobs[q]) + seg_off;
    const __half* scale = reinterpret_cast<const __half*>(seg);
    const uint32_t* tiles = reinterpret_cast<const uint32_t*>(seg + words_off);
    const int col_blocks = cols >> 4;
    // each warp: 16 features x 64 rows = 4 accumulators
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) wmma::fill_fragment(acc[j], 0.0f);
    // the rows' sources (fixed for the block)
    const int my_row = tid >> 1, my_half = tid & 1;            // X loads: thread -> (row, 8 columns)
    const float* xrow = nullptr;
    if (my_row < nrow) {
        const int r = rb0 + my_row;
        xrow = X + (int64_t) (x_src ? x_src[r] : r) * ldx;
    }
    for (int cb = 0; cb < col_blocks; ++cb) {
        __syncthreads();   // the previous slice's fragments are loaded
        // the slice's 4 tiles: rows of tiles f0/16 .. f0/16 + 3, column block cb
        for (int i = tid; i < 4 * WORDS; i += kThreads) {
            const int t = i / WORDS, wd = i % WORDS;
            sWords[t][wd] = tiles[((size_t) (f0 / 16 + t) * col_blocks + cb) * WORDS + wd];
        }
        // inputs: 64 rows x 16 columns, rounded to fp16 (rows past the group's end are zero)
        {
            __half* dst = sX + my_row * kLd + my_half * 8;
            if (xrow != nullptr) {
                const float4 a = *reinterpret_cast<const float4*>(xrow + cb * 16 + my_half * 8);
                const float4 b = *reinterpret_cast<const float4*>(xrow + cb * 16 + my_half * 8 + 4);
                dst[0] = __float2half(a.x); dst[1] = __float2half(a.y); dst[2] = __float2half(a.z); dst[3] = __float2half(a.w);
                dst[4] = __float2half(b.x); dst[5] = __float2half(b.y); dst[6] = __float2half(b.z); dst[7] = __float2half(b.w);
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) dst[i] = __float2half(0.0f);
            }
        }
        __syncthreads();   // the words are in shared memory
        // decode: 64 features x 16 columns, 8 per thread; feature f of tile t = f / 16, tile row f % 16
        {
            const int f = tid >> 1, c0 = (tid & 1) * 8;
            const uint32_t* tw = sWords[f >> 4];
            const int rr = f & 15;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int p = rr * 16 + c0 + i;
                if constexpr (K == 8) {
                    sW[f * kLd + c0 + i] = __int2half_rn((int) reinterpret_cast<const int8_t*>(tw)[p]);
                } else {
                    int start = (p - M + 1) * K;
                    if (start < 0) start += NBITS;
                    sW[f * kLd + c0 + i] = lut[window12(tw, start, WORDS)];
                }
            }
        }
        __syncthreads();
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
        wmma::load_matrix_sync(a, sW + warp * 16 * kLd, kLd);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            // B = X^T slice (16 columns x 16 rows): column-major in sX's [row][column] layout
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
            wmma::load_matrix_sync(b, sX + j * 16 * kLd, kLd);
            wmma::mma_sync(acc[j], a, b, acc[j]);
        }
    }
    // [feature][row] to shared, then scaled out to Y[row][y_col0 + feature]
#pragma unroll
    for (int j = 0; j < 4; ++j)
        wmma::store_matrix_sync(sOut + (warp * 16) * (kBN + 4) + j * 16, acc[j], kBN + 4, wmma::mem_row_major);
    __syncthreads();
    for (int i = tid; i < kBM * kBN; i += kThreads) {
        const int row = i / kBM, f = i % kBM;   // consecutive threads write consecutive features of a row
        if (row >= nrow) continue;
        Y[(int64_t) (rb0 + row) * ldy + y_col0 + f0 + f] = sOut[f * (kBN + 4) + row] * __half2float(scale[f0 + f]);
    }
}

#endif
__global__ void trellis_swiglu_rows_kernel(const float* __restrict__ GU, float* __restrict__ H, int64_t r0, int64_t n, int ff) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * ff) return;
    const int64_t r = r0 + i / ff;
    const int c = (int) (i % ff);
    const float g = GU[r * 2 * ff + c], u = GU[r * 2 * ff + ff + c];
    H[r * ff + c] = __half2float(__float2half(g / (1.0f + expf(-g)) * u));
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("trellis gemm ") + what + ": " + cudaGetErrorString(e));
}

}  // namespace

void trellis_gemm(const unsigned long long* blobs, uint64_t seg_off, const int32_t* row_lo, const int32_t* row_hi, int n_exp, int max_rows,
                  const float* X, const int32_t* x_src, int64_t ldx, float* Y, int64_t ldy, int y_col0, int rows, int cols,
                  int k, const void* lut, void* stream) {
    if (n_exp <= 0 || max_rows <= 0) return;
#ifdef QE_PASCAL
    throw std::runtime_error("Trellis tensor-core prefill is unavailable on SM 61");
#else
    if (rows % kBM || cols % 16 || ldx % 4) throw std::runtime_error("trellis gemm: the shape is not a multiple of 64 x 16");
    const uint64_t words_off = ((uint64_t) rows * 2 + 15) & ~(uint64_t) 15;
    const dim3 grid((unsigned) ((max_rows + kBN - 1) / kBN), (unsigned) (rows / kBM), (unsigned) n_exp);
    cudaStream_t s = (cudaStream_t) stream;
    const __half* l = (const __half*) lut;
    switch (k) {
        case 1: trellis_gemm_kernel<1><<<grid, kThreads, 0, s>>>(blobs, seg_off, words_off, row_lo, row_hi, X, x_src, ldx, Y, ldy, y_col0, rows, cols, l); break;
        case 2: trellis_gemm_kernel<2><<<grid, kThreads, 0, s>>>(blobs, seg_off, words_off, row_lo, row_hi, X, x_src, ldx, Y, ldy, y_col0, rows, cols, l); break;
        case 3: trellis_gemm_kernel<3><<<grid, kThreads, 0, s>>>(blobs, seg_off, words_off, row_lo, row_hi, X, x_src, ldx, Y, ldy, y_col0, rows, cols, l); break;
        case 4: trellis_gemm_kernel<4><<<grid, kThreads, 0, s>>>(blobs, seg_off, words_off, row_lo, row_hi, X, x_src, ldx, Y, ldy, y_col0, rows, cols, l); break;
        case 8: trellis_gemm_kernel<8><<<grid, kThreads, 0, s>>>(blobs, seg_off, words_off, row_lo, row_hi, X, x_src, ldx, Y, ldy, y_col0, rows, cols, l); break;
        default: throw std::runtime_error("trellis gemm: bits per weight must be 1, 2, 3, 4 or 8 (int8-row)");
    }
    check("launch");
#endif
}

void trellis_swiglu_rows(const float* GU, float* H, int64_t r0, int64_t n_rows, int ff, void* stream) {
    if (n_rows <= 0) return;
    const int64_t n = n_rows * ff;
    trellis_swiglu_rows_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(GU, H, r0, n_rows, ff);
    check("swiglu launch");
}

}  // namespace qe::model
