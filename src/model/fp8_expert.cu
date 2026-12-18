// See fp8_expert.hpp. The launch shapes are trellis_expert.cu's and trellis_gemm.cu's; only the weight read differs.
#include "model/fp8_expert.hpp"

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
#endif

__device__ __forceinline__ float e4m3(uint32_t b) {
    const int e = (b >> 3) & 15, m = b & 7;
    const float x = e == 0 ? (float) m * 0.001953125f /* m/8 * 2^-6 */ : (1.0f + (float) m * 0.125f) * __int_as_float((e - 7 + 127) << 23);
    return (b & 0x80) ? -x : x;
}

__device__ __forceinline__ void fill_lut(float* lut) {
    for (int i = threadIdx.x; i < 256; i += blockDim.x) lut[i] = e4m3((uint32_t) i);
}

// the 8 weights of row `row`, columns col .. col + 7, as fp16(e4m3 * scale) in float
__device__ __forceinline__ void load8(const uint8_t* seg, int64_t weight_off, int cols, int row, int col, const float* lut, float* w) {
    const float sc = reinterpret_cast<const float*>(seg)[(row >> 7) * (cols >> 7) + (col >> 7)];
    const uint2 v = *reinterpret_cast<const uint2*>(seg + weight_off + (size_t) row * cols + col);
#pragma unroll
    for (int i = 0; i < 4; ++i) w[i] = __half2float(__float2half(lut[(v.x >> (8 * i)) & 0xFF] * sc));
#pragma unroll
    for (int i = 0; i < 4; ++i) w[4 + i] = __half2float(__float2half(lut[(v.y >> (8 * i)) & 0xFF] * sc));
}

// trellis_mv_kernel's structure: one warp per (run, 16-row block), lane l owns row l / 2 of the block and columns
// (l % 2) * 8 .. + 7 of each 16-column block; each output row has one writer.
constexpr int kRun = 8;
__global__ void fp8_mv_kernel(const unsigned long long* __restrict__ ent_blob, const int32_t* __restrict__ run_start, int n_runs,
                              int64_t weight_off, const int32_t* __restrict__ x_row, const __half* __restrict__ x, int64_t x_stride,
                              const int32_t* __restrict__ out_row, float* __restrict__ out, int64_t out_stride, int rows, int cols) {
    __shared__ float lut[256];
    fill_lut(lut);
    __syncthreads();
    const int wib = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row_blocks = rows >> 4, col_blocks = cols >> 4;
    const long long gw = (long long) blockIdx.x * (blockDim.x >> 5) + wib;
    if (gw >= (long long) row_blocks * n_runs) return;
    const int q = (int) (gw / row_blocks), rb = (int) (gw % row_blocks);
    const int e0 = run_start ? run_start[q] : q, e1 = run_start ? run_start[q + 1] : q + 1;
    const int r = lane >> 1, c0 = (lane & 1) * 8;
    const uint8_t* seg = reinterpret_cast<const uint8_t*>(ent_blob[e0]);
    const int row = rb * 16 + r;
    for (int base = e0; base < e1; base += kRun) {
        const int nt = min(kRun, e1 - base);
        const __half* xr[kRun];
        float acc[kRun];
#pragma unroll
        for (int t = 0; t < kRun; ++t) {
            const int e = base + (t < nt ? t : 0);
            xr[t] = x + (int64_t) (x_row ? x_row[e] : e) * x_stride;
            acc[t] = 0.f;
        }
        for (int cb = 0; cb < col_blocks; ++cb) {
            float w[8];
            load8(seg, weight_off, cols, row, cb * 16 + c0, lut, w);
#pragma unroll
            for (int t = 0; t < kRun; ++t) {
                if (t >= nt) break;
                const uint4 xv = *reinterpret_cast<const uint4*>(xr[t] + cb * 16 + c0);
                const __half* xh = reinterpret_cast<const __half*>(&xv);
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[t] += w[i] * __half2float(xh[i]);
            }
        }
#pragma unroll
        for (int t = 0; t < kRun; ++t) {
            if (t >= nt) break;
            float v = acc[t];
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            const int e = base + t;
            float* o = out + (int64_t) (out_row ? out_row[e] : e) * out_stride;
            if ((lane & 1) == 0) o[row] += v;
        }
    }
}

// a block's dot product s . h over n values (fixed order: per-thread strided sums, then a tree), broadcast
__device__ float block_dot(const float* s, const float* hf, const __half* hh, int n, float* red) {
    float v = 0.f;
    for (int c = threadIdx.x; c < n; c += blockDim.x) v += s[c] * (hh ? __half2float(hh[c]) : hf[c]);
    red[threadIdx.x] = v;
    __syncthreads();
    for (int w = blockDim.x / 2; w > 0; w >>= 1) {
        if ((int) threadIdx.x < w) red[threadIdx.x] += red[threadIdx.x + w];
        __syncthreads();
    }
    const float d = red[0];
    __syncthreads();
    return d;
}

constexpr int kEditThreads = 256;

__global__ void __launch_bounds__(kEditThreads) fp8_edit_mv_kernel(const unsigned long long* __restrict__ seg_ptr, int64_t edit_off,
                                   const int32_t* __restrict__ x_row, const __half* __restrict__ h, int64_t x_stride,
                                   const int32_t* __restrict__ out_row, float* __restrict__ out, int64_t out_stride,
                                   const float* __restrict__ dir, int n_embd, int n_ff) {
    __shared__ float red[kEditThreads];
    const int i = blockIdx.x;
    const float* s = reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(seg_ptr[i]) + edit_off);
    const float d = block_dot(s, nullptr, h + (int64_t) x_row[i] * x_stride, n_ff, red);
    float* o = out + (int64_t) out_row[i] * out_stride;
    for (int j = threadIdx.x; j < n_embd; j += blockDim.x) o[j] -= dir[j] * d;
}

__global__ void __launch_bounds__(kEditThreads) fp8_edit_rows_kernel(const unsigned long long* __restrict__ segs, const int32_t* __restrict__ row_lo,
                                     const int32_t* __restrict__ row_hi, int64_t edit_off, const float* __restrict__ H,
                                     float* __restrict__ Y, int64_t ldy, const float* __restrict__ dir, int n_embd, int n_ff) {
    __shared__ float red[kEditThreads];
    const int q = blockIdx.y;
    const int r = row_lo[q] + (int) blockIdx.x;
    if (r >= row_hi[q]) return;
    const float* s = reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(segs[q]) + edit_off);
    const float d = block_dot(s, H + (int64_t) r * n_ff, nullptr, n_ff, red);
    float* y = Y + (int64_t) r * ldy;
    for (int j = threadIdx.x; j < n_embd; j += blockDim.x) y[j] -= dir[j] * d;
}

// trellis_gemm_kernel with the FP8 weight read: 64 features x 64 rows a block, WMMA 16x16x16, fp16 operands
#ifndef QE_PASCAL
constexpr int kBM = 64, kBN = 64, kThreads = 128, kLd = 24;
__global__ void __launch_bounds__(kThreads) fp8_gemm_kernel(
        const unsigned long long* __restrict__ segs, int64_t weight_off, const int32_t* __restrict__ row_lo, const int32_t* __restrict__ row_hi,
        const float* __restrict__ X, const int32_t* __restrict__ x_src, int64_t ldx, float* __restrict__ Y, int64_t ldy,
        int y_col0, int rows, int cols) {
    __shared__ float lut[256];
    __shared__ __align__(32) __half sW[kBM * kLd];
    __shared__ __align__(32) __half sX[kBN * kLd];
    __shared__ __align__(32) float sOut[kBM * (kBN + 4)];
    const int q = blockIdx.z;
    const int r_lo = row_lo[q], r_hi = row_hi[q];
    const int rb0 = r_lo + blockIdx.x * kBN;
    if (rb0 >= r_hi) return;
    const int nrow = min(kBN, r_hi - rb0);
    const int f0 = blockIdx.y * kBM;
    const int tid = threadIdx.x, warp = tid >> 5;
    fill_lut(lut);
    const uint8_t* seg = reinterpret_cast<const uint8_t*>(segs[q]);
    const int col_blocks = cols >> 4;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) wmma::fill_fragment(acc[j], 0.0f);
    const int my_row = tid >> 1, my_half = tid & 1;
    const float* xrow = nullptr;
    if (my_row < nrow) {
        const int r = rb0 + my_row;
        xrow = X + (int64_t) (x_src ? x_src[r] : r) * ldx;
    }
    for (int cb = 0; cb < col_blocks; ++cb) {
        __syncthreads();   // the previous slice's fragments are loaded (and, the first time, the table is filled)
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
        {
            const int f = tid >> 1, c0 = (tid & 1) * 8;
            float w[8];
            load8(seg, weight_off, cols, f0 + f, cb * 16 + c0, lut, w);
#pragma unroll
            for (int i = 0; i < 8; ++i) sW[f * kLd + c0 + i] = __float2half(w[i]);
        }
        __syncthreads();
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
        wmma::load_matrix_sync(a, sW + warp * 16 * kLd, kLd);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
            wmma::load_matrix_sync(b, sX + j * 16 * kLd, kLd);
            wmma::mma_sync(acc[j], a, b, acc[j]);
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j)
        wmma::store_matrix_sync(sOut + (warp * 16) * (kBN + 4) + j * 16, acc[j], kBN + 4, wmma::mem_row_major);
    __syncthreads();
    for (int i = tid; i < kBM * kBN; i += kThreads) {
        const int row = i / kBM, f = i % kBM;
        if (row >= nrow) continue;
        Y[(int64_t) (rb0 + row) * ldy + y_col0 + f0 + f] = sOut[f * (kBN + 4) + row];
    }
}

#endif
void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("fp8 experts ") + what + ": " + cudaGetErrorString(e));
}

}  // namespace

void fp8_mv(const unsigned long long* seg_ptr, const int32_t* run_start, int n_runs, const int32_t* x_row, const void* x16,
            int64_t x_stride, const int32_t* out_row, float* out, int64_t out_stride, int64_t weight_off, int rows, int cols,
            void* stream) {
    if (n_runs <= 0) return;
    if (rows % 128 || cols % 128 || weight_off % 16) throw std::runtime_error("fp8 experts: the shape is not a multiple of 128");
    const int threads = 256;
    const long long warps = (long long) (rows / 16) * n_runs;
    const unsigned blocks = (unsigned) ((warps * 32 + threads - 1) / threads);
    fp8_mv_kernel<<<blocks, threads, 0, (cudaStream_t) stream>>>(seg_ptr, run_start, n_runs, weight_off, x_row, (const __half*) x16,
                                                                 x_stride, out_row, out, out_stride, rows, cols);
    check("product launch");
}

void fp8_edit_mv(const unsigned long long* seg_ptr, int n_ent, int64_t edit_off, const int32_t* x_row, const void* h16,
                 int64_t x_stride, const int32_t* out_row, float* out, int64_t out_stride, const float* dir, int n_embd,
                 int n_ff, void* stream) {
    if (n_ent <= 0) return;
    fp8_edit_mv_kernel<<<(unsigned) n_ent, kEditThreads, 0, (cudaStream_t) stream>>>(seg_ptr, edit_off, x_row, (const __half*) h16, x_stride,
                                                                                     out_row, out, out_stride, dir, n_embd, n_ff);
    check("edit launch");
}

void fp8_gemm(const unsigned long long* segs, const int32_t* row_lo, const int32_t* row_hi, int n_exp, int max_rows,
              const float* X, const int32_t* x_src, int64_t ldx, float* Y, int64_t ldy, int y_col0, int rows, int cols,
              int64_t weight_off, void* stream) {
    if (n_exp <= 0 || max_rows <= 0) return;
#ifdef QE_PASCAL
    throw std::runtime_error("FP8 tensor-core prefill is unavailable on SM 61");
#else
    if (rows % kBM || cols % 128 || ldx % 4 || weight_off % 16) throw std::runtime_error("fp8 gemm: the shape is not a multiple of 64 x 128");
    const dim3 grid((unsigned) ((max_rows + kBN - 1) / kBN), (unsigned) (rows / kBM), (unsigned) n_exp);
    fp8_gemm_kernel<<<grid, kThreads, 0, (cudaStream_t) stream>>>(segs, weight_off, row_lo, row_hi, X, x_src, ldx, Y, ldy, y_col0, rows, cols);
    check("gemm launch");
#endif
}

void fp8_edit_rows(const unsigned long long* segs, const int32_t* row_lo, const int32_t* row_hi, int n_exp, int max_rows,
                   int64_t edit_off, const float* H, float* Y, int64_t ldy, const float* dir, int n_embd, int n_ff, void* stream) {
    if (n_exp <= 0 || max_rows <= 0) return;
    const dim3 grid((unsigned) max_rows, (unsigned) n_exp);
    fp8_edit_rows_kernel<<<grid, kEditThreads, 0, (cudaStream_t) stream>>>(segs, row_lo, row_hi, edit_off, H, Y, ldy, dir, n_embd, n_ff);
    check("edit rows launch");
}

}  // namespace qe::model
