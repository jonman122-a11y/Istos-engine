// See trellis_expert.hpp. The original claude-opus-5-5 kernel was generalized to many entries per launch.
#include "model/trellis_expert.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace qe::model {

namespace {

__device__ __forceinline__ uint32_t window12(const uint32_t* __restrict__ t, int start, int words) {
    // 12 bits from circular bit `start`; the stream is `words` whole 32-bit words, so the wrap is the next word
    const int w = start >> 5, s = start & 31;
    const uint64_t lo = t[w];
    const uint64_t hi = t[(w + 1 == words) ? 0 : w + 1];
    return uint32_t((lo | (hi << 32)) >> s) & 0xFFFu;
}

// out[out_row(e)][r] += scale[r] * sum_c lut[index(r, c)] * x[x_row(e)][c] for every entry e, for the segment at
// seg_off of the entry's blob ([rows x cols], K bits per weight). Entries come in runs that share one blob (an expert
// routed by several tokens of a window): run q is entries [run_start[q], run_start[q + 1]) (run_start == nullptr:
// every entry its own run). One warp per (run, 16-row block), over all column blocks: lane l owns tile row l / 2 and
// columns (l % 2) * 8 .. + 7. A tile's weights are decoded ONCE and applied to every entry of the run (up to kRun at
// a time). Each entry's sum has the same order and the same single writer as with one entry per run, so the results
// are the same bits however the entries are grouped.
constexpr int kRun = 8;
// one warp's work: global warp gw of a call (the LUT is already in shared memory)
template <int K>
__device__ __forceinline__ void trellis_mv_warp(const __half* __restrict__ lut, uint32_t (*stage)[32], long long gw,
                                                const unsigned long long* __restrict__ ent_blob, const int32_t* __restrict__ run_start,
                                                int n_runs, uint64_t seg_off, uint64_t words_off, const int32_t* __restrict__ x_row,
                                                const __half* __restrict__ x, int64_t x_stride, const int32_t* __restrict__ out_row,
                                                float* __restrict__ out, int64_t out_stride, int rows, int cols) {
    constexpr int M = 12 / K, WORDS = 8 * K, NBITS = 256 * K;
    const int wib = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row_blocks = rows >> 4, col_blocks = cols >> 4;
    if (gw >= (long long) row_blocks * n_runs) return;
    const int q = (int) (gw / row_blocks), rb = (int) (gw % row_blocks);
    const int e0 = run_start ? run_start[q] : q, e1 = run_start ? run_start[q + 1] : q + 1;
    const int r = lane >> 1, c0 = (lane & 1) * 8;
    const uint8_t* seg = reinterpret_cast<const uint8_t*>(ent_blob[e0]) + seg_off;
    const float sc = __half2float(reinterpret_cast<const __half*>(seg)[rb * 16 + r]);
    const uint32_t* tiles = reinterpret_cast<const uint32_t*>(seg + words_off);
    uint32_t* buf = stage[wib];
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
            const uint32_t* tile = tiles + (size_t(rb) * col_blocks + cb) * WORDS;
            if (lane < WORDS) buf[lane] = tile[lane];
            __syncwarp();
            float w[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int p = r * 16 + c0 + i;
                int start = (p - M + 1) * K;
                if (start < 0) start += NBITS;
                w[i] = __half2float(lut[window12(buf, start, WORDS)]);
            }
            __syncwarp();
#pragma unroll
            for (int t = 0; t < kRun; ++t) {
                if (t >= nt) break;
                const uint4 xv = *reinterpret_cast<const uint4*>(xr[t] + cb * 16 + c0);   // 8 halves, 16-byte aligned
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
            if ((lane & 1) == 0) o[rb * 16 + r] += v * sc;
        }
    }
}

template <int K>
__global__ void trellis_mv_kernel(const unsigned long long* __restrict__ ent_blob, const int32_t* __restrict__ run_start, int n_runs,
                                  uint64_t seg_off, uint64_t words_off, const int32_t* __restrict__ x_row,
                                  const __half* __restrict__ x, int64_t x_stride, const int32_t* __restrict__ out_row,
                                  float* __restrict__ out, int64_t out_stride, const __half* __restrict__ lut_g, int rows, int cols) {
    __shared__ __half lut[4096];
    __shared__ uint32_t stage[8][32];                              // 8 warps x up to 32 words (K <= 4)
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) lut[i] = lut_g[i];
    __syncthreads();
    const long long gw = (long long) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    trellis_mv_warp<K>(lut, stage, gw, ent_blob, run_start, n_runs, seg_off, words_off, x_row, x, x_stride, out_row, out, out_stride, rows, cols);
}

// ---- Ares review 24 variants ----
// 3INST at L = 12 (trellis_cpu_bench.cpp code_table): x = 89226354 idx + 64248484, r = (x & 0x8FFF8FFF) ^ 0x3B603B60,
// value = fp16_rne((fp16(r lo) + fp16(r hi)) * 0x3f4f17c7) in float32 (Ares review 24: all 4096 match the stored table)
__device__ __forceinline__ float code3inst(uint32_t idx) {
    uint32_t h = idx * 89226354u + 64248484u;
    h = (h & 0x8FFF8FFFu) ^ 0x3B603B60u;
    const float lo = __half2float(__ushort_as_half((unsigned short) (h & 0xFFFFu)));
    const float hi = __half2float(__ushort_as_half((unsigned short) (h >> 16)));
    const float v = __fmul_rn(__fadd_rn(lo, hi), __int_as_float(0x3f4f17c7));
    return __half2float(__float2half_rn(v));
}

__global__ void code3inst_table_kernel(unsigned short* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 4096) {
        uint32_t h = (uint32_t) i * 89226354u + 64248484u;
        h = (h & 0x8FFF8FFFu) ^ 0x3B603B60u;
        const float lo = __half2float(__ushort_as_half((unsigned short) (h & 0xFFFFu)));
        const float hi = __half2float(__ushort_as_half((unsigned short) (h >> 16)));
        const float v = __fmul_rn(__fadd_rn(lo, hi), __int_as_float(0x3f4f17c7));
        out[i] = __half_as_ushort(__float2half_rn(v));
    }
}

// one warp's work like trellis_mv_warp, but each lane's eight codes come from two tile words held in registers: lane w
// (< WORDS) loads word w of the tile; the lane needing words w0, w0 + 1 (circularly) takes them by shuffles. A lane's
// codes span 12 + 7K bits starting at bit (start mod 32) <= 52 - 7K for every K (the layout's starts), so two words
// hold them, the stream's wrap included. Same codes, same values, same accumulation order as trellis_mv_warp.
template <int K, bool COMP>
__device__ __forceinline__ void trellis_mv_warp2(const __half* __restrict__ lut, long long gw,
                                                 const unsigned long long* __restrict__ ent_blob, const int32_t* __restrict__ run_start,
                                                 int n_runs, uint64_t words_off, const int32_t* __restrict__ x_row,
                                                 const __half* __restrict__ x, int64_t x_stride, const int32_t* __restrict__ out_row,
                                                 float* __restrict__ out, int64_t out_stride, int rows, int cols) {
    constexpr int M = 12 / K, WORDS = 8 * K, NBITS = 256 * K;
    const int lane = threadIdx.x & 31;
    const int row_blocks = rows >> 4, col_blocks = cols >> 4;
    if (gw >= (long long) row_blocks * n_runs) return;   // (warp-uniform: every lane of a warp shares gw)
    const int q = (int) (gw / row_blocks), rb = (int) (gw % row_blocks);
    const int e0 = run_start ? run_start[q] : q, e1 = run_start ? run_start[q + 1] : q + 1;
    const int r = lane >> 1, c0 = (lane & 1) * 8;
    const uint8_t* seg = reinterpret_cast<const uint8_t*>(ent_blob[e0]);
    const float sc = __half2float(reinterpret_cast<const __half*>(seg)[rb * 16 + r]);
    const uint32_t* tiles = reinterpret_cast<const uint32_t*>(seg + words_off);
    int s0 = (r * 16 + c0 - M + 1) * K;
    if (s0 < 0) s0 += NBITS;
    const int w0 = s0 >> 5, w1 = (w0 + 1 == WORDS) ? 0 : w0 + 1, sh = s0 & 31;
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
            const uint32_t* tile = tiles + (size_t(rb) * col_blocks + cb) * WORDS;
            const uint32_t mine = lane < WORDS ? tile[lane] : 0u;
            const uint32_t a = __shfl_sync(0xffffffffu, mine, w0);
            const uint32_t b = __shfl_sync(0xffffffffu, mine, w1);
            const uint64_t v = (uint64_t) a | ((uint64_t) b << 32);
            float w[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t idx = (uint32_t) (v >> (sh + i * K)) & 0xFFFu;
                w[i] = COMP ? code3inst(idx) : __half2float(lut[idx]);
            }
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
            float vv = acc[t];
            vv += __shfl_xor_sync(0xffffffffu, vv, 1);
            const int e = base + t;
            float* o = out + (int64_t) (out_row ? out_row[e] : e) * out_stride;
            if ((lane & 1) == 0) o[rb * 16 + r] += vv * sc;
        }
    }
}

template <int K, bool COMP>
__global__ void trellis_mv2_kernel(const unsigned long long* __restrict__ ent_blob, const int32_t* __restrict__ run_start, int n_runs,
                                   uint64_t words_off, const int32_t* __restrict__ x_row, const __half* __restrict__ x, int64_t x_stride,
                                   const int32_t* __restrict__ out_row, float* __restrict__ out, int64_t out_stride,
                                   const __half* __restrict__ lut_g, int rows, int cols) {
    const long long gw = (long long) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if constexpr (COMP) {
        trellis_mv_warp2<K, true>(nullptr, gw, ent_blob, run_start, n_runs, words_off, x_row, x, x_stride, out_row, out, out_stride, rows, cols);
    } else {
        __shared__ __half lut[4096];
        for (int i = threadIdx.x; i < 4096; i += blockDim.x) lut[i] = lut_g[i];
        __syncthreads();
        trellis_mv_warp2<K, false>(lut, gw, ent_blob, run_start, n_runs, words_off, x_row, x, x_stride, out_row, out, out_stride, rows, cols);
    }
}

struct MultiArgs {
    TrellisMvCall c[kTrellisMvMulti];
    int block_start[kTrellisMvMulti + 1];
    int n;
};

// h16[i] = fp16(silu(g[i]) * u[i])
__global__ void trellis_swiglu_kernel(const float* __restrict__ g, const float* __restrict__ u, __half* __restrict__ h, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float gv = g[i];
    h[i] = __float2half(gv / (1.0f + expf(-gv)) * u[i]);
}

__global__ void trellis_round_kernel(const float* __restrict__ x, __half* __restrict__ y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half(x[i]);
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("trellis ") + what + ": " + cudaGetErrorString(e));
}

void launch_mv(int k, const unsigned long long* ent_blob, const int32_t* run_start, int n_runs, uint64_t seg_off,
               const int32_t* x_row, const __half* x, int64_t x_stride, const int32_t* out_row, float* out, int64_t out_stride,
               const __half* lut, int rows, int cols, cudaStream_t s) {
    const int threads = 256;
    const long long warps = (long long) (rows / 16) * n_runs;
    const unsigned blocks = (unsigned) ((warps * 32 + threads - 1) / threads);
    const uint64_t words_off = ((uint64_t) rows * 2 + 15) & ~(uint64_t) 15;
    switch (k) {
        case 1: trellis_mv_kernel<1><<<blocks, threads, 0, s>>>(ent_blob, run_start, n_runs, seg_off, words_off, x_row, x, x_stride, out_row, out, out_stride, lut, rows, cols); break;
        case 2: trellis_mv_kernel<2><<<blocks, threads, 0, s>>>(ent_blob, run_start, n_runs, seg_off, words_off, x_row, x, x_stride, out_row, out, out_stride, lut, rows, cols); break;
        case 3: trellis_mv_kernel<3><<<blocks, threads, 0, s>>>(ent_blob, run_start, n_runs, seg_off, words_off, x_row, x, x_stride, out_row, out, out_stride, lut, rows, cols); break;
        case 4: trellis_mv_kernel<4><<<blocks, threads, 0, s>>>(ent_blob, run_start, n_runs, seg_off, words_off, x_row, x, x_stride, out_row, out, out_stride, lut, rows, cols); break;
        default: throw std::runtime_error("trellis: bits per weight must be 1, 2, 3 or 4");
    }
    check("product launch");
}

size_t segment_bytes(int64_t rows, int64_t cols, int k) {
    return (((size_t) rows * 2 + 15) & ~(size_t) 15) + (size_t) (rows / 16) * (size_t) (cols / 16) * (size_t) (32 * k);
}

}  // namespace

void trellis_mv(int k, const unsigned long long* seg_ptr, const int32_t* run_start, int n_runs, const int32_t* x_row,
                const void* x16, int64_t x_stride, const int32_t* out_row, float* out, int64_t out_stride, const void* lut,
                int rows, int cols, void* stream) {
    if (n_runs <= 0) return;
    launch_mv(k, seg_ptr, run_start, n_runs, 0, x_row, (const __half*) x16, x_stride, out_row, out, out_stride,
              (const __half*) lut, rows, cols, (cudaStream_t) stream);
}

// the variants' multi-call kernels: the mixed one stages the table only for blocks of a table call; the all-computed
// one has no table in shared memory at all
__global__ void trellis_mv2_multi_kernel(const MultiArgs a) {
    __shared__ __half lut[4096];
    const int bx = (int) blockIdx.x;
    int i = 0;
    while (i + 1 < a.n && bx >= a.block_start[i + 1]) ++i;
    const TrellisMvCall& c = a.c[i];
    if (!c.computed) {   // (block-uniform: every thread of a block takes one call)
        const __half* lut_g = (const __half*) c.lut;
        for (int j = threadIdx.x; j < 4096; j += blockDim.x) lut[j] = lut_g[j];
    }
    __syncthreads();
    const long long gw = (long long) (bx - a.block_start[i]) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const uint64_t words_off = ((uint64_t) c.rows * 2 + 15) & ~(uint64_t) 15;
    const __half* x = (const __half*) c.x16;
#define QE_TW(KK) \
    if (c.computed) trellis_mv_warp2<KK, true>(nullptr, gw, c.seg_ptr, c.run_start, c.n_runs, words_off, c.x_row, x, c.x_stride, c.out_row, c.out, c.out_stride, c.rows, c.cols); \
    else trellis_mv_warp2<KK, false>(lut, gw, c.seg_ptr, c.run_start, c.n_runs, words_off, c.x_row, x, c.x_stride, c.out_row, c.out, c.out_stride, c.rows, c.cols);
    switch (c.k) {
        case 1: { QE_TW(1) } break;
        case 2: { QE_TW(2) } break;
        case 3: { QE_TW(3) } break;
        case 4: { QE_TW(4) } break;
        default: break;
    }
#undef QE_TW
}

__global__ void trellis_mv3_multi_kernel(const MultiArgs a) {
    const int bx = (int) blockIdx.x;
    int i = 0;
    while (i + 1 < a.n && bx >= a.block_start[i + 1]) ++i;
    const TrellisMvCall& c = a.c[i];
    const long long gw = (long long) (bx - a.block_start[i]) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const uint64_t words_off = ((uint64_t) c.rows * 2 + 15) & ~(uint64_t) 15;
    const __half* x = (const __half*) c.x16;
    switch (c.k) {
        case 1: trellis_mv_warp2<1, true>(nullptr, gw, c.seg_ptr, c.run_start, c.n_runs, words_off, c.x_row, x, c.x_stride, c.out_row, c.out, c.out_stride, c.rows, c.cols); break;
        case 2: trellis_mv_warp2<2, true>(nullptr, gw, c.seg_ptr, c.run_start, c.n_runs, words_off, c.x_row, x, c.x_stride, c.out_row, c.out, c.out_stride, c.rows, c.cols); break;
        case 3: trellis_mv_warp2<3, true>(nullptr, gw, c.seg_ptr, c.run_start, c.n_runs, words_off, c.x_row, x, c.x_stride, c.out_row, c.out, c.out_stride, c.rows, c.cols); break;
        case 4: trellis_mv_warp2<4, true>(nullptr, gw, c.seg_ptr, c.run_start, c.n_runs, words_off, c.x_row, x, c.x_stride, c.out_row, c.out, c.out_stride, c.rows, c.cols); break;
        default: break;
    }
}

void launch_mv2(const TrellisMvCall& c, cudaStream_t s) {
    const int threads = 256;
    const long long warps = (long long) (c.rows / 16) * c.n_runs;
    const unsigned blocks = (unsigned) ((warps * 32 + threads - 1) / threads);
    const uint64_t words_off = ((uint64_t) c.rows * 2 + 15) & ~(uint64_t) 15;
    const __half* x = (const __half*) c.x16;
    const __half* lut = (const __half*) c.lut;
#define QE_L2(KK) \
    if (c.computed) trellis_mv2_kernel<KK, true><<<blocks, threads, 0, s>>>(c.seg_ptr, c.run_start, c.n_runs, words_off, c.x_row, x, c.x_stride, c.out_row, c.out, c.out_stride, lut, c.rows, c.cols); \
    else trellis_mv2_kernel<KK, false><<<blocks, threads, 0, s>>>(c.seg_ptr, c.run_start, c.n_runs, words_off, c.x_row, x, c.x_stride, c.out_row, c.out, c.out_stride, lut, c.rows, c.cols);
    switch (c.k) {
        case 1: { QE_L2(1) } break;
        case 2: { QE_L2(2) } break;
        case 3: { QE_L2(3) } break;
        case 4: { QE_L2(4) } break;
        default: throw std::runtime_error("trellis: bits per weight must be 1, 2, 3 or 4");
    }
#undef QE_L2
    check("product launch (two-word)");
}

bool trellis_code3inst_table(uint16_t* host_out, void* stream) {
    unsigned short* d = nullptr;
    if (cudaMalloc(&d, 4096 * sizeof(unsigned short)) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    code3inst_table_kernel<<<16, 256, 0, (cudaStream_t) stream>>>(d);
    const bool okc = cudaGetLastError() == cudaSuccess &&
                     cudaMemcpyAsync(host_out, d, 4096 * sizeof(unsigned short), cudaMemcpyDeviceToHost, (cudaStream_t) stream) == cudaSuccess &&
                     cudaStreamSynchronize((cudaStream_t) stream) == cudaSuccess;
    cudaFree(d);
    if (!okc) (void) cudaGetLastError();
    return okc;
}

void trellis_mv_multi(const TrellisMvCall* calls, int n, void* stream) {
    if (n <= 0) return;
    if (n > kTrellisMvMulti) throw std::runtime_error("trellis: too many calls for one multi launch");
    MultiArgs a{};
    // 128 threads: twice the blocks for an underfilled grid (Ares review 16); same arithmetic (8 warps max). Was
    // QE_TRELLIS_MULTI_THREADS=128, fixed: parked/QE_TRELLIS_MULTI_THREADS.patch restores the switch (256 default, 64)
    constexpr int threads = 128;
    const int wpb = threads / 32;
    int blocks = 0, m = 0;
    for (int i = 0; i < n; ++i) {
        const TrellisMvCall& c = calls[i];
        if (c.n_runs <= 0) continue;
        if (c.k < 1 || c.k > 4) throw std::runtime_error("trellis: bits per weight must be 1, 2, 3 or 4");
        a.c[m] = c;
        a.block_start[m] = blocks;
        const long long warps = (long long) (c.rows / 16) * c.n_runs;
        blocks += (int) ((warps + wpb - 1) / wpb);
        ++m;
    }
    if (m == 0) return;
    // one group (every uniform-pack down pass, some small pack A passes): fusion saves no launch, and the width's own
    // kernel holds 72-93 registers per thread against the combined kernel's 116 (Ares review 16); same per-warp code
    static const bool one_fast = [] { const char* v = std::getenv("QE_TRELLIS_MULTI_ONE"); return v == nullptr || std::atoi(v) != 0; }();
    // the two-word kernels (Ares review 24; was QE_TRELLIS_TWOWORD=1, fixed on: parked/QE_TRELLIS_TWOWORD.patch
    // restores the staged multi kernel as the default)
    if (m == 1 && one_fast) {
        launch_mv2(a.c[0], (cudaStream_t) stream);
        return;
    }
    a.block_start[m] = blocks;
    a.n = m;
    bool all_comp = true;
    for (int i = 0; i < m; ++i) all_comp = all_comp && a.c[i].computed != 0;
    if (all_comp) trellis_mv3_multi_kernel<<<(unsigned) blocks, threads, 0, (cudaStream_t) stream>>>(a);
    else trellis_mv2_multi_kernel<<<(unsigned) blocks, threads, 0, (cudaStream_t) stream>>>(a);
    check("multi product launch (two-word)");
}

void trellis_swiglu(const float* g, const float* u, void* h16, int64_t n, void* stream) {
    if (n <= 0) return;
    trellis_swiglu_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(g, u, (__half*) h16, n);
    check("swiglu launch");
}

size_t trellis_scratch_bytes(int max_entries, int64_t n_ff) {
    // gate sums, up sums (float32) and the hidden rows (fp16, rows 16-byte aligned)
    return (size_t) max_entries * (size_t) n_ff * (4 + 4 + 2) + 256;
}

__global__ void trellis_copy_words_kernel(const unsigned long long* __restrict__ src, unsigned long long* __restrict__ dst,
                                          size_t n) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) dst[i] = src[i];
}

void trellis_copy_mapped(const void* src, void* dst, size_t bytes, void* stream) {
    const size_t n = (bytes + 7) / 8;
    if (n == 0) return;
    const unsigned blocks = (unsigned) std::min<size_t>((n + 255) / 256, 8);
    trellis_copy_words_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>((const unsigned long long*) src,
                                                                         (unsigned long long*) dst, n);
    check("mapped copy launch");
}

void trellis_round_fp16(const float* x, void* x16, int64_t count, void* stream) {
    if (count <= 0) return;
    trellis_round_kernel<<<(unsigned) ((count + 255) / 256), 256, 0, (cudaStream_t) stream>>>(x, (__half*) x16, count);
    check("round launch");
}

void trellis_expert_grouped(const unsigned long long* ent_blob, const int32_t* ent_tok, const int32_t* ent_dst, int n_ent,
                            const int32_t* run_start, int n_runs, const void* x16, const TrellisLuts& luts, int64_t n_embd,
                            int64_t n_ff, int k_gu, int k_d, void* scratch, float* out, void* stream) {
    if (n_ent <= 0) return;
    if (n_embd % 16 || n_ff % 16) throw std::runtime_error("trellis: the expert shape is not a multiple of 16");
    if (run_start == nullptr) n_runs = n_ent;
    cudaStream_t s = (cudaStream_t) stream;
    const size_t rows_f = (size_t) n_ent * (size_t) n_ff;
    float* g = (float*) scratch;
    float* u = g + rows_f;
    __half* h = (__half*) (u + rows_f);
    if (cudaMemsetAsync(g, 0, rows_f * 8, s) != cudaSuccess) check("scratch zero");
    const size_t gseg = segment_bytes(n_ff, n_embd, k_gu);
    const __half* x = (const __half*) x16;
    launch_mv(k_gu, ent_blob, run_start, n_runs, 0, ent_tok, x, n_embd, nullptr, g, n_ff, (const __half*) luts.gate, (int) n_ff, (int) n_embd, s);
    launch_mv(k_gu, ent_blob, run_start, n_runs, gseg, ent_tok, x, n_embd, nullptr, u, n_ff, (const __half*) luts.up, (int) n_ff, (int) n_embd, s);
    trellis_swiglu_kernel<<<(unsigned) ((rows_f + 255) / 256), 256, 0, s>>>(g, u, h, (int64_t) rows_f);
    check("swiglu launch");
    launch_mv(k_d, ent_blob, run_start, n_runs, 2 * gseg, nullptr, h, n_ff, ent_dst, out, n_embd, (const __half*) luts.down, (int) n_embd, (int) n_ff, s);
}

}  // namespace qe::model
