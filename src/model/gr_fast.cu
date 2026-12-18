// See gr_fast.hpp. Istos's own kernels; the arithmetic of each value follows vendor/strata's fused_gr.cu
// (gr_norm_multi_kernel, gr_down_multi_kernel, gr_up_multi_kernel for one token) operation for operation.
#include "model/gr_fast.hpp"

#include "strata/core/geometry.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

#if defined(QE_PASCAL)
#define QE_GR_CONSTANT
#else
#define QE_GR_CONSTANT __grid_constant__
#endif

namespace qe::model {

namespace {

using strata::kernels::FusedGrArgs;

constexpr int N = (int) strata::core::kCompiledGeometry.n_embd;
constexpr int HC = (int) strata::core::kCompiledGeometry.hc;
constexpr int D = N * HC;
constexpr int LR = (int) strata::core::kCompiledGeometry.hc_lr;
constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;
constexpr int UPM_COLS = 16;
constexpr int UPM_BLOCKS = N / UPM_COLS;
constexpr int NCH = D / 8 / 32;          // uint4 weight chunks per lane of a down row
constexpr int DB = 8;                    // chunks per register batch
constexpr int DOWN_WARPS = 4;            // rows (warps) per down block
static_assert(HC == 4, "the norm keeps four per-stream sums");
static_assert(NCH % DB == 0, "down rows split into whole batches");
static_assert(LR % 8 == 0 && LR / 8 >= 32 && LR / 8 <= 64, "an up row is one or two uint4 per lane");
static_assert((HC * UPM_COLS) % WARPS == 0, "up rows per warp");

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + __expf(-x)); }

struct Bf16x8 { float4 a, b; };
__device__ __forceinline__ Bf16x8 unpack8(const uint4 w) {
    return {
        make_float4(__uint_as_float(w.x << 16), __uint_as_float(w.x & 0xffff0000u),
                    __uint_as_float(w.y << 16), __uint_as_float(w.y & 0xffff0000u)),
        make_float4(__uint_as_float(w.z << 16), __uint_as_float(w.z & 0xffff0000u),
                    __uint_as_float(w.w << 16), __uint_as_float(w.w & 0xffff0000u))
    };
}
__device__ __forceinline__ float dot8u(const Bf16x8& w, const float4 x0, const float4 x1) {
    float acc = 0.0f;
    acc = fmaf(w.a.x, x0.x, acc);
    acc = fmaf(w.a.y, x0.y, acc);
    acc = fmaf(w.a.z, x0.z, acc);
    acc = fmaf(w.a.w, x0.w, acc);
    acc = fmaf(w.b.x, x1.x, acc);
    acc = fmaf(w.b.y, x1.y, acc);
    acc = fmaf(w.b.z, x1.z, acc);
    acc = fmaf(w.b.w, x1.w, acc);
    return acc;
}
__device__ __forceinline__ float dot8u_ptr(const Bf16x8& w, const float* x) {
    const float4* x4 = reinterpret_cast<const float4*>(x);
    return dot8u(w, x4[0], x4[1]);
}

// gr_norm_multi_kernel for one token, one block per stream c: the thread's elements of stream c in the same order
// (ss[c] only ever took those), the same warp and cross-warp sums, then xn of stream c scaled
__global__ void __launch_bounds__(THREADS) gr_norm1_kernel(FusedGrArgs a, float* xn) {
    __shared__ float part[WARPS];
    __shared__ float s_rs;
    const int cs = (int) blockIdx.x;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const float gw = a.apply ? 2.0f * sigmoidf_(a.inj_prev[cs] / (float) HC) : 0.0f;
    float ss = 0.0f;
    for (int i = t * 4; i < D; i += THREADS * 4) {
        const int c = i / N, d = i - c * N;
        if (c != cs) continue;
        float4 r = *reinterpret_cast<const float4*>(a.R + i);
        if (a.apply) {
            const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + d);
            r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
            r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
        }
        const float4 g = *reinterpret_cast<const float4*>(a.w_norm + i);
        float sq = r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
        ss += sq;
        *reinterpret_cast<float4*>(xn + i) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
    }
    const float v = warp_sum(ss);
    if (lane == 0) part[warp] = v;
    __syncthreads();
    if (t == 0) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += part[w];
        s_rs = rsqrtf(s / (float) N + a.eps);
        a.rs[cs] = s_rs;
    }
    __syncthreads();
    // (the block's own writes above are visible to it after the barrier)
    for (int i = cs * N + t; i < (cs + 1) * N; i += THREADS) xn[i] *= s_rs;
}

// gr_down_multi_kernel for one token: per row one warp, lane's chunks lane + 32 * q in ascending q, each dot8 then
// added to the lane's sum, the xor warp sum, the same epilogue. Rows 0..LR-1 down, LR..LR+HC-1 inject.
__global__ void __launch_bounds__(DOWN_WARPS * 32) gr_down1_kernel(FusedGrArgs a, const float* __restrict__ xn) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int rg = (int) blockIdx.x * DOWN_WARPS + warp;
    if (rg >= LR + HC) return;
    const bool inject = rg >= LR;
    if (inject && a.w_inject == nullptr) return;
    const int row = inject ? rg - LR : rg;
    const uint4* w4 = reinterpret_cast<const uint4*>((inject ? a.w_inject : a.w_down) + (size_t) row * D);
    float acc = 0.0f;
    uint4 cur[DB], nxt[DB];
#pragma unroll
    for (int q = 0; q < DB; ++q) cur[q] = __ldg(w4 + lane + 32 * q);
#pragma unroll 1
    for (int b = 0; b < NCH; b += DB) {
        if (b + DB < NCH) {
#pragma unroll
            for (int q = 0; q < DB; ++q) nxt[q] = __ldg(w4 + lane + 32 * (b + DB + q));
        }
#pragma unroll
        for (int q = 0; q < DB; ++q) {
            const float4* x4 = reinterpret_cast<const float4*>(xn + (size_t) (lane + 32 * (b + q)) * 8);
            acc += dot8u(unpack8(cur[q]), __ldg(x4), __ldg(x4 + 1));
        }
#pragma unroll
        for (int q = 0; q < DB; ++q) cur[q] = nxt[q];
    }
    const float s = warp_sum(acc);
    if (lane != 0) return;
    if (inject) {
        a.inject_out[row] = s;
    } else {
        const float x = s / (float) HC;
        a.lo[row] = x / (1.0f + __expf(-x));
    }
}

// gr_up_multi_kernel<1, true>: the same blocks, rows and epilogue; the warp's rows' weights are all loaded first
__global__ void __launch_bounds__(THREADS) gr_up1_kernel(FusedGrArgs a) {
    constexpr int RPW = HC * UPM_COLS / WARPS;
    constexpr bool TWO = LR / 8 > 32;
    __shared__ __align__(16) float lo[LR];
    __shared__ float g[HC][UPM_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = (int) blockIdx.x * UPM_COLS;
    uint4 wa[RPW], wb[RPW];
#pragma unroll
    for (int k = 0; k < RPW; ++k) {
        const int r = warp + k * WARPS;
        const int c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
        const uint4* w4 = reinterpret_cast<const uint4*>(a.w_up + (size_t) i * LR);
        wa[k] = __ldg(w4 + lane);
        wb[k] = TWO && lane < LR / 8 - 32 ? __ldg(w4 + 32 + lane) : make_uint4(0, 0, 0, 0);
    }
    for (int i = t; i < LR; i += THREADS) lo[i] = a.lo[i];
    __syncthreads();
#pragma unroll
    for (int k = 0; k < RPW; ++k) {
        const int r = warp + k * WARPS;
        const int c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
        float rv = 0.0f, wn = 0.0f, rsc = 0.0f, bo = 0.0f, ip = 0.0f;
        if (lane == 0) {
            rv = a.R[i];
            wn = a.w_norm[i];
            rsc = a.rs[c];
            if (a.apply) { bo = a.bo_prev[d0 + dd]; ip = a.inj_prev[c]; }
        }
        float acc = dot8u_ptr(unpack8(wa[k]), lo + lane * 8);
        if (lane < LR / 8 - 32) acc += dot8u_ptr(unpack8(wb[k]), lo + (32 + lane) * 8);
        acc = warp_sum(acc);
        if (lane == 0) {
            if (a.apply) {
                rv = fmaf(bo, 2.0f * sigmoidf_(ip / (float) HC), rv);
                a.R_out[i] = rv;
            }
            const float x = rv * wn * rsc;
            g[c][dd] = x * sigmoidf_(acc);
        }
    }
    __syncthreads();
    if (t < UPM_COLS) {
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += g[c][t];
        a.mixed[d0 + t] = s / (float) HC;
    }
}

// ---- Ares review 72: the up kernel with COLS columns per block (default 2: 1,024 blocks of 8 warps, one row per warp,
// against v1's 128 blocks = 1.56 waves on 82 SMs). The same values bit for bit; about 3% faster Qwen4 decode, MEASURED.
// A norm folded into the down kernel was tried and was slower (every block redoes the norm): removed.
// gr_up1c_kernel<COLS>: gr_up1_kernel with COLS columns per block instead of 16 (more, smaller blocks for an even
// spread over the SMs). Each row is still one warp's dot and xor sum, each mixed column the same sum over c.
template <int COLS>
__global__ void __launch_bounds__(THREADS) gr_up1c_kernel(FusedGrArgs a) {
    constexpr int RPW = HC * COLS / WARPS;
    constexpr bool TWO = LR / 8 > 32;
    static_assert((HC * COLS) % WARPS == 0 && N % COLS == 0, "up rows per warp");
    __shared__ __align__(16) float lo[LR];
    __shared__ float g[HC][COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = (int) blockIdx.x * COLS;
    uint4 wa[RPW], wb[RPW];
#pragma unroll
    for (int k = 0; k < RPW; ++k) {
        const int r = warp + k * WARPS;
        const int c = r / COLS, dd = r - c * COLS, i = c * N + d0 + dd;
        const uint4* w4 = reinterpret_cast<const uint4*>(a.w_up + (size_t) i * LR);
        wa[k] = __ldg(w4 + lane);
        wb[k] = TWO && lane < LR / 8 - 32 ? __ldg(w4 + 32 + lane) : make_uint4(0, 0, 0, 0);
    }
    for (int i = t; i < LR; i += THREADS) lo[i] = a.lo[i];
    __syncthreads();
#pragma unroll
    for (int k = 0; k < RPW; ++k) {
        const int r = warp + k * WARPS;
        const int c = r / COLS, dd = r - c * COLS, i = c * N + d0 + dd;
        float rv = 0.0f, wn = 0.0f, rsc = 0.0f, bo = 0.0f, ip = 0.0f;
        if (lane == 0) {
            rv = a.R[i];
            wn = a.w_norm[i];
            rsc = a.rs[c];
            if (a.apply) { bo = a.bo_prev[d0 + dd]; ip = a.inj_prev[c]; }
        }
        float acc = dot8u_ptr(unpack8(wa[k]), lo + lane * 8);
        if (lane < LR / 8 - 32) acc += dot8u_ptr(unpack8(wb[k]), lo + (32 + lane) * 8);
        acc = warp_sum(acc);
        if (lane == 0) {
            if (a.apply) {
                rv = fmaf(bo, 2.0f * sigmoidf_(ip / (float) HC), rv);
                a.R_out[i] = rv;
            }
            const float x = rv * wn * rsc;
            g[c][dd] = x * sigmoidf_(acc);
        }
    }
    __syncthreads();
    if (t < COLS) {
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += g[c][t];
        a.mixed[d0 + t] = s / (float) HC;
    }
}

int env_int(const char* name, int fallback) {
    const char* e = std::getenv(name);
    return e && *e ? std::atoi(e) : fallback;
}

template <int COLS>
void launch_up(const FusedGrArgs& a, cudaStream_t st) {
    gr_up1c_kernel<COLS><<<N / COLS, THREADS, 0, st>>>(a);
}

// ---- Ares review 72, verify windows: the same three kernels over T rows (a window of T tokens). Each weight chunk or
// row is loaded once for all rows; each row's value is computed with exactly the single-token kernels' operations in
// the same order, so every row equals what gr_read_fast gives for that token alone.
struct GrRows {
    FusedGrArgs a[strata::kernels::kFusedGrMaxT];
};

// grid (HC, T): gr_norm1_kernel for row blockIdx.y, xn of row t at xn + t * D
__global__ void __launch_bounds__(THREADS) gr_norm_rows_kernel(const QE_GR_CONSTANT GrRows r, float* xn_all) {
    const int tok = (int) blockIdx.y;
    const FusedGrArgs& a = r.a[tok];
    float* xn = xn_all + (size_t) tok * D;
    __shared__ float part[WARPS];
    __shared__ float s_rs;
    const int cs = (int) blockIdx.x;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const float gw = a.apply ? 2.0f * sigmoidf_(a.inj_prev[cs] / (float) HC) : 0.0f;
    float ss = 0.0f;
    for (int i = t * 4; i < D; i += THREADS * 4) {
        const int c = i / N, d = i - c * N;
        if (c != cs) continue;
        float4 rr = *reinterpret_cast<const float4*>(a.R + i);
        if (a.apply) {
            const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + d);
            rr.x = fmaf(b.x, gw, rr.x); rr.y = fmaf(b.y, gw, rr.y);
            rr.z = fmaf(b.z, gw, rr.z); rr.w = fmaf(b.w, gw, rr.w);
        }
        const float4 g = *reinterpret_cast<const float4*>(a.w_norm + i);
        float sq = rr.x * rr.x + rr.y * rr.y + rr.z * rr.z + rr.w * rr.w;
        ss += sq;
        *reinterpret_cast<float4*>(xn + i) = make_float4(rr.x * g.x, rr.y * g.y, rr.z * g.z, rr.w * g.w);
    }
    const float v = warp_sum(ss);
    if (lane == 0) part[warp] = v;
    __syncthreads();
    if (t == 0) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += part[w];
        s_rs = rsqrtf(s / (float) N + a.eps);
        a.rs[cs] = s_rs;
    }
    __syncthreads();
    for (int i = cs * N + t; i < (cs + 1) * N; i += THREADS) xn[i] *= s_rs;
}

// gr_down1_kernel with one accumulator per token: each weight chunk is unpacked once and dotted with every row's xn
template <int T>
__global__ void __launch_bounds__(DOWN_WARPS * 32) gr_down_rows_kernel(const QE_GR_CONSTANT GrRows r, const float* __restrict__ xn) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int rg = (int) blockIdx.x * DOWN_WARPS + warp;
    if (rg >= LR + HC) return;
    const bool inject = rg >= LR;
    if (inject && r.a[0].w_inject == nullptr) return;
    const int row = inject ? rg - LR : rg;
    const uint4* w4 = reinterpret_cast<const uint4*>((inject ? r.a[0].w_inject : r.a[0].w_down) + (size_t) row * D);
    float acc[T];
#pragma unroll
    for (int k = 0; k < T; ++k) acc[k] = 0.0f;
    uint4 cur[DB], nxt[DB];
#pragma unroll
    for (int q = 0; q < DB; ++q) cur[q] = __ldg(w4 + lane + 32 * q);
#pragma unroll 1
    for (int b = 0; b < NCH; b += DB) {
        if (b + DB < NCH) {
#pragma unroll
            for (int q = 0; q < DB; ++q) nxt[q] = __ldg(w4 + lane + 32 * (b + DB + q));
        }
#pragma unroll
        for (int q = 0; q < DB; ++q) {
            const Bf16x8 w = unpack8(cur[q]);
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float4* x4 = reinterpret_cast<const float4*>(xn + (size_t) k * D + (size_t) (lane + 32 * (b + q)) * 8);
                acc[k] += dot8u(w, __ldg(x4), __ldg(x4 + 1));
            }
        }
#pragma unroll
        for (int q = 0; q < DB; ++q) cur[q] = nxt[q];
    }
#pragma unroll
    for (int k = 0; k < T; ++k) {
        const float s = warp_sum(acc[k]);
        if (lane == 0) {
            if (inject) {
                r.a[k].inject_out[row] = s;
            } else {
                const float x = s / (float) HC;
                r.a[k].lo[row] = x / (1.0f + __expf(-x));
            }
        }
    }
}

// gr_up1c_kernel<COLS> over T rows: the warp's weight rows loaded once, each row's lo staged in shared memory
template <int T, int COLS>
__global__ void __launch_bounds__(THREADS) gr_up_rows_kernel(const QE_GR_CONSTANT GrRows r) {
    constexpr int RPW = HC * COLS / WARPS;
    constexpr bool TWO = LR / 8 > 32;
    static_assert((HC * COLS) % WARPS == 0 && N % COLS == 0, "up rows per warp");
    __shared__ __align__(16) float lo[T][LR];
    __shared__ float g[T][HC][COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = (int) blockIdx.x * COLS;
    uint4 wa[RPW], wb[RPW];
#pragma unroll
    for (int k = 0; k < RPW; ++k) {
        const int rr = warp + k * WARPS;
        const int c = rr / COLS, dd = rr - c * COLS, i = c * N + d0 + dd;
        const uint4* w4 = reinterpret_cast<const uint4*>(r.a[0].w_up + (size_t) i * LR);
        wa[k] = __ldg(w4 + lane);
        wb[k] = TWO && lane < LR / 8 - 32 ? __ldg(w4 + 32 + lane) : make_uint4(0, 0, 0, 0);
    }
#pragma unroll
    for (int tok = 0; tok < T; ++tok)
        for (int i = t; i < LR; i += THREADS) lo[tok][i] = r.a[tok].lo[i];
    __syncthreads();
#pragma unroll
    for (int k = 0; k < RPW; ++k) {
        const int rr = warp + k * WARPS;
        const int c = rr / COLS, dd = rr - c * COLS, i = c * N + d0 + dd;
        const Bf16x8 ua = unpack8(wa[k]), ub = unpack8(wb[k]);
#pragma unroll
        for (int tok = 0; tok < T; ++tok) {
            const FusedGrArgs& a = r.a[tok];
            float rv = 0.0f, wn = 0.0f, rsc = 0.0f, bo = 0.0f, ip = 0.0f;
            if (lane == 0) {
                rv = a.R[i];
                wn = a.w_norm[i];
                rsc = a.rs[c];
                if (a.apply) { bo = a.bo_prev[d0 + dd]; ip = a.inj_prev[c]; }
            }
            float acc = dot8u_ptr(ua, lo[tok] + lane * 8);
            if (lane < LR / 8 - 32) acc += dot8u_ptr(ub, lo[tok] + (32 + lane) * 8);
            acc = warp_sum(acc);
            if (lane == 0) {
                if (a.apply) {
                    rv = fmaf(bo, 2.0f * sigmoidf_(ip / (float) HC), rv);
                    a.R_out[i] = rv;
                }
                const float x = rv * wn * rsc;
                g[tok][c][dd] = x * sigmoidf_(acc);
            }
        }
    }
    __syncthreads();
    if (t < T * COLS) {
        const int tok = t / COLS, cc = t - tok * COLS;
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += g[tok][c][cc];
        r.a[tok].mixed[d0 + cc] = s / (float) HC;
    }
}

// Zeus review 11 (B): the window's tokens on warps of the SAME block. A block holds TW_ROWS weight rows x T tokens,
// warp w = (row w % TW_ROWS, token w / TW_ROWS), each warp exactly gr_down1_kernel for its (row, token): the T warps
// of a row read the same weight lines on one SM, so the row comes from memory once, and every (row, token) value is
// made by the same operations in the same order as gr_down_rows_kernel. QE_GR_TW=1 (default: down; measured +1%),
// 2 (down and up: the up half measured neutral), 0 off.
constexpr int TW_ROWS = 2;
template <int T>
__global__ void __launch_bounds__(TW_ROWS * T * 32) gr_down_tw_kernel(const QE_GR_CONSTANT GrRows r, const float* __restrict__ xn) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int rg = (int) blockIdx.x * TW_ROWS + warp % TW_ROWS;
    const int k = warp / TW_ROWS;
    if (rg >= LR + HC) return;
    const bool inject = rg >= LR;
    if (inject && r.a[0].w_inject == nullptr) return;
    const int row = inject ? rg - LR : rg;
    const uint4* w4 = reinterpret_cast<const uint4*>((inject ? r.a[0].w_inject : r.a[0].w_down) + (size_t) row * D);
    const float* xk = xn + (size_t) k * D;
    float acc = 0.0f;
    uint4 cur[DB], nxt[DB];
#pragma unroll
    for (int q = 0; q < DB; ++q) cur[q] = __ldg(w4 + lane + 32 * q);
#pragma unroll 1
    for (int b = 0; b < NCH; b += DB) {
        if (b + DB < NCH) {
#pragma unroll
            for (int q = 0; q < DB; ++q) nxt[q] = __ldg(w4 + lane + 32 * (b + DB + q));
        }
#pragma unroll
        for (int q = 0; q < DB; ++q) {
            const float4* x4 = reinterpret_cast<const float4*>(xk + (size_t) (lane + 32 * (b + q)) * 8);
            acc += dot8u(unpack8(cur[q]), __ldg(x4), __ldg(x4 + 1));
        }
#pragma unroll
        for (int q = 0; q < DB; ++q) cur[q] = nxt[q];
    }
    const float s = warp_sum(acc);
    if (lane != 0) return;
    if (inject) {
        r.a[k].inject_out[row] = s;
    } else {
        const float x = s / (float) HC;
        r.a[k].lo[row] = x / (1.0f + __expf(-x));
    }
}

// gr_up_rows_kernel<T, 2> with the tokens on warps: WARPS rows x T tokens, warp w = (row w % WARPS, token w / WARPS);
// the same per-(row, token) operations, each token's lo in shared memory, the same final column sums.
template <int T>
__global__ void __launch_bounds__(THREADS * T) gr_up_tw_kernel(const QE_GR_CONSTANT GrRows r) {
    constexpr int COLS = 2;
    constexpr bool TWO = LR / 8 > 32;
    static_assert(HC * COLS == WARPS, "one row per warp and token");
    __shared__ __align__(16) float lo[T][LR];
    __shared__ float g[T][HC][COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rr = warp % WARPS, tok = warp / WARPS;
    const int d0 = (int) blockIdx.x * COLS;
    const int c = rr / COLS, dd = rr - c * COLS, i = c * N + d0 + dd;
    const uint4* w4 = reinterpret_cast<const uint4*>(r.a[0].w_up + (size_t) i * LR);
    const uint4 wa = __ldg(w4 + lane);
    const uint4 wb = TWO && lane < LR / 8 - 32 ? __ldg(w4 + 32 + lane) : make_uint4(0, 0, 0, 0);
    for (int j = t; j < T * LR; j += THREADS * T) lo[j / LR][j % LR] = r.a[j / LR].lo[j % LR];
    __syncthreads();
    {
        const Bf16x8 ua = unpack8(wa), ub = unpack8(wb);
        const FusedGrArgs& a = r.a[tok];
        float rv = 0.0f, wn = 0.0f, rsc = 0.0f, bo = 0.0f, ip = 0.0f;
        if (lane == 0) {
            rv = a.R[i];
            wn = a.w_norm[i];
            rsc = a.rs[c];
            if (a.apply) { bo = a.bo_prev[d0 + dd]; ip = a.inj_prev[c]; }
        }
        float acc = dot8u_ptr(ua, lo[tok] + lane * 8);
        if (lane < LR / 8 - 32) acc += dot8u_ptr(ub, lo[tok] + (32 + lane) * 8);
        acc = warp_sum(acc);
        if (lane == 0) {
            if (a.apply) {
                rv = fmaf(bo, 2.0f * sigmoidf_(ip / (float) HC), rv);
                a.R_out[i] = rv;
            }
            const float x = rv * wn * rsc;
            g[tok][c][dd] = x * sigmoidf_(acc);
        }
    }
    __syncthreads();
    if (t < T * COLS) {
        const int tk = t / COLS, cc = t - tk * COLS;
        float s = 0.0f;
#pragma unroll
        for (int cq = 0; cq < HC; ++cq) s += g[tk][cq][cc];
        r.a[tk].mixed[d0 + cc] = s / (float) HC;
    }
}

template <int T>
void launch_rows(const GrRows& r, float* xn, cudaStream_t st) {
    static const int tw = env_int("QE_GR_TW", 1);
    if constexpr (T <= 4) {
        if (tw >= 1) gr_down_tw_kernel<T><<<(LR + HC + TW_ROWS - 1) / TW_ROWS, TW_ROWS * T * 32, 0, st>>>(r, xn);
        else gr_down_rows_kernel<T><<<(LR + HC + DOWN_WARPS - 1) / DOWN_WARPS, DOWN_WARPS * 32, 0, st>>>(r, xn);
        if (tw >= 2) gr_up_tw_kernel<T><<<N / 2, THREADS * T, 0, st>>>(r);
        else gr_up_rows_kernel<T, 2><<<N / 2, THREADS, 0, st>>>(r);
    } else {
        gr_down_rows_kernel<T><<<(LR + HC + DOWN_WARPS - 1) / DOWN_WARPS, DOWN_WARPS * 32, 0, st>>>(r, xn);
        gr_up_rows_kernel<T, 2><<<N / 2, THREADS, 0, st>>>(r);
    }
}

bool usable(const FusedGrArgs& a) {
    return !(a.q8_down != nullptr || a.q8_up != nullptr || a.q8_mixed != nullptr || a.w_down == nullptr || a.w_up == nullptr ||
             a.R == nullptr || a.w_norm == nullptr || a.lo == nullptr || a.rs == nullptr || a.mixed == nullptr ||
             (a.w_inject != nullptr && a.inject_out == nullptr) ||
             (a.apply && (a.bo_prev == nullptr || a.inj_prev == nullptr || a.R_out == nullptr)));
}

}  // namespace

bool gr_read_fast_multi(const FusedGrArgs* a, int T, float* xn, void* stream) {
    static const bool on = env_int("QE_GR_FAST_MULTI", 1) != 0;
    if (!on || T < 2 || T > strata::kernels::kFusedGrMaxT || xn == nullptr) return false;
    GrRows r;
    for (int t = 0; t < T; ++t) {
        if (!usable(a[t]) || a[t].w_down != a[0].w_down || a[t].w_up != a[0].w_up || a[t].w_inject != a[0].w_inject ||
            a[t].w_norm != a[0].w_norm)
            return false;
        r.a[t] = a[t];
    }
    cudaStream_t st = (cudaStream_t) stream;
    gr_norm_rows_kernel<<<dim3(HC, T), THREADS, 0, st>>>(r, xn);
    switch (T) {
        case 2: launch_rows<2>(r, xn, st); break;
        case 3: launch_rows<3>(r, xn, st); break;
        case 4: launch_rows<4>(r, xn, st); break;
        case 5: launch_rows<5>(r, xn, st); break;
        case 6: launch_rows<6>(r, xn, st); break;
        case 7: launch_rows<7>(r, xn, st); break;
        default: launch_rows<8>(r, xn, st); break;
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("gr_read_fast_multi launch: ") + cudaGetErrorString(e));
    return true;
}

bool gr_read_fast(const FusedGrArgs& a, float* xn, void* stream) {
    if (a.q8_down != nullptr || a.q8_up != nullptr || a.q8_mixed != nullptr || a.w_down == nullptr || a.w_up == nullptr ||
        a.R == nullptr || a.w_norm == nullptr || a.lo == nullptr || a.rs == nullptr || a.mixed == nullptr || xn == nullptr ||
        (a.w_inject != nullptr && a.inject_out == nullptr) || (a.apply && (a.bo_prev == nullptr || a.inj_prev == nullptr || a.R_out == nullptr)))
        return false;
    cudaStream_t st = (cudaStream_t) stream;
    // QE_GR_UP_COLS 2/4/8/16 columns per up block (default 2); 0 or QE_GR_FAST2=0: v1's 16-column kernel. Read once.
    static const int cols = env_int("QE_GR_FAST2", 1) == 0 ? 0 : env_int("QE_GR_UP_COLS", 2);
    gr_norm1_kernel<<<HC, THREADS, 0, st>>>(a, xn);
    gr_down1_kernel<<<(LR + HC + DOWN_WARPS - 1) / DOWN_WARPS, DOWN_WARPS * 32, 0, st>>>(a, xn);
    if (cols == 2) launch_up<2>(a, st);
    else if (cols == 4) launch_up<4>(a, st);
    else if (cols == 8) launch_up<8>(a, st);
    else gr_up1_kernel<<<UPM_BLOCKS, THREADS, 0, st>>>(a);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("gr_read_fast launch: ") + cudaGetErrorString(e));
    return true;
}

}  // namespace qe::model
