// See float16_expert.hpp. Two launches: gate and up with the activation between them, then down.
#include "model/float16_expert.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace qe::model {

namespace {

constexpr int kF16 = 1, kBf16 = 30;   // GGUF's numbers
constexpr int kThreads = 256, kWarps = kThreads / 32;
constexpr int kDownRows = 4;          // down's rows of one warp
constexpr int kMany = 8;              // tokens held at a time when an expert may serve several

// 8 weights as float32, exactly: a BF16 value is a float32's upper half
template <int TYPE>
__device__ __forceinline__ void widen(const uint4& v, float* w) {
    const uint32_t q[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if constexpr (TYPE == kBf16) {
            w[2 * i] = __uint_as_float(q[i] << 16);
            w[2 * i + 1] = __uint_as_float(q[i] & 0xffff0000u);
        } else {
            w[2 * i] = __half2float(__ushort_as_half((unsigned short) (q[i] & 0xffffu)));
            w[2 * i + 1] = __half2float(__ushort_as_half((unsigned short) (q[i] >> 16)));
        }
    }
}

// sum += w . (a, b) over 8 values, in the row's order
__device__ __forceinline__ float add8(float sum, const float* w, const float4& a, const float4& b) {
    sum = __fmaf_rn(w[0], a.x, sum);
    sum = __fmaf_rn(w[1], a.y, sum);
    sum = __fmaf_rn(w[2], a.z, sum);
    sum = __fmaf_rn(w[3], a.w, sum);
    sum = __fmaf_rn(w[4], b.x, sum);
    sum = __fmaf_rn(w[5], b.y, sum);
    sum = __fmaf_rn(w[6], b.z, sum);
    return __fmaf_rn(w[7], b.w, sum);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// h[e] = silu(gate . x) * (up . x) for the plan's entries e: a warp has one row of both matrices, its lanes 8 columns of
// every 256. NT tokens are held at a time and the weights are read again for the next NT.
template <int TYPE, int NT>
__global__ void __launch_bounds__(kThreads) gate_up_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                                                           const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
                                                           const float* __restrict__ x, size_t up_off, int n_embd, int n_ff, float* __restrict__ h) {
    const int blocks = n_ff / kWarps, g = (int) blockIdx.x / blocks;
    if (g >= *n_groups) return;
    const int lane = threadIdx.x & 31, row = ((int) blockIdx.x % blocks) * kWarps + (int) (threadIdx.x >> 5);
    const size_t at = (size_t) row * (size_t) n_embd * 2;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    const uint4* gate = reinterpret_cast<const uint4*>(blob + at);
    const uint4* up = reinterpret_cast<const uint4*>(blob + up_off + at);
    const int e1 = grp_start[g + 1];
    for (int e = grp_start[g]; e < e1; e += NT) {
        const int nt = min(NT, e1 - e);
        const float4* in[NT];
        float sg[NT], su[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            in[t] = reinterpret_cast<const float4*>(x + (size_t) ent_tok[e + (t < nt ? t : 0)] * (size_t) n_embd);
            sg[t] = su[t] = 0.0f;
        }
        for (int c = lane; c < n_embd / 8; c += 32) {
            float wg[8], wu[8];
            widen<TYPE>(gate[c], wg);
            widen<TYPE>(up[c], wu);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t >= nt) break;
                const float4 a = in[t][2 * c], b = in[t][2 * c + 1];
                sg[t] = add8(sg[t], wg, a, b);
                su[t] = add8(su[t], wu, a, b);
            }
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t >= nt) break;
            const float a = warp_sum(sg[t]), b = warp_sum(su[t]);
            if (lane == 0) h[(size_t) (e + t) * (size_t) n_ff + row] = a / (1.0f + expf(-a)) * b;
        }
    }
}

// out[ent_dst[e]] = down . h[e]: a warp has kDownRows rows
template <int TYPE, int NT>
__global__ void __launch_bounds__(kThreads) down_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                                                        const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
                                                        const float* __restrict__ h, size_t down_off, int n_embd, int n_ff, float* __restrict__ out) {
    const int blocks = n_embd / (kWarps * kDownRows), g = (int) blockIdx.x / blocks;
    if (g >= *n_groups) return;
    const int lane = threadIdx.x & 31, row = (((int) blockIdx.x % blocks) * kWarps + (int) (threadIdx.x >> 5)) * kDownRows;
    const uint4* down = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(grp_ptr[g]) + down_off + (size_t) row * (size_t) n_ff * 2);
    const int e1 = grp_start[g + 1];
    for (int e = grp_start[g]; e < e1; e += NT) {
        const int nt = min(NT, e1 - e);
        const float4* in = reinterpret_cast<const float4*>(h + (size_t) e * (size_t) n_ff);
        float s[kDownRows][NT];
#pragma unroll
        for (int k = 0; k < kDownRows; ++k)
#pragma unroll
            for (int t = 0; t < NT; ++t) s[k][t] = 0.0f;
        for (int c = lane; c < n_ff / 8; c += 32) {
            float w[kDownRows][8];
#pragma unroll
            for (int k = 0; k < kDownRows; ++k) widen<TYPE>(down[k * (n_ff / 8) + c], w[k]);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t >= nt) break;
                const float4 a = in[t * (n_ff / 4) + 2 * c], b = in[t * (n_ff / 4) + 2 * c + 1];
#pragma unroll
                for (int k = 0; k < kDownRows; ++k) s[k][t] = add8(s[k][t], w[k], a, b);
            }
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t >= nt) break;
            float* to = out + (size_t) ent_dst[e + t] * (size_t) n_embd + row;
#pragma unroll
            for (int k = 0; k < kDownRows; ++k) {
                const float v = warp_sum(s[k][t]);
                if (lane == 0) to[k] = v;
            }
        }
    }
}

bool sixteen(int type) { return type == kF16 || type == kBf16; }

template <int NT>
void launch(const strata::kernels::NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
            const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups, const float* x, float* h, float* out, cudaStream_t cs) {
    const int N = (int) L.n_embd, FF = (int) L.n_ff;
    const unsigned gu = (unsigned) (cap_groups * (FF / kWarps)), dn = (unsigned) (cap_groups * (N / (kWarps * kDownRows)));
    if (L.gu_type == kBf16) gate_up_kernel<kBf16, NT><<<gu, kThreads, 0, cs>>>(grp_ptr, grp_start, n_groups, ent_tok, x, L.up_off, N, FF, h);
    else gate_up_kernel<kF16, NT><<<gu, kThreads, 0, cs>>>(grp_ptr, grp_start, n_groups, ent_tok, x, L.up_off, N, FF, h);
    if (L.d_type == kBf16) down_kernel<kBf16, NT><<<dn, kThreads, 0, cs>>>(grp_ptr, grp_start, n_groups, ent_dst, h, L.down_off, N, FF, out);
    else down_kernel<kF16, NT><<<dn, kThreads, 0, cs>>>(grp_ptr, grp_start, n_groups, ent_dst, h, L.down_off, N, FF, out);
}

}  // namespace

bool float16_expert_fits(int gate_up_type, int down_type, int64_t n_embd, int64_t n_ff) noexcept {
    return sixteen(gate_up_type) && sixteen(down_type) && n_embd > 0 && n_ff > 0 && n_embd % 256 == 0 && n_ff % 256 == 0;
}

strata::kernels::NativeExpertLayout float16_expert_layout(int gate_up_type, int down_type, int64_t n_embd, int64_t n_ff) noexcept {
    strata::kernels::NativeExpertLayout L;
    L.gu_type = gate_up_type;
    L.d_type = down_type;
    L.n_embd = n_embd;
    L.n_ff = n_ff;
    L.gu_row = (size_t) n_embd * 2;
    L.d_row = (size_t) n_ff * 2;
    L.up_off = (size_t) n_ff * L.gu_row;
    L.down_off = 2 * L.up_off;
    L.bytes = L.down_off + (size_t) n_embd * L.d_row;
    return L;
}

void float16_expert_grouped(const strata::kernels::NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                            const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups, int tokens,
                            const float* x, void* scratch, float* out, void* stream) {
    if (cap_groups <= 0) return;
    if (!float16_expert_fits(L.gu_type, L.d_type, L.n_embd, L.n_ff)) throw std::invalid_argument("float16_expert_grouped: types or widths");
    const cudaStream_t cs = (cudaStream_t) stream;
    if (tokens <= 1) launch<1>(L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, cap_groups, x, (float*) scratch, out, cs);
    else launch<kMany>(L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, cap_groups, x, (float*) scratch, out, cs);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("float16_expert_grouped: ") + cudaGetErrorString(e));
}

}  // namespace qe::model
