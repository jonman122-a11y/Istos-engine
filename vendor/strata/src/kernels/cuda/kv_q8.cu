// Vendored from Strata (MIT licence), speed-v2 tree 78c1fda0, path src/kernels/cuda/kv_q8.cu.
// Copyright (c) 2026 Niko1221 and the Strata contributors. Full notice: vendor/strata/LICENSE.
// Extended for Istos' resident compressed cache.
// src/kernels/cuda/kv_q8.cu - see include/strata/kernels/kv_q8.hpp.
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/f16_bits.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "kv_q8: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void validate(const QsaShapes& s, const char* what) {
    if (s.head_dim % KV_Q8_GROUP != 0 || s.n_head_kv <= 0 || s.page_size <= 0) {
        std::fprintf(stderr, "kv_q8: %s: head_dim %lld must be a multiple of %d\n", what, (long long) s.head_dim,
                     KV_Q8_GROUP);
        std::exit(1);
    }
}

// One block = one 64-value group of one KV head of K (blockIdx.z = 0) or V (1); 64 threads, one value each.
// MULTI (S26 STRATA_LFUSE): blockIdx.z = 2 * token + (K / V); token j reads step + j * step_stride and its rows at
// kcur / vcur + j * cur_stride - every token's code is the single launch's
template <bool MULTI = false, bool KEY_ONLY = false>
__global__ void kv_append_q8_kernel(int8_t* __restrict__ k_q, int8_t* __restrict__ v_q,
                                    uint16_t* __restrict__ k_scale, uint16_t* __restrict__ v_scale,
                                    const int32_t* __restrict__ table, const int32_t* __restrict__ step,
                                    const float* __restrict__ kcur, const float* __restrict__ vcur, int kv_heads,
                                    int head_dim, int page_size, KvHostPools host, int step_stride = 0,
                                    int cur_stride = 0) {
    if constexpr (MULTI) {
        const int j = KEY_ONLY ? blockIdx.z : blockIdx.z >> 1;
        step += (size_t) j * step_stride;
        kcur += (size_t) j * cur_stride;
        if constexpr (!KEY_ONLY) vcur += (size_t) j * cur_stride;
    }
    const long long pos = (long long) __ldg(step + kStepPos);
    const int h = blockIdx.x, g = blockIdx.y, t = threadIdx.x;
    const bool is_v = !KEY_ONLY && (MULTI ? (blockIdx.z & 1) == 1 : blockIdx.z == 1);
    const int groups = head_dim / KV_Q8_GROUP;
    const float x = (is_v ? vcur : kcur)[h * head_dim + g * KV_Q8_GROUP + t];
    // max |x| over the 64 values: two warps, then combine through shared memory in a fixed order
    float a = fabsf(x);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    __shared__ float warp_max[2];
    if ((t & 31) == 0) warp_max[t >> 5] = a;
    __syncthreads();
    const float amax = fmaxf(warp_max[0], warp_max[1]);
    const uint16_t sbits = f16_from_f32(amax / 127.0f);
    const float sf = f32_from_f16(sbits);                          // quantize against the STORED scale
    int q = 0;
    if (sf > 0.0f) {
        q = __float2int_rn(x / sf);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
    }
    // KV streaming: the host copy (identity layout) always, the VRAM page only if the block is resident
    const long long page = (long long) table[pos / page_size];
    if (page >= 0) {
        const long long row = (page * kv_heads + h) * page_size + (pos % page_size);
        (is_v ? v_q : k_q)[row * head_dim + g * KV_Q8_GROUP + t] = (int8_t) q;
        if (t == 0) (is_v ? v_scale : k_scale)[row * groups + g] = sbits;
    }
    if (host.k_q != nullptr) {
        const long long row = ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size);
        (is_v ? host.v_q : host.k_q)[row * head_dim + g * KV_Q8_GROUP + t] = (int8_t) q;
        if (t == 0) (is_v ? host.v_scale : host.k_scale)[row * groups + g] = sbits;
    }
}

constexpr int kRotDim = 256;

// One block per head row. The first five butterflies are warp-local, the last three cross warps.
__device__ __forceinline__ float fwht256(float x, float* exchange) {
    const int d = threadIdx.x;
    for (int bit = 1; bit < 32; bit <<= 1) {
        const float peer = __shfl_xor_sync(0xffffffffu, x, bit, 32);
        x = (d & bit) != 0 ? peer - x : x + peer;
    }
    for (int bit = 32; bit < kRotDim; bit <<= 1) {
        exchange[d] = x;
        __syncthreads();
        const float peer = exchange[d ^ bit];
        __syncthreads();
        x = (d & bit) != 0 ? peer - x : x + peer;
    }
    return x * (1.0f / 16.0f);
}

__global__ void fwht256_kernel(const float* src, float* dst) {
    __shared__ float exchange[kRotDim];
    const size_t i = (size_t) blockIdx.x * kRotDim + threadIdx.x;
    const float rotated = fwht256(src[i], exchange);
    dst[i] = rotated;
}

template <bool VALUE_ONLY>
__global__ void kv_pack_q4_kernel(uint8_t* k, uint8_t* v, const int32_t* table, const int32_t* steps,
                                  const float* keys, const float* values, int heads, int page_size) {
    const int token = blockIdx.x, h = blockIdx.y % heads;
    const bool is_v = VALUE_ONLY || blockIdx.y >= heads;
    const int64_t pos = steps[(size_t) token * kStepCount + kStepPos];
    const int64_t page = table[pos / page_size];
    if (page < 0) return;
    const int64_t row = (page * heads + h) * page_size + pos % page_size;
    const int d = threadIdx.x, lane = d % QK4_0;
    const size_t src = ((size_t) token * heads + h) * kRotDim + d;
    __shared__ float exchange[kRotDim];
    const float x = fwht256((is_v ? values : keys)[src], exchange);

    // The signed scale maps the largest-magnitude element to -8. A tie uses the lowest lane.
    float extreme = x;
    int best = lane;
    for (int bit = 16; bit > 0; bit >>= 1) {
        const float peer = __shfl_xor_sync(0xffffffffu, extreme, bit, 32);
        const int peer_lane = __shfl_xor_sync(0xffffffffu, best, bit, 32);
        if (fabsf(peer) > fabsf(extreme) || (fabsf(peer) == fabsf(extreme) && peer_lane < best)) {
            extreme = peer;
            best = peer_lane;
        }
    }
    const uint16_t bits = f16_from_f32(extreme * (-1.0f / 8.0f));
    const float scale = f32_from_f16(bits);
    const int q = scale != 0.0f ? max(-8, min(7, __float2int_rn(x / scale))) + 8 : 8;
    const int paired = __shfl_xor_sync(0xffffffffu, q, 16, 32);
    constexpr int blocks_per_head = kRotDim / QK4_0;
    auto* out = reinterpret_cast<block_q4_0*>(is_v ? v : k) + row * blocks_per_head + d / QK4_0;
    if (lane < 16) out->qs[lane] = (uint8_t) (q | (paired << 4));
    if (lane == 0) out->d = bits;
}

// One thread = 4 consecutive values of one cell and head (as the FP16 gather does with uint2).
__global__ void kv_gather_q8_kernel(const int8_t* __restrict__ k_q, const int8_t* __restrict__ v_q,
                                    const uint16_t* __restrict__ k_scale, const uint16_t* __restrict__ v_scale,
                                    const int32_t* __restrict__ table, const int32_t* __restrict__ ids,
                                    const int32_t* __restrict__ step, int kv_heads, int head_dim, int page_size,
                                    uint16_t* __restrict__ k_scratch, uint16_t* __restrict__ v_scratch) {
    const long long n_ids = (long long) __ldg(step + kStepWidth);
    const int per = head_dim / 4;
    const long long total = n_ids * kv_heads * per;
    const long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x;
    if (i >= total) return;
    const long long id = i / (kv_heads * (long long) per);
    const int rem = (int) (i % (kv_heads * (long long) per));
    const int h = rem / per, q4 = rem - h * per;
    const int cell = ids[id];
    const long long page = (long long) table[cell / page_size];
    const long long row = (page * kv_heads + h) * page_size + (cell % page_size);
    const int d = q4 * 4;
    const int groups = head_dim / KV_Q8_GROUP;
    const float ks = f32_from_f16(k_scale[row * groups + d / KV_Q8_GROUP]);
    const float vs = f32_from_f16(v_scale[row * groups + d / KV_Q8_GROUP]);
    const char4 kc = reinterpret_cast<const char4*>(k_q + row * head_dim)[q4];
    const char4 vc = reinterpret_cast<const char4*>(v_q + row * head_dim)[q4];
    ushort4 ko, vo;
    ko.x = f16_from_f32((float) kc.x * ks); ko.y = f16_from_f32((float) kc.y * ks);
    ko.z = f16_from_f32((float) kc.z * ks); ko.w = f16_from_f32((float) kc.w * ks);
    vo.x = f16_from_f32((float) vc.x * vs); vo.y = f16_from_f32((float) vc.y * vs);
    vo.z = f16_from_f32((float) vc.z * vs); vo.w = f16_from_f32((float) vc.w * vs);
    const long long dst = (id * kv_heads + h) * (long long) per + q4;
    reinterpret_cast<ushort4*>(k_scratch)[dst] = ko;
    reinterpret_cast<ushort4*>(v_scratch)[dst] = vo;
}

}  // namespace

void fwht256_cuda(const float* src, float* dst, int64_t n_rows, void* stream) {
    if (n_rows <= 0) return;
    fwht256_kernel<<<(unsigned) n_rows, kRotDim, 0, (cudaStream_t) stream>>>(src, dst);
    check("fwht256 launch");
}

void kv_append_packed_steps(uint8_t* k, uint8_t* v, uint16_t* k_scale, const int32_t* page_table,
                            const int32_t* steps, const float* keys, const float* values, int n_tokens,
                            const QsaShapes& s, void* stream) {
    if (n_tokens <= 0) return;
    const int heads = (int) s.n_head_kv, page_size = (int) s.page_size;
    const auto cs = (cudaStream_t) stream;
    if (k_scale) {
        // Use the same group quantization as the INT8 cache, without visiting the V pool.
        // The first grid dimension is the token for the packed writer; the INT8 grid's z is bounded in each launch.
        for (int t = 0; t < n_tokens; t += 65535) {
            const int count = n_tokens - t < 65535 ? n_tokens - t : 65535;
            const int stride = heads * kRotDim;
            const dim3 grid(heads, kRotDim / KV_Q8_GROUP, count);
            kv_append_q8_kernel<true, true><<<grid, KV_Q8_GROUP, 0, cs>>>(
                reinterpret_cast<int8_t*>(k), nullptr, k_scale, nullptr, page_table,
                steps + (size_t) t * kStepCount, keys + (size_t) t * stride, nullptr, heads, kRotDim,
                page_size, KvHostPools{}, kStepCount, stride);
            check("kv_append_packed_steps INT8 K launch");
        }
        kv_pack_q4_kernel<true><<<dim3(n_tokens, heads), kRotDim, 0, cs>>>(k, v, page_table, steps, keys, values,
                                                                         heads, page_size);
    } else {
        kv_pack_q4_kernel<false><<<dim3(n_tokens, 2 * heads), kRotDim, 0, cs>>>(k, v, page_table, steps, keys, values,
                                                                              heads, page_size);
    }
    check("kv_append_packed_steps Q4 launch");
}

void kv_append_q8_step(int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale, const int32_t* page_table,
                       const int32_t* step, const float* kcur, const float* vcur, const QsaShapes& s, void* stream,
                       const KvHostPools* host) {
    validate(s, "kv_append_q8");
    const dim3 grid((unsigned) s.n_head_kv, (unsigned) (s.head_dim / KV_Q8_GROUP), 2);
    kv_append_q8_kernel<<<grid, KV_Q8_GROUP, 0, (cudaStream_t) stream>>>(
        k_q, v_q, k_scale, v_scale, page_table, step, kcur, vcur, (int) s.n_head_kv, (int) s.head_dim,
        (int) s.page_size, host ? *host : KvHostPools{});
    check("kv_append_q8 launch");
}

void kv_append_q8_steps(int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale, const int32_t* page_table,
                        const int32_t* step, int step_stride, const float* kcur, const float* vcur, int cur_stride,
                        int n_tok, const QsaShapes& s, void* stream, const KvHostPools* host) {
    validate(s, "kv_append_q8 (steps)");
    if (n_tok < 1) return;
    const dim3 grid((unsigned) s.n_head_kv, (unsigned) (s.head_dim / KV_Q8_GROUP), (unsigned) (2 * n_tok));
    kv_append_q8_kernel<true><<<grid, KV_Q8_GROUP, 0, (cudaStream_t) stream>>>(
        k_q, v_q, k_scale, v_scale, page_table, step, kcur, vcur, (int) s.n_head_kv, (int) s.head_dim,
        (int) s.page_size, host ? *host : KvHostPools{}, step_stride, cur_stride);
    check("kv_append_q8 (steps) launch");
}

void kv_gather_q8_step(const int8_t* k_q, const int8_t* v_q, const uint16_t* k_scale, const uint16_t* v_scale,
                       const int32_t* page_table, const int32_t* ids, const int32_t* step, int64_t max_ids,
                       const QsaShapes& s, uint16_t* k_scratch, uint16_t* v_scratch, void* stream) {
    validate(s, "kv_gather_q8");
    if (max_ids <= 0) return;
    const long long total = max_ids * s.n_head_kv * (s.head_dim / 4);
    const unsigned blocks = (unsigned) ((total + 255) / 256);
    kv_gather_q8_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(
        k_q, v_q, k_scale, v_scale, page_table, ids, step, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size,
        k_scratch, v_scratch);
    check("kv_gather_q8 launch");
}

}  // namespace strata::kernels
