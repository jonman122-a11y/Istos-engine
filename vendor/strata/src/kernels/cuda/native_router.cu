// Vendored from Strata (MIT licence), speed-v2 tree 78c1fda0, path src/kernels/cuda/native_router.cu.
// Copyright (c) 2026 Niko1221 and the Strata contributors. Full notice: vendor/strata/LICENSE.
// Modified by Istos Engine since vendoring (git log -- this file): router top-k and the device expert plan in one launch, then the warp-grouped plan and compact-key top-k; the same launch reporting to the host.
// Adapted from topk-moe.cu/common.cuh in llama.cpp
// 3cf03257f219afbe7334045ff7c6a06ac68c627d; finite F32, 512-expert/10-output path.
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#include <string>
#include <cstdlib>
#include "strata/kernels/native_router.hpp"
#include <cuda_runtime.h>
#include <cuda/atomic>
#include <atomic>
#include <cfloat>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <stdexcept>

namespace strata::kernels {
namespace {
std::atomic<bool> enabled{false};
__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) value += __shfl_xor_sync(0xffffffffu, value, mask, 32);
    return value;
}
__device__ __forceinline__ float warp_max(float value) {
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, mask, 32));
    return value;
}
__launch_bounds__(256, 1)
__global__ void route(const float* __restrict__ logits, int32_t* __restrict__ ids,
                      float* __restrict__ weights) {
    // Preserve the pinned 32x8 block geometry; only row zero is active here.
    // blockIdx.x = the token (a multi-token launch; 0 for the single one)
    logits += (size_t) blockIdx.x * 512; ids += (size_t) blockIdx.x * 10; weights += (size_t) blockIdx.x * 10;
    if (threadIdx.y != 0) return;
    const int lane = threadIdx.x;
    float values[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) values[i] = logits[lane + i * 32];
    __syncthreads();
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < 16; ++i) maximum = max(maximum, values[i]);
    maximum = warp_max(maximum);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    const float reciprocal = 1.0f / warp_sum(sum);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] *= reciprocal;
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
    }
    float selected = 0.0f, selected_sum = 0.0f;
    for (int rank = 0; rank < 10; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < 16; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        if ((expert & 31) == lane) {
            values[expert / 32] = -INFINITY;
            ids[rank] = expert;
            // Deliberately accumulate by WINNING EXPERT lane, not output rank.
            // Multiple selected experts in one lane add in selection order.
            selected_sum += best;
        }
        if (rank == lane) selected = best;
    }
    selected_sum = max(warp_sum(selected_sum), 6.103515625e-5f);
    const float inverse_selected_sum = 1.0f / selected_sum;
    if (lane < 10) weights[lane] = selected * inverse_selected_sum;
}
__launch_bounds__(256, 1)
__global__ void route_multi(const float* __restrict__ logits, int32_t* __restrict__ ids,
                            float* __restrict__ weights, int n_tok) {
    const int tk = (int) blockIdx.x * 8 + (int) threadIdx.y;
    if (tk >= n_tok) return;
    logits += (size_t) tk * 512; ids += (size_t) tk * 10; weights += (size_t) tk * 10;
    const int lane = threadIdx.x;
    float values[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) values[i] = logits[lane + i * 32];
    __syncwarp();
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < 16; ++i) maximum = max(maximum, values[i]);
    maximum = warp_max(maximum);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    const float reciprocal = 1.0f / warp_sum(sum);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] *= reciprocal;
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
    }
    float selected = 0.0f, selected_sum = 0.0f;
    for (int rank = 0; rank < 10; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < 16; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        if ((expert & 31) == lane) {
            values[expert / 32] = -INFINITY;
            ids[rank] = expert;
            selected_sum += best;
        }
        if (rank == lane) selected = best;
    }
    selected_sum = max(warp_sum(selected_sum), 6.103515625e-5f);
    const float inverse_selected_sum = 1.0f / selected_sum;
    if (lane < 10) weights[lane] = selected * inverse_selected_sum;
}
// The same contract for other (experts, top-k) shapes - Qwen3.6-35B-A3B's 256 / 8 - one warp per token, n_tok tokens
// (8 per block).  The 512 / 10 path keeps its own kernels above (the Flash-Next bits), this template is only used
// for the other shapes.
template <int NE, int K>
__launch_bounds__(256, 1)
__global__ void route_topk(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights,
                           int n_tok) {
    static_assert(NE % 32 == 0 && K <= 32, "experts in whole warps, at most 32 picks");
    constexpr int V = NE / 32;
    const int tk = (int) blockIdx.x * 8 + (int) threadIdx.y;
    if (tk >= n_tok) return;
    logits += (size_t) tk * NE; ids += (size_t) tk * K; weights += (size_t) tk * K;
    const int lane = threadIdx.x;
    float values[V];
#pragma unroll
    for (int i = 0; i < V; ++i) values[i] = logits[lane + i * 32];
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < V; ++i) maximum = max(maximum, values[i]);
    maximum = warp_max(maximum);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < V; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    const float reciprocal = 1.0f / warp_sum(sum);
#pragma unroll
    for (int i = 0; i < V; ++i) {
        values[i] *= reciprocal;
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
    }
    float selected = 0.0f, selected_sum = 0.0f;
    for (int rank = 0; rank < K; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < V; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        if ((expert & 31) == lane) {
            values[expert / 32] = -INFINITY;
            ids[rank] = expert;
            selected_sum += best;
        }
        if (rank == lane) selected = best;
    }
    selected_sum = max(warp_sum(selected_sum), 6.103515625e-5f);
    const float inverse_selected_sum = 1.0f / selected_sum;
    if (lane < K) weights[lane] = selected * inverse_selected_sum;
}
// Istos (Zeus review 10 item 2): Qwen4's router top-k (route_topk<256, 8> above, copied operation for
// operation in this --use_fast_math file: one warp per token, the same softmax, picks and weights) and then, in the same block, the cache-hit plan
// of Istos's plan_cache_hits_par_kernel (src/model/device_plan.cu) over the n_tok * 8 picks (the same groups, order and entries). One launch and no
// global round trip for the ids instead of two single-block kernels. n_tok <= 8 (one block of 32 x 8 threads).
__device__ __forceinline__ float rt_warp_sum(float value) {
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) value += __shfl_xor_sync(0xffffffffu, value, mask, 32);
    return value;
}
__device__ __forceinline__ float rt_warp_max(float value) {
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, mask, 32));
    return value;
}
// Istos (Hermes's fused router) - two
// independent switches over the same outputs, bit for bit (QE_ROUTER_SHADOW checks them on live traffic):
//  GROUP (QE_ROUTER_GROUP=1): for n_tok <= 4 (n <= 32 picks, one warp) warp 0 builds the plan with __match_any_sync and a
//    shuffle prefix sum instead of the per-entry scans and thread 0's serial pass: the same groups in first-occurrence
//    order, the same entries in pick order, the same terminal offset. Wider windows keep the block's plan below.
//  SEL (QE_ROUTER_SELECT): 1 "wide" - the 5-step shuffle argmax as two __reduce_max_sync over an order-preserving key
//    (the score's bits; then the lowest expert among equal keys); 2 "compact" - when every score within 2^24 ulps of the
//    softmax maximum (the reciprocal) fits a 24-bit distance and at least K of them qualify, one __reduce_max_sync per
//    rank over (24-bit closeness << 8 | 255 - expert); otherwise (a warp-uniform test) the native loop.
// Both keep the native tie rule (the higher score, then the lower expert) and the FP32 bits of every score and weight.
template<bool GROUP, int SEL>
__device__ __forceinline__ void route_plan_body(const float* __restrict__ logits, int32_t* __restrict__ ids_out,
                                                float* __restrict__ weights_out, int n_tok,
                                                const unsigned long long* __restrict__ tab, unsigned long long* grp_ptr,
                                                int32_t* grp_start, int32_t* ent_dst, int32_t* ent_tok, int32_t* n_groups,
                                                int32_t* s_id, int32_t* s_cnt, int32_t* s_g, int32_t* s_e) {
    constexpr int NE = 256, K = 8, V = NE / 32;
    const int tk = (int) threadIdx.y;
    const int lane = threadIdx.x;
    if (tk < n_tok) {
        const float* lg = logits + (size_t) tk * NE;
        int32_t* ids = ids_out + (size_t) tk * K;
        float* weights = weights_out + (size_t) tk * K;
        float values[V];
#pragma unroll
        for (int i = 0; i < V; ++i) values[i] = lg[lane + i * 32];
        float maximum = -INFINITY;
#pragma unroll
        for (int i = 0; i < V; ++i) maximum = max(maximum, values[i]);
        maximum = rt_warp_max(maximum);
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < V; ++i) {
            values[i] = expf(values[i] - maximum);
            sum += values[i];
        }
        const float reciprocal = 1.0f / rt_warp_sum(sum);
#pragma unroll
        for (int i = 0; i < V; ++i) {
            values[i] *= reciprocal;
            if (__isnanf(values[i])) values[i] = -FLT_MAX;
        }
        float selected = 0.0f, selected_sum = 0.0f;
        bool packed = false;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        if constexpr (SEL == 2) {   // the guarded compact key (Hermes's selection.py, _PREFLIGHT and _PACKED)
            // One warp per token. Use the existing reciprocal and keep its FP32 bits.
            constexpr unsigned range = 0x00ffffffu;
            const unsigned anchor = __float_as_uint(reciprocal);
            unsigned keys[V], votes = 0;
#pragma unroll
            for (int i = 0; i < V; ++i) {
                const unsigned bits = __float_as_uint(values[i]);
                const unsigned distance = anchor - bits;
                const bool invalid = bits > anchor || bits >= 0x7f800000u;
                const bool keep = distance < range && !invalid;
                votes += invalid ? 512u : (unsigned) keep;
                keys[i] = keep ? (((range - distance) << 8) | (255u - (lane + i * 32))) : 0u;
            }
            const unsigned total = __reduce_add_sync(0xffffffffu, votes);
            // A valid anchor guarantees even the smallest retained score is normal.
            packed = anchor >= 0x017ffffeu && anchor < 0x7f800000u && total >= K && total <= NE;   // warp-uniform
            if (packed) {
#pragma unroll
                for (int rank = 0; rank < K; ++rank) {
                    unsigned local = keys[0];
#pragma unroll
                    for (int i = 1; i < V; ++i) local = max(local, keys[i]);
                    const unsigned winner = __reduce_max_sync(0xffffffffu, local);
                    const int expert = 255 - (int) (winner & 255u);
                    const float best = __uint_as_float(anchor - (range - (winner >> 8)));
                    // The winning key is unique and nonzero. Avoid dynamic register indexing.
#pragma unroll
                    for (int i = 0; i < V; ++i)
                        if (keys[i] == winner) keys[i] = 0u;
                    if ((expert & 31) == lane) {
                        ids[rank] = expert;
                        s_id[tk * K + rank] = expert;
                        selected_sum += best;
                    }
                    if (rank == lane) selected = best;
                }
            }
        }
#endif
        if (!packed) {   // the native selection (SEL 0 and 1 always; SEL 2 when the compact key does not apply)
            for (int rank = 0; rank < K; ++rank) {
                float best = values[0];
                int expert = lane;
#pragma unroll
                for (int i = 1; i < V; ++i) {
                    if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
                }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                if constexpr (SEL == 1) {   // two maxima (Hermes's selection.py, _WIDE)
                    // Preserve the order of -infinity (retired), -FLT_MAX (invalid)
                    // and all nonnegative scores. The original lane already broke local ties.
                    const unsigned bits = __float_as_uint(best);
                    const unsigned key = bits ^ ((bits >> 31) ? 0xffffffffu : 0x80000000u);
                    const unsigned top = __reduce_max_sync(0xffffffffu, key);
                    const unsigned id_word = key == top ? 255u - (unsigned) expert : 0u;
                    expert = 255 - (int) __reduce_max_sync(0xffffffffu, id_word);
                    best = __uint_as_float(top ^ ((top >> 31) ? 0x80000000u : 0xffffffffu));
                } else
#endif
                {
#pragma unroll
                    for (int mask = 16; mask; mask >>= 1) {
                        const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
                        const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
                        if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
                    }
                }
                if ((expert & 31) == lane) {
                    values[expert / 32] = -INFINITY;
                    ids[rank] = expert;
                    s_id[tk * K + rank] = expert;
                    selected_sum += best;
                }
                if (rank == lane) selected = best;
            }
        }
        selected_sum = max(rt_warp_sum(selected_sum), 6.103515625e-5f);
        const float inverse_selected_sum = 1.0f / selected_sum;
        if (lane < K) weights[lane] = selected * inverse_selected_sum;
    }
    __syncthreads();
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
    if constexpr (GROUP) {   // Hermes's generate.py GROUP: one warp builds the plan for up to 4 tokens (32 picks)
        if (n_tok <= 4) {
            if (tk == 0) {
                const int n = n_tok * K;
                const int id = lane < n ? s_id[lane] : 256;
                const unsigned long long ptr = lane < n ? tab[id] : 0ull;
                const unsigned members = __match_any_sync(0xffffffffu, id);
                const int leader = __ffs(members) - 1;
                const int rank = __popc(members & ((1u << lane) - 1u));
                const int add = (ptr && !rank) ? 256 + __popc(members) : 0;   // one group (256) and its entry count
                int prefix = add;
#pragma unroll
                for (int delta = 1; delta < 32; delta <<= 1) {
                    const int part = __shfl_up_sync(0xffffffffu, prefix, delta);
                    if (lane >= delta) prefix += part;
                }
                const int start = __shfl_sync(0xffffffffu, prefix - add, leader);
                if (ptr) {
                    const int group = start >> 8;
                    const int slot = (start & 255) + rank;
                    if (lane == leader) {
                        grp_ptr[group] = ptr;
                        grp_start[group] = slot;
                    }
                    ent_dst[slot] = lane;
                    ent_tok[slot] = lane / K;
                }
                if (lane == 31) {
                    grp_start[prefix >> 8] = prefix & 255;
                    *n_groups = prefix >> 8;
                }
            }
            return;
        }
    }
#endif
    // Pascal uses the block plan for every token count.
    // ---- plan_cache_hits_par_kernel over the n = n_tok * K picks (thread i = entry i)
    const int n = n_tok * K;
    const int i = (int) (threadIdx.y * 32 + threadIdx.x);
    const int e = i < n ? s_id[i] : -1;
    const unsigned long long p = i < n ? tab[e] : 0ull;
    int cnt = 0;
    if (p != 0ull) {
        bool first = true;
        for (int j = 0; j < i; ++j)
            if (s_id[j] == e) { first = false; break; }
        if (first)
            for (int j = i; j < n; ++j) cnt += s_id[j] == e;
    }
    s_cnt[i] = cnt;
    __syncthreads();
    if (i == 0) {
        int g = 0, en = 0;
        for (int j = 0; j < n; ++j) {
            s_g[j] = g;
            s_e[j] = en;
            if (s_cnt[j] > 0) { ++g; en += s_cnt[j]; }
        }
        grp_start[g] = en;
        *n_groups = g;
    }
    __syncthreads();
    if (cnt > 0) {
        const int g = s_g[i];
        int en = s_e[i];
        grp_ptr[g] = p;
        grp_start[g] = en;
        for (int j = i; j < n; ++j)
            if (s_id[j] == e) { ent_dst[en] = j; ent_tok[en] = j / K; ++en; }
    }
}
template<bool GROUP, int SEL>
__launch_bounds__(256, 1)
__global__ void route_topk_plan_kernel(const float* __restrict__ logits, int32_t* __restrict__ ids_out, float* __restrict__ weights_out,
                                       int n_tok, const unsigned long long* __restrict__ tab, unsigned long long* grp_ptr,
                                       int32_t* grp_start, int32_t* ent_dst, int32_t* ent_tok, int32_t* n_groups) {
    __shared__ int32_t s_id[256];
    __shared__ int32_t s_cnt[256];
    __shared__ int32_t s_g[256];
    __shared__ int32_t s_e[256];
    route_plan_body<GROUP, SEL>(logits, ids_out, weights_out, n_tok, tab, grp_ptr, grp_start, ent_dst, ent_tok, n_groups,
                                s_id, s_cnt, s_g, s_e);
}
// The same, and the report to the host (native_router.hpp, RouterTell).
template<bool GROUP, int SEL>
__launch_bounds__(256, 1)
__global__ void route_topk_plan_tell_kernel(const float* __restrict__ logits, int32_t* __restrict__ ids_out, float* __restrict__ weights_out,
                                            int n_tok, const unsigned long long* __restrict__ tab, unsigned long long* grp_ptr,
                                            int32_t* grp_start, int32_t* ent_dst, int32_t* ent_tok, int32_t* n_groups,
                                            const float4* __restrict__ x, int n4, unsigned long long* told, float4* x_host,
                                            unsigned long long* here) {
    constexpr int K = 8;
    __shared__ int32_t s_id[256];
    __shared__ int32_t s_cnt[256];
    __shared__ int32_t s_g[256];
    __shared__ int32_t s_e[256];
    route_plan_body<GROUP, SEL>(logits, ids_out, weights_out, n_tok, tab, grp_ptr, grp_start, ent_dst, ent_tok, n_groups,
                                s_id, s_cnt, s_g, s_e);
    __syncthreads();
    const int i = (int) (threadIdx.y * 32 + threadIdx.x);
    if (i < n_tok) {
        unsigned long long word = 0;
        for (int e = 0; e < K; ++e) word |= (unsigned long long) s_id[i * K + e] << (8 * e);
        cuda::atomic_ref<unsigned long long, cuda::thread_scope_system>(told[i]).store(word, cuda::memory_order_relaxed);
    }
    if (i < n_tok * K) s_cnt[i] = tab[s_id[i]] == 0ull;
    __syncthreads();
    unsigned long long lacks = 0;
    for (int t = 0; t < n_tok; ++t) {
        unsigned missing = 0;
        for (int e = 0; e < K; ++e) missing |= (unsigned) s_cnt[t * K + e] << e;
        if (!missing) continue;
        lacks |= (unsigned long long) missing << (K * t);
        for (int c = i; c < n4; c += 256) x_host[(size_t) t * n4 + c] = x[(size_t) t * n4 + c];
    }
    if (!lacks) return;
    __threadfence_system();   // every thread's part is with the host before the word that says so
    __syncthreads();
    if (i == 0) cuda::atomic_ref<unsigned long long, cuda::thread_scope_system>(*here).store(lacks, cuda::memory_order_release);
}
// QE_ROUTER_SHADOW=1: after the selected kernel, the native one (GROUP off, SEL 0) again into device scratch, and every
// output compared bit for bit. rs_stats: [0] calls, [1] calls with any difference, [2] ids, [3] weights, [4] group
// counts, [5] groups (pointer or start, the terminal offset included), [6] entries (destination or token), [7] calls
// with n_tok <= 4 (where GROUP takes the warp path).
__device__ int32_t rs_ids[64], rs_gstart[65], rs_edst[64], rs_etok[64], rs_ng;
__device__ float rs_w[64];
__device__ unsigned long long rs_gptr[65];
__device__ unsigned long long rs_stats[8];
__launch_bounds__(256, 1)
__global__ void route_plan_shadow_kernel(const float* __restrict__ logits, const int32_t* __restrict__ ids,
                                         const float* __restrict__ weights, int n_tok, const unsigned long long* __restrict__ tab,
                                         const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* ent_dst,
                                         const int32_t* ent_tok, const int32_t* n_groups) {
    __shared__ int32_t s_id[256];
    __shared__ int32_t s_cnt[256];
    __shared__ int32_t s_g[256];
    __shared__ int32_t s_e[256];
    __shared__ int s_diff[5];
    const int t = (int) (threadIdx.y * 32 + threadIdx.x);
    if (t < 5) s_diff[t] = 0;   // ordered before the checks by the body's barriers
    route_plan_body<false, 0>(logits, rs_ids, rs_w, n_tok, tab, rs_gptr, rs_gstart, rs_edst, rs_etok, &rs_ng, s_id, s_cnt, s_g, s_e);
    __syncthreads();
    const int n = n_tok * 8, ng = rs_ng, total = rs_gstart[ng];
    if (t < n) {
        if (ids[t] != rs_ids[t]) atomicAdd(&s_diff[0], 1);
        if (__float_as_uint(weights[t]) != __float_as_uint(rs_w[t])) atomicAdd(&s_diff[1], 1);
    }
    if (t == 0 && *n_groups != ng) atomicAdd(&s_diff[2], 1);
    if (t <= ng && (grp_start[t] != rs_gstart[t] || (t < ng && grp_ptr[t] != rs_gptr[t]))) atomicAdd(&s_diff[3], 1);
    if (t < total && (ent_dst[t] != rs_edst[t] || ent_tok[t] != rs_etok[t])) atomicAdd(&s_diff[4], 1);
    __syncthreads();
    if (t == 0) {
        atomicAdd(&rs_stats[0], 1ull);
        if (s_diff[0] + s_diff[1] + s_diff[2] + s_diff[3] + s_diff[4]) atomicAdd(&rs_stats[1], 1ull);
        for (int k = 0; k < 5; ++k)
            if (s_diff[k]) atomicAdd(&rs_stats[2 + k], (unsigned long long) s_diff[k]);
        if (n_tok <= 4) atomicAdd(&rs_stats[7], 1ull);
    }
}
struct RouterChoice { bool group; int sel; bool shadow; };
const RouterChoice& router_choice() {   // read once, before any graph captures a router launch
    // On by default (MEASURED 2026-12-12: bit for bit the native outputs on 75,640 live router calls, +2.0% decode):
    // QE_ROUTER_GROUP=0 keeps the block's plan, QE_ROUTER_SELECT=native (or wide) the shuffle selection (or two maxima).
    static const RouterChoice c = [] {
        RouterChoice r{true, 2, false};
        const char* g = std::getenv("QE_ROUTER_GROUP");
        r.group = !(g != nullptr && g[0] == '0');
        const std::string s = std::getenv("QE_ROUTER_SELECT") ? std::getenv("QE_ROUTER_SELECT") : "compact";
        r.sel = s == "native" || s == "0" ? 0 : s == "wide" ? 1 : 2;
        const char* sh = std::getenv("QE_ROUTER_SHADOW");
        r.shadow = sh != nullptr && sh[0] == '1';
        return r;
    }();
    return c;
}
template<bool GROUP>
void launch_route_plan(int sel, cudaStream_t s, const float* logits, int32_t* ids, float* weights, int n_tok,
                       const unsigned long long* tab, unsigned long long* grp_ptr, int32_t* grp_start, int32_t* ent_dst,
                       int32_t* ent_tok, int32_t* n_groups) {
    if (sel == 1)
        route_topk_plan_kernel<GROUP, 1><<<1, dim3(32, 8), 0, s>>>(logits, ids, weights, n_tok, tab, grp_ptr, grp_start, ent_dst, ent_tok, n_groups);
    else if (sel == 2)
        route_topk_plan_kernel<GROUP, 2><<<1, dim3(32, 8), 0, s>>>(logits, ids, weights, n_tok, tab, grp_ptr, grp_start, ent_dst, ent_tok, n_groups);
    else
        route_topk_plan_kernel<GROUP, 0><<<1, dim3(32, 8), 0, s>>>(logits, ids, weights, n_tok, tab, grp_ptr, grp_start, ent_dst, ent_tok, n_groups);
}
bool valid(const void* p, size_t bytes) {
    const auto address = reinterpret_cast<uintptr_t>(p);
    return p && address % 4 == 0 && bytes <= UINTPTR_MAX - address;
}
bool overlap(const void* a, size_t an, const void* b, size_t bn) {
    const auto ap = reinterpret_cast<uintptr_t>(a), bp = reinterpret_cast<uintptr_t>(b);
    return ap < bp + bn && bp < ap + an;
}
}
void native_router_set_enabled(bool value) { enabled.store(value, std::memory_order_relaxed); }
bool native_router_enabled() { return enabled.load(std::memory_order_relaxed); }
void native_router_top10(const float* logits, int32_t* ids, float* weights, void* stream) {
    if (!stream || !valid(logits, 512 * 4) || !valid(ids, 10 * 4) || !valid(weights, 10 * 4)
        || overlap(logits, 512 * 4, ids, 10 * 4) || overlap(logits, 512 * 4, weights, 10 * 4)
        || overlap(ids, 10 * 4, weights, 10 * 4))
        throw std::invalid_argument("native router requires a stream, aligned spans, and disjoint outputs");
    route<<<1, dim3(32, 8), 0, static_cast<cudaStream_t>(stream)>>>(logits, ids, weights);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
void native_router_top10_multi(const float* logits, int32_t* ids, float* weights, int n_tok, void* stream) {
    if (!stream || n_tok < 1 || !valid(logits, (size_t) n_tok * 512 * 4) || !valid(ids, (size_t) n_tok * 10 * 4) ||
        !valid(weights, (size_t) n_tok * 10 * 4))
        throw std::invalid_argument("native router (multi) requires a stream and aligned [n,512]/[n,10] buffers");
    route_multi<<<(unsigned) ((n_tok + 7) / 8), dim3(32, 8), 0, static_cast<cudaStream_t>(stream)>>>(logits, ids, weights, n_tok);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
bool native_router_topk_supported(int n_expert, int k) { return (n_expert == 512 && k == 10) || (n_expert == 256 && k == 8); }
void native_router_topk(const float* logits, int32_t* ids, float* weights, int n_expert, int k, int n_tok, void* stream) {
    if (n_expert == 512 && k == 10) {   // Flash-Next: the pinned kernels above, unchanged
        if (n_tok == 1) native_router_top10(logits, ids, weights, stream);
        else native_router_top10_multi(logits, ids, weights, n_tok, stream);
        return;
    }
    if (!stream || n_tok < 1 || !native_router_topk_supported(n_expert, k) ||
        !valid(logits, (size_t) n_tok * n_expert * 4) || !valid(ids, (size_t) n_tok * k * 4) ||
        !valid(weights, (size_t) n_tok * k * 4))
        throw std::invalid_argument("native_router_topk: a stream, a supported (experts, k) and aligned buffers");
    route_topk<256, 8><<<(unsigned) ((n_tok + 7) / 8), dim3(32, 8), 0, static_cast<cudaStream_t>(stream)>>>(
        logits, ids, weights, n_tok);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

// STRATA_ROUTE_RESIDENT (EXPERIMENTAL, opt-in, changes the output): residency-biased routing for 512 x 10.
// After the top-10: for the ranks lo..hi a non-resident expert is replaced by the best resident expert not already
// picked when its logit is within `margin` of the replaced one; the weights are then the softmax of the selected
// logits (the router's renormalisation).  Tokens without a swap keep the router's exact bits.
// stats (device, 4 x uint64): [0] tail entries seen, [1] swaps, [2] non-resident entries before, [3] after.
//
// One warp per token.  This used to be one THREAD per token scanning all 512 experts (4 ranks x 512 x 12 scalar
// ops on up to 6 threads): 45 us per layer, 2.2 ms of a 19.4 ms window, which is exactly what the option saved in
// PCIe experts (~2.4 ms) - the swap cost as much as the misses it removed.  The ranks are still visited in order
// (a swap changes the set already picked), but the scan is coalesced (lane j reads f = j, j + 32, ...) and reduced
// within the warp.  The bits are unchanged: a strictly greater logit wins, the smallest expert index breaks ties,
// and the softmax is the same expression.
__global__ void route_resident_k(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights,
                                 const int32_t* __restrict__ res, int n_tok, float margin, int lo, int hi,
                                 unsigned long long* __restrict__ stats) {
    const int t = blockIdx.x;
    if (t >= n_tok) return;
    const int lane = (int) threadIdx.x;
    const float* l = logits + (size_t) t * 512;
    int32_t* id = ids + (size_t) t * 10;
    int32_t my[10];
    for (int r = 0; r < 10; ++r) my[r] = id[r];
    int swaps = 0, tail = 0, before = 0;
    if (lane == 0)
        for (int r = 0; r < 10; ++r) before += res[my[r]] < 0;
    for (int r = lo; r <= hi && r < 10; ++r) {
        const int e = my[r];
        if (res[e] >= 0) continue;                      // already resident: uniform across the warp
        if (lane == 0) ++tail;
        float bv = -INFINITY;
        int bi = -1;
        for (int f = lane; f < 512; f += 32) {
            if (res[f] < 0) continue;
            bool used = false;
            for (int q = 0; q < 10; ++q) used |= my[q] == f;
            if (used) continue;
            if (l[f] > bv) { bv = l[f]; bi = f; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) { bv = ov; bi = oi; }
        }
        if (lane == 0 && bi >= 0 && l[e] - bv <= margin) { my[r] = bi; ++swaps; }
        my[r] = __shfl_sync(0xffffffffu, my[r], 0);     // all lanes keep the same picked set
    }
    int after = 0;
    if (lane == 0)
        for (int r = 0; r < 10; ++r) after += res[my[r]] < 0;
    const int sw = __shfl_sync(0xffffffffu, swaps, 0);
    if (sw) {
        float m = -INFINITY;
        for (int r = 0; r < 10; ++r) m = fmaxf(m, l[my[r]]);
        float ex[10], sum = 0.0f;
        for (int r = 0; r < 10; ++r) { ex[r] = expf(l[my[r]] - m); sum += ex[r]; }
        for (int r = 0; r < 10; ++r) weights[(size_t) t * 10 + r] = ex[r] / sum;
    }
    if (lane == 0) {
        for (int r = 0; r < 10; ++r) id[r] = my[r];
        if (stats) {
            atomicAdd(stats + 0, (unsigned long long) tail);
            atomicAdd(stats + 1, (unsigned long long) sw);
            atomicAdd(stats + 2, (unsigned long long) before);
            atomicAdd(stats + 3, (unsigned long long) after);
        }
    }
}
void native_route_resident(const float* logits, int32_t* ids, float* weights, const int32_t* res_layer, int n_tok, float margin,
                           int rank_lo, int rank_hi, unsigned long long* stats, void* stream) {
    if (!stream || n_tok < 1 || !res_layer) throw std::invalid_argument("native_route_resident: bad arguments");
    route_resident_k<<<(unsigned) n_tok, 32, 0, static_cast<cudaStream_t>(stream)>>>(
        logits, ids, weights, res_layer, n_tok, margin, rank_lo, rank_hi, stats);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
bool native_router_topk_plan(const float* logits, int32_t* ids, float* weights, int n_tok, const unsigned long long* tab,
                     unsigned long long* grp_ptr, int32_t* grp_start, int32_t* ent_dst, int32_t* ent_tok, int32_t* n_groups,
                     void* stream, const RouterTell* tell) {
    static const bool on = [] { const char* v = std::getenv("QE_ROUTE_PLAN"); return !(v && v[0] == '0'); }();
    if (!on || n_tok < 1 || n_tok > 8) return false;
    const RouterChoice& c = router_choice();
    const auto s = (cudaStream_t) stream;
    if (tell != nullptr) {
        if (!c.group || c.sel != 2 || tell->n_embd % 4 != 0 || (((uintptr_t) tell->x | (uintptr_t) tell->x_host) & 15) != 0) return false;
        route_topk_plan_tell_kernel<true, 2><<<1, dim3(32, 8), 0, s>>>(logits, ids, weights, n_tok, tab, grp_ptr, grp_start, ent_dst, ent_tok, n_groups,
            (const float4*) tell->x, tell->n_embd / 4, tell->ids, (float4*) tell->x_host, tell->here);
    } else if (c.group) launch_route_plan<true>(c.sel, s, logits, ids, weights, n_tok, tab, grp_ptr, grp_start, ent_dst, ent_tok, n_groups);
    else launch_route_plan<false>(c.sel, s, logits, ids, weights, n_tok, tab, grp_ptr, grp_start, ent_dst, ent_tok, n_groups);
    if (c.shadow)
        route_plan_shadow_kernel<<<1, dim3(32, 8), 0, s>>>(logits, ids, weights, n_tok, tab, grp_ptr, grp_start, ent_dst, ent_tok, n_groups);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("native_router_topk_plan launch: ") + cudaGetErrorString(e));
    return true;
}
std::string native_router_shadow_line() {
    const RouterChoice& c = router_choice();
    static unsigned long long reported = 0;
    if (!c.shadow) return {};
    unsigned long long st[8] = {};
    if (cudaDeviceSynchronize() != cudaSuccess || cudaMemcpyFromSymbol(st, rs_stats, sizeof st) != cudaSuccess) {
        (void) cudaGetLastError();
        return {};
    }
    if (st[0] <= reported) return {};
    reported = st[0];
    char buf[400];
    std::snprintf(buf, sizeof buf, "router shadow (group %d, select %s): %llu calls (%llu with n_tok <= 4), %llu differ: "
                  "ids %llu, weights %llu, group counts %llu, groups %llu, entries %llu", c.group ? 1 : 0,
                  c.sel == 1 ? "wide" : c.sel == 2 ? "compact" : "native", st[0], st[7], st[1], st[2], st[3], st[4], st[5], st[6]);
    return buf;
}

}
