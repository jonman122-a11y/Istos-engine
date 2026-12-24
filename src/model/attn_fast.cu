// See attn_fast.hpp. The arithmetic is vendor/strata's attn_chunk_kernel<1> and attn_merge_kernel (qsa_decode_attn.cu).
#include "model/attn_fast.hpp"

#include "model/lanes.cuh"
#include "strata/core/geometry.hpp"
#include "strata/kernels/kv_q8.hpp"

#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace qe::model {
namespace sk = strata::kernels;
namespace {

using namespace lanes;

constexpr int HD = 256, G = 8, CHUNK = 64, THREADS = 256, WARPS = THREADS / 32, CELLS = CHUNK / WARPS, KSC = HD / sk::KV_Q8_GROUP;

struct Args {
    const float* q;                  // [query][key head][G][HD]
    const int8_t *k, *v;             // [row][HD], row = (page * key heads + key head) * cells a page + place
    const uint16_t *ks, *vs;         // [row][KSC]
    const int32_t *pages, *ids, *steps;
    float *acc, *top, *sum, *out;    // of each chunk of 64 cells: the weighted values, the largest score, the weights' sum; the result
    long long stride;                // floats from one query's scratch to the next
    float scale;
    int key_heads, page_shift, cap, chunks;
};

// One key head, one query, 64 selected cells. Warp w scores cells w, w + 8, ...; a lane holds 8 of the 256 dimensions.
// VG: cells whose values are asked for together. PF: the values are asked for while the scores are made.
template <int VG, bool PF>
__global__ void __launch_bounds__(THREADS) attn_rows_kernel(const QE_GRID_CONSTANT Args a) {
    __shared__ int row[CHUNK];                               // the cell's row in the pools, -1: none
    __shared__ __align__(16) float score[G][CHUNK], weight[CHUNK][G];
    const int kh = blockIdx.x, query = blockIdx.y, c0 = (int) blockIdx.z * CHUNK;   // the chunks that hold cells start first
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const size_t part = (size_t) query * a.stride, slot = ((size_t) kh * a.chunks + blockIdx.z) * G;
    int cell = 0;
    if (t < CHUNK && c0 + t < a.cap) cell = __ldg(a.ids + (size_t) query * a.cap + c0 + t);
    const int n_here = min(CHUNK, __ldg(a.steps + (size_t) query * sk::kStepCount + sk::kStepWidth) - c0);
    if (n_here <= 0) {
        if (t < G) { a.top[part + slot + t] = -FLT_MAX; a.sum[part + slot + t] = 0.0f; }
        return;
    }
    // the lane's dimensions of the eight heads, in the lane's own order: a step of the sums below keeps the first half,
    // and the lane ends up with head `own`
    const int own = lane >> 2;
    float4 q[G][2];
    {
        const float* from = a.q + ((size_t) query * a.key_heads + kh) * (G * HD) + lane * 8;
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float4* p = reinterpret_cast<const float4*>(from + (h ^ own) * HD);
            q[h][0] = __ldg(p);
            q[h][1] = __ldg(p + 1);
        }
    }
    if (t < CHUNK) {
        int r = -1;
        if (t < n_here) {
            const int page = __ldg(a.pages + (cell >> a.page_shift));
            if (page >= 0) r = ((page * a.key_heads + kh) << a.page_shift) + (cell & ((1 << a.page_shift) - 1));
        }
        row[t] = r;
    }
    __syncthreads();
    if constexpr (PF) {
        if (t < 2 * CHUNK) {
            const int r = row[t >> 1];
            if (r >= 0) prefetch_line(a.v + (size_t) r * HD + (t & 1) * 128);
        } else if (t < 3 * CHUNK) {
            const int r = row[t - 2 * CHUNK];
            if (r >= 0) prefetch_line(a.vs + (size_t) r * KSC);
        }
    }
    {
        uint2 k[CELLS];
        uint32_t ks[CELLS];
        int r[CELLS];
#pragma unroll
        for (int i = 0; i < CELLS; ++i) {                    // a cell without a row is read at row 0 and masked below
            r[i] = row[warp + WARPS * i];
            const size_t at = (size_t) max(r[i], 0);
            k[i] = __ldg(reinterpret_cast<const uint2*>(a.k + at * HD) + lane);
            ks[i] = __ldg(a.ks + at * KSC + (lane >> 3));
        }
#pragma unroll
        for (int i = 0; i < CELLS; ++i) {
            const float d = half_of(ks[i]);
            float f[8], v[G];
            four(k[i].x, d, f);
            four(k[i].y, d, f + 4);
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const float4 qa = q[h][0], qb = q[h][1];
                v[h] = f[0] * qa.x + f[1] * qa.y + f[2] * qa.z + f[3] * qa.w + f[4] * qb.x + f[5] * qb.y + f[6] * qb.z + f[7] * qb.w;
            }
#pragma unroll
            for (int n = G / 2, o = 16; n > 0; n >>= 1, o >>= 1)
#pragma unroll
                for (int h = 0; h < n; ++h) v[h] += moved(v[h + n], o);
            float s = v[0];
            s += moved(s, 2);
            s += moved(s, 1);
            if ((lane & 3) == 0) score[own][warp + WARPS * i] = r[i] < 0 ? -FLT_MAX : s * a.scale;
        }
    }
    __syncthreads();
    {                                                        // warp h: head h's largest score, its weights and their sum
        const float x = score[warp][lane], y = score[warp][lane + 32];
        float m = fmaxf(x, y);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, moved(m, o));
        const float ex = row[lane] >= 0 ? __expf(x - m) : 0.0f, ey = row[lane + 32] >= 0 ? __expf(y - m) : 0.0f;
        weight[lane][warp] = ex;
        weight[lane + 32][warp] = ey;
        float l = ex + ey;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) l += moved(l, o);
        if (lane == 0) { a.top[part + slot + warp] = m; a.sum[part + slot + warp] = l; }
    }
    __syncthreads();
    // thread t: dimension t of the eight heads, the cells in order. A cell without a row has weight 0 and changes nothing.
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    for (int g = 0; g < n_here; g += VG) {
        int code[VG];
        uint32_t vs[VG];
#pragma unroll
        for (int j = 0; j < VG; ++j) {
            const size_t at = (size_t) max(row[g + j], 0);
            code[j] = __ldg(reinterpret_cast<const signed char*>(a.v + at * HD + t));
            vs[j] = __ldg(a.vs + at * KSC + (t >> 6));
        }
#pragma unroll
        for (int j = 0; j < VG; ++j) {
            const float v = (float) code[j] * half_of(vs[j]);
            const float4* w = reinterpret_cast<const float4*>(weight[g + j]);
            const float4 lo = w[0], hi = w[1];
            acc[0] = fmaf(lo.x, v, acc[0]); acc[1] = fmaf(lo.y, v, acc[1]); acc[2] = fmaf(lo.z, v, acc[2]); acc[3] = fmaf(lo.w, v, acc[3]);
            acc[4] = fmaf(hi.x, v, acc[4]); acc[5] = fmaf(hi.y, v, acc[5]); acc[6] = fmaf(hi.z, v, acc[6]); acc[7] = fmaf(hi.w, v, acc[7]);
        }
    }
#pragma unroll
    for (int h = 0; h < G; ++h) a.acc[part + (slot + h) * HD + t] = acc[h];
}

// The chunks of one head and query put together, in order.
__global__ void __launch_bounds__(HD) attn_join_kernel(const QE_GRID_CONSTANT Args a) {
    constexpr int J = 8;                                     // chunks asked for together
    const int head = blockIdx.x, query = blockIdx.y, d = threadIdx.x;
    const size_t part = (size_t) query * a.stride, first = (size_t) (head / G) * a.chunks;
    const int width = __ldg(a.steps + (size_t) query * sk::kStepCount + sk::kStepWidth), h = head % G;
    const int n = min(a.chunks, (width + CHUNK - 1) / CHUNK);   // the chunks behind it hold no cell
    float M = -FLT_MAX;
    for (int c = 0; c < n; c += J) {
        float m[J];
#pragma unroll
        for (int j = 0; j < J; ++j) m[j] = __ldg(a.top + part + (first + min(c + j, n - 1)) * G + h);
#pragma unroll
        for (int j = 0; j < J; ++j) M = fmaxf(M, m[j]);
    }
    float L = 0.0f, acc = 0.0f;
    for (int c = 0; c < n; c += J) {
        float m[J], l[J], x[J];
#pragma unroll
        for (int j = 0; j < J; ++j) {
            const size_t at = (first + min(c + j, n - 1)) * G + h;
            m[j] = __ldg(a.top + part + at);
            l[j] = __ldg(a.sum + part + at);
            x[j] = __ldg(a.acc + part + at * HD + d);
        }
#pragma unroll
        for (int j = 0; j < J; ++j) {
            const float w = c + j < n && m[j] != -FLT_MAX ? __expf(m[j] - M) : 0.0f;
            L = fmaf(l[j], w, L);
            acc = fmaf(x[j], w, acc);
        }
    }
    a.out[((size_t) query * a.key_heads * G + head) * HD + d] = L > 0.0f ? acc / L : 0.0f;
}

template <int VG, bool PF>
void attn_launch(const Args& a, int n_q, cudaStream_t st) {
    attn_rows_kernel<VG, PF><<<dim3((unsigned) a.key_heads, (unsigned) n_q, (unsigned) a.chunks), THREADS, 0, st>>>(a);
    attn_join_kernel<<<dim3((unsigned) (a.key_heads * G), (unsigned) n_q), HD, 0, st>>>(a);
}

// Whether the kernels above serve these buffers; fills `a`.
bool attn_args(Args& a, const float* q, const sk::QsaAttnPools& p, const int32_t* ids, const int32_t* steps, int64_t cap,
               const sk::QsaShapes& s, float* scratch, float* attn, int64_t n_q) {
    if (p.k_q == nullptr || p.v_q == nullptr || p.k_scale == nullptr || p.v_scale == nullptr || p.page_table == nullptr || p.k_q4 != nullptr ||
        p.v_q4 != nullptr || q == nullptr || ids == nullptr || steps == nullptr || scratch == nullptr || attn == nullptr) return false;
    if (s.head_dim != HD || s.n_head_kv < 1 || s.n_head != G * s.n_head_kv || s.page_size < 1 || (s.page_size & (s.page_size - 1)) != 0 ||
        cap < 1 || n_q < 1 || n_q > 65535 || (reinterpret_cast<uintptr_t>(q) & 15) != 0 || (reinterpret_cast<uintptr_t>(p.k_q) & 7) != 0) return false;
    a.q = q; a.k = p.k_q; a.v = p.v_q; a.ks = p.k_scale; a.vs = p.v_scale;
    a.pages = p.page_table; a.ids = ids; a.steps = steps;
    a.chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    a.acc = scratch;
    a.top = scratch + (size_t) a.chunks * s.n_head * HD;
    a.sum = a.top + (size_t) a.chunks * s.n_head;
    a.out = attn;
    a.stride = (long long) sk::qsa_decode_attn_scratch_floats(cap, s);
    a.scale = 1.0f / sqrtf((float) HD);
    a.key_heads = (int) s.n_head_kv;
    a.page_shift = 0;
    while ((1ll << a.page_shift) < s.page_size) ++a.page_shift;
    a.cap = (int) cap;
    return true;
}

}  // namespace

void attn_decode_batch(const float* q, const sk::QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                       const sk::QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream) {
#if !defined(QE_PASCAL)
    static const bool on = [] { const char* v = std::getenv("QE_ATTN_FAST"); return v == nullptr || v[0] != '0'; }();
    Args a{};
    if (on && attn_args(a, q, pools, ids, steps, cap, s, scratch, attn, n_q)) {
        attn_launch<16, true>(a, (int) n_q, (cudaStream_t) stream);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) throw std::runtime_error(std::string("attn_decode_batch: ") + cudaGetErrorString(e));
        return;
    }
#endif
    sk::qsa_decode_attn_batch(q, pools, ids, steps, cap, s, scratch, attn, n_q, stream);
}

}  // namespace qe::model
