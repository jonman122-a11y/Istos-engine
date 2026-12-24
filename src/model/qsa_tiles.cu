// See qsa_tiles.hpp. A score is the sum over the four index heads of max(0, key . query), 128 products a head. Strata's kernel
// gives one warp to each (block, query): every lane adds four products, then five shuffles add the lanes pairwise,
// 16 apart first and neighbours last. Floating-point sums depend on their order, so a tile keeps exactly that order: a
// "leaf" is one lane's four products, and the leaves are added along the same tree. Visiting them in the order
// 0 16 8 24 4 20 12 28, 2 ..., 1 ..., 3 ... needs only five partial sums per score at a time.
#include "model/qsa_tiles.hpp"

#include "strata/core/geometry.hpp"
#include "strata/kernels/qsa.hpp"

#include <cstdio>
#include <cstdlib>

namespace qe::model {
namespace {
namespace sk = strata::kernels;

constexpr int DIM = 128, HEADS = 4, CELLS = 4;   // an index key, the query's index heads, cells per context block
static_assert(DIM == strata::core::kCompiledGeometry.idx_key_dim && HEADS == strata::core::kCompiledGeometry.idx_q_heads &&
                  CELLS == strata::core::kCompiledGeometry.idx_block,
              "qsa_tiles is written for this index geometry");
constexpr int QT = 32, NB = 64;                  // a tile: queries x context blocks
constexpr int LEAVES = 8, STAGED = LEAVES * 4;   // leaves (of 32) in shared memory at a time, and their dimensions
constexpr int QS = QT * HEADS + 4, KS = NB + 4;  // row strides in floats (+4: neighbouring rows start in other banks)
constexpr int THREADS = 256;                     // 16 x 16, each 2 queries x 4 heads x 4 blocks

__device__ __forceinline__ int reversed(int s) { return ((s & 1) << 2) | (s & 2) | (s >> 2); }

struct Sums {
    float v[8][4];
};

// a = b, or a += b
template <bool ADD>
__device__ __forceinline__ void put(Sums& a, const Sums& b) {
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) a.v[i][j] = ADD ? a.v[i][j] + b.v[i][j] : b.v[i][j];
}

__global__ void __launch_bounds__(THREADS) tile_kernel(const float* __restrict__ pooled, const float* __restrict__ q_idx,
                                                       const int32_t* __restrict__ steps, int nq, int64_t max_blocks,
                                                       int64_t full_blocks, float* __restrict__ out) {
    __shared__ __align__(16) float Qs[STAGED][QS];
    __shared__ __align__(16) float Ks[STAGED][KS];
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int q0 = (int) blockIdx.y * QT;
    const int64_t b0 = (int64_t) blockIdx.x * NB;
    Sums total, half, quarter;   // the finished parts of the tree: chunks 0 and 2, chunk 1
#pragma unroll
    for (int chunk = 0; chunk < 4; ++chunk) {
        const int c = chunk == 1 ? 2 : chunk == 2 ? 1 : chunk;   // leaves c, c + 4, ... c + 28: 0, 2, 1, 3
        if (chunk > 0) __syncthreads();                          // the chunk before has been read
#pragma unroll
        for (int i = 0; i < QT * HEADS * LEAVES / THREADS; ++i) {
            const int idx = tid + i * THREADS, r = idx >> 3, s = idx & 7;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (q0 + r / HEADS < nq)
                v = *reinterpret_cast<const float4*>(q_idx + ((int64_t) q0 * HEADS + r) * DIM + (reversed(s) * 4 + c) * 4);
            Qs[s * 4 + 0][r] = v.x; Qs[s * 4 + 1][r] = v.y; Qs[s * 4 + 2][r] = v.z; Qs[s * 4 + 3][r] = v.w;
        }
#pragma unroll
        for (int i = 0; i < NB * LEAVES / THREADS; ++i) {
            const int idx = tid + i * THREADS, r = idx >> 3, s = idx & 7;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (b0 + r < full_blocks) v = *reinterpret_cast<const float4*>(pooled + (b0 + r) * DIM + (reversed(s) * 4 + c) * 4);
            Ks[s * 4 + 0][r] = v.x; Ks[s * 4 + 1][r] = v.y; Ks[s * 4 + 2][r] = v.z; Ks[s * 4 + 3][r] = v.w;
        }
        __syncthreads();
        Sums one, two, four;   // sums of 2, 4 and 8 leaves on their way
#pragma unroll
        for (int s = 0; s < LEAVES; ++s) {
            Sums leaf;   // y first, then x, z and w: how the compiler orders strata's x*x + y*y + z*z + w*w
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int d = s * 4 + (n == 0 ? 1 : n == 1 ? 0 : n);
                const float4 a = *reinterpret_cast<const float4*>(&Qs[d][ty * 8]);
                const float4 b = *reinterpret_cast<const float4*>(&Qs[d][ty * 8 + 4]);
                const float4 e = *reinterpret_cast<const float4*>(&Ks[d][tx * 4]);
                const float q[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w}, k[4] = {e.x, e.y, e.z, e.w};
#pragma unroll
                for (int i = 0; i < 8; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j) leaf.v[i][j] = n == 0 ? k[j] * q[i] : fmaf(k[j], q[i], leaf.v[i][j]);
            }
            if (s & 1) put<true>(one, leaf); else put<false>(one, leaf);
            if ((s & 1) == 1) { if (s & 2) put<true>(two, one); else put<false>(two, one); }
            if ((s & 3) == 3) { if (s & 4) put<true>(four, two); else put<false>(four, two); }
        }
        if (chunk == 0) put<false>(half, four);
        if (chunk == 1) put<true>(half, four);
        if (chunk == 2) put<false>(quarter, four);
        if (chunk == 3) { put<true>(quarter, four); put<true>(half, quarter); put<false>(total, half); }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int q = q0 + ty * 2 + i;
        if (q >= nq) continue;
        const int64_t n_bid = steps[(int64_t) q * sk::kStepCount + sk::kStepNBid];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int64_t b = b0 + tx * 4 + j;
            if (b >= n_bid || b >= max_blocks) continue;
            float score = 0.0f;
#pragma unroll
            for (int h = 0; h < HEADS; ++h) {
                const float d = total.v[i * HEADS + h][j];
                score += d > 0.0f ? d : 0.0f;
            }
            out[(int64_t) q * max_blocks + b] = score;
        }
    }
}

// The last block of each query is still filling: its key is `dead`, and a partly filled one is always selected (strata's rule).
__global__ void __launch_bounds__(32) last_block_kernel(const float* __restrict__ dead, const float* __restrict__ q_idx,
                                                        const int32_t* __restrict__ steps, int64_t max_blocks,
                                                        float* __restrict__ out) {
    const int64_t qi = blockIdx.x;
    const int64_t n_kv = steps[qi * sk::kStepCount + sk::kStepNKv], n_bid = steps[qi * sk::kStepCount + sk::kStepNBid];
    if (n_bid >= max_blocks) return;
    const int lane = threadIdx.x;
    const float4 k4 = *reinterpret_cast<const float4*>(dead + lane * 4);
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < HEADS; ++h) {
        const float4 q4 = *reinterpret_cast<const float4*>(q_idx + (qi * HEADS + h) * DIM + lane * 4);
        float d = fmaf(k4.w, q4.w, fmaf(k4.z, q4.z, fmaf(k4.x, q4.x, k4.y * q4.y)));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
        score += d > 0.0f ? d : 0.0f;
    }
    if (lane == 0) out[qi * max_blocks + n_bid] = n_kv % CELLS != 0 ? score + 1e9f : score;
}

__global__ void __launch_bounds__(256) compare_kernel(const float* __restrict__ a, const float* __restrict__ b,
                                                      const int32_t* __restrict__ steps, int64_t max_blocks,
                                                      unsigned long long* __restrict__ stats) {
    const int64_t qi = blockIdx.x, n_bid = steps[qi * sk::kStepCount + sk::kStepNBid];
    unsigned int seen = 0, differ = 0;
    for (int64_t i = threadIdx.x; i <= n_bid && i < max_blocks; i += blockDim.x) {
        ++seen;
        differ += __float_as_uint(a[qi * max_blocks + i]) != __float_as_uint(b[qi * max_blocks + i]);
    }
    if (seen) atomicAdd(&stats[0], (unsigned long long) seen);
    if (differ) atomicAdd(&stats[1], (unsigned long long) differ);
}

void launched(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}
}  // namespace

void qsa_scores_tiled(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int nq,
                      int64_t max_blocks, int64_t full_blocks, float* scores, cudaStream_t stream) {
    if (nq <= 0) return;
    full_blocks = full_blocks < max_blocks ? full_blocks : max_blocks;
    if (full_blocks > 0) {
        const dim3 grid((unsigned) ((full_blocks + NB - 1) / NB), (unsigned) ((nq + QT - 1) / QT));
        tile_kernel<<<grid, THREADS, 0, stream>>>(pooled, q_idx, steps, nq, max_blocks, full_blocks, scores);
    }
    last_block_kernel<<<(unsigned) nq, 32, 0, stream>>>(dead, q_idx, steps, max_blocks, scores);
    launched("qsa_scores_tiled");
}

void qsa_scores_compare(const float* a, const float* b, const int32_t* steps, int nq, int64_t max_blocks,
                        unsigned long long* stats, cudaStream_t stream) {
    if (nq <= 0) return;
    compare_kernel<<<(unsigned) nq, 256, 0, stream>>>(a, b, steps, max_blocks, stats);
    launched("qsa_scores_compare");
}

}  // namespace qe::model
