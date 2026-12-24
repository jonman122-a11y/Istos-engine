// See gr_q8.hpp. The arithmetic of each value follows vendor/strata's gr_down_q8_kernel, gr_up_q8_kernel and quantizers.
#include "model/gr_q8.hpp"

#include "model/lanes.cuh"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/q8_1_finite.hpp"

#include <cuda_runtime.h>

#include <cstdlib>
#include <stdexcept>
#include <string>

namespace qe::model {
namespace {

namespace sk = strata::kernels;
using namespace lanes;

constexpr int N = 2048, HC = 4, D = N * HC, LR = 256, PR = LR + HC;   // PR: the down rows and the four inject rows
constexpr int KC = 512, NKC = D / KC, CPS = N / KC;     // a row's 8192 columns in 16 chunks, four a stream
constexpr int GROUPS = 5, GROWS = PR / GROUPS, DW = 8;  // down: groups of 52 rows, a chunk of them a block, eight warps
constexpr int UGROUPS = N / 2, UW = 16;                 // up: groups of eight rows (two columns x four streams), one a warp
constexpr size_t VALUES = (size_t) LR * D;              // a matrix's int8 values; its scales follow them
constexpr int Q8B = 34;                                 // a Q8_0 block: fp16 scale, 32 int8
static_assert(GROUPS * GROWS == PR && GROWS == 6 * DW + HC && GROUPS <= kGrQ8Counters && UW * 2 == 32);

struct Read {
    const float *R, *bo, *inj, *wn;
    float *Rout, *lo, *rs, *inject, *mixed, *part, *ssg;
    const uint8_t *down, *up, *qinj;                    // qinj: the four inject rows as Q8_0 in down's order, or null
    const uint16_t* winj;                               // the same rows in BF16
    uint32_t* cnt;
    uint8_t *native, *grouped;
    int *bm, *pm;                                       // the interleaved copy's parts (native_mmvq.hpp)
    float* dl;
    int sR, sBo, sInj, sLo, sRs, sInject, sMixed;       // floats from one token's buffer to the next
    float eps;
};

__host__ __device__ constexpr int log2_tokens(int t) { return t <= 1 ? 0 : t == 2 ? 1 : 2; }   // of 1, 2 or 4 lanes
__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + __expf(-x)); }

// The last steps of a warp sum over T tokens at once, from lane distance O down: v[0..T) are this lane's values; each
// step keeps the half of the tokens the lane goes on with and gives the other half to its partner, so every addition is
// the one of T separate xor sums. Returns the sum of the token whose number the lane's bits O, O / 2 spell.
template <int T, int O>
__device__ __forceinline__ float token_sums(const float* v, int lane) {
    float s;
    int o = O;
    if constexpr (T == 1) {
        s = v[0];
    } else if constexpr (T == 2) {
        const bool hi = (lane & O) != 0;
        s = (hi ? v[1] : v[0]) + moved(hi ? v[0] : v[1], O);
        o = O / 2;
    } else {
        const bool h1 = (lane & O) != 0, h0 = (lane & (O / 2)) != 0;
        const float v3 = T == 4 ? v[3] : 0.0f;
        const float a = (h1 ? v[2] : v[0]) + moved(h1 ? v[0] : v[2], O);
        const float b = (h1 ? v3 : v[1]) + moved(h1 ? v[1] : v3, O);
        s = (h0 ? b : a) + moved(h0 ? a : b, O / 2);
        o = O / 4;
    }
#pragma unroll
    for (; o > 0; o >>= 1) s += moved(s, o);
    return s;
}

// ---- the order of the matrices. A row's dot product in strata's kernels: lane l of a warp takes the values
// 128 s + 4 l + 0..3 of a chunk of 512 (down, s 0-3) or of the row's 256 (up, s 0-1).
// down: [chunk][row][lane][16 int8], then [chunk][row][the chunk's block 4 b + s -> place b, s][scale]; the four inject
//       rows (ROWS = HC) likewise
// up:   [group][row pair][lane][2 rows x 8 int8], then [group][b][row][2 scales]; group g, row r of it: stream r & 3,
//       column 2 g + (r >> 2)
__device__ __forceinline__ int up_row(int group, int r) { return (r & 3) * N + group * 2 + (r >> 2); }

template <int ROWS>
__global__ void __launch_bounds__(256) arrange_down_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst) {
    const int lane = threadIdx.x & 31, seg = (int) blockIdx.x * 8 + (threadIdx.x >> 5);
    const int kc = seg / ROWS, row = seg % ROWS;
    const uint8_t* from = src + ((size_t) row * (D / 32) + (size_t) kc * (KC / 32)) * Q8B;
#pragma unroll
    for (int s = 0; s < 4; ++s)
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const int col = 128 * s + 4 * lane + v;
            dst[(size_t) seg * 512 + lane * 16 + s * 4 + v] = from[(col >> 5) * Q8B + 2 + (col & 31)];
        }
    if (lane < 16) {
        const int b = lane >> 2, s = lane & 3;
        *(uint16_t*) (dst + (size_t) ROWS * D + (size_t) seg * 32 + lane * 2) = *(const uint16_t*) (from + (4 * s + b) * Q8B);
    }
}
__global__ void __launch_bounds__(256) arrange_up_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst) {
    const int lane = threadIdx.x & 31, seg = (int) blockIdx.x * 8 + (threadIdx.x >> 5);
    const int group = seg >> 2, p = seg & 3, b = lane >> 3;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int r = 2 * p + h;
        const uint8_t* from = src + (size_t) up_row(group, r) * (LR / 32) * Q8B;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                const int col = 128 * s + 4 * lane + v;
                dst[(size_t) seg * 512 + lane * 16 + h * 8 + s * 4 + v] = from[(col >> 5) * Q8B + 2 + (col & 31)];
            }
            if ((lane & 7) == 0)
                *(uint16_t*) (dst + VALUES + (size_t) group * 128 + b * 32 + r * 4 + s * 2) = *(const uint16_t*) (from + (4 * s + b) * Q8B);
        }
    }
}
__device__ __forceinline__ void signed_four(uint32_t q, float d, float* w) {   // four() with the plain product's -0
#pragma unroll
    for (int v = 0; v < 4; ++v) w[v] = d * (float) (int8_t) (q >> (8 * v));
}
template <int ROWS>
__global__ void __launch_bounds__(256) down_to_bf16_kernel(const uint8_t* __restrict__ q8, uint16_t* __restrict__ out) {
    const int lane = threadIdx.x & 31, seg = (int) blockIdx.x * 8 + (threadIdx.x >> 5);
    const uint4 q = __ldg(reinterpret_cast<const uint4*>(q8 + (size_t) seg * 512) + lane);
    const uint32_t w4[4] = {q.x, q.y, q.z, q.w};
    uint16_t* row = out + (size_t) (seg % ROWS) * D + (size_t) (seg / ROWS) * KC;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        float w[4];
        signed_four(w4[s], half_of(*(const uint16_t*) (q8 + (size_t) ROWS * D + (size_t) seg * 32 + (lane >> 3) * 8 + s * 2)), w);
#pragma unroll
        for (int v = 0; v < 4; ++v) row[128 * s + 4 * lane + v] = sk::bf16_from_f32(w[v]);
    }
}
__global__ void __launch_bounds__(256) up_to_bf16_kernel(const uint8_t* __restrict__ q8, uint16_t* __restrict__ out) {
    const int lane = threadIdx.x & 31, seg = (int) blockIdx.x * 8 + (threadIdx.x >> 5);
    const int group = seg >> 2, p = seg & 3, b = lane >> 3;
    const uint4 q = __ldg(reinterpret_cast<const uint4*>(q8 + (size_t) seg * 512) + lane);
    const uint32_t w4[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int r = 2 * p + h;
        uint16_t* row = out + (size_t) up_row(group, r) * LR;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            float w[4];
            signed_four(w4[2 * h + s], half_of(*(const uint16_t*) (q8 + VALUES + (size_t) group * 128 + b * 32 + r * 4 + s * 2)), w);
#pragma unroll
            for (int v = 0; v < 4; ++v) row[128 * s + 4 * lane + v] = sk::bf16_from_f32(w[v]);
        }
    }
}

// ---- down (with strata's norm step in front and its gate behind)
template <int ROWS>
__device__ __forceinline__ void load_row(const uint8_t* m, int kc, int row, int lane, uint4& q, uint2& d) {
    const size_t seg = (size_t) (kc * ROWS + row);
    q = __ldg(reinterpret_cast<const uint4*>(m + seg * 512) + lane);
    d = __ldg(reinterpret_cast<const uint2*>(m + (size_t) ROWS * D + seg * 32) + (lane >> 3));
}
template <int T>
__device__ __forceinline__ void dot_down(const uint4 q, const uint2 d, const float (&x)[T][16], float (&acc)[T]) {
    const uint32_t w4[4] = {q.x, q.y, q.z, q.w};
    const uint32_t h4[4] = {d.x & 0xffffu, d.x >> 16, d.y & 0xffffu, d.y >> 16};
#pragma unroll
    for (int k = 0; k < T; ++k) acc[k] = 0.0f;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        float w[4];
        four(w4[s], half_of(h4[s]), w);
#pragma unroll
        for (int k = 0; k < T; ++k)
#pragma unroll
            for (int v = 0; v < 4; ++v) acc[k] = fmaf(w[v], x[k][4 * s + v], acc[k]);
    }
}

// Row group g's 52 rows from the chunks' partial dots and sums of squares: rs, then lo or the inject values
template <int T, int NT>
__device__ __forceinline__ void finish(const Read& a, int g) {
    __shared__ float rs[T][HC];
    constexpr int PAIRS = GROWS * T, IT = (PAIRS + NT - 1) / NT;
    const int t = threadIdx.x;
    float4 p[IT][HC];
#pragma unroll
    for (int q = 0; q < IT; ++q) {
        const int i = t + q * NT;
        if (i >= PAIRS) break;
        const int k = i / GROWS, r = g * GROWS + i - k * GROWS;
        const float4* from = reinterpret_cast<const float4*>(a.part + (k * PR + r) * NKC);
#pragma unroll
        for (int c = 0; c < HC; ++c) p[q][c] = __ldcg(from + c);
    }
    if (t < T * HC) {
        const int k = t >> 2, c = t & 3;
        const float4* from = reinterpret_cast<const float4*>(a.ssg) + (g * T + k) * NKC + c * CPS;
        float4 e[CPS];
#pragma unroll
        for (int j = 0; j < CPS; ++j) e[j] = __ldcg(from + j);
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < CPS; ++j) {
            float s = 0.0f;
            s += e[j].x; s += e[j].y; s += e[j].z; s += e[j].w;
            ss += s;
        }
        const float r = rsqrtf(ss / (float) N + a.eps);
        rs[k][c] = r;
        if (g == 0) a.rs[k * a.sRs + c] = r;
    }
    __syncthreads();
#pragma unroll
    for (int q = 0; q < IT; ++q) {
        const int i = t + q * NT;
        if (i >= PAIRS) break;
        const int k = i / GROWS, r = g * GROWS + i - k * GROWS;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float s = 0.0f;
            s += p[q][c].x; s += p[q][c].y; s += p[q][c].z; s += p[q][c].w;
            sum = fmaf(rs[k][c], s, sum);
        }
        if (r < LR) {
            const float v = sum / (float) HC;
            a.lo[k * a.sLo + r] = v / (1.0f + __expf(-v));
        } else if (a.inject != nullptr) {
            a.inject[k * a.sInject + r - LR] = sum;
        }
    }
}

// The sums of a batch of R rows (4, 2 or 1) and T tokens from the lanes' parts: the first steps leave a lane with the row that
// its top bits name (the batch stands in the lane's own order, slot ^ those bits), the next with one token. first: the
// batch's first row.
template <int R, int T>
__device__ __forceinline__ void store_rows(const Read& a, float (&v)[R][T], int lane, int first, int kc) {
    constexpr int TOP = R == 4 ? 2 : R == 2 ? 1 : 0, SH = 5 - TOP - log2_tokens(T);
#pragma unroll
    for (int h = R / 2, o = 16; h > 0; h >>= 1, o >>= 1)
#pragma unroll
        for (int r = 0; r < h; ++r)
#pragma unroll
            for (int k = 0; k < T; ++k) v[r][k] += moved(v[r + h][k], o);
    const float s = token_sums<T, (16 >> TOP)>(v[0], lane);
    const int k = (lane & ((32 >> TOP) - 1)) >> SH;
    if ((lane & ((1 << SH) - 1)) == 0 && k < T) a.part[(size_t) (k * PR + first + (TOP == 0 ? 0 : lane >> (5 - TOP))) * NKC + kc] = s;
}
// Thread `t` of `n` asks for its lines of the matrix `m`.
__device__ __forceinline__ void prefetch_share(const uint8_t* m, int t, int n) {
    constexpr int LINES = (int) (VALUES / 32 * Q8B / 128);
    for (int l = t; l < LINES; l += n) prefetch_line(m + (size_t) l * 128);
}

// One chunk of one row group a block: warp w has the group's rows 6 w to 6 w + 5, and the first four warps one of its last four
// each (in the last group these are the inject rows, Q8_0 with QINJ). The last finished block of a group runs finish() for it.
template <int T, bool APPLY, bool QINJ>
__global__ void __launch_bounds__(DW * 32) read_down_kernel(const QE_GRID_CONSTANT Read a) {
    __shared__ float4 sx[T][128];                       // the chunk's 512 inputs of each token
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = blockIdx.x, kc = blockIdx.y, c = kc / CPS;
    const bool inj = g == GROUPS - 1, more = warp < HC;
    const int row0 = g * GROWS + warp * 6, rowx = g * GROWS + 6 * DW + warp;
    // Every fetch first: the rows in batches of 4, 2 and 1
    uint4 q[7];
    uint2 d[7], b[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) load_row<LR>(a.down, kc, row0 + (r ^ (lane >> 3)), lane, q[r], d[r]);
#pragma unroll
    for (int r = 0; r < 2; ++r) load_row<LR>(a.down, kc, row0 + 4 + (r ^ (lane >> 4)), lane, q[4 + r], d[4 + r]);
#pragma unroll
    for (int s = 0; s < 4; ++s) b[s] = make_uint2(0u, 0u);
    if (more) {
        if (!inj) {
            load_row<LR>(a.down, kc, rowx, lane, q[6], d[6]);
        } else if (QINJ) {
            load_row<HC>(a.qinj, kc, warp, lane, q[6], d[6]);
        } else if (a.winj != nullptr) {
            const uint2* from = reinterpret_cast<const uint2*>(a.winj + (size_t) warp * D + (size_t) kc * KC);
#pragma unroll
            for (int s = 0; s < 4; ++s) b[s] = __ldg(from + 32 * s + lane);
        }
    }
    {   // the inputs: strata's norm step, 128 columns of one token a warp and turn; every block makes its own
        constexpr int ITEMS = 4 * T, IT = (ITEMS + DW - 1) / DW;
        float4 rr[IT], bb[IT], wn[IT];
#pragma unroll
        for (int j = 0; j < IT; ++j) {
            const int i = warp + j * DW;
            if (i >= ITEMS) break;
            const int k = i >> 2, col = kc * KC + 128 * (i & 3) + 4 * lane;
            rr[j] = __ldg(reinterpret_cast<const float4*>(a.R + k * a.sR + col));
            wn[j] = __ldg(reinterpret_cast<const float4*>(a.wn + col));
            if constexpr (APPLY) bb[j] = __ldg(reinterpret_cast<const float4*>(a.bo + k * a.sBo + (col - c * N)));
        }
#pragma unroll
        for (int j = 0; j < IT; ++j) {
            const int i = warp + j * DW;
            if (i >= ITEMS) break;
            const int k = i >> 2, s = i & 3;
            float4 r = rr[j];
            if constexpr (APPLY) {
                const float gw = 2.0f * sigmoidf_(a.inj[k * a.sInj + c] / (float) HC);
                r.x = fmaf(bb[j].x, gw, r.x); r.y = fmaf(bb[j].y, gw, r.y);
                r.z = fmaf(bb[j].z, gw, r.z); r.w = fmaf(bb[j].w, gw, r.w);
            }
            float sq = r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
            sx[k][32 * s + lane] = make_float4(r.x * wn[j].x, r.y * wn[j].y, r.z * wn[j].z, r.w * wn[j].w);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sq += moved(sq, o);
            if (lane == 0) a.ssg[(size_t) ((g * T + k) * NKC + kc) * 4 + s] = sq;   // once a group: no group waits for another
        }
    }
    __syncthreads();
    float x[T][16];
#pragma unroll
    for (int k = 0; k < T; ++k)
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float4 v = sx[k][32 * s + lane];
            x[k][4 * s] = v.x; x[k][4 * s + 1] = v.y; x[k][4 * s + 2] = v.z; x[k][4 * s + 3] = v.w;
        }
    {
        float v[4][T];
#pragma unroll
        for (int r = 0; r < 4; ++r) dot_down<T>(q[r], d[r], x, v[r]);
        // the card's memory is free from here on: `up` starts its way to the cache while the sums are made
        prefetch_share(a.up, (int) (blockIdx.y * GROUPS + blockIdx.x) * DW * 32 + threadIdx.x, GROUPS * NKC * DW * 32);
        store_rows<4, T>(a, v, lane, row0, kc);
    }
    {
        float v[2][T];
#pragma unroll
        for (int r = 0; r < 2; ++r) dot_down<T>(q[4 + r], d[4 + r], x, v[r]);
        store_rows<2, T>(a, v, lane, row0 + 4, kc);
    }
    if (more) {
        float v[1][T];
        if (!QINJ && inj) {
#pragma unroll
            for (int k = 0; k < T; ++k) v[0][k] = 0.0f;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const float w[4] = {__uint_as_float(b[s].x << 16), __uint_as_float(b[s].x & 0xffff0000u),
                                    __uint_as_float(b[s].y << 16), __uint_as_float(b[s].y & 0xffff0000u)};
#pragma unroll
                for (int k = 0; k < T; ++k)
#pragma unroll
                    for (int e = 0; e < 4; ++e) v[0][k] = fmaf(w[e], x[k][4 * s + e], v[0][k]);
            }
        } else {
            dot_down<T>(q[6], d[6], x, v[0]);
        }
        store_rows<1, T>(a, v, lane, rowx, kc);
    }
    __shared__ int last;
    __threadfence();                                    // this block's parts before its count
    __syncthreads();
    if (threadIdx.x == 0) last = atomicInc(a.cnt + g, NKC - 1) == NKC - 1;   // the group's sixteenth block: zero again
    __syncthreads();
    if (last) {
        __threadfence();                                // and the count before the other blocks' parts: the reading side needs a fence too
        finish<T, DW * 32>(a, g);
    }
}

// ---- the images of `mixed` (gr_q8.hpp): one q8_1 block of 32 values a token
struct Q81 { half2 ds; int8_t qs[32]; };
enum Images { kNoImage = 0, kNative = 1, kInterleaved = 2, kGrouped = 4 };
template <int T, int IMG>
__device__ __forceinline__ void write_images(const Read& a, const float (&mx)[T][32], int block) {
    constexpr int CP = T <= 2 ? 2 : 4, NB = N / 32;
    const int k = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (k >= T) return;
    const float v = mx[k][lane];
    float amax = fabsf(v), sum = v;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, moved(amax, o));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum = sk::q8_1_native_add(sum, moved(sum, o));
    // native_quantize_q8_1_kernel is compiled with fast math; the q8_1_native_* helpers are its operations
    const float d = sk::q8_1_finite(sk::q8_1_native_div(amax, 127.0f));
    const int8_t q = sk::q8_1_quant<true>(v, d, amax);
    const half2 ds = sk::q8_1_ds(d, sum);
    Q81& y = reinterpret_cast<Q81*>(a.native)[k * NB + block];
    y.qs[lane] = q;
    if (lane == 0) y.ds = ds;
    if constexpr ((IMG & kInterleaved) != 0 && T >= 2) {
        const int p = lane >> 2, e = lane & 3;
        reinterpret_cast<int8_t*>(a.bm + (block * 8 + p) * CP + k)[e] = q;
        reinterpret_cast<int8_t*>(a.pm + (p * NB + block) * CP + k)[e] = q;
        if (lane == 0) a.dl[block * CP + k] = __low2float(ds);
    }
    if constexpr ((IMG & kGrouped) != 0) {   // iq_kernels.cu's quantizer: the same steps in plain arithmetic
        float s2 = v;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s2 += moved(s2, o);
        const float d2 = sk::q8_1_finite(amax / 127.0f);
        Q81& z = reinterpret_cast<Q81*>(a.grouped)[k * NB + block];
        z.qs[lane] = sk::q8_1_quant(v, d2, amax);
        if (lane == 0) z.ds = sk::q8_1_ds(d2, s2);
    }
}

// ---- up, the gate and the mix of the streams: eight rows a warp, 32 columns a block, no memory shared before the images
template <int T, bool APPLY, int IMG>
__global__ void __launch_bounds__(UW * 32) read_up_kernel(const QE_GRID_CONSTANT Read a) {
    constexpr int SH = 2 - log2_tokens(T);              // the four lanes that end up with a row: one or more a token
    __shared__ float mx[IMG != 0 ? T : 1][32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, b = lane >> 3;
    const int group = (int) blockIdx.x * UW + warp;
    uint4 q[4];
    uint2 d[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int pair = p ^ b;                         // the slots in the lane's own order, as in down
        q[p] = __ldg(reinterpret_cast<const uint4*>(a.up + (size_t) group * 2048 + pair * 512) + lane);
        d[p] = __ldg(reinterpret_cast<const uint2*>(a.up + VALUES + (size_t) group * 128 + b * 32) + pair);
    }
    float x[T][8];
#pragma unroll
    for (int k = 0; k < T; ++k)
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const float4 l = __ldg(reinterpret_cast<const float4*>(a.lo + k * a.sLo + 128 * s) + lane);
            x[k][4 * s] = l.x; x[k][4 * s + 1] = l.y; x[k][4 * s + 2] = l.z; x[k][4 * s + 3] = l.w;
        }
    // after the sums the lane holds row lane >> 2 of the group (stream c, column dd) for token k
    const int c = (lane >> 2) & 3, dd = lane >> 4, tok = (lane & 3) >> SH, k = tok < T ? tok : 0;
    const bool own = (lane & ((1 << SH) - 1)) == 0 && tok < T;
    const int col = group * 2 + dd;
    float r = a.R[k * a.sR + c * N + col];
    const float wn = __ldg(a.wn + c * N + col), rs = __ldg(a.rs + k * a.sRs + c);
    if constexpr (APPLY) {
        const float bo = __ldg(a.bo + k * a.sBo + col), ip = __ldg(a.inj + k * a.sInj + c);
        r = fmaf(bo, 2.0f * sigmoidf_(ip / (float) HC), r);
        if (own) a.Rout[k * a.sR + c * N + col] = r;
    }
    float v[8][T];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint32_t w4[4] = {q[p].x, q[p].y, q[p].z, q[p].w};
        const uint32_t h4[4] = {d[p].x & 0xffffu, d[p].x >> 16, d[p].y & 0xffffu, d[p].y >> 16};
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float (&acc)[T] = v[2 * p + h];
#pragma unroll
            for (int t = 0; t < T; ++t) acc[t] = 0.0f;
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                float w[4];
                four(w4[2 * h + s], half_of(h4[2 * h + s]), w);
#pragma unroll
                for (int t = 0; t < T; ++t)
#pragma unroll
                    for (int y = 0; y < 4; ++y) acc[t] = fmaf(w[y], x[t][4 * s + y], acc[t]);
            }
        }
    }
#pragma unroll
    for (int h = 4, o = 16; h > 1; h >>= 1, o >>= 1)
#pragma unroll
        for (int i = 0; i < h; ++i)
#pragma unroll
            for (int t = 0; t < T; ++t) v[i][t] += moved(v[i + h][t], o);
    {
        const bool hi = (lane & 4) != 0;                // the two rows of a pair stand in the file's order in every lane
#pragma unroll
        for (int t = 0; t < T; ++t) v[0][t] = (hi ? v[1][t] : v[0][t]) + moved(hi ? v[0][t] : v[1][t], 4);
    }
    const float dot = token_sums<T, 2>(v[0], lane);
    const float g = r * wn * rs * sigmoidf_(dot);
    float sum = 0.0f;
#pragma unroll
    for (int z = 0; z < HC; ++z) sum += __shfl_sync(0xffffffffu, g, (lane & 19) | (z << 2));
    if (own && c == 0) {
        const float m = sum / (float) HC;
        a.mixed[k * a.sMixed + col] = m;
        if constexpr (IMG != 0) mx[k][warp * 2 + dd] = m;
    }
    if constexpr (IMG != 0) {
        __syncthreads();
        write_images<T, IMG>(a, mx, blockIdx.x);
    }
}

template <int T, bool APPLY>
void launch(const Read& r, int images, cudaStream_t s) {
    constexpr unsigned UB = UGROUPS / UW;
    if (r.qinj != nullptr) read_down_kernel<T, APPLY, true><<<dim3(GROUPS, NKC), DW * 32, 0, s>>>(r);
    else read_down_kernel<T, APPLY, false><<<dim3(GROUPS, NKC), DW * 32, 0, s>>>(r);
    if (images == (kNative | kInterleaved)) read_up_kernel<T, APPLY, kNative | kInterleaved><<<UB, UW * 32, 0, s>>>(r);
    else if (images == (kNative | kGrouped)) read_up_kernel<T, APPLY, kNative | kGrouped><<<UB, UW * 32, 0, s>>>(r);
    else if (images == kNative) read_up_kernel<T, APPLY, kNative><<<UB, UW * 32, 0, s>>>(r);
    else read_up_kernel<T, APPLY, kNoImage><<<UB, UW * 32, 0, s>>>(r);
}
template <int T>
void launch(const Read& r, bool apply, int images, cudaStream_t s) {
    if (apply) launch<T, true>(r, images, s);
    else launch<T, false>(r, images, s);
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("gr_q8 ") + what + ": " + cudaGetErrorString(e));
}

}  // namespace

bool gr_q8_applies(int64_t n_embd, int64_t hc, int64_t hc_lr) {
#if defined(QE_PASCAL)
    (void) n_embd; (void) hc; (void) hc_lr;
    return false;
#else
    static const bool on = [] { const char* v = std::getenv("QE_GR_Q8"); return v == nullptr || v[0] != '0'; }();
    return on && n_embd == N && hc == HC && hc_lr == LR;
#endif
}
size_t gr_q8_matrix_bytes() { return VALUES / 32 * Q8B; }
size_t gr_q8_inject_bytes() { return (size_t) HC * D / 32 * Q8B; }

void gr_q8_arrange_down(const void* from, void* to, void* stream) {
    arrange_down_kernel<LR><<<LR * NKC / 8, 256, 0, (cudaStream_t) stream>>>((const uint8_t*) from, (uint8_t*) to);
    check("arrange");
}
void gr_q8_arrange_inject(const void* from, void* to, void* stream) {
    arrange_down_kernel<HC><<<HC * NKC / 8, 256, 0, (cudaStream_t) stream>>>((const uint8_t*) from, (uint8_t*) to);
    check("arrange");
}
void gr_q8_arrange_up(const void* from, void* to, void* stream) {
    arrange_up_kernel<<<UGROUPS * 4 / 8, 256, 0, (cudaStream_t) stream>>>((const uint8_t*) from, (uint8_t*) to);
    check("arrange");
}
void gr_q8_down_to_bf16(const void* q8, uint16_t* bf16, void* stream) {
    down_to_bf16_kernel<LR><<<LR * NKC / 8, 256, 0, (cudaStream_t) stream>>>((const uint8_t*) q8, bf16);
    check("to BF16");
}
void gr_q8_inject_to_bf16(const void* q8, uint16_t* bf16, void* stream) {
    down_to_bf16_kernel<HC><<<HC * NKC / 8, 256, 0, (cudaStream_t) stream>>>((const uint8_t*) q8, bf16);
    check("to BF16");
}
void gr_q8_up_to_bf16(const void* q8, uint16_t* bf16, void* stream) {
    up_to_bf16_kernel<<<UGROUPS * 4 / 8, 256, 0, (cudaStream_t) stream>>>((const uint8_t*) q8, bf16);
    check("to BF16");
}

bool gr_q8_read(const sk::FusedGrArgs* a, int T, float* scratch, uint32_t* counters, const GrQ8Images& images, void* stream) {
    if (T < 1 || T > sk::kFusedGrMaxT || scratch == nullptr || counters == nullptr) throw std::invalid_argument("gr_q8_read: tokens, scratch");
    const sk::FusedGrArgs &f = a[0], &g = a[T > 1 ? 1 : 0];
    const bool injects = f.w_inject != nullptr || f.q8_inject != nullptr;
    if (!f.R || !f.R_out || !f.w_norm || !f.q8_down || !f.q8_up || !f.lo || !f.rs || !f.mixed || f.q8_mixed ||
        (injects && !f.inject_out) || (f.apply && (!f.bo_prev || !f.inj_prev)))
        throw std::invalid_argument("gr_q8_read: buffers");
    const ptrdiff_t sR = g.R - f.R, sBo = f.apply ? g.bo_prev - f.bo_prev : 0, sInj = f.apply ? g.inj_prev - f.inj_prev : 0,
                    sLo = g.lo - f.lo, sRs = g.rs - f.rs, sInject = injects ? g.inject_out - f.inject_out : 0, sMixed = g.mixed - f.mixed;
    for (int t = 1; t < T; ++t) {
        const sk::FusedGrArgs& b = a[t];
        if (b.apply != f.apply || b.w_norm != f.w_norm || b.q8_down != f.q8_down || b.q8_up != f.q8_up || b.w_inject != f.w_inject ||
            b.q8_inject != f.q8_inject || b.eps != f.eps || b.R != f.R + t * sR || b.R_out != f.R_out + t * sR || (f.apply && (b.bo_prev != f.bo_prev + t * sBo ||
            b.inj_prev != f.inj_prev + t * sInj)) || b.lo != f.lo + t * sLo || b.rs != f.rs + t * sRs ||
            (injects && b.inject_out != f.inject_out + t * sInject) || b.mixed != f.mixed + t * sMixed)
            throw std::invalid_argument("gr_q8_read: the tokens' buffers are not evenly spaced");
    }
    const bool imaged = images.native != nullptr && T <= 4;
    const int img = !imaged ? kNoImage : images.grouped != nullptr ? kNative | kGrouped
                    : images.interleaved != nullptr && T >= 2 ? kNative | kInterleaved : kNative;
    for (int first = 0; first < T; first += 4) {
        const int n = T - first < 4 ? T - first : 4;
        Read r{};
        r.R = f.R + first * sR; r.Rout = f.R_out + first * sR;
        if (f.apply) { r.bo = f.bo_prev + first * sBo; r.inj = f.inj_prev + first * sInj; }
        r.wn = f.w_norm; r.lo = f.lo + first * sLo; r.rs = f.rs + first * sRs; r.mixed = f.mixed + first * sMixed;
        r.qinj = f.q8_inject; r.winj = f.w_inject; r.inject = injects ? f.inject_out + first * sInject : nullptr;
        r.down = f.q8_down; r.up = f.q8_up;
        r.part = scratch; r.ssg = scratch + (size_t) n * PR * NKC; r.cnt = counters;
        r.sR = (int) sR; r.sBo = (int) sBo; r.sInj = (int) sInj; r.sLo = (int) sLo; r.sRs = (int) sRs; r.sInject = (int) sInject;
        r.sMixed = (int) sMixed; r.eps = f.eps;
        if (img != kNoImage) {
            const int cp = n <= 2 ? 2 : 4;              // native_q8_1_il_cp
            r.native = (uint8_t*) images.native; r.grouped = (uint8_t*) images.grouped;
            r.bm = (int*) images.interleaved; r.pm = r.bm + N / 32 * 8 * cp; r.dl = (float*) (r.pm + N / 32 * 8 * cp);
        }
        switch (n) {
            case 1: launch<1>(r, f.apply, img, (cudaStream_t) stream); break;
            case 2: launch<2>(r, f.apply, img, (cudaStream_t) stream); break;
            case 3: launch<3>(r, f.apply, img, (cudaStream_t) stream); break;
            default: launch<4>(r, f.apply, img, (cudaStream_t) stream); break;
        }
    }
    check("read");
    return imaged;
}

}  // namespace qe::model
