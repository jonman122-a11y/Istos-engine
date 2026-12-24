// Two-pass Q6_K output head. Hermes designed the layout and scorer, Artemis added the error bound.
// The dense head (strata's native_mmvq_il_kernel<IlQ6K>) reads all 1,680 bytes of every row for the window's positions.
// Here the first pass reads each weight's four leading bits (the low pair taken as its midpoint, 1.5), the scales and
// two norms per row, and bounds every row's exact score from above. The best midpoint row of each of 256 buckets (by
// low id bits) is scored exactly; the k-th of those exact scores is a lower bound on the k-th largest exact score, so a
// row whose upper bound is below it for every position cannot be in any position's top k and keeps the lowest finite
// float. Every other row is scored exactly with the dense kernel's arithmetic in its order: the same bits.
//
// Bound. For a row with weights w, midpoint row m and the q8_1 activation x (real values):
//   S = w.x = m.x + (w - m).x <= M + ||w - m|| ||x||                                   (Cauchy-Schwarz)
// The dense kernel's computed score S' and this file's computed midpoint score M' are short float sums of products whose
// integer parts are exact: each term passes at most k = 32 roundings, so |S' - S| <= g sum|w_i x_i| <= g ||w|| ||x|| and
// |M' - M| <= g ||m|| ||x|| <= g (||w|| + ||w - m||) ||x||, with g = k u / (1 - k u) < 2e-6 (u = 2^-24). Hence
//   S' <= M' + ||w - m|| ||x|| + 2e-6 (2 ||w|| + ||w - m||) ||x|| + 1e-28
// (the last term covers flushed subnormals: the strata kernels build with --use_fast_math, and so does this file, so
// that the exact scores are the dense kernel's bits). The norms are rounded up and the bound is evaluated rounding
// upward. Shadow mode (QE_HEAD_SPLIT=shadow) checks it against every dense score.
//
// Geometry: n_in = 2048 (Qwen4's head: 8 Q6_K blocks a row, 128 groups of 16 weights), T = 1..4 positions.
#include "model/head_split.hpp"

#include <cuda_fp16.h>

#include <cstdio>
#include <vector>

namespace qe::model {

namespace {

constexpr int kG = 128, kB = 8, kQ8 = 64;   // 16-weight groups, Q6_K blocks and q8_1 blocks a row (n_in 2048)
constexpr int kThreads = 128, kWarps = kThreads / 32;
constexpr unsigned kFull = 0xffffffffu;
constexpr float kFloor = -0x1.fffffep127f;   // the lowest finite float
constexpr float kEps = 2.0e-6f;              // >= k u / (1 - k u) for k = 32 roundings (see above)
constexpr float kTiny = 1.0e-28f;
constexpr int kQ6Block = 210;                // ql[128], qh[64], scales[16] (int8), d (fp16)

struct View {
    const uint2* hi;
    const uint32_t* lo;
    const int8_t* s;
    const __half* d;
    const float2* bound;
    const int4* act;
    const float* xd;
    const float* xnorm;
    int rows;
};

View view(const SplitHead& h) {
    return View{(const uint2*) h.hi, h.lo, h.s, (const __half*) h.d, (const float2*) h.bound, (const int4*) h.act,
                h.xd, h.xnorm, (int) h.rows};
}

__device__ __forceinline__ bool leader() { return (threadIdx.x & 31) == 0; }
__device__ __forceinline__ int warp_index() { return (int) ((blockIdx.x * blockDim.x + threadIdx.x) / 32); }

// The exact score of `row` for W positions with the dense kernel's arithmetic in its order (Hermes's native_order,
// checked bitwise there against IlQ6K on 17,879,040 scores): lane quads take 4 bytes of a 16-weight group, the per-block
// pair sums go into four accumulators by block % 4, which are added in order, then the xor 16..1 warp sum.
template<int W>
__device__ __forceinline__ void exact_dot(const View& v, int row, float (&out)[W]) {
    const int lane = (int) (threadIdx.x & 31);
    const int select = (lane & 1) ? 0x7362 : 0x5140;
    float sums[4][W];
#pragma unroll
    for (int a = 0; a < 4; ++a)
#pragma unroll
        for (int p = 0; p < W; ++p) sums[a][p] = 0.0f;
#pragma unroll
    for (int block = 0; block < kB; ++block) {
        float pair[W];
#pragma unroll
        for (int p = 0; p < W; ++p) pair[p] = 0.0f;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int g = block * 16 + (lane / 16) * 8 + (lane % 16) / 4 + j * 4;
            const size_t off = (size_t) row * kG + (size_t) g;
            const uint2 high = v.hi[off];
            const unsigned h = (lane & 2) ? high.y : high.x;
            const unsigned l = v.lo[off] >> ((lane & 2) * 2);
            const unsigned even = ((h & 0x0f0f0f0fu) << 2) | (l & 0x03030303u);
            const unsigned odd = (((h >> 4) & 0x0f0f0f0fu) << 2) | ((l >> 2) & 0x03030303u);
            const int code = (int) __vsub4(__byte_perm(even, odd, (unsigned) select), 0x20202020u);
            const int scale = v.s[off];
#pragma unroll
            for (int p = 0; p < W; ++p) {
                const int4 x = v.act[p * kG + g];
                const int q = (int) __byte_perm((lane & 2) ? (unsigned) x.z : (unsigned) x.x,
                                                (lane & 2) ? (unsigned) x.w : (unsigned) x.y, (unsigned) select);
                const int integer = __dp4a(code, q, 0) * scale;
                pair[p] = fmaf(v.xd[p * kQ8 + g / 2], (float) integer, pair[p]);
            }
        }
        const float dd = __half2float(v.d[(size_t) row * kB + block]);
#pragma unroll
        for (int p = 0; p < W; ++p) sums[block % 4][p] = fmaf(dd, pair[p], sums[block % 4][p]);
    }
#pragma unroll
    for (int p = 0; p < W; ++p) {
        float o = sums[0][p];
        o += sums[1][p];
        o += sums[2][p];
        o += sums[3][p];
#pragma unroll
        for (int i = 16; i > 0; i /= 2) o += __shfl_xor_sync(kFull, o, i);
        out[p] = o;
    }
}

// The midpoint score (leading nibble n of a weight stands for code 4n + 1.5 - 32, in quarters 16n - 122), lane 0's sum.
template<int W>
__device__ __forceinline__ void mid_dot(const View& v, int row, float (&sum)[W]) {
    const int lane = (int) (threadIdx.x & 31);
#pragma unroll
    for (int p = 0; p < W; ++p) sum[p] = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int g = i * 32 + lane;
        const size_t off = (size_t) row * kG + (size_t) g;
        const uint2 high = v.hi[off];
        const float scale = __half2float(v.d[(size_t) row * kB + (g >> 4)]) * (float) v.s[off] * 0.25f;
        int w[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned h = (j < 2 ? high.x : high.y) >> (4 * (j & 1));
            w[j] = (int) ((((h & 0x0f0f0f0fu) << 4) | 0x06060606u) ^ 0x80808080u);
        }
#pragma unroll
        for (int p = 0; p < W; ++p) {
            const int4 x = v.act[p * kG + g];
            int dot = __dp4a(w[0], x.x, 0);
            dot = __dp4a(w[1], x.y, dot);
            dot = __dp4a(w[2], x.z, dot);
            dot = __dp4a(w[3], x.w, dot);
            sum[p] = fmaf((float) dot, scale * v.xd[p * kQ8 + g / 2], sum[p]);
        }
    }
#pragma unroll
    for (int stride = 16; stride > 0; stride /= 2)
#pragma unroll
        for (int p = 0; p < W; ++p) sum[p] += __shfl_down_sync(kFull, sum[p], stride);
}

__device__ __forceinline__ unsigned long long score_key(float f, int row, int rows) {
    unsigned u = __float_as_uint(f);
    u ^= (u & 0x80000000u) ? 0xffffffffu : 0x80000000u;   // order-preserving; ties keep the lower row id
    return ((unsigned long long) u << 32) | (unsigned) (rows - row);
}

// ---------------------------------------------------------------- load: reorder and check
// Block per row, thread g per 16-weight group: the six-bit codes u = q + 32 of the group, written as leading nibbles
// (pairs in order), trailing pairs (byte j = weights kOrderQuad[j] .. as Hermes's tail), scale and block scale; the
// row's norm sums in double. Then every u is rebuilt from the split arrays and compared with the original.
__constant__ int kTail[4][4] = {{0, 1, 8, 9}, {2, 3, 10, 11}, {4, 5, 12, 13}, {6, 7, 14, 15}};

__device__ __forceinline__ int q6_code(const uint8_t* blk, int l) {   // u in 0..63 of weight l (0..255) of a block
    const int h = l / 128, k = l % 128;
    const int low4 = k < 64 ? (blk[h * 64 + k] & 0x0f) : (blk[h * 64 + k - 64] >> 4);
    const int high2 = (blk[128 + h * 32 + (k % 32)] >> (2 * (k / 32))) & 3;
    return low4 | (high2 << 4);
}

__global__ void __launch_bounds__(kThreads) split_build_kernel(const uint8_t* __restrict__ q6, uint2* hi, uint32_t* lo,
                                                               int8_t* s, __half* d, float2* bound, int* bad) {
    __shared__ double res2[kThreads], full2[kThreads];
    const int row = (int) blockIdx.x, g = (int) threadIdx.x;
    const int b = g / 16, sub = g % 16;
    const uint8_t* blk = q6 + ((size_t) row * kB + (size_t) b) * kQ6Block;
    const int sc = (int) (int8_t) blk[192 + sub];
    const __half dh = *reinterpret_cast<const __half*>(blk + 208);
    const double step = (double) __half2float(dh) * (double) sc;
    int u[16];
#pragma unroll
    for (int t = 0; t < 16; ++t) u[t] = q6_code(blk, sub * 16 + t);
    uint8_t hb[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) hb[j] = (uint8_t) ((u[2 * j] >> 2) | ((u[2 * j + 1] >> 2) << 4));
    uint32_t tail = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) tail |= (uint32_t) (u[kTail[j][i]] & 3) << (8 * j + 2 * i);
    const size_t off = (size_t) row * kG + (size_t) g;
    uint2 hv;
    hv.x = (uint32_t) hb[0] | ((uint32_t) hb[1] << 8) | ((uint32_t) hb[2] << 16) | ((uint32_t) hb[3] << 24);
    hv.y = (uint32_t) hb[4] | ((uint32_t) hb[5] << 8) | ((uint32_t) hb[6] << 16) | ((uint32_t) hb[7] << 24);
    hi[off] = hv;
    lo[off] = tail;
    s[off] = (int8_t) sc;
    if (sub == 0) d[(size_t) row * kB + b] = dh;
    double r2 = 0.0, f2 = 0.0;
#pragma unroll
    for (int t = 0; t < 16; ++t) {
        const double w = (double) (u[t] - 32) * step, r = ((double) (u[t] & 3) - 1.5) * step;
        f2 += w * w;
        r2 += r * r;
    }
    res2[g] = r2;
    full2[g] = f2;
    // the check: each u rebuilt from what was just written (the same decode the kernels use)
    int wrong = 0;
#pragma unroll
    for (int t = 0; t < 16; ++t) {
        const int n = (int) ((t < 8 ? (hv.x >> (8 * (t / 2 % 4))) : (hv.y >> (8 * ((t - 8) / 2)))) >> (4 * (t & 1))) & 15;
        int pos = 0;
        for (int j = 0; j < 4; ++j)
            for (int i = 0; i < 4; ++i)
                if (kTail[j][i] == t) pos = 8 * j + 2 * i;
        const int l2 = (int) (tail >> pos) & 3;
        wrong += ((n << 2) | l2) != u[t];
    }
    if (wrong) atomicAdd(bad, wrong);
    __syncthreads();
    for (int k = kThreads / 2; k > 0; k /= 2) {
        if (g < k) { res2[g] += res2[g + k]; full2[g] += full2[g + k]; }
        __syncthreads();
    }
    if (g == 0) bound[row] = make_float2(__double2float_ru(sqrt(res2[0])), __double2float_ru(sqrt(full2[0])));
}

// ---------------------------------------------------------------- the window
// One block per position, thread g per 16-value group of the q8_1 activation ({half d, half s, int8 q[32]} blocks):
// the values in split order (Hermes's ORDER), the block scale, and ||x||_2 in double, rounded up.
__global__ void split_pack_kernel(const uint8_t* __restrict__ xq, int4* act, float* xd, float* xnorm) {
    __shared__ double part[kG];
    const int p = (int) blockIdx.x, g = (int) threadIdx.x;
    const uint8_t* q = xq + ((size_t) p * kQ8 + (size_t) (g / 2)) * 36;
    const int8_t* x = reinterpret_cast<const int8_t*>(q + 4 + 16 * (g & 1));
    const float dq = __half2float(*reinterpret_cast<const __half*>(q));
    if (!(g & 1)) xd[p * kQ8 + g / 2] = dq;
    int8_t bytes[16];
    int n2 = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int j = (i / 8) * 8 + ((i / 4) % 2) + 2 * (i % 4);
        bytes[i] = x[j];
        n2 += (int) x[j] * (int) x[j];
    }
    int4 out;
    out.x = (int) ((uint32_t) (uint8_t) bytes[0] | ((uint32_t) (uint8_t) bytes[1] << 8) | ((uint32_t) (uint8_t) bytes[2] << 16) | ((uint32_t) (uint8_t) bytes[3] << 24));
    out.y = (int) ((uint32_t) (uint8_t) bytes[4] | ((uint32_t) (uint8_t) bytes[5] << 8) | ((uint32_t) (uint8_t) bytes[6] << 16) | ((uint32_t) (uint8_t) bytes[7] << 24));
    out.z = (int) ((uint32_t) (uint8_t) bytes[8] | ((uint32_t) (uint8_t) bytes[9] << 8) | ((uint32_t) (uint8_t) bytes[10] << 16) | ((uint32_t) (uint8_t) bytes[11] << 24));
    out.w = (int) ((uint32_t) (uint8_t) bytes[12] | ((uint32_t) (uint8_t) bytes[13] << 8) | ((uint32_t) (uint8_t) bytes[14] << 16) | ((uint32_t) (uint8_t) bytes[15] << 24));
    act[p * kG + g] = out;
    part[g] = (double) dq * (double) dq * (double) n2;
    __syncthreads();
    for (int t = kG / 2; t > 0; t /= 2) {
        if (g < t) part[g] += part[g + t];
        __syncthreads();
    }
    if (g == 0) xnorm[p] = __double2float_ru(sqrt(part[0]));
}

// Warp per row: midpoint scores, upper bounds, the bucket maxima, and the floor (or a non-finite midpoint) in `out`.
template<int W>
__global__ void __launch_bounds__(kThreads) split_screen_kernel(View v, float* __restrict__ out, float* __restrict__ upper,
                                                                unsigned long long* __restrict__ keys) {
    const int r = warp_index();
    if (r >= v.rows) return;
    float mid[W];
    mid_dot<W>(v, r, mid);
    if (!leader()) return;
    const float2 b = v.bound[r];   // {||w - m||, ||w||}
    const float slack = __fadd_ru(__fmul_ru(2.0f, b.y), b.x);
#pragma unroll
    for (int p = 0; p < W; ++p) {
        const size_t j = (size_t) p * (size_t) v.rows + (size_t) r;
        const float xn = v.xnorm[p];
        const float delta = __fmaf_ru(b.x, xn, __fadd_ru(__fmul_ru(__fmul_ru(kEps, slack), xn), kTiny));
        upper[j] = __fadd_ru(mid[p], delta);
        atomicMax(keys + p * SplitHead::kBuckets + (r & (SplitHead::kBuckets - 1)), score_key(mid[p], r, v.rows));
        out[j] = isfinite(mid[p]) ? kFloor : mid[p];
    }
}

// Warp per bucket winner (W x 256): its exact score at its own position.
template<int W>
__global__ void __launch_bounds__(kThreads) split_seed_kernel(View v, const unsigned long long* __restrict__ keys,
                                                              float* __restrict__ seeds) {
    const int i = warp_index();
    if (i >= W * SplitHead::kBuckets) return;
    int r = v.rows - (int) (unsigned) keys[i];
    r = min(max(r, 0), v.rows - 1);
    float e[W];
    exact_dot<W>(v, r, e);
    if (leader()) {
        const int p = i / SplitHead::kBuckets;
#pragma unroll
        for (int q = 0; q < W; ++q)
            if (q == p) seeds[i] = e[q];
    }
}

// Block per position: the k-th largest of its 256 seed scores (bitonic sort; NaN sorts as -inf), k read on the device.
__global__ void split_cut_kernel(const float* __restrict__ seeds, float* __restrict__ cut, const int* __restrict__ kp) {
    __shared__ float s[SplitHead::kBuckets];
    const int i = (int) threadIdx.x;
    const float x = seeds[blockIdx.x * SplitHead::kBuckets + i];
    s[i] = isnan(x) ? __int_as_float(0xff800000) : x;   // -inf
    __syncthreads();
    for (int size = 2; size <= SplitHead::kBuckets; size *= 2) {
        for (int step = size / 2; step > 0; step /= 2) {
            const int o = i ^ step;
            if (i < o && ((s[i] > s[o]) != (bool) (i & size))) {
                const float t = s[i];
                s[i] = s[o];
                s[o] = t;
            }
            __syncthreads();
        }
    }
    if (i == 0) {
        const int k = min(max(*kp, 1), 20);
        cut[blockIdx.x] = s[SplitHead::kBuckets - k];
    }
}

// Thread per row: kept when its upper bound reaches some position's cut (ties kept).
template<int W>
__global__ void split_compact_kernel(const float* __restrict__ upper, const float* __restrict__ cut, int rows,
                                     int* __restrict__ count, int* __restrict__ ids) {
    const int r = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (r >= rows) return;
    bool take = false;
#pragma unroll
    for (int p = 0; p < W; ++p) take |= upper[(size_t) p * (size_t) rows + (size_t) r] >= cut[p];
    if (take) ids[atomicAdd(count, 1)] = r;
}

// Warps over the kept rows (the count is read on the device: a fixed grid, graph-capturable): exact scores.
template<int W>
__global__ void __launch_bounds__(kThreads) split_exact_kernel(View v, const int* __restrict__ count,
                                                               const int* __restrict__ ids, float* __restrict__ out) {
    const int n = *count;
    for (int i = warp_index(); i < n; i += (int) gridDim.x * kWarps) {
        const int r = ids[i];
        float e[W];
        exact_dot<W>(v, r, e);
        if (leader()) {
#pragma unroll
            for (int p = 0; p < W; ++p) out[(size_t) p * (size_t) v.rows + (size_t) r] = e[p];
        }
    }
}

// Warp per row: every exact score, no bound.
template<int W>
__global__ void __launch_bounds__(kThreads) split_dense_kernel(View v, float* __restrict__ out) {
    const int r = warp_index();
    if (r >= v.rows) return;
    float e[W];
    exact_dot<W>(v, r, e);
    if (leader()) {
#pragma unroll
        for (int p = 0; p < W; ++p) out[(size_t) p * (size_t) v.rows + (size_t) r] = e[p];
    }
}

// Thread per row: stats[0] windows, [1] kept rows, [2] kept scores whose bits differ from dense, [3] dropped rows
// whose dense score reaches a cut, [4] the most rows kept in one window, [5] windows that kept over 10% of the rows.
template<int W>
__global__ void split_compare_kernel(const float* __restrict__ dense, const float* __restrict__ split,
                                     const float* __restrict__ cut, const int* __restrict__ count, int rows,
                                     int* __restrict__ stats) {
    const int r = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (r == 0) {
        const int n = *count;
        atomicAdd(stats + 0, 1);
        atomicMax(stats + 4, n);
        if ((long long) n * 10 > (long long) rows) atomicAdd(stats + 5, 1);
    }
    if (r >= rows) return;
    const bool kept = split[r] != kFloor;
    int differ = 0, missed = 0;
#pragma unroll
    for (int p = 0; p < W; ++p) {
        const size_t j = (size_t) p * (size_t) rows + (size_t) r;
        if (kept) differ += __float_as_uint(split[j]) != __float_as_uint(dense[j]);
        else missed += dense[j] >= cut[p];
    }
    if (kept) atomicAdd(stats + 1, 1);
    if (differ) atomicAdd(stats + 2, differ);
    if (missed) atomicAdd(stats + 3, missed);
}

unsigned row_blocks(const SplitHead& h) { return (unsigned) ((h.rows + kWarps - 1) / kWarps); }

template<int W>
void run_dense(const SplitHead& h, const void* x_q8_1, float* logits, cudaStream_t s) {
    split_pack_kernel<<<W, kG, 0, s>>>((const uint8_t*) x_q8_1, (int4*) h.act, h.xd, h.xnorm);
    split_dense_kernel<W><<<row_blocks(h), kThreads, 0, s>>>(view(h), logits);
}

template<int W>
void run(const SplitHead& h, const void* x_q8_1, float* logits, cudaStream_t s) {
    const View v = view(h);
    cudaMemsetAsync(h.keys, 0, (size_t) W * SplitHead::kBuckets * sizeof(unsigned long long), s);
    cudaMemsetAsync(h.count, 0, sizeof(int), s);
    split_pack_kernel<<<W, kG, 0, s>>>((const uint8_t*) x_q8_1, (int4*) h.act, h.xd, h.xnorm);
    split_screen_kernel<W><<<row_blocks(h), kThreads, 0, s>>>(v, logits, h.upper, h.keys);
    split_seed_kernel<W><<<(unsigned) (W * SplitHead::kBuckets / kWarps), kThreads, 0, s>>>(v, h.keys, h.seeds);
    split_cut_kernel<<<W, SplitHead::kBuckets, 0, s>>>(h.seeds, h.cut, h.k);
    split_compact_kernel<W><<<(unsigned) ((h.rows + kThreads - 1) / kThreads), kThreads, 0, s>>>(h.upper, h.cut, (int) h.rows,
                                                                                               h.count, h.ids);
    split_exact_kernel<W><<<4096, kThreads, 0, s>>>(v, h.count, h.ids, logits);
}

}  // namespace

bool split_head_build(const void* q6k, int64_t rows, int64_t n_in, SplitHead& h, std::string& err, cudaStream_t stream) {
    if (n_in != 2048 || rows <= 0 || rows > (1 << 30) || rows % SplitHead::kBuckets != 0) {
        err = "split head: needs a 2048-wide Q6_K head with a multiple of 256 rows";
        return false;
    }
    split_head_free(h);
    h.rows = rows;
    h.n_in = n_in;
    const size_t R = (size_t) rows, T = SplitHead::kMaxT, K = SplitHead::kBuckets;
    struct Want { void** p; size_t bytes; };
    void *hi = nullptr, *lo = nullptr, *s = nullptr, *d = nullptr, *bd = nullptr, *act = nullptr, *xd = nullptr,
         *xn = nullptr, *up = nullptr, *sd = nullptr, *ct = nullptr, *ky = nullptr, *cn = nullptr, *ids = nullptr, *kk = nullptr,
         *bad = nullptr;
    const Want wants[] = {{&hi, R * kG * 8}, {&lo, R * kG * 4}, {&s, R * kG}, {&d, R * kB * 2}, {&bd, R * 8},
                          {&act, T * kG * 16}, {&xd, T * kQ8 * 4}, {&xn, T * 4}, {&up, T * R * 4}, {&sd, T * K * 4},
                          {&ct, T * 4}, {&ky, T * K * 8}, {&cn, 4}, {&ids, R * 4}, {&kk, 4}, {&bad, 4}};
    size_t total = 0;
    for (const Want& w : wants) {
        if (cudaMalloc(w.p, w.bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            for (const Want& x : wants) if (*x.p) cudaFree(*x.p);
            h = SplitHead{};
            err = "split head: cannot allocate " + std::to_string(w.bytes) + " bytes";
            return false;
        }
        total += w.bytes;
    }
    h.hi = hi; h.lo = (uint32_t*) lo; h.s = (int8_t*) s; h.d = (uint16_t*) d; h.bound = (float*) bd;
    h.act = act; h.xd = (float*) xd; h.xnorm = (float*) xn; h.upper = (float*) up; h.seeds = (float*) sd;
    h.cut = (float*) ct; h.keys = (unsigned long long*) ky; h.count = (int*) cn; h.ids = (int*) ids; h.k = (int*) kk;
    h.bytes = total - 4;
    cudaMemsetAsync(bad, 0, 4, stream);
    split_head_set_k(h, 20, stream);
    split_build_kernel<<<(unsigned) rows, kThreads, 0, stream>>>((const uint8_t*) q6k, (uint2*) hi, (uint32_t*) lo,
                                                                 (int8_t*) s, (__half*) d, (float2*) bd, (int*) bad);
    int wrong = -1;
    cudaError_t e = cudaMemcpyAsync(&wrong, bad, 4, cudaMemcpyDeviceToHost, stream);
    if (e == cudaSuccess) e = cudaStreamSynchronize(stream);
    cudaFree(bad);
    if (e != cudaSuccess || wrong != 0) {
        err = e != cudaSuccess ? std::string("split head: ") + cudaGetErrorString(e)
                               : "split head: " + std::to_string(wrong) + " weights differ after the reorder";
        split_head_free(h);
        return false;
    }
    return true;
}

void split_head_free(SplitHead& h) {
    for (void* p : {h.hi, (void*) h.lo, (void*) h.s, (void*) h.d, (void*) h.bound, h.act, (void*) h.xd, (void*) h.xnorm,
                    (void*) h.upper, (void*) h.seeds, (void*) h.cut, (void*) h.keys, (void*) h.count, (void*) h.ids, (void*) h.k})
        if (p) cudaFree(p);
    h = SplitHead{};
}

void split_head_set_k(const SplitHead& h, int k, cudaStream_t stream) {
    static int ks[21];   // a stable host source for each rank (the copy may still be pending when this returns)
    k = k < 1 ? 1 : (k > 20 ? 20 : k);
    ks[k] = k;
    cudaMemcpyAsync(h.k, &ks[k], sizeof(int), cudaMemcpyHostToDevice, stream);
}

void split_head_logits(const SplitHead& h, const void* x_q8_1, int T, float* logits, cudaStream_t stream) {
    switch (T) {
        case 1: run<1>(h, x_q8_1, logits, stream); break;
        case 2: run<2>(h, x_q8_1, logits, stream); break;
        case 3: run<3>(h, x_q8_1, logits, stream); break;
        default: run<4>(h, x_q8_1, logits, stream); break;
    }
}

void split_head_dense(const SplitHead& h, const void* x_q8_1, int T, float* logits, cudaStream_t stream) {
    for (int t = 0; t < T; t += SplitHead::kMaxT) {
        const uint8_t* x = (const uint8_t*) x_q8_1 + (size_t) t * kQ8 * 36;
        float* out = logits + (size_t) t * (size_t) h.rows;
        switch (T - t) {
            case 1: run_dense<1>(h, x, out, stream); break;
            case 2: run_dense<2>(h, x, out, stream); break;
            case 3: run_dense<3>(h, x, out, stream); break;
            default: run_dense<4>(h, x, out, stream); break;
        }
    }
}

void split_head_compare(const SplitHead& h, const float* dense, const float* split, int T, int* stats, cudaStream_t stream) {
    const unsigned blocks = (unsigned) ((h.rows + kThreads - 1) / kThreads);
    switch (T) {
        case 1: split_compare_kernel<1><<<blocks, kThreads, 0, stream>>>(dense, split, h.cut, h.count, (int) h.rows, stats); break;
        case 2: split_compare_kernel<2><<<blocks, kThreads, 0, stream>>>(dense, split, h.cut, h.count, (int) h.rows, stats); break;
        case 3: split_compare_kernel<3><<<blocks, kThreads, 0, stream>>>(dense, split, h.cut, h.count, (int) h.rows, stats); break;
        default: split_compare_kernel<4><<<blocks, kThreads, 0, stream>>>(dense, split, h.cut, h.count, (int) h.rows, stats); break;
    }
}

}  // namespace qe::model
