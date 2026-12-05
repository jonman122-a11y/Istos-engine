// M7 basic ops. See ops_basic.hpp. Reductions over a row use one block per row and a fixed reduction order, so a
// kernel gives the same bits run to run.
#include <cuda_fp16.h>

#include "train/common.hpp"
#include "train/ops_basic.hpp"

namespace qe::train {
namespace {

constexpr int kThreads = 256;

__device__ inline float block_sum(float v, float* sh) {
    // fixed-order tree over the block (kThreads threads)
    int t = threadIdx.x;
    sh[t] = v;
    __syncthreads();
    for (int s = kThreads / 2; s > 0; s >>= 1) {
        if (t < s) sh[t] += sh[t + s];
        __syncthreads();
    }
    float r = sh[0];
    __syncthreads();
    return r;
}

__device__ inline float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }

__global__ void rmsnorm_fwd_k(const float* x, const float* g, float* y, int d, int groups, float eps) {
    __shared__ float sh[kThreads];
    const int row = blockIdx.x;
    const float* xr = x + (size_t)row * d;
    const float* gr = g + (size_t)(row % groups) * d;
    float s = 0.f;
    for (int i = threadIdx.x; i < d; i += kThreads) s += xr[i] * xr[i];
    s = block_sum(s, sh);
    const float r = rsqrtf(s / d + eps);
    for (int i = threadIdx.x; i < d; i += kThreads) y[(size_t)row * d + i] = xr[i] * r * gr[i];
}

__global__ void rmsnorm_bwd_k(const float* x, const float* g, const float* dy, float* dx, int d, int groups, float eps) {
    __shared__ float sh[kThreads];
    const int row = blockIdx.x;
    const float* xr = x + (size_t)row * d;
    const float* gr = g + (size_t)(row % groups) * d;
    const float* dyr = dy + (size_t)row * d;
    float s = 0.f, c = 0.f;
    for (int i = threadIdx.x; i < d; i += kThreads) {
        s += xr[i] * xr[i];
        c += dyr[i] * gr[i] * xr[i];
    }
    s = block_sum(s, sh);
    c = block_sum(c, sh);
    const float r = rsqrtf(s / d + eps);
    const float k = r * r * r * c / d;
    for (int i = threadIdx.x; i < d; i += kThreads) dx[(size_t)row * d + i] = r * dyr[i] * gr[i] - xr[i] * k;
}

__global__ void silu_fwd_k(const float* x, float* y, size_t n, float scale) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) { float u = x[i] * scale; y[i] = u * sigm(u); }
}

__global__ void silu_bwd_k(const float* x, const float* dy, float* dx, size_t n, float scale) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) {
        float u = x[i] * scale, s = sigm(u);
        dx[i] = dy[i] * s * (1.0f + u * (1.0f - s)) * scale;
    }
}

__global__ void swiglu_fwd_k(const float* a, const float* b, float* h, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) h[i] = a[i] * sigm(a[i]) * b[i];
}

__global__ void swiglu_bwd_k(const float* a, const float* b, const float* dh, float* da, float* db, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) {
        float s = sigm(a[i]);
        db[i] = dh[i] * a[i] * s;
        da[i] = dh[i] * b[i] * s * (1.0f + a[i] * (1.0f - s));
    }
}

__global__ void sigmoid_mul_fwd_k(const float* x, const float* g, float* y, size_t n, size_t bcast) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) y[i] = x[i] * sigm(g[i / bcast]);
}

__global__ void sigmoid_mul_dx_k(const float* g, const float* dy, float* dx, size_t n, size_t bcast) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) dx[i] = dy[i] * sigm(g[i / bcast]);
}

// one block per broadcast group: dg[j] = sum_i dy x s (1 - s)
__global__ void sigmoid_mul_dg_k(const float* x, const float* g, const float* dy, float* dg, size_t bcast) {
    __shared__ float sh[kThreads];
    const size_t j = blockIdx.x;
    float acc = 0.f;
    for (size_t i = threadIdx.x; i < bcast; i += kThreads) acc += dy[j * bcast + i] * x[j * bcast + i];
    acc = block_sum(acc, sh);
    if (threadIdx.x == 0) { float s = sigm(g[j]); dg[j] = acc * s * (1.0f - s); }
}

__global__ void sigmoid_mul_dg_elem_k(const float* x, const float* g, const float* dy, float* dg, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) { float s = sigm(g[i]); dg[i] = dy[i] * x[i] * s * (1.0f - s); }
}

__global__ void hc_mix_fwd_k(const float* xn, const float* gate, float* m, int hc, int d, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;   // over tokens * d
    if (i >= n) return;
    size_t t = i / d, c = i % d;
    float acc = 0.f;
    for (int h = 0; h < hc; ++h) {
        size_t k = (t * hc + h) * d + c;
        acc += xn[k] * sigm(gate[k]);
    }
    m[i] = acc / hc;
}

__global__ void hc_mix_bwd_k(const float* xn, const float* gate, const float* dm, float* dxn, float* dgate, int hc,
                             int d, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;   // over tokens * hc * d
    if (i >= n) return;
    size_t c = i % d, t = i / ((size_t)hc * d);
    float g = dm[t * d + c] / hc, s = sigm(gate[i]);
    dxn[i] = g * s;
    dgate[i] = g * xn[i] * s * (1.0f - s);
}

__global__ void combine_fwd_k(const float* r, const float* y, const float* inj, float* out, int hc, int d, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= n) return;
    size_t c = i % d, th = i / d, t = th / hc;
    out[i] = r[i] + y[t * d + c] * 2.0f * sigm(inj[th] * 0.25f);
}

// dy[t, c] = sum_h dout[t, h, c] s[t, h]
__global__ void combine_dy_k(const float* inj, const float* dout, float* dy, int hc, int d, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;   // tokens * d
    if (i >= n) return;
    size_t t = i / d, c = i % d;
    float acc = 0.f;
    for (int h = 0; h < hc; ++h) acc += dout[(t * hc + h) * d + c] * 2.0f * sigm(inj[t * hc + h] * 0.25f);
    dy[i] = acc;
}

// one block per (t, h): dinj = sum_c dout y * s(1-s)/2
__global__ void combine_dinj_k(const float* y, const float* inj, const float* dout, float* dinj, int hc, int d) {
    __shared__ float sh[kThreads];
    const size_t th = blockIdx.x, t = th / hc;
    float acc = 0.f;
    for (int c = threadIdx.x; c < d; c += kThreads) acc += dout[th * d + c] * y[t * d + c];
    acc = block_sum(acc, sh);
    if (threadIdx.x == 0) { float s = sigm(inj[th] * 0.25f); dinj[th] = acc * s * (1.0f - s) * 0.5f; }
}

// Q8_1 round trip: one thread per 32-value block (reference: flash_deeper_layer.q8_1)
__global__ void q8_1_k(float* x, size_t blocks) {
    size_t b = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (b >= blocks) return;
    float* v = x + b * 32;
    float amax = 0.f;
    for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(v[i]));
    float d = fminf(amax / 127.0f, 65504.0f);
    float dh = __half2float(__float2half_rn(d));
    for (int i = 0; i < 32; ++i) {
        float ratio = d != 0.f ? v[i] / d : 0.f;
        float mag = fabsf(ratio), whole = floorf(mag);
        float q = copysignf(whole + ((mag - whole) >= 0.5f ? 1.f : 0.f), ratio);
        q = fminf(fmaxf(q, -127.f), 127.f);
        v[i] = q * dh;
    }
}

// int8 KV round trip: one thread per 64-value group (reference: flash_deeper_layer.kv_q8)
__global__ void kv_q8_k(float* x, size_t groups) {
    size_t gi = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (gi >= groups) return;
    float* v = x + gi * 64;
    float amax = 0.f;
    for (int i = 0; i < 64; ++i) amax = fmaxf(amax, fabsf(v[i]));
    float s = __half2float(__float2half_rn(amax / 127.0f));
    for (int i = 0; i < 64; ++i) {
        float q = s > 0.f ? fminf(fmaxf(rintf(v[i] / s), -127.f), 127.f) : 0.f;
        v[i] = __half2float(__float2half_rn(q * s));
    }
}

inline unsigned grid(size_t n) { return (unsigned)((n + kThreads - 1) / kThreads); }

}  // namespace

bool rmsnorm_fwd(const float* x, const float* g, float* y, int rows, int d, int groups, float eps, std::string& err) {
    if (rows) rmsnorm_fwd_k<<<rows, kThreads>>>(x, g, y, d, groups, eps);
    QE_TRAIN_CUDA(cudaGetLastError());
    return true;
}

bool rmsnorm_bwd(const float* x, const float* g, const float* dy, float* dx, int rows, int d, int groups, float eps,
                 std::string& err) {
    if (rows) rmsnorm_bwd_k<<<rows, kThreads>>>(x, g, dy, dx, d, groups, eps);
    QE_TRAIN_CUDA(cudaGetLastError());
    return true;
}

bool silu_fwd(const float* x, float* y, size_t n, float scale, std::string& err) {
    if (n) silu_fwd_k<<<grid(n), kThreads>>>(x, y, n, scale);
    QE_TRAIN_CUDA(cudaGetLastError());
    return true;
}

bool silu_bwd(const float* x, const float* dy, float* dx, size_t n, float scale, std::string& err) {
    if (n) silu_bwd_k<<<grid(n), kThreads>>>(x, dy, dx, n, scale);
    QE_TRAIN_CUDA(cudaGetLastError());
    return true;
}

bool swiglu_fwd(const float* a, const float* b, float* h, size_t n, std::string& err) {
    if (n) swiglu_fwd_k<<<grid(n), kThreads>>>(a, b, h, n);
    QE_TRAIN_CUDA(cudaGetLastError());
    return true;
}

bool swiglu_bwd(const float* a, const float* b, const float* dh, float* da, float* db, size_t n, std::string& err) {
    if (n) swiglu_bwd_k<<<grid(n), kThreads>>>(a, b, dh, da, db, n);
    QE_TRAIN_CUDA(cudaGetLastError());
    return true;
}

bool sigmoid_mul_fwd(const float* x, const float* g, float* y, size_t n, size_t bcast, std::string& err) {
    if (n) sigmoid_mul_fwd_k<<<grid(n), kThreads>>>(x, g, y, n, bcast);
    QE_TRAIN_CUDA(cudaGetLastError());
    return true;
}

bool sigmoid_mul_bwd(const float* x, const float* g, const float* dy, float* dx, float* dg, size_t n, size_t bcast,
                     std::string& err) {
    if (!n) return true;
    if (dg) {   // dg first: dx may alias dy
        if (bcast == 1) sigmoid_mul_dg_elem_k<<<grid(n), kThreads>>>(x, g, dy, dg, n);
        else sigmoid_mul_dg_k<<<(unsigned)(n / bcast), kThreads>>>(x, g, dy, dg, bcast);
    }
    sigmoid_mul_dx_k<<<grid(n), kThreads>>>(g, dy, dx, n, bcast);
    QE_TRAIN_CUDA(cudaGetLastError());
    return true;
}

bool hc_mix_fwd(const float* xn, const float* gate, float* m, int tokens, int hc, int d, std::string& err) {
    size_t n = (size_t)tokens * d;
    if (n) hc_mix_fwd_k<<<grid(n), kThreads>>>(xn, gate, m, hc, d, n);
    QE_TRAIN_CUDA(cudaGetLastError());
    return true;
}

bool hc_mix_bwd(const float* xn, const float* gate, const float* dm, float* dxn, float* dgate, int tokens, int hc,
                int d, std::string& err) {
    size_t n = (size_t)tokens * hc * d;
    if (n) hc_mix_bwd_k<<<grid(n), kThreads>>>(xn, gate, dm, dxn, dgate, hc, d, n);
    QE_TRAIN_CUDA(cudaGetLastError());
    return true;
}

bool combine_fwd(const float* r, const float* y, const float* inject, float* out, int tokens, int hc, int d,
                 std::string& err) {
    size_t n = (size_t)tokens * hc * d;
    if (n) combine_fwd_k<<<grid(n), kThreads>>>(r, y, inject, out, hc, d, n);
    QE_TRAIN_CUDA(cudaGetLastError());
    return true;
}

bool combine_bwd(const float* y, const float* inject, const float* dout, float* dy, float* dinject, int tokens,
                 int hc, int d, std::string& err) {
    if (!tokens) return true;
    if (dinject) combine_dinj_k<<<tokens * hc, kThreads>>>(y, inject, dout, dinject, hc, d);
    size_t n = (size_t)tokens * d;
    if (dy) combine_dy_k<<<grid(n), kThreads>>>(inject, dout, dy, hc, d, n);
    QE_TRAIN_CUDA(cudaGetLastError());
    return true;
}

bool q8_1_round(float* x, size_t n, std::string& err) {
    if (n % 32) { err = "q8_1_round: n not a multiple of 32"; return false; }
    if (n) q8_1_k<<<grid(n / 32), kThreads>>>(x, n / 32);
    QE_TRAIN_CUDA(cudaGetLastError());
    return true;
}

bool kv_q8_round(float* x, size_t n, std::string& err) {
    if (n % 64) { err = "kv_q8_round: n not a multiple of 64"; return false; }
    if (n) kv_q8_k<<<grid(n / 64), kThreads>>>(x, n / 64);
    QE_TRAIN_CUDA(cudaGetLastError());
    return true;
}

}  // namespace qe::train
