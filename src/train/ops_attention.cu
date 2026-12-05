// M7 attention group. See ops_attention.hpp. Scores are materialised ([24,T,T]) and the products are cuBLAS strided
// batched gemms (no TF32, see Blas); the softmax and its backward are one block per row with a fixed reduction order.
#include <cmath>

#include "train/ops_attention.hpp"
#include "train/ops_basic.hpp"

namespace qe::train {
namespace {

constexpr int kThreads = 256, kHeads = 24, kKv = 2, kD = 256, kGroup = 12, kPairs = 32;
constexpr double kRopeBase = 10000000.0;

__device__ inline float block_sum(float v, float* sh) {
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
__device__ inline float block_max(float v, float* sh) {
    int t = threadIdx.x;
    sh[t] = v;
    __syncthreads();
    for (int s = kThreads / 2; s > 0; s >>= 1) {
        if (t < s) sh[t] = fmaxf(sh[t], sh[t + s]);
        __syncthreads();
    }
    float r = sh[0];
    __syncthreads();
    return r;
}

// cos/sin table: angle = (p0 + t) * base^(-i/32) in double, cos/sin cast to float.
__global__ void cs_k(float* cs, int T, long long p0) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * kPairs) return;
    int t = idx / kPairs, i = idx % kPairs;
    double freq = pow(kRopeBase, -(double)i / (double)kPairs);
    double ang = (double)(p0 + t) * freq;
    cs[t * 64 + i] = (float)cos(ang);
    cs[t * 64 + 32 + i] = (float)sin(ang);
}

// In place on x [T*heads, 256]; inverse = backward (rotate by the opposite angle).
__global__ void rope_k(float* x, const float* cs, int total, int heads, bool inverse) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;   // (row, pair)
    if (idx >= total * kPairs) return;
    int row = idx / kPairs, i = idx % kPairs, t = row / heads;
    float c = cs[t * 64 + i], s = cs[t * 64 + 32 + i];
    float* r = x + (size_t)row * kD;
    float a = r[i], b = r[i + kPairs];
    if (!inverse) { r[i] = a * c - b * s; r[i + kPairs] = a * s + b * c; }
    else          { r[i] = a * c + b * s; r[i + kPairs] = -a * s + b * c; }
}

// Causal softmax over rows (h, t) of S [24, T, T]; keys s > t get 0.
__global__ void softmax_k(float* s, int T) {
    __shared__ float sh[kThreads];
    size_t row = blockIdx.x;
    int t = (int)(row % T);
    float* r = s + row * T;
    float m = __int_as_float(0xff800000);
    for (int j = threadIdx.x; j <= t; j += kThreads) m = fmaxf(m, r[j]);
    m = block_max(m, sh);
    float sum = 0.f;
    for (int j = threadIdx.x; j <= t; j += kThreads) { float e = expf(r[j] - m); r[j] = e; sum += e; }
    sum = block_sum(sum, sh);
    float inv = 1.0f / sum;
    for (int j = threadIdx.x; j < T; j += kThreads) r[j] = j <= t ? r[j] * inv : 0.f;
}

// dS = P * (dP - sum_s P dP) (the 1/16 is applied in the following gemms); dp in place.
__global__ void softmax_bwd_k(const float* p, float* dp, int T) {
    __shared__ float sh[kThreads];
    size_t row = blockIdx.x;
    int t = (int)(row % T);
    const float* pr = p + row * T;
    float* dr = dp + row * T;
    float d = 0.f;
    for (int j = threadIdx.x; j <= t; j += kThreads) d += pr[j] * dr[j];
    d = block_sum(d, sh);
    for (int j = threadIdx.x; j < T; j += kThreads) dr[j] = j <= t ? pr[j] * (dr[j] - d) : 0.f;
}

inline unsigned grid(size_t n) { return (unsigned)((n + kThreads - 1) / kThreads); }

}  // namespace

bool AttnWs::alloc(int tokens, std::string& err) {
    T = tokens;
    size_t t = (size_t)tokens;
    return qn.alloc(t * kHeads * kD, err, false) && k.alloc(t * kKv * kD, err, false) &&
           v.alloc(t * kKv * kD, err, false) && p.alloc(kHeads * t * t, err, false) &&
           o.alloc(t * kHeads * kD, err, false) && cs.alloc(t * 64, err, false) &&
           kpre.alloc(t * kKv * kD, err, false) && dp.alloc(kHeads * t * t, err, false) && dO.alloc(t * kHeads * kD, err, false) &&
           dqn.alloc(t * kHeads * kD, err, false) && dkn.alloc(t * kKv * kD, err, false);
}

bool attention_fwd(Blas& b, AttnWs& ws, const float* q, const float* gate, const float* k, const float* v,
                   const float* q_norm, const float* k_norm, int T, long long p0, float* y, std::string& err) {
    if (!b.init(err)) return false;
    if (ws.T != T && !ws.alloc(T, err)) return false;
    if (T <= 0) return true;
    const size_t tt = (size_t)T * T;
    cs_k<<<grid((size_t)T * kPairs), kThreads>>>(ws.cs.p, T, p0);
    QE_TRAIN_CUDA(cudaGetLastError());
    if (!rmsnorm_fwd(q, q_norm, ws.qn.p, T * kHeads, kD, 1, 1e-6f, err)) return false;
    rope_k<<<grid((size_t)T * kHeads * kPairs), kThreads>>>(ws.qn.p, ws.cs.p, T * kHeads, kHeads, false);
    QE_TRAIN_CUDA(cudaGetLastError());
    if (!rmsnorm_fwd(k, k_norm, ws.k.p, T * kKv, kD, 1, 1e-6f, err)) return false;
    rope_k<<<grid((size_t)T * kKv * kPairs), kThreads>>>(ws.k.p, ws.cs.p, T * kKv, kKv, false);
    QE_TRAIN_CUDA(cudaGetLastError());
    QE_TRAIN_CUDA(cudaMemcpyAsync(ws.kpre.p, ws.k.p, (size_t)T * kKv * kD * sizeof(float), cudaMemcpyDeviceToDevice));
    QE_TRAIN_CUDA(cudaMemcpyAsync(ws.v.p, v, (size_t)T * kKv * kD * sizeof(float), cudaMemcpyDeviceToDevice));
    if (!kv_q8_round(ws.k.p, (size_t)T * kKv * kD, err) || !kv_q8_round(ws.v.p, (size_t)T * kKv * kD, err))
        return false;
    // S[h][t,s] = q_h[t] . k_g[s] / 16 ; row-major [T,T] = column-major [s,t]
    const float alpha = 1.0f / 16.0f, one = 1.0f, zero = 0.0f;
    for (int g = 0; g < kKv; ++g) {
        QE_TRAIN_CUBLAS(cublasSgemmStridedBatched(
            b.h, CUBLAS_OP_T, CUBLAS_OP_N, T, T, kD, &alpha, ws.k.p + g * kD, kKv * kD, 0, ws.qn.p + (size_t)g * kGroup * kD,
            kHeads * kD, kD, &zero, ws.p.p + (size_t)g * kGroup * tt, T, (long long)tt, kGroup));
    }
    softmax_k<<<kHeads * T, kThreads>>>(ws.p.p, T);
    QE_TRAIN_CUDA(cudaGetLastError());
    // o_h[t,:] = sum_s P[t,s] v_g[s,:] ; column-major o^T[256,T] = v^T[256,s] P^T[s,t]
    for (int g = 0; g < kKv; ++g) {
        QE_TRAIN_CUBLAS(cublasSgemmStridedBatched(
            b.h, CUBLAS_OP_N, CUBLAS_OP_N, kD, T, T, &one, ws.v.p + g * kD, kKv * kD, 0, ws.p.p + (size_t)g * kGroup * tt, T,
            (long long)tt, &zero, ws.o.p + (size_t)g * kGroup * kD, kHeads * kD, kD, kGroup));
    }
    return sigmoid_mul_fwd(ws.o.p, gate, y, (size_t)T * kHeads * kD, 1, err);
}

bool attention_bwd(Blas& b, AttnWs& ws, const float* q, const float* gate, const float* k, const float* q_norm,
                   const float* k_norm, const float* dy, float* dq, float* dgate, float* dk, float* dv,
                   std::string& err) {
    if (!b.init(err)) return false;
    const int T = ws.T;
    if (T <= 0) return true;
    const size_t tt = (size_t)T * T;
    const float alpha = 1.0f / 16.0f, one = 1.0f, zero = 0.0f;
    // y = o * sigmoid(gate)
    if (!sigmoid_mul_bwd(ws.o.p, gate, dy, ws.dO.p, dgate, (size_t)T * kHeads * kD, 1, err)) return false;
    // dP[h][t,s] = dO_h[t] . v_g[s]
    for (int g = 0; g < kKv; ++g) {
        QE_TRAIN_CUBLAS(cublasSgemmStridedBatched(
            b.h, CUBLAS_OP_T, CUBLAS_OP_N, T, T, kD, &one, ws.v.p + g * kD, kKv * kD, 0, ws.dO.p + (size_t)g * kGroup * kD,
            kHeads * kD, kD, &zero, ws.dp.p + (size_t)g * kGroup * tt, T, (long long)tt, kGroup));
    }
    // dV[s,:] = sum_h sum_t P_h[t,s] dO_h[t,:]  (heads of a group accumulate)
    for (int h = 0; h < kHeads; ++h) {
        int g = h / kGroup;
        QE_TRAIN_CUBLAS(cublasSgemm(b.h, CUBLAS_OP_N, CUBLAS_OP_T, kD, T, T, &one, ws.dO.p + (size_t)h * kD, kHeads * kD,
                                    ws.p.p + (size_t)h * tt, T, h % kGroup ? &one : &zero, dv + g * kD, kKv * kD));
    }
    softmax_bwd_k<<<kHeads * T, kThreads>>>(ws.p.p, ws.dp.p, T);
    QE_TRAIN_CUDA(cudaGetLastError());
    // dq_h[t,:] = sum_s dS[t,s] k_g[s,:] / 16
    for (int g = 0; g < kKv; ++g) {
        QE_TRAIN_CUBLAS(cublasSgemmStridedBatched(
            b.h, CUBLAS_OP_N, CUBLAS_OP_N, kD, T, T, &alpha, ws.k.p + g * kD, kKv * kD, 0, ws.dp.p + (size_t)g * kGroup * tt,
            T, (long long)tt, &zero, ws.dqn.p + (size_t)g * kGroup * kD, kHeads * kD, kD, kGroup));
    }
    // dk_g[s,:] = sum_h sum_t dS_h[t,s] q_h[t,:] / 16
    for (int h = 0; h < kHeads; ++h) {
        int g = h / kGroup;
        QE_TRAIN_CUBLAS(cublasSgemm(b.h, CUBLAS_OP_N, CUBLAS_OP_T, kD, T, T, &alpha, ws.qn.p + (size_t)h * kD, kHeads * kD,
                                    ws.dp.p + (size_t)h * tt, T, h % kGroup ? &one : &zero, ws.dkn.p + g * kD, kKv * kD));
    }
    // int8-KV rounding: identity. rope backward, then the norm backward on the raw inputs.
    rope_k<<<grid((size_t)T * kHeads * kPairs), kThreads>>>(ws.dqn.p, ws.cs.p, T * kHeads, kHeads, true);
    QE_TRAIN_CUDA(cudaGetLastError());
    rope_k<<<grid((size_t)T * kKv * kPairs), kThreads>>>(ws.dkn.p, ws.cs.p, T * kKv, kKv, true);
    QE_TRAIN_CUDA(cudaGetLastError());
    return rmsnorm_bwd(q, q_norm, ws.dqn.p, dq, T * kHeads, kD, 1, 1e-6f, err) &&
           rmsnorm_bwd(k, k_norm, ws.dkn.p, dk, T * kKv, kD, 1, 1e-6f, err);
}

}  // namespace qe::train
