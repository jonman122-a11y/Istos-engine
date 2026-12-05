// M7 head losses. One block per row; fixed-order reductions (repeatable bits). Row statistics in double: a vocabulary
// of 248k terms summed in float would lose the low bits the 1e-5 checks see.
#include "train/common.hpp"
#include "train/ops_head.hpp"

namespace qe::train {
namespace {

constexpr int kThreads = 512;

__device__ double block_sum_d(double v, double* sh) {
    int t = threadIdx.x;
    sh[t] = v;
    __syncthreads();
    for (int s = kThreads / 2; s > 0; s >>= 1) {
        if (t < s) sh[t] += sh[t + s];
        __syncthreads();
    }
    double r = sh[0];
    __syncthreads();
    return r;
}

__device__ float block_max(float v, float* sh) {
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

// per row: mx, lse (double); returns lse
__device__ double row_lse(const float* row, int vocab, double* shd, float* shf) {
    float m = __int_as_float(0xff800000);   // -inf
    for (int j = threadIdx.x; j < vocab; j += kThreads) m = fmaxf(m, row[j]);
    m = block_max(m, shf);
    double s = 0.0;
    for (int j = threadIdx.x; j < vocab; j += kThreads) s += exp((double)row[j] - (double)m);
    s = block_sum_d(s, shd);
    return (double)m + log(s);
}

__global__ void ce_k(const float* logits, const int32_t* targets, double* row_loss, float* dlogits, int vocab,
                     float g) {
    __shared__ double shd[kThreads];
    __shared__ float shf[kThreads];
    const int i = blockIdx.x;
    const float* row = logits + (size_t)i * vocab;
    double lse = row_lse(row, vocab, shd, shf);
    int t = targets[i];
    if (threadIdx.x == 0) row_loss[i] = lse - (double)row[t];
    float* drow = dlogits + (size_t)i * vocab;
    for (int j = threadIdx.x; j < vocab; j += kThreads) {
        double p = exp((double)row[j] - lse);
        drow[j] = (float)((p - (j == t ? 1.0 : 0.0)) * g);
    }
}

__global__ void kl_k(const float* logits, const float* base, double* row_loss, float* dlogits, int vocab, float g) {
    __shared__ double shd[kThreads];
    __shared__ float shf[kThreads];
    const int i = blockIdx.x;
    const float* row = logits + (size_t)i * vocab;
    const float* b = base + (size_t)i * vocab;
    double lse = row_lse(row, vocab, shd, shf);
    double acc = 0.0;
    float* drow = dlogits + (size_t)i * vocab;
    for (int j = threadIdx.x; j < vocab; j += kThreads) {
        double pb = exp((double)b[j]);
        double lq = (double)row[j] - lse;
        acc += pb * ((double)b[j] - lq);
        drow[j] = (float)((exp(lq) - pb) * g);
    }
    acc = block_sum_d(acc, shd);
    if (threadIdx.x == 0) row_loss[i] = acc;
}

__global__ void lsm_k(const float* logits, float* out, int vocab) {
    __shared__ double shd[kThreads];
    __shared__ float shf[kThreads];
    const int i = blockIdx.x;
    const float* row = logits + (size_t)i * vocab;
    double lse = row_lse(row, vocab, shd, shf);
    for (int j = threadIdx.x; j < vocab; j += kThreads) out[(size_t)i * vocab + j] = (float)((double)row[j] - lse);
}

// mean of n doubles (one thread; n is small) into a float
__global__ void mean_k(const double* v, int n, float* out) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += v[i];
    *out = (float)(s / n);
}

// Per-row losses: one device buffer kept for the process and grown on demand, instead of a cudaMalloc/cudaFree per
// call (the free synchronized the device every loss). Kernels run in stream order, so one buffer serves every call.
double* row_scratch(int n, std::string& err) {
    static double* p = nullptr;
    static int cap = 0;
    if (n > cap) {
        if (p) cudaFree(p);
        p = nullptr;
        cap = 0;
        cudaError_t e = cudaMalloc(&p, (size_t)n * sizeof(double));
        if (e != cudaSuccess) { err = std::string("loss scratch: ") + cudaGetErrorString(e); p = nullptr; return nullptr; }
        cap = n;
    }
    return p;
}

bool finish(double* rows, int n, float* loss_out, std::string& err) {
    mean_k<<<1, 1>>>(rows, n, loss_out);
    QE_TRAIN_CUDA(cudaGetLastError());
    return true;
}

}  // namespace

bool ce_fwd_bwd(const float* logits, const int32_t* targets, float* loss_out, float* dlogits, int n, int vocab,
                float scale, std::string& err) {
    if (n <= 0) { err = "ce: no rows"; return false; }
    double* rows = row_scratch(n, err);
    if (!rows) return false;
    ce_k<<<n, kThreads>>>(logits, targets, rows, dlogits, vocab, scale / n);
    QE_TRAIN_CUDA(cudaGetLastError());
    return finish(rows, n, loss_out, err);
}

bool kl_fwd_bwd(const float* logits, const float* base_logprobs, float* loss_out, float* dlogits, int n, int vocab,
                float scale, std::string& err) {
    if (n <= 0) { err = "kl: no rows"; return false; }
    double* rows = row_scratch(n, err);
    if (!rows) return false;
    kl_k<<<n, kThreads>>>(logits, base_logprobs, rows, dlogits, vocab, scale / n);
    QE_TRAIN_CUDA(cudaGetLastError());
    return finish(rows, n, loss_out, err);
}

bool log_softmax(const float* logits, float* out, int n, int vocab, std::string& err) {
    if (n) lsm_k<<<n, kThreads>>>(logits, out, vocab);
    QE_TRAIN_CUDA(cudaGetLastError());
    return true;
}

}  // namespace qe::train
