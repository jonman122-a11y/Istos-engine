// M7 fit pieces (see ops_fit.hpp).
#include <cmath>

#include "train/ops_fit.hpp"

namespace qe::train {
namespace {

__global__ void adam_k(float* p, const float* g, float* m, float* v, size_t n, float b1, float b2, float step_size,
                       float bc2_sqrt, float eps) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float gi = g[i];
    const float mi = m[i] + (gi - m[i]) * (1.0f - b1);     // torch: exp_avg.lerp_(grad, 1 - beta1)
    const float vi = v[i] * b2 + (1.0f - b2) * gi * gi;     // exp_avg_sq.mul_(beta2).addcmul_(grad, grad, 1 - beta2)
    m[i] = mi;
    v[i] = vi;
    const float denom = sqrtf(vi) / bc2_sqrt + eps;
    p[i] -= step_size * (mi / denom);
}

__global__ void scale_k(const float* s, float* d, size_t n, float k) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) d[i] = s[i] * k;
}

}  // namespace

bool linear_wgrad(Blas& b, const float* dy, const float* x, float* dw, int rows, int in, int out, std::string& err,
                  bool accumulate) {
    if (!b.init(err)) return false;
    const float one = 1.0f, beta = accumulate ? 1.0f : 0.0f;
    // column-major: cm(dW) [in, out] = cm(x) [in, R] * cm(dy)^T [R, out]
    QE_TRAIN_CUBLAS(cublasSgemm(b.h, CUBLAS_OP_N, CUBLAS_OP_T, in, out, rows, &one, x, in, dy, out, &beta, dw, in));
    return true;
}

bool scale_copy(const float* src, float* dst, size_t n, float s, std::string& err) {
    if (!n) return true;
    scale_k<<<(unsigned)((n + 255) / 256), 256>>>(src, dst, n, s);
    QE_TRAIN_CUDA(cudaGetLastError());
    return true;
}

bool branch_fwd(Blas& b, const float* x, const float* a, const float* bm, float* u, float* y, int rows, int n,
                int rank, float scale, std::string& err) {
    if (!linear_fwd(b, x, a, u, rows, n, rank, err)) return false;
    QE_TRAIN_CUDA(cudaMemcpyAsync(y, x, (size_t)rows * n * sizeof(float), cudaMemcpyDeviceToDevice));
    if (scale == 1.0f) return linear_fwd(b, u, bm, y, rows, rank, n, err, true);
    // y += scale u B^T: scale a copy of u (rows x rank is small)
    DevBuf us;
    return us.alloc((size_t)rows * rank, err, false) && scale_copy(u, us.p, (size_t)rows * rank, scale, err) &&
           linear_fwd(b, us.p, bm, y, rows, rank, n, err, true);
}

bool branch_bwd(Blas& b, const float* x, const float* a, const float* bm, const float* u, const float* dy, float* du,
                float* dx, float* da, float* db, int rows, int n, int rank, float scale, bool accumulate,
                std::string& err) {
    // the branch output is scale * (u B^T): d(u B^T) = scale dy
    DevBuf dys;
    const float* g = dy;
    if (scale != 1.0f) {
        if (!dys.alloc((size_t)rows * n, err, false) || !scale_copy(dy, dys.p, (size_t)rows * n, scale, err)) return false;
        g = dys.p;
    }
    if (!linear_wgrad(b, g, u, db, rows, rank, n, err, accumulate)) return false;   // dB[n, rank] += g^T u
    if (!linear_bwd(b, g, bm, du, rows, rank, n, err)) return false;                // du[R, rank] = g B
    if (!linear_wgrad(b, du, x, da, rows, n, rank, err, accumulate)) return false;  // dA[rank, n] += du^T x
    if (dx != dy) QE_TRAIN_CUDA(cudaMemcpyAsync(dx, dy, (size_t)rows * n * sizeof(float), cudaMemcpyDeviceToDevice));
    return linear_bwd(b, du, a, dx, rows, n, rank, err, true);                      // dx += du A
}

bool adam_step(float* p, const float* g, float* m, float* v, size_t n, int step, double lr, std::string& err,
               double beta1, double beta2, double eps) {
    if (!n) return true;
    // torch (single-tensor and foreach paths): bias corrections in double from python floats, then
    // step_size = lr / bc1, denom = sqrt(v) / sqrt(bc2) + eps
    const double bc1 = 1.0 - std::pow(beta1, step), bc2 = 1.0 - std::pow(beta2, step);
    adam_k<<<(unsigned)((n + 255) / 256), 256>>>(p, g, m, v, n, (float)beta1, (float)beta2, (float)(lr / bc1),
                                                 (float)std::sqrt(bc2), (float)eps);
    QE_TRAIN_CUDA(cudaGetLastError());
    return true;
}

}  // namespace qe::train
