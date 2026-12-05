// M7 shared pieces: device buffers, cuBLAS linear forward/backward. See common.hpp.
#include "train/common.hpp"

namespace qe::train {

DevBuf& DevBuf::operator=(DevBuf&& o) noexcept {
    if (this != &o) {
        if (p) cudaFree(p);
        p = o.p; n = o.n; o.p = nullptr; o.n = 0;
    }
    return *this;
}

DevBuf::~DevBuf() { if (p) cudaFree(p); }

bool DevBuf::alloc(size_t count, std::string& err, bool zero) {
    if (p) { cudaFree(p); p = nullptr; n = 0; }
    if (count == 0) return true;
    QE_TRAIN_CUDA(cudaMalloc(&p, count * sizeof(float)));
    n = count;
    if (zero) QE_TRAIN_CUDA(cudaMemset(p, 0, count * sizeof(float)));
    return true;
}

bool DevBuf::upload(const std::vector<float>& h, std::string& err) {
    if (h.size() != n && !alloc(h.size(), err, false)) return false;
    if (n) QE_TRAIN_CUDA(cudaMemcpy(p, h.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    return true;
}

bool DevBuf::download(std::vector<float>& h, std::string& err) const {
    h.resize(n);
    if (n) QE_TRAIN_CUDA(cudaMemcpy(h.data(), p, n * sizeof(float), cudaMemcpyDeviceToHost));
    return true;
}

bool Blas::init(std::string& err) {
    if (h) return true;
    QE_TRAIN_CUBLAS(cublasCreate(&h));
    QE_TRAIN_CUBLAS(cublasSetMathMode(h, CUBLAS_PEDANTIC_MATH));   // no TF32, no reduced-precision reductions
    return true;
}

Blas::~Blas() { if (h) cublasDestroy(h); }

// cuBLAS is column-major. A row-major [R, C] matrix is a column-major [C, R] one.
bool linear_fwd(Blas& b, const float* x, const float* w, float* y, int rows, int in, int out, std::string& err,
                bool accumulate) {
    if (!b.init(err)) return false;
    const float one = 1.0f, beta = accumulate ? 1.0f : 0.0f;
    // y^T[out, R] = W[out, in] x^T[in, R]; column-major: y(cm out x R) = W^T(cm: W row-major [out,in] is cm [in,out]) ...
    // cm(W) = [in, out]; we need op(cm(W)) = [out, in] -> transpose.
    QE_TRAIN_CUBLAS(cublasSgemm(b.h, CUBLAS_OP_T, CUBLAS_OP_N, out, rows, in, &one, w, in, x, in, &beta, y, out));
    return true;
}

bool linear_bwd(Blas& b, const float* dy, const float* w, float* dx, int rows, int in, int out, std::string& err,
                bool accumulate) {
    if (!b.init(err)) return false;
    const float one = 1.0f, beta = accumulate ? 1.0f : 0.0f;
    // dx[R, in] = dy[R, out] W[out, in]; column-major: dx(cm in x R) = cm(W)[in, out] * cm(dy)[out, R]
    QE_TRAIN_CUBLAS(cublasSgemm(b.h, CUBLAS_OP_N, CUBLAS_OP_N, in, rows, out, &one, w, in, dy, out, &beta, dx, in));
    return true;
}

__global__ void add_kernel(const float* a, const float* b, float* d, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) d[i] = a[i] + b[i];
}

bool add(const float* a, const float* b, float* dst, size_t n, std::string& err) {
    if (!n) return true;
    add_kernel<<<(unsigned)((n + 255) / 256), 256>>>(a, b, dst, n);
    QE_TRAIN_CUDA(cudaGetLastError());
    return true;
}

}  // namespace qe::train
