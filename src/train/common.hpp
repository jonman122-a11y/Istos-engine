// M7 (engine backward pass): shared pieces of the training kernels.
//
// Training scope: gradients of a loss with respect to the
// residual entering a layer, through layers L+1..47 and the head, weights frozen, routes fixed from the forward. All
// math is float32 and follows the Python trainer (scripts/team_testing/flash_deeper_layer.py, flash_compact_layers.py,
// flash_compact_deep.py) op for op; the trainer, run in float64 on synthetic tensors, is every kernel's reference.
// Activation rounding the trainer emulates with straight-through estimators (Q8_1, int8 KV) is applied in forward
// and is the identity in backward, as there.
//
// Conventions: row-major; a linear layer is y[R, out] = x[R, in] W^T with W stored [out, in] (torch layout, the
// trainer's decoded weights); every backward accumulates nothing implicitly: it writes its input gradients.
#pragma once
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace qe::train {

#define QE_TRAIN_CUDA(x)                                                                                      \
    do {                                                                                                     \
        cudaError_t e_ = (x);                                                                                \
        if (e_ != cudaSuccess) { err = std::string(#x) + ": " + cudaGetErrorString(e_); return false; }       \
    } while (0)
#define QE_TRAIN_CUBLAS(x)                                                                                    \
    do {                                                                                                     \
        cublasStatus_t s_ = (x);                                                                             \
        if (s_ != CUBLAS_STATUS_SUCCESS) { err = std::string(#x) + ": cublas status " + std::to_string((int)s_); return false; } \
    } while (0)

// A device float buffer (owning).
struct DevBuf {
    float* p = nullptr;
    size_t n = 0;
    DevBuf() = default;
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    DevBuf(DevBuf&& o) noexcept : p(o.p), n(o.n) { o.p = nullptr; o.n = 0; }
    DevBuf& operator=(DevBuf&& o) noexcept;
    ~DevBuf();
    bool alloc(size_t count, std::string& err, bool zero = true);
    bool upload(const std::vector<float>& h, std::string& err);
    bool download(std::vector<float>& h, std::string& err) const;
};

// One cuBLAS handle with TF32 off (the trainer runs torch with allow_tf32 = False).
struct Blas {
    cublasHandle_t h = nullptr;
    bool init(std::string& err);
    ~Blas();
};

// y[R, out] = x[R, in] W^T (+= when accumulate). W: [out, in].
bool linear_fwd(Blas& b, const float* x, const float* w, float* y, int rows, int in, int out, std::string& err,
                bool accumulate = false);
// dx[R, in] = dy[R, out] W (+= when accumulate).
bool linear_bwd(Blas& b, const float* dy, const float* w, float* dx, int rows, int in, int out, std::string& err,
                bool accumulate = false);

// dst = a + b (n floats); dst may alias either.
bool add(const float* a, const float* b, float* dst, size_t n, std::string& err);

}  // namespace qe::train
