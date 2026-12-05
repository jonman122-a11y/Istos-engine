// M7 fit pieces: the SRLORA01 residual branch (flash_deeper_layer.branch: y = x + scale (x A^T) B^T on rows of the
// flattened residual), its backward with the adapter's weight gradients, and torch.optim.Adam's update (defaults:
// betas 0.9 / 0.999, eps 1e-8, no weight decay, no amsgrad), all float32 on the device.
#pragma once
#include <string>

#include "train/common.hpp"

namespace qe::train {

// dW[out, in] (+)= dy[R, out]^T x[R, in].
bool linear_wgrad(Blas& b, const float* dy, const float* x, float* dw, int rows, int in, int out, std::string& err,
                  bool accumulate);

// u[R, rank] = x A^T (kept for backward); y[R, n] = x + scale u B^T. A: [rank, n], B: [n, rank]. y must not alias x.
bool branch_fwd(Blas& b, const float* x, const float* a, const float* bm, float* u, float* y, int rows, int n,
                int rank, float scale, std::string& err);

// From dy: dB (+)= scale dy^T u, du = scale dy B (workspace [R, rank]), dA (+)= du^T x, dx = dy + du A.
// dx may alias dy.
bool branch_bwd(Blas& b, const float* x, const float* a, const float* bm, const float* u, const float* dy, float* du,
                float* dx, float* da, float* db, int rows, int n, int rank, float scale, bool accumulate,
                std::string& err);

// One Adam step on n parameters; `step` counts from 1 (torch's state['step'] after its increment).
bool adam_step(float* p, const float* g, float* m, float* v, size_t n, int step, double lr, std::string& err,
               double beta1 = 0.9, double beta2 = 0.999, double eps = 1e-8);

// dst = s * src
bool scale_copy(const float* src, float* dst, size_t n, float s, std::string& err);

}  // namespace qe::train
