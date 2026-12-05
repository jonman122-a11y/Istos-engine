// M7 basic ops: forward and backward of the elementwise and per-row pieces every layer uses. See common.hpp for the
// conventions. Each backward writes (does not accumulate) the gradients it names, unless it says otherwise.
#pragma once
#include <cstdint>
#include <string>

namespace qe::train {

// y = x * rsqrt(mean(x^2) + eps) * g, per row of d values. g holds `groups` rows of d: row r uses g[(r % groups) * d].
// (groups = 1: one gain; the hyper-connection norms use groups = 4, one gain per stream.)
bool rmsnorm_fwd(const float* x, const float* g, float* y, int rows, int d, int groups, float eps, std::string& err);
bool rmsnorm_bwd(const float* x, const float* g, const float* dy, float* dx, int rows, int d, int groups, float eps,
                 std::string& err);

// y = silu(x * scale) (n values).
bool silu_fwd(const float* x, float* y, size_t n, float scale, std::string& err);
bool silu_bwd(const float* x, const float* dy, float* dx, size_t n, float scale, std::string& err);

// h = silu(a) * b (n values).
bool swiglu_fwd(const float* a, const float* b, float* h, size_t n, std::string& err);
bool swiglu_bwd(const float* a, const float* b, const float* dh, float* da, float* db, size_t n, std::string& err);

// y[i] = x[i] * sigmoid(g[i / bcast]) (n values of x; g has n / bcast). bcast = 1: elementwise.
bool sigmoid_mul_fwd(const float* x, const float* g, float* y, size_t n, size_t bcast, std::string& err);
// dx written; dg written (n / bcast values, summed over each broadcast group).
bool sigmoid_mul_bwd(const float* x, const float* g, const float* dy, float* dx, float* dg, size_t n, size_t bcast,
                     std::string& err);

// The hyper-connection read's mix: m[t, d] = mean_h xn[t, h, d] * sigmoid(gate[t, h, d]), h < hc.
bool hc_mix_fwd(const float* xn, const float* gate, float* m, int tokens, int hc, int d, std::string& err);
bool hc_mix_bwd(const float* xn, const float* gate, const float* dm, float* dxn, float* dgate, int tokens, int hc,
                int d, std::string& err);

// The residual write: out[t, h, :] = r[t, h, :] + y[t, :] * 2 sigmoid(inject[t, h] / 4).
// Backward: dr = dout (the caller may alias dr with dout), dy, dinject written; either may be null (not computed:
// dy needs only inject and dout, so it can be had before y exists).
bool combine_fwd(const float* r, const float* y, const float* inject, float* out, int tokens, int hc, int d,
                 std::string& err);
bool combine_bwd(const float* y, const float* inject, const float* dout, float* dy, float* dinject, int tokens,
                 int hc, int d, std::string& err);

// Straight-through activation rounding, in place (forward only; backward is the identity):
// Q8_1 round trip per 32-value block (flash_deeper_layer.q8_1), int8 KV round trip per 64-value group (kv_q8).
bool q8_1_round(float* x, size_t n, std::string& err);
bool kv_q8_round(float* x, size_t n, std::string& err);

}  // namespace qe::train
