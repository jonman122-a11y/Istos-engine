// M7 moe ops: router weights and the routed experts, forward and backward, routes fixed from the forward.
// float32; math is flash_compact_layers.CompactLayer.experts (routes given) with the Q8_1 activation rounding as a
// straight-through estimator: rounded in forward (x once per token, h = silu(gate) * up per slot), identity in
// backward. The shared expert is not part of these ops. Weights are frozen: no weight gradients are produced.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "train/common.hpp"

namespace qe::train {

// Device int32 buffer (owning).
struct DevInts {
    int* p = nullptr;
    size_t n = 0;
    DevInts() = default;
    DevInts(const DevInts&) = delete;
    DevInts& operator=(const DevInts&) = delete;
    ~DevInts();
    bool alloc(size_t count, std::string& err);
    bool upload(const std::vector<int>& h, std::string& err);
};

// Router. logits [T, E] (the router projection stays outside), ids [T, K] int32 device (fixed routes, distinct per
// token, K <= 32). w[t,k] = p[t, ids[t,k]] / max(sum_k p[t, ids[t,k]], 6.103515625e-5), p = softmax(logits).
bool moe_router_fwd(const float* logits, const int* ids, float* w, int T, int E, int K, std::string& err);
// dlogits [T, E] written from dw [T, K] (recomputes the softmax; nothing saved). Gradient through the clamp is zero
// when the sum is below the clamp, as torch.clamp_min.
bool moe_router_bwd(const float* logits, const int* ids, const float* dw, float* dlogits, int T, int E, int K,
                    std::string& err);

// Source of the expert weights, torch [out, in] layout, device float32: gate, up [F, D]; down [D, F].
// get() is called once per used expert per call (fwd, bwd or fwdbwd) and may decode into a scratch:
// the pointers only have to stay valid until the next get() call (or until the pass returns).
struct ExpertWeights {
    virtual ~ExpertWeights() = default;
    virtual bool get(int e, const float** gate, const float** up, const float** down, std::string& err) = 0;
};

// State saved by moe_experts_fwd for moe_experts_bwd (and reusable across calls; buffers only grow).
// Memory: a, b = 2 * T * K * F floats saved (T = 2048: 105 MB); scratch 2 * nmax * D + 4 * nmax * F floats and
// T * D for the rounded x (nmax = rows of the busiest expert, <= T); h and its rounding are recomputed in backward.
struct MoeState {
    int T = 0, K = 0, D = 0, F = 0;
    std::vector<int> used;      // distinct experts, ascending
    std::vector<int> off;       // used.size() + 1 row offsets; rows are the (t, slot) pairs grouped by expert
    std::vector<int> row_t, row_slot;   // per sorted row (host); order[r] = row_t[r] * K + row_slot[r]
    DevInts d_row_t, d_row_slot;
    DevBuf a, b;                // [T*K, F] gate and up outputs, sorted-row order
    DevBuf xq, sD1, sD2, sF0, sF1, sF2, sF3;
};

// out[T, D] = sum_k w[t,k] * Down_e(q8(silu(Gate_e(q8(x[t]))) * Up_e(q8(x[t])))), e = ids[t,k]. out written.
bool moe_experts_fwd(Blas& blas, ExpertWeights& W, const float* x, const int* ids, const float* w, float* out, int T,
                     int D, int F, int K, MoeState& st, std::string& err);
// dx [T, D] (summed over slots) and dw [T, K] written, from dout [T, D]; w as given to the forward.
bool moe_experts_bwd(Blas& blas, ExpertWeights& W, MoeState& st, const float* w, const float* dout, float* dx,
                     float* dw, std::string& err);
// Forward and backward in one pass, each expert fetched once (get() once per used expert instead of twice): out as
// moe_experts_fwd, dx and dw as moe_experts_bwd, for a caller that has dout before it needs out (the layer backward's
// recompute). Same kernels on the same inputs in the same expert order: out, dx and dw are bit for bit what the two
// separate calls write. a and b are not saved (per-expert scratch only), so st serves no later moe_experts_bwd.
bool moe_experts_fwdbwd(Blas& blas, ExpertWeights& W, const float* x, const int* ids, const float* w,
                        const float* dout, float* out, float* dx, float* dw, int T, int D, int F, int K, MoeState& st,
                        std::string& err);

}  // namespace qe::train
