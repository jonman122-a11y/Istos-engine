// One-token hyper-connection read (norm, down, up) with the vendored fused_gr kernels' arithmetic, faster.
#pragma once

#include "strata/kernels/fused_gr.hpp"

namespace qe::model {

// The single-token BF16 read of strata::kernels::fused_gr_read_multi (its default variant: gr_norm_multi,
// gr_down_multi, gr_up_multi): every value is computed with the same operations in the same order, so the results are
// the same bits; only the work is spread for latency. Norm: one block per stream instead of one block. Down: one warp
// per row as before, four warps a block (65 blocks instead of 33), each lane's weight chunks double-buffered in
// registers and the activations read from global memory instead of staged tiles. Up: each warp loads its eight rows'
// weights before any of their dot products.
// Applies when the read has no Q8_0 projections and no q8_1 output (a.q8_down / a.q8_mixed null); returns false
// otherwise (and launches nothing), so the caller uses fused_gr_read_multi. The xn scratch holds hc * n_embd floats.
bool gr_read_fast(const strata::kernels::FusedGrArgs& a, float* xn, void* stream);

// The same read over a window of 2..kFusedGrMaxT tokens (a[t] per token, the same weights): each row's values are
// exactly gr_read_fast's for that token, with every weight loaded once for all rows. xn holds T * hc * n_embd floats.
// Returns false (launching nothing) when a row does not qualify, T is outside 2..kFusedGrMaxT, or QE_GR_FAST_MULTI=0.
bool gr_read_fast_multi(const strata::kernels::FusedGrArgs* a, int T, float* xn, void* stream);

}  // namespace qe::model
