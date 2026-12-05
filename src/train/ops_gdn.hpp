// M7 gated-delta-rule (linear attention) mixer core: forward and backward over a whole sequence, float32.
// Math: scripts/team_testing/flash_compact_layers.py RecurrentLayer.attention (`run`), zero conv history and zero
// state at position 0. The projections (attn_qkv, attn_gate, ssm_beta, ssm_alpha, ssm_out) stay outside.
// Sizes are the model's: 48 value heads, 16 key heads (head h uses key head h % 16), head dim 128, qkv width 10240.
//
// gdn_gates:  beta = sigmoid(b_lin), decay = exp(softplus(alpha + dt_bias) * a)   (all [T, 48]; dt_bias, a: [48]).
// gdn_core:   raw [T, 10240] (qkv projection), z [T, 48*128] (gate projection), beta, decay [T, 48],
//             conv_w: 40960 floats, the model's ssm_conv1d reshaped (10240, 4) row-major: w[c * 4 + j], j = 3 the current
//             position, j = 0 three positions back (the trainer's `const(...,(10240,4)).T` row j of ck is w[:, j]),
//             gnorm [128]. Output [T, 6144] (the value of `core`, to be fed to the ssm_out projection).
//             Backward writes d raw [T, 10240], d z [T, 6144], d beta, d decay [T, 48]; conv_w and gnorm are frozen.
// The backward reverse-scans with a state checkpoint every kGdnChunk positions (written by the forward) and recomputes
// each chunk's states into a scratch buffer; it needs the workspace the forward filled (same T, same inputs).
#pragma once
#include <cstddef>
#include <string>

#include "train/common.hpp"

namespace qe::train {

constexpr int kGdnHeads = 48, kGdnKeyHeads = 16, kGdnDim = 128, kGdnQkv = 10240, kGdnChunk = 64;

struct GdnWs {
    int T = 0;
    DevBuf cv, qn, kn, rq, rk, c, e;       // forward activations kept for the backward
    DevBuf ckpt, dump, dS;                  // state checkpoints, per-chunk state history, carried state gradient
    DevBuf dc, dq, dk, dcv;                 // backward scratch
    // Allocate for T positions (no-op when already large enough for this T). Bytes: gdn_ws_bytes(T).
    bool alloc(int T, std::string& err);
};
size_t gdn_ws_bytes(int T);

bool gdn_gates_fwd(const float* b_lin, const float* alpha, const float* dt_bias, const float* a, float* beta,
                   float* decay, int T, std::string& err);
// Recomputes beta/decay from the inputs; writes d b_lin and d alpha.
bool gdn_gates_bwd(const float* b_lin, const float* alpha, const float* dt_bias, const float* a, const float* dbeta,
                   const float* ddecay, float* db_lin, float* dalpha, int T, std::string& err);

bool gdn_core_fwd(GdnWs& ws, const float* raw, const float* z, const float* beta, const float* decay,
                  const float* conv_w, const float* gnorm, float* out, int T, std::string& err);
bool gdn_core_bwd(GdnWs& ws, const float* raw, const float* z, const float* beta, const float* decay,
                  const float* conv_w, const float* gnorm, const float* dout, float* draw, float* dz, float* dbeta,
                  float* ddecay, int T, std::string& err);

}  // namespace qe::train
