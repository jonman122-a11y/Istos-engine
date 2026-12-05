// M7 attention group: forward and backward of the full-attention layer's core (dense causal attention, 24 query heads
// over 2 KV heads of 256 channels), between the projections (attn_q, attn_k, attn_v, attn_output stay outside).
// Reference: flash_deeper_layer.Layer.attention. float32 throughout.
//
//   q = rope(rms(q_in, q_norm)), k = rope(rms(k_in, k_norm))   rms over 256 (eps 1e-6); partial NEOX RoPE on channels
//                                                              0..63 (pairs i, i+32), angle in double, cos/sin to float
//   k, v = int8-KV rounding of k, v (forward only, identity in backward)
//   S = q k^T / 16, causal; P = softmax(S); o = P v; y = o * sigmoid(gate)       q head h reads KV head h / 12
// Layouts (row-major, contiguous): q, gate [T,24,256]; k, v [T,2,256]; q_norm, k_norm [256]; y [T,6144].
// Norm gains are frozen (no gain gradient). Backward writes dq, dgate [T,24,256] and dk, dv [T,2,256].
#pragma once
#include <string>

#include "train/common.hpp"

namespace qe::train {

// Everything forward saves for backward plus backward's scratch. Memory: 4 * (2 T * 6144 * 2 + 4 T * 512 + 64 T
// + 2 * 24 T^2 + 2 T * 6144 ...) = about 8 T^2 * 24 bytes + 100 KB * T (T = 2048: about 0.9 GB).
struct AttnWs {
    int T = 0;
    DevBuf qn, k, v, p, o, cs, kpre;      // kpre: k after norm+rope, before the int8 rounding [T,2,256] (v before rounding is the input v)
                                    // saved: normed+roped q [T,24,256]; rounded k, v [T,2,256]; probs [24,T,T];
                                    // pre-gate output [T,6144]; cos/sin [T,64] (cos 0..31, sin 32..63)
    DevBuf dp, dO, dqn, dkn;        // backward scratch: dP/dS [24,T,T], dO [T,6144], dq [T,6144], dk [T,512] (pre-norm)
    bool alloc(int tokens, std::string& err);
};

// Forward for positions p0 .. p0 + T - 1; fills ws. y [T,6144].
bool attention_fwd(Blas& b, AttnWs& ws, const float* q, const float* gate, const float* k, const float* v,
                   const float* q_norm, const float* k_norm, int T, long long p0, float* y, std::string& err);
// Backward; needs the same inputs (q, gate, k raw, as given to forward) and the ws of the forward just run.
bool attention_bwd(Blas& b, AttnWs& ws, const float* q, const float* gate, const float* k, const float* q_norm,
                   const float* k_norm, const float* dy, float* dq, float* dgate, float* dk, float* dv,
                   std::string& err);

}  // namespace qe::train
