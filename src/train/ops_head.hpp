// M7 head and losses: the trainer's objective (flash_compact_deep.fit_level_deep): answer cross-entropy on the
// training row's answer span, plus kl_weight x KL(base || model) on a preserve row's span, where base is the model's
// own log-softmax without the adapter. Logits are [n, vocab] float32 for the scored rows only.
#pragma once
#include <cstdint>
#include <string>

namespace qe::train {

// Cross-entropy, mean over n rows: loss = -mean_i (logits[i, t_i] - logsumexp(logits[i])).
// Backward written into dlogits: (softmax - onehot) * scale / n. targets: int32 [n] on the device.
// loss_out: one float on the device (written).
bool ce_fwd_bwd(const float* logits, const int32_t* targets, float* loss_out, float* dlogits, int n, int vocab,
                float scale, std::string& err);

// KL(base || model), mean over n rows: sum_j pb_j (lb_j - lq_j), lq = log_softmax(logits), lb = base log-probs.
// Backward: dlogits = (softmax(logits) - pb) * scale / n.
bool kl_fwd_bwd(const float* logits, const float* base_logprobs, float* loss_out, float* dlogits, int n, int vocab,
                float scale, std::string& err);

// log_softmax rows (for the base log-probs): out[i, :] = logits[i, :] - logsumexp(logits[i, :]).
bool log_softmax(const float* logits, float* out, int n, int vocab, std::string& err);

}  // namespace qe::train
