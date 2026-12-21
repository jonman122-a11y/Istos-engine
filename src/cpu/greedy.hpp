#pragma once

namespace qe::cpu {
int greedy_scalar(const float* logits, int n);
// The caller must have verified CPU and OS AVX2 support.
int greedy_avx2(const float* logits, int n);
bool check_greedy();
} // namespace qe::cpu
