#include "greedy.hpp"
#include <cmath>

namespace qe::cpu {
int greedy_scalar(const float* logits, int n) {
    if (!logits || n <= 0) return -1;
    int best = 0;
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(logits[i])) return -1;
        if (logits[i] > logits[best]) best = i;
    }
    return best;
}
} // namespace qe::cpu
