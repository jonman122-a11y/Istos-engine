#include "greedy.hpp"
#include <bit>
#include <cmath>
#include <immintrin.h>
#include <limits>

namespace qe::cpu {
int greedy_avx2(const float* logits, int n) {
    if (!logits || n < 16) return greedy_scalar(logits, n);
    const auto exponent = _mm256_set1_epi32(0x7f800000);
    auto max0 = _mm256_set1_ps(std::numeric_limits<float>::lowest());
    auto max1 = max0;
    int i = 0;
    for (; i <= n - 16; i += 16) {
        const auto row0 = _mm256_loadu_ps(logits + i);
        const auto row1 = _mm256_loadu_ps(logits + i + 8);
        // Check exponent bits before using the logits in a float comparison.
        const auto exp0 = _mm256_and_si256(_mm256_castps_si256(row0), exponent);
        const auto exp1 = _mm256_and_si256(_mm256_castps_si256(row1), exponent);
        const auto bad = _mm256_or_si256(_mm256_cmpeq_epi32(exp0, exponent),
                                          _mm256_cmpeq_epi32(exp1, exponent));
        if (!_mm256_testz_si256(bad, bad)) return -1;
        max0 = _mm256_max_ps(max0, row0);
        max1 = _mm256_max_ps(max1, row1);
    }
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, _mm256_max_ps(max0, max1));
    float best = lanes[0];
    for (float value : lanes) {
        if (value > best) best = value;
    }
    for (; i < n; ++i) {
        const float value = logits[i];
        if (!std::isfinite(value)) return -1;
        if (value > best) best = value;
    }

    // Search left to right for the first occurrence, including signed-zero ties.
    const auto winner = _mm256_set1_ps(best);
    i = 0;
    for (; i <= n - 8; i += 8) {
        const auto row = _mm256_loadu_ps(logits + i);
        const auto mask = static_cast<unsigned>(_mm256_movemask_ps(_mm256_cmp_ps(row, winner, _CMP_EQ_OQ)));
        if (mask) return i + std::countr_zero(mask);
    }
    for (; i < n; ++i) {
        if (logits[i] == best) return i;
    }
    return -1;
}
} // namespace qe::cpu
