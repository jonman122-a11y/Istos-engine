// SCORE rows in Strata's format (ENGINE_PROTOCOL_SPEC.md 4.1). The arithmetic is Strata's format_score_row
// (include/strata/program/train_serve.hpp, speed-v2; MIT, Copyright (c) 2026 Niko1221 and the Strata contributors),
// operation for operation, because the printed digits are part of the M1 gate:
//   logprob = row[target] - (max + log(sum_v exp(row[v] - max))) in double, summed over v ascending;
//   rank    = 1 + the number of tokens with a strictly larger logit;
//   top     = the k most likely tokens, descending, ties to the smaller id.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace qe::hooks {

inline std::string format_score_row(const float* row, int64_t n_vocab, int64_t index, int32_t target, int topk,
                                    const std::vector<int32_t>& cands) {
    int64_t top = 0;
    for (int64_t v = 1; v < n_vocab; ++v)
        if (row[v] > row[top]) top = v;
    const double maxv = row[top];
    double sum = 0.0;
    for (int64_t v = 0; v < n_vocab; ++v) sum += std::exp((double) row[v] - maxv);
    const double lse = maxv + std::log(sum);
    const bool tin = target >= 0 && (int64_t) target < n_vocab;
    int64_t rank = 1;
    if (tin)
        for (int64_t v = 0; v < n_vocab; ++v) rank += row[v] > row[target] ? 1 : 0;
    char buf[96];
    std::string s;
    std::snprintf(buf, sizeof buf, "SC %lld %d %.9f %lld", (long long) index, (int) target,
                  tin ? (double) row[target] - lse : (double) NAN, tin ? (long long) rank : -1LL);
    s += buf;
    if (topk > 0) {
        const int k = (int) std::min<int64_t>(topk, n_vocab);
        std::vector<int32_t> order((size_t) n_vocab);
        for (int64_t v = 0; v < n_vocab; ++v) order[(size_t) v] = (int32_t) v;
        std::partial_sort(order.begin(), order.begin() + k, order.end(), [&](int32_t a, int32_t b) {
            return row[a] > row[b] || (row[a] == row[b] && a < b);
        });
        s += " top=";
        for (int j = 0; j < k; ++j) {
            std::snprintf(buf, sizeof buf, "%s%d:%.9f", j ? "," : "", (int) order[(size_t) j],
                          (double) row[order[(size_t) j]] - lse);
            s += buf;
        }
    }
    if (!cands.empty()) {
        s += " cand=";
        for (size_t j = 0; j < cands.size(); ++j) {
            const int32_t c = cands[j];
            const bool in = c >= 0 && (int64_t) c < n_vocab;
            std::snprintf(buf, sizeof buf, "%s%d:%.9f", j ? "," : "", (int) c, in ? (double) row[c] - lse : (double) NAN);
            s += buf;
        }
    }
    return s;
}

}  // namespace qe::hooks
