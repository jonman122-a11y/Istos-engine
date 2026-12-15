#include "experts/deepseek_router.hpp"

#include <algorithm>
#include <cmath>

namespace qe::deepseek {

bool route_text(const RouterRow& logits, const RouterRow& correction, Choices& selected) {
    struct Candidate { float selection, raw; int expert; };
    std::array<Candidate, experts> candidates;
    for (int i = 0; i < experts; ++i) {
        const float x = logits[i];
        if (!std::isfinite(x) || !std::isfinite(correction[i])) return false;
        const float raw = std::sqrt(std::max(x, 0.0f) + std::log1p(std::exp(-std::abs(x))));
        candidates[i] = {raw + correction[i], raw, i};
    }
    std::partial_sort(candidates.begin(), candidates.begin() + top_k, candidates.end(),
                      [](const Candidate& a, const Candidate& b) {
                          return a.selection == b.selection ? a.expert < b.expert : a.selection > b.selection;
                      });
    float total = 0.0f;
    for (int i = 0; i < top_k; ++i) total += candidates[i].raw;
    for (int i = 0; i < top_k; ++i) {
        const auto& c = candidates[i];
        selected[i] = {c.expert, (c.raw / (total + 1e-20f)) * 1.5f};
    }
    return true;
}

}  // namespace qe::deepseek
