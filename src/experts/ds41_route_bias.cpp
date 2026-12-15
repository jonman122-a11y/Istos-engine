// src/experts/ds41_route_bias.cpp - see ds41_route_bias.hpp.
#include "experts/ds41_route_bias.hpp"

#include <algorithm>
#include <cstdlib>
#include <numeric>

namespace qe::ds41 {

RouteBias RouteBias::from_env() {
    auto f = [](const char* k, float def) { const char* e = std::getenv(k); return e && *e ? (float) std::atof(e) : def; };
    RouteBias r;
    r.bonus = std::max(0.f, f("QE_DS41_ROUTE_BIAS", kDefaultBonus));
    r.swap_margin = std::max(0.f, f("QE_DS41_ROUTE_SWAP_MARGIN", 0.f));
    const char* b = std::getenv("QE_DS41_ROUTE_BLOCK");
    r.block = b && *b == '1';
    r.block_bonus = r.block ? std::max(0.f, f("QE_DS41_ROUTE_BLOCK_BONUS", 0.28f)) : 0.f;
    return r;
}

namespace {

// The `top` best by score (ties to the lower ID), in rank order.
void pick(const std::vector<float>& score, int top, int* ids) {
    std::vector<int> order(score.size());
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + top, order.end(), [&](int a, int b) {
        return score[(size_t) a] > score[(size_t) b] || (score[(size_t) a] == score[(size_t) b] && a < b);
    });
    std::copy(order.begin(), order.begin() + top, ids);
}

}  // namespace

RouteRowResult route_row(const float* gate, const float* correction, int E, int top, const RouteBias& rb,
                         const uint8_t* resident, int* ids, const uint8_t* picked) {
    RouteRowResult res;
    top = std::min(top, E);
    std::vector<float> score((size_t) E);
    for (int e = 0; e < E; ++e) score[(size_t) e] = gate[e] + (correction ? correction[e] : 0.f);
    if (!rb.active() || !resident) {
        pick(score, top, ids);
        return res;
    }
    std::vector<int> exact((size_t) top);
    pick(score, top, exact.data());
    if (rb.bonus > 0.f)
        for (int e = 0; e < E; ++e) if (resident[e]) score[(size_t) e] += rb.bonus;
    if (picked && rb.block_bonus > 0.f)
        for (int e = 0; e < E; ++e) if (picked[e]) score[(size_t) e] += rb.block_bonus;
    pick(score, top, ids);
    if (rb.swap_margin > 0.f && top > 0 && !resident[ids[top - 1]]) {
        int best = -1;
        for (int e = 0; e < E; ++e) {
            if (!resident[e] || std::find(ids, ids + top, e) != ids + top) continue;
            if (best < 0 || score[(size_t) e] > score[(size_t) best]) best = e;   // ascending scan: ties keep the lower ID
        }
        if (best >= 0 && score[(size_t) ids[top - 1]] - score[(size_t) best] <= rb.swap_margin) {
            ids[top - 1] = best;
            res.swapped = true;
        }
    }
    std::vector<int> a(ids, ids + top), b = exact;
    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());
    res.changed = a != b;
    return res;
}

}  // namespace qe::ds41
