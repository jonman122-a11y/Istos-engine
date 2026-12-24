// Load-time alternatives for partial residency. No route, kernel or sampling decisions here.
#pragma once
#include "placement/ranked_residency.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace qe::placement {
enum class Policy { Ranked, Hot, Whole, Hybrid };

struct CostProfile {
    // A visit rate per position, cost per missed MiB, and incremental benefit of device planning
    // per complete layer/position. No inference of frequencies from the STRP rank table.
    std::vector<double> rate, miss_us_mib, fast_us;
    std::vector<uint8_t> pinned; // optional, layers the caller requires in full
};
struct Inventory {
    uint64_t bytes = 0, chunks = 0;
    int layers = 0;
    double benefit = 0;
};

inline uint64_t slot_bytes(const RankedInput& in, size_t i) {
    const auto l = i / in.n_expert;
    const uint64_t raw = !in.own.empty() && !in.own[l].empty()
        ? in.own[l][i % in.n_expert] : in.blob[l];
    return (raw + 255) & ~uint64_t(255);
}

// Model the loader's layer-major carving, including the unused end of each chunk.
inline Inventory inventory(const RankedInput& in, const std::vector<uint8_t>& gpu) {
    Inventory out;
    uint64_t left = 0;
    for (int l = 0; l < in.n_layers; ++l) {
        bool complete = true;
        for (int e = 0; e < in.n_expert; ++e) {
            const size_t i = size_t(l)*in.n_expert + e;
            if (!gpu[i]) { complete = false; continue; }
            const auto b = slot_bytes(in, i);
            if (left < b) { ++out.chunks; left = std::max<uint64_t>(512ull << 20, b); }
            left -= b;
            out.bytes += b;
        }
        if (complete) ++out.layers;
    }
    return out;
}

inline bool neutral_order(const RankedInput& in) {
    if (in.ranked.size() != size_t(in.n_layers)*in.n_expert) return false;
    for (size_t i = 0; i < in.ranked.size(); ++i)
        if (size_t(in.ranked[i].layer) != i % in.n_layers ||
            size_t(in.ranked[i].expert) != i / in.n_layers) return false;
    return true;
}

inline bool fits_capacity(const RankedInput& in, uint64_t& bytes) {
    if (in.cache_slots < 0 || in.blob.empty()) return false;
    const uint64_t unit = in.slot_unit ? in.slot_unit : *std::max_element(in.blob.begin(), in.blob.end());
    if (!unit || uint64_t(in.cache_slots) > std::numeric_limits<uint64_t>::max()/unit) return false;
    bytes = uint64_t(in.cache_slots)*unit;
    return true;
}

// Call after ranked_residency has validated the geometry and built the baseline. Keep all
// baseline fields intact on bypass/error. Return true only when a partial policy was installed.
inline bool plan_partial(const RankedInput& in, const CostProfile& cost, Policy policy,
                         RankedPlan& base, std::string& err) {
    const size_t L = size_t(in.n_layers), E = size_t(in.n_expert), n = L*E;
    if (!base.error.empty() || base.gpu.size() != n || base.ram.size() != n || !L || !E) {
        err = "hybrid: invalid ranked plan";
        return false;
    }
    if (policy == Policy::Ranked || size_t(base.n_gpu) == n) return false;
    uint64_t budget = 0;
    if (!fits_capacity(in, budget) || !std::isfinite(in.ram_budget_gib) ||
        in.ram_budget_gib < 0 || in.ram_budget_gib >= 17179869184. ||
        cost.rate.size() != n || cost.fast_us.size() != L || cost.miss_us_mib.size() != L ||
        (!cost.pinned.empty() && cost.pinned.size() != L)) {
        err = "hybrid: invalid capacity or profile shape";
        return false;
    }
    auto valid = [](double x) { return x >= 0 && x <= 1e9 && std::isfinite(x); };
    std::vector<size_t> hot(n), layers(L);
    std::iota(hot.begin(), hot.end(), 0);
    std::iota(layers.begin(), layers.end(), 0);
    std::vector<uint64_t> slot(n), size(L, 0);
    std::vector<double> gain(n), density(n), total = cost.fast_us;
    for (size_t i : hot) {
        const auto l = i/E;
        const auto b = slot[i] = slot_bytes(in, i);
        if (!b || b > (512ull << 20) || !valid(cost.rate[i]) || cost.rate[i] > 1 ||
            !valid(cost.fast_us[l]) || !valid(cost.miss_us_mib[l])) {
            err = "hybrid: invalid size or cost";
            return false;
        }
        const auto payload = !in.own.empty() && !in.own[l].empty() ? in.own[l][i%E] : in.blob[l];
        gain[i] = cost.rate[i]*cost.miss_us_mib[l]*double(payload)/(1u << 20);
        density[i] = gain[i]/double(b);
        total[l] += gain[i];
        size[l] += b;
    }
    std::sort(hot.begin(), hot.end(), [&](size_t a, size_t b) {
        if (density[a] != density[b]) return density[a] > density[b];
        if (cost.rate[a] != cost.rate[b]) return cost.rate[a] > cost.rate[b];
        // Equal or unobserved rates share spare places across the partial layers.
        if (a%E != b%E) return a%E < b%E;
        return a < b;
    });
    std::sort(layers.begin(), layers.end(), [&](size_t a, size_t b) {
        const double x = total[a]/double(size[a]), y = total[b]/double(size[b]);
        return x != y ? x > y : a < b;
    });
    std::vector<uint8_t> lock(L, 0);
    uint64_t left = budget;
    for (size_t l : layers) {
        if (!cost.pinned.empty() && cost.pinned[l]) {
            if (size[l] > left) { err = "hybrid: required layers exceed budget"; return false; }
        } else continue;
        lock[l] = 1;
        left -= size[l];
    }
    if (policy == Policy::Whole)
        for (size_t l : layers) if (!lock[l] && size[l] <= left) {
            lock[l] = 1;
            left -= size[l];
        }
    const auto cap = inventory(in, base.gpu).chunks;
    // Complete selected layers and refill from the global order. Hold a fixed byte cap.
    // Evaluate the whole new plan, charging displaced hot experts and lost completion bonuses.
    auto fill = [&](size_t extra, std::vector<uint8_t>& gpu) {
        auto room = left;
        if (extra < L) room -= size[extra];
        for (size_t l = 0; l < L; ++l)
            std::fill_n(gpu.begin()+l*E, E, uint8_t(lock[l] || l == extra));
        for (size_t i : hot)
            if (!gpu[i] && slot[i] <= room) { gpu[i] = 1; room -= slot[i]; }
        auto s = inventory(in, gpu);
        // Never buy a fast layer with an additional physical allocator chunk.
        if (s.chunks > cap) {
            for (auto p = hot.rbegin(); p != hot.rend() && s.chunks > cap; ++p) {
                const size_t i = *p;
                if (!gpu[i] || lock[i/E] || i/E == extra) continue;
                gpu[i] = 0;
                s = inventory(in, gpu);
            }
            if (s.chunks > cap) { s.benefit = -1; return s; }
        }
        for (size_t l = 0; l < L; ++l) {
            size_t taken = 0;
            for (size_t i = l*E; i < (l+1)*E; ++i)
                if (gpu[i]) { s.benefit += gain[i]; ++taken; }
            if (taken == E) s.benefit += cost.fast_us[l];
        }
        return s;
    };
    std::vector<uint8_t> best(n), trial(n);
    auto current = fill(L, best);
    if (current.benefit < 0) { err = "hybrid: chunk capacity exceeded"; return false; }
    if (policy == Policy::Hybrid) {
        while (true) {
            size_t pick = L;
            auto top = current;
            for (size_t l : layers) {
                if (lock[l] || size[l] > left) continue;
                const auto s = fill(l, trial);
                const double eps = 1e-10 * std::max(1., top.benefit);
                if (s.benefit > top.benefit + eps ||
                    (std::abs(s.benefit-top.benefit) <= eps && s.layers > top.layers)) {
                    top = s;
                    pick = l;
                    best.swap(trial);
                }
            }
            if (pick == L) break;
            lock[pick] = 1;
            left -= size[pick];
            current = top;
        }
    }
    // RAM is a disjoint whole-blob store. Preserve the host budget and the original logical sets.
    uint64_t ram = uint64_t(in.ram_budget_gib * 1073741824.);
    base.gpu.swap(best);
    base.n_gpu = std::count(base.gpu.begin(), base.gpu.end(), uint8_t(1));
    base.ram.assign(n, 0);
    base.n_ram = 0;
    for (size_t i : hot) {
        const auto bytes = in.blob[i/E];
        if (!base.gpu[i] && bytes <= ram) {
            base.ram[i] = 1;
            ++base.n_ram;
            ram -= bytes;
        }
    }
    return true;
}
} // namespace qe::placement
