#include "placement/static_plan.hpp"

#include <algorithm>
#include <numeric>

namespace qe {

double StaticPlan::transfer_seconds_per_token(const Bandwidth& bw) const {
    double t = 0;
    if (bw.pcie_bytes_per_s > 0) t += pcie_bytes_per_token / bw.pcie_bytes_per_s;
    if (bw.file_bytes_per_s > 0) t += file_bytes_per_token / bw.file_bytes_per_s;
    return t;
}

StaticPlan plan_static(const TrafficProfile& profile, const std::vector<int64_t>& expert_bytes,
                       const TierBudget& budget) {
    const int32_t L = profile.n_layers, E = profile.n_expert;
    StaticPlan plan;
    plan.tier.assign(static_cast<size_t>(L) * E, Tier::File);
    if (static_cast<int32_t>(expert_bytes.size()) != L) return plan;

    std::vector<int64_t> order(static_cast<size_t>(L) * E);
    std::iota(order.begin(), order.end(), 0);
    auto density = [&](int64_t i) {
        const int64_t b = expert_bytes[static_cast<size_t>(i / E)];
        return b > 0 ? profile.rate[static_cast<size_t>(i)] / static_cast<double>(b) : 0.0;
    };
    // Stable order: equal densities keep (layer, expert) order so plans are reproducible.
    std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) { return density(a) > density(b); });

    double total_rate = 0;
    for (double r : profile.rate) total_rate += r;
    for (int64_t i : order) {
        const int64_t b = expert_bytes[static_cast<size_t>(i / E)];
        const double r = profile.rate[static_cast<size_t>(i)];
        Tier t = Tier::File;
        if (plan.vram_used + b <= budget.vram_bytes) {
            t = Tier::Vram;
            plan.vram_used += b;
            plan.vram_hit += r;
        } else if (plan.ram_used + b <= budget.ram_bytes) {
            t = Tier::Ram;
            plan.ram_used += b;
            plan.ram_hit += r;
            plan.pcie_bytes_per_token += r * static_cast<double>(b);
        } else {
            plan.file_hit += r;
            plan.file_bytes_per_token += r * static_cast<double>(b);
            plan.pcie_bytes_per_token += r * static_cast<double>(b);  // file reads still cross PCIe to the GPU
        }
        plan.tier[static_cast<size_t>(i)] = t;
    }
    if (total_rate > 0) {
        plan.vram_hit /= total_rate;
        plan.ram_hit /= total_rate;
        plan.file_hit /= total_rate;
    }
    return plan;
}

}  // namespace qe
