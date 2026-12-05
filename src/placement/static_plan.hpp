// Static expert placement across VRAM, RAM and the file tier (design section 4, policy step 1).
//
// Objective: minimise the expected bytes per token that must cross PCIe (RAM -> VRAM) and come from the file tier,
// weighted by their measured bandwidths. With a linear cost and items of known size this is a fractional-knapsack
// order: place experts by expected routings per byte, hottest first, VRAM before RAM. Dynamic caching, prefetch
// and the CPU-or-GPU choice for misses refine this at run time; the static plan is the starting state and the
// baseline every refinement is measured against.
#pragma once
#include <cstdint>
#include <vector>

#include "experts/traffic_profile.hpp"

namespace qe {

enum class Tier : uint8_t { Vram = 0, Ram = 1, File = 2 };

struct TierBudget {
    int64_t vram_bytes = 0;  // VRAM available for routed experts after dense weights, KV and workspaces
    int64_t ram_bytes = 0;   // RAM residency budget for routed experts (above the RAM floor)
};

struct Bandwidth {
    double pcie_bytes_per_s = 0;  // measured host-to-device
    double file_bytes_per_s = 0;  // measured file-tier read at the pack's read sizes
};

struct StaticPlan {
    std::vector<Tier> tier;     // [layer][expert]
    double vram_hit = 0;        // fraction of routings served from VRAM
    double ram_hit = 0;         // from RAM (needs a PCIe transfer or a CPU computation)
    double file_hit = 0;        // from the file tier
    double pcie_bytes_per_token = 0;
    double file_bytes_per_token = 0;
    int64_t vram_used = 0, ram_used = 0;
    // Lower bound on transfer time per token with no overlap and no CPU computation: the planner's figure of merit.
    double transfer_seconds_per_token(const Bandwidth& bw) const;
};

// expert_bytes: per-layer bytes of one routed expert (gate + up + down), from the pack's formats.
StaticPlan plan_static(const TrafficProfile& profile, const std::vector<int64_t>& expert_bytes, const TierBudget& budget);

}  // namespace qe
