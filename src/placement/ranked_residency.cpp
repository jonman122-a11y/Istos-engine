// src/placement/ranked_residency.cpp - see ranked_residency.hpp. The loops are score_cmd.cpp's strata_residency's,
// unchanged in order and arithmetic.
#include "placement/ranked_residency.hpp"

#include <algorithm>

namespace qe::placement {

RankedPlan ranked_residency(const RankedInput& in, const RankedOptions& opt) {
    RankedPlan p;
    const int32_t pl = in.n_layers, pe = in.n_expert;
    if (pl <= 0 || pe <= 0) { p.error = "placement: no layers or no experts"; return p; }
    if (in.blob.size() != (size_t) pl) { p.error = "placement: one blob size per layer is needed"; return p; }
    if (!in.own.empty() && in.own.size() != (size_t) pl) { p.error = "placement: per-expert sizes for every layer or none"; return p; }
    for (const auto& o : in.own)
        if (!o.empty() && o.size() != (size_t) pe) { p.error = "placement: a layer's per-expert sizes have the wrong count"; return p; }
    for (const auto& rp : in.ranked)
        if (rp.layer < 0 || rp.layer >= pl || rp.expert < 0 || rp.expert >= pe) {
            p.error = "placement: a ranked pair is outside the model";
            return p;
        }
    const size_t n = (size_t) pl * (size_t) pe;
    const auto idx = [pe](const RankedPair& rp) { return (size_t) rp.layer * (size_t) pe + (size_t) rp.expert; };
    if (opt.rank) {
        p.rank.assign(n, (int32_t) in.ranked.size());
        for (size_t r = 0; r < in.ranked.size(); ++r) p.rank[idx(in.ranked[r])] = (int32_t) r;
    }
    uint64_t max_blob = 0;
    for (const uint64_t b : in.blob) max_blob = std::max(max_blob, b);
    p.gpu.assign(n, 0);
    p.ram.assign(n, 0);
    const uint64_t cache_bytes = (uint64_t) in.cache_slots * (in.slot_unit ? in.slot_unit : max_blob);
    if (opt.logical_gpu) {   // the default rule's VRAM prefix (whole blobs), for QE_SKIP_LOGICAL
        p.logical_gpu.assign(n, 0);
        uint64_t u = 0;
        for (const auto& rp : in.ranked) {
            const uint64_t b = in.blob[(size_t) rp.layer];
            if (u + b > cache_bytes) break;
            u += b;
            p.logical_gpu[idx(rp)] = 1;
        }
    }
    const uint64_t ram_bytes = (uint64_t) (in.ram_budget_gib * 1073741824.0);
    uint64_t used = 0;
    size_t i = 0;
    for (; i < in.ranked.size(); ++i) {   // VRAM: the prefix that fits, each expert at its slot bytes
        const RankedPair& rp = in.ranked[i];
        const bool own = !in.own.empty() && !in.own[(size_t) rp.layer].empty();
        const uint64_t b = own ? (((uint64_t) in.own[(size_t) rp.layer][(size_t) rp.expert] + 255) & ~(uint64_t) 255)
                               : in.blob[(size_t) rp.layer];
        if (used + b > cache_bytes) break;
        used += b;
        p.gpu[idx(rp)] = 1;
        ++p.n_gpu;
    }
    if (opt.logical_gpu && opt.logical_ram) {   // the default rule's RAM prefix after its VRAM prefix
        p.logical_ram.assign(n, 0);
        uint64_t u = 0;
        for (const auto& rp : in.ranked) {
            if (p.logical_gpu[idx(rp)]) continue;
            const uint64_t b = in.blob[(size_t) rp.layer];
            if (u + b > ram_bytes) break;
            u += b;
            p.logical_ram[idx(rp)] = 1;
        }
    }
    used = 0;
    for (; i < in.ranked.size(); ++i) {   // RAM: the next prefix that fits, in whole blobs
        const uint64_t b = in.blob[(size_t) in.ranked[i].layer];
        if (used + b > ram_bytes) break;
        used += b;
        p.ram[idx(in.ranked[i])] = 1;
        ++p.n_ram;
    }
    return p;
}

}  // namespace qe::placement
