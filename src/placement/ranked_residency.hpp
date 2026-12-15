// src/placement/ranked_residency.hpp - Strata's pinned expert placement, as a pure function: the ranked profile's
// prefix that fits the VRAM expert cache, then the following prefix that fits the RAM budget, and what serve also
// asks for (the default rule's "logical" prefixes for QE_SKIP_LOGICAL, and each pair's rank for QE_TRELLIS_LRU's
// startup ages). Profile loading and byte accounting stay with the caller (engine/strata_residency.cpp); device
// allocation stays with the replay.
//
// Moved out of score_cmd.cpp's strata_residency (Nyx review 01, finding 4) without a behavior change: the same
// prefix rule (the first expert that does not fit ends a tier, even if later ones would fit), the same budgets and
// the same 256-byte rounding of per-expert bytes. New: inputs of the wrong shape are an error, not out-of-bounds
// writes. Unit-tested in tests/unit/test_ranked_residency.cpp.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "experts/traffic_profile.hpp"

namespace qe::placement {

struct RankedInput {
    int32_t n_layers = 0, n_expert = 0;
    std::vector<RankedPair> ranked;            // the profile's order, hottest first
    std::vector<uint64_t> blob;                // [layer]: one expert's blob bytes, the cache's slot unit
    std::vector<std::vector<uint32_t>> own;    // [layer]: each expert's own bytes (QE_SLOT_BY_SIZE, trellis layers),
                                               // or empty: that layer counts whole blobs. Empty outer: none.
    int64_t cache_slots = 0;                   // --expert-cache: slots of slot_unit bytes
    uint64_t slot_unit = 0;                    // one slot's bytes: the largest served blob, whatever trellis layers are
                                               // attached (engine/strata_residency.cpp); 0: the largest of blob
    double ram_budget_gib = 0.0;               // --resident-budget-gib
};

// What each caller asks for, explicitly: standalone score wants the physical sets only; serve also wants the
// logical prefixes and the ranks.
struct RankedOptions {
    bool logical_gpu = false;   // the default rule's VRAM prefix, in whole blobs
    bool logical_ram = false;   // the default rule's RAM prefix after that VRAM prefix (needs logical_gpu)
    bool rank = false;          // each (layer, expert)'s place in the ranking; unranked pairs get ranked.size()
};

struct RankedPlan {
    std::string error;                          // non-empty: the input's shape is wrong; nothing else is set
    std::vector<uint8_t> gpu, ram;              // [layer * n_expert + expert]
    int64_t n_gpu = 0, n_ram = 0;
    std::vector<uint8_t> logical_gpu, logical_ram;   // only when asked for
    std::vector<int32_t> rank;                  // only when asked for
};

RankedPlan ranked_residency(const RankedInput& in, const RankedOptions& opt);

}  // namespace qe::placement
