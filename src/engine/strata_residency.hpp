// src/engine/strata_residency.hpp - Strata's pinned expert placement from its own arguments, for both callers
// (Nyx review 01, finding 4: it lived inside score_cmd.cpp and serve redeclared it by hand).
//
// This file owns profile loading and byte accounting; the placement rule itself is placement::ranked_residency
// (src/placement, pure and unit-tested). The two callers ask for different things, explicitly through RankedOptions:
// standalone score wants the physical VRAM and RAM sets only; serve also wants the logical prefixes (QE_SKIP_LOGICAL)
// and the ranks (QE_TRELLIS_LRU's startup ages). That difference is kept as it was.
#pragma once
#include <cstdint>
#include <string>

#include "placement/ranked_residency.hpp"

namespace qe {
namespace model { class FlashNextModel; }

/// Reads the STRP profile, checks it matches the model, accounts each layer's blob bytes (and, with
/// QE_SLOT_BY_SIZE=1, each trellis expert's own bytes) and returns the plan. False with `err` on a bad profile or
/// model.
bool strata_residency(const model::FlashNextModel& model, const std::string& profile, int64_t cache_slots,
                      double ram_budget_gib, const placement::RankedOptions& opt, placement::RankedPlan& plan,
                      std::string& err);

}  // namespace qe
