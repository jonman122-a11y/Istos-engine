// src/experts/ds41_route_bias.hpp - DeepSeek-V4.1-Flash decode routing with a cache preference (Ares review 55).
//
// Istos's own code. The exact router picks the `top` experts with the largest selection score (gate value + learned
// correction; ties to the lower ID). Two departures, for decode steps only (a prompt routes exactly):
// - Bonus (QE_DS41_ROUTE_BIAS=b, default 0.28 since 2026-12-06, the owner's decision after the review 55 grid;
//   QE_DS41_ROUTE_BIAS=0 is the exact router): every expert already resident in VRAM when the layer decides gets +b
//   on its selection score.
// - One swap (QE_DS41_ROUTE_SWAP_MARGIN=m): after selection, if the last pick (rank `top`) is not resident and the
//   best resident expert outside the picks trails it by at most m, that expert replaces it. At most one per row.
// Mixture weights always come from the chosen experts' own gate values (normalized over the picks as usual), never
// from a bonus. Residency is what earlier, committed steps left in VRAM: the caller passes it as it stands before
// this layer's fetch. A default-constructed RouteBias is the exact router, bit for bit; from_env() applies the
// shipped default bonus when the variable is unset.
// Blocks (QE_DS41_ROUTE_BLOCK=1, default off; drafter plan D1): decode calls of several rows (draft verification)
// route with the same bonus instead of exactly, every row seeing the residency as it stood before the call's fetch,
// plus QE_DS41_ROUTE_BLOCK_BONUS=c (default 0.28 when blocks are on) for each expert an earlier row of the same call
// already picked: it is loaded for the call anyway. Rows route in order, so a row's picks depend on the rows before
// it in its block, never on those after.
#pragma once

#include <cstdint>
#include <vector>

namespace qe::ds41 {

struct RouteBias {
    float bonus = 0.f;        // QE_DS41_ROUTE_BIAS
    float swap_margin = 0.f;  // QE_DS41_ROUTE_SWAP_MARGIN
    bool block = false;       // QE_DS41_ROUTE_BLOCK: multi-row decode calls also prefer (off: they route exactly)
    float block_bonus = 0.f;  // QE_DS41_ROUTE_BLOCK_BONUS: for experts picked by an earlier row of the same call
    bool active() const { return bonus > 0.f || swap_margin > 0.f; }
    static constexpr float kDefaultBonus = 0.28f;   // QE_DS41_ROUTE_BIAS when unset (owner decision 2026-12-06)
    static RouteBias from_env();
};

struct RouteRowResult {
    bool changed = false;     // the picks differ (as a set) from the exact router's
    bool swapped = false;     // the one-swap rule replaced the last pick
};

/// Picks `top` of `E` experts for one row: `gate` = the gate values (weights come from these), `correction` = the
/// learned selection bias (may be null), `resident` = 1 for experts in VRAM now (may be null: none). Writes the picks
/// in rank order to ids[0..top). `picked` (may be null) = 1 for experts an earlier row of the same block chose; they
/// get rb.block_bonus on top. With a default RouteBias this is the exact router.
RouteRowResult route_row(const float* gate, const float* correction, int E, int top, const RouteBias& rb,
                         const uint8_t* resident, int* ids, const uint8_t* picked = nullptr);

}  // namespace qe::ds41
