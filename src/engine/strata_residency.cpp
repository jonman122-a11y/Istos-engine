// src/engine/strata_residency.cpp - see strata_residency.hpp. Moved from score_cmd.cpp (the profile check, the byte
// accounting and QE_SLOT_BY_SIZE unchanged); the placement loops are now placement::ranked_residency.
#include "engine/strata_residency.hpp"

#include <algorithm>
#include <cstdlib>

#include "experts/traffic_profile.hpp"
#include "model/flash_next.hpp"

namespace qe {

bool strata_residency(const model::FlashNextModel& model, const std::string& profile, int64_t cache_slots,
                      double ram_budget_gib, const placement::RankedOptions& opt, placement::RankedPlan& plan,
                      std::string& err) {
    const auto& g = model.geometry();
    placement::RankedInput in;
    if (!read_strp_ranking(profile, in.n_layers, in.n_expert, in.ranked, err)) return false;
    if (in.n_layers != g.n_layers || in.n_expert != g.n_expert) { err = "the expert profile is for another model"; return false; }
    // QE_SLOT_BY_SIZE=1: the VRAM tier too, each expert at its own bytes rounded to the cache's 256-byte carving
    // (layer_replay.cpp carves its slot at that size).
    // The byte budget is --expert-cache slots of the largest SERVED blob, the GGUF's, whatever trellis layers are
    // attached. It used to be the largest blob of any layer, so it moved with the attached layers' slot sizes:
    // - up for a mixed pack's int8-row or 4-bit layers (an int8 expert is about 2.6 times an IQ3_XXS one), with no
    //   VRAM added;
    // - down when smaller 3-bit slots replaced the layers holding the largest served blobs.
    // A served pack keeps its budget. With a pack attached, the budget is now the served model's.
    static const bool slot_size = [] { const char* v = std::getenv("QE_SLOT_BY_SIZE"); return v != nullptr && std::atoi(v) != 0; }();
    in.blob.resize((size_t) g.n_layers);
    in.own.resize((size_t) g.n_layers);   // trellis layers only, with QE_SLOT_BY_SIZE: each expert's own bytes
    for (int l = 0; l < g.n_layers; ++l) {
        model::LayerTensors lt;
        if (!model.layer(l, lt, err)) return false;
        in.blob[(size_t) l] = lt.experts.blob_bytes();
        in.slot_unit = std::max<uint64_t>(in.slot_unit, lt.experts.served_bytes ? lt.experts.served_bytes : lt.experts.blob_bytes());
        if (slot_size && lt.trellis != nullptr) {
            in.own[(size_t) l].resize((size_t) g.n_expert);
            for (int64_t e = 0; e < g.n_expert; ++e) in.own[(size_t) l][(size_t) e] = (uint32_t) model::expert_bytes(lt, (int) e);
        }
    }
    in.cache_slots = cache_slots;
    in.ram_budget_gib = ram_budget_gib;
    plan = placement::ranked_residency(in, opt);
    if (!plan.error.empty()) { err = plan.error; return false; }
    return true;
}

}  // namespace qe
