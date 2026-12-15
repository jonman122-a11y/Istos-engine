// Strata's pinned placement rule (src/placement/ranked_residency.*), moved out of score_cmd.cpp (Nyx review 01,
// finding 4): synthetic exact fit, first oversize, 256-byte rounding, the logical prefixes, ranks and wrong shapes.
#include <vector>

#include "placement/ranked_residency.hpp"
#include "qe_test.hpp"

using qe::RankedPair;
using qe::placement::RankedInput;
using qe::placement::RankedOptions;
using qe::placement::RankedPlan;
using qe::placement::ranked_residency;

namespace {
// 2 layers x 4 experts; budgets are small byte counts (bytes / 2^30 GiB converts back exactly)
RankedInput base(std::vector<uint64_t> blob, std::vector<RankedPair> ranked, int64_t slots, uint64_t ram_bytes) {
    RankedInput in;
    in.n_layers = 2;
    in.n_expert = 4;
    in.blob = std::move(blob);
    in.ranked = std::move(ranked);
    in.cache_slots = slots;
    in.ram_budget_gib = (double) ram_bytes / 1073741824.0;
    return in;
}
bool on(const std::vector<uint8_t>& set, int layer, int expert) { return set[(size_t) layer * 4 + (size_t) expert] != 0; }
}  // namespace

TEST(placement_exact_fit_fills_the_cache) {
    const RankedPlan p = ranked_residency(base({100, 100}, {{0, 0}, {1, 0}, {0, 1}, {1, 1}}, 3, 0), {});
    CHECK(p.error.empty());
    CHECK(p.n_gpu == 3);   // 300 of 300 bytes
    CHECK(on(p.gpu, 0, 0) && on(p.gpu, 1, 0) && on(p.gpu, 0, 1) && !on(p.gpu, 1, 1));
    CHECK(p.n_ram == 0);
}

TEST(placement_the_first_expert_that_does_not_fit_ends_the_tier) {
    // cache 3 x 250 = 750: 250 + 250 + 100 = 600, then a 250 does not fit, so the later 100 is not taken either
    const RankedPlan p = ranked_residency(base({100, 250}, {{1, 0}, {1, 1}, {0, 0}, {1, 2}, {0, 1}}, 3, 350), {});
    CHECK(p.n_gpu == 3);
    CHECK(on(p.gpu, 1, 0) && on(p.gpu, 1, 1) && on(p.gpu, 0, 0));
    CHECK(!on(p.gpu, 1, 2) && !on(p.gpu, 0, 1));
    // RAM continues from there: 250 fits 350, then 100 makes 350
    CHECK(p.n_ram == 2);
    CHECK(on(p.ram, 1, 2) && on(p.ram, 0, 1));
}

TEST(placement_per_expert_bytes_round_up_to_256) {
    RankedInput in = base({1024, 1024}, {{0, 0}, {0, 1}, {0, 2}}, 2, 0);
    in.own = {{1000, 1000, 40, 40}, {}};   // layer 0 counted by its own sizes, layer 1 by blobs
    const RankedPlan p = ranked_residency(in, {});
    CHECK(p.error.empty());
    CHECK(p.n_gpu == 2);   // 1024 + 1024 fill 2048; the 40 rounds to 256 and does not fit (unrounded, all three would)
}

TEST(placement_logical_prefixes_use_whole_blobs_and_exclude_vram) {
    // cache 2 x 512 = 1024 and RAM 1024; layer 0's experts are 256 bytes each by their own size, 512 as blobs
    RankedInput in = base({512, 512}, {{0, 0}, {0, 1}, {1, 0}, {1, 1}, {0, 2}}, 2, 1024);
    in.own = {{256, 256, 256, 256}, {}};
    RankedOptions opt;
    opt.logical_gpu = opt.logical_ram = true;
    const RankedPlan p = ranked_residency(in, opt);
    // physical: 256 + 256 + 512 = 1024 in VRAM, then 512 + 512 in RAM
    CHECK(p.n_gpu == 3 && on(p.gpu, 0, 0) && on(p.gpu, 0, 1) && on(p.gpu, 1, 0));
    CHECK(p.n_ram == 2 && on(p.ram, 1, 1) && on(p.ram, 0, 2));
    // logical: whole blobs, 512 + 512 in VRAM; RAM skips those and takes the next 1024
    CHECK(p.logical_gpu.size() == 8 && p.logical_ram.size() == 8);
    CHECK(on(p.logical_gpu, 0, 0) && on(p.logical_gpu, 0, 1) && !on(p.logical_gpu, 1, 0));
    CHECK(on(p.logical_ram, 1, 0) && on(p.logical_ram, 1, 1) && !on(p.logical_ram, 0, 2));
    CHECK(!on(p.logical_ram, 0, 0));
}

TEST(placement_ranks_and_options_off) {
    const std::vector<RankedPair> ranked = {{1, 3}, {0, 0}};
    RankedOptions opt;
    opt.rank = true;
    const RankedPlan p = ranked_residency(base({100, 100}, ranked, 1, 0), opt);
    CHECK(p.rank.size() == 8);
    CHECK(p.rank[1 * 4 + 3] == 0 && p.rank[0] == 1);
    CHECK(p.rank[1] == 2);   // unranked: ranked.size()
    const RankedPlan q = ranked_residency(base({100, 100}, ranked, 1, 0), {});
    CHECK(q.rank.empty() && q.logical_gpu.empty() && q.logical_ram.empty());
}

TEST(placement_wrong_shapes_are_errors) {
    CHECK(!ranked_residency(base({100}, {{0, 0}}, 1, 0), {}).error.empty());             // one blob for two layers
    RankedInput own_count = base({100, 100}, {{0, 0}}, 1, 0);
    own_count.own = {{1, 2, 3}, {}};                                                      // 3 sizes for 4 experts
    CHECK(!ranked_residency(own_count, {}).error.empty());
    CHECK(!ranked_residency(base({100, 100}, {{2, 0}}, 1, 0), {}).error.empty());       // layer outside the model
    CHECK(!ranked_residency(base({100, 100}, {{0, 4}}, 1, 0), {}).error.empty());       // expert outside the model
    RankedInput none = base({}, {}, 1, 0);
    none.n_layers = 0;
    CHECK(!ranked_residency(none, {}).error.empty());
}

TEST(placement_slot_unit_sets_the_cache_bytes_whatever_the_largest_blob) {
    // Layer 1's slots are 2.5 times layer 0's, as a mixed pack's int8-row layer is beside served ones. Four slots of
    // the largest blob were 1,000 bytes. Four slots of the served unit (100) are 400.
    RankedInput in = base({100, 250}, {{0, 0}, {1, 0}, {0, 1}, {1, 1}, {0, 2}}, 4, 0);
    const RankedPlan largest = ranked_residency(in, {});   // slot_unit 0: the largest blob, as before
    CHECK(largest.n_gpu == 5);                             // 100 + 250 + 100 + 250 + 100 = 800 of 1,000
    in.slot_unit = 100;
    RankedOptions opt;
    opt.logical_gpu = true;
    const RankedPlan p = ranked_residency(in, opt);
    CHECK(p.error.empty());
    CHECK(p.n_gpu == 2);   // 100 + 250 = 350 of 400; the next 100 would make 450
    CHECK(on(p.gpu, 0, 0) && on(p.gpu, 1, 0) && !on(p.gpu, 0, 1));
    CHECK(on(p.logical_gpu, 0, 0) && on(p.logical_gpu, 1, 0) && !on(p.logical_gpu, 0, 1));   // the same budget
    in.slot_unit = 250;    // a unit equal to the largest blob: the old plan
    CHECK(ranked_residency(in, {}).n_gpu == 5);
}
