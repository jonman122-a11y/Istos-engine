// The router launch choice (src/model/route_choice.hpp; Nyx review 01, finding 3): one decision for the one-token step
// and the window path, the same as the two copies in layer_replay.cpp made under QE_MODEL_QWEN4_35B.
#include "model/route_choice.hpp"
#include "qe_test.hpp"
#include "strata/core/geometry.hpp"

using qe::model::RouteChoice;
using qe::model::RouteKernel;
using qe::model::plan_key_of;
using qe::model::route_choice;

TEST(route_flash_next_keeps_its_top10_and_never_plans) {
    const auto& g = strata::core::kFlashNextGeometry;
    for (const bool fast : {false, true}) {
        const RouteChoice c = route_choice(g.n_expert, g.n_expert_used, fast);
        CHECK(c.kernel == RouteKernel::Top10Multi);
        CHECK(!c.try_plan);
    }
}

TEST(route_qwen4_plans_on_fast_layers_and_falls_back_to_topk) {
    const auto& g = strata::core::kQwen4_35BGeometry;
    const RouteChoice fast = route_choice(g.n_expert, g.n_expert_used, true);
    CHECK(fast.try_plan && fast.kernel == RouteKernel::TopK);       // the fused plan first; top-k if it declines
    const RouteChoice mixed = route_choice(g.n_expert, g.n_expert_used, false);
    CHECK(!mixed.try_plan && mixed.kernel == RouteKernel::TopK);    // a layer with experts off the GPU: top-k alone
}

TEST(route_the_compiled_area_matches_the_old_preprocessor_branch) {
    const auto& g = strata::core::kCompiledGeometry;
    const RouteChoice c = route_choice(g.n_expert, g.n_expert_used, true);
#if defined(QE_MODEL_QWEN4_35B)
    CHECK(c.kernel == RouteKernel::TopK && c.try_plan);
#else
    CHECK(c.kernel == RouteKernel::Top10Multi && !c.try_plan);
#endif
}

TEST(route_plan_keys_are_distinct_for_every_layer_and_window) {
    // layers of either model, windows of 1..15 rows: no two (layer, T) share a key
    for (int l = 0; l < 64; ++l)
        for (int t = 1; t < 16; ++t) {
            CHECK(plan_key_of(l, t) == l * 16 + t);   // the value queue_hits compared before
            for (int t2 = 1; t2 < 16; ++t2)
                if (t2 != t) CHECK(plan_key_of(l, t) != plan_key_of(l, t2));
            CHECK(plan_key_of(l, t) != plan_key_of(l + 1, t));
        }
    CHECK(plan_key_of(0, 1) != -1);   // the initial plan_key never matches
}
