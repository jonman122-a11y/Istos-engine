// src/model/route_choice.hpp - which router launch a layer takes, decided in one place (Nyx review 01, finding 3:
// the one-token step and the window path each chose between Qwen4's fused top-k plan, the fallback top-k and
// Flash-Next's top-10 on their own). Pure, constexpr and unit-tested (tests/unit/test_route_choice.cpp).
//
// Only the choice lives here. The launches, their buffers, stream order, graph capture and the plan's consumption
// (Impl::route and queue_hits in layer_replay.cpp) stay together, as the review advised until verified on the GPU.
#pragma once
#include <cstdint>

namespace qe::model {

enum class RouteKernel {
    Top10Multi,   // native_router_top10_multi: Flash-Next's own kernel (512 experts, top 10)
    TopK,         // native_router_topk: the general top-k (Qwen4-35B-A3B: 256 experts, top 8)
};

struct RouteChoice {
    bool try_plan = false;                     // first try native_router_topk_plan: the top-k and the device's expert
                                               // plan in one launch (it may decline; then `kernel` runs)
    RouteKernel kernel = RouteKernel::TopK;    // the launch when there is no plan
};

/// `n_expert` and `n_expert_used` are the model's routing shape. `fast_layer`: every expert of the layer is planned on
/// the device (the one-token step's t1_fast, the window's resident fast path), so the fused plan is worth trying.
/// Flash-Next's shape keeps its top-10 kernel and never plans in the router; any other shape takes the general top-k.
constexpr RouteChoice route_choice(int64_t n_expert, int64_t n_expert_used, bool fast_layer) {
    if (n_expert == 512 && n_expert_used == 10) return RouteChoice{false, RouteKernel::Top10Multi};
    return RouteChoice{fast_layer, RouteKernel::TopK};
}

/// The key a router-made plan is consumed under (queue_hits): one layer and one window size. Windows stay below 16
/// rows, so keys of different (layer, T) never meet.
constexpr int plan_key_of(int layer, int T) { return layer * 16 + T; }

}  // namespace qe::model
