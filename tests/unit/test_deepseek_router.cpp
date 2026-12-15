#include "experts/deepseek_router.hpp"
#include "qe_test.hpp"
#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>

namespace ds = qe::deepseek;

TEST(deepseek_text_router_matches_ggml_reference) {
    // Build the unfused reference graph independently of the Istos CPU selector.
    // Delta 0.95.1 tools/v41/engine/ds41_dense.cpp, learned text bias, no cache bonus.
    ggml_cpu_init();
    std::unique_ptr<ggml_context, decltype(&ggml_free)> owner(
        ggml_init({4 * 1024 * 1024, nullptr, false}), ggml_free);
    auto* ctx = owner.get();
    CHECK(ctx != nullptr);
    if (!ctx) return;
    auto* input = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ds::experts);
    auto* bias = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ds::experts);
    auto* raw = ggml_sqrt(ctx, ggml_softplus(ctx, input));
    auto* ids = ggml_argsort_top_k(ctx, ggml_add(ctx, raw, bias), ds::top_k);
    auto* chosen = ggml_reshape_1d(ctx,
        ggml_get_rows(ctx, ggml_reshape_2d(ctx, raw, 1, ds::experts), ids), ds::top_k);
    auto* denominator = ggml_scale_bias(ctx, ggml_sum_rows(ctx, chosen), 1.0f, 1e-20f);
    auto* weights = ggml_scale(ctx, ggml_div(ctx, chosen, denominator), 1.5f);
    auto* graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, weights);

    float max_abs = 0.0f;
    for (int token = 0; token < 24; ++token) {
        ds::RouterRow logits, correction;
        for (int i = 0; i < ds::experts; ++i) {
            // Permuted distinct inputs; a strongly positive bias repeatedly pulls a
            // low-logit expert into the winner set, without lending it weight.
            logits[i] = static_cast<float>((i * 73 + token * 47) % 383 - 190) / 17.0f;
            correction[i] = static_cast<float>((i * 29 + token * 71) % 379 - 189) / 91.0f;
        }
        const int promoted = (token * 83 + 17) % ds::experts;
        logits[promoted] = token == 23 ? -15.0f : -5.0f;
        correction[promoted] = 15.0f;
        std::copy(logits.begin(), logits.end(), ggml_get_data_f32(input));
        std::copy(correction.begin(), correction.end(), ggml_get_data_f32(bias));
        const auto status = ggml_graph_compute_with_ctx(ctx, graph, 1);
        CHECK(status == GGML_STATUS_SUCCESS);
        if (status != GGML_STATUS_SUCCESS) return;
        ds::Choices out;
        CHECK(ds::route_text(logits, correction, out));
        CHECK(out[0].expert == promoted && out[0].weight < 0.015f);
        for (int j = 0; j < ds::top_k; ++j) {
            CHECK(out[j].expert == static_cast<const int32_t*>(ggml_get_data(ids))[j]);
            const float delta = std::abs(out[j].weight - ggml_get_data_f32(weights)[j]);
            // ggml CPU uses log(1 + exp(x)) in float32, which loses precision at -15.
            // Istos uses log1p, as in the training reference. Keep that distinction visible.
            CHECK(delta <= (token == 23 ? 6e-6f : 2e-6f));
            max_abs = std::max(max_abs, delta);
        }
    }
    std::printf("  24 synthetic rows x 6 choices; max absolute weight difference %.9g\n", max_abs);
}

TEST(deepseek_text_router_ties_extremes_and_invalid_input) {
    ds::RouterRow logits{}, correction{};
    ds::Choices out;
    CHECK(ds::route_text(logits, correction, out));
    for (int j = 0; j < ds::top_k; ++j) {
        CHECK(out[j].expert == j);
        CHECK_NEAR(out[j].weight, 0.25f, 1e-6f);
    }
    // ggml's log(1 + exp(-30)) rounds to zero in fp32; the original
    // softplus preserves equal nonzero scores and their normalized weights.
    logits.fill(-30.0f);
    CHECK(ds::route_text(logits, correction, out));
    for (const auto& pick : out) CHECK_NEAR(pick.weight, 0.25f, 1e-6f);
    logits.fill(-1000.0f);
    CHECK(ds::route_text(logits, correction, out));
    for (const auto& pick : out) CHECK(pick.weight == 0.0f);
    logits[137] = 1000.0f;
    CHECK(ds::route_text(logits, correction, out));
    CHECK(out[0].expert == 137 && out[0].weight == 1.5f);

    correction.back() = std::numeric_limits<float>::infinity();
    CHECK(!ds::route_text(logits, correction, out));
    correction.fill(0.0f);
    logits.back() = std::numeric_limits<float>::quiet_NaN();
    CHECK(!ds::route_text(logits, correction, out));
}
