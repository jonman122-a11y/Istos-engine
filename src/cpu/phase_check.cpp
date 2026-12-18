// Small real GGML graphs exercise the linked CPU dispatch, with no model files.
#include "cpu_backend.hpp"
#include "phase_trace.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <cstring>
#include <memory>

namespace qe::cpu {
namespace {
bool run_graph(int threads, int rows, istos_phases& totals) {
    const ggml_init_params cfg{8 * 1024 * 1024, nullptr, false};
    std::unique_ptr<ggml_context, decltype(&ggml_free)> arena(ggml_init(cfg), ggml_free);
    auto* ctx = arena.get();
    if (!ctx) return false;
    auto* graph = ggml_new_graph_custom(ctx, 128, false);
    constexpr int dim = 128;
    auto tensor = [&](const char* name, int width, int height, int planes) {
        auto* t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, width, height, planes);
        std::fill_n(static_cast<float*>(t->data), ggml_nelements(t), 0.125f);
        return ggml_set_name(t, name);
    };
    auto* x = tensor("input", dim, rows, 1);
    std::vector<ggml_tensor*> outputs;
    for (const char* name : {"output.weight", "blk.1.attn_qkv_gate.weight", "blk.2.attn_v.weight",
                             "blk.3.hc_attn_down_inject.weight", "output_hc_up.weight", "blk.4.ffn_down.weight"}) {
        outputs.push_back(ggml_mul_mat(ctx, tensor(name, dim, dim, 1), x));
    }
    auto* ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, rows);
    for (int i = 0; i < rows; ++i) static_cast<int32_t*>(ids->data)[i] = i % 2;
    outputs.push_back(ggml_mul_mat_id(ctx, tensor("experts", dim, dim, 2),
                                      ggml_reshape_3d(ctx, x, dim, 1, rows), ids));
    for (auto* y : outputs) ggml_build_forward_expand(graph, y);
    const auto before = totals.nodes;
    for (bool enabled : {false, true, false}) {
        for (auto* y : outputs) std::memset(y->data, 0, ggml_nbytes(y));
        istos_cpu_trace(enabled ? &totals : nullptr);
        const auto status = ggml_graph_compute_with_ctx(ctx, graph, threads);
        istos_cpu_trace(nullptr);
        if (status != GGML_STATUS_SUCCESS) return false;
        for (auto* y : outputs) {
            const auto* ptr = static_cast<const float*>(y->data);
            for (int64_t i = 0; i < ggml_nelements(y); ++i) if (ptr[i] != 2.0f) return false;
        }
    }
    return totals.nodes - before == static_cast<int64_t>(outputs.size());
}
} // namespace

bool phase_check() {
    ggml_time_init();
    istos_phases totals{};
    for (int threads : {3, 4}) {
        for (int rows : {1, 16, 32, 34}) if (!run_graph(threads, rows, totals)) return false;
    }
    const auto sum = totals.head + totals.qkv + totals.routed + totals.hc + totals.other;
    return totals.head > 0 && totals.qkv > 0 && totals.routed > 0 && totals.hc > 0 &&
           totals.other > 0 && totals.barrier > 0 && totals.barrier <= sum;
}
} // namespace qe::cpu
