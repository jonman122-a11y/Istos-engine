#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Accumulated on the synchronous CPU caller only. Times are microseconds.
// Barrier wait is a subset of elapsed time, never a sixth operator bucket.
struct istos_phases {
    int64_t nodes, head, qkv, routed, hc, other, barrier;
};
void istos_cpu_trace(struct istos_phases * sink);

#ifdef __cplusplus
}
#endif

#ifdef ISTOS_GGML_PHASE_IMPL
// This target is static MSVC, no OpenMP or asynchronous backend. Worker zero
// runs on the caller. No writes or pointer sharing across worker threads.
static __declspec(thread) struct istos_phases * istos_current;
void istos_cpu_trace(struct istos_phases * sink) { istos_current = sink; }

static void istos_cpu_record(struct istos_phases * p, const struct ggml_tensor * node, int64_t elapsed) {
    ++p->nodes;
    if (node->op == GGML_OP_MUL_MAT_ID) {
        p->routed += elapsed;
        return;
    }
    if (node->op == GGML_OP_DSV4_HC_PRE || node->op == GGML_OP_DSV4_HC_POST) {
        p->hc += elapsed;
        return;
    }
    if (node->op == GGML_OP_MUL_MAT && node->src[0]) {
        const char * w = node->src[0]->name;
        if (!strcmp(w, "output.weight") || !strcmp(node->name, "result_output")) {
            p->head += elapsed;
            return;
        }
        if (strstr(w, ".attn_qkv_gate.weight") || strstr(w, ".attn_qkv.weight") ||
            strstr(w, ".attn_gate.weight") || strstr(w, ".attn_q.weight") ||
            strstr(w, ".attn_k.weight") || strstr(w, ".attn_v.weight")) {
            p->qkv += elapsed;
            return;
        }
        if (strstr(w, ".hc_attn_") || strstr(w, ".hc_ffn_") || !strncmp(w, "output_hc_", 10)) {
            p->hc += elapsed;
            return;
        }
    }
    p->other += elapsed;
}
#endif
