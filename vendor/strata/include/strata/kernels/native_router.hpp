// Vendored from Strata (MIT licence), speed-v2 tree 78c1fda0, path include/strata/kernels/native_router.hpp.
// Copyright (c) 2026 Niko1221 and the Strata contributors. Full notice: vendor/strata/LICENSE.
// Istos additions are marked "Istos".
#pragma once
#include <cstdint>
#include <string>

namespace strata::kernels {
// Configure before session capture. Existing graphs retain their selected kernels.
// This experiment is off by default and does not modify the legacy router.
void native_router_set_enabled(bool enabled);
bool native_router_enabled();

// Pinned CUDA topk-moe contract for ONE token, 512 experts, top 10, softmax,
// no selection bias, lower normalization clamp 2^-14, and scale 1.
// Reads 512 finite F32 logits; writes 10 I32 IDs and 10 F32 weights. Equal
// computed probabilities select the lower expert index. All spans must be
// four-byte aligned and outputs disjoint from each other and the input.
// Requires a nonnull ordered CUDA stream. No allocation or synchronization.
void native_router_top10(const float* logits, int32_t* ids, float* weights, void* stream);
/// n_tok rows at once (logits [n,512], ids/weights [n,10]); each row exactly as the single call.
void native_router_top10_multi(const float* logits, int32_t* ids, float* weights, int n_tok, void* stream);
/// The same contract for a model family's (experts, top-k): 512 / 10 (Flash-Next: the two calls above, unchanged) and
/// 256 / 8 (Qwen3.6-35B-A3B).  logits [n_tok, n_expert], ids / weights [n_tok, k].  CUDA / HIP.
bool native_router_topk_supported(int n_expert, int k);
void native_router_topk(const float* logits, int32_t* ids, float* weights, int n_expert, int k, int n_tok, void* stream);
// Istos: Qwen4 (256 experts, top 8) - the top-k above and then, in the same block, the device's cache-hit expert plan
// (bitwise Istos's plan_cache_hits). QE_ROUTE_PLAN=0: false, nothing launched. n_tok 1..8.
// Istos: read once at the first call, the same outputs bit for bit either way: the plan by one warp for n_tok <= 4
// (QE_ROUTER_GROUP=0: off) and the top-k by the guarded compact key (QE_ROUTER_SELECT=native: the shuffle loop, =wide:
// two maxima; sm_80+); QE_ROUTER_SHADOW=1 runs the native kernel again and compares every output.
// Istos: with `tell` the same launch reports to the host, for a step that is queued whole (qe::model::StepGates): each token's
// experts in one 8-byte store (a byte each, by rank), which needs no fence because the host waits for a word that is not 0; and
// where the table lacks an expert of a token, that token's input (n_embd floats) and behind the last of them, in *here, a bit for
// every expert it lacks (token * 8 + rank). Only with the default plan and top-k; else false, nothing launched.
struct RouterTell {
    const float* x;             // [n_tok][n_embd] the experts' inputs, 16-byte aligned
    int n_embd;
    unsigned long long* ids;    // [n_tok], these three in page-locked mapped memory, by the card's addresses
    float* x_host;              // [n_tok][n_embd]
    unsigned long long* here;
};
bool native_router_topk_plan(const float* logits, int32_t* ids, float* weights, int n_tok, const unsigned long long* tab,
                             unsigned long long* grp_ptr, int32_t* grp_start, int32_t* ent_dst, int32_t* ent_tok, int32_t* n_groups,
                             void* stream, const RouterTell* tell = nullptr);
/// Istos: QE_ROUTER_SHADOW=1: one line with the comparison counts so far when there were calls since the last line,
/// else empty. Synchronizes the device: call it between generations.
std::string native_router_shadow_line();
/// STRATA_ROUTE_RESIDENT: swap non-resident tail-rank experts for resident ones within `margin` logits (see the .cu).
/// `stats` is nullptr or 4 device uint64 counters: tail entries seen, swaps, non-resident before, non-resident after.
void native_route_resident(const float* logits, int32_t* ids, float* weights, const int32_t* res_layer, int n_tok, float margin,
                           int rank_lo, int rank_hi, unsigned long long* stats, void* stream);
}
