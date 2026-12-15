// src/areas/deepseek41/ds41_weights.hpp - DeepSeek-V4.1-Flash: the model's tensors across its GGUF shards, found by
// name, checked against the configuration, and sorted into the tiers they will live in.
//
//   dense   attention, norms, hyper-connection mixes, router, shared expert, engram projections: every token
//           uses all of it, so it goes on the GPU whole
//   experts the routed experts (gate/up/down per layer): too large for VRAM or RAM, so they are cached
//   embed   the token embedding (one row per token: read on the host)
//   head    the output projection and norm (GPU)
//   engram  the n-gram hash table (24 rows per token per engram layer: read from the SSD)
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "areas/deepseek41/ds41_config.hpp"

namespace strata { class GgufModel; class GgufFile; struct TensorInfo; }

namespace qe::ds41 {

enum class Tier { Dense, Experts, Embed, Head, Engram };
const char* tier_name(Tier t);

struct TensorRef {
    std::string name;
    const strata::TensorInfo* info = nullptr;
    size_t shard = 0;
    uint64_t bytes = 0;
    Tier tier = Tier::Dense;
    int layer = -1;   // -1: not a block tensor
    bool present() const { return info != nullptr; }
};

/// One block's tensors. Optional ones (by layer role) are empty TensorRefs.
struct LayerWeights {
    TensorRef attn_norm, q_a, q_a_norm, q_b, kv, kv_norm, o_a, o_b, sinks;
    TensorRef comp_kv, comp_gate, comp_norm;                  // KV source layers (gate: ratio > 1)
    TensorRef idx_k, idx_k_norm, idx_q_b, idx_proj;           // indexer: k on KV sources, q/proj on index sources
    TensorRef hc_attn_fn, hc_attn_base, hc_attn_scale, hc_ffn_fn, hc_ffn_base, hc_ffn_scale;
    TensorRef ffn_norm, gate_inp, gate_bias, gate_bias_vl;
    TensorRef up_exps, gate_exps, down_exps;
    TensorRef up_sh, gate_sh, down_sh;
    TensorRef engram_kv, engram_gate;                          // engram layers
};

struct Weights {
    std::unique_ptr<strata::GgufModel> model;
    /// QE_DS41_EXPERT_OVERRIDE side files: shard indices model->size() .. are these (file() resolves both).
    std::vector<std::unique_ptr<strata::GgufFile>> side;
    const strata::GgufFile& file(size_t shard) const;
    size_t files() const;
    Config cfg;
    std::vector<LayerWeights> layers;
    TensorRef token_embd, output, output_norm, engram_table;
    std::vector<const TensorRef*> all;   // every tensor found, in a stable order
    uint64_t tier_bytes(Tier t) const;
    ~Weights();
};

/// Opens every shard of the model `any_shard` belongs to, reads the configuration and finds and checks every
/// tensor. Returns nullptr and sets `err` on any problem (missing tensor, wrong shape, unexpected tensor).
std::unique_ptr<Weights> open_weights(const std::string& any_shard, std::string& err);

/// Bytes of one routed expert (gate + up + down) of layer `layer`, as stored.
uint64_t expert_bytes(const Weights& w, int layer);

}  // namespace qe::ds41
