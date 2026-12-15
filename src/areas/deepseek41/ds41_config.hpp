// src/areas/deepseek41/ds41_config.hpp - DeepSeek-V4.1-Flash (GGUF architecture `deepseek41`): the model's
// hyperparameters as its file declares them, read and checked once at load.
//
// Istos's own code. The meaning of each value follows DeepSeek's reference inference/model.py (ModelArgs), the
// model maker's definition of the architecture; the GGUF key names are the file's.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace strata { class GgufFile; }

namespace qe::ds41 {

struct Config {
    // trunk
    int n_layers = 0;              // block_count (40): the backbone; DSpark draft layers are not in the trunk
    int dim = 0;                   // embedding_length (5120)
    int vocab = 0;                 // tokens in the vocabulary (129,280)
    int bos = -1, eos = -1;        // tokenizer.ggml.bos/eos_token_id (-1: not declared)
    int hc = 0;                    // hyper_connection.count: residual copies (4)
    int hc_sinkhorn_iters = 0;     // 20
    float hc_eps = 0;              // 1e-6
    float norm_eps = 0;            // attention.layer_norm_rms_epsilon (1e-20)
    // attention
    int n_heads = 0;               // 64 query heads
    int head_dim = 0;              // key_length = value_length (512): one shared KV latent per position
    int rope_dim = 0;              // rope.dimension_count (64): the rotated tail of each head
    int q_lora_rank = 0;           // 1280
    int o_groups = 0;              // attention.output_group_count (8)
    int o_lora_rank = 0;           // attention.output_lora_rank (1024)
    int window = 0;                // attention.sliding_window (128)
    float rope_theta = 0;          // 10000: sliding-window-only layers
    float compress_rope_theta = 0; // 160000: layers with compressed KV
    float rope_factor = 0;         // YaRN factor (16)
    int rope_original_ctx = 0;     // YaRN original context (65,536)
    float yarn_beta_fast = 0, yarn_beta_slow = 0;
    std::vector<int> compress_ratio;   // per layer, trunk only: 0 window only, r compressed r-to-1
    std::vector<int> kv_source_layers; // layers that compress their own KV (the rest read their source's)
    // indexer
    int idx_heads = 0;             // 32
    int idx_head_dim = 0;          // 128
    int idx_topk = 0;              // 512
    std::vector<int> idx_source_layers;
    int candidate_source_layer = -1;   // 20
    int candidate_topk_blocks = 0;     // 2048
    int candidate_block_size = 0;      // 8
    // MoE
    int n_experts = 0;             // 384
    int n_experts_used = 0;        // 6
    int n_shared = 0;              // 1
    int ff_exp = 0;                // 2304
    float route_scale = 0;         // expert_weights_scale (1.5)
    bool norm_topk = false;        // expert_weights_norm
    int gating_func = 0;           // expert_gating_func (4 = sqrt(softplus))
    std::vector<float> swiglu_limit;       // per layer, routed experts
    std::vector<float> swiglu_limit_shared;
    // engram (GGUF ple.*): n-gram hash rows added into the residual stream at a few layers
    std::vector<int> engram_layers;    // ple.layers ([1, 14])
    int engram_ngram = 0;              // ple.ngram_size (4): n-grams of 2..4 tokens
    int engram_heads = 0;              // ple.heads_per_ngram (8)
    int engram_head_dim = 0;           // embedding_length_per_layer_input (256)
    int64_t engram_vocab = 0;          // engram.vocab_size
    int engram_pad = 0;                // engram.pad_token_id
    int64_t engram_compressed_vocab = 0;
    std::vector<int64_t> engram_multipliers;   // ple.layer_multipliers
    std::vector<int64_t> engram_head_offsets;  // ple.head_offsets
    std::vector<int64_t> engram_head_vocab;    // ple.head_vocab_sizes
    std::vector<int32_t> engram_token_map;     // engram.token_map: token id -> compressed id

    int compress(int layer) const { return compress_ratio[(size_t) layer]; }
    bool is_kv_source(int layer) const;
    bool is_index_source(int layer) const;
    int engram_cols() const { return (engram_ngram - 1) * engram_heads; }   // table rows per token per layer (24)
};

/// Fills `c` from the metadata shard `f` and checks the shape this area supports.  Returns "" or the first problem.
std::string read_config(const strata::GgufFile& f, Config& c);

/// True when the metadata shard declares architecture deepseek41.
bool is_deepseek41(const strata::GgufFile& f);

}  // namespace qe::ds41
