// src/areas/deepseek41/ds41_config.cpp - see ds41_config.hpp.
#include "areas/deepseek41/ds41_config.hpp"

#include <algorithm>
#include <map>

#include "areas/deepseek41/ds41_meta.hpp"
#include "strata/artifact/gguf_reader.hpp"

namespace qe::ds41 {
namespace {

const char* kArch = "deepseek41";

struct Reader {
    const strata::GgufFile& f;
    std::string err;

    const strata::MetaValue* need(const char* key) {
        const std::string k = std::string(kArch) + "." + key;
        const strata::MetaValue* v = f.get(k);
        if (!v && err.empty()) err = "missing metadata key " + k;
        return v;
    }
    template <class T> void num(const char* key, T& out) {
        if (const auto* v = need(key)) {
            if (!v->is_num()) { if (err.empty()) err = std::string(kArch) + "." + key + " is not a number"; return; }
            out = (T) v->num();
        }
    }
    void boolean(const char* key, bool& out) {
        if (const auto* v = need(key)) out = v->u != 0;
    }
    template <class T> void arr(const char* key, std::vector<T>& out) {
        if (const auto* v = need(key)) {
            if (v->type != strata::MetaType::ARRAY) {
                if (err.empty()) err = std::string(kArch) + "." + key + " is not an array";
                return;
            }
            out.clear();
            for (const auto& it : v->items) {
                // signed integer arrays are stored sign-extended in `u`
                if (it.type == strata::MetaType::F32 || it.type == strata::MetaType::F64) out.push_back((T) it.f);
                else if (it.type == strata::MetaType::I32 || it.type == strata::MetaType::I64 ||
                         it.type == strata::MetaType::I8 || it.type == strata::MetaType::I16)
                    out.push_back((T) (int64_t) it.u);
                else out.push_back((T) it.u);
            }
        }
    }
};

bool contains(const std::vector<int>& v, int x) { return std::find(v.begin(), v.end(), x) != v.end(); }

}  // namespace

bool Config::is_kv_source(int layer) const { return contains(kv_source_layers, layer); }
bool Config::is_index_source(int layer) const { return contains(idx_source_layers, layer); }

bool is_deepseek41(const strata::GgufFile& f) {
    const strata::MetaValue* a = f.get("general.architecture");
    return a && a->s == kArch;
}

std::string read_config(const strata::GgufFile& f, Config& c) {
    if (!is_deepseek41(f)) return "general.architecture is not deepseek41";
    Reader r{f, {}};
    r.num("block_count", c.n_layers);
    r.num("embedding_length", c.dim);
    r.num("hyper_connection.count", c.hc);
    r.num("hyper_connection.sinkhorn_iterations", c.hc_sinkhorn_iters);
    r.num("hyper_connection.epsilon", c.hc_eps);
    r.num("attention.layer_norm_rms_epsilon", c.norm_eps);
    r.num("attention.head_count", c.n_heads);
    int kv_heads = 0, key_len = 0, value_len = 0;
    r.num("attention.head_count_kv", kv_heads);
    r.num("attention.key_length", key_len);
    r.num("attention.value_length", value_len);
    c.head_dim = key_len;
    r.num("rope.dimension_count", c.rope_dim);
    r.num("attention.q_lora_rank", c.q_lora_rank);
    r.num("attention.output_group_count", c.o_groups);
    r.num("attention.output_lora_rank", c.o_lora_rank);
    r.num("attention.sliding_window", c.window);
    r.num("rope.freq_base", c.rope_theta);
    r.num("attention.compress_rope_freq_base", c.compress_rope_theta);
    r.num("rope.scaling.factor", c.rope_factor);
    r.num("rope.scaling.original_context_length", c.rope_original_ctx);
    r.num("rope.scaling.yarn_beta_fast", c.yarn_beta_fast);
    r.num("rope.scaling.yarn_beta_slow", c.yarn_beta_slow);
    r.arr("attention.compress_ratios", c.compress_ratio);
    r.arr("attention.kv_source_layers", c.kv_source_layers);
    r.num("attention.indexer.head_count", c.idx_heads);
    r.num("attention.indexer.key_length", c.idx_head_dim);
    r.num("attention.indexer.top_k", c.idx_topk);
    r.arr("attention.indexer.source_layers", c.idx_source_layers);
    r.num("attention.indexer.candidate_source_layer", c.candidate_source_layer);
    r.num("attention.indexer.candidate_top_k_blocks", c.candidate_topk_blocks);
    r.num("attention.indexer.candidate_block_size", c.candidate_block_size);
    r.num("expert_count", c.n_experts);
    r.num("expert_used_count", c.n_experts_used);
    r.num("expert_shared_count", c.n_shared);
    r.num("expert_feed_forward_length", c.ff_exp);
    r.num("expert_weights_scale", c.route_scale);
    r.boolean("expert_weights_norm", c.norm_topk);
    r.num("expert_gating_func", c.gating_func);
    r.arr("swiglu_clamp_exp", c.swiglu_limit);
    r.arr("swiglu_clamp_shexp", c.swiglu_limit_shared);
    r.arr("ple.layers", c.engram_layers);
    r.num("ple.ngram_size", c.engram_ngram);
    r.num("ple.heads_per_ngram", c.engram_heads);
    r.num("embedding_length_per_layer_input", c.engram_head_dim);
    r.num("engram.vocab_size", c.engram_vocab);
    r.num("engram.pad_token_id", c.engram_pad);
    r.num("engram.compressed_vocab_size", c.engram_compressed_vocab);
    r.arr("ple.layer_multipliers", c.engram_multipliers);
    r.arr("ple.head_offsets", c.engram_head_offsets);
    r.arr("ple.head_vocab_sizes", c.engram_head_vocab);
    if (const auto* t = f.get("tokenizer.ggml.tokens")) c.vocab = (int) t->count;
    if (const auto* t = f.get("tokenizer.ggml.bos_token_id"); t && t->is_num()) c.bos = (int) t->num();
    if (const auto* t = f.get("tokenizer.ggml.eos_token_id"); t && t->is_num()) c.eos = (int) t->num();
    if (!r.err.empty()) return r.err;
    {   // the vendored reader keeps a sample of each array; the token map is needed whole
        std::map<std::string, FullArray> full;
        const std::string key = std::string(kArch) + ".engram.token_map";
        if (std::string e = read_full_arrays(f.path(), {key}, full); !e.empty()) return e;
        const auto it = full.find(key);
        if (it == full.end()) return "missing metadata key " + key;
        c.engram_token_map.clear();
        for (int64_t v : it->second.ints) c.engram_token_map.push_back((int32_t) v);
    }

    // The shape this area's code is written for. Values that only size buffers may differ; these may not.
    auto bad = [](const char* what, long long got, long long want) {
        return std::string("deepseek41.") + what + " = " + std::to_string(got) + " (this area supports " +
               std::to_string(want) + ")";
    };
    if (kv_heads != 1) return bad("attention.head_count_kv", kv_heads, 1);
    if (value_len != key_len) return bad("attention.value_length", value_len, key_len);
    if (c.hc != 4) return bad("hyper_connection.count", c.hc, 4);
    if (c.n_shared != 1) return bad("expert_shared_count", c.n_shared, 1);
    if (c.gating_func != 4) return bad("expert_gating_func (4 = sqrt(softplus))", c.gating_func, 4);
    if (c.n_heads % c.o_groups != 0) return "deepseek41: head_count is not a multiple of output_group_count";
    if ((int) c.compress_ratio.size() < c.n_layers) return "deepseek41.attention.compress_ratios is shorter than block_count";
    if ((int) c.swiglu_limit.size() < c.n_layers) return "deepseek41.swiglu_clamp_exp is shorter than block_count";
    if ((int) c.swiglu_limit_shared.size() < c.n_layers) return "deepseek41.swiglu_clamp_shexp is shorter than block_count";
    c.compress_ratio.resize((size_t) c.n_layers);   // the tail entries describe the DSpark draft layers
    for (int l = 0; l < c.n_layers; ++l) {
        const int r2 = c.compress(l);
        if (r2 < 0 || r2 > 2) return bad("attention.compress_ratios entry", r2, 2);
    }
    // every layer that reads compressed KV needs a source at or before it with the same ratio
    for (int l = 0; l < c.n_layers; ++l) {
        if (!c.compress(l)) continue;
        bool found = false;
        for (int s : c.kv_source_layers)
            if (s <= l && c.compress(s) == c.compress(l)) found = true;
        if (!found) return "deepseek41: layer " + std::to_string(l) + " has compressed KV but no source layer before it";
        found = false;
        for (int s : c.idx_source_layers)
            if (s <= l && c.compress(s) == c.compress(l)) found = true;
        if (!found) return "deepseek41: layer " + std::to_string(l) + " has compressed KV but no indexer source before it";
    }
    const size_t n_engram = c.engram_layers.size();
    const size_t cols = (size_t) c.engram_cols();
    if (c.engram_multipliers.size() != n_engram * (size_t) c.engram_ngram)
        return "deepseek41.ple.layer_multipliers: expected one per (engram layer, look-back)";
    if (c.engram_head_offsets.size() != n_engram * cols || c.engram_head_vocab.size() != n_engram * cols)
        return "deepseek41.ple.head_offsets / head_vocab_sizes: expected one per (engram layer, n-gram size, head)";
    if ((int) c.engram_token_map.size() != c.vocab) return "deepseek41.engram.token_map does not cover the vocabulary";
    return {};
}

}  // namespace qe::ds41
