// src/areas/deepseek41/ds41_weights.cpp - see ds41_weights.hpp.
#include "areas/deepseek41/ds41_weights.hpp"

#include <cstdio>
#include <cstdlib>
#include <set>

#include "areas/deepseek41/ds41_t16.hpp"
#include "strata/artifact/gguf_reader.hpp"

namespace qe::ds41 {

const char* tier_name(Tier t) {
    switch (t) {
    case Tier::Dense: return "dense";
    case Tier::Experts: return "experts";
    case Tier::Embed: return "embed";
    case Tier::Head: return "head";
    case Tier::Engram: return "engram";
    }
    return "?";
}

Weights::~Weights() = default;

uint64_t Weights::tier_bytes(Tier t) const {
    uint64_t n = 0;
    for (const TensorRef* r : all)
        if (r->tier == t) n += r->bytes;
    return n;
}

uint64_t expert_bytes(const Weights& w, int layer) {
    const LayerWeights& L = w.layers[(size_t) layer];
    const uint64_t n = (uint64_t) w.cfg.n_experts;
    return (L.up_exps.bytes + L.gate_exps.bytes + L.down_exps.bytes) / n;
}

namespace {

// Bytes of one quantization block and the values in it, per GGUF type, for the types this model stores
// (ggml's block layouts). The area keeps its own table so the vendored reader stays as the Qwen areas use it.
bool block_size(uint32_t type, uint64_t& elems, uint64_t& bytes) {
    switch (type) {
    case 0: elems = 1; bytes = 4; return true;        // F32
    case 1: case 30: elems = 1; bytes = 2; return true;   // F16, BF16
    case 8: elems = 32; bytes = 34; return true;      // Q8_0
    case 13: elems = 256; bytes = 176; return true;   // Q5_K
    case 14: elems = 256; bytes = 210; return true;   // Q6_K
    case 16: elems = 256; bytes = 66; return true;    // IQ2_XXS
    case 17: elems = 256; bytes = 74; return true;    // IQ2_XS
    case 19: elems = 256; bytes = 50; return true;    // IQ1_S
    case 20: elems = 32; bytes = 18; return true;     // IQ4_NL
    case 22: elems = 256; bytes = 82; return true;    // IQ2_S
    case 29: elems = 256; bytes = 56; return true;    // IQ1_M
    case 39: elems = 32; bytes = 17; return true;     // MXFP4
    default: return false;
    }
}

uint64_t payload_bytes(const strata::TensorInfo& t) {
    // T16 trellis experts (dsx file; ds41_t16.hpp): one blob per expert, not rows x row bytes
    if (const int k2 = t16::k2_of(t.type))
        return t.shape.size() == 3 ? t16::matrix_bytes((int64_t) t.shape[0], (int64_t) t.shape[1], k2) * t.shape[2] : 0;
    uint64_t be = 0, bb = 0;
    if (t.shape.empty() || !block_size(t.type, be, bb) || t.shape[0] % be) return 0;
    return t.elements() / be * bb;
}

struct Finder {
    Weights& w;
    std::string err;
    std::set<std::string> used;

    // GGUF shape order: dim 0 varies fastest (the input dimension of a [in, out] projection).
    void get(TensorRef& r, const std::string& name, Tier tier, int layer, std::vector<uint64_t> shape, bool required) {
        size_t shard = 0;
        const strata::TensorInfo* t = w.model->find(name, &shard);
        if (!t) {
            if (required && err.empty()) err = "missing tensor " + name;
            return;
        }
        if (!shape.empty() && t->shape != shape && err.empty()) {
            std::string got, want;
            for (auto d : t->shape) got += std::to_string(d) + " ";
            for (auto d : shape) want += std::to_string(d) + " ";
            err = "tensor " + name + " has shape [ " + got + "], expected [ " + want + "]";
        }
        const uint64_t bytes = payload_bytes(*t);
        const strata::GgufFile& g = w.file(shard);
        const uint64_t room = g.file_size() - g.data_start();
        if (bytes == 0 && err.empty()) err = "tensor " + name + " has type " + t->type_name() + ", which this area does not read";
        else if ((t->offset > room || bytes > room - t->offset) && err.empty()) err = "tensor " + name + " lies outside its file";
        r.name = name;
        r.info = t;
        r.shard = shard;
        r.bytes = bytes;
        r.tier = tier;
        r.layer = layer;
        used.insert(name);
        w.all.push_back(&r);
    }
};

/// QE_DS41_EXPERT_OVERRIDE=<layers>:<path>[;<layers>:<path>...] (an experiment's switch): those layers' three routed
/// expert tensors (blk.L.ffn_{gate,up,down}_exps.weight) come from the side GGUF instead of the model's shards.
/// <layers> is one layer, a range a-b, or "all". Same names and shapes as the model's; the types may differ (the
/// expert cache sizes each layer from them; T16 trellis types included). A path is opened once. "" or why not.
std::string apply_expert_override(Weights& w) {
    const char* e = std::getenv("QE_DS41_EXPERT_OVERRIDE");
    if (!e || !*e) return "";
    std::string spec = e;
    size_t at = 0;
    while (at < spec.size()) {
        size_t end = spec.find(';', at);
        if (end == std::string::npos) end = spec.size();
        const std::string item = spec.substr(at, end - at);
        at = end + 1;
        if (item.empty()) continue;
        const size_t colon = item.find(':');
        if (colon == std::string::npos || colon == 0) return "QE_DS41_EXPERT_OVERRIDE: expected <layers>:<path>, got " + item;
        const std::string ls = item.substr(0, colon), path = item.substr(colon + 1);
        int l0 = 0, l1 = w.cfg.n_layers - 1;
        if (ls != "all") {
            const size_t dash = ls.find('-');
            l0 = std::atoi(ls.substr(0, dash).c_str());
            l1 = dash == std::string::npos ? l0 : std::atoi(ls.substr(dash + 1).c_str());
        }
        if (l0 < 0 || l1 >= w.cfg.n_layers || l0 > l1) return "QE_DS41_EXPERT_OVERRIDE: no layers " + ls;
        size_t si = w.side.size();
        for (size_t k = 0; k < w.side.size(); ++k)
            if (w.side[k]->path() == path) si = k;
        if (si == w.side.size()) {
            try {
                w.side.push_back(std::make_unique<strata::GgufFile>(path));
            } catch (const std::exception& ex) {
                return std::string("QE_DS41_EXPERT_OVERRIDE: ") + ex.what();
            }
        }
        const strata::GgufFile& g = *w.side[si];
        const size_t shard = w.model->size() + si;
        for (int l = l0; l <= l1; ++l) {
            LayerWeights& L = w.layers[(size_t) l];
            TensorRef* refs[3] = {&L.gate_exps, &L.up_exps, &L.down_exps};
            std::string types;
            for (TensorRef* r : refs) {
                const strata::TensorInfo* t = g.find(r->name);
                if (!t) return "QE_DS41_EXPERT_OVERRIDE: " + path + " has no " + r->name;
                if (t->shape != r->info->shape) return "QE_DS41_EXPERT_OVERRIDE: " + r->name + " in " + path + " has another shape";
                const uint64_t bytes = payload_bytes(*t);
                const uint64_t room = g.file_size() - g.data_start();
                if (!bytes) return "QE_DS41_EXPERT_OVERRIDE: " + r->name + " has type " + t->type_name() + ", which this area does not read";
                if (t->offset > room || bytes > room - t->offset) return "QE_DS41_EXPERT_OVERRIDE: " + r->name + " lies outside " + path;
                if (bytes % (uint64_t) w.cfg.n_experts) return "QE_DS41_EXPERT_OVERRIDE: " + r->name + " does not split into experts";
                r->info = t;
                r->shard = shard;
                r->bytes = bytes;
                const int k2 = t16::k2_of(t->type);
                types += std::string(types.empty() ? "" : " ") + (k2 ? t16::type_name(t->type) : t->type_name());
            }
            std::fprintf(stderr, "istos-deepseek: layer %d routed experts from %s (gate up down: %s)\n", l, path.c_str(), types.c_str());
        }
    }
    return "";
}

}  // namespace

std::unique_ptr<Weights> open_weights(const std::string& any_shard, std::string& err) {
    auto w = std::make_unique<Weights>();
    try {
        w->model = std::make_unique<strata::GgufModel>(strata::GgufModel::open(any_shard));
    } catch (const std::exception& e) {
        err = e.what();
        return nullptr;
    }
    err = read_config(w->model->meta(), w->cfg);
    if (!err.empty()) return nullptr;
    const Config& c = w->cfg;
    const uint64_t D = (uint64_t) c.dim, HD = (uint64_t) c.head_dim, QR = (uint64_t) c.q_lora_rank;
    const uint64_t NH = (uint64_t) c.n_heads, G = (uint64_t) c.o_groups, OR = (uint64_t) c.o_lora_rank;
    const uint64_t E = (uint64_t) c.n_experts, FF = (uint64_t) c.ff_exp, HCD = (uint64_t) (c.hc * c.dim);
    const uint64_t MIX = (uint64_t) ((2 + c.hc) * c.hc);
    const uint64_t IH = (uint64_t) c.idx_heads, ID = (uint64_t) c.idx_head_dim;

    Finder f{*w, {}, {}};
    f.get(w->token_embd, "token_embd.weight", Tier::Embed, -1, {D, (uint64_t) c.vocab}, true);
    f.get(w->output, "output.weight", Tier::Head, -1, {D, (uint64_t) c.vocab}, true);
    f.get(w->output_norm, "output_norm.weight", Tier::Head, -1, {D}, true);
    uint64_t engram_rows = 0;
    for (size_t i = 0; i < c.engram_head_vocab.size(); ++i) engram_rows += (uint64_t) c.engram_head_vocab[i];
    if (!c.engram_layers.empty())
        f.get(w->engram_table, "per_layer_token_embd.weight", Tier::Engram, -1, {(uint64_t) c.engram_head_dim, engram_rows}, true);

    w->layers.resize((size_t) c.n_layers);
    for (int l = 0; l < c.n_layers && f.err.empty(); ++l) {
        LayerWeights& L = w->layers[(size_t) l];
        const std::string p = "blk." + std::to_string(l) + ".";
        auto dense = [&](TensorRef& r, const char* n, std::vector<uint64_t> s, bool req = true) {
            f.get(r, p + n, Tier::Dense, l, std::move(s), req);
        };
        dense(L.attn_norm, "attn_norm.weight", {D});
        dense(L.q_a, "attn_q_a.weight", {D, QR});
        dense(L.q_a_norm, "attn_q_a_norm.weight", {QR});
        dense(L.q_b, "attn_q_b.weight", {QR, NH * HD});
        dense(L.kv, "attn_kv.weight", {D, HD});
        dense(L.kv_norm, "attn_kv_a_norm.weight", {HD});
        dense(L.o_a, "attn_output_a.weight", {NH * HD / G, G * OR});
        dense(L.o_b, "attn_output_b.weight", {G * OR, D});
        dense(L.sinks, "attn_sinks.weight", {NH});
        if (c.is_kv_source(l)) {
            dense(L.comp_kv, "attn_compressor_kv.weight", {D, HD});
            dense(L.comp_norm, "attn_compressor_norm.weight", {HD});
            if (c.compress(l) > 1) dense(L.comp_gate, "attn_compressor_gate.weight", {D, HD});
            dense(L.idx_k, "indexer.attn_k.weight", {HD, ID});
            dense(L.idx_k_norm, "indexer.k_norm.weight", {ID});
        }
        if (c.is_index_source(l)) {
            dense(L.idx_q_b, "indexer.attn_q_b.weight", {QR, IH * ID});
            dense(L.idx_proj, "indexer.proj.weight", {D, IH});
        }
        dense(L.hc_attn_fn, "hc_attn_fn.weight", {HCD, MIX});
        dense(L.hc_attn_base, "hc_attn_base.weight", {MIX});
        dense(L.hc_attn_scale, "hc_attn_scale.weight", {3});
        dense(L.hc_ffn_fn, "hc_ffn_fn.weight", {HCD, MIX});
        dense(L.hc_ffn_base, "hc_ffn_base.weight", {MIX});
        dense(L.hc_ffn_scale, "hc_ffn_scale.weight", {3});
        dense(L.ffn_norm, "ffn_norm.weight", {D});
        dense(L.gate_inp, "ffn_gate_inp.weight", {D, E});
        dense(L.gate_bias, "exp_probs_b.bias", {E});
        dense(L.gate_bias_vl, "exp_probs_b_vl.bias", {E}, false);
        f.get(L.gate_exps, p + "ffn_gate_exps.weight", Tier::Experts, l, {D, FF, E}, true);
        f.get(L.up_exps, p + "ffn_up_exps.weight", Tier::Experts, l, {D, FF, E}, true);
        f.get(L.down_exps, p + "ffn_down_exps.weight", Tier::Experts, l, {FF, D, E}, true);
        dense(L.gate_sh, "ffn_gate_shexp.weight", {D, FF});
        dense(L.up_sh, "ffn_up_shexp.weight", {D, FF});
        dense(L.down_sh, "ffn_down_shexp.weight", {FF, D});
        bool engram = false;
        for (int e : c.engram_layers) engram = engram || e == l;
        if (engram) {
            dense(L.engram_kv, "engram_kv.weight", {(uint64_t) (c.engram_cols() * c.engram_head_dim), D * (uint64_t) (c.hc + 1)});
            dense(L.engram_gate, "engram_gate.weight", {D, (uint64_t) c.hc});
        }
    }
    if (f.err.empty()) {
        // nothing in the file may go unread: an unknown tensor means a model variant this code does not know
        for (size_t s = 0; s < w->model->size() && f.err.empty(); ++s)
            for (const auto& t : w->model->shard(s).tensors())
                if (!f.used.count(t.name)) {
                    f.err = "unexpected tensor " + t.name + " (a variant this area does not support)";
                    break;
                }
    }
    if (!f.err.empty()) {
        err = f.err;
        return nullptr;
    }
    err = apply_expert_override(*w);
    if (!err.empty()) return nullptr;
    return w;
}

const strata::GgufFile& Weights::file(size_t shard) const {
    return shard < model->size() ? model->shard(shard) : *side[shard - model->size()];
}

size_t Weights::files() const { return model->size() + side.size(); }

}  // namespace qe::ds41
