// src/areas/image/families.cpp - see families.hpp.
#include "areas/image/families.hpp"

#include <limits>
#include <map>
#include <set>

namespace qe::image {
namespace {

bool has(const StFile& f, const std::string& p, const char* name) { return f.find(p + name) != nullptr; }

int count_blocks(const StFile& f, const std::string& p, const std::string& group) {
    int n = 0;
    while (f.find(p + group + "." + std::to_string(n) + ".attention.qkv.weight")) ++n;
    return n;
}

int dim_of(const StFile& f, const std::string& name, size_t axis) {
    const StTensor* t = f.find(name);
    if (!t || t->shape.size() <= axis) return -1;
    const int64_t dim = t->shape[axis];
    return dim > 0 && dim <= std::numeric_limits<int>::max() ? static_cast<int>(dim) : -1;
}

}  // namespace

const char* family_name(Family f) {
    switch (f) {
        case Family::ZImage: return "Z-Image (NextDiT)";
        case Family::Flux: return "FLUX.1";
        case Family::QwenImage: return "Qwen-Image (MMDiT)";
        case Family::Sdxl: return "SDXL UNet";
        case Family::Qwen3TextEncoder: return "Qwen3 text encoder";
        case Family::QwenVLTextEncoder: return "Qwen2.5-VL text encoder";
        case Family::Vae: return "VAE";
        default: return "unknown";
    }
}

Detected detect(const StFile& f) {
    for (const std::string p : {std::string(), std::string("model.diffusion_model.")}) {
        if (has(f, p, "cap_embedder.1.weight") && has(f, p, "noise_refiner.0.attention.qkv.weight") &&
            has(f, p, "x_embedder.weight"))
            return {Family::ZImage, p};
        if (has(f, p, "double_blocks.0.img_attn.qkv.weight") && has(f, p, "single_blocks.0.linear1.weight"))
            return {Family::Flux, p};
        if (has(f, p, "transformer_blocks.0.attn.add_q_proj.weight") && has(f, p, "img_in.weight") &&
            has(f, p, "txt_in.weight"))
            return {Family::QwenImage, p};
        if (has(f, p, "input_blocks.0.0.weight") && has(f, p, "label_emb.0.0.weight")) return {Family::Sdxl, p};
    }
    if (has(f, "", "model.embed_tokens.weight") && has(f, "", "model.layers.0.self_attn.q_proj.weight"))
        return {has(f, "", "model.layers.0.self_attn.q_norm.weight") ? Family::Qwen3TextEncoder
                                                                      : Family::QwenVLTextEncoder, ""};
    for (const auto& t : f.tensors)
        if (t.name.rfind("decoder.", 0) == 0 || t.name.rfind("encoder.", 0) == 0) return {Family::Vae, ""};
    return {};
}

bool zimage_config(const StFile& f, const std::string& p, ZImageConfig& c, std::vector<std::string>& problems) {
    problems.clear();
    c.dim = dim_of(f, p + "x_embedder.weight", 0);
    c.patch_in = dim_of(f, p + "x_embedder.weight", 1);
    c.head_dim = dim_of(f, p + "layers.0.attention.q_norm.weight", 0);
    c.ff = dim_of(f, p + "layers.0.feed_forward.w1.weight", 0);
    c.cap_dim = dim_of(f, p + "cap_embedder.0.weight", 0);
    c.t_hidden = dim_of(f, p + "t_embedder.mlp.0.weight", 0);
    c.t_freq = dim_of(f, p + "t_embedder.mlp.0.weight", 1);
    c.adaln_in = dim_of(f, p + "t_embedder.mlp.2.weight", 0);
    c.layers = count_blocks(f, p, "layers");
    c.noise_refiner = count_blocks(f, p, "noise_refiner");
    c.context_refiner = count_blocks(f, p, "context_refiner");
    if (c.dim <= 0 || c.head_dim <= 0 || c.ff <= 0 || c.cap_dim <= 0 || c.t_hidden <= 0 || c.adaln_in <= 0 ||
        c.patch_in <= 0 || c.t_freq <= 0 || c.layers == 0) {
        problems.push_back("cannot read the configuration from the shapes");
        return false;
    }
    if (c.dim % c.head_dim) problems.push_back("width " + std::to_string(c.dim) + " is not a multiple of head width");
    c.heads = c.dim / c.head_dim;
    const auto qkv = f.find(p + "layers.0.attention.qkv.weight");
    c.dtype = qkv ? qkv->dtype : "?";

    // name -> shape the forward pass expects
    std::map<std::string, std::vector<int64_t>> want;
    const int64_t D = c.dim, H = c.head_dim, F = c.ff;
    auto block = [&](const std::string& g, int i, bool modulated) {
        const std::string b = p + g + "." + std::to_string(i) + ".";
        want[b + "attention.qkv.weight"] = {3 * D, D};
        want[b + "attention.out.weight"] = {D, D};
        want[b + "attention.q_norm.weight"] = {H};
        want[b + "attention.k_norm.weight"] = {H};
        for (const char* n : {"attention_norm1.weight", "attention_norm2.weight", "ffn_norm1.weight", "ffn_norm2.weight"})
            want[b + n] = {D};
        want[b + "feed_forward.w1.weight"] = {F, D};
        want[b + "feed_forward.w3.weight"] = {F, D};
        want[b + "feed_forward.w2.weight"] = {D, F};
        if (modulated) {
            want[b + "adaLN_modulation.0.weight"] = {4 * D, c.adaln_in};
            want[b + "adaLN_modulation.0.bias"] = {4 * D};
        }
    };
    for (int i = 0; i < c.layers; ++i) block("layers", i, true);
    for (int i = 0; i < c.noise_refiner; ++i) block("noise_refiner", i, true);
    for (int i = 0; i < c.context_refiner; ++i) block("context_refiner", i, false);
    want[p + "x_embedder.weight"] = {D, c.patch_in};
    want[p + "x_embedder.bias"] = {D};
    want[p + "x_pad_token"] = {1, D};
    want[p + "cap_pad_token"] = {1, D};
    want[p + "cap_embedder.0.weight"] = {c.cap_dim};
    want[p + "cap_embedder.1.weight"] = {D, c.cap_dim};
    want[p + "cap_embedder.1.bias"] = {D};
    want[p + "t_embedder.mlp.0.weight"] = {c.t_hidden, c.t_freq};
    want[p + "t_embedder.mlp.0.bias"] = {c.t_hidden};
    want[p + "t_embedder.mlp.2.weight"] = {c.adaln_in, c.t_hidden};
    want[p + "t_embedder.mlp.2.bias"] = {c.adaln_in};
    want[p + "final_layer.adaLN_modulation.1.weight"] = {D, c.adaln_in};
    want[p + "final_layer.adaLN_modulation.1.bias"] = {D};
    want[p + "final_layer.linear.weight"] = {c.patch_in, D};
    want[p + "final_layer.linear.bias"] = {c.patch_in};

    c.params = 0;
    c.bytes = 0;
    for (const auto& t : f.tensors) {
        if (p.size() && t.name.rfind(p, 0) != 0) continue;   // a checkpoint's other parts (VAE, text encoders)
        c.params += (double) t.numel();
        c.bytes += (double) t.bytes();
        auto it = want.find(t.name);
        if (it == want.end()) { problems.push_back("unexpected " + t.name); continue; }
        if (t.shape != it->second) problems.push_back("shape of " + t.name);
        want.erase(it);
    }
    for (const auto& [name, shape] : want) problems.push_back("missing " + name);
    return problems.empty();
}

}  // namespace qe::image
