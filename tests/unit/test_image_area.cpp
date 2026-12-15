// Image area (src/areas/image): safetensors header checks and family detection on synthetic headers.
#include <string>
#include <vector>

#include "areas/image/families.hpp"
#include "areas/image/st_file.hpp"
#include "qe_test.hpp"

using namespace qe::image;

namespace {

// Builds a header JSON with tensors laid out back to back; returns the JSON and the data size.
struct Builder {
    std::string json = "{\"__metadata__\":{\"format\":\"pt\"}";
    uint64_t at = 0;
    void add(const std::string& name, const std::vector<int64_t>& shape, const char* dtype = "BF16") {
        int64_t n = 1;
        std::string s;
        for (size_t i = 0; i < shape.size(); ++i) {
            n *= shape[i];
            s += (i ? "," : "") + std::to_string(shape[i]);
        }
        const uint64_t bytes = (uint64_t) n * (uint64_t) dtype_bytes(dtype);
        json += ",\"" + name + "\":{\"dtype\":\"" + dtype + "\",\"shape\":[" + s + "],\"data_offsets\":[" +
                std::to_string(at) + "," + std::to_string(at + bytes) + "]}";
        at += bytes;
    }
    bool parse(StFile& f, std::string& err) {
        const std::string text = json + "}";
        return parse_header(text, text.size(), 8 + text.size() + at, f, err);
    }
};

// A small Z-Image: width 64, head 16, ff 96, caption 32, timestep 16 -> 24 -> 20, patch 64.
void zimage(Builder& b, const std::string& p = "", int layers = 2, bool drop_one = false) {
    const int64_t D = 64, H = 16, F = 96, A = 20;
    auto block = [&](const std::string& g, int i, bool mod) {
        const std::string n = p + g + "." + std::to_string(i) + ".";
        b.add(n + "attention.qkv.weight", {3 * D, D});
        b.add(n + "attention.out.weight", {D, D});
        b.add(n + "attention.q_norm.weight", {H});
        b.add(n + "attention.k_norm.weight", {H});
        for (const char* x : {"attention_norm1.weight", "attention_norm2.weight", "ffn_norm1.weight", "ffn_norm2.weight"})
            b.add(n + x, {D});
        b.add(n + "feed_forward.w1.weight", {F, D});
        if (!(drop_one && g == "layers" && i == 1)) b.add(n + "feed_forward.w3.weight", {F, D});
        b.add(n + "feed_forward.w2.weight", {D, F});
        if (mod) {
            b.add(n + "adaLN_modulation.0.weight", {4 * D, A});
            b.add(n + "adaLN_modulation.0.bias", {4 * D});
        }
    };
    for (int i = 0; i < layers; ++i) block("layers", i, true);
    block("noise_refiner", 0, true);
    block("context_refiner", 0, false);
    b.add(p + "x_embedder.weight", {D, 64});
    b.add(p + "x_embedder.bias", {D});
    b.add(p + "x_pad_token", {1, D});
    b.add(p + "cap_pad_token", {1, D});
    b.add(p + "cap_embedder.0.weight", {32});
    b.add(p + "cap_embedder.1.weight", {D, 32});
    b.add(p + "cap_embedder.1.bias", {D});
    b.add(p + "t_embedder.mlp.0.weight", {24, 16});
    b.add(p + "t_embedder.mlp.0.bias", {24});
    b.add(p + "t_embedder.mlp.2.weight", {A, 24});
    b.add(p + "t_embedder.mlp.2.bias", {A});
    b.add(p + "final_layer.adaLN_modulation.1.weight", {D, A});
    b.add(p + "final_layer.adaLN_modulation.1.bias", {D});
    b.add(p + "final_layer.linear.weight", {64, D});
    b.add(p + "final_layer.linear.bias", {64});
}

}  // namespace

TEST(image_safetensors_header_parses_and_indexes) {
    Builder b;
    b.add("a", {2, 3});
    b.add("b", {4}, "F32");
    StFile f;
    std::string err;
    CHECK(b.parse(f, err));
    CHECK(f.tensors.size() == 2);
    CHECK(f.find("b") && f.find("b")->bytes() == 16 && f.find("b")->numel() == 4);
    CHECK(f.meta["format"] == "pt");
}

TEST(image_safetensors_header_rejects_bad_ranges) {
    StFile f;
    std::string err;
    // bytes do not match dtype x shape
    std::string t = "{\"x\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[0,6]}}";
    CHECK(!parse_header(t, t.size(), 8 + t.size() + 6, f, err));
    // past the end of the file
    t = "{\"x\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[0,8]}}";
    CHECK(!parse_header(t, t.size(), 8 + t.size() + 4, f, err));
    // overlapping ranges
    t = "{\"x\":{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[0,4]},"
        "\"y\":{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[2,6]}}";
    CHECK(!parse_header(t, t.size(), 8 + t.size() + 6, f, err));
    // unknown dtype
    t = "{\"x\":{\"dtype\":\"Q4\",\"shape\":[4],\"data_offsets\":[0,4]}}";
    CHECK(!parse_header(t, t.size(), 8 + t.size() + 4, f, err));
    // padded header: stored length longer than the JSON text is fine
    t = "{\"x\":{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[0,4]}}";
    CHECK(parse_header(t, t.size() + 6, 8 + t.size() + 6 + 4, f, err));
}

TEST(image_zimage_detected_and_checked) {
    Builder b;
    zimage(b);
    StFile f;
    std::string err;
    CHECK(b.parse(f, err));
    const Detected d = detect(f);
    CHECK(d.family == Family::ZImage && d.prefix.empty());
    ZImageConfig c;
    std::vector<std::string> problems;
    CHECK(zimage_config(f, d.prefix, c, problems));
    CHECK(problems.empty());
    CHECK(c.dim == 64 && c.head_dim == 16 && c.heads == 4 && c.ff == 96 && c.layers == 2);
    CHECK(c.noise_refiner == 1 && c.context_refiner == 1 && c.cap_dim == 32 && c.adaln_in == 20);
    CHECK(c.t_freq == 16 && c.t_hidden == 24 && c.patch_in == 64);
}

TEST(image_zimage_checkpoint_prefix_and_missing_tensor) {
    Builder b;
    zimage(b, "model.diffusion_model.", 2, true);
    b.add("vae.decoder.conv_in.weight", {8, 4, 3, 3}, "F32");   // a checkpoint's other parts are ignored
    StFile f;
    std::string err;
    CHECK(b.parse(f, err));
    const Detected d = detect(f);
    CHECK(d.family == Family::ZImage && d.prefix == "model.diffusion_model.");
    ZImageConfig c;
    std::vector<std::string> problems;
    CHECK(!zimage_config(f, d.prefix, c, problems));
    CHECK(problems.size() == 1 && problems[0] == "missing model.diffusion_model.layers.1.feed_forward.w3.weight");
}

TEST(image_other_families_detected) {
    auto family = [](std::vector<std::string> names) {
        Builder b;
        for (const auto& n : names) b.add(n, {2});
        StFile f;
        std::string err;
        return b.parse(f, err) ? detect(f).family : Family::Unknown;
    };
    CHECK(family({"model.diffusion_model.double_blocks.0.img_attn.qkv.weight",
                  "model.diffusion_model.single_blocks.0.linear1.weight"}) == Family::Flux);
    CHECK(family({"model.diffusion_model.transformer_blocks.0.attn.add_q_proj.weight", "model.diffusion_model.img_in.weight",
                  "model.diffusion_model.txt_in.weight"}) == Family::QwenImage);
    CHECK(family({"model.diffusion_model.input_blocks.0.0.weight", "model.diffusion_model.label_emb.0.0.weight"}) ==
          Family::Sdxl);
    CHECK(family({"model.embed_tokens.weight", "model.layers.0.self_attn.q_proj.weight",
                  "model.layers.0.self_attn.q_norm.weight"}) == Family::Qwen3TextEncoder);
    CHECK(family({"model.embed_tokens.weight", "model.layers.0.self_attn.q_proj.weight"}) == Family::QwenVLTextEncoder);
    CHECK(family({"decoder.conv_in.weight"}) == Family::Vae);
    CHECK(family({"something.else"}) == Family::Unknown);
}
