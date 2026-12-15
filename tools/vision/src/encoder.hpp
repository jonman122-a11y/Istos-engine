// istos-vision: the Qwen3-VL vision tower and merger on the GPU (BF16 weights as stored in the mmproj).
//
// Per picture: patch embedding (two temporal kernels on the same still picture, summed) + bias + interpolated
// learned positions, 27 pre-LayerNorm ViT blocks with full attention and 2-D RoPE, post LayerNorm, 2x2 merge,
// mm.0 -> GELU -> mm.2. reference.py is the same maths in numpy; ground_truth_hf.py is transformers' own model.
//
// Precision (EncodeOptions::act):
//   F32 (default in qwen mode): every activation stays float32. A BF16-weight product takes its float32 input as
//     three BF16 parts (hi + mid + lo, 24 significant bits, the input to float32 precision) and sums three
//     BF16 x BF16 -> FP32 cuBLAS products: what the original computes with these BF16 weights in a float32 model,
//     for three times the tensor-core work of one BF16 product and no extra weight memory.
//   BF16 (mtmd mode default): the product input is rounded to BF16 once, as a BF16 deployment does.
// Attention scores, softmax and P.V are float32 (SGEMM, TF32 off) in both. LayerNorm, GELU, RoPE, biases and
// residuals are float32 in both.
#pragma once
#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "preprocess.hpp"

namespace istos::vision {

struct VisionConfig {
    int image_size = 768, patch = 16, width = 1152, ffn = 4304, blocks = 27, heads = 16, merge = 2;
    int proj_dim = 2560, pos_side = 48;
    float eps = 1e-6f, rope_theta = 10000.0f;
    float mean[3] = {0.5f, 0.5f, 0.5f}, std_[3] = {0.5f, 0.5f, 0.5f};
    int head_dim() const { return width / heads; }
};

enum class Act { F32, BF16 };

// Everything that differs between the original model and mtmd's graph inside the encoder (README "Differences").
struct EncodeOptions {
    Mode mode = Mode::Qwen;   // the position-interpolation and RoPE-table arithmetic
    bool vit_erf = false;     // ViT MLP GELU: tanh (config hidden_act gelu_pytorch_tanh) unless set
    bool merger_erf = true;   // merger GELU: the original's nn.GELU() is exact erf; mtmd uses tanh
    float eps = 1e-6f;        // LayerNorm eps: the original hard-codes 1e-6; < 0 means the GGUF value (mtmd)
    Act act = Act::F32;
    static EncodeOptions qwen() { return {}; }
    static EncodeOptions mtmd() { return {Mode::Mtmd, false, false, -1.0f, Act::BF16}; }
};

// Called with each intermediate stage (host copy, row-major rows x cols) when dumping is on.
using StageSink = std::function<void(const std::string& name, const float* data, size_t rows, size_t cols)>;

class Encoder {
public:
    Encoder();
    ~Encoder();
    Encoder(const Encoder&) = delete;
    Encoder& operator=(const Encoder&) = delete;

    // Reads the mmproj GGUF, checks it is a qwen3vl_merger projector this code implements, uploads the weights.
    bool load(const std::string& mmproj_path, std::string& err);
    const VisionConfig& config() const;
    void set_options(const EncodeOptions& o);
    const EncodeOptions& options() const;
    // The learned position table on the host [side*side][width] (the per-picture interpolation runs on the CPU).
    const std::vector<float>& position_table() const;

    // One prepared picture -> out [nx*ny][proj_dim], row i at (x = i % nx, y = i / nx).
    bool encode(const Prepared& p, std::vector<float>& out, std::string& err, const StageSink* sink = nullptr);

    size_t weight_bytes() const;
    size_t workspace_bytes() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace istos::vision
