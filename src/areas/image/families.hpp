// src/areas/image/families.hpp - which image model a safetensors file holds, and the Z-Image configuration.
//
// The image area switches its setup by the loaded file, the way the text areas switch binaries by GGUF geometry:
// each family has a signature of tensor names, and the file's own shapes give its configuration (nothing is taken
// from a side config file). ComfyUI checkpoints prefix the diffusion model with "model.diffusion_model."; bare
// diffusion-model files have no prefix. Families recognised so far:
//   Z-Image (NextDiT, single stream; ComfyUI type "lumina2")   checked tensor by tensor (zimage_config)
//   FLUX.1, Qwen-Image (MMDiT), SDXL UNet                       recognised only; not yet run
//   Qwen3 text encoder, VAE                                     recognised as the helpers a pipeline loads beside
#pragma once
#include <string>
#include <vector>

#include "areas/image/st_file.hpp"

namespace qe::image {

enum class Family { Unknown, ZImage, Flux, QwenImage, Sdxl, Qwen3TextEncoder, QwenVLTextEncoder, Vae };

const char* family_name(Family f);

struct Detected {
    Family family = Family::Unknown;
    std::string prefix;   // "" or "model.diffusion_model."
};

Detected detect(const StFile& f);

// Z-Image as the file states it. Defaults are Z-Image Turbo's, for reference only; every value is read.
struct ZImageConfig {
    int dim = 3840;           // x_embedder rows
    int head_dim = 128;       // q_norm length
    int heads = 30;           // dim / head_dim
    int ff = 10240;           // feed_forward.w1 rows (SwiGLU w1/w3, w2 back)
    int layers = 30;          // main blocks (adaLN-modulated)
    int noise_refiner = 2;    // image-token blocks before the joint stream (modulated)
    int context_refiner = 2;  // caption-token blocks before the joint stream (not modulated)
    int patch_in = 64;        // x_embedder columns: patch 2 x 2 x 16 latent channels
    int cap_dim = 2560;       // text-encoder width (cap_embedder RMSNorm + linear)
    int t_freq = 256;         // timestep sinusoid width
    int t_hidden = 1024;      // t_embedder hidden
    int adaln_in = 256;       // the timestep embedding the blocks' adaLN reads
    std::string dtype;        // the stored type of the large matrices
    double params = 0;        // all tensors' elements
    double bytes = 0;
};

/// Reads the configuration from the shapes and checks every tensor the forward pass needs, with exact shapes, and
/// that nothing else is present. `problems` lists each missing, misshapen or unexpected tensor; true when none.
bool zimage_config(const StFile& f, const std::string& prefix, ZImageConfig& c, std::vector<std::string>& problems);

}  // namespace qe::image
