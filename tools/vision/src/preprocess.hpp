// istos-vision: picture decode and preprocessing on the CPU (no CUDA here, so it is unit-testable anywhere).
//
// Two modes (reference.py and README "Differences" hold the same maths and the evidence):
//   qwen (default): the original Qwen3-VL processor. Decode with transparency composited on white; grid by
//     transformers' smart_resize (double, round half to even); exact resize to that grid (no padding) with torch's
//     antialiased float bicubic rounded once (or Pillow's, --resize pil); (u - 255 mean) / (255 std).
//   mtmd: llama.cpp's mtmd as strata-vision runs it. Decode with alpha dropped; float32 grid; Pillow bicubic with
//     black PAD_CEIL padding; (u / 255 - mean) / std.
// Plus the per-picture tables the GPU part reads: merge-window patch order, interpolated position embeddings,
// RoPE cos/sin, each in the chosen mode's arithmetic.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace istos::vision {

struct Rgb8 {
    int w = 0, h = 0;
    std::vector<uint8_t> px;   // h * w * 3, row-major, RGB
};

enum class Mode { Qwen, Mtmd };
enum class ResizeKind { Torch, Pil };   // qwen mode only: the default torchvision processor, or the PIL one

// stb_image from memory. composite_white (qwen): decoded as RGBA (stb applies PNG tRNS keys too) and composited
// onto opaque white with Pillow's alpha_composite integer arithmetic; otherwise (mtmd) 3 channels, alpha dropped.
bool decode_image(const std::vector<uint8_t>& bytes, Rgb8& out, std::string& err, bool composite_white = true);
bool decode_image_file(const std::string& path, Rgb8& out, std::string& err, bool composite_white = true);

// RGBA -> RGB over white, n pixels; byte-identical to Pillow's Image.alpha_composite(white, rgba).
void alpha_composite_white(const uint8_t* rgba, size_t n, uint8_t* rgb);

// The original grid (transformers qwen2_vl smart_resize): double arithmetic, round half to even, no minimum on
// the rounded sides, then floor/ceil rescaling into [min_pixels, max_pixels]. False (err) for an aspect ratio
// above 200, as the original raises.
bool smart_resize_qwen(int height, int width, int factor, int64_t min_pixels, int64_t max_pixels, int& out_h,
                       int& out_w, std::string& err);

// The resized picture's size: sides multiples of patch * merge px chosen for [min_tokens, max_tokens] merged
// tokens, in float32 exactly as mtmd computes it. Not exactly on the limits (e.g. 1000 x 700 -> 1248 x 864, 1053
// tokens at min = max = 1024). {0, 0} for an empty picture.
void choose_size(int width, int height, int min_tokens, int max_tokens, int patch, int merge, int& out_w, int& out_h);

// Pillow-compatible separable bicubic (a = -0.5), 22-bit fixed point, horizontal then vertical pass.
Rgb8 resize_bicubic(const Rgb8& src, int out_w, int out_h);

// torch's antialiased bicubic on float (a = -0.5, float32 weights), horizontal then vertical, no rounding between
// passes; then clamp to [0, 255] and round half to even once (torchvision's uint8 bicubic resize).
Rgb8 resize_bicubic_float(const Rgb8& src, int out_w, int out_h);

// Fit by the smaller float32 ratio, size = min(ceil(side * scale), target), centred on black.
Rgb8 resize_pad_ceil(const Rgb8& src, int target_w, int target_h);

// Planar float [3][h][w]: (u / 255 - mean[c]) / std[c], float32 steps.
std::vector<float> normalize_planar(const Rgb8& img, const float mean[3], const float std_[3]);
// The original fast processor: (u - 255 mean[c]) / (255 std[c]), float32 (rescale fused into normalize).
std::vector<float> normalize_planar_qwen(const Rgb8& img, const float mean[3], const float std_[3]);

// Row-major patch index of each sequence position: merge windows row-major, inside a window dy outer, dx inner.
std::vector<int> merge_window_order(int npx, int npy, int merge);

// The learned table [side*side][c] (row-major y * side + x) bilinearly resized with aligned corners to the patch
// grid, then put in sequence order: out[i][c] for i in order. Float32 as ggml's upscale.
std::vector<float> interpolate_positions(const float* table, int side, int c, int npx, int npy,
                                         const std::vector<int>& order);

// The original's interpolation (transformers fast_pos_embed_interpolate): per patch two taps per axis at
// src = idx * (side - 1) / max(size - 1, 1), hat weights, weight w_row * w_col, four taps summed. Sequence order.
std::vector<float> interpolate_positions_qwen(const float* table, int side, int c, int npx, int npy,
                                              const std::vector<int>& order);

// RoPE tables [n][head_dim/2] for the sequence: pair k rotates channels (k, k + head_dim/2); pairs below
// head_dim/4 turn with the patch row, the rest with the column; angle = pos * powf(s, k'), s = theta^(-2/(hd/2)).
void rope_tables(const std::vector<int>& order, int npx, int head_dim, float theta, std::vector<float>& cos_out,
                 std::vector<float>& sin_out);

// The original's axial RoPE: inv_freq[j] = 1 / theta^(2j / d), d = head_dim / 2; angles = [row * inv_freq,
// column * inv_freq]. The same layout as rope_tables, frequencies rounded differently in the last bit.
void rope_tables_qwen(const std::vector<int>& order, int npx, int head_dim, float theta, std::vector<float>& cos_out,
                      std::vector<float>& sin_out);

struct PreprocessOptions {
    Mode mode = Mode::Qwen;
    ResizeKind resize = ResizeKind::Torch;
    int64_t min_pixels = 0, max_pixels = 0;   // the resized picture's budget (tokens * (patch * merge)^2)
};

struct Prepared {
    Rgb8 resized;
    std::vector<float> pixels;   // [3][H][W]
    int npx = 0, npy = 0;        // patches
    int nx() const { return npx / 2; }
    int ny() const { return npy / 2; }
};

bool preprocess(const Rgb8& rgb, const PreprocessOptions& opt, int patch, int merge, const float mean[3],
                const float std_[3], Prepared& out, std::string& err);

}  // namespace istos::vision
