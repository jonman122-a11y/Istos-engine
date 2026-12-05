// Nano's S3Gen on the GPU, fp32 (ENGINE_NANO.md stage 2): the flow (speech tokens -> mel) and HiFT (mel -> wave).
//
// The arithmetic follows chatterbox's S3Token2Mel with meanflow and 2 Euler steps:
//   flow.inference: tokens = [voice prompt tokens | phrase tokens], embedding, UpsampleConformerEncoder (linear input
//   layer with LayerNorm and x sqrt(512), ESPnet relative positions, a pre-lookahead convolution, 6 Conformer layers,
//   x2 nearest upsampling with a causal kernel-5 convolution, a second input layer, 4 more layers, a final LayerNorm),
//   the projection to 80 channels (mu), the speaker vector (normalised, affine to 80), the condition (the voice's
//   prompt mel in the first frames, zeros after);
//   the decoder estimator (ConditionalDecoder, channels [256]): time embeddings of t and r mixed, a causal ResNet block
//   and 4 transformer blocks, 12 mid stages of the same, the up stage with the skip, a final causal block and
//   projection, called twice with (t, r) = (0, 0.5), (0.5, 1); x += (r - t) dxdt.
// Layouts: channels first [C, T] row-major for convolutions, [T, C] for the transformer blocks and the encoder.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <cuda_runtime.h>

namespace qe::nano {

class S3GenFlow {
public:
    static std::unique_ptr<S3GenFlow> load(const std::string& path, cudaStream_t stream, std::string& err);
    ~S3GenFlow();
    S3GenFlow(const S3GenFlow&) = delete;
    S3GenFlow& operator=(const S3GenFlow&) = delete;

    int prompt_tokens() const;
    int prompt_frames() const;
    size_t device_bytes() const;

    // Encoder: the phrase's speech tokens (the voice prompt is prepended here); leaves mu [80, 2T] on the device and
    // copies it to `mu_out` (T = prompt + phrase tokens) when given; `h_out`: the encoder output [2T, 512].
    bool encode(const std::vector<int32_t>& phrase_tokens, std::vector<float>* mu_out, std::vector<float>* h_out,
                std::string& err);
    // One estimator call on the current mu/spks/cond: x [80, F] (host) -> dxdt [80, F] (host).
    bool estimate(const std::vector<float>& x, float t, float r, std::vector<float>& dxdt, std::string& err);
    // The whole flow after encode(): z [80, F] (host, the starting noise) -> the phrase's mel [80, F - prompt_frames].
    bool solve(const std::vector<float>& z, std::vector<float>& mel, std::string& err);
    int frames() const;   // F of the last encode()

    // HiFT: the phrase's mel [80, Tm] -> the wave [480 Tm] at 24 kHz, before the start fade (ChatterboxTurboTTS applies
    // trim_fade and the watermark after). `source`: the sine source [480 Tm] to use (the parity check passes PyTorch's);
    // without it the engine draws it (SineGen: 9 harmonics, random phases, voiced/unvoiced noise) from `seed`.
    bool vocode(const std::vector<float>& mel, const std::vector<float>* source, uint64_t seed, std::vector<float>& wav,
                std::vector<float>* f0_out, std::string& err);

    struct Impl;   // (public so the module's file-local helpers can take it)

private:
    S3GenFlow() = default;
    std::unique_ptr<Impl> p_;
};

}  // namespace qe::nano
