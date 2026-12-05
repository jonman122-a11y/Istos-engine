// Nano's T3 (chatterbox GPT2_small speech-token model) on the GPU, fp32 (ENGINE_NANO.md stage 1).
//
// One phrase at a time: begin(text_ids) reads [voice prefix | text | start-speech] and leaves the speech logits of
// the last position; step(token) appends one speech token and leaves the next logits. The voice prefix's keys and
// values (positions 0..prefix_len-1) are computed once at load and kept; a phrase writes from prefix_len on.
// Arithmetic follows transformers' GPT2Model: learned positions added to the input embeddings, pre-LayerNorm blocks
// (eps 1e-5), Conv1D projections y = x W + b, causal attention scaled by 1/sqrt(64), GELU-new, final LayerNorm, the
// speech head with its bias. GEMMs are cuBLAS SGEMM in default math mode (no TF32), as PyTorch's default.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <cuda_runtime.h>

namespace qe::nano {

struct T3Config {
    int n_layer = 12, n_embd = 768, n_head = 12, n_positions = 8196;
    int speech_vocab = 6563, text_vocab = 50276, start_speech = 6561, stop_speech = 6562;
    int prefix_len = 376;
    float ln_eps = 1e-5f;
};

class T3 {
public:
    // Loads a .qnano export and computes the voice prefix's cache. `stream`: the stream every launch goes on.
    static std::unique_ptr<T3> load(const std::string& path, cudaStream_t stream, std::string& err);
    ~T3();
    T3(const T3&) = delete;
    T3& operator=(const T3&) = delete;

    const T3Config& config() const { return cfg_; }
    // A new phrase: the text's token ids (GPT-2 BPE of punc_norm(text)), then the start-speech token.
    bool begin(const std::vector<int32_t>& text_ids, std::string& err);
    // One speech token: written at the next position, its logits computed.
    bool step(int32_t token, std::string& err);
    // The current speech logits (host copy, speech_vocab values), valid after begin/step.
    const std::vector<float>& logits() const { return logits_h_; }
    int position() const { return pos_; }
    size_t device_bytes() const { return dev_bytes_; }

private:
    T3() = default;
    struct Impl;
    std::unique_ptr<Impl> p_;
    T3Config cfg_;
    std::vector<float> logits_h_;
    int pos_ = 0;
    size_t dev_bytes_ = 0;
    bool forward(const float* x_dev_rows, int T, int pos0, bool want_logits, std::string& err);
};

// transformers' processors in T3.inference_turbo's order: temperature, top-k, top-p, repetition penalty (over
// `history`), softmax, multinomial. `u` is a uniform draw in [0, 1).
struct SampleSpec { float temperature = 0.8f; int top_k = 1000; float top_p = 0.95f; float repetition_penalty = 1.2f; };
// The distribution after the processors (zeros where masked); empty when everything is masked.
std::vector<double> speech_probs(const std::vector<float>& logits, const std::vector<int32_t>& history, const SampleSpec& s);
int32_t sample_speech(const std::vector<float>& logits, const std::vector<int32_t>& history, const SampleSpec& s, double u);

}  // namespace qe::nano
