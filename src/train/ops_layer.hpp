// M7 layers: one Flash-Next layer (gated-delta-rule or full attention) and the output head, forward and backward over a
// whole sequence, composed from the op groups. The math is the Python trainer's DeepRecurrentLayer / DeepFullLayer
// (scripts/team_testing/flash_compact_deep.py on flash_compact_layers.py / flash_deeper_layer.py): the hyper-connection
// read, the mixer, the residual write, the second read, router + routed experts + shared expert, the second write.
// Projections whose weight is a quantized type see their input through Q8_1 rounding (forward only).
//
// Weights stay packed on the device (as the model file holds them); a layer decodes its dense matrices to float32
// for the duration of a pass (decode() / release()) and its routed experts one at a time on demand.
// Backward recomputes the layer's forward with its activations saved, then runs back through it: memory is one
// layer's activations, the caller keeps one residual per layer.
#pragma once
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "train/common.hpp"

namespace qe::train {

// A packed tensor on the device. qtype: ggml id (0 F32, 30 BF16, quantized ids as ops_dequant). Shape in torch order:
// `count` matrices of [out, in] (count 512 for routed experts, 1 otherwise; a vector is out = n, in = 1).
struct PackedTensor {
    const void* dev = nullptr;
    int qtype = -1;
    int64_t count = 1, out = 0, in = 0;
    size_t bytes = 0;
};

// The tensors of one layer, by the trainer's short names ("attn_qkv", "hc_attn_norm", "ffn_gate_exps", ...), or of the
// head ("output", "output_hc_norm", "output_hc_down", "output_hc_up").
using TensorSet = std::map<std::string, PackedTensor>;

bool is_quantized(int qtype);

// Packed tensors read from the model file onto the device through a manifest: one line per tensor,
// "<scope> <name> <qtype> <count> <out> <in> <file offset> <bytes>", scope = the layer number or "head"
// (tests/training/ref_layer.py writes it from the GGUF header). Only layers lo..hi-1 (and the head when asked) load.
struct PackedStore {
    std::map<std::string, TensorSet> scopes;   // "head" or the layer number
    std::vector<void*> owned;
    size_t bytes = 0;
    PackedStore() = default;
    PackedStore(const PackedStore&) = delete;
    PackedStore& operator=(const PackedStore&) = delete;
    ~PackedStore();
};
bool load_packed(const std::string& model, const std::string& manifest, int lo, int hi, bool head, PackedStore& s,
                 std::string& err);

// Activations and scratch of a layer pass. Layers run one at a time and each backward recomputes its own forward,
// so a stack of layers can share one workspace (memory: one layer's activations, not one per layer).
struct LayerWorkspace;
std::shared_ptr<LayerWorkspace> make_layer_workspace();
// Byte budget of the workspace's cache of decoded routed experts (gate, up, down as float32 per (layer, expert), about
// 19.7 MB each), least recently used out first. 0 (the default) decodes every use as before. Results do not depend on
// the budget: a cached expert holds the floats a fresh decode of the same bytes gives.
void set_expert_cache_budget(LayerWorkspace& ws, size_t bytes);

class TrainLayer {
public:
    // ws: a workspace shared with other layers (null: the layer's own)
    TrainLayer(int layer, const TensorSet& tensors, std::shared_ptr<LayerWorkspace> ws = nullptr);
    ~TrainLayer();
    int layer() const { return layer_; }
    bool attention() const { return layer_ % 4 == 3; }

    // Dense matrices to float32 (kept until release()).
    bool decode(std::string& err);
    void release();

    // r_in, r_out: [T, 4, 2560]. routes: [T, 10] int32 on the device; when `choose` the forward writes the top-10 of
    // the router's probabilities there, otherwise it uses them as given (the backward's recompute).
    bool forward(Blas& b, const float* r_in, float* r_out, int T, int* routes, bool choose, std::string& err);
    // dr_in [T, 4, 2560] written from dr_out, recomputing the forward with the given routes.
    bool backward(Blas& b, const float* r_in, const float* dr_out, float* dr_in, int T, const int* routes,
                  std::string& err);

private:
    // defer_experts: stop after the router weights and the shared expert (y2 = the shared part only, ye and r_out not
    // written): the backward then runs the routed experts' forward and backward in one pass.
    bool forward_impl(Blas& b, const float* r_in, float* r_out, int T, int* routes, bool choose, bool defer_experts,
                      std::string& err);
    struct Impl;
    int layer_;
    std::unique_ptr<Impl> m_;
};

// The output head: z = rms(r) (4 gains), gate from the hyper-connection down/up, h = mean_h z sigmoid(gate),
// logits = q8(h) output^T for rows [lo, lo + n) only, the output matrix decoded `block` rows at a time.
class TrainHead {
public:
    explicit TrainHead(const TensorSet& tensors);
    ~TrainHead();
    bool decode(std::string& err);   // the small matrices (the output matrix stays packed)
    void release();
    int vocab() const;
    // logits [n, vocab] for rows lo..lo+n-1 of r [T, 4, 2560].
    bool forward(Blas& b, const float* r, int T, int lo, int n, float* logits, std::string& err);
    // dr [T, 4, 2560] written (zero outside the rows' influence) from dlogits [n, vocab] of the same rows.
    bool backward(Blas& b, const float* r, int T, int lo, int n, const float* dlogits, float* dr, std::string& err);
    int block_rows = 8192;
    // true: decode the whole output matrix once (float32, about 2.5 GB on the device) and reuse it on every pass,
    // instead of decoding block by block each time. The same block matmuls run; logits and gradients are identical.
    bool keep_output = false;

private:
    bool hidden(Blas& b, const float* r, int T, int lo, int n, std::string& err);
    const float* output_matrix(std::string& err);
    struct Impl;
    std::unique_ptr<Impl> m_;
};

}  // namespace qe::train
