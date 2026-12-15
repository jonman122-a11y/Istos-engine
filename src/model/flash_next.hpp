// The Qwen3.8-Flash-Next (GGUF architecture qwen4exp) family module: geometry from the GGUF's own metadata, and the
// tensors each layer kind needs, checked against the format registry. The tensor names and the per-kind lists follow
// what Strata's verify window reads (src/core/verify.cpp record_window, speed-v2 78c1fda0), so the M0/M1 layer graph
// has every weight it uses resolved here before any GPU work starts.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "strata/core/geometry.hpp"
#include "model/trellis_pack.hpp"

namespace strata { class GgufFile; }

namespace qe::model {

enum class LayerKind { Gdn, Attention };

struct TensorRef {
    std::string name;                 // full GGUF name
    int32_t type = -1;                // ggml type id
    std::vector<uint64_t> shape;      // GGUF order (dim 0 fastest)
    uint64_t file_offset = 0;         // absolute offset of the data in the file
    uint64_t bytes = 0;               // payload bytes (from the registry's block geometry)
    const uint8_t* data = nullptr;    // mapped bytes
};

struct ExpertFormat {
    int32_t gate_up_type = -1, down_type = -1;
    int64_t n_embd = 0, n_ff = 0, n_expert = 0;
    uint64_t gate_bytes = 0, up_bytes = 0, down_bytes = 0;   // one expert's slice of each role
    // a trellis layer's slot: its largest complete expert (a mixed pack's three largest segments can come from three
    // different experts, so their sum overstates the slot); 0: the sum of the roles
    uint64_t slot_bytes = 0;
    // the served (GGUF) expert's bytes, kept when a trellis layer overrides the sizes above: the unit of the
    // --expert-cache slots, so attaching a pack does not change the cache's byte budget (engine/strata_residency.cpp)
    uint64_t served_bytes = 0;
    uint64_t blob_bytes() const { return slot_bytes ? slot_bytes : gate_bytes + up_bytes + down_bytes; }
};

struct LayerTensors {
    int layer = -1;
    LayerKind kind = LayerKind::Gdn;
    std::vector<std::pair<std::string, TensorRef>> by_suffix;   // "attn_qkv.weight" -> ref
    ExpertFormat experts;
    const TrellisLayer* trellis = nullptr;   // the layer's experts in the packed trellis format (GPU only)
    const TensorRef* get(std::string_view suffix) const;
};

// One expert's blob size: the layer's (served formats), or the expert's own (a mixed trellis pack). Slots are sized
// by lt.experts.blob_bytes(), an upper bound of every expert's.
inline size_t expert_bytes(const LayerTensors& lt, int expert) {
    return lt.trellis != nullptr ? lt.trellis->blob_bytes(expert) : (size_t) lt.experts.blob_bytes();
}

// The suffixes (after "blk.<L>.") the layer graph reads, per kind (routed experts included).
const std::vector<std::string_view>& required_suffixes(LayerKind kind);

class FlashNextModel {
public:
    ~FlashNextModel();
    // Maps the main GGUF shard read-only and reads its geometry (refuses another architecture or shape).
    static std::unique_ptr<FlashNextModel> open(const std::string& gguf_path, std::string& err);

    const strata::core::ModelGeometry& geometry() const { return g_; }
    LayerKind kind(int layer) const;
    // The routed experts of these layers come from a requantisation run's stacked trellis files
    // (<dir>/L<layer>-{gate,up,down}.qtrl1e) instead of the GGUF's tensors. Their format ids are
    // kTrellisTypeBase + k; they have no CPU routine.
    bool attach_trellis(const std::string& dir, const std::vector<int>& layers, std::string& err);
    // Every tensor the layer graph needs, present, of a type the registry knows, with the expected shapes.
    bool layer(int layer, LayerTensors& out, std::string& err) const;
    // One routed expert's native blob, [gate rows | up rows | down rows] (Strata's native blob layout).
    bool expert_blob(const LayerTensors& lt, int expert, std::vector<uint8_t>& blob, std::string& err) const;
    // the same bytes into dst (lt.experts.blob_bytes() of them)
    bool expert_blob_to(const LayerTensors& lt, int expert, uint8_t* dst, std::string& err) const;
    // Asks the OS to read the three slices of `n` experts of a layer into its file cache in one request each
    // (Windows: PrefetchVirtualMemory; elsewhere a no-op). A first read through page faults costs about 4 ms
    // an expert (MEASURED); after this it is a copy from the cache.
    void prefetch_experts(const LayerTensors& lt, const int* experts, int n) const;
    // The same bytes as expert_blob_to, read with ReadFile at the slices' file offsets (a handle per calling
    // thread) instead of copied out of the mapping: no page faults on the mapping. Falls back to the copy for a
    // trellis layer or when the file cannot be read.
    bool expert_blob_read(const LayerTensors& lt, int expert, uint8_t* dst, std::string& err) const;
    // one projection's slice (0 gate, 1 up, 2 down) of a served expert, read as expert_blob_read reads it, into its
    // place in the contiguous blob at dst_blob (QE_LOOKAHEAD_DEMAND: the three slices on three threads)
    bool expert_blob_read_part(const LayerTensors& lt, int expert, int part, uint8_t* dst_blob, std::string& err) const;
    // Reads one byte of every page of those experts' slices, so the pages are in this process's working set.
    void touch_experts(const LayerTensors& lt, const int* experts, int n) const;
    const std::string& path() const;

private:
    FlashNextModel() = default;
    std::unique_ptr<strata::GgufFile> f_;
    strata::core::ModelGeometry g_;
    std::vector<std::unique_ptr<TrellisLayer>> trellis_;   // by layer; null: the GGUF's experts
};

}  // namespace qe::model
