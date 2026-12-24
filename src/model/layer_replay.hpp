// M0: forward_layer for one Flash-Next layer on the GPU, from a captured residual, with the vendored Strata kernels.
//
// What it is: a token-by-token replay (verify windows of one token, each committing itself) of Strata's verify-window
// layer sequence (src/core/verify.cpp record_window, speed-v2 78c1fda0): the hyper-connection read, the GDN or the
// QSA mixer, the FFN-side read that folds in the mixer's write, the router, the shared expert, the routed experts and
// the combine, then the residual write. Weights are loaded by Strata's own loaders (WeightTable from the pack,
// NativeDense from the GGUF), so every kernel sees the engine form it sees in Strata.
//
// Known differences from Strata's SCORE capture path (why M0 has a tolerance gate and M1 is a separate bitwise gate):
//  - Strata's SCORE windows hold several tokens (multi-row kernels and their own reductions); this replays one token
//    per window. Window shapes must match Strata's for M1.
//  - Routed experts: ReplayConfig::experts chooses. Strata computes VRAM-cache hits and the PCIe share on the GPU
//    (Q8_1 activations), the other misses on the CPU (Q8_K), and skips missed tail experts; the Strata mode follows
//    that rule for one-token windows, given the residency sets.
//  - Router and combine use the multi-row kernels with one row (Strata's one-token windows take layer.cpp's per-token
//    calls, which are not vendored).
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "hooks/watcher.hpp"
#include "model/step_routing.hpp"

namespace qe::model {

class FlashNextModel;

struct ReplayConfig {
    std::string pack_dir;                    // --pack
    std::vector<std::string> gguf_shards;    // the model's shards (--native and its siblings, as Strata finds them)
    int layer_lo = 0, layer_hi = 0;          // layers [lo, hi) whose dense weights to upload
    int64_t max_positions = 8192;            // KV / indexer capacity per sequence
    bool full_model = false;                 // also the embedding, the layer-1 PLE and the output head (all layers)
    std::string ple_gguf;                    // --ple-gguf (full model)
    std::string mtp_dir;                     // --mtp: the draft layer's runtime files (full model); empty: no drafts
    std::string dflash2_dir;                 // --dflash2: optional Qwen4 block drafter, mutually exclusive with MTP
    int mtp_max_t = 4;                       // the largest drafted window (--spec)
    int pool_workers = 0;                    // --pool-workers: the CPU expert pool's workers (0: every physical core but one)

    // Who computes a routed expert.
    //   Cpu    every expert on the CPU (ggml's lone-token dot, Q8_K activations)
    //   Gpu    every expert on the GPU (Strata's grouped kernels, Q8_1 activations)
    //   F64    diagnostic: float64 on dequantized weights
    //   Strata Strata's own rule for a one-token window with pinned placement (expert_source.cpp
    //          expert_pool_dispatch_multi): experts in `gpu_set` on the GPU; a missed expert at routing rank >=
    //          tail_rank contributes zero (the route tail skip); of the remaining misses the last
    //          (n * pcie_num) >> 8 in routing order go to the GPU if they are in `ram_set` (the PCIe share), the
    //          rest to the CPU.
    enum class Experts { Cpu, Gpu, F64, Strata } experts = Experts::Cpu;
    // Only a serving launcher may opt into fitting the three expert tiers.
    // A zero host allowance still permits reads from the model file.
    int64_t spill_host_bytes = -1;
    std::vector<uint8_t> gpu_set, ram_set;   // [n_layers * n_expert] flags (Strata mode)
    // QE_SKIP_LOGICAL: the default rule's initial VRAM set (every expert at its layer's slot size), whatever placement
    // gpu_set uses; with the switch, the keep/skip and CPU/GPU decisions follow it (see layer_replay.cpp)
    std::vector<uint8_t> logical_set, logical_ram;
    std::vector<int32_t> rank;               // each (layer, expert)'s place in the startup ranking (QE_TRELLIS_LRU)
    int tail_rank = 7;                       // 0: no tail skip
    int pcie_num = 141;                             // Strata's pcie_frac 0.55 as a /256 numerator, rounded
    // The expert cache follows the traffic (the engine's own policy, not Strata's; it changes which device computes
    // an expert, so outputs differ from the fixed placement in the last bits): every adapt_every windows the
    // hottest experts outside the cache replace the coldest inside, at most adapt_swaps of them. 0: fixed.
    // An expert moves in when it was used adapt_min_use times and adapt_min_gain times more than the one it replaces
    // (uses fade by adapt_decay a round).
    int adapt_every = 0, adapt_swaps = 0;
    double adapt_decay = 0.97, adapt_min_use = 2.0, adapt_min_gain = 1.5;
};

// One pick from a head row with Strata's sampler (kernels/sampler.hpp): penalties -> top_k -> top_p -> min_p ->
// temperature -> pick, the draw keyed by (seed, counter).
struct PickSpec {
    bool greedy = false;
    float temperature = 0.0f, top_p = 1.0f, min_p = 0.0f;
    int top_k = 20;
    int penalty_last_n = 0;
    float penalty_repeat = 1.0f, penalty_freq = 0.0f, penalty_present = 0.0f;
    uint64_t seed = 0, counter = 0;
    const std::vector<float>* logit_bias = nullptr;   // [n_vocab], -inf bans; uploaded when it changes
};

// The running state of a sequence at one position (conversation checkpoints, model_backend.cpp): every GDN layer's
// recurrence and conv history, every QSA layer's indexer tail, dead row and block position, and the PLE history,
// copied to pinned host memory. These describe "everything so far" and cannot be rewound; the K/V cells and pooled
// indexer rows are positional (written once per position, read only by later ones), so a checkpoint at position p is
// valid while cells [0, p) still hold the tokens it was taken after. The draft layer's own state is not in it: drafts
// are verified, so at worst fewer are accepted after a restore.
// A parked conversation (Strata's conversation cache) adds the positional cells [kv_from, kv_to) to it: every QSA
// layer's K/V codes and scales and the pooled indexer rows of the blocks they touch, so the snapshot is good
// again once cells [0, kv_from) hold its prefix, even after another conversation overwrote the cells past it.
struct StateSnapshot {
    void* host = nullptr;   // cudaMallocHost, kept for reuse
    size_t bytes = 0;       // the running state, then (kv_to > kv_from) the cells
    size_t state = 0;       // the running state's share of `bytes`
    int64_t kv_from = 0, kv_to = 0;
    uint8_t kv_format = 0;  // the versioned target cache encoding, including its rotation convention
    int32_t ple_prev[2] = {-1, -1};
    StateSnapshot() = default;
    StateSnapshot(const StateSnapshot&) = delete;
    StateSnapshot& operator=(const StateSnapshot&) = delete;
    StateSnapshot(StateSnapshot&& o) noexcept
        : host(o.host), bytes(o.bytes), state(o.state), kv_from(o.kv_from), kv_to(o.kv_to), kv_format(o.kv_format) {
        ple_prev[0] = o.ple_prev[0]; ple_prev[1] = o.ple_prev[1]; o.host = nullptr; o.bytes = 0;
    }
    StateSnapshot& operator=(StateSnapshot&& o) noexcept;
    ~StateSnapshot();
};

class GpuLayerReplay {
public:
    ~GpuLayerReplay();
    // Loads the pack arena and the native projections for layers [lo, hi), sets Strata's --native kernel switches,
    // allocates per-layer state and scratch. `model` supplies the routed experts (mapped GGUF).
    static std::unique_ptr<GpuLayerReplay> create(const ReplayConfig& cfg, const FlashNextModel& model, std::string& err);

    // Fresh sequence: zero every layer's GDN state / conv history, K/V cache and indexer state.
    bool reset(std::string& err);
    // The running state now (after the last committed position) into `snap` / back from it. load_state resets the
    // host-side window bookkeeping as reset() does. A parked snapshot also restores cells [kv_from, kv_to).
    // The caller guarantees the earlier cells still hold their tokens, and feeds positions from the snapshot.
    // kv_bytes(from, to) includes the exact set of pooled index rows touched by these cells.
    size_t state_bytes() const;
    size_t kv_bytes(int64_t from, int64_t to) const;
    bool save_state(StateSnapshot& snap, std::string& err, int64_t kv_from = 0, int64_t kv_to = 0);
    bool load_state(const StateSnapshot& snap, std::string& err);
    // Diagnostic (QE_DUMP_STATE): the byte sizes of save_state's pieces in order, the running state's or (cells) the
    // cells [from, to)'s.
    std::vector<size_t> piece_sizes(bool cells, int64_t from = 0, int64_t to = 0) const {
        std::vector<size_t> v;
        for (const auto& pc : cells ? cell_pieces(from, to) : running_pieces()) v.push_back(pc.second);
        return v;
    }
    // One position through `layer`: in = the residual after layer-1 ([hc * n_embd], the full write applied),
    // out = the residual after `layer`. Positions must be fed in order from 0 after reset().
    bool step(int layer, const float* in, int64_t pos, float* out, std::string& err);
    // A window of T consecutive positions (T <= 8): the tokens run one by one up to the router, then the window's
    // routed experts are planned together (Strata plans per verify window), then each token finishes.
    // in == nullptr: continue from the previous step_window call of layer-1 on the same window, folding its pending
    // residual write into this layer's read as Strata does (bit-exact chaining; a captured residual is the
    // materialised write, which rounds differently by an ulp from the folded one).
    bool step_window(int layer, const float* in, int64_t pos0, int T, float* out, std::string& err);
    // The whole model on one window of T <= 8 consecutive tokens from position pos0 (teacher forced): embeddings,
    // 48 layers chained through the pending writes, the PLE at layer 1, the head. logits: [T][n_vocab]. With
    // cap, the residual after each of cap_layers is appended to (*cap)[j] (T rows of hc * n_embd); with mid beside cap, the
    // residual between these layers' mixer and experts to (*mid)[j] (mid alone is refused). No layer waits for them, and the
    // scores are the same bits.
    // embd_rows (optional): per token of the window, a host row of n_embd floats that replaces the token's embedding
    // (an image cell), or nullptr.
    bool forward_window(const int32_t* tokens, int64_t pos0, int T, float* logits, const std::vector<int>& cap_layers,
                        std::vector<std::vector<float>>* cap, std::string& err, const float* const* embd_rows = nullptr,
                        std::vector<std::vector<float>>* mid = nullptr);
    // A window that w watches (hooks/watcher.hpp), from w.first_layer on, committed whole. For measuring only: layer by layer, no
    // recorded graphs, a wait wherever w looks. The residual is written out after every layer, so that a layer that starts
    // from a kept residual gives the same bits as one that was reached from the start. first_layer > 0: the layers before it
    // are not run and their state is not valid until the next reset().
    bool watch_window(const int32_t* tokens, int64_t pos0, int T, float* logits, hooks::Watcher& w, std::string& err);
    // Which experts every token of a window took, in every layer, with which weights, and who computed them
    // (step_routing.hpp). keep_routing(true): every forward_window from now on leaves them behind; routing() is the last
    // window's, until the next one or a step_window of its own starts (with set_defer_head_wait: once fused_tail_read has
    // returned), and empty after a window that failed. The scores are the same bits either way, and no layer waits for it;
    // turning it on or off drops the recorded graphs, so leave it as it is during a run. The batched prompt path
    // (prompt_chunk) keeps no routing: read the prompt in windows where it matters.
    bool keep_routing(bool on, std::string& err);
    StepRouting routing() const;
    // The tokens the next forward_window will start with, as soon as they are known: their PLE rows are read meanwhile.
    void expect(const int32_t* tokens, int n);
    // The last step failed only because the processor was held up for more than a second while the card waited for it
    // (QE_SPLIT_AHEAD). The sequence is lost, the engine is not: after reset() it goes on, for a while layer by layer.
    bool stalled() const;
    // The vision path's rotary positions (kernels/mrope.hpp): every rope kernel reads a cell's (t, h, w) from a device
    // table. thw: 3 ints per cell for max_positions + 64 cells; nullptr sets the identity (t = h = w = cell), which
    // gives the same bits as no table.
    bool set_cell_positions(const std::vector<int32_t>* thw, std::string& err);
    int64_t position_cells() const;
    // A window of two or more tokens leaves the recurrent state where it was; commit(n) advances it by the window's
    // first n rows (the rows that are kept). forward_window() commits the whole window itself unless
    // set_defer_commit(true): then the caller decides how many rows to keep (drafted rows that were rejected are
    // not). step_window() callers commit after the window's last layer.
    bool commit(int n_keep, std::string& err);
    // The batched prompt path: a chunk of T consecutive prompt tokens from position pos0 through every layer at
    // once (the engine's own scheduler on Strata's prompt kernels: FP16 matrix products for the dense parts, the
    // quantised expert products in groups; every routed expert on the GPU). It advances the same state the
    // windows use, so decode continues from it. The arithmetic differs from a verify window's (activations
    // rounded to 16 bits), so it is for reading prompts, not for SCORE. next_tokens[t] = the token at
    // pos0 + t + 1 (the draft layer's cells; ignored without one). prompt_chunk_max(): the largest T, 0 when the
    // path is not available (a format without a batch kernel, an active adapter). follow = how many tokens after
    // tokens[T - 1] the next chunk will hold (0: none, or not known): their rows of the per-token table are read from
    // the SSD while this chunk is on the GPU (QE_PLE_AHEAD=0: every chunk reads its own before it starts).
    int prompt_chunk_max() const;
    // prompt_begin(n): sizes the prompt path's workspace for a read of n tokens and returns the chunk to use (0: no
    // chunk fits beside QE_PROMPT_KEEP_FREE_MIB of free VRAM, read in windows; -1: an error in err).
    int prompt_begin(int64_t n, std::string& err, int64_t start = 0);
    // prompt_end frees the buffers, except small ones (QE_PROMPT_KEEP_TOKENS: the next short read takes them), and gives
    // back what the read borrowed of the expert cache (QE_PROMPT_LOAN_MIB)
    bool prompt_end(std::string& err);
    bool prompt_chunk(const int32_t* tokens, const int32_t* next_tokens, int64_t pos0, int T, std::string& err, int follow = 0);
    bool draft_ready() const;
    bool mtp_ring_active() const;
    const char* kv_encoding() const;
    int64_t initial_expert_count() const;
    int64_t initial_host_count() const;
    bool dflash2_ready() const;
    // Catch up the MTP cells with final residuals and next tokens. DFlash2 consumes its five target taps in commit().
    bool mtp_prefill(int T, const int32_t* next_tokens, int64_t cell0, std::string& err);
    // Propose tokens after the last verified pick tokens[a] at p+a+1. Only MTP returns per-token probabilities.
    bool propose_drafts(int T, const int32_t* tokens, int64_t p, int a, int max_steps, float min_p, int32_t* drafts,
                        float* probs, int& n, std::string& err);
    void set_defer_commit(bool on);
    // set_head_picks(true): forward_window leaves the logits on the device (its logits argument is not written) and
    // keeps each row's greedy pick (ties to the lowest id, as argmax_rows / sample_tokens) and a non-finite flag:
    // head_pick(t), head_row_finite(t) after the window. The sampler (pick) still reads the device logits.
    bool set_head_picks(bool on, std::string& err);
    // set_head_split(k) (QE_HEAD_SPLIT=1 or shadow; Hermes E2, head_split.hpp): decode windows of up to 3 rows with head
    // picks on take the split head with cut k (1..20; 0 off). Set it only when the picks need nothing beyond each row's
    // top k: greedy (k 1), or a top-k sampler with no penalties, bias or min-p. Turning it off prints the shadow counts.
    void set_head_split(int k);
    int32_t head_pick(int t) const;
    bool head_row_finite(int t) const;
    // QE_PROFILE=1: host time per phase since the last call (empty when profiling is off). QE_PROFILE=2 also
    // waits for the device at each phase boundary, so device time lands in the phase that queued it.
    std::string profile_report();
    int64_t n_vocab() const;
    // Residual-LoRA branches (Strata's SRLORA01: x += B (scale * (A x)) on the hc * n_embd residual after a layer's
    // write). upload: a [rank][n], b [n][rank]; returns a handle >= 0 or -1 with `err`. activate(-1): none.
    int adapter_upload(const std::vector<float>& a, const std::vector<float>& b, int n, int rank, int layer, float scale,
                       std::string& err);
    void adapter_free(int handle);
    bool adapter_activate(int handle, std::string& err);
    // The token for row `row` of the last forward_window's logits. `history`: the tokens the pick follows, most
    // recent last (only with penalties; at most 4096 are used, as Strata caps the window).
    bool pick(int row, const PickSpec& spec, const std::vector<int32_t>& history, int32_t& token, std::string& err);
    // QE_DEV_SAMPLE: pick(t) for every row t < T of the head's last window in ONE sampler launch and one read-back. Row t
    // draws with counter spec.counter + t (the sampler adds the row) and the penalty history `history` followed by
    // window[0..t], exactly the per-row calls' (counter p + t, history up to and including window[t]).
    // wait == false: the picks stay on the device (fused_tail reads them); out is not written, nothing waits.
    bool pick_rows(int T, const PickSpec& spec, const std::vector<int32_t>& history, const int32_t* window, int32_t* out,
                   std::string& err, bool wait = true);
    // Device-side acceptance (Athena's engine kernel comparison #1; QE_DEV_ACCEPT=1). set_defer_head_wait(true): a
    // window run as the full-window graph (window_full()) returns without waiting for the head. fused_tail then
    // queues, behind it, the accept count from the window's tokens and the picks (the head's greedy picks, or
    // pick_rows(wait = false)'s), the commit of the kept rows, and the MTP round and chain on the device's values;
    // fused_tail_read waits ONCE and returns a, the picks and the drafts. The same commit and drafts as the host
    // path (commit(a + 1), propose_drafts); the draft round's catch-up spans all T rows (see MtpDraft::draft_dev).
    void set_defer_head_wait(bool on);
    bool window_full() const;
    bool fused_tail(int T, bool sampled, int eos0, int eos1, int limit, int max_steps, std::string& err);
    bool fused_tail_read(int& a, int32_t* picks, int32_t* drafts, float* probs, int& n, std::string& err);
    // How many routed entries each device computed so far (for the run log).
    std::string expert_counts() const;

private:
    GpuLayerReplay() = default;
    bool front(int layer, const float* in, int64_t pos, float* hx, int32_t* hid, std::string& err, int phase = 0,
               int pend_t = 0);
    bool attn_window(int layer, int n, int64_t pos0, std::string& err, int input_q8 = 0);
    // part: 1 the host side (uploads from host memory, host bookkeeping, the head's wait), 2 the device launches
    // (capturable), 3 both in the original order. forward_window's full-window graph runs part 1 before its launch
    // and captures part 2.
    bool embed_window(const int32_t* tokens, int T, std::string& err, const float* const* embd_rows, int part = 3);
    // block: the host half (part 1) writes into this page-locked image of the window's inputs, which the caller copies
    bool ple_window(const int32_t* tokens, uint32_t* rows, int T, std::string& err, int part = 3, uint8_t* block = nullptr);
    bool head_window(int T, float* logits, std::string& err, int part = 3);
    void decide(int layer, const int32_t* hid, int T, int* kind);
    bool step_tables(int64_t pos0, int T, std::string& err);
    bool send_inputs(int T, std::string& err);
    bool serve_layer(int layer, int T, std::string& err);
    int split_ahead(const int32_t* tokens, int64_t pos0, int T, float* logits, std::string& err);
    bool cpu_rows(int layer, const int32_t* hid, const int* kind, const float* xs, int T, float* rows, std::string& err);
    // a trellis layer's CPU rows (experts/trellis_cpu.hpp), the GPU trellis kernel's arithmetic on the engine's pool
    bool trellis_cpu_rows(int layer, const int32_t* hid, const int* kind, const float* xs, int T, float* rows, std::string& err);
    bool back(int layer, int t, float* out, std::string& err);
    bool shared_expert(int layer, std::string& err, bool x_q8 = false, bool gate_done = false);
    bool gdn_window(int layer, int n, std::string& err, int input_q8 = 0);
    bool window_tables(int64_t pos0, int n, std::string& err, uint8_t* block = nullptr);
    struct Impl;
    std::vector<std::pair<void*, size_t>> running_pieces() const;   // the StateSnapshot pieces, in order
    std::vector<std::pair<void*, size_t>> cell_pieces(int64_t from, int64_t to) const;   // the parked cells' pieces
    std::unique_ptr<Impl> p_;
};

}  // namespace qe::model
