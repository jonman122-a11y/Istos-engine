// The MTP draft layer: the model's own multi-token-prediction layer, used to guess the next few tokens so that a
// verify window can check several at once. Cell i pairs the main model's final residual at position i with the
// token at position i + 1; its output predicts the token at position i + 2, and its own residual feeds the next
// draft step.
//
//   e = fc_embedding(rms(embed(tok)))        h = fc_hidden per stream(rms(R))
//   R = h + e -> attention hyper-connection -> attention over its own K/V (dense, last `window` cells)
//     -> MLP hyper-connection -> MoE (512 experts in VRAM, top-10, shared expert) -> write -> final mixer -> head
//
// The kernel sequence follows Strata's core/mtp.cpp (record_front / record_rest / the round and step graphs), on
// the runtime files its tools/mtp_rt.py writes (dense.txt, dense.bin, experts.bin, draft_vocab.bin). The engine's
// own parts: the state layout, plain launches on the caller's stream, and a synchronous chain. A draft only decides
// what a verify window checks; every emitted token comes from the main model.
#pragma once

#include <cstdint>
#include <memory>
#include <string>

namespace strata::core {
struct ModelGeometry;
class NativeEmbed;
class NativeHead;
}  // namespace strata::core
namespace strata::prefill {
class Gemm;
}

namespace qe::model {

class MtpDraft {
public:
    // max_cells: the context capacity (as the main layers' K/V); max_t: the largest verify window. stream: the
    // CUDA stream every launch goes to (the replay's own, so a round is ordered after the window it reads).
    static std::unique_ptr<MtpDraft> create(const std::string& rt_dir, const strata::core::ModelGeometry& g,
                                            const strata::core::NativeEmbed* embed, const strata::core::NativeHead* head,
                                            int64_t max_cells, int max_t, void* stream, std::string& err);
    ~MtpDraft();
    MtpDraft(const MtpDraft&) = delete;
    MtpDraft& operator=(const MtpDraft&) = delete;

    // Cells [cell0, cell0 + n) of a prompt: R_rows (device, n rows of hc * n_embd: the main model's final residual
    // at each position), next_tokens[t] = the token at position cell0 + t + 1. Appends the cells' K/V. n <= max_t.
    bool prefill(const float* R_rows, const int32_t* next_tokens, int n, int64_t cell0, std::string& err);

    // prefill() for a whole prompt chunk of T cells in one pass, with the prompt path's kernels and products. The cells
    // differ from prefill()'s by rounding, as the main layers' do between chunks and windows. The buffers are the prompt
    // workspace's, for T rows each, which nothing reads once the chunk's last layer is done. R holds R_rows and is
    // overwritten; the 16-bit ones hold half floats, lo16 BF16. Not in ring mode: a chunk can be longer than the ring.
    struct PromptRows {
        float *R, *emb, *val, *gated, *rs, *lo, *mixed, *k, *v;
        uint16_t *emb16, *x16, *lo16, *mixed16;
        int32_t* tok;
    };
    bool prefill_chunk(strata::prefill::Gemm& gm, const PromptRows& b, const int32_t* next_tokens, int T, int64_t cell0,
                       std::string& err);

    // One round after a verify window at position p whose first a + 1 rows were kept: the catch-up over cells
    // p .. p + T - 1 (R_rows and tokens as in prefill; tokens[t] = the window's pick at row t), then the chain from
    // row a: drafts[j] guesses the token at position p + a + 2 + j. Stops after max_steps drafts or after the first
    // draft whose probability is below min_p. n: the drafts made.
    bool draft(const float* R_rows, int T, const int32_t* tokens, int64_t p, int a, int max_steps, float min_p,
               int32_t* drafts, float* probs, int& n, std::string& err);

    // draft()'s round and fixed-depth chain with the inputs already on the device (device-side acceptance): picks
    // (device, T rows) and a_dev (the accepted row, device) as from accept_window. The catch-up covers all T rows (the
    // cells past p + a get the unkept rows' K/V, which the next round overwrites before any read, as the chain's own
    // cells), so the round's graph is keyed by T and the host needs neither a nor a wait. max_steps drafts, no min_p
    // (the caller checks that p + T - 1 + max_steps stays inside the capacity). Nothing waits: draft_read() after the
    // stream has passed the round returns the drafts.
    bool draft_dev(const float* R_rows, int T, const int32_t* picks, const int32_t* a_dev, int64_t p, int max_steps, std::string& err);
    void draft_read(int32_t* drafts, float* probs, int& n) const;

    uint64_t vram_bytes() const;
    int max_t() const;
    bool ring_active() const;

    // Forget the old sequence. In ring mode, subsequent writes must start at position 0 and advance in order.
    // This does not clear the storage: every visible cell is rewritten before it can be read by the new sequence.
    void reset();

private:
    MtpDraft();
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace qe::model
