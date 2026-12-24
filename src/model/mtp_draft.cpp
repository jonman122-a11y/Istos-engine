// The MTP draft layer (see mtp_draft.hpp). Kernel sequence after Strata's core/mtp.cpp (MIT, Niko1221 and the
// Strata contributors): record_front (mtp.cpp:875), record_rest (:995), the round (:1265) and the chain step (:1315).
#include "model/mtp_draft.hpp"
#include "model/attn_fast.hpp"
#include "model/device_plan.hpp"
#include "model/mtp_cache_layout.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <fstream>
#include <limits>
#include <sstream>
#include <vector>

#include "strata/core/geometry.hpp"
#include "strata/core/native_head.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/gr.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/rope.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/kernels.hpp"

// declared in Strata headers the engine does not vendor (core/expert_source.hpp, core/layer.hpp); defined in the
// vendored s2_expert_grouped.cu and shared_expert.cu
namespace strata::kernels {
uint64_t moe_hit_grouped_scratch_bytes(int64_t n_hits, int64_t n_embd, int64_t n_ff);
uint64_t shared_expert_scratch_bytes(int64_t n_ff);
}  // namespace strata::kernels

namespace qe::model {

namespace sk = strata::kernels;

namespace {
constexpr float EPS = 1e-6f;
constexpr int kQ8_0 = 8;   // GGML_TYPE_Q8_0

bool read_file(const std::string& path, std::vector<uint8_t>& out) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    bool ok = _fseeki64(f, 0, SEEK_END) == 0;
    const long long n = ok ? _ftelli64(f) : -1;
    ok = ok && n >= 0 && _fseeki64(f, 0, SEEK_SET) == 0;
    if (ok) {
        out.resize((size_t) n);
        ok = n == 0 || std::fread(out.data(), 1, (size_t) n, f) == (size_t) n;
    }
    std::fclose(f);
    return ok;
}
}  // namespace

struct MtpDraft::Impl {
    strata::core::ModelGeometry g;
    const strata::core::NativeEmbed* embed = nullptr;
    const strata::core::NativeHead* head = nullptr;
    sk::QsaShapes s;
    cudaStream_t cs = nullptr;
    int max_t = 0;
    int64_t max_cells = 0, window = 0, cap = 0, n_vocab = 0, n_dvocab = 0;
    uint64_t vram = 0;
    std::vector<void*> owned;   // every device allocation

    struct Tensor { std::string name, kind; int64_t rows = 0, cols = 0; uint64_t off = 0, bytes = 0; };
    std::vector<Tensor> tensors;
    uint8_t *dense = nullptr, *experts = nullptr, *dhead = nullptr;
    int32_t* dvocab = nullptr;

    // The layer's own int8 K/V. The table maps logical pages to a bounded physical ring when requested.
    int8_t *k_q = nullptr, *v_q = nullptr;
    uint16_t *k_scale = nullptr, *v_scale = nullptr;
    int32_t* page_table = nullptr;
    MtpCacheLayout cache{};
    int64_t committed_cells = 0;

    bool check_ring_cursor(int64_t cell0, std::string& err) const {
        if (!cache.ring_active() || cell0 == committed_cells) return true;
        err = "mtp ring: noncontiguous write at " + std::to_string(cell0) +
              " (expected " + std::to_string(committed_cells) + "); reset and replay the prompt";
        return false;
    }

    // inputs and scratch (max_t rows unless noted)
    int32_t *tok = nullptr, *step = nullptr, *pos = nullptr, *row = nullptr, *ident = nullptr, *ids = nullptr, *out_ids = nullptr;
    int32_t *out = nullptr, *hit_slot = nullptr, *hit_dst = nullptr, *grp_start = nullptr, *grp_counts = nullptr;
    unsigned long long* grp_ptr = nullptr;
    float *Rin = nullptr, *R = nullptr, *emb = nullptr, *en = nullptr, *e2 = nullptr, *hn = nullptr, *h2 = nullptr;
    float *mixed = nullptr, *inj = nullptr, *inj2 = nullptr, *lo = nullptr, *rs = nullptr, *bo = nullptr, *xn = nullptr;
    float *qfull = nullptr, *qcur = nullptr, *kcur = nullptr, *vcur = nullptr, *attn = nullptr, *attn32 = nullptr;
    float *attn_scratch = nullptr, *logits = nullptr, *w = nullptr, *shared = nullptr, *parts = nullptr, *y = nullptr;
    float *sample = nullptr, *hit_xs = nullptr, *sh_scratch = nullptr, *head_logits = nullptr, *probs = nullptr;
    float *out_p = nullptr, *dummy_inj = nullptr;
    uint8_t *xq = nullptr, *hit_xq = nullptr, *hit_scratch = nullptr, *arg_scratch = nullptr, *top_scratch = nullptr;
    uint16_t* x_bf16 = nullptr;

    template <class T>
    T* take(uint64_t count, std::string& err, bool zero = true) {
        void* p = nullptr;
        const size_t bytes = (size_t) std::max<uint64_t>(count * sizeof(T), 16);
        if (cudaMalloc(&p, bytes) != cudaSuccess) {
            if (err.empty()) err = "mtp: no VRAM for the draft layer (" + std::to_string(bytes >> 20) + " MiB)";
            (void) cudaGetLastError();
            return nullptr;
        }
        if (zero) cudaMemset(p, 0, bytes);
        owned.push_back(p);
        vram += bytes;
        return (T*) p;
    }
    const Tensor* find(const char* name, const char* kind) const {
        for (const auto& t : tensors)
            if (t.name == name && t.kind == kind) return &t;
        return nullptr;
    }
    const float* f32(const char* name) const { const Tensor* t = find(name, "f32"); return t ? (const float*) (dense + t->off) : nullptr; }
    const uint16_t* bf16(const char* name) const { const Tensor* t = find(name, "bf16"); return t ? (const uint16_t*) (dense + t->off) : nullptr; }
    const void* q8(const char* name) const { const Tensor* t = find(name, "q8_0"); return t ? dense + t->off : nullptr; }

    // a dense-attention step record and the per-head positions of one cell (mtp.cpp:1547)
    void put(std::vector<int32_t>& hstep, std::vector<int32_t>& hpos, int r, int64_t cell) const {
        hstep[(size_t) r * 4 + 0] = (int32_t) cell;
        hstep[(size_t) r * 4 + 1] = (int32_t) (cell + 1);
        hstep[(size_t) r * 4 + 2] = (int32_t) ((cell + 1) / 4);
        hstep[(size_t) r * 4 + 3] = (int32_t) (cell + 1);
        for (int64_t h = 0; h < g.n_head; ++h) hpos[(size_t) r * (size_t) g.n_head + (size_t) h] = (int32_t) cell;
    }
    bool up(void* dst, const void* src, size_t bytes, std::string& err) {
        if (cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, cs) == cudaSuccess) return true;
        err = "mtp: an input upload failed";
        return false;
    }
    bool front(int T, int row0, std::string& err);
    bool rest(int step_row, std::string& err);

    // CUDA graphs of the round (per window size) and of each chain step (Strata's round_exec_ / step_exec_, mtp.cpp:753):
    // captured at the third use; a sequence that cannot be captured stays plain launches. QE_MTP_GRAPHS=0: none.
    // Each ends by copying its draft and probability into page-locked host memory (h_out / h_p).
    struct Graph { cudaGraphExec_t exec = nullptr; int seen = 0; bool failed = false; };
    Graph round_g[16], step_g[16];
    // QE_MTP_TIMING=1: device time of the round and the steps (events) against the host's wall time, every 100 drafts
    bool timing = false;
    cudaEvent_t tev[34] = {};
    double t_wall = 0, t_round = 0, t_steps = 0, t_lead = 0, t_front = 0, t_copy = 0, t_rest = 0;
    long t_calls = 0, t_nsteps = 0;
    bool graphs = true;
    int dev_steps = 0;   // draft_dev's drafts, for draft_read
    int32_t* h_out = nullptr;
    float* h_p = nullptr;
    template <class F>
    bool run(Graph& gr, F&& enqueue) {
        if (gr.exec != nullptr) return cudaGraphLaunch(gr.exec, cs) == cudaSuccess;
        if (!graphs || gr.failed || gr.seen < 2) { ++gr.seen; return enqueue(); }
        if (cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            gr.failed = true;
            (void) cudaGetLastError();
            return enqueue();
        }
        bool queued = false;
        try { queued = enqueue(); } catch (...) { queued = false; }
        cudaGraph_t graph = nullptr;
        const bool ended = cudaStreamEndCapture(cs, &graph) == cudaSuccess && graph != nullptr;
        if (queued && ended && cudaGraphInstantiate(&gr.exec, graph, 0) == cudaSuccess) {
            cudaGraphDestroy(graph);
            return cudaGraphLaunch(gr.exec, cs) == cudaSuccess;
        }
        if (graph != nullptr) cudaGraphDestroy(graph);
        gr.exec = nullptr;
        gr.failed = true;
        (void) cudaGetLastError();
        return enqueue();   // nothing ran during the capture
    }
};

MtpDraft::MtpDraft() : p_(new Impl) {}
MtpDraft::~MtpDraft() {
    if (!p_) return;
    if (p_->cs) cudaStreamSynchronize(p_->cs);
    for (auto* gs : {p_->round_g, p_->step_g})
        for (int i = 0; i < 16; ++i)
            if (gs[i].exec != nullptr) cudaGraphExecDestroy(gs[i].exec);
    if (p_->h_out) cudaFreeHost(p_->h_out);
    if (p_->h_p) cudaFreeHost(p_->h_p);
    for (void* p : p_->owned) cudaFree(p);
}
uint64_t MtpDraft::vram_bytes() const { return p_->vram; }
int MtpDraft::max_t() const { return p_->max_t; }
bool MtpDraft::ring_active() const { return p_->cache.ring_active(); }
void MtpDraft::reset() { p_->committed_cells = 0; }

std::unique_ptr<MtpDraft> MtpDraft::create(const std::string& rt_dir, const strata::core::ModelGeometry& g,
                                           const strata::core::NativeEmbed* embed, const strata::core::NativeHead* head,
                                           int64_t max_cells, int max_t, void* stream, std::string& err) {
    std::unique_ptr<MtpDraft> d(new MtpDraft);
    Impl& m = *d->p_;
    m.g = g;
    m.embed = embed;
    m.head = head;
    m.s = sk::qsa_real_shapes();
    m.cs = (cudaStream_t) stream;
    m.max_t = max_t;
    if (max_t < 1 || max_t > sk::kFusedGrMaxT) { err = "mtp: max_t out of range"; return nullptr; }
    if (max_cells < 1 || max_cells > std::numeric_limits<int32_t>::max() - (m.s.page_size - 1)) {
        err = "mtp: logical cell capacity out of range";
        return nullptr;
    }
    const char* ring_env = std::getenv("QE_MTP_RING");
    const bool ring_requested = ring_env && std::strcmp(ring_env, "1") == 0;
    m.cache = mtp_cache_layout(max_cells, max_t, m.s.page_size, ring_requested);
    m.max_cells = m.cache.logical_cells;
    if (!head || !head->loaded() || !embed) { err = "mtp: the draft layer needs the native head and embedding"; return nullptr; }
#if defined(QE_MODEL_QWEN4_35B)   // model area (Ares review 72): Qwen4's blk.40 nextn layer, tools/mtp/qwen4_mtp_rt.py
    if (!sk::native_router_topk_supported((int) g.n_expert, (int) g.n_expert_used)) { err = "mtp: no top-k router for this shape"; return nullptr; }
#else
    if (g.n_expert != 512 || g.n_expert_used != 10) { err = "mtp: the draft layer expects 512 experts, top 10"; return nullptr; }
#endif
    // ---- dense.txt / dense.bin
    {
        std::ifstream idx(rt_dir + "/dense.txt");
        if (!idx) { err = "mtp: cannot open " + rt_dir + "/dense.txt"; return nullptr; }
        std::string line;
        while (std::getline(idx, line)) {
            if (line.empty()) continue;
            std::istringstream is(line);
            Impl::Tensor t;
            is >> t.name >> t.kind >> t.rows >> t.cols >> t.off >> t.bytes;
            if (!is) { err = "mtp: malformed dense.txt line: " + line; return nullptr; }
            m.tensors.push_back(t);
        }
        std::vector<uint8_t> blob;
        if (!read_file(rt_dir + "/dense.bin", blob)) { err = "mtp: cannot read dense.bin"; return nullptr; }
        for (const auto& t : m.tensors)
            if (t.off + t.bytes > blob.size()) { err = "mtp: dense.bin is shorter than dense.txt says"; return nullptr; }
        m.dense = m.take<uint8_t>(blob.size(), err, false);
        if (!m.dense) return nullptr;
        cudaMemcpy(m.dense, blob.data(), blob.size(), cudaMemcpyHostToDevice);
    }
    const char* need_q8[] = {"fc_embedding.weight", "fc_hidden.weight", "self_attn.q_proj.weight", "self_attn.k_proj.weight",
                             "self_attn.v_proj.weight", "self_attn.o_proj.weight", "mlp.shared_expert.gate_proj.weight",
                             "mlp.shared_expert.up_proj.weight", "mlp.shared_expert.down_proj.weight"};
    for (const char* n : need_q8)
        if (!m.q8(n)) { err = std::string("mtp: ") + n + " is missing (q8_0)"; return nullptr; }
    const char* need_f32[] = {"pre_fc_norm_embedding.weight", "pre_fc_norm_hidden.weight", "self_attn.k_norm.weight",
                              "self_attn.q_norm.weight", "attn_hyper_connection.hc_norm.weight",
                              "mlp_hyper_connection.hc_norm.weight", "hyper_connection_mixer.hc_norm.weight"};
    for (const char* n : need_f32)
        if (!m.f32(n)) { err = std::string("mtp: ") + n + " is missing (f32)"; return nullptr; }
    const char* need_bf16[] = {"attn_hyper_connection.input_mix_weight_down.weight", "attn_hyper_connection.input_mix_weight_up.weight",
                               "attn_hyper_connection.block_inject_weight.weight", "mlp_hyper_connection.input_mix_weight_down.weight",
                               "mlp_hyper_connection.input_mix_weight_up.weight", "mlp_hyper_connection.block_inject_weight.weight",
                               "hyper_connection_mixer.input_mix_weight_down.weight", "hyper_connection_mixer.input_mix_weight_up.weight",
                               "mlp.gate.weight", "mlp.shared_expert_gate.weight"};
    for (const char* n : need_bf16)
        if (!m.bf16(n)) { err = std::string("mtp: ") + n + " is missing (bf16)"; return nullptr; }
    // ---- the 512 routed experts, one Q2_0 blob each
    {
        const uint64_t bytes = (uint64_t) g.n_expert * sk::cpu::BLOB;
        std::FILE* f = std::fopen((rt_dir + "/experts.bin").c_str(), "rb");
        if (!f) { err = "mtp: cannot open experts.bin"; return nullptr; }
        m.experts = m.take<uint8_t>(bytes, err, false);
        std::vector<uint8_t> chunk(64u << 20);
        bool ok = m.experts != nullptr;
        for (uint64_t off = 0; ok && off < bytes;) {
            const uint64_t n = std::min<uint64_t>(chunk.size(), bytes - off);
            ok = std::fread(chunk.data(), 1, (size_t) n, f) == (size_t) n &&
                 cudaMemcpy(m.experts + off, chunk.data(), (size_t) n, cudaMemcpyHostToDevice) == cudaSuccess;
            off += n;
        }
        std::fclose(f);
        if (!ok) { if (err.empty()) err = "mtp: experts.bin is truncated"; return nullptr; }
    }
    // ---- the draft head: the main head's rows for the tokens of draft_vocab.bin
    m.n_vocab = g.n_vocab;
    {
        std::vector<uint8_t> raw;
        // QE_MTP_DRAFT_VOCAB=<file> (default: <mtp dir>/draft_vocab.bin; Ares review 40): another shortlist of int32
        // token ids for the draft head, e.g. Strata's data/draft_vocab_en.bin (its first 40,525 ids). The verifier
        // still scores the full vocabulary; fewer rows change the draft's confidence denominator and so its stopping.
        const char* dv_env = std::getenv("QE_MTP_DRAFT_VOCAB");
        const std::string dv_path = (dv_env != nullptr && *dv_env) ? std::string(dv_env) : rt_dir + "/draft_vocab.bin";
        if (!read_file(dv_path, raw) || raw.size() < 4 || raw.size() % 4 != 0) {
            err = "mtp: cannot read " + dv_path;
            return nullptr;
        }
        if (dv_env != nullptr && *dv_env)
            std::fprintf(stderr, "istos: QE_MTP_DRAFT_VOCAB: draft head over %zu ids from %s\n", raw.size() / 4, dv_path.c_str());
        m.n_dvocab = (int64_t) (raw.size() / 4);
        const int64_t row_bytes = (int64_t) head->row_bytes();
        m.dvocab = m.take<int32_t>((uint64_t) m.n_dvocab, err, false);
        m.dhead = m.take<uint8_t>((uint64_t) (m.n_dvocab * row_bytes), err, false);
        if (!m.dvocab || !m.dhead) return nullptr;
        cudaMemcpy(m.dvocab, raw.data(), raw.size(), cudaMemcpyHostToDevice);
        try {
            sk::gather_rows((const uint8_t*) head->weights(), row_bytes, m.dvocab, m.n_dvocab, m.dhead, nullptr);
        } catch (const std::exception& e) { err = std::string("mtp: the draft head: ") + e.what(); return nullptr; }
        cudaDeviceSynchronize();
    }
    // ---- the layer's own K/V and the buffers
    const uint64_t T = (uint64_t) max_t, N = (uint64_t) g.n_embd, HC = (uint64_t) g.hc, K = (uint64_t) g.n_expert_used;
    const uint64_t NH = (uint64_t) g.n_head, HD = (uint64_t) g.head_dim, NKV = (uint64_t) g.n_head_kv;
    const int64_t cells = m.cache.physical_cells, pages = m.cache.logical_pages();
    m.window = kMtpAttentionWindow < m.max_cells ? kMtpAttentionWindow : 0;
    m.cap = (((m.window > 0 ? m.window : m.max_cells) + 63) / 64) * 64;
    m.k_q = m.take<int8_t>((uint64_t) cells * NKV * HD, err);
    m.v_q = m.take<int8_t>((uint64_t) cells * NKV * HD, err);
    m.k_scale = m.take<uint16_t>((uint64_t) cells * NKV * (HD / sk::KV_Q8_GROUP), err);
    m.v_scale = m.take<uint16_t>((uint64_t) cells * NKV * (HD / sk::KV_Q8_GROUP), err);
    m.page_table = m.take<int32_t>((uint64_t) pages, err);
    const uint64_t R2 = 2 * T;
    m.tok = m.take<int32_t>(T, err); m.step = m.take<int32_t>(R2 * 4, err); m.pos = m.take<int32_t>(R2 * NH, err);
    m.row = m.take<int32_t>(4, err); m.ident = m.take<int32_t>(T * (uint64_t) m.cap, err, false);
    m.Rin = m.take<float>(T * HC * N, err); m.R = m.take<float>(T * HC * N, err);
    m.emb = m.take<float>(T * N, err); m.en = m.take<float>(T * N, err); m.e2 = m.take<float>(T * N, err);
    m.hn = m.take<float>(T * HC * N, err); m.h2 = m.take<float>(T * HC * N, err);
    m.mixed = m.take<float>(T * N, err); m.inj = m.take<float>(T * HC, err); m.inj2 = m.take<float>(T * HC, err);
    m.lo = m.take<float>(T * (uint64_t) g.hc_lr, err); m.rs = m.take<float>(T * HC, err); m.bo = m.take<float>(T * N, err);
    m.xn = m.take<float>(T * HC * N, err);
    m.xq = m.take<uint8_t>(sk::native_q8_1_bytes((int) (NH * HD), 8), err);
    m.qfull = m.take<float>(T * NH * 2 * HD, err); m.qcur = m.take<float>(T * NH * HD, err);
    m.kcur = m.take<float>(T * NKV * HD, err); m.vcur = m.take<float>(T * NKV * HD, err);
    m.attn = m.take<float>(T * NH * HD, err); m.attn32 = m.take<float>(T * NH * HD, err);
    m.attn_scratch = m.take<float>(sk::qsa_decode_attn_scratch_floats(m.cap, m.s), err);
    m.logits = m.take<float>(T * (uint64_t) g.n_expert, err); m.w = m.take<float>(T * K, err); m.ids = m.take<int32_t>(T * K, err);
    m.shared = m.take<float>(T * N, err); m.parts = m.take<float>(T * K * N, err); m.y = m.take<float>(T * N, err);
    m.sample = m.take<float>(T * N, err);
    m.hit_slot = m.take<int32_t>(T * K, err); m.hit_dst = m.take<int32_t>(T * K, err);
    m.grp_ptr = m.take<unsigned long long>(T * K, err); m.grp_start = m.take<int32_t>(T * K + 1, err);
    m.grp_counts = m.take<int32_t>(4, err);
    m.hit_xq = m.take<uint8_t>(T * (N / 32) * 34, err); m.hit_xs = m.take<float>(T * (N / 32), err);
    m.hit_scratch = m.take<uint8_t>(sk::moe_hit_grouped_scratch_bytes((int64_t) (T * K), g.n_embd, g.n_ff), err);
    m.sh_scratch = (float*) m.take<uint8_t>(sk::shared_expert_scratch_bytes(g.n_ff), err);
    m.x_bf16 = m.take<uint16_t>(N, err);
    m.out_ids = m.take<int32_t>(T + 4, err); m.probs = m.take<float>(T + 4, err);
    m.out = m.take<int32_t>(T + 4, err); m.out_p = m.take<float>(T + 4, err);
    if (cudaHostAlloc((void**) &m.h_out, (size_t) (T + 4) * 4, cudaHostAllocMapped) != cudaSuccess ||
        cudaHostAlloc((void**) &m.h_p, (size_t) (T + 4) * 4, cudaHostAllocMapped) != cudaSuccess) {
        err = "mtp: no page-locked memory for the drafts";
        return nullptr;
    }
    if (const char* v = std::getenv("QE_MTP_GRAPHS")) m.graphs = std::atoi(v) != 0;
    if (const char* v = std::getenv("QE_MTP_TIMING")) m.timing = std::atoi(v) != 0;
    if (m.timing)
        for (cudaEvent_t& e : m.tev) cudaEventCreate(&e);
    m.arg_scratch = m.take<uint8_t>(sk::argmax_rows_scratch_bytes((int) T), err);
    m.top_scratch = m.take<uint8_t>(sk::row_top_prob_scratch_bytes((int) T), err);
    m.dummy_inj = m.take<float>(HC, err);
    m.head_logits = m.take<float>(T * (uint64_t) m.n_dvocab, err);
    if (!err.empty()) return nullptr;
    {
        std::vector<int32_t> id((size_t) (T * (uint64_t) m.cap)), pt((size_t) pages);
        for (uint64_t t = 0; t < T; ++t)
            for (int64_t i = 0; i < m.cap; ++i) id[(size_t) (t * (uint64_t) m.cap + (uint64_t) i)] = (int32_t) i;
        for (int64_t i = 0; i < pages; ++i) pt[(size_t) i] = (int32_t) m.cache.physical_page(i);
        if (cudaMemcpy(m.ident, id.data(), id.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(m.page_table, pt.data(), pt.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "mtp: the draft layer's cache tables could not be uploaded";
            return nullptr;
        }
    }
    if (cudaDeviceSynchronize() != cudaSuccess) { err = "mtp: the draft layer's setup failed on the device"; return nullptr; }
    std::fprintf(stderr, "istos: MTP draft layer: %.2f GiB VRAM, draft head over %lld tokens, attention window %lld cells\n",
                 (double) m.vram / 1073741824.0, (long long) m.n_dvocab, (long long) (m.window > 0 ? m.window : cells));
    if (ring_requested) {
        const uint64_t row_bytes = 2 * NKV * (HD + sizeof(uint16_t) * (HD / sk::KV_Q8_GROUP));
        std::fprintf(stderr, "istos: MTP ring %s, logical=%lld physical=%lld page=%lld saved_kv_bytes=%llu\n",
                     m.cache.ring_active() ? "active" : "unneeded", (long long) m.max_cells, (long long) cells,
                     (long long) m.cache.page_size, (unsigned long long) (m.max_cells - cells) * row_bytes);
    }
    return d;
}

// The layer's front for T rows at step rows [row0, row0 + T) (mtp.cpp:875): the two input branches, the attention
// hyper-connection read, and the rows' K/V appended to the layer's own cache.
bool MtpDraft::Impl::front(int T, int row0, std::string& err) {
    const int64_t N = g.n_embd, HC = g.hc, NH = g.n_head, HD = g.head_dim, NKV = g.n_head_kv;
    const int32_t* st = step + row0 * 4;
    const int32_t* ps = pos + row0 * NH;
    try {
        embed->gather_dev(tok, T, emb, cs);
        sk::native_qsa_rms_norm_weighted(emb, f32("pre_fc_norm_embedding.weight"), en, (int) N, T, EPS, cs);
        sk::native_quantize_q8_1(en, xq, (int) N, T, cs);
        sk::native_mmvq(kQ8_0, q8("fc_embedding.weight"), xq, e2, (int) N, (int) N, T, cs);
        sk::native_qsa_rms_norm_weighted(Rin, f32("pre_fc_norm_hidden.weight"), hn, (int) (HC * N), T, EPS, cs);
        for (int c0 = 0; c0 < T * HC; c0 += 8) {
            const int nc = (int) std::min<int64_t>(8, T * HC - c0);
            sk::native_quantize_q8_1(hn + (size_t) c0 * N, xq, (int) N, nc, cs);
            sk::native_mmvq(kQ8_0, q8("fc_hidden.weight"), xq, h2 + (size_t) c0 * N, (int) N, (int) N, nc, cs);
        }
        sk::add_streams_broadcast(h2, e2, R, N, (int) HC, T, cs);
        {
            sk::FusedGrArgs fa[sk::kFusedGrMaxT];
            for (int t = 0; t < T; ++t) {
                fa[t].R = R + (size_t) t * HC * N; fa[t].R_out = R + (size_t) t * HC * N; fa[t].apply = false;
                fa[t].w_norm = f32("attn_hyper_connection.hc_norm.weight");
                fa[t].w_down = bf16("attn_hyper_connection.input_mix_weight_down.weight");
                fa[t].w_up = bf16("attn_hyper_connection.input_mix_weight_up.weight");
                fa[t].w_inject = bf16("attn_hyper_connection.block_inject_weight.weight");
                fa[t].eps = EPS; fa[t].lo = lo + t * g.hc_lr; fa[t].rs = rs + t * HC;
                fa[t].inject_out = inj + t * HC; fa[t].mixed = mixed + t * N;
            }
            sk::fused_gr_read_multi(fa, T, xn, cs);
        }
        sk::native_quantize_q8_1(mixed, xq, (int) N, T, cs);
        sk::native_mmvq(kQ8_0, q8("self_attn.k_proj.weight"), xq, kcur, (int) N, (int) (NKV * HD), T, cs);
        sk::native_mmvq(kQ8_0, q8("self_attn.v_proj.weight"), xq, vcur, (int) N, (int) (NKV * HD), T, cs);
        const bool fuse_nr = sk::native_norm_rope_usable((int) HD, (int) s.n_rot);
        if (T == 1 && fuse_nr) {
            sk::native_qsa_rms_norm_rope(kcur, (int) HD, f32("self_attn.k_norm.weight"), kcur, (int) NKV, (int) HD,
                                         (int) s.n_rot, EPS, sk::rope_scaling(), ps, cs);
        } else {
            sk::native_qsa_rms_norm_weighted(kcur, f32("self_attn.k_norm.weight"), kcur, (int) HD, (int) (T * NKV), EPS, cs);
            for (int t = 0; t < T; ++t) {
                float* kc = kcur + t * NKV * HD;
                sk::native_rope_apply(kc, kc, (int) NKV, (int) HD, (int) s.n_rot, sk::rope_scaling(), ps + t * NH, cs);
            }
        }
        sk::kv_append_q8_steps(k_q, v_q, k_scale, v_scale, page_table, st, 4, kcur, vcur, (int) (NKV * HD), T, s, cs, nullptr);
    } catch (const std::exception& e) {
        err = std::string("mtp: ") + e.what();
        return false;
    }
    return true;
}

// The rest of the layer for row 0 at step row `step_row` (mtp.cpp:995): the attention from the q projection, the
// MLP hyper-connection, the MoE, the write, the final mixer, the draft head, the draft and its probability. Needs
// row 0's R, inj and mixed, with mixed's q8_1 image in xq.
bool MtpDraft::Impl::rest(int step_row, std::string& err) {
    const int T = 1;
    const int64_t N = g.n_embd, HC = g.hc, K = g.n_expert_used, NH = g.n_head, HD = g.head_dim;
    const sk::GrShapes gs{g.n_embd, g.hc, g.hc_lr};
    int32_t* st = step + step_row * 4;
    const int32_t* ps = pos + step_row * NH;
    try {
        sk::native_mmvq(kQ8_0, q8("self_attn.q_proj.weight"), xq, qfull, (int) N, (int) (NH * 2 * HD), T, cs);
        if (sk::native_norm_rope_usable((int) HD, (int) s.n_rot)) {
            sk::native_qsa_rms_norm_rope(qfull, (int) (2 * HD), f32("self_attn.q_norm.weight"), qcur, (int) (T * NH),
                                         (int) HD, (int) s.n_rot, EPS, sk::rope_scaling(), ps, cs);
        } else {
            if (cudaMemcpy2DAsync(qcur, (size_t) HD * 4, qfull, (size_t) HD * 2 * 4, (size_t) HD * 4, (size_t) (T * NH),
                                  cudaMemcpyDeviceToDevice, cs) != cudaSuccess) { err = "mtp: q split failed"; return false; }
            sk::native_qsa_rms_norm_weighted(qcur, f32("self_attn.q_norm.weight"), qcur, (int) HD, (int) (T * NH), EPS, cs);
            sk::native_rope_apply(qcur, qcur, (int) (T * NH), (int) HD, (int) s.n_rot, sk::rope_scaling(), ps, cs);
        }
        sk::QsaAttnPools pools;
        pools.k_q = k_q; pools.v_q = v_q; pools.k_scale = k_scale; pools.v_scale = v_scale; pools.page_table = page_table;
        if (window > 0) sk::window_ids(st, T, (int) window, ident, cap, cs);
        attn_decode_batch(qcur, pools, ident, st, cap, s, attn_scratch, attn, T, cs);
        sk::native_qsa_gate_apply(attn, qfull, attn32, (int) (T * NH), (int) HD, cs);
        sk::native_quantize_q8_1(attn32, xq, (int) (NH * HD), T, cs);
        sk::native_mmvq(kQ8_0, q8("self_attn.o_proj.weight"), xq, bo, (int) (NH * HD), (int) N, T, cs);
        {
            sk::FusedGrArgs fa;
            fa.R = R; fa.R_out = R; fa.apply = true; fa.bo_prev = bo; fa.inj_prev = inj;
            fa.w_norm = f32("mlp_hyper_connection.hc_norm.weight");
            fa.w_down = bf16("mlp_hyper_connection.input_mix_weight_down.weight");
            fa.w_up = bf16("mlp_hyper_connection.input_mix_weight_up.weight");
            fa.w_inject = bf16("mlp_hyper_connection.block_inject_weight.weight");
            fa.eps = EPS; fa.lo = lo; fa.rs = rs; fa.inject_out = inj2; fa.mixed = mixed;
            sk::fused_gr_read_multi(&fa, T, xn, cs);
        }
        sk::NativeSharedWeights nsw;
        nsw.gate_type = kQ8_0; nsw.gate_data = q8("mlp.shared_expert.gate_proj.weight");
        nsw.up_type = kQ8_0; nsw.up_data = q8("mlp.shared_expert.up_proj.weight");
        nsw.down_type = kQ8_0; nsw.down_data = q8("mlp.shared_expert.down_proj.weight");
        nsw.q8_1 = xq;   // the routed experts read hit_xq
        sk::bf16_gemv_fp32_mmvf(mixed, bf16("mlp.gate.weight"), logits, (int) N, (int) g.n_expert, cs);
#if defined(QE_MODEL_QWEN4_35B)   // model area: the general top-k kernel (256 experts, top 8)
        sk::native_router_topk(logits, ids, w, (int) g.n_expert, (int) K, T, cs);
#else
        sk::native_router_top10(logits, ids, w, cs);
#endif
        sk::moe_group_resident(ids, (int) (T * K), (int) K, experts, (int64_t) sk::cpu::BLOB, grp_ptr, grp_start, grp_counts,
                               hit_dst, hit_slot, cs);
        sk::quantize_q8_0_scaled(mixed, hit_xq, hit_xs, (int64_t) T * N, cs);
        sk::moe_grouped_s2(grp_ptr, grp_start, grp_counts, hit_dst, hit_slot, (int64_t) T * K, (int64_t) T * K, hit_xq, hit_xs,
                           hit_scratch, parts, cs);
        const sk::SForm none{};
        sk::shared_expert(nullptr, nullptr, x_bf16, none, nullptr, nullptr, nullptr, none, nullptr, nullptr, nullptr, none,
                          nullptr, nullptr, nullptr, bf16("mlp.shared_expert_gate.weight"), sh_scratch, shared, N, g.n_ff,
                          32, cs, mixed, &nsw);
        sk::native_moe_combine(parts, w, shared, y, N, K, cs);
        sk::gr_write_multi(R, y, inj2, gs, R, T, cs);
        {
            sk::FusedGrArgs fa;
            fa.R = R; fa.R_out = R; fa.apply = false;
            fa.w_norm = f32("hyper_connection_mixer.hc_norm.weight");
            fa.w_down = bf16("hyper_connection_mixer.input_mix_weight_down.weight");
            fa.w_up = bf16("hyper_connection_mixer.input_mix_weight_up.weight");
            fa.eps = EPS; fa.lo = lo; fa.rs = rs; fa.mixed = sample;
            sk::fused_gr_read_multi(&fa, T, xn, cs);
        }
        sk::native_quantize_q8_1(sample, xq, (int) N, T, cs);
        sk::native_mmvq(head->type(), dhead, xq, head_logits, (int) N, (int) n_dvocab, T, cs);
        if (sk::argmax_rows_wanted()) {
            sk::argmax_rows(head_logits, T, (int) n_dvocab, arg_scratch, out_ids, cs);
        } else {
            sk::SamplerParams sp;
            sp.greedy = true;
            sp.temperature = 0.0f;
            sk::sample_tokens(head_logits, T, (int) n_dvocab, nullptr, 0, sp, out_ids, cs);
        }
        if (sk::multi_block_head_ops()) sk::row_top_prob_split(head_logits, T, (int) n_dvocab, out_ids, probs, top_scratch, cs);
        else sk::row_top_prob(head_logits, T, (int) n_dvocab, out_ids, probs, cs);
        sk::map_ids(out_ids, dvocab, T, cs);
    } catch (const std::exception& e) {
        err = std::string("mtp: ") + e.what();
        return false;
    }
    return true;
}

bool MtpDraft::prefill(const float* R_rows, const int32_t* next_tokens, int n, int64_t cell0, std::string& err) {
    Impl& m = *p_;
    if (n < 1 || n > m.max_t) { err = "mtp: prefill rows out of range"; return false; }
    if (cell0 < 0 || cell0 > m.max_cells - n) { err = "mtp: prefill cells outside the capacity"; return false; }
    if (!m.check_ring_cursor(cell0, err)) return false;
    const int64_t HCN = m.g.hc * m.g.n_embd;
    std::vector<int32_t> hstep((size_t) (2 * m.max_t) * 4, 0), hpos((size_t) (2 * m.max_t) * (size_t) m.g.n_head, 0);
    for (int t = 0; t < n; ++t) m.put(hstep, hpos, t, cell0 + t);
    if (!m.up(m.tok, next_tokens, (size_t) n * 4, err) || !m.up(m.step, hstep.data(), (size_t) n * 16, err) ||
        !m.up(m.pos, hpos.data(), (size_t) n * (size_t) m.g.n_head * 4, err))
        return false;
    if (cudaMemcpyAsync(m.Rin, R_rows, (size_t) (n * HCN) * 4, cudaMemcpyDeviceToDevice, m.cs) != cudaSuccess) {
        err = "mtp: the residual rows could not be copied";
        return false;
    }
    if (!m.front(n, 0, err)) return false;
    if (ring_active()) m.committed_cells = cell0 + n;
    return true;
}

bool MtpDraft::prefill_chunk(strata::prefill::Gemm& gm, const PromptRows& b, const int32_t* next_tokens, int T,
                             int64_t cell0, std::string& err) {
    namespace pf = strata::prefill;
    Impl& m = *p_;
    if (T < 1 || cell0 < 0 || cell0 > m.max_cells - T) { err = "mtp: prefill cells outside the capacity"; return false; }
    if (ring_active()) { err = "mtp ring: a prompt chunk can hold more cells than the ring"; return false; }
    const int64_t N = m.g.n_embd, HC = m.g.hc, D = HC * N, LR = m.g.hc_lr, HD = m.g.head_dim, NKV = m.g.n_head_kv;
    if (!m.up(b.tok, next_tokens, (size_t) T * 4, err)) return false;
    try {
        // front(), T rows at a time: the token and the residual projected and added
        m.embed->gather_dev(b.tok, T, b.emb, m.cs);
        pf::rms_rows(b.emb, m.f32("pre_fc_norm_embedding.weight"), T, N, N, EPS, m.cs);
        pf::to_f16(b.emb, b.emb16, T * N, m.cs);
        gm.native(b.emb16, kQ8_0, m.q8("fc_embedding.weight"), b.val, T, N, N);
        pf::rms_rows(b.R, m.f32("pre_fc_norm_hidden.weight"), T, D, D, EPS, m.cs);
        pf::to_f16(b.R, b.x16, T * D, m.cs);
        gm.native(b.x16, kQ8_0, m.q8("fc_hidden.weight"), b.gated, T * HC, N, N);
        sk::add_streams_broadcast(b.gated, b.val, b.R, N, (int) HC, T, m.cs);
        // the attention hyper-connection's read
        const float* norm = m.f32("attn_hyper_connection.hc_norm.weight");
        pf::gr_norm_rs(b.R, norm, EPS, b.rs, b.x16, T, m.cs);
        gm.bf16(b.x16, m.bf16("attn_hyper_connection.input_mix_weight_down.weight"), b.lo, T, LR, D);
        pf::gr_silu(b.lo, b.lo16, T, m.cs);
        gm.bf16(b.lo16, m.bf16("attn_hyper_connection.input_mix_weight_up.weight"), b.gated, T, D, LR);
        pf::gr_mix_r(b.R, b.rs, norm, b.gated, b.mixed, nullptr, T, m.cs, b.mixed16);
        // the cells' keys and values
        gm.native(b.mixed16, kQ8_0, m.q8("self_attn.k_proj.weight"), b.k, T, NKV * HD, N);
        gm.native(b.mixed16, kQ8_0, m.q8("self_attn.v_proj.weight"), b.v, T, NKV * HD, N);
        pf::rms_rows(b.k, m.f32("self_attn.k_norm.weight"), T * NKV, HD, HD, EPS, m.cs);
        pf::rope(b.k, T, NKV, HD, NKV * HD, cell0, sk::rope_scaling(), m.cs);
        pf::kv_append(b.k, b.v, T, cell0, m.page_table, m.s.page_size, nullptr, nullptr, m.k_q, m.v_q, m.k_scale, m.v_scale, m.cs);
    } catch (const std::exception& e) {
        err = std::string("mtp: ") + e.what();
        return false;
    }
    return true;
}

bool MtpDraft::draft(const float* R_rows, int T, const int32_t* tokens, int64_t p, int a, int max_steps, float min_p,
                     int32_t* drafts, float* probs, int& n, std::string& err) {
    Impl& m = *p_;
    n = 0;
    if (T < 1 || T > m.max_t || a < 0 || a >= T) { err = "mtp: draft arguments out of range"; return false; }
    // the round catches up the cells up to the accepted row only: the next round writes the others first
    T = a + 1;
    if (p < 0 || p > m.max_cells - T) { err = "mtp: draft cells outside the capacity"; return false; }
    if (!m.check_ring_cursor(p, err)) return false;
    max_steps = (int) std::min<int64_t>(std::min(max_steps, m.max_t - 1), m.max_cells - (p + a) - 1);
    if (max_steps < 1) return !ring_active() || prefill(R_rows, tokens, T, p, err);
    const int64_t HCN = m.g.hc * m.g.n_embd, N = m.g.n_embd, NH = m.g.n_head;
    const int ra = 2 * m.max_t - 1;
    std::vector<int32_t> hstep((size_t) (2 * m.max_t) * 4, 0), hpos((size_t) (2 * m.max_t) * (size_t) NH, 0);
    for (int t = 0; t < T; ++t) m.put(hstep, hpos, t, p + t);
    m.put(hstep, hpos, ra, p + a);                                              // draft 0's cell
    for (int j = 1; j < max_steps; ++j) m.put(hstep, hpos, m.max_t + j - 1, p + a + j);   // the chain's cells
    const int32_t hrow[2] = {a, 0};
    if (!m.up(m.tok, tokens, (size_t) T * 4, err) || !m.up(m.step, hstep.data(), hstep.size() * 4, err) ||
        !m.up(m.pos, hpos.data(), hpos.size() * 4, err) || !m.up(m.row, hrow, sizeof hrow, err))
        return false;
    if (cudaMemcpyAsync(m.Rin, R_rows, (size_t) (T * HCN) * 4, cudaMemcpyDeviceToDevice, m.cs) != cudaSuccess) {
        err = "mtp: the residual rows could not be copied";
        return false;
    }
    // mtp_select writes draft j and its probability straight into mapped page-locked memory (Strata's h_out_): no
    // copy that would queue on the copy engine behind the adaptive tier's transfers (about 3 ms a draft)
    auto copy_out = [&](int) -> bool { return true; };
    auto read_out = [&](int j) -> bool {
        if (cudaStreamSynchronize(m.cs) != cudaSuccess) {
            err = std::string("mtp draft: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        drafts[j] = ((volatile int32_t*) m.h_out)[j];
        probs[j] = ((volatile float*) m.h_p)[j];
        return true;
    };
    // the round (mtp.cpp:1265): the front for the T cells, the rest for row a on its buffers copied to row 0
    if (T > 16) { err = "mtp: window too large for the draft graphs"; return false; }
    const auto tw0 = std::chrono::steady_clock::now();
    if (m.timing) cudaEventRecord(m.tev[0], m.cs);   // after whatever the stream still holds (the commit)
    if (m.timing) cudaEventRecord(m.tev[33], m.cs);
    const bool okr = m.run(m.round_g[T - 1], [&]() -> bool {
        if (!m.front(T, 0, err)) return false;
        if (m.timing && !m.graphs) cudaEventRecord(m.tev[20], m.cs);
        try {
            if (T > 1) {
                sk::copy_row_to_first(m.row, m.R, HCN, m.inj, m.g.hc, m.mixed, N, m.cs);
                sk::native_quantize_q8_1(m.mixed, m.xq, (int) N, 1, m.cs);
            }
        } catch (const std::exception& e) { err = std::string("mtp: ") + e.what(); return false; }
        if (m.timing && !m.graphs) cudaEventRecord(m.tev[21], m.cs);
        if (!m.rest(ra, err)) return false;
        if (m.timing && !m.graphs) cudaEventRecord(m.tev[22], m.cs);
        try {
            sk::mtp_select(m.R, HCN, m.out_ids, m.row + 1, m.Rin, m.tok, m.h_out, 0, m.cs, m.probs, m.h_p);
        } catch (const std::exception& e) { err = std::string("mtp: ") + e.what(); return false; }
        return copy_out(0);
    });
    if (!okr) { if (err.empty()) err = "mtp: the round failed"; return false; }
    if (m.timing) cudaEventRecord(m.tev[1], m.cs);
    // A fixed-depth chain (no min_p, no QE_SPEC_CUM: nothing on the host reads a draft before the next step) queues the
    // round and every step, then waits once (Zeus review 09, item 3; QEngine keeps its chain inside one graph).
    // QE_MTP_ONESYNC=0: a wait after every draft, as before. The drafts are the same either way.
    static const float cum_thr = [] { const char* v = std::getenv("QE_SPEC_CUM"); return v && *v ? (float) std::atof(v) : 0.0f; }();
    static const bool onesync_on = [] { const char* v = std::getenv("QE_MTP_ONESYNC"); return !(v && v[0] == '0'); }();
    const bool onesync = onesync_on && min_p <= 0.0f && cum_thr <= 0.0f;
    if (!onesync && !read_out(0)) return false;
    n = 1;
    // the chain (mtp.cpp:1315): step j reads the previous step's residual and token, left in Rin[0] / tok[0]
    // QE_SPEC_CUM (Ares review 72, adaptive depth): also stop once the drafts' cumulative probability (the estimated
    // chance that every draft so far is kept) falls below it; 0 (default) = off. The backend cuts the window the same way.
    float cum = onesync ? 1.0f : probs[0];
    for (int j = 1; j < max_steps && (onesync || (probs[j - 1] >= min_p && cum >= cum_thr)); ++j) {
        const int row = m.max_t + j - 1;
        if (j >= 16) break;
        const bool oks = m.run(m.step_g[j], [&]() -> bool {
            if (!m.front(1, row, err) || !m.rest(row, err)) return false;
            try {
                sk::mtp_select(m.R, HCN, m.out_ids, m.row + 1, m.Rin, m.tok, m.h_out, j, m.cs, m.probs, m.h_p);
            } catch (const std::exception& e) { err = std::string("mtp: ") + e.what(); return false; }
            return copy_out(j);
        });
        if (!oks) { if (err.empty()) err = "mtp: a chain step failed"; return false; }
        if (m.timing && j < 16) cudaEventRecord(m.tev[1 + j], m.cs);
        if (!onesync) {
            if (!read_out(j)) return false;
            cum *= probs[j];
        }
        ++n;
    }
    if (onesync) {   // one wait: mtp_select left every draft and probability in the mapped page-locked memory
        if (!read_out(0)) return false;
        for (int j = 1; j < n; ++j) {
            drafts[j] = ((volatile int32_t*) m.h_out)[j];
            probs[j] = ((volatile float*) m.h_p)[j];
        }
    }
    if (m.timing) {
        float ms = 0;
        m.t_wall += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
        if (cudaEventElapsedTime(&ms, m.tev[33], m.tev[1]) == cudaSuccess) m.t_round += ms;
        if (!m.graphs) {   // the stage events are recorded only without the graphs
            if (cudaEventElapsedTime(&ms, m.tev[33], m.tev[20]) == cudaSuccess) m.t_front += ms;
            if (cudaEventElapsedTime(&ms, m.tev[20], m.tev[21]) == cudaSuccess) m.t_copy += ms;
            if (cudaEventElapsedTime(&ms, m.tev[21], m.tev[22]) == cudaSuccess) m.t_rest += ms;
        }
        (void) cudaGetLastError();   // a failed query must not reach the next launch's check
        for (int j = 1; j < n && j < 16; ++j)
            if (cudaEventElapsedTime(&ms, m.tev[j], m.tev[j + 1]) == cudaSuccess) { m.t_steps += ms; ++m.t_nsteps; }
        if (++m.t_calls % 100 == 0) {
            std::fprintf(stderr, "mtp timing: %ld drafts, ms/draft: wall %.2f, round on the device %.2f, steps on the device %.2f (%.2f steps/draft)\n",
                         m.t_calls, m.t_wall / 100.0, m.t_round / 100.0, m.t_steps / 100.0, (double) m.t_nsteps / 100.0);
            std::fprintf(stderr, "mtp round on the device, ms/draft: front %.2f, row copy %.2f, rest %.2f\n",
                         m.t_front / 100.0, m.t_copy / 100.0, m.t_rest / 100.0);
            m.t_front = m.t_copy = m.t_rest = 0;
            std::string gst;
            for (int i = 0; i < 8; ++i) gst += m.round_g[i].exec ? 'G' : m.round_g[i].failed ? 'F' : '-';
            gst += '/';
            for (int i = 1; i < 8; ++i) gst += m.step_g[i].exec ? 'G' : m.step_g[i].failed ? 'F' : '-';
            std::fprintf(stderr, "mtp graphs (round by window size / steps): %s\n", gst.c_str());
            m.t_wall = m.t_round = m.t_steps = 0;
            m.t_nsteps = 0;
        }
    }
    if (ring_active()) m.committed_cells = p + T;
    return true;
}

bool MtpDraft::draft_dev(const float* R_rows, int T, const int32_t* picks, const int32_t* a_dev, int64_t p, int max_steps,
                         std::string& err) {
    Impl& m = *p_;
    m.dev_steps = 0;
    if (ring_active()) { err = "mtp ring: device-side acceptance is unsupported"; return false; }
    max_steps = std::min(max_steps, std::min(m.max_t - 1, 15));
    if (T < 1 || T > m.max_t || T > 16 || max_steps < 1 || p + T - 1 + max_steps > m.max_cells - 1) {
        err = "mtp: device draft arguments out of range";
        return false;
    }
    const int64_t HCN = m.g.hc * m.g.n_embd, N = m.g.n_embd;
    const int ra = 2 * m.max_t - 1;
    try {
        mtp_inputs(picks, a_dev, T, p, m.max_t, (int) m.g.n_head, max_steps, m.tok, m.step, m.pos, m.row, m.cs);
    } catch (const std::exception& e) { err = std::string("mtp: ") + e.what(); return false; }
    if (cudaMemcpyAsync(m.Rin, R_rows, (size_t) (T * HCN) * 4, cudaMemcpyDeviceToDevice, m.cs) != cudaSuccess) {
        err = "mtp: the residual rows could not be copied";
        return false;
    }
    // the round of a window of T rows: draft()'s round_g[T - 1] (the same launches; the row record is on the device)
    const bool okr = m.run(m.round_g[T - 1], [&]() -> bool {
        if (!m.front(T, 0, err)) return false;
        try {
            if (T > 1) {
                sk::copy_row_to_first(m.row, m.R, HCN, m.inj, m.g.hc, m.mixed, N, m.cs);
                sk::native_quantize_q8_1(m.mixed, m.xq, (int) N, 1, m.cs);
            }
        } catch (const std::exception& e) { err = std::string("mtp: ") + e.what(); return false; }
        if (!m.rest(ra, err)) return false;
        try {
            sk::mtp_select(m.R, HCN, m.out_ids, m.row + 1, m.Rin, m.tok, m.h_out, 0, m.cs, m.probs, m.h_p);
        } catch (const std::exception& e) { err = std::string("mtp: ") + e.what(); return false; }
        return true;
    });
    if (!okr) { if (err.empty()) err = "mtp: the round failed"; return false; }
    for (int j = 1; j < max_steps; ++j) {
        const int row = m.max_t + j - 1;
        const bool oks = m.run(m.step_g[j], [&]() -> bool {
            if (!m.front(1, row, err) || !m.rest(row, err)) return false;
            try {
                sk::mtp_select(m.R, HCN, m.out_ids, m.row + 1, m.Rin, m.tok, m.h_out, j, m.cs, m.probs, m.h_p);
            } catch (const std::exception& e) { err = std::string("mtp: ") + e.what(); return false; }
            return true;
        });
        if (!oks) { if (err.empty()) err = "mtp: a chain step failed"; return false; }
    }
    m.dev_steps = max_steps;
    return true;
}

void MtpDraft::draft_read(int32_t* drafts, float* probs, int& n) const {
    n = p_->dev_steps;
    for (int j = 0; j < n; ++j) {
        drafts[j] = ((volatile int32_t*) p_->h_out)[j];
        probs[j] = ((volatile float*) p_->h_p)[j];
    }
}

}  // namespace qe::model
