// See layer_replay.hpp. Every kernel call below mirrors a line of Strata's record_window (verify.cpp, speed-v2
// 78c1fda0) for a one-token window with the --native preset's switches; the line numbers are cited so a reviewer can
// put the two side by side.
#include "model/layer_replay.hpp"
#include "strata/core/geometry.hpp"
#include "model/checkpoint_layout.hpp"
#include "model/native_group_plan.hpp"
#include "model/mtp_draft.hpp"
#if defined(QE_MODEL_QWEN4_35B)
#include "model/dflash2.hpp"
#include "model/dflash2_tap_check.hpp"
#endif
#include "model/device_plan.hpp"
#include "model/read_settings.hpp"
#include "model/host_store.hpp"
#include "model/replay_settings.hpp"
#include "model/replay_graph.hpp"
#include "model/prompt_memory.hpp"
#include "model/depth_policy.hpp"
#include "model/expert_spill.hpp"
#include "model/lookahead.hpp"
#include "model/expert_use.hpp"
#include "model/join_times.hpp"
#include "model/step_gates.hpp"
#include "model/step_routing.hpp"
#include "model/worker_pool.hpp"
#include "model/route_choice.hpp"
#include "model/trellis_expert.hpp"
#include "model/trellis_gemm.hpp"
#include "model/fp8_expert.hpp"
#include "model/gr_fast.hpp"
#include "model/gr_q8.hpp"
#include "model/attn_fast.hpp"
#include "model/bf16_rows.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/native_ple_postops.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/kernels.hpp"
#include "strata/prefill/moe_mmq.hpp"

#include <cmath>
#include <cuda_runtime.h>
#include <immintrin.h>

#include <algorithm>
#include <initializer_list>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <malloc.h>
#include <deque>
#include <array>
#include <unordered_map>
#include <utility>
#if defined(_WIN32)
#define NOMINMAX
#include <windows.h>
#endif
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <stdexcept>

#include "experts/dispatch.hpp"
#include "experts/trellis_cpu.hpp"
#include "model/flash_next.hpp"
#include "model/float16_expert.hpp"
#include "strata/core/native_dense.hpp"
#include "strata/core/native_head.hpp"
#include "model/head_split.hpp"
#include "model/qsa_tiles.hpp"
#include "strata/core/weights.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/cvec.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/gr.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/rope_scaling.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "strata/kernels/verify_kernels.hpp"


// Zeus review 10's exact launch fusions (QE_SH_GCOMB, QE_GDN_CONVAB, QE_QSA_QFUSE, QE_IDX_PAIR): on by default where
// measured (the Qwen4 model area); elsewhere opt-in with =1 until measured there
#if defined(QE_MODEL_QWEN4_35B)
static constexpr bool kZeus10Default = true;
#else
static constexpr bool kZeus10Default = false;
#endif
namespace qe::model {
namespace sk = strata::kernels;
using strata::core::WeightRef;

namespace {

constexpr float EPS = 1e-6f;   // verify.cpp:86

struct Dev {
    void* p = nullptr;
    size_t bytes = 0;
    Dev() = default;
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    bool own = true;   // false: a view into another allocation (not freed here)
    Dev(Dev&& o) noexcept : p(o.p), bytes(o.bytes), own(o.own) { o.p = nullptr; o.bytes = 0; }
    ~Dev() { if (p && own) cudaFree(p); }
    void view(void* base, size_t n) { p = base; bytes = n; own = false; }
    bool alloc(size_t n, std::string& err) {
        bytes = n;
        if (cudaMalloc(&p, n) != cudaSuccess) { err = "cudaMalloc(" + std::to_string(n) + ") failed"; p = nullptr; return false; }
        // the zero fill runs on the default stream; wait for it, so nothing on the replay's stream can race it
        return cudaMemset(p, 0, n) == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess;
    }
    template <class T> T* as() const { return static_cast<T*>(p); }
};

bool ok(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

// The decode's streams. QE_STREAM_HIGH=1 (Nano stage 3, ENGINE_NANO.md): created at the device's highest priority, so
// that Nano's kernels in the same process (default priority, the lowest) yield to the language model's at every
// block boundary. Off by default: the same streams as before.
cudaError_t replay_stream(cudaStream_t* s, bool high) {   // high: QE_STREAM_HIGH (model/replay_settings.hpp)
    if (!high) return cudaStreamCreateWithFlags(s, cudaStreamNonBlocking);
    int least = 0, greatest = 0;
    if (const cudaError_t e = cudaDeviceGetStreamPriorityRange(&least, &greatest); e != cudaSuccess) return e;
    return cudaStreamCreateWithPriority(s, cudaStreamNonBlocking, greatest);
}

}  // namespace

static bool physical_free(size_t& fr);

struct GpuLayerReplay::Impl {
    const FlashNextModel* model = nullptr;
    strata::core::ModelGeometry g;
    sk::QsaShapes s;
    Dev arena;
    strata::core::WeightTable wt;
    strata::core::NativeDense dense;
    cudaStream_t cs = nullptr;
    int lo = 0, hi = 0;
    int64_t max_cells = 0, cap = 0, max_blocks = 0;
    // Checkpoint tags. Assign a new value if an encoding or the rotation convention changes.
    enum class KvFormat : uint8_t { Int8 = 0, K8V4 = 1, Q4 = 2, F16 = 3 };
    KvFormat kv_format = KvFormat::Int8;
    bool packed_kv() const { return kv_format == KvFormat::K8V4 || kv_format == KvFormat::Q4; }   // rotated values
    bool packed_keys() const { return kv_format == KvFormat::Q4; }
    bool float_kv() const { return kv_format == KvFormat::F16; }
    CheckpointKvRows kv_rows() const {
        const auto hd = (size_t) g.head_dim;
        const auto q4 = (size_t) sk::kv_q4_bytes_per_head((int) hd);
        const size_t scale = hd / sk::KV_Q8_GROUP * sizeof(uint16_t);
        if (float_kv()) return {hd * sizeof(uint16_t), hd * sizeof(uint16_t), 0, 0};
        return {packed_keys() ? q4 : hd, packed_kv() ? q4 : hd,
                packed_keys() ? 0 : scale, packed_kv() ? 0 : scale};
    }

    // per-layer state
    struct LayerState {
        LayerKind kind = LayerKind::Gdn;
        Dev gdn;                       // recurrence state (S * HV * S) then conv history (C * (d_conv - 1))
        Dev k_q, v_q, k_scale, v_scale, page_table;   // packed or INT8 K/V, identity pages
        Dev idx_tail, idx_dead, idx_pooled, idx_block_pos;
        LayerTensors lt;
        experts::CpuExpertKernel cpu;
        sk::NativeExpertLayout gpu_layout;
        bool float16 = false;   // its experts are 16-bit floats: float16_expert_grouped, from the float32 input
        // its hyper-connection matrices are 8-bit and arranged for gr_q8_read (gr_q8.hpp), and which of the read's
        // users take `mixed` as a q8_1 image
        bool gr8 = false, sh_q8_in = false;
        // a layer whose experts are in the packed trellis format (GPU only): its three code tables on the device
        bool trellis = false;
        Dev tr_lut;
        // QE_TRELLIS_FAST: each expert's bit width per projection [3][NE] and up's and down's segment offsets in its
        // blob [2][NE], on the device for its plan (not for an FP8 pack)
        Dev tr_dkw, tr_doff;
        // a layer whose expert formats have no MMQ product (IQ1_M): the batched prompt path runs its experts through
        // native_expert_grouped, the decode window's kernel, instead (QE_PROMPT_GROUPED=0: such a model reads prompts
        // in windows)
        bool prompt_grouped = false;
        // an FP8 pack's layer (trellis is also true: the same blob plumbing): the edit direction r on the device, and
        // the segments' region offsets (weights; down's edit vector)
        bool fp8 = false;
        Dev fp8_dir;
        int64_t fp8_wo_gu = 0, fp8_wo_d = 0, fp8_edit = 0;
        std::vector<float> tr_lutf;    // the same three tables as float [3][4096], for the CPU routine
        std::vector<void*> dev_blob;   // an expert's blob on the device, uploaded at first use (freed with the replay)
        std::vector<uint32_t> dev_cap; // QE_SLOT_BY_SIZE: the bytes of the slot dev_blob[e] points at (it moves with swaps)
        // dev_blob as a table on the device (0: not in VRAM), read by the device's plan of the cache's share (native
        // layers); Impl::sync_tab keeps tab_h equal to dev_blob for every layer and copies it for native layers
        Dev tab;
        std::vector<unsigned long long> tab_h;
        // A window of two or more tokens does not advance the recurrent state itself (verify.cpp): commit() does,
        // for the rows that are kept. GDN: the window's qkv, conv output, gate and beta rows. QSA: the indexer tail
        // as it was before the window and the window's raw indexer keys.
        Dev g_qkv, g_hb, g_gate, g_beta, tail_snap, idx_keep;
        // CUDA graphs of a one-token window's fixed launch sequences: [0] the pending copies, the mixer, both
        // hyper-connection reads, the router and the read-back; [1] the shared expert; [2] the combine and the
        // residual write. Captured at the third use; a sequence that cannot be captured stays plain launches.
        struct GraphSlot {
            cudaGraphExec_t exec = nullptr;
            int key = 0, seen = 0;
            bool failed = false;
        };
        GraphSlot gs[5];   // [3] the cache's share of the experts, planned on the device; [4] as [2], fetching the processor's rows
        // the window form's sequences (two or more tokens), per window size: [0] both reads, the mixer, the router
        // and the read-back; [1] the shared expert; [2] the combine; [3] and [4] as above
        GraphSlot gsw[5][9];
        bool fold_after = false;       // m.fold_pending after this layer's residual write
    };
    std::vector<LayerState> layers;   // index l - lo

    sk::QsaAttnPools attn_pools(const LayerState& st) const {
        sk::QsaAttnPools pools;
        pools.page_table = st.page_table.as<int32_t>();
        if (float_kv()) {
            pools.k_pool = st.k_q.as<uint16_t>();
            pools.v_pool = st.v_q.as<uint16_t>();
            return pools;
        }
        if (packed_keys()) pools.k_q4 = st.k_q.as<uint8_t>();
        else {
            pools.k_q = st.k_q.as<int8_t>();
            pools.k_scale = st.k_scale.as<uint16_t>();
        }
        if (packed_kv()) pools.v_q4 = st.v_q.as<uint8_t>();
        else {
            pools.v_q = st.v_q.as<int8_t>();
            pools.v_scale = st.v_scale.as<uint16_t>();
        }
        return pools;
    }

    void append_kv_steps(const LayerState& st, const int32_t* steps, const float* k, const float* v, int n) const {
        if (float_kv()) {
            const int64_t row = g.n_head_kv * g.head_dim;
            for (int j = 0; j < n; ++j)
                sk::kv_append_step(st.k_q.as<uint16_t>(), st.v_q.as<uint16_t>(), st.page_table.as<int32_t>(), steps + j * sk::kStepCount,
                                   k + j * row, v + j * row, s, cs);
        } else if (packed_kv()) {
            sk::kv_append_packed_steps(st.k_q.as<uint8_t>(), st.v_q.as<uint8_t>(), st.k_scale.as<uint16_t>(),
                                       st.page_table.as<int32_t>(), steps, k, v, n, s, cs);
        } else {
            sk::kv_append_q8_steps(st.k_q.as<int8_t>(), st.v_q.as<int8_t>(), st.k_scale.as<uint16_t>(),
                                   st.v_scale.as<uint16_t>(), st.page_table.as<int32_t>(), steps, sk::kStepCount,
                                   k, v, (int) (g.n_head_kv * g.head_dim), n, s, cs, nullptr);
        }
    }

    // scratch (one token)
    Dev R, xn, lo_ws, rs_ws, mixed, inj_attn, inj_ffn, bo, xq, qkv, hb, gate, beta, z, y, one;
    Dev kcur, vcur, qfull, qcur, qidx, idx_raw, step, pos, scores, sel, attn_scratch, attn, attn32;
    Dev logits, ids, w, sh_gate, sh_up, sh_g, shared, sh_q8, parts;
    Dev grp_ptr, grp_start, n_groups, ent_dst, ent_tok, nat_xq, ex_scratch;
    // The cache's share of a window's experts, planned on the device from the router's ids (plan_cache_hits) and
    // launched behind the read-back, so the device computes it while the host waits for the ids and plans the
    // rest (an event after the read-back, not the whole stream). QE_DEVICE_HITS=0: the host plans it too.
    Dev hgrp_ptr, hgrp_start, hn_groups, hent_dst, hent_tok;
    cudaEvent_t ev_ids = nullptr;
    bool dev_hits = true;
    static constexpr int kMaxWindow = 8;
    // device memory for cached expert blobs, carved from 512 MiB chunks: one cudaMalloc per blob costs a large
    // granule each (MEASURED: 17 GiB for what should be about 9)
    std::vector<void*> blob_chunks;
    std::vector<size_t> blob_chunk_sizes;
    size_t blob_chunk_used = 0, blob_chunk_size = 0;
    size_t blob_rest = 0;   // what the warm start still has to place: its last chunk is no larger than that
    static size_t blob_need(size_t bytes) { return (bytes + 255) & ~(size_t) 255; }
    void* blob_alloc(size_t bytes, std::string& err) {
        const size_t need = blob_need(bytes);
        if (blob_chunks.empty() || blob_chunk_used + need > blob_chunk_size) {
            void* c = nullptr;
#ifdef QE_PASCAL
            // The first 40 IQ3 slots fit in a single 64 MiB allocation on the 1060.
            const size_t full = (size_t) 64 << 20;
#else
            const size_t full = (size_t) 512 << 20;
#endif
            const size_t sz = std::max(blob_rest != 0 ? std::min(blob_rest, full) : full, need);
            if (cudaMalloc(&c, sz) != cudaSuccess) { err = "replay: no VRAM for the expert cache"; return nullptr; }
            blob_chunks.push_back(c);
            blob_chunk_sizes.push_back(sz);
            blob_chunk_size = sz;
            blob_chunk_used = 0;
        }
        void* p = (uint8_t*) blob_chunks.back() + blob_chunk_used;
        blob_chunk_used += need;
        blob_rest -= std::min(blob_rest, need);
        return p;
    }
    // the host store of assembled expert blobs: model/host_store.hpp (its cap moves with ram_tick below; host_get
    // fills an entry from the model's files)
    HostStore hs;
    // RAM-adaptive host store (QE_RAM_ADAPT=1; off by default, and never in SCORE/canonical comparisons, since moving
    // an expert from the store to the file changes where it is computed). At a safe point (the start of a decode
    // window: no copy in flight from the store, no prompt read, no adaptive round pending) the system's available RAM
    // is checked, at most every 0.5 s:
    //   below QE_RAM_LIGHT_GIB (5): the working set is trimmed and 1 chunk (256 MiB) of the store released;
    //   below QE_RAM_HARD_GIB (4): 4 chunks;   below QE_RAM_FLOOR_GIB (3): 8 chunks (the engine keeps running);
    //   above QE_RAM_GROW_GIB (8): the cap rises by 256 MiB, up to the configured one (the store refills by use).
    // A released chunk's experts (the least used by the adaptive tier's heat) are read from the file at their next use.
    bool ram_adapt = false;
    double ram_light = 5.0, ram_hard = 4.0, ram_floor = 3.0, ram_grow = 8.0;
    std::chrono::steady_clock::time_point ram_last{}, ram_high_since{}, ram_grow_last{};
    bool ram_high = false, ram_auto = false;
    long ram_events = 0;   // (the chunks released: hs.released)
    static double avail_gib() {
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof(ms);
        GlobalMemoryStatusEx(&ms);
        return (double) ms.ullAvailPhys / 1073741824.0;
    }
    // the check, at a safe point (a window's start, a prompt read's start): see above. Regrowth is slow: only after
    // available RAM has stayed above QE_RAM_GROW_GIB for 10 s, then 256 MiB per 5 s (it refilled within a minute and
    // then fell to the floor when growth was 256 MiB per 0.5 s, MEASURED 2026-11-28).
    bool ram_tick(std::string& err) {
        if (!pend.empty() || (pw && !pw_kept)) return true;
        const auto now = std::chrono::steady_clock::now();
        if (std::chrono::duration<double>(now - ram_last).count() < 0.5) return true;
        ram_last = now;
        const double avail = avail_gib();
        const int n = avail < ram_floor ? 8 : avail < ram_hard ? 4 : avail < ram_light ? 1 : 0;
        if (avail > ram_grow) {
            if (!ram_high) { ram_high = true; ram_high_since = now; }
        } else {
            ram_high = false;
        }
        if (n > 0) {
            // no copy may still read from the store: the replay's stream, the adaptive tier's, the prompt copies'
            if (!ok(cudaStreamSynchronize(cs), "ram adapt sync", err)) return false;
            if (as != nullptr && !ok(cudaStreamSynchronize(as), "ram adapt sync", err)) return false;
            if (ps != nullptr && !ok(cudaStreamSynchronize(ps), "ram adapt sync", err)) return false;
            SetProcessWorkingSetSize(GetCurrentProcess(), (SIZE_T) -1, (SIZE_T) -1);
            const size_t freed = hs.release_chunks(n, [&](size_t i) {   // an entry's heat (adaptive tier)
                const size_t gl = (size_t) lo * (size_t) g.n_expert + i;
                return gl < heat.size() ? (double) heat[gl] : 0.0;
            });
            if (++ram_events <= 5 || ram_events % 50 == 0)
                std::fprintf(stderr, "istos: RAM %.1f GiB available (%s): released %.2f GiB of the host store "
                             "(now %.2f GiB), available %.1f GiB\n", avail, n >= 8 ? "floor" : n >= 4 ? "hard" : "light",
                             (double) freed / 1073741824.0, (double) hs.bytes / 1073741824.0, avail_gib());
        } else if (ram_high && hs.cap < hs.cap_max &&
                   std::chrono::duration<double>(now - ram_high_since).count() >= (ram_auto ? 5.0 : 10.0) &&
                   std::chrono::duration<double>(now - ram_grow_last).count() >= (ram_auto ? 2.0 : 5.0)) {
            // fixed budget: 256 MiB a step; no fixed budget: half the surplus above the grow level, 1 GiB at most
            size_t step = (size_t) 256 << 20;
            if (ram_auto) step = (size_t) std::min(1073741824.0, std::max(268435456.0, (avail - ram_grow) * 0.5 * 1073741824.0));
            hs.cap = std::min(hs.cap_max, std::max(hs.cap, hs.bytes) + step);
            ram_grow_last = now;
        }
        return true;
    }
    const uint8_t* host_get(int l, const LayerTensors& lt, int e, std::string& err) {
        std::atomic<uint8_t*>& slot = hs.at(l, e);
        uint8_t* p = slot.load(std::memory_order_acquire);
        if (p != nullptr) return p;
        const size_t need = (expert_bytes(lt, e) + 63) & ~(size_t) 63;
        {
        std::lock_guard<std::mutex> lk(hs.mu);
        p = slot.load(std::memory_order_acquire);
        if (p != nullptr) return p;
        p = hs.carve(need);
        if (p == nullptr) return nullptr;
        }
        if (!prompt_readfile) model->prefetch_experts(lt, &e, 1);
        // assembled outside the lock; if another thread stored the same expert meanwhile, its copy is the one used.
        // A place not published (a failed read, or the other copy won) goes back to the free list (Zeus review 01, Z6)
        if (!(prompt_readfile ? model->expert_blob_read(lt, e, p, err) : model->expert_blob_to(lt, e, p, err))) {
            hs.give_back(need, p);
            return nullptr;
        }
        return hs.publish(slot, need, p);
    }
    // The expert cache's loans to a prompt read: the records and the policy are in model/prompt_memory.hpp. The loan
    // and its return, which order the copies and free and reallocate the chunk, are lend_chunk and restore_lent below.
    CacheLoans loans;
    // QE_SLOT_BY_SIZE=1 (default off; trellis layers): a VRAM slot is carved at its expert's own bytes, not the layer's
    // largest expert (a mixed pack's 4-bit one), and score_cmd's residency fills the cache budget by own bytes, so a
    // mixed pack fits about 1/0.74 as many experts (ENGINE_SIZE_CLASS_SLOTS.md). A slot keeps its size and moves with
    // swaps (dev_cap); a newcomer takes only a victim's slot at least its own size. Placement only: trellis experts
    // are computed on the GPU from the same bytes wherever they sit; served layers keep slot-sized slots.
    bool slot_by_size = false;
    long n_swaps_nofit = 0;
    // the bytes a cached expert's slot is carved at, and the bytes its copies move
    size_t slot_bytes_of(const LayerState& st, int e) const {
        return slot_by_size && st.trellis ? expert_bytes(st.lt, e) : (size_t) st.lt.experts.blob_bytes();
    }
    // a layer's code table for projection q at bit width k (model/trellis_pack.hpp); int8-row (k 8) has none
    const void* tr_table(LayerState& st, int q, int k) {
        return k == kInt8K ? nullptr : (const void*) (st.tr_lut.as<uint8_t>() + (size_t) (q * 4 + k - 1) * 8192);
    }
    bool lend_chunk(std::string& err);
    // A loan that fails after its copies are queued, unwound by one owner (Nyx review 05, finding 1):
    // - the stream is drained before the host copy can be freed (Zeus 04 F3);
    // - the copy is unregistered once;
    // - if the experts had left the tables, they are put back (the chunk still holds them: it is freed only after
    //   publication).
    // The read then goes on without this loan (err cleared, as for a loan with no host memory). If the tables cannot
    // be restored, err stands and the read fails.
    bool loan_unwind(CacheLoans::Lent& ln, uint8_t* c, const std::vector<char>& changed, bool tables_changed,
                     const char* where, std::string& err) {
        (void) cudaStreamSynchronize(cs);
        (void) cudaGetLastError();
        if (ln.registered) {
            cudaHostUnregister(ln.host.get());
            ln.registered = false;
        }
        if (!tables_changed) return false;   // (nothing left the cache: err as the failure set it)
        const int64_t NE = g.n_expert;
        for (size_t i = 0; i < ln.ex.size(); ++i) {
            const auto [l, e] = ln.ex[i];
            layers[(size_t) (l - lo)].dev_blob[(size_t) e] = c + ln.off[i];
            gpu_set[(size_t) l * (size_t) NE + (size_t) e] = 1;
        }
        std::string e2;
        for (size_t i = 0; i < layers.size(); ++i)
            if (changed[i] && !sync_tab(layers[i], e2)) return false;   // the tables are not valid again: err stands
        if (!ok(cudaStreamSynchronize(cs), "loan restore", e2)) return false;
        std::fprintf(stderr, "istos: a cache loan failed at %s (%s); its %zu experts are back in the cache, and the read goes on without it\n",
                     where, err.c_str(), ln.ex.size());
        err.clear();
        return false;
    }
    bool loan_fail_done = false;   // QE_LOAN_FAIL_TEST: the one simulated failure has happened
    bool restore_lent(std::string& err);
    // a lent expert's bytes to copy: its slot as carved (QE_SLOT_BY_SIZE: its own size, so a copy never runs into the
    // next expert's slot or past the chunk); the slot's size stays in dev_cap through the loan
    size_t lent_bytes_of(int l, int e) const {
        const LayerState& st = layers[(size_t) (l - lo)];
        return slot_by_size && st.trellis ? expert_bytes(st.lt, e) : (size_t) st.lt.experts.blob_bytes();
    }
    using Pool = WorkerPool;   // model/worker_pool.hpp: the CPU experts' workers (also the read and lookahead pools)
    Pool pool;
    // the prompt path's expert reads from the model file: their own threads (QE_READ_THREADS, default 12;
    // 0: the CPU experts' pool), started at the first read
    Pool rpool;
    int read_threads = -1;
    // The pool the file reads run on, starting the read threads the first time (model/read_settings.hpp).
    Pool& read_pool() {
        if (read_threads < 0) {
            read_threads = read_threads_from(std::getenv("QE_READ_THREADS"));
            if (read_threads > 1) rpool.start(read_threads - 1);
        }
        return read_threads > 1 ? rpool : pool;
    }
    // the router lookahead (QE_LOOKAHEAD): model/lookahead.hpp
    // the batched GDN commit (Ares review 14; formerly QE_GDN_BATCH_COMMIT=1): every GDN layer's state, qkv, h, gate and beta rows are views
    // into one allocation per array at a fixed stride, so a verify window's commit runs the vendored gdn_commit_layers:
    // two launches for all 36 recurrent layers instead of two per layer. Its kernels run gdn_step_commit_body and the
    // conv commit per layer exactly as the per-layer launches do (blockIdx picks the layer): no bit changes. Same
    // memory: the per-layer allocations it replaces, rounded to 256 bytes.
    bool gdn_batch = false;
    Dev gdn_all, gqkv_all, ghb_all, ggate_all, gbeta_all;
    int64_t gdn_n = 0, gdn_stride = 0, gqkv_stride = 0, ggb_stride = 0;   // GDN layers, floats per layer per array
    int gdn_first = -1, gdn_next = 0;                                     // its first layer; views handed out so far
    long n_commit_batched = 0;
    Dev pick_rows_out, pick_rows_hist;     // pick_rows: the window's picks and its rows' penalty histories
    // shared expert early (Ares review 14; formerly QE_SHARED_EARLY=1): the shared expert's graph is queued right after the cache hits,
    // before the host waits for the routing, so the GPU runs it while the host reads the ids, places the experts and
    // starts their reads. It reads only the mixed rows and its own weights and writes its own buffers (none of which
    // the hits touch); same stream, same kernels, so no bit changes. Only with the event wait (hits queued): with a
    // whole-stream sync the wait would include it.
    // QE_TRELLIS_MULTI=1 (default off): a decode window's trellis products of one pass (gate and up of every width, or
    // down of every width) go out as ONE launch (trellis_mv_multi: each block runs its own call's warps unchanged, so
    // the same bits); separate small launches left most of the GPU idle (pack A: 8 per phase, a few experts each)
    bool trellis_multi = false;
    // QE_SKIP_LOGICAL=1 (default off; an A/B tool, Ares review 20): the keep/skip decisions (and, on served layers, the
    // GPU/CPU/PCIe ones) follow cfg.logical_set, the default rule's initial VRAM set, not the physical cache. Trellis
    // layers' physical residency then only picks cached kernels or a PCIe copy, which compute the same bits; served
    // layers keep their initial physical sets (no adaptive swaps there in this mode; the physical set contains the
    // logical one, which is a prefix of the same ranking). Two arms that differ only in physical placement then route
    // the same work and give the same outputs, so a speed difference is delivery.
    bool skip_logical = false;
    // QE_TRELLIS_LRU=1 (default off; Ares review 26): a trellis layer's decode miss is uploaded straight into a VRAM
    // slot of its own layer instead of the window's staging, evicting the least recently used expert whose slot holds
    // it (never one this window routes); when no slot fits, the staging as before. The miss stays a miss for this
    // window (same copy order, same fences, same kernels); from the next window on it is a cached hit. The slots are
    // the cache's own (no extra VRAM); ages start from the startup ranking (lowest ranked oldest) and every window's
    // kept entries refresh theirs in routing order. The trellis layers' heat swaps are off in this mode, and prompt
    // loans too. Placement only: a trellis expert computes the same bits from either place; with
    // QE_SKIP_LOGICAL the keep/skip decisions do not depend on it either. A slot is published to its newcomer only
    // once the window's copies are queued; a failure leaves it in a free list (neither owner is served from it).
    // The upload into a slot waits, as the staging's does, for ev_dfree (everything the main stream queued before the
    // previous trellis layer's end: every earlier reader of the evicted expert); the next window's readers follow the
    // window's copy wait on the main stream.
    // QE_TRELLIS_LRU_NOFIT_EVERY=N (diagnostic): every Nth admission takes the staging, to exercise that path.
    bool lru = false;
    int lru_nofit_every = 0;
    long lru_nofit_ctr = 0;
    std::vector<int64_t> lru_t;            // [layer - lo][expert]: last use (larger is newer)
    int64_t lru_clock = 0;
    // QE_TRELLIS_DECAY=1 (with QE_TRELLIS_LRU; default off; Ares review 31, held-out replay runs/day1130): the victim is
    // the fitting, unrouted cached expert with the lowest decayed count, ties to the oldest. Per layer, float32 counts
    // start at zero; each window adds 1 per kept (token, expert) entry (VRAM or PCIe, rejected draft rows included),
    // then every 4th window of that layer multiplies all counts by 0.7f (tools/replay/replay_heldout.py, arm decay).
    bool lru_decay = false;
    std::vector<float> lru_s;              // [layer - lo][expert]
    std::vector<int64_t> lru_calls;        // [layer - lo]
    struct LruPend { int e; void* slot; uint32_t cap; };
    std::vector<std::vector<LruPend>> lru_pend;                       // [layer - lo]: this window's admissions
    std::vector<std::vector<std::pair<void*, uint32_t>>> lru_free;    // [layer - lo]: slots left by a failure
    long n_lru_admit = 0, n_lru_nofit = 0;
    uint64_t lru_admit_bytes = 0;
    size_t slot_cap(const LayerState& st, int e) const {
        return st.dev_cap[(size_t) e] ? (size_t) st.dev_cap[(size_t) e] : (size_t) st.lt.experts.blob_bytes();
    }
    // a slot of layer l for expert e (a decode miss), or nullptr (the staging): a free one first, else the oldest
    // cached expert not routed in this window whose slot holds e
    void* lru_take(LayerState& st, int l, int e, const int32_t* hid, int n) {
        const size_t need = expert_bytes(st.lt, e), li = (size_t) (l - lo);
        auto& fr = lru_free[li];
        for (size_t k = 0; k < fr.size(); ++k)
            if ((size_t) fr[k].second >= need) {
                lru_pend[li].push_back({e, fr[k].first, fr[k].second});
                fr.erase(fr.begin() + (std::ptrdiff_t) k);
                ++n_lru_admit;
                lru_admit_bytes += need;
                return lru_pend[li].back().slot;
            }
        if (lru_nofit_every > 0 && ++lru_nofit_ctr % lru_nofit_every == 0) { ++n_lru_nofit; return nullptr; }
        if (vc_on)
            if (void* c = vc_carve(need)) {
                lru_pend[li].push_back({e, c, (uint32_t) ((need + 255) & ~(size_t) 255)});
                ++n_lru_admit;
                lru_admit_bytes += need;
                return c;
            }
        const int64_t NE = g.n_expert;
        const int64_t* ts = lru_t.data() + li * (size_t) NE;
        int v = -1;
        for (int x = 0; x < (int) NE; ++x) {
            if (st.dev_blob[(size_t) x] == nullptr || slot_cap(st, x) < need) continue;
            if (v >= 0) {
                if (lru_decay) {
                    const float* sc = lru_s.data() + li * (size_t) NE;
                    if (sc[x] > sc[v] || (sc[x] == sc[v] && ts[x] >= ts[v])) continue;
                } else if (ts[x] >= ts[v]) {
                    continue;
                }
            }
            bool routed = false;
            for (int i = 0; i < n && !routed; ++i) routed = hid[i] == x;
            if (!routed) v = x;
        }
        if (v < 0) { ++n_lru_nofit; return nullptr; }
        void* slot = st.dev_blob[(size_t) v];
        const uint32_t cap = (uint32_t) slot_cap(st, v);
        st.dev_blob[(size_t) v] = nullptr;   // (its device table entry goes at the publication, in this layer's turn)
        st.dev_cap[(size_t) v] = 0;
        gpu_set[(size_t) l * (size_t) NE + (size_t) v] = 0;
        lru_pend[li].push_back({e, slot, cap});
        ++n_lru_admit;
        lru_admit_bytes += need;
        return slot;
    }
    // the window's admissions of layer l join the cache (good) or, after a failure, go to the free list
    bool lru_publish(LayerState& st, int l, bool good, std::string& err) {
        const size_t li = (size_t) (l - lo);
        if (lru_pend[li].empty()) return true;
        const int64_t NE = g.n_expert;
        for (const LruPend& p : lru_pend[li]) {
            if (good) {
                st.dev_blob[(size_t) p.e] = p.slot;
                st.dev_cap[(size_t) p.e] = p.cap;
                gpu_set[(size_t) l * (size_t) NE + (size_t) p.e] = 1;
            } else {
                lru_free[li].emplace_back(p.slot, p.cap);
            }
        }
        lru_pend[li].clear();
        return sync_tab(st, err);
    }
    // QE_VAR_CONTEXT=<cells> (default off; owner design 2026-11-30, ENGINE_SPEED_PUSH.md "Variable context"; needs
    // QE_TRELLIS_LRU): the attention layers' int8 K/V codes for cells >= vc_cur are lent to the expert cache. Codes are
    // page-major ([page][kv_head][page_size][head_dim], identity page table), so with a page-aligned boundary the lent
    // cells are one contiguous tail of each k_q and v_q. A trellis decode miss with no free slot is carved from those
    // tails (top down, so the cells reclaimed first are carved last) before an LRU victim is taken. Before a window or
    // prompt chunk writes a cell at or past vc_cur - QE_VAR_CONTEXT_MARGIN, the boundary moves up by whole steps of
    // QE_VAR_CONTEXT_STEP cells (2048) at that window boundary: every stream is drained, adaptive copies applied, each
    // cached expert whose slot starts in the returned cells is dropped (as an eviction: no host copy is lost, the store
    // or the file still has it), the returned bytes are zeroed (the reset's invariant: unused cells are zero) and the
    // device tables are synced. reset() zeroes only the cells below vc_cur and lends everything from the start
    // boundary again. The scales, the indexer pools and the draft layer's cells are not lent.
    bool vc_on = false;
    bool vc_carve_on = true;                 // QE_VAR_CONTEXT_CARVE=0: lend and return cells but place no expert there
                                             // (a check: the replies then equal those without QE_VAR_CONTEXT)
    int64_t vc_start = 0, vc_cur = 0, vc_step = 2048, vc_margin = 256;
    size_t vc_row = 0;                       // code bytes per cell in one buffer (n_head_kv * head_dim)
    struct VcRegion { uint8_t* buf; uint8_t* top; };   // a k_q or v_q; carved down from its end to `top`
    std::vector<VcRegion> vc_reg;
    long n_vc_carve = 0, n_vc_reclaim = 0, n_vc_drop = 0;
    size_t vc_carve_bytes = 0;
    uint8_t* vc_low(const VcRegion& r) const { return r.buf + (size_t) vc_cur * vc_row; }
    uint8_t* vc_end(const VcRegion& r) const { return r.buf + (size_t) max_cells * vc_row; }
    // a slot of `need` bytes in the lent cells, or nullptr
    void* vc_carve(size_t need) {
        if (!vc_carve_on) return nullptr;
        const size_t n = (need + 255) & ~(size_t) 255;
        for (VcRegion& r : vc_reg) {
            const uint8_t* lo_p = vc_low(r);
            if (r.top < lo_p || (size_t) (r.top - lo_p) < n) continue;
            r.top -= n;
            ++n_vc_carve;
            vc_carve_bytes += n;
            return r.top;
        }
        return nullptr;
    }
    // does a slot starting at p lie in cells [from, to) of a lent buffer?
    bool vc_in(const void* p, int64_t from, int64_t to) const {
        const uint8_t* q = (const uint8_t*) p;
        for (const VcRegion& r : vc_reg)
            if (q >= r.buf + (size_t) from * vc_row && q < r.buf + (size_t) to * vc_row) return true;
        return false;
    }
    bool vc_reclaim(int64_t to, std::string& err);
    bool vc_ensure(int64_t pos_end, std::string& err) {
        if (!vc_on || pos_end + vc_margin <= vc_cur) return true;
        int64_t to = std::min<int64_t>(max_cells, ((pos_end + vc_margin + vc_step - 1) / vc_step) * vc_step);
        to = std::max(to, std::min<int64_t>(max_cells, vc_cur + vc_step));
        return vc_reclaim(to, err);
    }
    // QE_TRACE_EXPERTS=<file> (default off; Ares review 23): an ordered record of expert delivery for CPU replay, written
    // by the decode thread through a large buffer; it changes no decision. Lines (comma-separated):
    //   W,win,pos0,T                     a forward window
    //   D,win,layer,e:rank:tok:kind;...  every routed entry after placement (kind 0 VRAM, 1 PCIe, -1 CPU, -2 skipped, 3 f64)
    //   S,win,layer,e,src,bytes          a PCIe upload's source (store, slot, file, own)
    //   G,win,layer,front,cached,wait,miss,copies   device ms for the layer (with QE_PROFILE_GPU)
    //   A,win,layer,in,out               an adaptive swap chosen
    //   R,win,layer,w;w;...              the router's top-10 weights, in D's entry order (Ares review 32: weights before
    //                                    any probability tail-skip sweep). Read after a stream sync: tracing only.
    FILE* trace = nullptr;
    long trace_win = 0;
    // QE_PROFILE_GPU=1 (with QE_PROFILE): device time per trellis layer from CUDA events, read once per window after the
    // head's sync: front (layer start to its first expert kernel), cached experts' kernels, the wait for the misses'
    // copies, the misses' kernels, and the copies on the copy stream. Events: 0 layer start, 1 kernels start, 2 cached
    // kernels done, 3 copies awaited, 4 miss kernels done, 5 copies start, 6 copies done (on the copy stream).
    // Ares review 30, the front split (same stream, same clock): 7 router done (after the front graph, before the host
    // waits for the ids), 9 shared expert queued (the GPU reaches it once the host has woken and launched it), 8 shared
    // expert done. So front = router kernels (0-7) + host wake and launch (7-9) + shared expert (9-8) + host planning
    // exposed (8-1: the plan built and uploaded before the first resident kernel). prof_tr_plan: host seconds from the router
    // sync returning to the first resident kernel's submission.
    bool prof_gpu = false;
    double prof_tr_plan = 0.0;
    std::chrono::steady_clock::time_point tr_sync_t{};
    // QE_PCIE_READY_FIRST=1 (default off; Ares review 18): a trellis layer's deferred miss uploads go out as each source is
    // ready: stored and read-ahead-ready experts at once, in-flight slots as they finish (one deadline), the rest through
    // the store/reader fallback. Each keeps its staging place and the copy fence, so the kernels read the same bytes.
    bool ready_first = false;
    std::vector<std::array<cudaEvent_t, 12>> gp_ev;
    std::vector<uint16_t> gp_mask;
    double gp_s[9] = {};   // front, cached kernels, copy wait, miss kernels, copies; router, wake, shared, plan (s)
    long gp_layers = 0;
    void gp_rec(int l, int i, cudaStream_t s) {
        if (!prof_gpu) return;
        auto& a = gp_ev[(size_t) (l - lo)];
        if (a[(size_t) i] == nullptr && cudaEventCreate(&a[(size_t) i]) != cudaSuccess) { (void) cudaGetLastError(); return; }
        if (cudaEventRecord(a[(size_t) i], s) != cudaSuccess) { (void) cudaGetLastError(); return; }
        gp_mask[(size_t) (l - lo)] |= (uint16_t) (1u << i);
    }
    void gp_collect() {   // after the window's head sync: every recorded event has completed
        if (!prof_gpu) return;
        auto el = [&](const std::array<cudaEvent_t, 12>& a, uint16_t mk, int i, int j) -> double {
            if (!(mk & (1u << i)) || !(mk & (1u << j))) return 0.0;
            float ms = 0.f;
            if (cudaEventElapsedTime(&ms, a[(size_t) i], a[(size_t) j]) != cudaSuccess) { (void) cudaGetLastError(); return 0.0; }
            return ms > 0.f ? ms / 1000.0 : 0.0;
        };
        for (size_t k = 0; k < gp_ev.size(); ++k) {
            const uint16_t mk = gp_mask[k];
            if (mk == 0) continue;
            const auto& a = gp_ev[k];
            gp_s[0] += el(a, mk, 0, 1);
            gp_s[1] += el(a, mk, 1, 2);
            gp_s[2] += el(a, mk, 2, 3);
            gp_s[3] += el(a, mk, 3, 4);
            gp_s[4] += el(a, mk, 5, 6);
            gp_s[5] += el(a, mk, 0, 7);
            gp_s[6] += el(a, mk, 7, 9);
            gp_s[7] += el(a, mk, 9, 8);
            gp_s[8] += el(a, mk, 8, 1);
            if (trace)
                std::fprintf(trace, "G,%ld,%d,%.4f,%.4f,%.4f,%.4f,%.4f\n", trace_win, lo + (int) k, el(a, mk, 0, 1) * 1e3, el(a, mk, 1, 2) * 1e3,
                             el(a, mk, 2, 3) * 1e3, el(a, mk, 3, 4) * 1e3, el(a, mk, 5, 6) * 1e3);
            ++gp_layers;
            gp_mask[k] = 0;
        }
    }
    ExpertUse use;  // QE_EXPERT_USE: how often each expert is used, for a placement list (model/expert_use.hpp)
    JoinTimes jt;   // QE_JOIN_TIMES: who waits for whom when a layer's experts are split (model/join_times.hpp)
    // A layer whose missing experts are shared between the processor and the card (all default off):
    // QE_SPLIT_TABLE=n0,n1,...: how many of a window's missing experts the card computes after a copy, by how many are
    // missing (the last value for more), in place of --pcie-frac. QE_JOIN_FLUSH=1: the queued copies and kernels are handed
    // to the card before the processor starts (WDDM otherwise may hold them until the next wait). QE_COPY_ASIDE=1: an
    // ordinary layer's copies on the decode copy stream, beside the resident experts' kernels, as a trellis layer's.
    // QE_HOST_READS (default on): what the host hands to a split layer, the processor's rows and the missing experts' plan, is
    // read by the card itself from page-locked memory. A copy command idles the card for about 30 us on this Windows driver
    // (kernel_nodes), and each row and each of the plan's five arrays was one. =0: those copies, the same bits.
    float* rows_h = nullptr;              // [kMaxWindow * K][N], then one flag per entry; null: copies
    const float* rows_d = nullptr;        // the same through the card's addresses
    const uint8_t* pin_plan_d = nullptr;  // pin_plan through the card's addresses; null: copies
    size_t rows_cap = 0;                  // kMaxWindow * K
    int32_t* rows_here() const { return (int32_t*) (rows_h + rows_cap * (size_t) g.n_embd); }
    const int32_t* rows_here_d() const { return (const int32_t*) (rows_d + rows_cap * (size_t) g.n_embd); }
    std::vector<int> split_table;
    bool join_flush = false, copy_aside = false;
    std::vector<int32_t> pick_rows_h;
    Lookahead la;   // model/lookahead.hpp: the router lookahead's state, threads and slots
    // trellis layers: per-entry blob pointers, the window's fp16 activations and the kernel's scratch; how many
    // blobs the PCIe staging holds (16, Strata's cap, or every routed expert of a window when a layer is trellis)
    Dev tr_eptr, tr_x16, tr_scratch;
    Dev tr_mix;                       // the window's trellis plan on the device (kTrMixSlot bytes)
    Dev tr_dev_ws;                    // QE_TRELLIS_FAST: the device plan's workspace (trellis_dev_bytes), shared by the
                                      // layers (one stream: a layer's plan follows the last layer's kernels)
    uint8_t* tr_mix_h = nullptr;      // page-locked: one kTrMixSlot per layer
    // QE_TRELLIS_PLAN_MAPPED=1 (default off; Ares review 31, NInfer): tr_mix_h is allocated mapped and a copy kernel on
    // the compute stream reads it through tr_mix_hd, in place of cudaMemcpyAsync. Same bytes, same buffer, same order.
    bool plan_mapped = false;
    uint8_t* tr_mix_hd = nullptr;
    static constexpr size_t kTrMixSlot = 16384;
    static constexpr size_t kGrpSlot = 2048;   // a prompt group's trellis launch plan (16 experts x 3 projections)
    static constexpr size_t kGxSlot = 256;     // a prompt group's grouped-native plan: 16 blob pointers and the count
    bool any_prompt_grouped = false;
    int pcie_cap = 16;
    bool any_trellis = false;
    // The CPU experts' own pool: Strata's (kernels/cpu/pool.hpp), one worker pinned to each physical core with the
    // host thread on its own, every expert's rows split over all of them. QE_STRATA_POOL=0: the engine's pool above.
    std::unique_ptr<strata::kernels::cpu::ExpertPool> epool;
    std::unique_ptr<MtpDraft> mtp;   // the draft layer (after the stream: destroyed before it)
    // Five mixed attention inputs for the block drafter, kept separately for prompt chunks and verify windows.
    // Its published hidden layers 19/23/27/31/35 correspond to the NEXT block's attention-side read.
    static constexpr int kDraftTaps = 5;
    Dev draft_taps;
#if defined(QE_MODEL_QWEN4_35B)
    std::unique_ptr<DFlash2> dflash2;
    int64_t tap_check_pos = -1;
    bool tap_check_seen = false;
#endif
    bool capture_draft_tap(Dev& buf, int stride, int layer, int row0, int rows, const float* mixed, std::string& err) {
        if (!buf.p || layer < 20 || layer > 36 || (layer - 20) % 4 != 0) return true;
        const size_t ix = (size_t) ((layer - 20) / 4 * stride + row0) * g.n_embd;
        return dcopy({{buf.as<float>() + ix, mixed, rows * g.n_embd}}, "DFlash2 target tap", err);
    }
#if defined(QE_MODEL_QWEN4_35B)
    bool inspect_draft_row(const Dev& buf, int stride, int row, const char* path, std::string& err) {
        dflash2_check::Features features;
        static_assert(kDraftTaps == dflash2_check::layers, "DFlash2 tap count");
        for (int j = 0; j < kDraftTaps; ++j) {
            const float* src = buf.as<float>() + (size_t) (j * stride + row) * g.n_embd;
            if (!ok(cudaMemcpyAsync(features[j].data(), src, sizeof(features[j]), cudaMemcpyDeviceToHost, cs),
                    "DFlash2 inspect target tap", err)) return false;
        }
        if (!ok(cudaStreamSynchronize(cs), "DFlash2 inspect target taps", err)) return false;
        const auto stats = dflash2_check::summarize(features);
        for (int j = 0; j < kDraftTaps; ++j) {
            const auto& s = stats[j];
            std::fprintf(stderr, "dflash2_tap pos=%lld layer=%d width=%d finite=%d nonzero=%d rms=%.9g min_delta=%.9g "
                         "s0=%.9g s1=%.9g s2=%.9g s3=%.9g path=%s\n",
                         (long long) tap_check_pos, 20 + 4 * j, (int) g.n_embd, s.finite, s.nonzero, s.rms, s.min_delta,
                         s.sketch[0], s.sketch[1], s.sketch[2], s.sketch[3], path);
        }
        tap_check_seen = true;
        return true;
    }
    bool extend_draft(const Dev& buf, int stride, int rows, int64_t begin, const char* path, std::string& err) {
        if (!tap_check_seen && tap_check_pos >= begin && tap_check_pos - begin < rows &&
            !inspect_draft_row(buf, stride, (int) (tap_check_pos - begin), path, err)) return false;
        for (int t = 0; t < rows; t += kMaxWindow) {
            const float* taps[kDraftTaps];
            for (int j = 0; j < kDraftTaps; ++j)
                taps[j] = buf.as<float>() + (size_t) (j * stride + t) * g.n_embd;
            if (!dflash2->extend(taps, std::min(kMaxWindow, rows - t), begin + t, err)) return false;
        }
        return true;
    }
#endif
    // The batched prompt path's workspace, allocated at the first chunk for chunks of up to T tokens.
    struct PromptWs {
        int T = 0;
        strata::prefill::Gemm gemm;
        std::unique_ptr<strata::prefill::mmq::Context> mmq;
        Dev tok, steps, R, grs, xn16, lo, lo16, gated, inj, mixed, mixed_bf, mixed_h, bo;
        Dev qkv, z, ab, gate, beta, hbuf, y, y_h;                                  // GDN
        Dev Kc, Vc, Qf, q, idx_raw, q_idx, sel_scores, sel_ids, attn, attn_h;      // QSA
        Dev logits, ids, w, sgate, sup, sh_h, shared, sg, slot, src, Xq, GU, H, Hq, Dm, bounds, ident, grp_gu, grp_d;
        Dev emb, e16, val, pgate;                                                  // embedding, PLE
        Dev pstage;   // two halves of kGroup blobs: the copy stream's device staging
        Dev tr_ptr;   // trellis layers: the chunk's expert blob pointers, in group order (device)
        unsigned long long* pin_trptr = nullptr;                                  // page-locked source of tr_ptr
        Dev tr_gmix;  // trellis layers: each group's launch plan (kGrpSlot bytes a group, device)
        uint8_t* pin_trgmix = nullptr;                                            // page-locked source of tr_gmix
        Dev gx_q8, gx_scr, gx_plan;   // prompt_grouped layers: the chunk's q8_1 rows, the kernel's scratch, the group plans
        uint8_t* pin_gx = nullptr;                                                // page-locked source of gx_plan
        Dev draft_taps;
        Dev arena;    // the buffers that are never live together share it (alloc_prompt_ws)
        int32_t *pin_ids = nullptr, *pin_tab = nullptr;                            // page-locked: ids down, tables up
        size_t gub_cap = 0, db_cap = 0;
        ~PromptWs() {
            if (pin_ids) cudaFreeHost(pin_ids);
            if (pin_tab) cudaFreeHost(pin_tab);
            if (pin_trptr) cudaFreeHost(pin_trptr);
            if (pin_trgmix) cudaFreeHost(pin_trgmix);
            if (pin_gx) cudaFreeHost(pin_gx);
        }
    };
    std::unique_ptr<PromptWs> pw;
    bool pw_kept = false;   // pw is the last read's, left by prompt_end for the next one: no read is running
    // est != nullptr: only the bytes it would allocate (no allocation)
    bool alloc_prompt_ws(int TTi, std::string& err, size_t* est = nullptr);   // the prompt buffers for chunks of up to TTi tokens
    // filling the host store after the start (the RAM tier), so that the first requests do not assemble blobs
    uint8_t* pin_stage = nullptr;   // page-locked staging for kStageBlobs experts (preload, the prompt path)
    // after the start: the experts outside both tiers are read into the OS file cache in the background, so a
    // first use during a request is a copy from the cache and not a run of page faults on the drive
    static constexpr int kStageBlobs = 64;
    int prompt_max = 0;            // 0: the path is not available
    PromptDepthPolicy depth;
    static constexpr int kSelBatch = 256, kGroup = 16;
    static constexpr size_t kMmqTail = 4096;
    // the open window (step_window with T >= 2 leaves it open; commit() closes it)
    Dev commit_buf, hist_snap, gz_w, gy_w;
    Dev rt_logits_w, rt_ids_w, sh_gate_w, sh_up_w, sh_g_w, sh_q8_w;   // the window form's router and shared expert
    int win_T = 0;
    int64_t win_pos0 = 0;
    int32_t win_tokens[kMaxWindow] = {};
    int32_t win_ple_prev[2] = {-1, -1};
    bool win_open = false, win_ple = false, defer_commit = false;
    // the cache's members (cfg.gpu_set to start with; the adaptive cache changes it) and the traffic it follows
    std::vector<uint8_t> gpu_set;
    std::vector<float> heat;       // [layer][expert]: decayed routing count (see adapt)
    long adapt_windows = 0, n_swaps = 0, n_swaps_trellis = 0;
    // QE_ADAPT_TRELLIS=1 (default off): Strata's adaptive rounds on trellis layers too. They were skipped because a
    // mixed pack's experts differ in size; a swap now copies each expert's own bytes (expert_bytes) into the slot
    // (blob_bytes, an upper bound of every expert's) and keys the store's places by each expert's own size, as
    // host_get carves them. A trellis expert is computed on the GPU whether cached or staged over PCIe (same blob
    // bytes, same kernels; each entry keeps its own rows), so where it sits changes no bit (the CPU routine's share of
    // trellis misses, QE_TRELLIS_CPU, was retired in December 2026).
    bool adapt_trellis = false;
    // Strata's adaptive tier (generate.cpp serve loop, adapt() and apply_pending()): after a window, the round picks
    // per layer the most-routed missing experts against the least-routed members (gain at least adapt_min_gain),
    // at most adapt_swaps of them; the members leave the cache at once (the CPU computes them meanwhile), the copies
    // go on their own stream, and the next window waits for them before the newcomers join (STRATA_ADAPT_LAG 1).
    // the commit's launch sequence as one CUDA graph (it reads the kept count and positions on the device)
    LayerState::GraphSlot commit_g;
    // Ares review 76: a window whose rows were all kept leaves every QSA indexer tail exactly as verify's append wrote
    // it (the commit's restore + re-append writes the same keys at the same positions), so its commit runs only the
    // recurrent (GDN) part, captured in its own graph. QE_COMMIT_FULL_SKIP=1 turns it on (A/B; off by default).
    LayerState::GraphSlot commit_full_g;
    long n_commit_full = 0;
    bool commit_full_skip_on() const { return settings.commit_full_skip; }   // QE_COMMIT_FULL_SKIP
    // set_head_picks(true): the head's greedy picks and non-finite flags on the device (Strata's verify head:
    // argmax_rows and the #879 guard logits_nonfinite_rows); only T ids and flags come back
    bool head_picks = false;
    // device-side acceptance (fused_tail): the full-window graph's head wait deferred; the accepted row and the picks
    // on the device; {a, picks} in mapped page-locked memory
    bool defer_head_wait = false, win_full = false, head_pending = false, tail_pending = false;
    void clear_window() {
        win_open = win_ple = win_full = head_pending = tail_pending = false;
        wtab_pos0 = -1;
        pos_uploaded = -1;
    }
    Dev acc_picks, acc_a;
    int32_t* acc_host = nullptr;
    Dev hp_ids_d, hp_arg_scr;
    int32_t* hp_ids = nullptr;   // page-locked
    uint32_t* hp_flags = nullptr;
    bool exchange = true;   // QE_ADAPT_EXCHANGE=0: no copy back (an evicted member is read from the model file)
    cudaStream_t as = nullptr;
    cudaEvent_t ev_adapt = nullptr, ev_cs = nullptr;
    // an exchange (Strata's resident RAM mode, resident_stage_swaps): the member's bytes are copied back from VRAM
    // into a place of the store before the newcomer's overwrite them; once landed the member is read from the store
    // and the newcomer's store place is recycled (it is in VRAM now)
    struct Pend {
        int l, e;
        void* dev;
        int out;
        uint8_t* back;
        const uint8_t* in_host;
        size_t need, need_back;   // different size classes in a mixed pack
        bool staged;
    };
    // the round's staging for newcomers past the host store's cap (page-locked, QE_ADAPT_STAGE slots, default 96);
    // reused by the next round, which starts only once this round's copies have landed (apply_pending)
    uint8_t* adapt_stage = nullptr;
    int adapt_stage_n = 0;
    bool adapt_from_file = true;
    long n_adapt_file = 0, n_adapt_recycled = 0;
    uint64_t adapt_recycled_bytes = 0;
    std::vector<Pend> pend;
    // QE_ADAPT_ROLL (default on): a round's copies leave layer by layer during its window, each layer's once the window
    // is done with it (sent while the host waits for the next layer's routing), not all of them behind the window: they
    // have most of a window to land, and the next one rarely waits. An expert still joins at the next window's start,
    // whatever the copies' timing, so a run repeats. Newcomers that have to be read from the model file stay with the
    // round behind the window (their reads would hold up a layer).
    bool roll = true, roll_now = false;
    int roll_next = -1, roll_left = 0, adapt_stage_used = 0;
    long roll_from_file = 0;
    std::vector<uint8_t> in_flight;   // [layer][expert]: in pend, coming or going
    void roll_begin() {               // at a window's start, behind apply_pending
        roll_next = -1;
        roll_from_file = 0;
        roll_left = std::max(0, cfg.adapt_swaps);
        roll_now = roll && !adapt_trellis && cfg.adapt_every > 0 && as != nullptr && !gpu_set.empty() && pend.empty() &&
                   (adapt_windows + 1) % cfg.adapt_every == 0;
    }
    bool roll_send(std::string& err, bool ran = false) {   // the layer the window has just left; ran: its kernels have run
        const int l = roll_next;
        roll_next = -1;
        if (!roll_now || l < 0) return true;
        if (!ran) (void) cudaStreamQuery(cs);   // WDDM: the next layer's front goes to the GPU before the host picks the swaps
        return adapt_layers(l, l + 1, true, err, ran);
    }
    // A failed copy fence or pointer-table update can leave the two tiers out of sync.
    // Resetting the sequence cannot repair the cache, so never reuse its staging in that case.
    bool adapt_failed = false;
    bool cache_ready(std::string& err) const {
        if (!adapt_failed) return true;
        err = "replay: adaptive cache failure requires a new replay";
        return false;
    }
    bool apply_pending(std::string& err) {
        if (!cache_ready(err)) return false;
        if (pend.empty()) return true;
        const auto tw0 = std::chrono::steady_clock::now();
        if (!ok(cudaEventSynchronize(ev_adapt), "adaptive copies", err)) {
            adapt_failed = true;
            return false;
        }
        if (prof) prof_adapt_wait += std::chrono::duration<double>(std::chrono::steady_clock::now() - tw0).count();
        const int64_t NE = g.n_expert;
        std::vector<char> changed(layers.size(), 0);
        for (const Pend& q : pend) {
            layers[(size_t) (q.l - lo)].dev_blob[(size_t) q.e] = q.dev;
            gpu_set[(size_t) q.l * (size_t) NE + (size_t) q.e] = 1;
            changed[(size_t) (q.l - lo)] = 1;
            if (q.back != nullptr) {
                const size_t base = (size_t) (q.l - lo) * (size_t) NE;
                // A batched read can have filled this slot while the download was pending.
                if (hs.publish(hs.at_index(base + (size_t) q.out), q.need_back, q.back) != q.back) {
                    ++n_adapt_recycled;
                    adapt_recycled_bytes += q.need_back;
                }
                if (!q.staged)   // the newcomer's store place is free now (a staged one had none)
                    hs.retire(base + (size_t) q.e, q.need, const_cast<uint8_t*>(q.in_host));
            }
        }
        for (const Pend& q : pend) in_flight[(size_t) q.l * (size_t) NE + (size_t) q.e] = in_flight[(size_t) q.l * (size_t) NE + (size_t) q.out] = 0;
        pend.clear();
        adapt_stage_used = 0;
        for (size_t i = 0; i < layers.size(); ++i)
            if (changed[i] && !sync_tab(layers[i], err)) {
                adapt_failed = true;
                return false;
            }
        return true;
    }
    // Behind a window. With roll_now its layers' copies are under way: the last layer's, then what has to come from the
    // model file.
    bool adapt_round(std::string& err) {
        if (!cache_ready(err)) return false;
        if (!roll_now && !pend.empty()) return true;   // the previous copies are still in flight (as Strata)
        if (roll_now ? !roll_send(err) || (roll_from_file > 0 && !adapt_layers(lo, hi, false, err)) : !adapt_layers(lo, hi, false, err)) return false;
        const float decay = (float) cfg.adapt_decay;
        for (float& h : heat) h *= decay;
        return true;
    }
    // The swaps of layers [from, to): chosen, fenced and queued. in_ram: only newcomers the host store holds. ran: these
    // layers' kernels have run, so nothing has to be fenced.
    bool adapt_layers(int from, int to, bool in_ram, std::string& err, bool ran = false) {
        const auto tr0 = std::chrono::steady_clock::now();
        struct RoundTime { Impl* m; std::chrono::steady_clock::time_point t0;
            ~RoundTime() { if (m->prof) m->prof_adapt_round += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); } } rt{this, tr0};
        const int64_t NE = g.n_expert;
        const float min_use = (float) cfg.adapt_min_use, min_gain = (float) cfg.adapt_min_gain;
        const int most = roll_now ? roll_left : std::max(0, cfg.adapt_swaps);
        in_flight.resize(gpu_set.size(), 0);
        struct Swap { float gain; int l, in, out; };
        std::vector<Swap> swaps;
        std::vector<std::pair<float, int>> cand, vict;
        for (int l = from; l < to; ++l) {
            if (layers[(size_t) (l - lo)].trellis && (!adapt_trellis || lru)) continue;
            if (skip_logical && !layers[(size_t) (l - lo)].trellis) continue;   // (QE_SKIP_LOGICAL: served sets frozen)
            cand.clear();
            vict.clear();
            const float* u = heat.data() + (size_t) l * (size_t) NE;
            const uint8_t* gs = gpu_set.data() + (size_t) l * (size_t) NE;
            const uint8_t* fly = in_flight.data() + (size_t) l * (size_t) NE;
            for (int e = 0; e < (int) NE; ++e) {
                if (gs[e]) vict.emplace_back(u[e], e);
                else if (u[e] >= min_use && u[e] > 0.0f && !fly[e]) {
                    if (in_ram && hs.at(l, e).load(std::memory_order_acquire) == nullptr) ++roll_from_file;
                    else cand.emplace_back(u[e], e);
                }
            }
            if (cand.empty() || vict.empty()) continue;
            std::sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.first > b.first; });
            if (slot_by_size && layers[(size_t) (l - lo)].trellis) {
                // hottest newcomer first; its victim: the coldest member whose slot holds it (unused this round)
                const LayerState& st = layers[(size_t) (l - lo)];
                std::sort(vict.begin(), vict.end(), [](auto& a, auto& b) { return a.first < b.first; });
                std::vector<char> taken(vict.size(), 0);
                for (const auto& c : cand) {
                    const size_t need = expert_bytes(st.lt, c.second);
                    size_t v = 0;
                    while (v < vict.size() && (taken[v] || (size_t) st.dev_cap[(size_t) vict[v].second] < need ||
                                               st.dev_blob[(size_t) vict[v].second] == nullptr)) ++v;
                    if (v == vict.size()) { ++n_swaps_nofit; continue; }
                    if (c.first < vict[v].first + min_gain) continue;   // no member worth replacing for this one
                    taken[v] = 1;
                    swaps.push_back({c.first - vict[v].first, l, c.second, vict[v].second});
                }
                continue;
            }
            const size_t nc = std::min(cand.size(), vict.size());
            std::partial_sort(vict.begin(), vict.begin() + (std::ptrdiff_t) nc, vict.end(),
                              [](auto& a, auto& b) { return a.first < b.first; });
            for (size_t i = 0; i < nc; ++i) {
                if (cand[i].first < vict[i].first + min_gain) break;
                swaps.push_back({cand[i].first - vict[i].first, l, cand[i].second, vict[i].second});
            }
        }
        std::sort(swaps.begin(), swaps.end(), [](const Swap& a, const Swap& b) { return a.gain > b.gain; });
        if (adapt_trellis) {
            // trellis layers' swaps get their own budget, so the native layers' rounds are exactly those without them
            std::vector<Swap> nat, tre;
            for (const Swap& sw : swaps) (layers[(size_t) (sw.l - lo)].trellis ? tre : nat).push_back(sw);
            if ((int) nat.size() > most) nat.resize((size_t) most);
            if ((int) tre.size() > most) tre.resize((size_t) most);
            swaps = nat;
            swaps.insert(swaps.end(), tre.begin(), tre.end());
        } else if ((int) swaps.size() > most) swaps.resize((size_t) most);
        roll_left -= (int) swaps.size();
        if (trace)
            for (const Swap& sw : swaps) std::fprintf(trace, "A,%ld,%d,%d,%d\n", trace_win, sw.l, sw.in, sw.out);
        if (!swaps.empty()) {
            // nothing queued on the window's stream may still read a member being replaced
            if (!ran && (!ok(cudaEventRecord(ev_cs, cs), "adapt fence", err) || !ok(cudaStreamWaitEvent(as, ev_cs, 0), "adapt fence", err)))
                return false;
            std::vector<char> changed(layers.size(), 0);
            // where each newcomer comes from: the host store (filled on first use), else past the store's cap the
            // model file, read into the round's page-locked staging (Strata reads such an expert from the file too;
            // skipping it made the swaps depend on what the store happened to hold). QE_ADAPT_FROM_FILE=0: skipped.
            std::vector<const uint8_t*> srcs(swaps.size(), nullptr);
            std::vector<char> staged(swaps.size(), 0);
            std::vector<int> missing;
            const auto tg0 = std::chrono::steady_clock::now();
            for (size_t i = 0; i < swaps.size(); ++i) {
                srcs[i] = host_get(swaps[i].l, layers[(size_t) (swaps[i].l - lo)].lt, swaps[i].in, err);
                err.clear();
                if (srcs[i] == nullptr && adapt_from_file) missing.push_back((int) i);
            }
            if (!missing.empty()) {
                if (adapt_stage == nullptr) {
                    adapt_stage_n = settings.adapt_stage;   // QE_ADAPT_STAGE
                    if (cudaHostAlloc((void**) &adapt_stage, (size_t) adapt_stage_n * max_blob, cudaHostAllocDefault) != cudaSuccess) {
                        (void) cudaGetLastError();
                        adapt_stage = nullptr;
                        adapt_stage_n = 0;
                        adapt_from_file = false;   // not retried every round
                    }
                }
                // (behind the places this window's round has filled already: their copies may still read them)
                if ((int) missing.size() > adapt_stage_n - adapt_stage_used) missing.resize((size_t) std::max(0, adapt_stage_n - adapt_stage_used));
                const int stage0 = adapt_stage_used;
                adapt_stage_used += (int) missing.size();
                std::function<void(int)> rd = [&](int k) {
                    const Swap& sw = swaps[(size_t) missing[(size_t) k]];
                    uint8_t* dst = adapt_stage + (size_t) (stage0 + k) * max_blob;
                    std::string e2;
                    if (model->expert_blob_read(layers[(size_t) (sw.l - lo)].lt, sw.in, dst, e2)) {
                        srcs[(size_t) missing[(size_t) k]] = dst;
                        staged[(size_t) missing[(size_t) k]] = 1;
                    }   // a failed read leaves the newcomer out of this round
                };
                Pool& rp = read_pool();   // started here even when nothing is missing, as before
                if (!missing.empty()) rp.run((int) missing.size(), rd);
                n_adapt_file += (long) missing.size();
            }
            if (prof) prof_adapt_get += std::chrono::duration<double>(std::chrono::steady_clock::now() - tg0).count();
            // Keep unpublished buffers out of the free list until copies are known to be finished.
            // The outgoing members have left the device tables even if the round cannot complete.
            pend.reserve(pend.size() + swaps.size());
            auto fail_round = [&]() {
                adapt_failed = true;
                const bool drained = cudaStreamSynchronize(as) == cudaSuccess;
                (void) cudaGetLastError();
                if (drained)
                    for (const Pend& q : pend)
                        if (q.back != nullptr) hs.give_back(q.need_back, q.back);
                pend.clear();
                return false;
            };
            for (size_t si = 0; si < swaps.size(); ++si) {
                const Swap& sw = swaps[si];
                LayerState& st = layers[(size_t) (sw.l - lo)];
                const uint8_t* src = srcs[si];
                if (src == nullptr) continue;   // past the cap and not read: not this round
                void* dev = st.dev_blob[(size_t) sw.out];
                const size_t bytes = (size_t) st.lt.experts.blob_bytes();       // the slot (every expert of the layer fits)
                // each expert's own bytes: equal to the slot for the served formats, smaller for a mixed trellis pack
                const size_t in_bytes = expert_bytes(st.lt, sw.in), out_bytes = expert_bytes(st.lt, sw.out);
                changed[(size_t) (sw.l - lo)] = 1;
                // a member never used (QE_PRELOAD=0): its share of the budget, with no expert bytes in it yet, so
                // nothing is copied back from it (Zeus review 01, Z1)
                const bool fresh = dev == nullptr;
                if (fresh) dev = blob_alloc(bytes, err);
                if (dev == nullptr) return fail_round();
                st.dev_blob[(size_t) sw.out] = nullptr;
                gpu_set[(size_t) sw.l * (size_t) NE + (size_t) sw.out] = 0;
                if (slot_by_size && st.trellis) {   // the slot moves with its size (never smaller than the newcomer here)
                    st.dev_cap[(size_t) sw.in] = st.dev_cap[(size_t) sw.out] ? st.dev_cap[(size_t) sw.out] : (uint32_t) bytes;
                    st.dev_cap[(size_t) sw.out] = 0;
                }
                // store places are keyed by their expert's own size (host_get carves expert_bytes rounded to 64)
                const size_t need = (in_bytes + 63) & ~(size_t) 63, need_back = (out_bytes + 63) & ~(size_t) 63;
                uint8_t* back = nullptr;
                const size_t ob = (size_t) (sw.l - lo) * (size_t) NE + (size_t) sw.out;
                if (exchange && !fresh && hs.at_index(ob).load(std::memory_order_acquire) == nullptr) {
                    std::lock_guard<std::mutex> lk(hs.mu);
                    back = hs.carve(need_back);
                }
                pend.push_back({sw.l, sw.in, dev, sw.out, back, src, need, need_back, staged[si] != 0});
                in_flight[(size_t) sw.l * (size_t) NE + (size_t) sw.in] = in_flight[(size_t) sw.l * (size_t) NE + (size_t) sw.out] = 1;
                if (back != nullptr && !ok(cudaMemcpyAsync(back, dev, out_bytes, cudaMemcpyDeviceToHost, as), "cache swap back", err)) return fail_round();
                if (!ok(cudaMemcpyAsync(dev, src, in_bytes, cudaMemcpyHostToDevice, as), "cache swap upload", err)) return fail_round();
                ++n_swaps;
                if (st.trellis) ++n_swaps_trellis;
            }
            if (!pend.empty() && !ok(cudaEventRecord(ev_adapt, as), "adapt event", err)) return fail_round();
            (void) cudaStreamQuery(as);   // WDDM: hand the copies to the GPU now (Strata #2188)
            for (size_t i = 0; i < layers.size(); ++i)
                if (changed[i] && !sync_tab(layers[i], err)) return fail_round();
        }
        return true;
    }
    bool sync_tab(LayerState& st, std::string& err) {
        // QE_SKIP_LOGICAL: a served layer's device table lists only logically resident experts (Ares review 21), so the
        // device-planned hits compute exactly what the host's logical plan keeps on the GPU
        const int lyr = lo + (int) (&st - layers.data());
        const uint8_t* ls = (skip_logical && !st.trellis && cfg.logical_set.size() == (size_t) (g.n_layers * g.n_expert))
                                ? cfg.logical_set.data() + (size_t) lyr * (size_t) g.n_expert : nullptr;
        for (size_t e = 0; e < st.dev_blob.size(); ++e)
            st.tab_h[e] = (ls != nullptr && !ls[e]) ? 0ull : (unsigned long long) (uintptr_t) st.dev_blob[e];
        // A trellis layer's device table is read by its device plan (QE_TRELLIS_FAST, trellis_dev_run). With that off it
        // has no reader, as after the first device plan's retirement (2026-12-04, ENGINE_SWITCH_RETIREMENTS.md), and the
        // copy is skipped. Zeus review 07 P1 measured the copy at about 4.6 us of host time each (Pack A, 1,065 per 64
        // tokens).
        if (st.trellis && !settings.trellis_fast) return true;
        // (from pageable memory: the call returns once the bytes are staged, so tab_h may change afterwards)
        return ok(cudaMemcpyAsync(st.tab.p, st.tab_h.data(), st.tab_h.size() * 8, cudaMemcpyHostToDevice, cs), "cache table", err);
    }
    // The one-token layer graphs read and write the pending slots directly (as the window path does), so a layer
    // copies nothing in or out (Zeus review 10 item 1); QE_T1_PEND=0 restores the copies through m.R / m.bo / m.inj_ffn
    // QE_SH_GCOMB (kZeus10Default; =0 off, =1 on): the window's shared-expert gate is applied in the combine (Zeus review 10, item 4)
    bool sh_gcomb_on() const { return settings.sh_gcomb; }   // QE_SH_GCOMB
    // The shared expert's gate then comes out of the router's launch (bf16_rows.hpp; same input). Fixed for the process.
    bool gate_with_router(int64_t T) const { return settings.sh_gcomb && bf16_rows_apply(g.n_embd, (int) T); }
    bool t1_pend_on() const { return settings.t1_pend; }     // QE_T1_PEND
    // The grouped launch's bounds (groups and entries): a one-token step has at most K of each, so it launches for K
    // instead of the window's kMaxWindow * K; the extra blocks only exit early (Ares review 61, item 1). The plan
    // buffers keep their window-sized layout. QE_T1_LAUNCH_CAP=0 launches for the whole window again. A T-row window
    // has at most T * K of each too (Zeus review 09, item 1: a 3-row window launched for 64, of which 24 can be used;
    // the kernels stride over gridDim.y, so the results do not change; QE_WIN_LAUNCH_CAP=0 keeps windows at cap).
    int64_t launch_cap(int T, int64_t K, int64_t limit) const {   // QE_T1_LAUNCH_CAP, QE_WIN_LAUNCH_CAP
        return settings.t1_launch_cap && (T == 1 || settings.win_launch_cap) ? std::min<int64_t>(limit, (int64_t) T * K) : limit;
    }
    // Ares review 61, item 3: a one-token step of a layer whose every expert has a VRAM slot needs no host round trip
    // at its router - the device plan (queue_hits) already launches all K experts - so the host queues the combine
    // and runs ahead. Only with nothing on the host that reads the router's choice: no trace, finite check or logical
    // skip set, and a trellis layer only with its own device plan (trellis_fast_ok); adaptive swaps and lookahead only
    // when every loaded layer is resident (nothing to move). full_res is computed once per token (at the first loaded
    // layer). QE_RESIDENT_FAST=0: the host waits as before.
    bool full_res = false;
    static bool layer_resident(const LayerState& st) {
        if (st.tab_h.empty()) return false;
        for (unsigned long long v : st.tab_h)
            if (v == 0) return false;
        return true;
    }
    bool resident_fast(int l, const LayerState& st) {
        const bool on = settings.resident_fast;   // QE_RESIDENT_FAST
        if (!on || trace != nullptr || use.on() || check_finite || (st.trellis && !trellis_fast_ok(st)) || skip_logical) return false;
        if (l == lo) {
            full_res = true;
            for (const LayerState& x : layers)
                if (!layer_resident(x)) { full_res = false; break; }
        }
        if (full_res) return true;
        return cfg.adapt_every <= 0 && !la.on && layer_resident(st);
    }
    // QE_TRELLIS_FAST (default on): a trellis layer may take the resident fast path above with its window planned on
    // the device (queue_trellis_fast), when the rest of resident_fast holds (every expert of the layer in VRAM). Not for
    // an FP8 pack, the LRU (its slots move at misses), a tail rank (the host plan's skip), or a layer without its
    // device tables.
    bool trellis_fast_ok(const LayerState& st) const {
        return settings.trellis_fast && st.trellis && !st.fp8 && st.tr_dkw.p != nullptr && !lru && cfg.tail_rank == 0;
    }
    // A fully resident trellis layer's window, planned and launched on the device. x is rounded to fp16 and the
    // entries' output rows zeroed (the down products add into them), then trellis_dev_run. Each product runs the host
    // plan's per-warp code, so the outputs are the same bits; the host reads nothing back.
    bool queue_trellis_fast(int l, int T, const int32_t* route_ids, const float* x, std::string& err) {
        LayerState& st = layers[(size_t) (l - lo)];
        const int64_t N = g.n_embd, FF = g.n_ff, K = g.n_expert_used;
        const int n = (int) (T * K);
        float* sg = tr_scratch.as<float>();
        float* su = sg + (size_t) n * (size_t) FF;
        void* sh = su + (size_t) n * (size_t) FF;   // the host plan's scratch layout, with every entry kept
        TrellisDevArgs a;
        a.tab = st.tab.as<unsigned long long>();
        a.kw = st.tr_dkw.as<uint8_t>();
        a.off = st.tr_doff.as<unsigned long long>();
        a.K = (int) K;
        a.NE = (int) g.n_expert;
        a.n = n;
        a.cap = (int) (kMaxWindow * K);
        for (int q = 0; q < 3; ++q)
            for (int kk = 0; kk < kTrellisDevWidths; ++kk) {
                TrellisMvCall& c = a.tmpl[q][kk];
                c.x16 = q < 2 ? (const void*) tr_x16.p : (const void*) sh;
                c.x_stride = q < 2 ? N : FF;
                c.out = q == 0 ? sg : q == 1 ? su : parts_w.as<float>();
                c.out_stride = q < 2 ? FF : N;
                c.lut = tr_table(st, q, kk < 4 ? kk + 1 : 8);
                c.rows = q < 2 ? (int) FF : (int) N;
                c.cols = q < 2 ? (int) N : (int) FF;
            }
        try {
            trellis_round_fp16(x, tr_x16.p, (int64_t) T * N, cs);
            if (!ok(cudaMemsetAsync(parts_w.p, 0, (size_t) n * (size_t) N * 4, cs), "parts zero", err)) return false;
            trellis_dev_run(route_ids, a, tr_dev_ws.p, sg, su, sh, FF, N, cs);
        } catch (const std::exception& e) {
            err = "replay layer " + std::to_string(l) + " (trellis device plan): " + e.what();
            return false;
        }
        return true;
    }
    // the window's expert rows zeroed, x quantized once, and the cache's share planned and launched on the device
    // (x_q8: nat_xq holds x's image already)
    bool queue_hits(int l, int T, const int32_t* ids, const float* x, std::string& err, bool x_q8 = false) {
        LayerState& st = layers[(size_t) (l - lo)];
        const int64_t N = g.n_embd, K = g.n_expert_used, cap = (int64_t) kMaxWindow * K;
        const int n = (int) (T * K);
        try {
            if (t1_fast) {
                // (every entry is planned and stored whole: nothing to zero)
            } else if (kernel_nodes) zero_f32(parts_w.as<float>(), (int64_t) n * N, cs);
            else if (!ok(cudaMemsetAsync(parts_w.p, 0, (size_t) n * (size_t) N * 4, cs), "parts zero", err)) return false;
            if (!st.float16 && !x_q8) sk::quantize_q8_1_rows(x, T, N, nat_xq.p, cs);   // verify.cpp:1645
            if (!(plan_done && plan_key == plan_key_of(l, T)))   // (route_topk_plan made it with the top-k)
                plan_cache_hits(ids, n, (int) K, st.tab.as<unsigned long long>(), hgrp_ptr.as<unsigned long long>(),
                                hgrp_start.as<int32_t>(), hent_dst.as<int32_t>(), hent_tok.as<int32_t>(), hn_groups.as<int32_t>(), cs);
            plan_done = false;
            const int64_t lc = launch_cap(T, K, cap);
            if (st.float16)
                float16_expert_grouped(st.gpu_layout, hgrp_ptr.as<unsigned long long>(), hgrp_start.as<int32_t>(), hn_groups.as<int32_t>(),
                                       hent_dst.as<int32_t>(), hent_tok.as<int32_t>(), lc, T, x, ex_scratch.p, parts_w.as<float>(), cs);
            else
                sk::native_expert_grouped(st.gpu_layout, hgrp_ptr.as<unsigned long long>(), hgrp_start.as<int32_t>(),
                                          hn_groups.as<int32_t>(), hent_dst.as<int32_t>(), hent_tok.as<int32_t>(), lc, lc,
                                          nat_xq.p, ex_scratch.p, parts_w.as<float>(), cs);
        } catch (const std::exception& ex) {
            err = "replay layer " + std::to_string(l) + " (the cache's share): " + ex.what();
            return false;
        }
        return true;
    }
    // CUDA graphs (QE_GRAPHS=0 turns them off)
    bool graphs = true;
    hooks::Watcher* watch = nullptr;   // watch_window: every layer waits for the host
    int gpart = 0;                 // front(): 0 the whole front, 1 up to the read-back and no wait (a graph's body)
    int64_t pos_uploaded = -1;     // the position whose step fields and per-head positions are on the device
    bool one_inputs(int64_t pos0, std::string& err) {   // those, for a one-token step
        if (pos_uploaded == pos0) return true;
        int32_t hstep[sk::kStepCount];
        sk::qsa_step_fill(hstep, pos0, s);
        std::vector<int32_t> hpos((size_t) (g.n_head + g.n_head_kv + g.idx_q_heads), (int32_t) pos0);
        if (!ok(cudaMemcpyAsync(step.p, hstep, sizeof hstep, cudaMemcpyHostToDevice, cs), "step", err) ||
            !ok(cudaMemcpyAsync(pos.p, hpos.data(), hpos.size() * 4, cudaMemcpyHostToDevice, cs), "pos", err))
            return false;
        pos_uploaded = pos0;
        return true;
    }
    bool step_now = false;   // a whole step's calls are being queued for its one graph: the host's inputs are up
    int64_t wtab_pos0 = -1;        // the window whose step and position tables are on the device
    int wtab_n = 0;
    float* pin_x = nullptr;        // page-locked read-back targets (a captured copy needs a fixed address)
    // a window's expert plan per layer, page-locked (pageable vectors only if the page-locked block cannot be had; the
    // QE_PIN_PLAN=0 switch was retired). A copy from
    // pageable memory synchronises the stream before it starts, so the host waited for the GPU at every layer; from
    // its own layer's slot the copies queue without waiting. A slot is rewritten only by the next window's same layer,
    // after that window's read-back has synchronised everything queued before it.
    uint8_t* pin_plan = nullptr;
    size_t plan_slot = 0;
    bool pin_plan_on = true;
    uint64_t prof_native_plans = 0;
    int32_t* pin_id = nullptr;
    // their device addresses (page-locked and mapped), for the kernel read-back; nullptr: copies (QE_KERNEL_NODES=0
    // or no mapping). With them a decode graph also zeroes its expert rows with a kernel, not a memset node.
    float* pin_x_d = nullptr;
    int32_t* pin_id_d = nullptr;
    bool kernel_nodes = false;
    // the one-token hyper-connection read with gr_fast.cu (the vendored read's arithmetic, spread for latency); QE_GR_FAST=0 off
    bool gr_fast = false;
    // gr_q8_read's counters: the 8-bit hyper-connection read with our own kernels on re-arranged matrices, which also
    // writes its output's q8_1 images; QE_GR_Q8=0: strata's kernels, the file's order and separate quantize launches
    Dev gr8_cnt;
    bool arrange_hc_q8(std::string& err);
    // the images a layer's mixer takes from the read before it, T rows: 0 none, 1 q8_1, 2 and its interleaved copy
    int mixer_images(int l, int T, std::string& err) const {
        const LayerState& st = layers[(size_t) (l - lo)];
        if (!st.gr8 || T > 4) return 0;
        const bool gdn = st.kind == LayerKind::Gdn;
        const char* const names[3] = {gdn ? "attn_qkv.weight" : "attn_k.weight", gdn ? "attn_gate.weight" : "attn_v.weight", "attn_q.weight"};
        const int64_t kv = g.n_head_kv * g.head_dim, out[3] = {gdn ? g.ssm_conv_channels : kv, gdn ? g.ssm_value_dim : kv, g.n_head * 2 * g.head_dim};
        int images = 0;
        for (int i = 0; i < (gdn ? 2 : 3); ++i) {
            const WeightRef* w = need(l, names[i], err);
            if (w != nullptr && w->native_data != nullptr)
                images = std::max(images, T >= 2 && sk::native_mmvq_il_supported(w->native_type, T, (int) out[i]) ? 2 : 1);
        }
        return images;
    }
    // whether a whole window's FFN-side read writes the images for the shared expert and the experts on the card
    static bool ffn_images(const LayerState& st, int T) { return st.gr8 && T <= 4 && !st.trellis; }
    // back() combines the expert rows straight from parts_w (a one-token graph step with kernel_nodes: their layout is
    // parts' own, so the restore copy is skipped)
    bool back_from_w = false;
    bool t1_gr = false;   // back() runs inside a one-token layer graph (T == 1, no residual out)
    bool t1_pd = false;   // front() runs inside a one-token layer graph on the pending slots
    bool plan_done = false;  // the router's launch already made this layer's device expert plan (route_topk_plan)
    int plan_key = -1;       // ... for plan_key_of(layer, T) (a stale flag from another layer or window size is ignored)
    bool t1_fast = false; // that layer's experts are all planned on the device (resident_fast): no read-back, no zeroing
    // The router's launch for layer l over T rows of `logits`, as model/route_choice.hpp decides: on a fast layer the
    // top-k and the device's expert plan in one launch (plan_done then tells queue_hits it is made), else the top-k
    // alone. It runs inside the caller's enqueue body, where the two copies of this code ran (Nyx review 01, finding
    // 3), so a captured graph replays the same launches and the plan flag is set and consumed in the same body.
    // In a step that is queued whole it tells the host the experts, and the inputs `x` of tokens that lack one (step_gates.hpp).
    // For a caller that keeps the routing (step_routing.hpp) a second launch leaves the choice in its memory; `row`: the
    // window's token that a call for one token is about.
    void route(int l, int T, bool fast_layer, const float* logits, int32_t* ids, float* weights, unsigned long long* tab, const float* x,
               int row = 0) {
        const RouteChoice c = route_choice(g.n_expert, g.n_expert_used, fast_layer);
        sk::RouterTell tell{};
        if (ahead_now)
            tell = {x, (int) g.n_embd, StepGates::experts(gates.card, l), ahead_x_d + (size_t) l * (size_t) (kMaxWindow * g.n_embd),
                    StepGates::inputs(gates.card, l)};
        plan_done = c.try_plan && sk::native_router_topk_plan(logits, ids, weights, T, tab, hgrp_ptr.as<unsigned long long>(),
                                                             hgrp_start.as<int32_t>(), hent_dst.as<int32_t>(),
                                                             hent_tok.as<int32_t>(), hn_groups.as<int32_t>(), cs,
                                                             ahead_now ? &tell : nullptr);
        plan_key = plan_key_of(l, T);
        if (!plan_done) {
            if (ahead_now) return;   // (the caller gives the recording up)
            if (c.kernel == RouteKernel::Top10Multi) sk::native_router_top10_multi(logits, ids, weights, T, cs);
            else sk::native_router_topk(logits, ids, weights, (int) g.n_expert, (int) g.n_expert_used, T, cs);
        }
        if (routes.on)
            readback_mapped(routes.card_weights(l, row), weights, T * (int) g.n_expert_used, routes.card_ids(l, row), ids,
                            T * (int) g.n_expert_used, cs);
    }
    RoutingRecord routes;   // keep_routing()
    // The residuals a caller of forward_window asks for (cap, mid): each layer's rows are put aside on the card right behind the
    // layer, and all of them go to page-locked memory in one copy behind the last. No layer waits for them; they are complete
    // when the head's own wait is over.
    Dev resid_d;
    float* resid_h = nullptr;
    bool resid_room(size_t floats, std::string& err) {
        if (resid_h != nullptr && floats * 4 <= resid_d.bytes) return true;
        if (!ok(cudaStreamSynchronize(cs), "residual sync", err)) return false;
        if (resid_h != nullptr) cudaFreeHost(resid_h);
        if (resid_d.p != nullptr) cudaFree(resid_d.p);
        resid_h = nullptr;
        resid_d.p = nullptr;
        return resid_d.alloc(floats * 4, err) &&
               ok(cudaHostAlloc((void**) &resid_h, floats * 4, cudaHostAllocDefault), "page-locked memory for the residuals", err);
    }
    // The rows of layer l, which has just been queued. After the layer: its write is still pending (the next layer's read folds it),
    // except at the last layer and at one with an adapter. Between mixer and experts: the rows that write goes on top of.
    bool resid_keep(int l, int T, float* after, float* between, std::string& err) {
        const int64_t n = (int64_t) T * g.hc * g.n_embd;
        const bool last = l == (int) g.n_layers - 1;
        try {
            if (last || !fold_pending) {
                if (!dcopy({{after, last ? sv_R.p : pend_R.p, n}}, "residual", err)) return false;
            } else {
                sk::gr_write_multi(pend_R.as<float>(), pend_bo.as<float>(), pend_inj.as<float>(), sk::GrShapes{g.n_embd, g.hc, g.hc_lr}, after, T, cs);
            }
            return between == nullptr || dcopy({{between, pend_R.p, n}}, "residual between", err);
        } catch (const std::exception& e) {
            err = "replay layer " + std::to_string(l) + " (residual): " + e.what();
            return false;
        }
    }
    // device-to-device copies of 4-byte words: one kernel with kernel_nodes, else one copy node each
    bool dcopy(std::initializer_list<DevCopy> cps, const char* what, std::string& err) {
        if (kernel_nodes) {
            copy_words(cps.begin(), (int) cps.size(), cs);
            return true;
        }
        for (const DevCopy& d : cps)
            if (!ok(cudaMemcpyAsync(d.dst, d.src, (size_t) d.words * 4, cudaMemcpyDeviceToDevice, cs), what, err)) return false;
        return true;
    }
    GraphCounts part_graphs, window_graphs[4][kMaxWindow + 1];   // layers 1..N-1, full, full with a split head, front
    template <class F>
    bool capture_graph(LayerState::GraphSlot& g, F&& enqueue) {   // records the launches on cs, runs none of them
        if (cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        bool queued = false;
        try { queued = enqueue(); } catch (...) { queued = false; }
        cudaGraph_t graph = nullptr;
        const bool ended = cudaStreamEndCapture(cs, &graph) == cudaSuccess && graph != nullptr;
        const bool ready = queued && ended && cudaGraphInstantiate(&g.exec, graph, 0) == cudaSuccess;
        if (graph != nullptr) cudaGraphDestroy(graph);
        if (!ready) {
            g.exec = nullptr;
            (void) cudaGetLastError();
        }
        return ready;
    }
    template <class F>
    bool graph_run(LayerState::GraphSlot& g, int key, F&& enqueue, GraphCounts* window = nullptr) {
        if (!graphs) return enqueue();   // also the per-layer calls inside a window recording
        return (window ? *window : part_graphs).run(g, key, enqueue, [&] { return capture_graph(g, enqueue); }, [&] {
            return cudaGraphLaunch(g.exec, cs) == cudaSuccess;
        });
    }
    // What one graph of a window holds: layers 1..N-1 (Layers), the whole window (Full) or, with QE_WIN_FRONT, its
    // embedding and layer 0 (Front) and then everything after them (Rest). Rest uses Full's slots: a replay runs its
    // full windows in one of the two ways only (win_in_h is set at creation or never).
    enum class WindowPart { Layers, Full, Front, Rest };
    template <class F>
    bool window_run(int T, WindowPart part, std::string& err, F&& body) {
        const bool layers_only = part == WindowPart::Layers, front = part == WindowPart::Front;
        const bool split = !layers_only && !front && split_now(T);
        auto& slot = layers_only ? whole_g[T] : front ? front_g[T] : split ? full_split_g[T] : full_g[T];
        auto& counts = window_graphs[layers_only ? 0 : front ? 3 : split ? 2 : 1][T];
        const int64_t n = front ? 1 : part == WindowPart::Full ? g.n_layers : g.n_layers - 1;
        return resident_window(graphs, fold_pending, n_fast, n_gpu, n, T * g.n_expert_used,
                               err, [&](auto enqueue) { return graph_run(slot, 0, enqueue, &counts); }, [&] {
                                   step_now = true;
                                   const bool r = body();
                                   step_now = false;
                                   return r;
                               });
    }
    // Every captured graph the replay owns, for one visitor. drop_graphs, and through it the destructor, release them
    // all here, so a new graph slot is listed once. (drop_graphs had left out full_split_g, so its
    // graphs outlived adapter activation and were never destroyed.)
    template <class F>
    void each_graph_slot(F&& f) {
        for (LayerState& st : layers) {
            for (auto& g : st.gs) f(g);
            for (auto& row : st.gsw)
                for (auto& g : row) f(g);
        }
        for (auto* gs : {whole_g, full_g, full_split_g, front_g})
            for (int i = 0; i <= kMaxWindow; ++i) f(gs[i]);
        for (auto& piece : ahead_g)
            for (auto& g : piece) f(g);
        f(commit_g);
        f(commit_full_g);
    }
    void drop_graphs() {
        each_graph_slot([](LayerState::GraphSlot& g) {
            if (g.exec != nullptr) cudaGraphExecDestroy(g.exec);
            g = LayerState::GraphSlot{};
        });
    }
    // A verify window's layers 1..n-1 as ONE graph per window size when every one of them takes the resident fast
    // path (step_window's wfast: no host wait, no host plan): one launch instead of four per layer. Captured from
    // the same calls with the per-layer graphs off, so it holds the same kernels in the same order. QE_WIN_WHOLE=0:
    // per-layer graphs.
    LayerState::GraphSlot whole_g[kMaxWindow + 1];
    // The whole window as ONE graph per window size (Athena's kernel comparison #1, first step): the embedding, layer
    // 0, the layer-1 PLE's device work, layers 1..n-1 and the head with its device picks. The host side (the token
    // upload, the PLE's n-gram rows from the host table and their upload, the position tables) runs before the launch;
    // one wait after it. Captured from the same calls with the per-layer graphs off: the same kernels in the same
    // order. Before, embed, PLE and head were about 80 plain launches a window (MEASURED, kernel-cmp-gaps-20261212).
    // QE_WIN_FULL=0: the per-part path.
    LayerState::GraphSlot full_g[kMaxWindow + 1], full_split_g[kMaxWindow + 1];   // (the second: split_now windows)
    // QE_WIN_FRONT (default on): the embedding and layer 0 in a graph of their own, launched as soon as the tokens are up.
    // Layer 0 has no attention (the position tables) and comes before the PLE (its rows), so while the GPU works on it
    // the host reads the rows (up to 16 SSD reads a token), sends them with the tables in one copy (win_in) and
    // launches the rest. Before, the GPU waited for all of that. 0: one graph after the host's work. The same kernels
    // in the same order either way.
    LayerState::GraphSlot front_g[kMaxWindow + 1];
    // QE_SPLIT_AHEAD: a whole step of a model whose experts are not all on the card; the processor hands its rows in at a gate
    // in every layer (step_gates.hpp). Only where the processor computes every missing expert (--pcie-frac 0). In pieces, a graph
    // each, so that the card works on the first while the host launches the next: the embedding and layer 0; kPiece layers each,
    // the PLE in front of layer 1 and the head behind the last; and that last piece once more with a split head.
    static constexpr int kPiece = 4;
    std::vector<std::array<LayerState::GraphSlot, kMaxWindow + 1>> ahead_g;
    int pieces() const { return 1 + ((int) g.n_layers - 1 + kPiece - 1) / kPiece; }
    int piece_start(int p) const { return p == 0 ? 0 : std::min(1 + (p - 1) * kPiece, (int) g.n_layers); }   // its first layer
    StepGates gates;   // its memory holds the two arrays below as well
    static_assert(StepGates::kTokens == kMaxWindow);
    float *ahead_x = nullptr, *ahead_x_d = nullptr;   // [layer][kMaxWindow][n_embd]: experts' inputs, from the card
    long prof_whole = 0, prof_waits = 0;              // steps queued whole, layers of theirs in which the card waited
    double prof_waited = 0;                           // ... for how long (seconds)
    bool ahead_now = false;   // step_window is being recorded into one of these graphs
    bool ahead_off = false;   // some experts are in neither memory, or a step failed: layer by layer
    StepPause ahead_pause;    // the processor was held up: layer by layer for a while
    bool stalled = false;     // it failed because the processor was held up (until reset())
    bool ahead_said = false;
    bool ahead_ok(int T, const float* const* embd_rows) {
        if (gates.host == nullptr || ahead_off || win_in_h == nullptr || rows_h == nullptr || epool == nullptr || !graphs || !dev_hits || ev_ids == nullptr ||
            T < (settings.win_one ? 1 : 2) || T > kMaxWindow || embd_rows != nullptr || !head_picks || defer_head_wait || !cfg.full_model || lo != 0 ||
            hi != (int) g.n_layers || !t1_pend_on() || !kernel_nodes ||
            cfg.experts != ReplayConfig::Experts::Strata || cfg.pcie_num != 0 || !split_table.empty() || cfg.tail_rank > 0 || skip_logical || la.on ||
            draft_taps.p != nullptr || settings.row_override || trace != nullptr || prof_gpu || prof >= 2 || jt.on || check_finite)
            return false;
        for (int l = lo; l < hi; ++l)
            if (sk::rlora().covers(l) || layers[(size_t) (l - lo)].trellis) return false;
        return ahead_pause.over();   // (last: it counts the steps)
    }
    // Recorded at the first use. A plain run first, as for the other graphs, could stall: the card would wait at a gate
    // while the host is still queueing the layers behind it.
    template <class F>
    bool ahead_graph(LayerState::GraphSlot& slot, F&& calls) {
        if (slot.exec != nullptr || slot.failed) return slot.exec != nullptr;
        const bool fold = fold_pending;
        const auto fast = n_fast, gpu = n_gpu;
        graphs = false;
        ahead_now = step_now = true;
        slot.failed = !capture_graph(slot, calls);
        ahead_now = step_now = false;
        graphs = true;
        fold_pending = fold;
        n_fast = fast;
        n_gpu = gpu;
        return !slot.failed;
    }
    // A window's inputs from the host in one block: the position tables (step_w, posq_w, posk_w, posi_w), then the
    // PLE's rows (ple_w), which are views into it. win_in_h: its page-locked image, rewritten only after a window's
    // wait. Null (QE_WIN_FRONT=0, a layer 0 with attention, or no page-locked memory): no front graph.
    Dev win_in;
    uint8_t* win_in_h = nullptr;
    size_t ple_in_off = 0;
    bool full_ok(int T, const float* const* embd_rows) {
        const bool on = settings.win_full;   // QE_WIN_FULL
        return on && embd_rows == nullptr && head_picks && draft_taps.p == nullptr && !layers[0].trellis &&
               !sk::rlora().covers(0) && whole_ok(T, settings.win_one && !defer_head_wait && kernel_nodes && win_in_h != nullptr ? 1 : 2);
    }
    bool whole_ok(int T, int least = 2) {   // QE_WIN_ONE: a one-token step as a full window (from its two graphs) too
        const bool on = settings.window_graphs_allowed();   // QE_WIN_WHOLE requires QE_WIN_FAST
        const bool row_override = settings.row_override;   // QE_EXPERT_F64 or QE_REPLAY_FLIP
        if (!on || !graphs || T < least || T > kMaxWindow || !cfg.full_model || !dev_hits || ev_ids == nullptr || row_override ||
            cfg.experts != ReplayConfig::Experts::Strata || trace != nullptr || prof_gpu || jt.on || use.on() || lo != 0 || hi != (int) g.n_layers)
            return false;
        if (!resident_fast(lo, layers[0])) return false;   // (sets full_res)
        for (int l = 1; l < hi; ++l) {
            const LayerState& st = layers[(size_t) (l - lo)];
            // (a trellis layer is admitted by resident_fast when it has its device plan: trellis_fast_ok)
            if (sk::rlora().covers(l) || !resident_fast(l, st)) return false;
        }
        return true;
    }
    int cpu_threads = 6;
    Dev sv_R, sv_mixed, sv_inj, sv_w, sv_shared, parts_w;
    // the whole model (ReplayConfig::full_model): embedding, the layer-1 PLE, the output head
    strata::core::NativeEmbed embed;
    strata::core::NativeHead head;
    // QE_HEAD_SPLIT (Hermes E2): the head reordered for two reads (head_split.cu), built at load when set to 1 or
    // shadow; head_split_k > 0 (set_head_split, per generation) lets a window's head use it. Shadow mode computes both,
    // keeps the dense logits and counts in split_stats: windows, kept rows, kept scores that differ, missed rows,
    // the most rows kept in one window and the windows over 10% (head_split.hpp, kShadowStats).
    SplitHead split_head;
    int head_split_mode = 0;   // 0 off, 1 the split head, 2 shadow
    int head_split_k = 0;
    Dev split_logits, split_stats;
    Dev tile_scores, tile_stats;   // QE_QSA_TILES=shadow: the tiles' own scores and the counts of qsa_scores_compare
    long split_reported = 0;
    bool split_now(int T) const { return head_split_k > 0 && split_head.rows > 0 && head_picks && T <= SplitHead::kMaxT; }
    sk::PleTable ple_table;
    sk::PleWeights plew;
    sk::PleConsts ple_consts;
    int32_t ple_prev[2] = {-1, -1};
    std::vector<uint32_t> ple_hashed;   // the prompt chunk's table rows that were asked for last
    Dev ple_hist, ple_scratch, ple_w, xn_w, z_w, tok_w, emb_w, lo_w, rs_w, head_mixed_w, head_logits, pcie_stage;
    size_t max_blob = 0;
    std::vector<std::unique_ptr<sk::RloraSlot>> adapters;
    // The adapter slot rlora_activate last set: -1 none, kAdapterUnknown before the first activation or after a
    // failed one (the next activation then always runs). adapter_activate keeps the graphs when it would not change it.
    static constexpr int kAdapterUnknown = -2;
    int adapter_on = kAdapterUnknown;
    Dev mrope;   // [cells][3] int32: the vision path's positions
    // QE_PROFILE: host seconds per phase
    enum { P_EMBED, P_FRONT, P_DECIDE, P_CPU, P_BLOB, P_GPUQ, P_BACK, P_HEAD, P_N };
    int prof = 0;
    bool check_finite = false;   // QE_CHECK_FINITE=1: every layer's router input is checked for non-finite values
    double prof_s[P_N] = {};
    long prof_windows = 0, prof_tokens = 0, prof_cpu_jobs = 0, prof_pcie = 0;
    std::atomic<long> prof_cpu_miss{0};
    double prof_cpu_part[4] = {};   // prepare, gate/up, mid, down (host seconds)
    long prof_cpu_rows = 0, prof_first_use = 0;
    double prof_adapt_round = 0, prof_adapt_wait = 0, prof_adapt_get = 0;
    // the batched prompt path (seconds): whole chunks, the workers' expert reads, the router syncs, the staging
    // syncs, the end-of-chunk sync; experts staged from the host and from the file, chunk tokens
    double pc_total = 0, pc_read = 0, pc_router = 0, pc_stage = 0, pc_end = 0;
    double pc_inputs = 0, pc_ple = 0;   // host seconds: the chunk's inputs (to their sync), of it the PLE rows' gather
    cudaEvent_t ev_stage[2] = {nullptr, nullptr};   // the prompt path's staging halves: their uploads have completed
    cudaEvent_t ev_copied[2] = {nullptr, nullptr}, ev_gathered[2] = {nullptr, nullptr};   // device staging halves
    cudaStream_t ps = nullptr;   // the prompt path's copy stream (null: the uploads go on the main stream)
    // trellis decode windows: the cache misses' uploads on their own stream, so the cached experts' kernels run while
    // they cross PCIe (QE_DECODE_OVERLAP=0: everything on the main stream). ev_dfree: the main stream has finished
    // the last kernels that read the PCIe staging; ev_dcopied: this window's misses are on the device.
    cudaStream_t dps = nullptr;
    cudaEvent_t ev_dfree = nullptr, ev_dcopied = nullptr;
    // QE_DECODE_EARLY_HITS=1 (default off; trellis layers with the decode copy stream): the cached experts' kernels are
    // launched before the misses' blobs are resolved (host store, or file reads past its cap) and uploaded. The plan
    // does not depend on what is read (a miss's staging address is fixed by its order), so it is built, uploaded and
    // launched byte for byte as before; only when the host does the reads and queues the copies moves.
    bool early_hits = false;
    // the prompt path: the chunk's router ids are on the host (recorded right after their copy), so the host groups and
    // reads while the shared expert still runs (QE_PROMPT_IDS_EVENT=0: wait for the whole stream, as before)
    cudaEvent_t ev_idsdown = nullptr;
    // Speculative reads while the host waits for a layer's routing (Strata streams every expert in a fixed order
    // instead, which reads the unrouted file-tier experts too): the layer's most-routed file-tier experts are read
    // into `spec_buf` batch by batch until the routing is there; the routed ones are then not read again.
    // QE_PROMPT_SPEC slots (default 64, 0: off), for chunks of at least 1024 tokens.
    uint8_t* spec_buf = nullptr;
    int spec_slots = -1;
    std::vector<int32_t> spec_of;   // [n_expert]: the slot holding the expert for the current layer, or -1
    cudaEvent_t ev_spec = nullptr, ev_route = nullptr;
    long pc_spec_read = 0, pc_spec_hit = 0;
    double pc_spec_s = 0;          // seconds of the router-sync time spent reading speculatively (the rest is the wait)
    bool prompt_overlap = true;
    bool adapter_prompt = true;   // an active residual adapter is applied in the batched prompt path, as plain base reads its
                                  // prompts (QE_ADAPTER_PROMPT=0: such reads use windows, which changed outputs: a zero-B
                                  // adapter lost 2 of 33 training-worth items that way; batched, 36/36 identical to base).
    bool stage_all = false;   // QE_PROMPT_STAGE_ALL=1 (diagnostic): the prompt path stages cached experts too
    bool prompt_readfile = true;   // QE_PROMPT_READFILE=0: the prompt path copies file-sourced experts out of the mapping
    long pc_chunks = 0, pc_tokens = 0, pc_staged = 0, pc_file = 0;
    long pc_reuse = 0;   // staged groups that refilled a device staging half an earlier group of the layer used (copy stream)   // host seconds (outside the windows' phases)
    std::chrono::steady_clock::time_point prof_t;
    void tick(int phase) {
        if (!prof) return;
        if (prof >= 2) cudaStreamSynchronize(cs);
        const auto now = std::chrono::steady_clock::now();
        prof_s[phase] += std::chrono::duration<double>(now - prof_t).count();
        prof_t = now;
    }
    Dev pick_out, pick_hist, pick_bias;
    std::vector<float> pick_bias_host;
    bool fold_pending = true;   // the next step_window(in == nullptr) folds the pending write into its read
    Dev pend_R, pend_bo, pend_inj;   // per token of the last window: the state before its residual write
    // the batched attention window's rows
    Dev sv_inja, bo_w, xq_w, xil_w, kcur_w, vcur_w, qfull_w, qcur_w, qidx_w, idx_raw_w, step_w, posq_w, posk_w, posi_w;
    Dev scores_w, sel_w, attn_scratch_w, attn_w, attn32_w;   // a window's per-token buffers between the router and the experts
    std::vector<float> h_x, h_parts;
    std::vector<uint8_t> act_q;   // the window's quantised activations for the CPU pool
    std::vector<std::vector<uint8_t>> own_bufs;   // kept buffers for experts past the host store's cap
    ReplayConfig cfg;
    // the switches read outside create, resolved there once (model/replay_settings.hpp)
    ReplaySettings settings;
    int64_t n_gpu = 0, n_pcie = 0, n_cpu = 0, n_skip = 0;   // routed entries by who computed them
    int64_t n_fast = 0;   // one-token layer steps without the router wait (resident_fast)

    const WeightRef* need(int l, const char* suffix, std::string& err) const {
        const std::string name = "blk." + std::to_string(l) + "." + suffix;
        const WeightRef* r = wt.find(name);
        if (r == nullptr) err = "replay: " + name + " is not loaded";
        return r;
    }
    // A dense matrix without a quantized copy that the pack holds as BF16 rows (a model whose matrices were never
    // quantized, or a file that kept some of them): its product takes the float32 input, not the q8_1 image.
    static bool bf16_rows(const WeightRef* w) {
        return w->native_data == nullptr && w->data != nullptr && w->kind == strata::core::WeightKind::Bf16InF32;
    }
    static bool served(const WeightRef* w) { return w->native_data != nullptr || bf16_rows(w); }
    static sk::NativeSharedWeights shared_weights(const WeightRef* gate, const WeightRef* up, const WeightRef* down, void* q8_1) {
        const auto type = [](const WeightRef* w) { return w->native_data ? w->native_type : bf16_rows(w) ? sk::kSharedBf16 : -1; };
        const auto data = [](const WeightRef* w) { return w->native_data ? w->native_data : bf16_rows(w) ? w->data : nullptr; };
        sk::NativeSharedWeights nsw;
        nsw.gate_type = type(gate); nsw.gate_data = data(gate);
        nsw.up_type = type(up); nsw.up_data = data(up);
        nsw.down_type = type(down); nsw.down_data = data(down);
        nsw.q8_1 = q8_1;
        return nsw;
    }
    // GpuLayerReplay::create's setup phases, in the order it calls them (defined just before create)
    static bool setup_layers(Impl& m, const ReplayConfig& cfg, const FlashNextModel& model, std::string& err);
    static bool alloc_buffers(Impl& m, const ReplayConfig& cfg, std::string& err);
    static bool load_embed_head_ple(Impl& m, const ReplayConfig& cfg, std::string& err);
    static bool preload_experts(Impl& m, const ReplayConfig& cfg, const FlashNextModel& model, std::string& err);
    static void start_lookahead(Impl& m, size_t absent);
    // GpuLayerReplay::prompt_chunk's phases, in the order it calls them (defined just before prompt_chunk)
    static bool prompt_inputs(Impl& m, const PromptWs& w, float* R, const int32_t* tokens, std::vector<float>& ple_rows,
                              int64_t pos0, int T, cudaStream_t cs, std::string& err);
    static void hash_ple_rows(Impl& m, const int32_t* tokens, int n, int32_t* prev);
    static bool gather_ple_rows(Impl& m, int T, std::vector<float>& ple_rows, std::string& err);
    static bool prompt_ple(Impl& m, const PromptWs& w, strata::prefill::Gemm& gm, float* R,
                           const std::vector<float>& ple_rows, int T, cudaStream_t cs, std::string& err);
    static bool prompt_hc_read(Impl& m, PromptWs& w, strata::prefill::Gemm& gm, float* R, int l, int half, int T,
                               cudaStream_t cs, std::string& err);
    static bool prompt_gdn(Impl& m, const PromptWs& w, strata::prefill::Gemm& gm, const LayerState& st, int l,
                           const uint16_t* xh, const uint16_t* xb, int T, cudaStream_t cs, std::string& err);
    static bool prompt_attention(Impl& m, const PromptWs& w, strata::prefill::Gemm& gm, const LayerState& st, int l,
                                 const uint16_t* xh, const uint16_t* xb, const int32_t* steps, int64_t pos0, int T,
                                 cudaStream_t cs, std::string& err);
    static bool prompt_ffn(Impl& m, const PromptWs& w, strata::prefill::Gemm& gm, LayerState& st, int l,
                           const uint16_t* xh, const uint16_t* xb, int T, const int32_t* next, int n_next,
                           cudaStream_t cs, std::string& err);
    // GpuLayerReplay::step_window's phases, in the order it calls them (defined just before step_window)
    static bool step_trace_weights(Impl& m, int l, int T, cudaStream_t cs, std::string& err);
    static void step_plan_diagnostics(Impl& m, int l, const std::vector<int32_t>& hid, std::vector<int>& kind,
                                      int64_t pos0, int T);
    static bool step_gpu_experts(Impl& m, LayerState& st, int l, const std::vector<int32_t>& hid,
                                 const std::vector<int>& kind, bool hits_queued, int T, cudaStream_t cs,
                                 std::string& err);
};

GpuLayerReplay::~GpuLayerReplay() {
    if (!p_) return;
    // every stream drained before any buffer an asynchronous copy may still read is freed (Zeus review 01, Z4)
    for (cudaStream_t sq : {p_->cs, p_->dps, p_->ps, p_->as})
        if (sq != nullptr) cudaStreamSynchronize(sq);
    (void) cudaGetLastError();
    split_head_free(p_->split_head);
    if (p_->la.th.joinable()) {
        {
            std::lock_guard<std::mutex> lk(p_->la.mu);
            p_->la.quit = true;
        }
        p_->la.cv.notify_all();
        p_->la.th.join();
    }
    if (!p_->la.dio.empty()) {
        {
            std::lock_guard<std::mutex> lk(p_->la.dmu);
            p_->la.dquit = true;
        }
        p_->la.dcv.notify_all();
        for (auto& t : p_->la.dio) t.join();
    }
    if (p_->la.buf) { if (p_->la.buf_pinned) cudaFreeHost(p_->la.buf); else _aligned_free(p_->la.buf); }
    if (p_->la.pc_ev) cudaEventDestroy(p_->la.pc_ev);
    if (p_->trace) { std::fclose(p_->trace); p_->trace = nullptr; }
    for (auto& a : p_->gp_ev) for (cudaEvent_t e : a) if (e) cudaEventDestroy(e);
    if (p_->pin_stage) cudaFreeHost(p_->pin_stage);
    if (p_->acc_host) cudaFreeHost(p_->acc_host);
    if (p_->win_in_h) cudaFreeHost(p_->win_in_h);
#if defined(QE_MODEL_QWEN4_35B)
    p_->dflash2.reset();
#endif
    p_->mtp.reset();   // while the stream it launches on still exists
    p_->drop_graphs();
    if (p_->as) cudaStreamSynchronize(p_->as);
    if (p_->ev_ids) cudaEventDestroy(p_->ev_ids);
    if (p_->ev_adapt) cudaEventDestroy(p_->ev_adapt);
    if (p_->adapt_stage) cudaFreeHost(p_->adapt_stage);
    for (cudaEvent_t e : p_->ev_stage) if (e) cudaEventDestroy(e);
    for (cudaEvent_t e : p_->ev_copied) if (e) cudaEventDestroy(e);
    for (cudaEvent_t e : p_->ev_gathered) if (e) cudaEventDestroy(e);
    if (p_->ev_spec) cudaEventDestroy(p_->ev_spec);
    if (p_->ev_route) cudaEventDestroy(p_->ev_route);
    if (p_->spec_buf) cudaFreeHost(p_->spec_buf);
    if (p_->ps) { cudaStreamSynchronize(p_->ps); cudaStreamDestroy(p_->ps); }
    if (p_->hp_ids) cudaFreeHost(p_->hp_ids);
    if (p_->hp_flags) cudaFreeHost(p_->hp_flags);
    if (p_->ev_cs) cudaEventDestroy(p_->ev_cs);
    if (p_->pin_x) cudaFreeHost(p_->pin_x);
    if (p_->pin_plan) cudaFreeHost(p_->pin_plan);
    if (p_->rows_h) cudaFreeHost(p_->rows_h);
    if (p_->gates.host) cudaFreeHost(p_->gates.host);
    if (p_->routes.host) cudaFreeHost(p_->routes.host);
    if (p_->resid_h) cudaFreeHost(p_->resid_h);
    if (p_->tr_mix_h) cudaFreeHost(p_->tr_mix_h);
    if (p_->pin_id) cudaFreeHost(p_->pin_id);
    for (void* c : p_->blob_chunks) cudaFree(c);
    p_->hs.free_all();
    if (p_->as) cudaStreamDestroy(p_->as);
    if (p_->dps) cudaStreamDestroy(p_->dps);
    if (p_->ev_dfree) cudaEventDestroy(p_->ev_dfree);
    if (p_->ev_dcopied) cudaEventDestroy(p_->ev_dcopied);
    if (p_->ev_idsdown) cudaEventDestroy(p_->ev_idsdown);
    if (p_->cs) cudaStreamDestroy(p_->cs);
}

std::string GpuLayerReplay::expert_counts() const {
    const Impl& m = *p_;
    return "routed entries: gpu-resident " + std::to_string(m.n_gpu) + ", gpu-pcie " + std::to_string(m.n_pcie) +
           ", cpu " + std::to_string(m.n_cpu) + ", tail-skipped " + std::to_string(m.n_skip) +
           ", layer steps without the router wait " + std::to_string(m.n_fast);
}

// STRATA_HC_Q8=1: puts the layers' 8-bit hyper-connection matrices into gr_q8_read's order, in place. The weight record
// says so (hc_q8_to_bf16), which is also how a prompt read gets its BF16 rows back. The inject rows may be 8-bit or
// BF16. A layer whose down or up is not 8-bit keeps the file's order and strata's kernels.
bool GpuLayerReplay::Impl::arrange_hc_q8(std::string& err) {
    if (!strata::core::NativeDense::hc_q8_requested() || !gr_q8_applies(g.n_embd, g.hc, g.hc_lr)) return true;
    struct Kind { const char* name; size_t bytes; void (*arrange)(const void*, void*, void*); void (*back)(const void*, uint16_t*, void*); };
    const Kind kinds[3] = {{"down.weight", gr_q8_matrix_bytes(), gr_q8_arrange_down, gr_q8_down_to_bf16},
                           {"up.weight", gr_q8_matrix_bytes(), gr_q8_arrange_up, gr_q8_up_to_bf16},
                           {"inject.weight", gr_q8_inject_bytes(), gr_q8_arrange_inject, gr_q8_inject_to_bf16}};
    int arranged = 0;
    Dev from;
    if (!from.alloc(gr_q8_matrix_bytes(), err) || !gr8_cnt.alloc(kGrQ8Counters * sizeof(uint32_t), err)) return false;
    try {
        for (int l = lo; l < hi; ++l) {
            const std::string blk = "blk." + std::to_string(l) + ".";
            WeightRef* w[6];
            bool fits = true;
            for (int i = 0; i < 6; ++i) {
                const Kind& kind = kinds[i % 3];
                w[i] = wt.edit(blk + (i < 3 ? "hc_attn_" : "hc_ffn_") + kind.name);
                fits = fits && w[i] != nullptr && (w[i]->hc_q8 != nullptr ? w[i]->elements / 32 * 34 == (int64_t) kind.bytes : i % 3 == 2);
            }
            if (!fits) continue;
            ++arranged;
            for (int i = 0; i < 6; ++i) {
                const Kind& kind = kinds[i % 3];
                if (w[i]->hc_q8 == nullptr) continue;   // BF16 inject rows
                if (!ok(cudaMemcpyAsync(from.p, w[i]->hc_q8, kind.bytes, cudaMemcpyDeviceToDevice, cs), "hyper-connection matrix", err)) return false;
                kind.arrange(from.p, const_cast<void*>(w[i]->hc_q8), cs);
                w[i]->hc_q8_to_bf16 = kind.back;
            }
        }
    } catch (const std::exception& e) {
        err = std::string("replay: ") + e.what();
        return false;
    }
    std::fprintf(stderr, "istos: QE_GR_Q8: the 8-bit hyper-connections of %d of %d layers are read by our kernels\n", arranged, hi - lo);
    return ok(cudaStreamSynchronize(cs), "hyper-connection matrices", err);
}

// Sets up each layer: its expert kernels or trellis tables, its expert table, and its views into the batched GDN
// state or its attention K/V cache and indexer buffers.
bool GpuLayerReplay::Impl::setup_layers(Impl& m, const ReplayConfig& cfg, const FlashNextModel& model,
                                        std::string& err) {
    const int64_t N = m.g.n_embd, C = m.g.ssm_conv_channels;
    const int64_t HV = m.g.ssm_v_heads, NKV = m.g.n_head_kv;
    const int64_t ID = m.g.idx_key_dim, NE = m.g.n_expert, FF = m.g.n_ff;
    const int64_t gdn_floats = m.g.ssm_state_size * HV * m.g.ssm_state_size + C * (m.g.ssm_d_conv - 1);
    for (int l = m.lo; l < m.hi; ++l) {
        Impl::LayerState st;
        if (!model.layer(l, st.lt, err)) return false;
        st.kind = st.lt.kind;
        st.trellis = st.lt.trellis != nullptr;
        if (st.trellis) {
            if (cfg.experts == ReplayConfig::Experts::Cpu || cfg.experts == ReplayConfig::Experts::F64) {
                err = "replay: layer " + std::to_string(l) + " has trellis experts, which run on the GPU only";
                return false;
            }
            // the code tables: [projection][k - 1], one per file (a mixed pack has a file, and a table, per k)
            if (!st.tr_lut.alloc(12 * 8192, err)) return false;
            st.tr_lutf.assign(12 * 4096, 0.0f);
            const TrellisProj* projs[3] = {&st.lt.trellis->gate, &st.lt.trellis->up, &st.lt.trellis->down};
            for (int q = 0; q < 3; ++q)
                for (int k = 1; k <= 4; ++k) {
                    const TrellisFile* f = projs[q]->file_k(k);
                    if (f == nullptr) continue;
                    const size_t ti = (size_t) (q * 4 + k - 1);
                    if (!ok(cudaMemcpy(st.tr_lut.as<uint8_t>() + ti * 8192, f->lut(), 8192, cudaMemcpyHostToDevice), "trellis table", err))
                        return false;
                    for (int i = 0; i < 4096; ++i) st.tr_lutf[ti * 4096 + (size_t) i] = fp16_to_float(f->lut()[i]);
                }
            if (st.lt.trellis->fp8()) {
                const TrellisLayer& tl = *st.lt.trellis;
                st.fp8 = true;
                st.fp8_wo_gu = tl.gate.files[0]->fp8_weight_offset();
                st.fp8_wo_d = tl.down.files[0]->fp8_weight_offset();
                st.fp8_edit = tl.down.files[0]->fp8_edit_offset();
                if (tl.up.files[0]->fp8_weight_offset() != st.fp8_wo_gu || (int64_t) tl.edit_dir.size() != N) {
                    err = "replay: layer " + std::to_string(l) + ": the FP8 pack's gate/up layouts or direction do not fit";
                    return false;
                }
                if (!st.fp8_dir.alloc((size_t) N * 4, err) ||
                    !ok(cudaMemcpy(st.fp8_dir.p, tl.edit_dir.data(), (size_t) N * 4, cudaMemcpyHostToDevice), "fp8 direction", err))
                    return false;
            }
            if (!st.fp8) {   // QE_TRELLIS_FAST: each expert's widths and segment offsets on the device, for its plan
                const TrellisLayer& tl = *st.lt.trellis;
                std::vector<uint8_t> kw((size_t) 3 * (size_t) NE);
                std::vector<unsigned long long> off((size_t) 2 * (size_t) NE);
                for (int64_t e = 0; e < NE; ++e) {
                    for (int q = 0; q < 3; ++q) kw[(size_t) q * (size_t) NE + (size_t) e] = (uint8_t) projs[q]->k((int) e);
                    off[(size_t) e] = (unsigned long long) tl.gate_bytes((int) e);   // up's segment follows gate's
                    off[(size_t) NE + (size_t) e] = (unsigned long long) (tl.gate_bytes((int) e) + tl.up_bytes((int) e));
                }
                if (!st.tr_dkw.alloc(kw.size(), err) || !st.tr_doff.alloc(off.size() * 8, err) ||
                    !ok(cudaMemcpy(st.tr_dkw.p, kw.data(), kw.size(), cudaMemcpyHostToDevice), "trellis widths", err) ||
                    !ok(cudaMemcpy(st.tr_doff.p, off.data(), off.size() * 8, cudaMemcpyHostToDevice), "trellis offsets", err))
                    return false;
            }
            m.any_trellis = true;
        } else if (!experts::bind_cpu_expert(st.lt.experts.gate_up_type, st.lt.experts.down_type, N, FF, st.cpu, err))
            return false;
        const int tgu = st.lt.experts.gate_up_type, td = st.lt.experts.down_type;
        st.float16 = !st.trellis && float16_expert_fits(tgu, td, N, FF);
        if (!st.trellis) st.gpu_layout = st.float16 ? float16_expert_layout(tgu, td, N, FF) : sk::native_expert_layout(tgu, td, N, FF);
        if (!st.trellis && cfg.experts != ReplayConfig::Experts::Cpu && cfg.experts != ReplayConfig::Experts::F64 &&
            ((!st.float16 && !sk::native_expert_supported(tgu, td, N, FF)) ||
             st.gpu_layout.bytes != st.lt.experts.blob_bytes())) {
            err = "replay: no GPU expert kernel for layer " + std::to_string(l);
            return false;
        }
        {
            const WeightRef *hd = m.wt.find("blk." + std::to_string(l) + ".hc_attn_down.weight"),
                            *sg = m.wt.find("blk." + std::to_string(l) + ".ffn_gate_shexp.weight"),
                            *su = m.wt.find("blk." + std::to_string(l) + ".ffn_up_shexp.weight");
            st.gr8 = hd != nullptr && hd->hc_q8_to_bf16 != nullptr;
            st.sh_q8_in = sg != nullptr && su != nullptr && (sg->native_data != nullptr || su->native_data != nullptr);
        }
        st.dev_blob.assign((size_t) NE, nullptr);
        st.dev_cap.assign((size_t) NE, 0);
        st.tab_h.assign((size_t) NE, 0ull);
        if (!st.tab.alloc((size_t) NE * 8, err)) return false;
        if (st.kind == LayerKind::Gdn && m.gdn_batch) {
            const int64_t i = m.gdn_next++;
            st.gdn.view(m.gdn_all.as<float>() + i * m.gdn_stride, (size_t) gdn_floats * 4);
            st.g_qkv.view(m.gqkv_all.as<float>() + i * m.gqkv_stride, (size_t) (Impl::kMaxWindow * C) * 4);
            st.g_hb.view(m.ghb_all.as<float>() + i * m.gqkv_stride, (size_t) (Impl::kMaxWindow * C) * 4);
            st.g_gate.view(m.ggate_all.as<float>() + i * m.ggb_stride, (size_t) (Impl::kMaxWindow * HV) * 4);
            st.g_beta.view(m.gbeta_all.as<float>() + i * m.ggb_stride, (size_t) (Impl::kMaxWindow * HV) * 4);
        } else if (st.kind != LayerKind::Gdn) {
            if (!st.tail_snap.alloc((size_t) ((m.s.idx_block - 1) * ID * 4), err) ||
                !st.idx_keep.alloc((size_t) (Impl::kMaxWindow * ID) * 4, err))
                return false;
            const int64_t cells = m.max_cells, pages = cells / m.s.page_size;
            const auto kv = m.kv_rows();
            const size_t rows = (size_t) cells * (size_t) NKV;
            if (!st.k_q.alloc(rows * kv.k, err) || !st.v_q.alloc(rows * kv.v, err) ||
                (kv.k_scale && !st.k_scale.alloc(rows * kv.k_scale, err)) ||
                (kv.v_scale && !st.v_scale.alloc(rows * kv.v_scale, err)) ||
                !st.page_table.alloc((size_t) pages * 4, err) ||
                !st.idx_tail.alloc((size_t) ((m.s.idx_block - 1) * ID * 4), err) ||
                !st.idx_dead.alloc((size_t) (ID * 4), err) ||
                !st.idx_pooled.alloc((size_t) ((cells / m.s.idx_block + 1) * ID * 4), err) ||
                !st.idx_block_pos.alloc(4, err))
                return false;
            std::vector<int32_t> ident((size_t) pages);
            for (int64_t i = 0; i < pages; ++i) ident[(size_t) i] = (int32_t) i;
            if (!ok(cudaMemcpyAsync(st.page_table.p, ident.data(), ident.size() * 4, cudaMemcpyHostToDevice, m.cs), "page table", err))
                return false;
        }
        m.max_blob = std::max<size_t>(m.max_blob, (size_t) st.lt.experts.blob_bytes());
        m.layers.push_back(std::move(st));
    }
    return true;
}

// Allocates the decode's scratch and window buffers (with the trellis plans and, for the full model, the PLE and
// head rows); refuses a quantised decode input wider than the 6144-value scratch.
bool GpuLayerReplay::Impl::alloc_buffers(Impl& m, const ReplayConfig& cfg, std::string& err) {
    const int64_t N = m.g.n_embd, HC = m.g.hc, C = m.g.ssm_conv_channels, ZV = m.g.ssm_value_dim;
    const int64_t HV = m.g.ssm_v_heads, NH = m.g.n_head, HD = m.g.head_dim, NKV = m.g.n_head_kv;
    const int64_t IQ = m.g.idx_q_heads, ID = m.g.idx_key_dim, NE = m.g.n_expert, K = m.g.n_expert_used, FF = m.g.n_ff;
    // the decode's q8_1 scratch (xq, sh_q8, xq_w, xil_w, sh_q8_w) holds 6144 values a row: a model with a wider
    // quantised input is refused here, as the prompt path refuses other shapes (Zeus review 02, Z7)
    if (std::max({m.g.n_embd, m.g.ssm_value_dim, m.g.n_head * m.g.head_dim, m.g.n_ff, m.g.n_ff_shexp}) > 6144) {
        err = "replay: a quantised decode input wider than 6144 values (the scratch is sized for Qwen3.8-Flash-Next)";
        return false;
    }
    const size_t f = 4, q8row = (size_t) (6144 / 32 * 36);   // the widest q8_1 input: 6144 values
    std::string e;
    bool okk = m.R.alloc((size_t) (HC * N) * f, e) && m.xn.alloc((size_t) (HC * N) * f, e) &&
               m.lo_ws.alloc((size_t) m.g.hc_lr * f, e) && m.rs_ws.alloc((size_t) HC * f, e) &&
               m.mixed.alloc((size_t) N * f, e) && m.inj_attn.alloc((size_t) HC * f, e) &&
               m.inj_ffn.alloc((size_t) HC * f, e) && m.bo.alloc((size_t) N * f, e) && m.xq.alloc(q8row, e) &&
               m.qkv.alloc((size_t) C * f, e) && m.hb.alloc((size_t) C * f, e) && m.gate.alloc((size_t) HV * f, e) &&
               m.beta.alloc((size_t) HV * f, e) && m.z.alloc((size_t) ZV * f, e) && m.y.alloc((size_t) ZV * f, e) &&
               m.one.alloc(4, e) && m.kcur.alloc((size_t) (NKV * HD) * f, e) && m.vcur.alloc((size_t) (NKV * HD) * f, e) &&
               m.qfull.alloc((size_t) (NH * 2 * HD) * f, e) && m.qcur.alloc((size_t) (NH * HD) * f, e) &&
               m.qidx.alloc((size_t) (IQ * ID) * f, e) && m.idx_raw.alloc((size_t) ID * f, e) &&
               m.step.alloc((size_t) sk::kStepCount * 4, e) && m.pos.alloc((size_t) (NH + NKV + IQ) * 4, e) &&
               m.scores.alloc((size_t) m.max_blocks * f, e) && m.sel.alloc((size_t) m.cap * 4, e) &&
               m.attn_scratch.alloc((size_t) sk::qsa_decode_attn_scratch_floats(m.cap, m.s) * f, e) &&
               m.attn.alloc((size_t) (NH * HD) * f, e) && m.attn32.alloc((size_t) (NH * HD) * f, e) &&
               m.logits.alloc((size_t) NE * f, e) && m.ids.alloc((size_t) K * 4, e) && m.w.alloc((size_t) K * f, e) &&
               m.sh_gate.alloc((size_t) FF * f, e) && m.sh_up.alloc((size_t) FF * f, e) && m.sh_g.alloc(f, e) &&
               m.shared.alloc((size_t) N * f, e) && m.sh_q8.alloc(q8row, e) && m.parts.alloc((size_t) (K * N) * f, e);
    const int64_t WK = (int64_t) Impl::kMaxWindow * K;   // a window's routed entries
    okk = okk && m.grp_ptr.alloc((size_t) WK * 8, e) && m.grp_start.alloc((size_t) (WK + 1) * 4, e) &&
          m.n_groups.alloc(4, e) && m.ent_dst.alloc((size_t) WK * 4, e) && m.ent_tok.alloc((size_t) WK * 4, e);
    okk = okk && m.nat_xq.alloc((size_t) (Impl::kMaxWindow * (N / 32) * 36), e) &&
          m.ex_scratch.alloc(sk::native_expert_scratch_bytes(WK, FF), e) && m.parts_w.alloc((size_t) (WK * N) * 4, e) &&
          m.hgrp_ptr.alloc((size_t) WK * 8, e) && m.hgrp_start.alloc((size_t) (WK + 1) * 4, e) && m.hn_groups.alloc(4, e) &&
          m.hent_dst.alloc((size_t) WK * 4, e) && m.hent_tok.alloc((size_t) WK * 4, e);
    okk = okk && m.sv_R.alloc((size_t) (Impl::kMaxWindow * HC * N) * f, e) && m.sv_mixed.alloc((size_t) (Impl::kMaxWindow * N) * f, e) &&
          m.sv_inj.alloc((size_t) (Impl::kMaxWindow * HC) * f, e) && m.sv_w.alloc((size_t) (Impl::kMaxWindow * K) * f, e) &&
          m.sv_shared.alloc((size_t) (Impl::kMaxWindow * N) * f, e);
    {
        const size_t W = (size_t) Impl::kMaxWindow;
        okk = okk && m.pend_R.alloc(W * (size_t) (HC * N) * f, e) && m.pend_bo.alloc(W * (size_t) N * f, e) &&
              m.pend_inj.alloc(W * (size_t) HC * f, e) && m.sv_inja.alloc(W * (size_t) HC * f, e) && m.bo_w.alloc(W * (size_t) N * f, e) &&
              m.xq_w.alloc(W * q8row, e) &&
              m.xil_w.alloc(std::max(W * q8row, (size_t) (6144 / 32) * 8 * 68), e) &&   // 5-8 columns: the CP 8 interleaved copy
              m.kcur_w.alloc(W * (size_t) (NKV * HD) * f, e) &&
              m.vcur_w.alloc(W * (size_t) (NKV * HD) * f, e) && m.qfull_w.alloc(W * (size_t) (NH * 2 * HD) * f, e) &&
              m.qcur_w.alloc(W * (size_t) (NH * HD) * f, e) && m.qidx_w.alloc(W * (size_t) (IQ * ID) * f, e) &&
              m.idx_raw_w.alloc(W * (size_t) ID * f, e) && m.scores_w.alloc(W * (size_t) m.max_blocks * f, e) &&
              m.sel_w.alloc(W * (size_t) m.cap * 4, e) &&
              m.attn_scratch_w.alloc(W * (size_t) sk::qsa_decode_attn_scratch_floats(m.cap, m.s) * f, e) &&
              m.attn_w.alloc(W * (size_t) (NH * HD) * f, e) && m.attn32_w.alloc(W * (size_t) (NH * HD) * f, e);
        // the window's inputs from the host in one block (win_in), each part on a 256-byte boundary
        const auto room = [](size_t n) { return (n + 255) / 256 * 256; };
        const size_t tables[4] = {W * (size_t) sk::kStepCount * 4, W * (size_t) NH * 4, W * (size_t) NKV * 4, W * (size_t) IQ * 4};
        const size_t rows = cfg.full_model ? W * (size_t) N * f : 0;
        for (const size_t t : tables) m.ple_in_off += room(t);
        okk = okk && m.win_in.alloc(m.ple_in_off + rows, e);
        if (okk) {
            uint8_t* at = m.win_in.as<uint8_t>();
            Dev* const parts[4] = {&m.step_w, &m.posq_w, &m.posk_w, &m.posi_w};
            for (int i = 0; i < 4; ++i) {
                parts[i]->view(at, tables[i]);
                at += room(tables[i]);
            }
            if (rows > 0) m.ple_w.view(at, rows);
        }
        if (okk && rows > 0 && m.settings.win_front && m.layers[0].kind == LayerKind::Gdn &&
            cudaHostAlloc((void**) &m.win_in_h, m.win_in.bytes, cudaHostAllocDefault) != cudaSuccess) {
            m.win_in_h = nullptr;
            (void) cudaGetLastError();
        }
    }
    {
        const size_t W = (size_t) Impl::kMaxWindow;
        // the PCIe share's blobs are staged per window, as Strata stages them (verify.hpp kStagingBlobs), not cached
        if (m.any_trellis) m.pcie_cap = (int) (Impl::kMaxWindow * K);
        okk = okk && m.pcie_stage.alloc((size_t) m.pcie_cap * m.max_blob, e) &&
              (!m.any_trellis || (m.tr_eptr.alloc((size_t) (Impl::kMaxWindow * K) * 8, e) && m.tr_mix.alloc(Impl::kTrMixSlot, e) &&
                                  m.tr_x16.alloc((size_t) (Impl::kMaxWindow * N) * 2, e) &&
                                  m.tr_scratch.alloc(trellis_scratch_bytes((int) (Impl::kMaxWindow * K), FF), e) &&
                                  m.tr_dev_ws.alloc(trellis_dev_bytes((int) (Impl::kMaxWindow * K)), e))) && m.xn_w.alloc(W * (size_t) (HC * N) * f, e) &&
              m.lo_w.alloc(W * (size_t) m.g.hc_lr * f, e) && m.rs_w.alloc(W * (size_t) HC * f, e);
        // both CUDA calls sit inside the trellis guard: a native-only replay has no host plan to alias (Ares 37 item 1)
        if (okk && m.any_trellis) {
            if (cudaHostAlloc((void**) &m.tr_mix_h, Impl::kTrMixSlot * (size_t) m.g.n_layers,
                              m.plan_mapped ? cudaHostAllocMapped : cudaHostAllocDefault) != cudaSuccess) {
                okk = false;
                e = "no page-locked memory for the trellis plans";
            } else if (m.plan_mapped && cudaHostGetDevicePointer((void**) &m.tr_mix_hd, m.tr_mix_h, 0) != cudaSuccess) {
                okk = false;
                e = "no device alias for the mapped trellis plans";
            }
        }
        if (okk && cfg.full_model)
            okk = m.ple_hist.alloc((size_t) sk::NG_HIST * sk::NG_HC_DIM * f, e) &&
                  m.ple_scratch.alloc((size_t) sk::ple_block_scratch_bytes() + (size_t) sk::NG_HC_DIM * f, e) &&
                  m.z_w.alloc(W * (size_t) N * f, e) && m.tok_w.alloc(W * 4, e) &&
                  m.emb_w.alloc(W * (size_t) N * f, e) && m.head_mixed_w.alloc(W * (size_t) N * f, e) &&
                  m.head_logits.alloc(W * (size_t) m.g.n_vocab * f, e);
    }
    if (!okk) { err = "replay scratch: " + e; return false; }
    return true;
}

// Full model only: loads the embedding table and the output head (with QE_HEAD_SPLIT's split head), opens the PLE
// table and wires the PLE weights.
bool GpuLayerReplay::Impl::load_embed_head_ple(Impl& m, const ReplayConfig& cfg, std::string& err) {
    if (cfg.full_model) {
        // the embedding table, the output head and the PLE, loaded and wired as Strata's main does
        // (generate.cpp:3198, 4895, 3505-3650)
        if (!m.embed.load(cfg.gguf_shards, m.g.n_embd, m.g.n_vocab, err)) return false;
        if (!m.head.load(cfg.gguf_shards, m.g.n_embd, m.g.n_vocab, err)) return false;
        {
            const char* v = std::getenv("QE_HEAD_SPLIT");
            const std::string mode = v != nullptr ? v : "";
            m.head_split_mode = mode == "1" ? 1 : mode == "shadow" ? 2 : 0;
            if (m.head_split_mode != 0) {
                std::string se;
                if (m.head.type() != 14 || !split_head_build(m.head.weights(), m.g.n_vocab, m.g.n_embd, m.split_head, se, m.cs) ||
                    (m.head_split_mode == 2 && (!m.split_logits.alloc((size_t) SplitHead::kMaxT * (size_t) m.g.n_vocab * 4, se) ||
                                                !m.split_stats.alloc(kShadowStats * sizeof(int), se) ||
                                                !ok(cudaMemsetAsync(m.split_stats.p, 0, kShadowStats * sizeof(int), m.cs), "split stats", se)))) {
                    std::fprintf(stderr, "istos: QE_HEAD_SPLIT off: %s\n", m.head.type() != 14 ? "the head is not Q6_K" : se.c_str());
                    split_head_free(m.split_head);
                    m.head_split_mode = 0;
                } else {
                    std::fprintf(stderr, "istos: QE_HEAD_SPLIT=%s: split head %.1f MiB\n", mode.c_str(),
                                 (double) m.split_head.bytes / (1024.0 * 1024.0));
                }
            }
        }
        // How the PLE rows are read. Direct (unbuffered reads, the default) needs a file nothing else maps: a live
        // mapping of the same file serializes the reads (vendor ngram.hpp). Flash keeps its table alone in shard 2,
        // so Direct. Qwen4's table is inside the one GGUF whose weights are mapped: Direct read a new text's 65,536
        // rows at queue depth 1 there (p50 20 ms at 256 queued, 12.7K reads/s on the T700, 4.8 s for a 4,096-token
        // prompt), the mapping in 0.35 s (MEASURED 2026-12-05). So a table that shares its file with other tensors
        // is read through the mapping. QE_PLE_IO=direct|mmap overrides; ram also locks the mapped table in RAM (all of
        // it: 14 GB for Qwen4). Same bytes in every mode.
        sk::PleIoOptions pio;
        {
            const char* s = std::getenv("QE_PLE_IO");
            const std::string force = s != nullptr ? s : "";
            size_t tensors = 0;
            if (force.empty()) {
                try {
                    tensors = strata::GgufFile(cfg.ple_gguf).tensors().size();
                } catch (const std::exception&) {}   // PleTable::open reports an unreadable file
            }
            if (force == "mmap" || force == "ram" || (force.empty() && tensors > 1)) {
                pio.mode = sk::PleIo::Mmap;
                pio.lock = force == "ram";
                std::fprintf(stderr, "istos: PLE table read through the mapping (%s)\n",
                             force.empty() ? "its file holds the model's other tensors" : ("QE_PLE_IO=" + force).c_str());
            }
        }
        if (cfg.ple_gguf.empty() || !m.ple_table.open(cfg.ple_gguf, err, pio)) {
            if (err.empty()) err = "replay: the full model needs --ple-gguf";
            return false;
        }
        const WeightRef *wk = m.wt.find("blk.1.ple_key.weight"), *wv = m.wt.find("blk.1.ple_value.weight"),
                        *wnk = m.wt.find("blk.1.ple_norm_key.weight"), *wnq = m.wt.find("blk.1.ple_norm_query.weight"),
                        *wnc = m.wt.find("blk.1.ple_norm_conv.weight"), *wc = m.wt.find("blk.1.ple_conv1d.weight");
        if (!wk || !wv || !wnk || !wnq || !wnc || !wc) { err = "replay: the pack has no blk.1.ple_* tensors"; return false; }
        if (wk->quantized() || wk->data == nullptr) { err = "replay: only the BF16 PLE key is wired"; return false; }
        const bool f16 = wc->kind == strata::core::WeightKind::F16InF32 ||
                         (wc->kind == strata::core::WeightKind::Verbatim && wc->code_bits == 0);
        if (!f16 || wc->bytes != (uint64_t) wc->elements * 2) { err = "replay: blk.1.ple_conv1d.weight is not F16"; return false; }
        m.plew.key_bf16 = (const uint16_t*) wk->data;
        m.plew.value_bf16 = (const uint16_t*) wv->data;
        m.plew.norm_key = (const float*) wnk->data;
        m.plew.norm_query = (const float*) wnq->data;
        m.plew.norm_conv = (const float*) wnc->data;
        m.plew.conv1d_f16 = (const uint16_t*) wc->data;
        m.ple_consts = sk::ple_artifact_consts();
    }
    return true;
}

// The warm start: allocates the expert staging; for the full model, fills the VRAM tier and the host store from the
// residency sets and warms the file cache for the experts outside both tiers.
bool GpuLayerReplay::Impl::preload_experts(Impl& m, const ReplayConfig& cfg, const FlashNextModel& model,
                                           std::string& err) {
    const int64_t NE = m.g.n_expert;
    // Warm start (as Strata fills its tiers while loading; QE_PRELOAD=0 leaves both to first use): the cache's
    // experts go to VRAM and the RAM tier into the host store, read by the workers.
    static const bool preload_on = [] { const char* v = std::getenv("QE_PRELOAD"); return v == nullptr || std::atoi(v) != 0; }();
    if (cudaHostAlloc((void**) &m.pin_stage, (size_t) Impl::kStageBlobs * m.max_blob, cudaHostAllocDefault) != cudaSuccess) {
        err = "replay: no page-locked memory for the expert staging";
        return false;
    }
    if (preload_on && cfg.full_model && !cfg.gpu_set.empty()) {
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<std::pair<int, int>> todo;
        for (int l = m.lo; l < m.hi; ++l)
            for (int e = 0; e < (int) NE; ++e)
                if (cfg.gpu_set[(size_t) l * (size_t) NE + (size_t) e]) todo.emplace_back(l, e);
        for (const auto& [l, e] : todo) m.blob_rest += Impl::blob_need(m.slot_bytes_of(m.layers[(size_t) (l - m.lo)], e));
        std::atomic<bool> bad{false};
        size_t bytes_up = 0;
        const bool readfile = [] { const char* v = std::getenv("QE_PROMPT_READFILE"); return v == nullptr || std::atoi(v) != 0; }();
        for (size_t b0 = 0; b0 < todo.size(); b0 += Impl::kStageBlobs) {
            const int nb = (int) std::min<size_t>(Impl::kStageBlobs, todo.size() - b0);
            std::function<void(int)> rd = [&](int i) {
                const auto [l, e] = todo[b0 + (size_t) i];
                std::string e2;
                // with ReadFile, as the RAM tier and the prompt path read (QE_PROMPT_READFILE=0: copied out of the
                // mapping): a copy out of the mapping leaves the file's pages in this process's working set, about
                // 9.4 GiB for the VRAM tier, which is not "available" RAM until Windows trims it
                const LayerTensors& lt = m.layers[(size_t) (l - m.lo)].lt;
                uint8_t* dst = m.pin_stage + (size_t) i * m.max_blob;
                if (!(readfile ? model.expert_blob_read(lt, e, dst, e2) : model.expert_blob_to(lt, e, dst, e2))) bad.store(true);
            };
            m.pool.run(nb, rd);
            if (bad.load()) { err = "replay: the cache preload could not read an expert"; return false; }
            for (int i = 0; i < nb; ++i) {
                const auto [l, e] = todo[b0 + (size_t) i];
                Impl::LayerState& st = m.layers[(size_t) (l - m.lo)];
                // a VRAM slot holds any expert of its layer (slot size); the copy is the expert's own bytes
                const size_t bytes = expert_bytes(st.lt, e);
                const size_t cap = m.slot_bytes_of(st, e);
                void* dev = m.blob_alloc(cap, err);
                if (dev == nullptr) return false;
                st.dev_cap[(size_t) e] = (uint32_t) cap;
                if (!ok(cudaMemcpyAsync(dev, m.pin_stage + (size_t) i * m.max_blob, bytes, cudaMemcpyHostToDevice, m.cs), "cache preload", err)) return false;
                st.dev_blob[(size_t) e] = dev;
                bytes_up += bytes;
            }
            if (!ok(cudaStreamSynchronize(m.cs), "cache preload sync", err)) return false;   // the staging is reused
        }
        const double s_cache = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::vector<std::pair<int, int>> ram;
        for (int l = m.lo; l < m.hi && !cfg.ram_set.empty(); ++l)
            for (int e = 0; e < (int) NE; ++e)
                if (cfg.ram_set[(size_t) l * (size_t) NE + (size_t) e] ||
                    (m.layers[(size_t) (l - m.lo)].trellis && !cfg.gpu_set[(size_t) l * (size_t) NE + (size_t) e] &&
                     std::getenv("QE_TRELLIS_STORE_ALL") != nullptr && std::atoi(std::getenv("QE_TRELLIS_STORE_ALL")) != 0))
                    ram.emplace_back(l, e);
        std::function<void(int)> fill = [&](int i) {
            std::string e2;
            m.host_get(ram[(size_t) i].first, m.layers[(size_t) (ram[(size_t) i].first - m.lo)].lt, ram[(size_t) i].second, e2);
        };
        for (size_t b0 = 0; b0 < ram.size(); b0 += 4096) {   // (the pool's task count is a 20-bit field)
            const int nb = (int) std::min<size_t>(4096, ram.size() - b0);
            std::function<void(int)> part = [&](int i) { fill((int) b0 + i); };
            m.pool.run(nb, part);
        }
        std::fprintf(stderr, "istos: preloaded %zu experts to VRAM (%.2f GiB, %.1f s) and %zu to the host store (%.1f s)\n",
                     todo.size(), (double) bytes_up / 1073741824.0, s_cache, ram.size(),
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() - s_cache);
        // The experts outside both tiers: into the OS file cache and this process's working set, by the workers,
        // before READY and after the preload (QE_WARM_FILE_CACHE=0: not at all). Measured: a first use through page
        // faults costs about 4 ms an expert; done in the background it slowed the first requests and, when it ran
        // before the preload, the pages were trimmed again.
        static const bool warm_on = [] { const char* v = std::getenv("QE_WARM_FILE_CACHE"); return v == nullptr || std::atoi(v) != 0; }();
        if (warm_on && cfg.spill_host_bytes < 0 && !cfg.ram_set.empty()) {
            const auto t1 = std::chrono::steady_clock::now();
            std::vector<std::pair<int, int>> cold;
            for (int l = m.lo; l < m.hi; ++l)
                for (int e = 0; e < (int) NE; ++e)
                    if (!cfg.gpu_set[(size_t) l * (size_t) NE + (size_t) e] && !cfg.ram_set[(size_t) l * (size_t) NE + (size_t) e] &&
                        !m.layers[(size_t) (l - m.lo)].trellis)
                        cold.emplace_back(l, e);
            size_t bytes = 0;
            for (const auto& c : cold) bytes += (size_t) m.layers[(size_t) (c.first - m.lo)].lt.experts.blob_bytes();
            for (size_t b0 = 0; b0 < cold.size(); b0 += 4096) {
                const int nb = (int) std::min<size_t>(4096, cold.size() - b0);
                std::function<void(int)> one = [&](int i) {
                    const auto [l, e] = cold[b0 + (size_t) i];
                    const LayerTensors& lt = m.layers[(size_t) (l - m.lo)].lt;
                    model.prefetch_experts(lt, &e, 1);
                    model.touch_experts(lt, &e, 1);
                };
                m.pool.run(nb, one);
            }
            std::fprintf(stderr, "istos: file cache warmed for the %zu experts outside both tiers (%.1f GiB, %.1f s)\n", cold.size(),
                         (double) bytes / 1073741824.0, std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count());
        }
    }
    return true;
}

// QE_LOOKAHEAD=1 with the CPU expert pool: starts the routing-aware prefetch (router copies, read slots, threads).
// It cannot fail: without routers or a buffer the prefetch stays off. So it does when no expert is left to read (absent).
void GpuLayerReplay::Impl::start_lookahead(Impl& m, size_t absent) {
    if (const char* v = std::getenv("QE_LOOKAHEAD"); v != nullptr && std::atoi(v) != 0 && m.epool) {
        if (absent == 0) {
            std::fprintf(stderr, "istos: QE_LOOKAHEAD: not started, every expert is on the card or in RAM\n");
            return;
        }
        const int64_t NE = m.g.n_expert, N = m.g.n_embd;
        auto envi = [](const char* k, int d, int a, int b) { const char* x = std::getenv(k); return x ? std::max(a, std::min(b, std::atoi(x))) : d; };
        m.la.attach(m.model, m.lo, m.hi, m.g.n_expert, m.g.n_embd, m.hs.table(), &m.gpu_set);
        for (const auto& lst : m.layers) m.la.add_layer(&lst.lt, lst.trellis);
        m.la.depth = envi("QE_LOOKAHEAD_DEPTH", 2, 1, 4);
        m.la.top_k = envi("QE_LOOKAHEAD_K", 10, 1, 64);
        m.la.nslots = envi("QE_LOOKAHEAD_SLOTS", 128, 8, 2048);
        m.la.wait_us = envi("QE_LOOKAHEAD_WAIT_US", 1500, 0, 100000);
        const int io = envi("QE_LOOKAHEAD_IO", 4, 1, 32);
        m.la.router.assign((size_t) (m.hi - m.lo), {});
        int n_layers_la = 0;
        // trellis layers: the early demand reads only, on page-locked slots that feed their PCIe uploads, and no
        // prediction (their misses after the adaptive tier are a long tail the router lookahead rarely names). Was
        // QE_LOOKAHEAD_TRELLIS=2, fixed; modes 0 (no page-locked slots) and 1 (predictions on trellis layers too) are
        // retired.
        bool any_trellis = false;
        for (const auto& lst : m.layers) any_trellis = any_trellis || lst.trellis;
        for (int l = m.lo; l < m.hi; ++l) {
            if (m.layers[(size_t) (l - m.lo)].trellis) continue;
            std::string e2;
            const WeightRef* w = m.need(l, "ffn_gate_inp.weight", e2);
            if (w == nullptr || w->bytes != (uint64_t) (NE * N) * 2) continue;
            std::vector<uint16_t>& R = m.la.router[(size_t) (l - m.lo)];
            R.resize((size_t) (NE * N));
            if (cudaMemcpy(R.data(), w->data, (size_t) w->bytes, cudaMemcpyDeviceToHost) != cudaSuccess) { (void) cudaGetLastError(); R.clear(); continue; }
            ++n_layers_la;
        }
        m.la.slot_bytes = (m.max_blob + 4095) & ~(size_t) 4095;
        // page-locked when the model has trellis layers: their slots feed PCIe uploads
        if (any_trellis &&
            cudaHostAlloc((void**) &m.la.buf, (size_t) m.la.nslots * m.la.slot_bytes, cudaHostAllocPortable) == cudaSuccess &&
            cudaEventCreateWithFlags(&m.la.pc_ev, cudaEventDisableTiming) == cudaSuccess) {
            m.la.buf_pinned = true;
        } else {
            (void) cudaGetLastError();
            if (m.la.buf != nullptr) { cudaFreeHost(m.la.buf); m.la.buf = nullptr; }
            m.la.buf = (uint8_t*) _aligned_malloc((size_t) m.la.nslots * m.la.slot_bytes, 4096);
        }
        if (m.la.buf != nullptr && n_layers_la > 0) {
            m.la.slots = std::make_unique<AheadSlot[]>((size_t) m.la.nslots);
            m.la.where = std::make_unique<std::atomic<int>[]>((size_t) (m.hi - m.lo) * (size_t) NE);
            for (size_t i = 0; i < (size_t) (m.hi - m.lo) * (size_t) NE; ++i) m.la.where[i].store(-1);
            if (io > 1) m.la.io.start(io - 1);
            m.la.th = std::thread([&m] { m.la.run(); });
            if (const char* dv = std::getenv("QE_LOOKAHEAD_DEMAND"); dv != nullptr && std::atoi(dv) != 0) {
                const int dio = envi("QE_LOOKAHEAD_DEMAND_IO", 4, 1, 32);
                for (int t = 0; t < dio; ++t)
                    m.la.dio.emplace_back([&m] {
                        for (;;) {
                            int q;
                            {
                                std::unique_lock<std::mutex> lk(m.la.dmu);
                                m.la.dcv.wait(lk, [&] { return m.la.dquit || !m.la.dq.empty(); });
                                if (m.la.dquit) return;
                                q = m.la.dq.front();
                                m.la.dq.pop_front();
                            }
                            m.la.read_part(q >> 2, q & 3);
                        }
                    });
                m.la.demand = true;
                std::fprintf(stderr, "istos: QE_LOOKAHEAD_DEMAND: in-place experts read into slots on %d threads\n", dio);
            }
            m.la.on = true;
            std::fprintf(stderr, "istos: routing-aware prefetch on (QE_LOOKAHEAD): %d layers' routers, depth %d, top %d, %d slots of %.2f MiB, %d read threads, wait %ld us\n",
                         n_layers_la, m.la.depth, m.la.top_k, m.la.nslots, (double) m.la.slot_bytes / 1048576.0, io, m.la.wait_us);
        } else {
            std::fprintf(stderr, "istos: QE_LOOKAHEAD: not started (no routers or no buffer)\n");
        }
    }
}

std::unique_ptr<GpuLayerReplay> GpuLayerReplay::create(const ReplayConfig& cfg, const FlashNextModel& model,
                                                       std::string& err) {
    std::unique_ptr<GpuLayerReplay> r(new GpuLayerReplay());
    r->p_ = std::make_unique<Impl>();
    Impl& m = *r->p_;
    m.model = &model;
    m.cfg = cfg;
    m.settings = ReplaySettings::from([](const char* k) { return std::getenv(k); }, kZeus10Default);
    if (const char* v = std::getenv("QE_CPU_THREADS")) m.cpu_threads = std::max(1, std::min(32, std::atoi(v)));
    // read before the preload carves the VRAM slots (it was read after them: the planner budgeted by own size while the
    // preload carved full slots, 10.29 GiB for pack A's 8.72 GiB plan; Ares review 20)
    if (const char* v = std::getenv("QE_SLOT_BY_SIZE")) m.slot_by_size = std::atoi(v) != 0;
    m.pool.start(m.cpu_threads - 1);
    {
        const char* v = std::getenv("QE_STRATA_POOL");
        if (cfg.full_model && (v == nullptr || std::atoi(v) != 0)) {
            namespace cp = strata::kernels::cpu;
            m.epool = std::make_unique<cp::ExpertPool>(cfg.pool_workers, true, true);
            // The host thread waits on the card between the pool's batches, on a core of its own: the last one that the
            // workers leave free. Not the first one: Windows sends the card's interrupts there (MEASURED 2026-12-22 on a
            // 9800X3D while Q4 wrote: 18,000 a second, 30% of that core's time). QE_HOST_CORE=first: there, as before; also
            // when the workers take every other core.
            const cp::CpuTopology topo = cp::detect_cpu_topology(true);
            const size_t cores = std::min(topo.worker_cores.size(), topo.is_hybrid ? (size_t) std::max(topo.p_cores - 1, 0) : topo.worker_cores.size());
            const bool spare = !m.settings.host_core_first && (size_t) m.epool->workers() < cores;
            const int host = spare ? topo.worker_cores[cores - 1] : cp::planned_host_core();
            cp::pin_current_thread(host);
            std::fprintf(stderr, "istos: CPU expert pool: %d pinned workers and the host thread (on processor %d)\n", m.epool->workers(), host);
        }
    }
    m.g = model.geometry();
    if (const char* mode = std::getenv("QE_DEPTH_KV"); mode && mode[0] != '\0') {
        if (std::strcmp(mode, "k8v4") == 0) m.kv_format = Impl::KvFormat::K8V4;
        else if (std::strcmp(mode, "q4") == 0) m.kv_format = Impl::KvFormat::Q4;
        else if (std::strcmp(mode, "f16") == 0) m.kv_format = Impl::KvFormat::F16;   // twice int8's memory, no 8-bit rounding
        else if (std::strcmp(mode, "int8") != 0) {
            err = "QE_DEPTH_KV must be int8, k8v4, q4 or f16";
            return nullptr;
        }
    }
    if (m.packed_kv()) {
#if !defined(QE_MODEL_QWEN4_35B)
        err = "QE_DEPTH_KV compressed caches require a Qwen4 CUDA build";
        return nullptr;
#endif
        constexpr auto geometry = strata::core::kQwen4_35BGeometry;
        if (m.g.head_dim != 256 || m.g.n_head_kv != geometry.n_head_kv || m.g.n_head != geometry.n_head) {
            err = "QE_DEPTH_KV compressed caches require Qwen4 16/2-head, 256-wide attention";
            return nullptr;
        }
    }
    if (const char* vc = std::getenv("QE_VAR_CONTEXT"); m.kv_format != Impl::KvFormat::Int8 && vc && std::atoll(vc) > 0) {
        err = "QE_VAR_CONTEXT lends an int8 cache only (QE_DEPTH_KV)";
        return nullptr;
    }
    m.lo = cfg.layer_lo;
    m.hi = cfg.layer_hi;
    if (m.lo < 0 || m.hi > m.g.n_layers || m.lo >= m.hi) { err = "replay: layer range"; return nullptr; }
    if (cfg.full_model && (m.lo != 0 || m.hi != m.g.n_layers)) { err = "replay: the full model needs every layer"; return nullptr; }
    // the --native preset's kernel switches (generate.cpp:2775-2779 and the set_* calls after the weight load)
    sk::gr_set_fp32_activations(false);
    sk::gr_set_native_mmvf(true);
    sk::shared_expert_set_native_bf16(true);
    sk::native_moe_combine_set_enabled(true);
    sk::native_router_set_enabled(true);
    sk::native_qsa_set_enabled(true);
    sk::native_qsa_indexer_set_enabled(true);
    sk::native_rope_set_enabled(true);
    sk::ple_set_native_bf16(true);
    sk::ple_set_native_postops(true);
    if (!ok(replay_stream(&m.cs, m.settings.stream_high), "stream", err)) return nullptr;

    // weights: the arena from the pack without the tensors served natively (generate.cpp:3212-3330), then the native
    // projections of our layers only (NativeDense::set_layer_range, as a layer split's stage does)
    std::set<std::string> skip;
    if (!strata::core::NativeDense::served_names(cfg.gguf_shards, true, skip, err)) return nullptr;
    skip.insert("output.weight");
    skip.insert("token_embd.weight");
    if (!strata::core::NativeDense::keep_unquantized_ple_key(cfg.pack_dir, skip, err)) return nullptr;
    // STRATA_HC_Q8=1: decode reads the hyper-connections as Q8_0, so their BF16 rows stay off the card (640 MiB on
    // Qwen4-35B-A3B). A prompt read converts each matrix back as it needs it (NativeDense::hc_bf16_view)
    if (strata::core::NativeDense::hc_q8_requested() && !strata::core::NativeDense::add_hc_skip(cfg.pack_dir, skip)) {
        err = "replay: cannot read the pack's index";
        return nullptr;
    }
    uint64_t pool = 0;
    if (!strata::core::WeightTable::pool_bytes(cfg.pack_dir, pool, err, &skip)) return nullptr;
    if (!m.arena.alloc(pool, err)) return nullptr;
    if (!m.wt.load(cfg.pack_dir, m.arena.p, pool, err, &skip)) return nullptr;
    strata::core::NativeDense::set_layer_range(m.lo, m.hi);
    if (!m.dense.load(cfg.gguf_shards, m.wt, err, true, m.lo, m.hi)) return nullptr;
    if (!m.arrange_hc_q8(err)) return nullptr;

    // QSA geometry and capacities (verify.cpp:635-637)
    m.s = sk::qsa_real_shapes();
    if (const char* pe = std::getenv("QE_PROFILE")) m.prof = std::atoi(pe);
    if (const char* pe = std::getenv("QE_CHECK_FINITE")) m.check_finite = std::atoi(pe) != 0;
    if (const char* ge = std::getenv("QE_GRAPHS")) m.graphs = std::atoi(ge) != 0;
    if (cudaHostAlloc((void**) &m.pin_x, (size_t) Impl::kMaxWindow * (size_t) m.g.n_embd * 4, cudaHostAllocMapped) != cudaSuccess ||
        cudaHostAlloc((void**) &m.pin_id, (size_t) Impl::kMaxWindow * (size_t) m.g.n_expert_used * 4, cudaHostAllocMapped) != cudaSuccess) {
        err = "replay: no page-locked memory for the read-back";
        return nullptr;
    }
    {
        const char* gf = std::getenv("QE_GR_FAST");
        m.gr_fast = !(gf && gf[0] == '0');
    }
    {   // Nsight 2026-12-05: memset and copy nodes idle the GPU about 30 us each per layer; kernels instead
        const char* kn = std::getenv("QE_KERNEL_NODES");
        if (!(kn && kn[0] == '0') &&
            cudaHostGetDevicePointer((void**) &m.pin_x_d, m.pin_x, 0) == cudaSuccess &&
            cudaHostGetDevicePointer((void**) &m.pin_id_d, m.pin_id, 0) == cudaSuccess)
            m.kernel_nodes = true;
        else {
            (void) cudaGetLastError();
            m.pin_x_d = nullptr;
            m.pin_id_d = nullptr;
        }
    }
    {
        const size_t cap = (size_t) Impl::kMaxWindow * (size_t) m.g.n_expert_used;
        m.plan_slot = ((8 * cap + 4 * (cap + 1) + 4 * cap + 4 * cap + 4 + 8 * cap) + 63) & ~(size_t) 63;
        if (cudaHostAlloc((void**) &m.pin_plan, m.plan_slot * (size_t) m.g.n_layers, cudaHostAllocMapped) != cudaSuccess) {
            m.pin_plan = nullptr;
            m.pin_plan_on = false;   // falls back to the pageable copies
        }
        const char* hr = std::getenv("QE_HOST_READS");
        if (m.kernel_nodes && (m.g.n_embd & 3) == 0 && !(hr != nullptr && hr[0] == '0')) {
            if (m.pin_plan != nullptr && cudaHostGetDevicePointer((void**) &m.pin_plan_d, m.pin_plan, 0) != cudaSuccess) m.pin_plan_d = nullptr;
            m.rows_cap = cap;
            if (cudaHostAlloc((void**) &m.rows_h, cap * ((size_t) m.g.n_embd + 1) * 4, cudaHostAllocMapped) != cudaSuccess) m.rows_h = nullptr;
            else if (cudaHostGetDevicePointer((void**) &m.rows_d, m.rows_h, 0) != cudaSuccess) {
                (void) cudaFreeHost(m.rows_h);
                m.rows_h = nullptr;
            }
            if (m.rows_h == nullptr || m.pin_plan_d == nullptr) (void) cudaGetLastError();
            if (m.rows_h != nullptr && cfg.full_model && m.settings.split_ahead && cfg.pcie_num == 0 &&
                StepGates::fits(m.g.n_expert, m.g.n_expert_used)) {   // QE_SPLIT_AHEAD
                const int L = (int) m.g.n_layers;
                const size_t flags = StepGates::bytes(L), inputs = (size_t) (L * Impl::kMaxWindow) * (size_t) m.g.n_embd * 4;
                uint8_t *h = nullptr, *d = nullptr;
                if (cudaHostAlloc((void**) &h, flags + inputs, cudaHostAllocMapped) == cudaSuccess &&
                    cudaHostGetDevicePointer((void**) &d, h, 0) == cudaSuccess) {
                    m.gates.host = h;
                    m.gates.card = d;
                    m.gates.layers = L;
                    m.ahead_g.resize((size_t) m.pieces() + 1);
                    m.ahead_x = (float*) (h + flags);
                    m.ahead_x_d = (float*) (d + flags);
                } else {   // layer by layer, as without the switch
                    if (h != nullptr) cudaFreeHost(h);
                    (void) cudaGetLastError();
                }
            }
        }
    }
    m.max_cells = (cfg.max_positions + m.s.page_size - 1) / m.s.page_size * m.s.page_size;
    m.cap = sk::qsa_selection_width(sk::kTopkMaxCells, m.s);
    m.max_blocks = m.max_cells / m.s.idx_block + 2;

    const int64_t N = m.g.n_embd, C = m.g.ssm_conv_channels;
    const int64_t HV = m.g.ssm_v_heads, HD = m.g.head_dim, NKV = m.g.n_head_kv;
    const int64_t NE = m.g.n_expert, K = m.g.n_expert_used, FF = m.g.n_ff;
    const int64_t gdn_floats = m.g.ssm_state_size * HV * m.g.ssm_state_size + C * (m.g.ssm_d_conv - 1);
    if (const char* v = std::getenv("QE_TRELLIS_MULTI")) m.trellis_multi = std::atoi(v) != 0;
    if (const char* v = std::getenv("QE_TRACE_EXPERTS"); v != nullptr && v[0] != '\0') {
        m.trace = std::fopen(v, "w");
        if (m.trace != nullptr) {
            std::setvbuf(m.trace, nullptr, _IOFBF, 1 << 22);
            std::fprintf(m.trace, "# istos expert trace v1: W win pos0 T | D win layer e:rank:tok:kind;... | S win layer e src bytes | "
                                  "G win layer front cached wait miss copies (ms) | A win layer in out | "
                                  "R win layer w;... (router top-10 weights, D order)\n");
            std::fprintf(stderr, "istos: QE_TRACE_EXPERTS: writing %s\n", v);
        }
    }
    if (const char* v = std::getenv("QE_SKIP_LOGICAL"); v != nullptr && std::atoi(v) != 0 &&
        m.cfg.logical_set.size() == (size_t) (m.g.n_layers * m.g.n_expert))
        m.skip_logical = true;
    // (the device-planned hits read the cache table: sync_tab lists only logically resident served experts in this
    // mode; QE_SKIP_LOGICAL_DEVHITS=0 turns the device-planned hits off instead)
    if (const char* v = std::getenv("QE_TRELLIS_LRU"); v != nullptr && std::atoi(v) != 0) {
        const int64_t NE = m.g.n_expert;
        const size_t nl = (size_t) (m.hi - m.lo);
        m.lru = true;
        m.lru_t.assign(nl * (size_t) NE, 0);
        m.lru_pend.assign(nl, {});
        m.lru_free.assign(nl, {});
        if (m.cfg.rank.size() == (size_t) (m.g.n_layers * NE))   // the startup ages: lower ranked is older
            for (int l = m.lo; l < m.hi; ++l)
                for (int e = 0; e < (int) NE; ++e)
                    m.lru_t[(size_t) (l - m.lo) * (size_t) NE + (size_t) e] = -(int64_t) m.cfg.rank[(size_t) l * (size_t) NE + (size_t) e];
        if (const char* w = std::getenv("QE_TRELLIS_LRU_NOFIT_EVERY")) m.lru_nofit_every = std::max(0, std::atoi(w));
        if (const char* w = std::getenv("QE_TRELLIS_DECAY"); w != nullptr && std::atoi(w) != 0) {
            m.lru_decay = true;
            m.lru_s.assign(nl * (size_t) NE, 0.0f);
            m.lru_calls.assign(nl, 0);
            std::fprintf(stderr, "istos: QE_TRELLIS_DECAY: victims by decayed use counts (x0.7 every 4th window)\n");
        }
        std::fprintf(stderr, "istos: QE_TRELLIS_LRU: trellis decode misses admitted to their layer's slots (ages %s)\n",
                     m.cfg.rank.empty() ? "all equal" : "from the startup ranking");
    }
    if (m.skip_logical) if (const char* dv = std::getenv("QE_SKIP_LOGICAL_DEVHITS"); dv != nullptr && std::atoi(dv) == 0) m.dev_hits = false;
    if (const char* v = std::getenv("QE_TRELLIS_PLAN_MAPPED")) m.plan_mapped = std::atoi(v) != 0;
    if (const char* v = std::getenv("QE_PCIE_READY_FIRST")) m.ready_first = std::atoi(v) != 0;
    m.jt.open(m.hi - m.lo);
    m.use.open(m.g.n_layers, m.g.n_expert);
    if (const char* v = std::getenv("QE_SPLIT_TABLE"); v != nullptr && v[0] != '\0') {
        for (const char* c = v; *c != '\0';) {
            char* e = nullptr;
            const long x = std::strtol(c, &e, 10);
            if (e == c || x < 0 || x > 64) { err = "QE_SPLIT_TABLE: whole numbers from 0 to 64, separated by commas or semicolons"; return nullptr; }
            m.split_table.push_back((int) x);
            c = *e == ',' || *e == ';' ? e + 1 : e;
        }
    }
    if (const char* v = std::getenv("QE_JOIN_FLUSH")) m.join_flush = std::atoi(v) != 0;
    if (const char* v = std::getenv("QE_COPY_ASIDE")) m.copy_aside = std::atoi(v) != 0;
    if (const char* v = std::getenv("QE_PROFILE_GPU"); v != nullptr && std::atoi(v) != 0 && m.prof) {
        m.prof_gpu = true;
        m.gp_ev.assign((size_t) (m.hi - m.lo), std::array<cudaEvent_t, 12>{});
        m.gp_mask.assign((size_t) (m.hi - m.lo), 0);
    }
    {
        int64_t n_gdn = 0;
        int first = -1;
        bool consecutive = true;   // the batch indexes GDN layers in order; any layer order works, the count must match
        for (int l = m.lo; l < m.hi; ++l) {
            LayerTensors lt;
            if (!model.layer(l, lt, err)) return nullptr;
            if (lt.kind == LayerKind::Gdn) { if (first < 0) first = l; ++n_gdn; }
        }
        (void) consecutive;
        auto round_f = [](int64_t f) { return (f * 4 + 255) / 256 * 64; };   // floats, rounded to 256 bytes
        m.gdn_stride = round_f(gdn_floats);
        m.gqkv_stride = round_f(Impl::kMaxWindow * C);
        m.ggb_stride = round_f(Impl::kMaxWindow * HV);
        if (n_gdn > 0 &&
            m.gdn_all.alloc((size_t) (n_gdn * m.gdn_stride) * 4, err) && m.gqkv_all.alloc((size_t) (n_gdn * m.gqkv_stride) * 4, err) &&
            m.ghb_all.alloc((size_t) (n_gdn * m.gqkv_stride) * 4, err) && m.ggate_all.alloc((size_t) (n_gdn * m.ggb_stride) * 4, err) &&
            m.gbeta_all.alloc((size_t) (n_gdn * m.ggb_stride) * 4, err)) {
            m.gdn_n = n_gdn;
            m.gdn_first = first;
            m.gdn_batch = true;
            std::fprintf(stderr, "istos: batched GDN commit: %lld GDN layers in one allocation per array\n",
                         (long long) n_gdn);
        } else if (n_gdn > 0) {
            return nullptr;
        }
    }

    if (!Impl::setup_layers(m, cfg, model, err)) return nullptr;
    if (m.kv_format != Impl::KvFormat::Int8) {
        const auto kv = m.kv_rows();
        size_t kv_bytes = 0;
        for (const auto& st : m.layers)
            kv_bytes += st.k_q.bytes + st.v_q.bytes + st.k_scale.bytes + st.v_scale.bytes;
        std::fprintf(stderr, "istos: QE_DEPTH_KV=%s K_row=%zu V_row=%zu cells=%lld kv_bytes=%zu\n",
                     m.float_kv() ? "f16" : m.packed_keys() ? "q4" : "k8v4", kv.k + kv.k_scale, kv.v + kv.v_scale,
                     (long long) m.max_cells, kv_bytes);
    }
    if (const char* v = std::getenv("QE_VAR_CONTEXT"); v != nullptr && std::atoll(v) > 0) {
        if (const char* w = std::getenv("QE_VAR_CONTEXT_STEP")) m.vc_step = std::max<int64_t>(m.s.page_size, std::atoll(w));
        if (const char* w = std::getenv("QE_VAR_CONTEXT_MARGIN")) m.vc_margin = std::max<int64_t>(Impl::kMaxWindow, std::atoll(w));
        if (const char* w = std::getenv("QE_VAR_CONTEXT_CARVE")) m.vc_carve_on = std::atoi(w) != 0;
        m.vc_step = (m.vc_step + m.s.page_size - 1) / m.s.page_size * m.s.page_size;
        const int64_t start = (std::atoll(v) + m.s.page_size - 1) / m.s.page_size * m.s.page_size;
        if (!m.lru) {
            std::fprintf(stderr, "istos: QE_VAR_CONTEXT ignored: it lends to the trellis LRU slots (QE_TRELLIS_LRU=1)\n");
        } else if (start < m.max_cells) {
            m.vc_on = true;
            m.vc_start = m.vc_cur = start;
            m.vc_row = (size_t) (NKV * HD);
            for (auto& st : m.layers)
                if (st.k_q.p != nullptr) {
                    m.vc_reg.push_back({st.k_q.as<uint8_t>(), st.k_q.as<uint8_t>() + (size_t) m.max_cells * m.vc_row});
                    m.vc_reg.push_back({st.v_q.as<uint8_t>(), st.v_q.as<uint8_t>() + (size_t) m.max_cells * m.vc_row});
                }
            std::fprintf(stderr, "istos: QE_VAR_CONTEXT: cells %lld-%lld of %zu K/V buffers lent to the expert cache "
                                 "(%.2f GiB), returned in steps of %lld cells\n",
                         (long long) start, (long long) m.max_cells, m.vc_reg.size(),
                         (double) ((size_t) (m.max_cells - start) * m.vc_row * m.vc_reg.size()) / 1073741824.0,
                         (long long) m.vc_step);
        }
    }

    if (!Impl::alloc_buffers(m, cfg, err)) return nullptr;
    if (!Impl::load_embed_head_ple(m, cfg, err)) return nullptr;
    if (cfg.experts == ReplayConfig::Experts::Strata &&
        (cfg.gpu_set.size() != (size_t) (m.g.n_layers * NE) || cfg.ram_set.size() != cfg.gpu_set.size())) {
        err = "replay: the Strata expert mode needs the residency sets";
        return nullptr;
    }
    {   // the host blob store: room for the RAM tier (the experts Strata keeps in pinned RAM) plus 1 GiB
        m.hs.chunk_alloc = [](size_t n, bool& locked) -> void* {   // page-locked where it can be
            void* c = nullptr;
            locked = cudaHostAlloc(&c, n, cudaHostAllocDefault) == cudaSuccess;
            if (!locked) c = std::malloc(n);
            return c;
        };
        m.hs.chunk_free = [](void* c, bool locked) { if (locked) cudaFreeHost(c); else std::free(c); };
        m.hs.init(m.lo, m.hi, NE);
        // the cap: the RAM tier's own bytes plus a small slack (QE_HOST_SLACK_MIB, default 256). It was the tier's
        // count times the LARGEST blob plus 1 GiB, several GiB above the budget; with the adaptive tier's exchange
        // (a victim copied back into the store when its newcomer came from the file) the page-locked store then grew
        // with use until RAM ran out (MEASURED 2026-11-28: budget 30, private +3.6 GB in three requests). Past the
        // cap a victim is not copied back; it is read from the file at its next use, as any cold expert.
        size_t ram_bytes = 0, ram = 0;
        for (int l = m.lo; l < m.hi; ++l)
            for (int64_t e = 0; e < NE; ++e)
                if (!cfg.ram_set.empty() && cfg.ram_set[(size_t) l * (size_t) NE + (size_t) e]) {
                    ram_bytes += (expert_bytes(m.layers[(size_t) (l - m.lo)].lt, (int) e) + 63) & ~(size_t) 63;
                    ++ram;
                }
        const size_t slack = (size_t) [] { const char* v = std::getenv("QE_HOST_SLACK_MIB"); return v ? std::max(0, std::atoi(v)) : 256; }() << 20;
        if (ram > 0) m.hs.cap = ram_bytes + slack;
        // trellis layers: the same tiers as served (the RAM tier's experts in the store, the rest read from the stacked
        // files per use); QE_TRELLIS_STORE_ALL=1 keeps every trellis expert of those layers in the store instead (41 GB
        // for layers 2-47: more than this PC's RAM)
        static const bool trellis_all = [] { const char* v = std::getenv("QE_TRELLIS_STORE_ALL"); return v != nullptr && std::atoi(v) != 0; }();
        for (const Impl::LayerState& st : m.layers)
            if (st.trellis && trellis_all) m.hs.cap += (size_t) NE * (((size_t) st.lt.experts.blob_bytes() + 63) & ~(size_t) 63);
        if (const char* v = std::getenv("QE_HOST_BLOB_GIB")) m.hs.cap = (size_t) (std::atof(v) * 1073741824.0);
        m.hs.cap_max = m.hs.cap;
        if (const char* v = std::getenv("QE_RAM_ADAPT")) m.ram_adapt = std::atoi(v) != 0;
        // QE_RAM_ADAPT=2: no fixed budget. The store may grow to every expert that is not in VRAM (the ceiling), it
        // starts at what is free less the grow level (QE_RAM_GROW_GIB, 8), and the tiers below move it with the
        // machine's free RAM from then on (the --resident-budget-gib placement still decides the PCIe share).
        if (const char* v = std::getenv("QE_RAM_ADAPT"); v != nullptr && std::atoi(v) == 2) {
            size_t all = 0;
            for (int l = m.lo; l < m.hi; ++l)
                for (int64_t e = 0; e < NE; ++e)
                    if (cfg.gpu_set.empty() || !cfg.gpu_set[(size_t) l * (size_t) NE + (size_t) e])
                        all += (expert_bytes(m.layers[(size_t) (l - m.lo)].lt, (int) e) + 63) & ~(size_t) 63;
            m.ram_auto = true;
            m.hs.cap_max = all;
        }
        if (const char* v = std::getenv("QE_RAM_LIGHT_GIB")) m.ram_light = std::atof(v);
        if (const char* v = std::getenv("QE_RAM_HARD_GIB")) m.ram_hard = std::atof(v);
        if (const char* v = std::getenv("QE_RAM_FLOOR_GIB")) m.ram_floor = std::atof(v);
        if (const char* v = std::getenv("QE_RAM_GROW_GIB")) m.ram_grow = std::atof(v);
        if (m.ram_auto) {
            MEMORYSTATUSEX ms{};
            ms.dwLength = sizeof(ms);
            GlobalMemoryStatusEx(&ms);
            const double room = (double) ms.ullAvailPhys / 1073741824.0 - m.ram_grow;
            m.hs.cap = std::min(m.hs.cap_max, room > 0 ? (size_t) (room * 1073741824.0) : (size_t) 0);
        }
        if (m.ram_adapt)
            std::fprintf(stderr, "istos: RAM-adaptive host store%s: light %.1f, hard %.1f, floor %.1f, grow above %.1f GiB available; "
                         "starts at %.2f GiB, ceiling %.2f GiB\n", m.ram_auto ? " (no fixed budget)" : "", m.ram_light, m.ram_hard,
                         m.ram_floor, m.ram_grow, (double) m.hs.cap / 1073741824.0, (double) m.hs.cap_max / 1073741824.0);
    }
    if ((!cfg.dflash2_dir.empty() || !cfg.mtp_dir.empty()) && m.head.type() == sk::kSharedBf16) {
        err = "a draft model works from the output head's quantized rows, and this model's head is BF16: start without a draft model";
        return nullptr;
    }
    if (!cfg.dflash2_dir.empty()) {
#if defined(QE_MODEL_QWEN4_35B)
        if (!cfg.full_model || !cfg.mtp_dir.empty() || m.g.n_embd != 2048 || m.g.n_layers != 40) {
            err = "DFlash2 requires the full 40-layer Qwen4 target and exclusive drafter selection";
            return nullptr;
        }
        if (!dflash2_check::position(std::getenv("QE_DFLASH2_DIAG_AT"), m.tap_check_pos)) {
            err = "QE_DFLASH2_DIAG_AT must be a nonnegative target input position";
            return nullptr;
        }
        m.dflash2 = DFlash2::create(cfg.dflash2_dir, &m.embed, &m.head, Impl::kMaxWindow, m.cs, err);
        if (!m.dflash2 || !m.draft_taps.alloc(Impl::kDraftTaps * Impl::kMaxWindow * (size_t) m.g.n_embd * sizeof(float), err))
            return nullptr;
#else
        err = "--dflash2 requires the Qwen4 engine build";
        return nullptr;
#endif
    }
    if (cfg.full_model && !cfg.mtp_dir.empty()) {
        m.mtp = MtpDraft::create(cfg.mtp_dir, m.g, &m.embed, &m.head, m.max_cells,
                                 Impl::kMaxWindow, m.cs, err);   // prompt windows go up to kMaxWindow rows
        if (!m.mtp) return nullptr;
    }
    // the split head holds the same weights, and the draft layer has copied its rows (398 MiB on Qwen4-35B-A3B)
    if (m.head_split_mode == 1 && cfg.dflash2_dir.empty()) m.head.drop_weights();
    if (cfg.full_model && cfg.experts == ReplayConfig::Experts::Strata) {
        // the batched prompt path needs a quantised product kernel for every layer's expert formats
        namespace mq = strata::prefill::mmq;
        // (a trellis layer has its own grouped product, model/trellis_gemm.hpp; QE_TRELLIS_PROMPT=0: windows)
        static const bool tr_prompt = [] { const char* v = std::getenv("QE_TRELLIS_PROMPT"); return v == nullptr || std::atoi(v) != 0; }();
        bool all = mq::built() && (!m.any_trellis || (tr_prompt && FF % 64 == 0 && N % 64 == 0));
        static const bool grouped_ok = [] { const char* v = std::getenv("QE_PROMPT_GROUPED"); return v == nullptr || std::atoi(v) != 0; }();
        std::string grouped_layers;
        for (Impl::LayerState& st : m.layers) {
            if (st.trellis) continue;
            const bool mmq_ok = mq::supported(st.lt.experts.gate_up_type) && mq::supported(st.lt.experts.down_type) &&
                  mq::fits(st.lt.experts.gate_up_type, 2 * FF) && mq::fits(st.lt.experts.down_type, N) &&
                  mq::matrix_bytes(st.lt.experts.gate_up_type, 2 * FF, N) == (size_t) (st.lt.experts.gate_bytes + st.lt.experts.up_bytes) &&
                  mq::matrix_bytes(st.lt.experts.down_type, N, FF) == (size_t) st.lt.experts.down_bytes;
            if (!mmq_ok && grouped_ok && sk::native_expert_supported(st.lt.experts.gate_up_type, st.lt.experts.down_type, N, FF)) {
                st.prompt_grouped = m.any_prompt_grouped = true;
                grouped_layers += (grouped_layers.empty() ? "" : ",") + std::to_string(&st - m.layers.data() + m.lo);
                continue;
            }
            all = all && mmq_ok;
        }
        if (all && !grouped_layers.empty())
            std::fprintf(stderr, "istos: batched prompts: layer(s) %s run their experts through the grouped native kernel (no MMQ for their formats)\n",
                         grouped_layers.c_str());
        int chunk = 8192;   // the cap; prompt_begin picks the chunk that leaves the reserve free
        if (const char* v = std::getenv("QE_PROMPT_CHUNK")) chunk = std::max(0, std::min(8192, std::atoi(v)));
        m.prompt_max = all ? chunk : 0;
        if (!all) std::fprintf(stderr, "istos: no batched prompt path for this pack's expert formats; prompts are read in windows\n");
    }
    // A separately opted-in elastic ceiling. Fixed profiles always keep their
    // original mask. At this point KV, dense weights and the draft are allocated.
    const char* fit = std::getenv("QE_DEPTH_FIT");
    const bool spill = cfg.spill_host_bytes >= 0;
    if ((spill || (m.settings.depth_auto && fit && std::strcmp(fit, "1") == 0)) &&
        cfg.full_model && cfg.experts == ReplayConfig::Experts::Strata) {
        if (m.lru || m.vc_on || m.skip_logical || m.any_trellis || m.lo != 0 ||
            m.hi != m.g.n_layers || m.cfg.rank.size() != m.cfg.gpu_set.size()) {
            err = "replay: depth fit requires a full ranked native pack without alternate placement";
            return nullptr;
        }
        size_t free_bytes = 0, minimum = 0;
        if (!physical_free(free_bytes) || (m.prompt_max >= 256 && !m.alloc_prompt_ws(256, err, &minimum))) {
            err = "replay: could not measure the first request's memory budget";
            return nullptr;
        }
        // The copy stream is opened later. Include its staging and maintain
        // the configured free reserve for graph growth and other applications.
        const size_t staging = (size_t)2 * Impl::kGroup * m.max_blob;
        const size_t reserve = m.settings.prompt_keep_free + minimum + staging;
        std::vector<size_t> slots(m.cfg.gpu_set.size());
        for (size_t i = 0; i < slots.size(); ++i)
            if (m.cfg.gpu_set[i]) slots[i] = m.slot_bytes_of(m.layers[i / (size_t)NE], (int)(i % (size_t)NE));
#ifdef QE_PASCAL
        constexpr size_t granule = (size_t)64 << 20;
#else
        constexpr size_t granule = (size_t)512 << 20;
#endif
        const size_t gpu_room = free_bytes > reserve ? free_bytes - reserve : 0;
        size_t count;
        if (spill) {
            if (m.ram_auto || m.ram_adapt || cfg.tail_rank != 0 || std::getenv("QE_HOST_BLOB_GIB")) {
                err = "replay: cannot combine automatic spill and a separate host policy";
                return nullptr;
            }
            // Keep 6 GiB for Windows and a further GiB for staging, the final
            // 256 MiB HostStore chunk, allocator slack and the next request.
            MEMORYSTATUSEX status{};
            status.dwLength = sizeof(status);
            if (!GlobalMemoryStatusEx(&status)) {
                err = "replay: cannot measure physical RAM available to experts";
                return nullptr;
            }
            constexpr size_t headroom = size_t{7} << 30;
            const size_t available = (size_t)status.ullAvailPhys;
            const size_t host_room = std::min((size_t)cfg.spill_host_bytes,
                                              available > headroom ? available - headroom : size_t{0});
            std::vector<size_t> payload(slots.size());
            for (size_t i = 0; i < slots.size(); ++i) {
                const auto& layer = m.layers[i / (size_t)NE];
                slots[i] = m.slot_bytes_of(layer, (int)(i % (size_t)NE));
                payload[i] = expert_bytes(layer.lt, (int)(i % (size_t)NE));
            }
            if (!fit_spill(m.cfg.gpu_set, m.cfg.ram_set, cfg.rank, slots, payload, granule, gpu_room, host_room)) {
                err = "replay: invalid expert placement or no GPU chunk fits after reserves";
                return nullptr;
            }
            count = std::count(m.cfg.gpu_set.begin(), m.cfg.gpu_set.end(), uint8_t{1});
            m.hs.cap = host_room;
            m.hs.cap_max = (size_t)cfg.spill_host_bytes;
            m.ram_adapt = count < slots.size();
            m.ram_light = 6.0;
            m.ram_hard = 5.0;
            m.ram_floor = 4.0;
            m.ram_grow = 9.0;
            const size_t host = std::count(m.cfg.ram_set.begin(), m.cfg.ram_set.end(), uint8_t{1});
            std::fprintf(stderr, "istos: planned expert tiers GPU=%zu host=%zu file=%zu host_cap_mib=%zu\n",
                         count, host, slots.size() - count - host, host_room >> 20);
        } else {
            count = PromptDepthPolicy::fit_experts(m.cfg.gpu_set, cfg.rank, slots, granule, gpu_room);
        }
        if (!count || count == PromptDepthPolicy::impossible) {
            err = "replay: no usable ranked expert chunk after the prompt reserve";
            return nullptr;
        }
        std::fprintf(stderr, "istos: depth fit experts=%zu free_mib=%zu reserve_mib=%zu\n",
                     count, free_bytes >> 20, reserve >> 20);
    }
    m.gpu_set = m.cfg.gpu_set;
    if (!Impl::preload_experts(m, m.cfg, model, err)) return nullptr;
    m.heat.assign((size_t) (m.g.n_layers * NE), 0.0f);
    {
        std::string e2;
        if (!m.commit_buf.alloc((size_t) (2 + Impl::kMaxWindow) * 4, e2) ||
            !m.hist_snap.alloc((size_t) Impl::kMaxWindow * (size_t) sk::NG_HIST * (size_t) sk::NG_HC_DIM * 4, e2) ||
            !m.gz_w.alloc((size_t) (Impl::kMaxWindow * m.g.ssm_value_dim) * 4, e2) ||
            !m.gy_w.alloc((size_t) (Impl::kMaxWindow * m.g.ssm_value_dim) * 4, e2) ||
            !m.rt_logits_w.alloc((size_t) (Impl::kMaxWindow * NE) * 4, e2) || !m.rt_ids_w.alloc((size_t) (Impl::kMaxWindow * K) * 4, e2) ||
            !m.sh_gate_w.alloc((size_t) (Impl::kMaxWindow * FF) * 4, e2) || !m.sh_up_w.alloc((size_t) (Impl::kMaxWindow * FF) * 4, e2) ||
            !m.sh_g_w.alloc((size_t) Impl::kMaxWindow * 4, e2) || !m.sh_q8_w.alloc((size_t) Impl::kMaxWindow * (size_t) (6144 / 32 * 36), e2)) {
            err = e2;
            return nullptr;
        }
    }
    const int32_t one = 1;
    if (const char* v = std::getenv("QE_DEVICE_HITS")) m.dev_hits = std::atoi(v) != 0;
    if (m.dev_hits && cudaEventCreateWithFlags(&m.ev_ids, cudaEventDisableTiming) != cudaSuccess) {
        (void) cudaGetLastError();
        m.ev_ids = nullptr;
    }
    if (const char* v = std::getenv("QE_PROMPT_OVERLAP")) m.prompt_overlap = std::atoi(v) != 0;
    if (const char* v = std::getenv("QE_DECODE_EARLY_HITS")) m.early_hits = std::atoi(v) != 0;
    if (const char* v = std::getenv("QE_ADAPT_TRELLIS")) m.adapt_trellis = std::atoi(v) != 0;
    if (const char* v = std::getenv("QE_LOAN_HOST_COPY")) m.loans.host_copy = std::atoi(v) != 0;
    if (const char* v = std::getenv("QE_PROMPT_READFILE")) m.prompt_readfile = std::atoi(v) != 0;
    if (const char* v = std::getenv("QE_PROMPT_STAGE_ALL")) m.stage_all = std::atoi(v) != 0;
    if (const char* v = std::getenv("QE_ADAPTER_PROMPT")) m.adapter_prompt = std::atoi(v) != 0;
    for (cudaEvent_t& e : m.ev_stage)
        if (!ok(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "staging event", err)) return nullptr;
    {
        const char* v = std::getenv("QE_PROMPT_COPY_STREAM");
        if (v == nullptr || std::atoi(v) != 0) {
            if (!ok(replay_stream(&m.ps, m.settings.stream_high), "prompt copy stream", err)) return nullptr;
            for (cudaEvent_t* e : {&m.ev_copied[0], &m.ev_copied[1], &m.ev_gathered[0], &m.ev_gathered[1]})
                if (!ok(cudaEventCreateWithFlags(e, cudaEventDisableTiming), "staging event", err)) return nullptr;
        }
    }
    {
        const char* v = std::getenv("QE_DECODE_OVERLAP");
        if (v == nullptr || std::atoi(v) != 0) {
            if (!ok(replay_stream(&m.dps, m.settings.stream_high), "decode copy stream", err) ||
                !ok(cudaEventCreateWithFlags(&m.ev_dfree, cudaEventDisableTiming), "decode event", err) ||
                !ok(cudaEventCreateWithFlags(&m.ev_dcopied, cudaEventDisableTiming), "decode event", err))
                return nullptr;
        }
    }
    {
        const char* v = std::getenv("QE_PROMPT_IDS_EVENT");
        if ((v == nullptr || std::atoi(v) != 0) && !ok(cudaEventCreateWithFlags(&m.ev_idsdown, cudaEventDisableTiming), "ids event", err))
            return nullptr;
    }
    if (const char* v = std::getenv("QE_ADAPT_EXCHANGE")) m.exchange = std::atoi(v) != 0;
    if (const char* v = std::getenv("QE_ADAPT_FROM_FILE")) m.adapt_from_file = std::atoi(v) != 0;
    if (const char* v = std::getenv("QE_ADAPT_ROLL")) m.roll = std::atoi(v) != 0;
    if (m.cfg.adapt_every > 0 &&
        (!ok(replay_stream(&m.as, m.settings.stream_high), "adapt stream", err) ||
         !ok(cudaEventCreateWithFlags(&m.ev_adapt, cudaEventDisableTiming), "adapt event", err) ||
         !ok(cudaEventCreateWithFlags(&m.ev_cs, cudaEventDisableTiming), "adapt event", err)))
        return nullptr;
    for (Impl::LayerState& st : m.layers)   // (fills tab_h, which the count below reads)
        if (!m.sync_tab(st, err)) return nullptr;
    size_t absent = 0;   // experts that are neither on the card nor in RAM
    for (int l = m.lo; l < m.hi; ++l)
        for (int e = 0; e < (int) NE; ++e)
            absent += m.layers[(size_t) (l - m.lo)].tab_h[(size_t) e] == 0 && m.hs.at(l, e).load(std::memory_order_acquire) == nullptr;
    if (m.gates.host != nullptr && absent > 0) {   // the card may wait for the processor, but not for a disk
        m.ahead_off = true;
        std::fprintf(stderr, "istos: %zu experts are neither on the card nor in RAM: steps go layer by layer\n", absent);
    }
    if (!ok(cudaMemcpyAsync(m.one.p, &one, 4, cudaMemcpyHostToDevice, m.cs), "one", err)) return nullptr;
    Impl::start_lookahead(m, absent);
    m.h_x.resize((size_t) N);
    m.h_parts.resize((size_t) (K * N));
    return r;
}

bool GpuLayerReplay::reset(std::string& err) {
    Impl& m = *p_;
    if (!m.cache_ready(err)) return false;
    if (m.mtp) m.mtp->reset();
#if defined(QE_MODEL_QWEN4_35B)
    if (m.dflash2) { m.dflash2->reset(); m.tap_check_seen = false; }
#endif
    if (m.ple_hist.p && !ok(cudaMemsetAsync(m.ple_hist.p, 0, m.ple_hist.bytes, m.cs), "reset", err)) return false;
    for (auto& st : m.layers)
        for (Dev* d : {&st.gdn, &st.k_q, &st.v_q, &st.k_scale, &st.v_scale, &st.idx_tail, &st.idx_dead, &st.idx_pooled,
                       &st.idx_block_pos}) {
            // QE_VAR_CONTEXT: cells at or past vc_cur hold lent experts and are zero again only when returned
            const size_t n = (m.vc_on && (d == &st.k_q || d == &st.v_q)) ? (size_t) m.vc_cur * m.vc_row : d->bytes;
            if (d->p && n > 0 && !ok(cudaMemsetAsync(d->p, 0, n, m.cs), "reset", err)) return false;
        }
    if (!ok(cudaStreamSynchronize(m.cs), "reset sync", err)) return false;
    m.ple_prev[0] = m.ple_prev[1] = -1;
    m.clear_window();
    m.stalled = false;
    if (m.vc_on && m.vc_cur > m.vc_start) {   // a new sequence: the returned cells are lent again (they are zero now)
        std::fprintf(stderr, "istos: QE_VAR_CONTEXT: cells %lld-%lld lent again\n", (long long) m.vc_start, (long long) m.vc_cur);
        m.vc_cur = m.vc_start;
    }
    return true;
}

StateSnapshot& StateSnapshot::operator=(StateSnapshot&& o) noexcept {
    if (this != &o) {
        if (host) cudaFreeHost(host);
        host = o.host; bytes = o.bytes; state = o.state; kv_from = o.kv_from; kv_to = o.kv_to; kv_format = o.kv_format;
        ple_prev[0] = o.ple_prev[0]; ple_prev[1] = o.ple_prev[1];
        o.host = nullptr; o.bytes = 0;
    }
    return *this;
}
StateSnapshot::~StateSnapshot() { if (host) cudaFreeHost(host); }

// The running-state pieces, in a fixed order (see StateSnapshot)
std::vector<std::pair<void*, size_t>> GpuLayerReplay::running_pieces() const {
    Impl& m = *p_;
    std::vector<std::pair<void*, size_t>> v;
    for (auto& st : m.layers)
        for (Dev* d : {&st.gdn, &st.idx_tail, &st.idx_dead, &st.idx_block_pos})
            if (d->p && d->bytes > 0) v.emplace_back(d->p, d->bytes);
    if (m.ple_hist.p && m.ple_hist.bytes > 0) v.emplace_back(m.ple_hist.p, m.ple_hist.bytes);
    return v;
}

// Cells [from, to) of every QSA layer: K and V codes, their scales, then the touched pooled indexer rows.
// The range planner follows the identity page table used by the decode and prefill KV writers.
std::vector<std::pair<void*, size_t>> GpuLayerReplay::cell_pieces(int64_t from, int64_t to) const {
    Impl& m = *p_;
    std::vector<std::pair<void*, size_t>> v;
    if (from < 0 || to <= from || to > m.max_cells || m.vc_on) return v;
    const auto layout = checkpoint_layout(from, to, m.s.page_size, m.g.n_head_kv, m.s.idx_block);
    auto add = [&](void* base, CheckpointSpan span) {
        v.emplace_back((uint8_t*) base + span.first, span.count);
    };
    for (const auto& st : m.layers) visit_checkpoint_layer(layout, st, m.kv_rows(), m.g.idx_key_dim, add);
    return v;
}

size_t GpuLayerReplay::kv_bytes(int64_t from, int64_t to) const {
    size_t n = 0;
    for (const auto& pc : cell_pieces(from, to)) n += pc.second;
    return n;
}

size_t GpuLayerReplay::state_bytes() const {
    size_t n = 0;
    for (auto& [p, b] : running_pieces()) { (void) p; n += b; }
    return n;
}

bool GpuLayerReplay::save_state(StateSnapshot& snap, std::string& err, int64_t kv_from, int64_t kv_to) {
    if (mtp_ring_active()) { err = "checkpoint: draft ring requires a fresh prompt"; return false; }
    Impl& m = *p_;
    auto pieces = running_pieces();
    size_t st_n = 0;
    for (auto& pc : pieces) st_n += pc.second;
    if (kv_to > kv_from) {
        const auto cells = cell_pieces(kv_from, kv_to);
        if (cells.empty()) { kv_from = kv_to = 0; }
        pieces.insert(pieces.end(), cells.begin(), cells.end());
    } else {
        kv_from = kv_to = 0;
    }
    size_t n = 0;
    for (auto& pc : pieces) n += pc.second;
    if (snap.host == nullptr || snap.bytes < n || snap.bytes > n + n / 2 + (64u << 20)) {   // reuse a buffer of about this size
        if (snap.host) cudaFreeHost(snap.host);
        snap.host = nullptr;
        snap.bytes = 0;
        if (!ok(cudaMallocHost(&snap.host, n), "checkpoint host memory", err)) { snap.host = nullptr; return false; }
        snap.bytes = n;
    }
    uint8_t* h = (uint8_t*) snap.host;
    for (auto& [p, b] : pieces) {
        if (!ok(cudaMemcpyAsync(h, p, b, cudaMemcpyDeviceToHost, m.cs), "checkpoint save", err)) return false;
        h += b;
    }
    snap.state = st_n;
    snap.kv_from = kv_from;
    snap.kv_to = kv_to;
    snap.kv_format = (uint8_t) m.kv_format;
    snap.ple_prev[0] = m.ple_prev[0];
    snap.ple_prev[1] = m.ple_prev[1];
    return ok(cudaStreamSynchronize(m.cs), "checkpoint save", err);
}

bool GpuLayerReplay::load_state(const StateSnapshot& snap, std::string& err) {
    if (mtp_ring_active()) { err = "checkpoint: cannot rewind a bounded draft ring"; return false; }
    Impl& m = *p_;
    if (snap.kv_format != (uint8_t) m.kv_format) {
        err = "checkpoint: the snapshot KV encoding does not match this replay";
        return false;
    }
    if (!m.cache_ready(err)) return false;
    auto pieces = running_pieces();
    size_t st_n = 0;
    for (auto& pc : pieces) st_n += pc.second;
    if (snap.kv_to > snap.kv_from) {
        const auto cells = cell_pieces(snap.kv_from, snap.kv_to);
        if (cells.empty()) {
            err = "checkpoint: the snapshot KV range does not fit this replay";
            return false;
        }
        pieces.insert(pieces.end(), cells.begin(), cells.end());
    }
    size_t n = 0;
    for (auto& pc : pieces) n += pc.second;
    if (snap.host == nullptr || snap.state != st_n || snap.bytes < n) {
        err = "checkpoint: the snapshot does not match this model's state";
        return false;
    }
    const uint8_t* h = (const uint8_t*) snap.host;
    for (auto& [p, b] : pieces) {
        if (!ok(cudaMemcpyAsync(p, h, b, cudaMemcpyHostToDevice, m.cs), "checkpoint load", err)) return false;
        h += b;
    }
    if (!ok(cudaStreamSynchronize(m.cs), "checkpoint load", err)) return false;
    m.ple_prev[0] = snap.ple_prev[0];
    m.ple_prev[1] = snap.ple_prev[1];
    m.clear_window();
    return true;
}

// phase 0: the whole token up to its router; 1: only up to the attention-side read (R, mixed and inj_attn are
// then the caller's to keep); 2: from the FFN-side read on (the caller put R, inj_attn and the mixer's bo back).
// in == nullptr: the input is the previous layer's state before its residual write (slot `pend_t` of the window):
// the attention-side read then folds that pending write in (verify.cpp:1017, 1146), as Strata's next layer does.
bool GpuLayerReplay::front(int l, const float* in, int64_t pos, float* hx, int32_t* hid, std::string& err, int phase,
                           int pend_t) {
    Impl& m = *p_;
    if (l < m.lo || l >= m.hi) { err = "replay: layer " + std::to_string(l) + " not loaded"; return false; }
    if (pos < 0 || pos >= m.max_cells) { err = "replay: position outside the capacity"; return false; }
    if (m.vc_on && pos >= m.vc_cur) { err = "replay: position in cells lent to the expert cache (QE_VAR_CONTEXT)"; return false; }
    Impl::LayerState& st = m.layers[(size_t) (l - m.lo)];
    const auto& g = m.g;
    const int64_t N = g.n_embd, HC = g.hc, C = g.ssm_conv_channels, ZV = g.ssm_value_dim, HV = g.ssm_v_heads;
    const int64_t HK = g.ssm_k_heads, NH = g.n_head, HD = g.head_dim, NKV = g.n_head_kv, IQ = g.idx_q_heads;
    const int64_t ID = g.idx_key_dim, NE = g.n_expert, K = g.n_expert_used, FF = g.n_ff;
    cudaStream_t cs = m.cs;
    const sk::GrShapes gs{g.n_embd, g.hc, g.hc_lr};
    try {
        if (phase != 2 && in != nullptr &&
            !ok(cudaMemcpyAsync(m.R.p, in, (size_t) (HC * N) * 4, cudaMemcpyHostToDevice, cs), "residual in", err))
            return false;
        const bool pd = m.t1_pd;   // (pend_t is 0)
        if (phase != 2 && in == nullptr && !pd &&
            !m.dcopy({{m.R.p, m.pend_R.as<float>() + (size_t) pend_t * (size_t) (HC * N), HC * N},
                      {m.bo.p, m.pend_bo.as<float>() + (size_t) pend_t * (size_t) N, N},
                      {m.inj_ffn.p, m.pend_inj.as<float>() + (size_t) pend_t * (size_t) HC, HC}}, "pending", err))
            return false;
        // the window's inputs (stage_inputs, verify.cpp:2247): step fields and the per-head positions
        if (m.gpart == 0) {   // (a graph's body: step_window uploaded them before the launch)
            int32_t hstep[sk::kStepCount];
            sk::qsa_step_fill(hstep, pos, m.s);
            std::vector<int32_t> hpos((size_t) (NH + NKV + IQ), (int32_t) pos);
            if (!ok(cudaMemcpyAsync(m.step.p, hstep, sizeof hstep, cudaMemcpyHostToDevice, cs), "step", err) ||
                !ok(cudaMemcpyAsync(m.pos.p, hpos.data(), hpos.size() * 4, cudaMemcpyHostToDevice, cs), "pos", err))
                return false;
            m.pos_uploaded = pos;
        }
        const int32_t* pos_q = m.pos.as<int32_t>();
        const int32_t* pos_i = pos_q + NH + NKV;

        // ---- the attention-side hyper-connection read (verify.cpp:1125-1146). The input is a complete residual,
        // so no pending write is folded in (apply = false).
        const char* pfx[2] = {"hc_attn_", "hc_ffn_"};
        const WeightRef *wn[2], *wd[2], *wu[2], *wi[2];
        for (int h = 0; h < 2; ++h) {
            wn[h] = m.need(l, (std::string(pfx[h]) + "norm.weight").c_str(), err);
            wd[h] = m.need(l, (std::string(pfx[h]) + "down.weight").c_str(), err);
            wu[h] = m.need(l, (std::string(pfx[h]) + "up.weight").c_str(), err);
            wi[h] = m.need(l, (std::string(pfx[h]) + "inject.weight").c_str(), err);
            if (!wn[h] || !wd[h] || !wu[h] || !wi[h]) return false;
        }
        float* const rres = pd ? m.pend_R.as<float>() : m.R.as<float>();
        auto gr_read = [&](int half, bool apply, float* bo_prev, float* inj_prev, float* inj_out, const GrQ8Images& images) {
            sk::FusedGrArgs a;
            a.R = rres; a.R_out = rres; a.apply = apply;
            a.bo_prev = bo_prev; a.inj_prev = inj_prev;
            a.w_norm = (const float*) wn[half]->data; a.w_down = (const uint16_t*) wd[half]->data;
            a.w_up = (const uint16_t*) wu[half]->data; a.w_inject = (const uint16_t*) wi[half]->data;
            a.q8_down = (const uint8_t*) wd[half]->hc_q8; a.q8_up = (const uint8_t*) wu[half]->hc_q8;
            a.q8_inject = (const uint8_t*) wi[half]->hc_q8;
            a.eps = EPS; a.lo = m.lo_ws.as<float>(); a.rs = m.rs_ws.as<float>();
            a.inject_out = inj_out; a.mixed = m.mixed.as<float>();
            if (st.gr8) return gr_q8_read(&a, 1, m.xn.as<float>(), m.gr8_cnt.as<uint32_t>(), images, cs);
            if (m.gr_fast && gr_read_fast(a, m.xn.as<float>(), cs)) return false;   // (no q8_1 image written)
            return sk::fused_gr_read_multi(&a, 1, m.xn.as<float>(), cs);
        };
        GrQ8Images to_mixer, to_ffn;
        if (phase == 0 && m.mixer_images(l, 1, err) > 0) to_mixer.native = m.xq.p;
        const bool input_q8_ready = phase != 2 && gr_read(0, in == nullptr && m.fold_pending, pd ? m.pend_bo.as<float>() : m.bo.as<float>(),
                                                               pd ? m.pend_inj.as<float>() : m.inj_ffn.as<float>(), m.inj_attn.as<float>(), to_mixer);
        if (phase != 2 && !m.capture_draft_tap(m.draft_taps, Impl::kMaxWindow, l, pend_t, 1, m.mixed.as<float>(), err)) return false;
        if (phase == 1) return true;
        const float* xm = m.mixed.as<float>();
        // one column: native_mmvq (native_mmvq_il serves 2-4 columns only; verify.cpp:1160-1170) on the input's q8_1
        // image m.xq; BF16 rows take the input xf itself
        auto mm = [&](const WeightRef* w, const float* xf, float* dst, int n_in, int n_out) {
            if (w->native_data) sk::native_mmvq(w->native_type, w->native_data, m.xq.p, dst, n_in, n_out, 1, cs);
            else sk::bf16_gemv_fp32_mmvf(xf, (const uint16_t*) w->data, dst, n_in, n_out, cs);
        };
        // several of them on the same activation: one launch when all are Q8_0 (bitwise equal to separate calls,
        // fewer dependent launches per token); QE_Q8_GROUP=0 or any other type: separate calls, but
        // BF16 matrices two a launch
        struct MmJob { const WeightRef* w; float* dst; int n_out; };
        auto mm_group = [&](std::initializer_list<MmJob> jobs, const float* xf, int n_in) {
            static const bool group = sk::native_q8_0_group_enabled() && !sk::native_q8_0_packed_enabled();
            bool q8 = group && (int) jobs.size() <= sk::kQ8GroupMax;
            for (const MmJob& j : jobs) q8 = q8 && j.w->native_type == 8;   // GGML_TYPE_Q8_0
            if (q8) {
                sk::NativeQ8Mat mats[sk::kQ8GroupMax];
                int n = 0;
                for (const MmJob& j : jobs) mats[n++] = {j.w->native_data, j.dst, j.n_out};
                if (sk::native_q8_0_mmvq_group(mats, n, m.xq.p, n_in, cs)) return;
            }
            const MmJob* one = nullptr;
            for (const MmJob& j : jobs) {
                if (j.w->native_data) mm(j.w, xf, j.dst, n_in, j.n_out);
                else if (one == nullptr) one = &j;
                else {
                    sk::bf16_gemv_fp32_mmvf2(xf, (const uint16_t*) one->w->data, one->dst, one->n_out, (const uint16_t*) j.w->data, j.dst,
                                             j.n_out, n_in, cs);
                    one = nullptr;
                }
            }
            if (one != nullptr) mm(one->w, xf, one->dst, n_in, one->n_out);
        };

        if (phase == 0) {
        if (st.kind == LayerKind::Gdn) {
            // ======================= GDN (verify.cpp:1172-1263), a one-token window that commits itself
            const WeightRef *wqkv = m.need(l, "attn_qkv.weight", err), *wg = m.need(l, "attn_gate.weight", err),
                            *wout = m.need(l, "ssm_out.weight", err), *wa = m.need(l, "ssm_alpha.weight", err),
                            *wb = m.need(l, "ssm_beta.weight", err), *wc = m.need(l, "ssm_conv1d.weight", err),
                            *wnm = m.need(l, "ssm_norm.weight", err), *wdt = m.need(l, "ssm_dt.bias", err),
                            *wsa = m.need(l, "ssm_a", err);
            if (!wqkv || !wg || !wout || !wa || !wb || !wc || !wnm || !wdt || !wsa) return false;
            if (!Impl::served(wqkv) || !Impl::served(wg) || !Impl::served(wout)) { err = "replay: GDN projection neither native nor BF16"; return false; }
            float* state = st.gdn.as<float>();
            float* conv = state + g.ssm_state_size * HV * g.ssm_state_size;
            if (!input_q8_ready && (wqkv->native_data || wg->native_data)) sk::native_quantize_q8_1(xm, m.xq.p, (int) N, 1, cs);
            mm_group({{wqkv, m.qkv.as<float>(), (int) C}, {wg, m.z.as<float>(), (int) ZV}}, xm, (int) N);
            // conv and a/b in one launch (the vendored gdn_conv_ab_multi: the same two bodies; Zeus review 10, item 5);
            // QE_GDN_CONVAB=0: the two launches
            const bool convab = m.settings.gdn_convab;   // QE_GDN_CONVAB
            if (convab) {
                sk::gdn_conv_ab_multi(conv, m.qkv.as<float>(), (const float*) wc->data, m.hb.as<float>(), (int) C, (int) (2 * HK),
                                      EPS, 1, 0, /*commit=*/true, xm, (const uint16_t*) wa->data, (const uint16_t*) wb->data,
                                      (const float*) wdt->data, (const float*) wsa->data, m.gate.as<float>(), m.beta.as<float>(),
                                      (int) N, (int) HV, cs);
            } else {
            sk::gdn_conv_l2_multi(conv, m.qkv.as<float>(), (const float*) wc->data, m.hb.as<float>(), (int) C,
                                  (int) (2 * HK), EPS, 1, cs, 0, /*commit=*/true);
            sk::gdn_ab_multi(xm, (const uint16_t*) wa->data, (const uint16_t*) wb->data, (const float*) wdt->data,
                             (const float*) wsa->data, m.gate.as<float>(), m.beta.as<float>(), (int) N, (int) HV, 1, cs);
            }
            // the step writes its output's q8_1 image itself (the separate quantizer's arithmetic, bit for bit), one
            // launch fewer per GDN layer (Ares review 61, item 4); QE_GDN_QFUSE=0: the separate quantize launch
            const bool out_q8 = wout->native_data != nullptr, qfuse = out_q8 && m.settings.gdn_qfuse;   // QE_GDN_QFUSE
            sk::gdn_step_norm_multi(state, m.hb.as<float>(), (int) C, m.gate.as<float>(), m.beta.as<float>(),
                                    m.z.as<float>(), (const float*) wnm->data, EPS, m.y.as<float>(), (int) HK, (int) HV,
                                    1, m.one.as<int32_t>(), cs, 0, qfuse ? m.xq.p : nullptr);
            if (out_q8 && !qfuse) sk::native_quantize_q8_1(m.y.as<float>(), m.xq.p, (int) ZV, 1, cs);
            mm(wout, m.y.as<float>(), m.bo.as<float>(), (int) ZV, (int) N);
        } else {
            // ======================= QSA (verify.cpp:1264-1491), one token, int8 K/V, no rotation
            const WeightRef *wik = m.need(l, "indexer.k_proj.weight", err), *wq = m.need(l, "attn_q.weight", err),
                            *wk = m.need(l, "attn_k.weight", err), *wv = m.need(l, "attn_v.weight", err),
                            *wo = m.need(l, "attn_output.weight", err), *wiq = m.need(l, "indexer.q_proj.weight", err),
                            *wqn = m.need(l, "attn_q_norm.weight", err), *wkn = m.need(l, "attn_k_norm.weight", err),
                            *wiqn = m.need(l, "indexer.q_norm.weight", err), *wikn = m.need(l, "indexer.k_norm.weight", err);
            if (!wik || !wq || !wk || !wv || !wo || !wiq || !wqn || !wkn || !wiqn || !wikn) return false;
            const int n_rot = (int) g.n_rot;
            const bool fuse_nr = sk::native_norm_rope_usable((int) HD, n_rot);
            auto norm_rope = [&](float* data, const WeightRef* nw, int rows, int cols, const int32_t* p) {
                if (fuse_nr && sk::native_norm_rope_usable(cols, n_rot)) {
                    sk::native_qsa_rms_norm_rope(data, cols, (const float*) nw->data, data, rows, cols, n_rot, EPS,
                                                 sk::rope_scaling(), p, cs);
                    return;
                }
                sk::native_qsa_rms_norm_weighted(data, (const float*) nw->data, data, cols, rows, EPS, cs);
                sk::native_rope_apply(data, data, rows, cols, n_rot, sk::rope_scaling(), p, cs);
            };
            if (!Impl::served(wk) || !Impl::served(wv)) { err = "replay: QSA key/value projection neither native nor BF16"; return false; }
            if (!Impl::served(wq) || !Impl::served(wo)) { err = "replay: QSA projection neither native nor BF16"; return false; }
            if (!input_q8_ready && (wk->native_data || wv->native_data || wq->native_data)) sk::native_quantize_q8_1(xm, m.xq.p, (int) N, 1, cs);
            // the indexer's k and q projections read the same input: one launch (bitwise the two); QE_IDX_PAIR=0: two launches
            const bool idx_pair = m.settings.idx_pair;   // QE_IDX_PAIR
            if (idx_pair)
                sk::bf16_gemv_fp32_mmvf2(xm, (const uint16_t*) wik->data, m.idx_raw.as<float>(), ID, (const uint16_t*) wiq->data,
                                         m.qidx.as<float>(), IQ * ID, N, cs);
            else
                sk::bf16_gemv_fp32_mmvf(xm, (const uint16_t*) wik->data, m.idx_raw.as<float>(), N, ID, cs);
            mm_group({{wk, m.kcur.as<float>(), (int) (NKV * HD)}, {wv, m.vcur.as<float>(), (int) (NKV * HD)},
                      {wq, m.qfull.as<float>(), (int) (NH * 2 * HD)}}, xm, (int) N);
            norm_rope(m.kcur.as<float>(), wkn, (int) NKV, (int) HD, pos_q);
            m.append_kv_steps(st, m.step.as<int32_t>(), m.kcur.as<float>(), m.vcur.as<float>(), 1);
            const sk::QsaIndexerBuffers ib{st.idx_tail.as<float>(), st.idx_dead.as<float>(), st.idx_pooled.as<float>(),
                                           st.idx_block_pos.as<int32_t>()};
            sk::native_qsa_indexer_append_steps(m.idx_raw.as<float>(), m.step.as<int32_t>() + sk::kStepPos,
                                                sk::kStepCount, 1, 0, (const float*) wikn->data, EPS, ib, m.s,
                                                m.max_cells, sk::rope_scaling(), cs);
            if (fuse_nr) {
                sk::native_qsa_rms_norm_rope(m.qfull.as<float>(), (int) (2 * HD), (const float*) wqn->data,
                                             m.qcur.as<float>(), (int) NH, (int) HD, n_rot, EPS, sk::rope_scaling(),
                                             pos_q, cs);
            } else {
                sk::copy_rows_strided(m.qcur.as<float>(), m.qfull.as<float>(), NH, HD, 2 * HD, cs);
                norm_rope(m.qcur.as<float>(), wqn, (int) NH, (int) HD, pos_q);
            }
            if (!idx_pair) sk::bf16_gemv_fp32_mmvf(xm, (const uint16_t*) wiq->data, m.qidx.as<float>(), N, IQ * ID, cs);
            norm_rope(m.qidx.as<float>(), wiqn, (int) IQ, (int) ID, pos_i);
            sk::qsa_block_scores(st.idx_pooled.as<float>(), st.idx_dead.as<float>(), m.qidx.as<float>(),
                                 m.step.as<int32_t>(), 1, m.max_blocks, m.s, m.scores.as<float>(), cs);
            sk::qsa_block_topk(m.scores.as<float>(), m.step.as<int32_t>(), 1, m.max_blocks, m.cap, m.s,
                               m.sel.as<int32_t>(), cs);
            // (qsa_kv_resolve: KV streaming only; every cell is resident here)
            const auto pools = m.attn_pools(st);
            if (m.packed_keys()) sk::fwht256_inplace_cuda(m.qcur.as<float>(), NH, cs);
            attn_decode_batch(m.qcur.as<float>(), pools, m.sel.as<int32_t>(), m.step.as<int32_t>(), m.cap,
                              m.s, m.attn_scratch.as<float>(), m.attn.as<float>(), 1, cs);
            if (m.packed_kv()) sk::fwht256_inplace_cuda(m.attn.as<float>(), NH, cs);
            // gate and its q8_1 image in one launch (bitwise the two; Zeus review 10, item 5); QE_QSA_QFUSE=0: two launches
            const bool qsa_qfuse = m.settings.qsa_qfuse;   // QE_QSA_QFUSE
            if (!wo->native_data) {   // BF16 rows: no q8_1 image
                sk::native_qsa_gate_apply(m.attn.as<float>(), m.qfull.as<float>(), m.attn32.as<float>(), (int) NH, (int) HD, cs);
            } else if (qsa_qfuse) {
                sk::native_qsa_gate_quantize_q8_1(m.attn.as<float>(), m.qfull.as<float>(), m.attn32.as<float>(), m.xq.p, (int) NH, (int) HD, cs);
            } else {
            sk::native_qsa_gate_apply(m.attn.as<float>(), m.qfull.as<float>(), m.attn32.as<float>(), (int) NH, (int) HD, cs);
            sk::native_quantize_q8_1(m.attn32.as<float>(), m.xq.p, (int) (NH * HD), 1, cs);
            }
            mm(wo, m.attn32.as<float>(), m.bo.as<float>(), (int) (NH * HD), (int) N);
        }

        }   // phase 0: the mixer
        // ---- the FFN-side read folds the mixer's write into R (verify.cpp:1497)
        if (m.gpart == 1 && Impl::ffn_images(st, 1)) {   // (step_window's one-token step: the shared expert and queue_hits rely on it)
            to_ffn.native = m.sh_q8.p;
            if (!st.float16) to_ffn.grouped = m.nat_xq.p;
        }
        gr_read(1, true, m.bo.as<float>(), m.inj_attn.as<float>(), pd ? m.pend_inj.as<float>() : m.inj_ffn.as<float>(), to_ffn);
        // ---- router (verify.cpp:1522-1531, the multi-row kernels with one row)
        const WeightRef* w_router = m.need(l, "ffn_gate_inp.weight", err);
        if (!w_router) return false;
        if (m.gpart == 1 && m.gate_with_router(1)) {   // (a graph's one-token step: shared_expert and back rely on it)
            const WeightRef* w_gate = m.need(l, "ffn_gate_inp_shexp.weight", err);
            if (!w_gate) return false;
            const Bf16Rows gate{(const uint16_t*) w_gate->data, m.sh_g.as<float>(), 1, 1};
            bf16_rows(1, xm, N, N, {(const uint16_t*) w_router->data, m.logits.as<float>(), NE, NE}, &gate, cs);
        } else
            sk::bf16_gemv_fp32_mmvf_multi(xm, N, (const uint16_t*) w_router->data, m.logits.as<float>(), NE, N, NE, 1, cs);
        // a resident fast layer: the top-k and the device's expert plan in one launch (queue_hits then skips its plan)
        // (a trellis layer's fast path plans on its own, in queue_trellis_fast: the top-k alone here)
        m.route(l, 1, m.t1_fast && !m.layers[(size_t) (l - m.lo)].trellis, m.logits.as<float>(), m.ids.as<int32_t>(), m.w.as<float>(),
                m.layers[(size_t) (l - m.lo)].tab.as<unsigned long long>(), xm, pend_t);
        // the router's choice and the MoE input, for the host's expert plan. Read back before the
        // shared expert is queued, so the device computes it while the host plans and the CPU's experts start
        if (m.ahead_now && !m.plan_done) {
            err = "the router cannot tell the host";
            return false;
        }
        if (m.ahead_now || m.t1_fast) {
            // (no read-back: the router's launch has told the host, or the device plans every expert of this layer)
        } else if (m.kernel_nodes && hx == m.pin_x && hid == m.pin_id)
            readback_mapped(m.pin_x_d, xm, (int) N, m.pin_id_d, m.ids.as<int32_t>(), (int) K, cs);
        else if (!ok(cudaMemcpyAsync(hx, xm, (size_t) N * 4, cudaMemcpyDeviceToHost, cs), "x down", err) ||
                 !ok(cudaMemcpyAsync(hid, m.ids.p, (size_t) K * 4, cudaMemcpyDeviceToHost, cs), "ids down", err))
            return false;
        if (m.gpart == 1) return true;   // a graph's body ends here; step_window waits and queues the shared expert
        if (!ok(cudaStreamSynchronize(cs), "router sync", err)) return false;
        for (int64_t k = 0; k < K; ++k)
            if (hid[k] < 0 || hid[k] >= NE) { err = "replay: router id out of range"; return false; }
        if (!shared_expert(l, err)) return false;
    } catch (const std::exception& e) {
        err = "replay layer " + std::to_string(l) + ": " + e.what();
        return false;
    }
    return true;
}

// The shared expert of the token in m.mixed (verify.cpp:1611-1636), into m.shared. x_q8: m.sh_q8 holds its q8_1 image.
// gate_done: m.sh_g holds its gate from the router's launch, and the combine applies it.
bool GpuLayerReplay::shared_expert(int l, std::string& err, bool x_q8, bool gate_done) {
    Impl& m = *p_;
    const int64_t N = m.g.n_embd, FF = m.g.n_ff;
    cudaStream_t cs = m.cs;
    const float* xm = m.mixed.as<float>();
    try {
        const WeightRef *wgi = m.need(l, "ffn_gate_inp_shexp.weight", err), *wsg = m.need(l, "ffn_gate_shexp.weight", err),
                        *wsu = m.need(l, "ffn_up_shexp.weight", err), *wsd = m.need(l, "ffn_down_shexp.weight", err);
        if (!wgi || !wsg || !wsu || !wsd) return false;
        const sk::NativeSharedWeights nsw = Impl::shared_weights(wsg, wsu, wsd, m.sh_q8.p);
        // gate and up in one Q8_0 group launch (bitwise the two calls); opt-in QE_SH_PAIR1=1 (measured neutral)
        const bool sh_pair1 = m.settings.sh_pair1;   // QE_SH_PAIR1
        sk::shared_expert_multi(1, xm, nullptr, nsw, (const uint16_t*) wgi->data, m.sh_gate.as<float>(),
                                m.sh_up.as<float>(), m.sh_g.as<float>(), m.shared.as<float>(), N, FF, cs,
                                x_q8 && m.layers[(size_t) (l - m.lo)].sh_q8_in ? m.sh_q8.p : nullptr,
                                (sh_pair1 ? 2 : 0) | (gate_done ? 1 : 0));
    } catch (const std::exception& e) {
        err = "replay layer " + std::to_string(l) + ": " + e.what();
        return false;
    }
    return true;
}

// The QSA mixer for a window of n >= 2 tokens in Strata's batched form (verify.cpp:1304-1490 with qb = true): the
// projections, norms, RoPE, K/V and indexer appends, selection, attention, gate and output projection each run once
// over the window's rows. Reads m.sv_mixed [n][n_embd], writes m.bo_w [n][n_embd].
// input_q8: what the read before it left in m.xq_w and m.xil_w (0 nothing, 1 the q8_1 image, 2 and its interleaved copy).
bool GpuLayerReplay::attn_window(int l, int n, int64_t pos0, std::string& err, int input_q8) {
    Impl& m = *p_;
    Impl::LayerState& st = m.layers[(size_t) (l - m.lo)];
    const auto& g = m.g;
    const int64_t N = g.n_embd, NH = g.n_head, HD = g.head_dim, NKV = g.n_head_kv, IQ = g.idx_q_heads, ID = g.idx_key_dim;
    cudaStream_t cs = m.cs;
    try {
        const WeightRef *wik = m.need(l, "indexer.k_proj.weight", err), *wq = m.need(l, "attn_q.weight", err),
                        *wk = m.need(l, "attn_k.weight", err), *wv = m.need(l, "attn_v.weight", err),
                        *wo = m.need(l, "attn_output.weight", err), *wiq = m.need(l, "indexer.q_proj.weight", err),
                        *wqn = m.need(l, "attn_q_norm.weight", err), *wkn = m.need(l, "attn_k_norm.weight", err),
                        *wiqn = m.need(l, "indexer.q_norm.weight", err), *wikn = m.need(l, "indexer.k_norm.weight", err);
        if (!wik || !wq || !wk || !wv || !wo || !wiq || !wqn || !wkn || !wiqn || !wikn) return false;
        if (!Impl::served(wk) || !Impl::served(wv)) throw std::runtime_error("QSA key/value projection neither native nor BF16");
        if (!Impl::served(wq) || !Impl::served(wo)) throw std::runtime_error("QSA projection neither native nor BF16");
        if (!window_tables(pos0, n, err)) return false;
        const int32_t* step = m.step_w.as<int32_t>();
        const float* xm = m.sv_mixed.as<float>();
        const int n_rot = (int) g.n_rot;
        const bool fuse_nr = sk::native_norm_rope_usable((int) HD, n_rot);
        auto norm_rope = [&](float* data, const WeightRef* nw, int rows, int cols, const int32_t* p) {
            if (fuse_nr && sk::native_norm_rope_usable(cols, n_rot)) {
                sk::native_qsa_rms_norm_rope(data, cols, (const float*) nw->data, data, rows, cols, n_rot, EPS,
                                             sk::rope_scaling(), p, cs);
                return;
            }
            sk::native_qsa_rms_norm_weighted(data, (const float*) nw->data, data, cols, rows, EPS, cs);
            sk::native_rope_apply(data, data, rows, cols, n_rot, sk::rope_scaling(), p, cs);
        };
        bool il_ready = input_q8 == 2;   // verify.cpp:1159-1170: 2-4 columns of some types take the interleaved kernels
        auto mm = [&](const WeightRef* w, const float* xf, float* dst, int n_in, int n_out) {
            if (!w->native_data) {   // BF16 rows read the float input
                sk::bf16_gemv_fp32_mmvf_multi(xf, n_in, (const uint16_t*) w->data, dst, n_out, n_in, n_out, n, cs);
            } else if (sk::native_mmvq_il_supported(w->native_type, n, n_out)) {
                if (!il_ready && n >= 2) {
                    sk::native_q8_1_interleave(m.xq_w.p, m.xil_w.p, n_in, n, cs);
                    il_ready = true;
                }
                sk::native_mmvq_il(w->native_type, w->native_data, m.xq_w.p, m.xil_w.p, dst, n_in, n_out, n, cs);
            } else {
                sk::native_mmvq(w->native_type, w->native_data, m.xq_w.p, dst, n_in, n_out, n, cs);
            }
        };
        if (input_q8 == 0 && (wk->native_data || wv->native_data || wq->native_data)) sk::native_quantize_q8_1(xm, m.xq_w.p, (int) N, n, cs);
        const bool idx_pair = bf16_rows_apply(N, n);   // the indexer's keys and queries read the same input: one launch
        if (idx_pair) {
            const Bf16Rows queries{(const uint16_t*) wiq->data, m.qidx_w.as<float>(), IQ * ID, IQ * ID};
            bf16_rows(n, xm, N, N, {(const uint16_t*) wik->data, m.idx_raw_w.as<float>(), ID, ID}, &queries, cs);
        } else
            sk::bf16_gemv_fp32_mmvf_multi(xm, N, (const uint16_t*) wik->data, m.idx_raw_w.as<float>(), ID, N, ID, n, cs);
        mm(wk, xm, m.kcur_w.as<float>(), (int) N, (int) (NKV * HD));
        mm(wv, xm, m.vcur_w.as<float>(), (int) N, (int) (NKV * HD));
        norm_rope(m.kcur_w.as<float>(), wkn, (int) (n * NKV), (int) HD, m.posk_w.as<int32_t>());
        m.append_kv_steps(st, step, m.kcur_w.as<float>(), m.vcur_w.as<float>(), n);
        const sk::QsaIndexerBuffers ib{st.idx_tail.as<float>(), st.idx_dead.as<float>(), st.idx_pooled.as<float>(),
                                       st.idx_block_pos.as<int32_t>()};
        // for commit(): the tail before this window's appends, and the window's raw keys (verify.cpp:1343)
        if (!ok(cudaMemcpyAsync(st.tail_snap.p, st.idx_tail.p, (size_t) ((m.s.idx_block - 1) * ID) * 4, cudaMemcpyDeviceToDevice, cs), "tail snapshot", err) ||
            !ok(cudaMemcpyAsync(st.idx_keep.p, m.idx_raw_w.p, (size_t) (n * ID) * 4, cudaMemcpyDeviceToDevice, cs), "keys kept", err))
            return false;
        sk::native_qsa_indexer_append_steps(m.idx_raw_w.as<float>(), step + sk::kStepPos, sk::kStepCount, n, 0,
                                            (const float*) wikn->data, EPS, ib, m.s, m.max_cells, sk::rope_scaling(), cs);
        mm(wq, xm, m.qfull_w.as<float>(), (int) N, (int) (NH * 2 * HD));
        if (fuse_nr) {
            sk::native_qsa_rms_norm_rope(m.qfull_w.as<float>(), (int) (2 * HD), (const float*) wqn->data,
                                         m.qcur_w.as<float>(), (int) (n * NH), (int) HD, n_rot, EPS, sk::rope_scaling(),
                                         m.posq_w.as<int32_t>(), cs);
        } else {
            sk::copy_rows_strided(m.qcur_w.as<float>(), m.qfull_w.as<float>(), (int64_t) n * NH, HD, 2 * HD, cs);
            norm_rope(m.qcur_w.as<float>(), wqn, (int) (n * NH), (int) HD, m.posq_w.as<int32_t>());
        }
        if (!idx_pair) sk::bf16_gemv_fp32_mmvf_multi(xm, N, (const uint16_t*) wiq->data, m.qidx_w.as<float>(), IQ * ID, N, IQ * ID, n, cs);
        norm_rope(m.qidx_w.as<float>(), wiqn, (int) (n * IQ), (int) ID, m.posi_w.as<int32_t>());
        sk::qsa_block_scores(st.idx_pooled.as<float>(), st.idx_dead.as<float>(), m.qidx_w.as<float>(), step, n,
                             m.max_blocks, m.s, m.scores_w.as<float>(), cs);
        sk::qsa_block_topk(m.scores_w.as<float>(), step, n, m.max_blocks, m.cap, m.s, m.sel_w.as<int32_t>(), cs);
        const auto pools = m.attn_pools(st);
        if (m.packed_keys()) sk::fwht256_inplace_cuda(m.qcur_w.as<float>(), n * NH, cs);
        attn_decode_batch(m.qcur_w.as<float>(), pools, m.sel_w.as<int32_t>(), step, m.cap, m.s,
                          m.attn_scratch_w.as<float>(), m.attn_w.as<float>(), n, cs);
        if (m.packed_kv()) sk::fwht256_inplace_cuda(m.attn_w.as<float>(), n * NH, cs);
        const bool qsa_qfuse_w = m.settings.qsa_qfuse;   // QE_QSA_QFUSE
        if (!wo->native_data) {   // BF16 rows: no q8_1 image
            sk::native_qsa_gate_apply(m.attn_w.as<float>(), m.qfull_w.as<float>(), m.attn32_w.as<float>(), (int) (n * NH), (int) HD, cs);
        } else if (qsa_qfuse_w) {
            sk::native_qsa_gate_quantize_q8_1(m.attn_w.as<float>(), m.qfull_w.as<float>(), m.attn32_w.as<float>(), m.xq_w.p,
                                              (int) (n * NH), (int) HD, cs);
        } else {
        sk::native_qsa_gate_apply(m.attn_w.as<float>(), m.qfull_w.as<float>(), m.attn32_w.as<float>(), (int) (n * NH),
                                  (int) HD, cs);
        sk::native_quantize_q8_1(m.attn32_w.as<float>(), m.xq_w.p, (int) (NH * HD), n, cs);
        }
        il_ready = false;
        mm(wo, m.attn32_w.as<float>(), m.bo_w.as<float>(), (int) (NH * HD), (int) N);
    } catch (const std::exception& e) {
        err = "replay layer " + std::to_string(l) + " attention window: " + e.what();
        return false;
    }
    return true;
}

// The step fields and per-head positions of a window's rows (stage_inputs, verify.cpp:2247), on the device. They
// depend on the window only, so they are uploaded once per window; every layer's attention reads them. With `block` they
// are written there (always: the caller copies the whole block).
bool GpuLayerReplay::window_tables(int64_t pos0, int n, std::string& err, uint8_t* block) {
    Impl& m = *p_;
    if (block == nullptr && m.wtab_pos0 == pos0 && m.wtab_n == n) return true;
    const int64_t NH = m.g.n_head, NKV = m.g.n_head_kv, IQ = m.g.idx_q_heads;
    cudaStream_t cs = m.cs;
    std::vector<int32_t> hstep((size_t) n * sk::kStepCount), hq((size_t) (n * NH)), hk((size_t) (n * NKV)), hi((size_t) (n * IQ));
    for (int t = 0; t < n; ++t) {
        sk::qsa_step_fill(hstep.data() + (size_t) t * sk::kStepCount, pos0 + t, m.s);
        for (int64_t h = 0; h < NH; ++h) hq[(size_t) (t * NH + h)] = (int32_t) (pos0 + t);
        for (int64_t h = 0; h < NKV; ++h) hk[(size_t) (t * NKV + h)] = (int32_t) (pos0 + t);
        for (int64_t h = 0; h < IQ; ++h) hi[(size_t) (t * IQ + h)] = (int32_t) (pos0 + t);
    }
    if (block != nullptr) {
        const auto put = [&](const Dev& to, const std::vector<int32_t>& v) {
            std::memcpy(block + (to.as<uint8_t>() - m.win_in.as<uint8_t>()), v.data(), v.size() * 4);
        };
        put(m.step_w, hstep);
        put(m.posq_w, hq);
        put(m.posk_w, hk);
        put(m.posi_w, hi);
    } else if (!ok(cudaMemcpyAsync(m.step_w.p, hstep.data(), hstep.size() * 4, cudaMemcpyHostToDevice, cs), "steps", err) ||
        !ok(cudaMemcpyAsync(m.posq_w.p, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice, cs), "pos", err) ||
        !ok(cudaMemcpyAsync(m.posk_w.p, hk.data(), hk.size() * 4, cudaMemcpyHostToDevice, cs), "pos", err) ||
        !ok(cudaMemcpyAsync(m.posi_w.p, hi.data(), hi.size() * 4, cudaMemcpyHostToDevice, cs), "pos", err))
        return false;
    m.wtab_pos0 = pos0;
    m.wtab_n = n;
    return true;
}

// The GDN mixer for a window of n >= 2 tokens in Strata's form (verify.cpp:1172-1263): the projections, the conv and
// the recurrence run once over the window's rows FROM THE UNTOUCHED STATE; nothing is advanced. commit() advances the
// conv history and the state by the rows that are kept. Reads m.sv_mixed [n][n_embd], writes m.bo_w [n][n_embd].
// input_q8: as attn_window's.
bool GpuLayerReplay::gdn_window(int l, int n, std::string& err, int input_q8) {
    Impl& m = *p_;
    Impl::LayerState& st = m.layers[(size_t) (l - m.lo)];
    const auto& g = m.g;
    const int64_t N = g.n_embd, C = g.ssm_conv_channels, ZV = g.ssm_value_dim, HV = g.ssm_v_heads, HK = g.ssm_k_heads;
    cudaStream_t cs = m.cs;
    try {
        const WeightRef *wqkv = m.need(l, "attn_qkv.weight", err), *wg = m.need(l, "attn_gate.weight", err),
                        *wout = m.need(l, "ssm_out.weight", err), *wa = m.need(l, "ssm_alpha.weight", err),
                        *wb = m.need(l, "ssm_beta.weight", err), *wc = m.need(l, "ssm_conv1d.weight", err),
                        *wnm = m.need(l, "ssm_norm.weight", err), *wdt = m.need(l, "ssm_dt.bias", err),
                        *wsa = m.need(l, "ssm_a", err);
        if (!wqkv || !wg || !wout || !wa || !wb || !wc || !wnm || !wdt || !wsa) return false;
        if (!Impl::served(wqkv) || !Impl::served(wg) || !Impl::served(wout)) { err = "replay: GDN projection neither native nor BF16"; return false; }
        float* state = st.gdn.as<float>();
        const float* conv = state + g.ssm_state_size * HV * g.ssm_state_size;
        const float* xm = m.sv_mixed.as<float>();
        bool il_ready = input_q8 == 2;   // verify.cpp:1159-1170, as in attn_window
        auto mm = [&](const WeightRef* w, const float* xf, float* dst, int n_in, int n_out) {
            if (!w->native_data) {   // BF16 rows read the float input
                sk::bf16_gemv_fp32_mmvf_multi(xf, n_in, (const uint16_t*) w->data, dst, n_out, n_in, n_out, n, cs);
            } else if (sk::native_mmvq_il_supported(w->native_type, n, n_out)) {
                if (!il_ready && n >= 2) {
                    sk::native_q8_1_interleave(m.xq_w.p, m.xil_w.p, n_in, n, cs);
                    il_ready = true;
                }
                sk::native_mmvq_il(w->native_type, w->native_data, m.xq_w.p, m.xil_w.p, dst, n_in, n_out, n, cs);
            } else {
                sk::native_mmvq(w->native_type, w->native_data, m.xq_w.p, dst, n_in, n_out, n, cs);
            }
        };
        if (input_q8 == 0 && (wqkv->native_data || wg->native_data)) sk::native_quantize_q8_1(xm, m.xq_w.p, (int) N, n, cs);
        mm(wqkv, xm, st.g_qkv.as<float>(), (int) N, (int) C);
        const bool convab_w = m.settings.gdn_convab;   // QE_GDN_CONVAB
        if (convab_w) {
            sk::gdn_conv_ab_multi(conv, st.g_qkv.as<float>(), (const float*) wc->data, st.g_hb.as<float>(), (int) C, (int) (2 * HK),
                                  EPS, n, 0, /*commit=*/false, xm, (const uint16_t*) wa->data, (const uint16_t*) wb->data,
                                  (const float*) wdt->data, (const float*) wsa->data, st.g_gate.as<float>(), st.g_beta.as<float>(),
                                  (int) N, (int) HV, cs);
        } else {
        sk::gdn_conv_l2_multi(conv, st.g_qkv.as<float>(), (const float*) wc->data, st.g_hb.as<float>(), (int) C,
                              (int) (2 * HK), EPS, n, cs, 0, /*commit=*/false);
        sk::gdn_ab_multi(xm, (const uint16_t*) wa->data, (const uint16_t*) wb->data, (const float*) wdt->data,
                         (const float*) wsa->data, st.g_gate.as<float>(), st.g_beta.as<float>(), (int) N, (int) HV, n, cs);
        }
        mm(wg, xm, m.gz_w.as<float>(), (int) N, (int) ZV);
        sk::gdn_step_norm_multi(state, st.g_hb.as<float>(), (int) C, st.g_gate.as<float>(), st.g_beta.as<float>(),
                                m.gz_w.as<float>(), (const float*) wnm->data, EPS, m.gy_w.as<float>(), (int) HK, (int) HV,
                                n, nullptr, cs, 0, nullptr);
        if (wout->native_data) sk::native_quantize_q8_1(m.gy_w.as<float>(), m.xq_w.p, (int) ZV, n, cs);
        il_ready = false;
        mm(wout, m.gy_w.as<float>(), m.bo_w.as<float>(), (int) ZV, (int) N);
    } catch (const std::exception& e) {
        err = "replay layer " + std::to_string(l) + " GDN window: " + e.what();
        return false;
    }
    return true;
}

// Closes the open window keeping its first n_keep rows (Strata's Verifier::commit and its commit graph,
// verify.cpp:2118-2246 and 2763): every GDN layer's conv history and state advance by n_keep rows; every QSA layer's
// indexer tail goes back to what it was before the window and the kept rows' keys are appended again; the PLE history
// becomes the one after row n_keep - 1. K/V cells past the kept rows are overwritten when their positions are read
// again. A one-token window advanced the state itself: nothing to do.
bool GpuLayerReplay::commit(int n_keep, std::string& err) {
    Impl& m = *p_;
    if (!m.win_open) return true;
    m.win_open = false;
    const int T = m.win_T;
    const bool dev_counts = n_keep == 0 && m.tail_pending;   // fused_tail: accept_window wrote the counts on the device
    if (!dev_counts && (n_keep < 1 || n_keep > T)) { err = "replay: commit count out of range"; return false; }
#if defined(QE_MODEL_QWEN4_35B)
    if (dev_counts && m.dflash2) { err = "replay: device-side acceptance is MTP only"; return false; }
    if (m.dflash2 && !m.extend_draft(m.draft_taps, Impl::kMaxWindow, n_keep, m.win_pos0, "window", err)) return false;
#endif
    if (T < 2) return true;
    const auto& g = m.g;
    const int64_t C = g.ssm_conv_channels, HV = g.ssm_v_heads, HK = g.ssm_k_heads, ID = g.idx_key_dim;
    const int MT = Impl::kMaxWindow;
    cudaStream_t cs = m.cs;
    int32_t hc[2 + Impl::kMaxWindow];
    hc[0] = n_keep;
    hc[1] = n_keep - 1;
    for (int t = 0; t < MT; ++t) hc[2 + t] = t < n_keep ? (int32_t) (m.win_pos0 + t) : -1;
    if (!dev_counts && !ok(cudaMemcpyAsync(m.commit_buf.p, hc, sizeof hc, cudaMemcpyHostToDevice, cs), "commit counts", err)) return false;
    const int32_t* cb = m.commit_buf.as<int32_t>();
    const bool skip_qsa = !dev_counts && n_keep == T && m.commit_full_skip_on();
    if (skip_qsa) ++m.n_commit_full;
    const bool okc = m.graph_run(skip_qsa ? m.commit_full_g : m.commit_g, 0, [&]() -> bool {
        try {
            bool gdn_done = false;
            if (m.gdn_batch && m.gdn_next == m.gdn_n) {
                const int64_t conv_off = g.ssm_state_size * HV * g.ssm_state_size;
                gdn_done = sk::gdn_commit_layers(m.gdn_all.as<float>(), m.gdn_stride, conv_off, m.gqkv_all.as<float>(), m.gqkv_stride,
                                                 m.ghb_all.as<float>(), m.gqkv_stride, m.ggate_all.as<float>(), m.gbeta_all.as<float>(),
                                                 m.ggb_stride, (int) C, (int) HK, (int) HV, MT, (int) m.gdn_n, cb, cs);
                if (gdn_done) ++m.n_commit_batched;
            }
            for (int l = m.lo; l < m.hi; ++l) {
                Impl::LayerState& st = m.layers[(size_t) (l - m.lo)];
                if (st.kind == LayerKind::Gdn && gdn_done) continue;
                if (st.kind != LayerKind::Gdn && skip_qsa) continue;
                if (st.kind == LayerKind::Gdn) {
                    const WeightRef* wnm = m.need(l, "ssm_norm.weight", err);
                    if (!wnm) return false;
                    float* state = st.gdn.as<float>();
                    float* conv = state + g.ssm_state_size * HV * g.ssm_state_size;
                    sk::gdn_conv_commit(conv, st.g_qkv.as<float>(), (int) C, cb, cs);
                    sk::gdn_step_norm_multi(state, st.g_hb.as<float>(), (int) C, st.g_gate.as<float>(), st.g_beta.as<float>(),
                                            m.gz_w.as<float>(), (const float*) wnm->data, EPS, m.gy_w.as<float>(), (int) HK,
                                            (int) HV, MT, cb, cs, MT);
                } else {
                    const WeightRef* wikn = m.need(l, "indexer.k_norm.weight", err);
                    if (!wikn) return false;
                    if (!ok(cudaMemcpyAsync(st.idx_tail.p, st.tail_snap.p, (size_t) ((m.s.idx_block - 1) * ID) * 4, cudaMemcpyDeviceToDevice, cs), "tail restore", err))
                        return false;
                    const sk::QsaIndexerBuffers ib{st.idx_tail.as<float>(), st.idx_dead.as<float>(), st.idx_pooled.as<float>(),
                                                   st.idx_block_pos.as<int32_t>()};
                    sk::native_qsa_indexer_append_steps(st.idx_keep.as<float>(), cb + 2, 1, MT, 0, (const float*) wikn->data, EPS,
                                                        ib, m.s, m.max_cells, sk::rope_scaling(), cs);
                }
            }
        } catch (const std::exception& e) {
            err = std::string("replay commit: ") + e.what();
            return false;
        }
        return true;
    });
    if (!okc) { if (err.empty()) err = "replay commit: the launches failed"; return false; }
    if (dev_counts) {   // the history after row a, on the device; the host's n-gram state in fused_tail_read
        if (m.win_ple) {
            try {
                ple_restore(m.ple_hist.p, m.hist_snap.p, (int64_t) sk::NG_HIST * sk::NG_HC_DIM * 4, m.acc_a.as<int32_t>(), T, cs);
            } catch (const std::exception& e) { err = std::string("replay commit: ") + e.what(); return false; }
        }
        return true;
    }
    if (m.win_ple && n_keep < T) {
        const size_t HS = (size_t) sk::NG_HIST * (size_t) sk::NG_HC_DIM * 4;
        if (!ok(cudaMemcpyAsync(m.ple_hist.p, m.hist_snap.as<uint8_t>() + (size_t) (n_keep - 1) * HS, HS, cudaMemcpyDeviceToDevice, cs), "PLE history", err))
            return false;
        m.ple_prev[0] = m.win_ple_prev[0];
        m.ple_prev[1] = m.win_ple_prev[1];
        for (int t = 0; t < n_keep; ++t) {
            m.ple_prev[0] = m.ple_prev[1];
            m.ple_prev[1] = m.win_tokens[t];
        }
    }
    return true;
}

void GpuLayerReplay::set_defer_commit(bool on) { p_->defer_commit = on; }
bool GpuLayerReplay::stalled() const { return p_->stalled; }

bool GpuLayerReplay::dflash2_ready() const { return p_->draft_taps.p != nullptr; }
bool GpuLayerReplay::draft_ready() const { return p_->mtp != nullptr || dflash2_ready(); }
bool GpuLayerReplay::mtp_ring_active() const { return p_->mtp && p_->mtp->ring_active(); }
int64_t GpuLayerReplay::initial_expert_count() const {
    return std::count(p_->cfg.gpu_set.begin(), p_->cfg.gpu_set.end(), uint8_t{1});
}
int64_t GpuLayerReplay::initial_host_count() const {
    return std::count(p_->cfg.ram_set.begin(), p_->cfg.ram_set.end(), uint8_t{1});
}
const char* GpuLayerReplay::kv_encoding() const {
    return p_->float_kv() ? "fp16" : p_->packed_keys() ? "q4" : p_->packed_kv() ? "k8v4" : "int8";
}

bool GpuLayerReplay::mtp_prefill(int T, const int32_t* next_tokens, int64_t cell0, std::string& err) {
    Impl& m = *p_;
    if (!m.mtp) { err = "replay: no draft layer"; return false; }
    return m.mtp->prefill(m.sv_R.as<float>(), next_tokens, T, cell0, err);
}

bool GpuLayerReplay::propose_drafts(int T, const int32_t* tokens, int64_t p, int a, int max_steps, float min_p, int32_t* drafts,
                               float* probs, int& n, std::string& err) {
    Impl& m = *p_;
#if defined(QE_MODEL_QWEN4_35B)
    if (m.dflash2) {
        if (m.dflash2->position() != p + a + 1) { err = "DFlash2 target prefix and draft cache disagree"; return false; }
        return m.dflash2->draft(tokens[a], max_steps, drafts, n, err);
    }
#endif
    if (!m.mtp) { err = "replay: no draft layer"; return false; }
    return m.mtp->draft(m.sv_R.as<float>(), T, tokens, p, a, max_steps, min_p, drafts, probs, n, err);
}

void GpuLayerReplay::set_defer_head_wait(bool on) { p_->defer_head_wait = on; }
bool GpuLayerReplay::window_full() const { return p_->win_full; }

bool GpuLayerReplay::fused_tail(int T, bool sampled, int eos0, int eos1, int limit, int max_steps, std::string& err) {
    if (mtp_ring_active()) { err = "replay: draft ring requires host acceptance"; return false; }
    Impl& m = *p_;
    if (!m.head_pending || !m.win_open || T != m.win_T || !m.mtp || T < 2 || T > kAcceptMaxT) {
        err = "replay: fused_tail without a deferred full window";
        return false;
    }
    std::string e;
    if (!m.acc_picks.p && (!m.acc_picks.alloc((size_t) kAcceptMaxT * 4, e) || !m.acc_a.alloc(4, e))) { err = e; return false; }
    if (m.acc_host == nullptr && cudaHostAlloc((void**) &m.acc_host, (size_t) (1 + kAcceptMaxT) * 4, cudaHostAllocMapped) != cudaSuccess) {
        m.acc_host = nullptr;
        err = "replay: no page-locked memory for the accept record";
        return false;
    }
    const int32_t* picks = sampled ? m.pick_rows_out.as<int32_t>() : m.hp_ids;   // (mapped: device-readable)
    if (picks == nullptr) { err = "replay: fused_tail has no picks"; return false; }
    // the adaptive round where forward_window starts it: its copies are fenced behind the window already queued
    // (adapt_round records ev_cs on the stream and the copy stream waits for it), so they overlap the tail
    if (m.cfg.adapt_every > 0 && !m.gpu_set.empty() && m.as != nullptr && ++m.adapt_windows % m.cfg.adapt_every == 0 &&
        !m.adapt_round(err))
        return false;
    try {
        accept_window(m.tok_w.as<int32_t>(), picks, T, eos0, eos1, limit, m.win_pos0, Impl::kMaxWindow, m.commit_buf.as<int32_t>(),
                      m.acc_picks.as<int32_t>(), m.acc_host, m.acc_a.as<int32_t>(), m.cs);
    } catch (const std::exception& ex) { err = std::string("replay accept: ") + ex.what(); return false; }
    m.tail_pending = true;
    m.head_pending = false;
    if (!commit(0, err)) return false;
    return m.mtp->draft_dev(m.sv_R.as<float>(), T, m.acc_picks.as<int32_t>(), m.acc_a.as<int32_t>(), m.win_pos0, max_steps, err);
}

bool GpuLayerReplay::fused_tail_read(int& a, int32_t* picks, int32_t* drafts, float* probs, int& n, std::string& err) {
    Impl& m = *p_;
    if (!m.tail_pending) { err = "replay: no fused tail to read"; return false; }
    m.tail_pending = false;
    if (!ok(cudaStreamSynchronize(m.cs), "fused tail sync", err)) return false;   // the one wait of the window
    const int T = m.win_T;
    a = ((volatile int32_t*) m.acc_host)[0];
    if (a < 0 || a >= T) { err = "replay: accept count out of range"; return false; }
    for (int t = 0; t < T; ++t) picks[t] = ((volatile int32_t*) m.acc_host)[1 + t];
    const int n_keep = a + 1;
    if (m.win_ple && n_keep < T) {   // commit()'s host side: the n-gram state after the kept rows
        m.ple_prev[0] = m.win_ple_prev[0];
        m.ple_prev[1] = m.win_ple_prev[1];
        for (int t = 0; t < n_keep; ++t) {
            m.ple_prev[0] = m.ple_prev[1];
            m.ple_prev[1] = m.win_tokens[t];
        }
    }
    m.mtp->draft_read(drafts, probs, n);
    m.tick(Impl::P_HEAD);
    m.gp_collect();
    m.jt.collect();
    return true;
}

// Who computes each routed entry of a window of T tokens (entry i = t * K + j, routing rank j).
// kind: 0 GPU (resident), 1 GPU (PCIe share), -1 CPU, -2 skipped, 3 float64.
void GpuLayerReplay::decide(int l, const int32_t* hid, int T, int* kind) {
    Impl& m = *p_;
    using Mode = ReplayConfig::Experts;
    const int64_t K = m.g.n_expert_used, NE = m.g.n_expert;
    const int n = (int) (T * K);
    if (m.cfg.experts != Mode::Strata) {
        const int v = m.cfg.experts == Mode::Gpu ? 0 : m.cfg.experts == Mode::F64 ? 3 : -1;
        for (int i = 0; i < n; ++i) kind[i] = v;
    } else {
        // Strata's expert_pool_dispatch_multi (expert_source.cpp:3880-4000) with pinned placement: the window's
        // distinct experts in order of first routing; the cache's experts on the GPU; a missed expert that every token
        // routes at rank >= tail_rank contributes zero; of the other misses the last (nmiss * pcie_num) >> 8, in that
        // order, go to the GPU over PCIe when their blob is in pinned RAM; the rest to the CPU pool.
        const uint8_t* gset = m.gpu_set.data() + (size_t) l * (size_t) NE;
        const uint8_t* rset = m.cfg.ram_set.data() + (size_t) l * (size_t) NE;
        const bool trellis_layer = m.layers[(size_t) (l - m.lo)].trellis;
        std::vector<int> first_of((size_t) n), distinct;
        for (int i = 0; i < n; ++i) {
            first_of[(size_t) i] = i;
            for (int j = 0; j < i; ++j)
                if (hid[j] == hid[i]) { first_of[(size_t) i] = first_of[(size_t) j]; break; }
            if (first_of[(size_t) i] == i) distinct.push_back(i);
        }
        std::vector<int> dk(distinct.size(), -1);
        int nmiss = 0;
        const uint8_t* lset = m.skip_logical ? m.cfg.logical_set.data() + (size_t) l * (size_t) NE : nullptr;
        if (lset != nullptr && m.cfg.logical_ram.size() == m.cfg.logical_set.size())   // served PCIe eligibility: the baseline's
            rset = m.cfg.logical_ram.data() + (size_t) l * (size_t) NE;
        for (size_t q = 0; q < distinct.size(); ++q) {
            const int e = hid[distinct[q]];
            if (lset != nullptr) {
                // keep/skip by the logical set; a kept expert is computed from VRAM when it is physically there (a
                // served layer: only when logically resident, so its GPU/CPU split is the baseline's)
                const bool lres = lset[e] != 0;
                if (!lres) {
                    int minr0 = 99;
                    for (int i = 0; i < n; ++i)
                        if (first_of[(size_t) i] == distinct[q]) minr0 = std::min(minr0, (int) (i % K));
                    if (m.cfg.tail_rank > 0 && minr0 >= m.cfg.tail_rank) { dk[q] = -2; continue; }
                }
                if (trellis_layer ? gset[e] != 0 : lres) { dk[q] = 0; continue; }
                ++nmiss;
                continue;
            }
            if (gset[e]) { dk[q] = 0; continue; }
            int minr = 99;
            for (int i = 0; i < n; ++i)
                if (first_of[(size_t) i] == distinct[q]) minr = std::min(minr, (int) (i % K));
            if (m.cfg.tail_rank > 0 && minr >= m.cfg.tail_rank) dk[q] = -2;
            else ++nmiss;
        }
        const int share = m.split_table.empty() ? (nmiss * m.cfg.pcie_num) >> 8
                                                : std::min(nmiss, m.split_table[std::min((size_t) nmiss, m.split_table.size() - 1)]);
        int miss_rank = 0, fetches = 0;
        for (size_t q = 0; q < distinct.size(); ++q) {
            if (dk[q] != -1) continue;
            // verify.hpp kStagingBlobs: at most 16 PCIe blobs per window
            // (a trellis layer: every miss is fetched)
            if (trellis_layer || (miss_rank >= nmiss - share && fetches < 16 && rset[hid[distinct[q]]])) { dk[q] = 1; ++fetches; }
            ++miss_rank;
        }
        for (int i = 0; i < n; ++i)
            for (size_t q = 0; q < distinct.size(); ++q)
                if (first_of[(size_t) i] == distinct[q]) kind[i] = dk[q];
        if (m.cfg.adapt_every > 0)
            for (int i = 0; i < n; ++i) m.heat[(size_t) l * (size_t) NE + (size_t) hid[i]] += 1.0f;
    }
    for (int i = 0; i < n; ++i) ++(kind[i] == 0 ? m.n_gpu : kind[i] == 1 ? m.n_pcie : kind[i] == -2 ? m.n_skip : m.n_cpu);
    if (m.trace) {
        std::fprintf(m.trace, "D,%ld,%d,", m.trace_win, l);
        for (int i = 0; i < n; ++i)
            std::fprintf(m.trace, "%d:%d:%d:%d%s", hid[i], (int) (i % K), (int) (i / K), kind[i], i + 1 < n ? ";" : "\n");
    }
}

// A trellis layer's CPU rows: x16 = fp16(x) per token; per expert (its blob from the host store or read from the
// stacked files), gate and up rows for all its tokens in pieces across the engine's pool, h16 = fp16(silu(g) * u),
// then the down rows in pieces. Each piece decodes its rows once for every token of the expert (up to 8 at a time).
bool GpuLayerReplay::trellis_cpu_rows(int l, const int32_t* hid, const int* kind, const float* xs, int T, float* rows,
                                      std::string& err) {
    Impl& m = *p_;
    Impl::LayerState& st = m.layers[(size_t) (l - m.lo)];
    const int64_t N = m.g.n_embd, K = m.g.n_expert_used, FF = m.g.n_ff;
    const int n = (int) (T * K);
    struct Job {
        int expert;
        std::vector<int> ent;
        const uint8_t* blob = nullptr;
        std::vector<uint8_t> own;
        std::vector<float> x16, g, u;   // [nt][N], [nt][FF], [nt][FF] (h16 written into g)
    };
    std::vector<Job> jobs;
    std::vector<char> done((size_t) n, 0);
    for (int i = 0; i < n; ++i) {
        if (done[(size_t) i] || kind[i] != -1) continue;
        Job j;
        j.expert = hid[i];
        for (int q = i; q < n; ++q)
            if (hid[q] == hid[i] && kind[q] == -1) { j.ent.push_back(q); done[(size_t) q] = 1; }
        jobs.push_back(std::move(j));
    }
    if (jobs.empty()) return true;
    const TrellisLayer& tl = *st.lt.trellis;
    // each expert's own bit widths, segment offsets and tables (a mixed pack: [projection][k - 1] in tr_lutf)
    if (st.fp8) { err = "replay: FP8 experts have no CPU routine"; return false; }
    auto lutf = [&](int q, int k) -> const float* {   // int8-row (k 8) has no table
        return k == kInt8K ? nullptr : st.tr_lutf.data() + (size_t) (q * 4 + k - 1) * 4096;
    };
    const size_t gsc = ((size_t) FF * 2 + 15) & ~(size_t) 15, dsc = ((size_t) N * 2 + 15) & ~(size_t) 15;
    std::atomic<bool> failed{false};
    std::mutex err_mu;
    const auto tq0 = std::chrono::steady_clock::now();
    // (1) per expert: its blob and its tokens' fp16 activations
    std::function<void(int)> prepare = [&](int ji) {
        Job& j = jobs[(size_t) ji];
        std::string e;
        j.blob = m.host_get(l, st.lt, j.expert, e);
        if (j.blob == nullptr) {
            if (!e.empty() || !m.model->expert_blob(st.lt, j.expert, j.own, e)) {
                std::lock_guard<std::mutex> lk(err_mu);
                if (!failed.exchange(true)) err = e.empty() ? "replay: trellis CPU expert blob" : e;
                return;
            }
            j.blob = j.own.data();
            m.prof_cpu_miss.fetch_add(1, std::memory_order_relaxed);
        }
        const int nt = (int) j.ent.size();
        j.x16.resize((size_t) nt * (size_t) N);
        for (int q = 0; q < nt; ++q)
            std::memcpy(j.x16.data() + (size_t) q * (size_t) N, xs + (size_t) (j.ent[(size_t) q] / K) * (size_t) N, (size_t) N * 4);
        experts::trellis_round_fp16_cpu(j.x16.data(), (int64_t) j.x16.size());
        j.g.assign((size_t) nt * (size_t) FF, 0.0f);
        j.u.assign((size_t) nt * (size_t) FF, 0.0f);
    };
    m.pool.run((int) jobs.size(), prepare);
    if (failed.load()) return false;
    const auto tq1 = std::chrono::steady_clock::now();
    // (2) gate and up rows in pieces of 64
    const int gpieces = (int) ((FF + 63) / 64);
    std::function<void(int)> gate_up = [&](int ti) {
        Job& j = jobs[(size_t) (ti / gpieces)];
        const int r0 = (ti % gpieces) * 64, r1 = (int) std::min<int64_t>(FF, r0 + 64);
        const int nt = (int) j.ent.size();
        const int kg = tl.gate.k(j.expert), ku = tl.up.k(j.expert);
        const size_t gseg = tl.gate_bytes(j.expert);
        const experts::TrellisProj pg{reinterpret_cast<const uint16_t*>(j.blob), reinterpret_cast<const uint32_t*>(j.blob + gsc), (int) FF, (int) N, kg};
        const experts::TrellisProj pu{reinterpret_cast<const uint16_t*>(j.blob + gseg), reinterpret_cast<const uint32_t*>(j.blob + gseg + gsc), (int) FF, (int) N, ku};
        experts::trellis_proj_rows(pg, lutf(0, kg), j.x16.data(), nt, (int) N, j.g.data(), (int) FF, r0, r1);
        experts::trellis_proj_rows(pu, lutf(1, ku), j.x16.data(), nt, (int) N, j.u.data(), (int) FF, r0, r1);
    };
    m.pool.run((int) jobs.size() * gpieces, gate_up);
    // h16 = fp16(silu(g) * u), as the GPU kernel's trellis_silu_mul
    for (Job& j : jobs) {
        for (size_t i = 0; i < j.g.size(); ++i) {
            const float gv = j.g[i];
            j.g[i] = gv / (1.0f + std::exp(-gv)) * j.u[i];
        }
        experts::trellis_round_fp16_cpu(j.g.data(), (int64_t) j.g.size());
    }
    // (3) down rows in pieces of 256, straight into the entries' rows
    const int dpieces = (int) ((N + 255) / 256);
    std::function<void(int)> down = [&](int ti) {
        Job& j = jobs[(size_t) (ti / dpieces)];
        const int r0 = (ti % dpieces) * 256, r1 = (int) std::min<int64_t>(N, r0 + 256);
        const int nt = (int) j.ent.size();
        const int kd = tl.down.k(j.expert);
        const uint8_t* d = j.blob + tl.gate_bytes(j.expert) + tl.up_bytes(j.expert);
        const experts::TrellisProj pd{reinterpret_cast<const uint16_t*>(d), reinterpret_cast<const uint32_t*>(d + dsc), (int) N, (int) FF, kd};
        thread_local std::vector<float> y;
        y.resize((size_t) nt * (size_t) N);
        experts::trellis_proj_rows(pd, lutf(2, kd), j.g.data(), nt, (int) FF, y.data(), (int) N, r0, r1);
        for (int q = 0; q < nt; ++q)
            std::memcpy(rows + (size_t) j.ent[(size_t) q] * (size_t) N + r0, y.data() + (size_t) q * (size_t) N + r0, (size_t) (r1 - r0) * 4);
    };
    m.pool.run((int) jobs.size() * dpieces, down);
    for (const Job& j : jobs) m.prof_cpu_rows += (long) j.ent.size();
    if (m.prof) {
        m.prof_cpu_part[0] += std::chrono::duration<double>(tq1 - tq0).count();
        m.prof_cpu_part[1] += std::chrono::duration<double>(std::chrono::steady_clock::now() - tq1).count();
    }
    return true;
}

// The CPU's rows of a window: an expert's tokens go to the kernels together, as the pool's jobs do (two or more
// tokens take Strata's multi-token kernels, whose rounding differs from the lone-token dot). The jobs run on a few
// threads: every row depends only on its own expert and activations, so the thread count does not change a bit
// (Strata's pool splits the same rows across its workers).
bool GpuLayerReplay::cpu_rows(int l, const int32_t* hid, const int* kind, const float* xs, int T, float* rows,
                              std::string& err) {
    Impl& m = *p_;
    Impl::LayerState& st = m.layers[(size_t) (l - m.lo)];
    const int64_t N = m.g.n_embd, K = m.g.n_expert_used, FF = m.g.n_ff;
    const int n = (int) (T * K);
    struct Job { int expert; int kind; std::vector<int> ent; };
    std::vector<Job> jobs;
    std::vector<char> done((size_t) n, 0);
    for (int i = 0; i < n; ++i) {
        if (done[(size_t) i] || (kind[i] != -1 && kind[i] != 3)) continue;
        Job j{hid[i], kind[i], {}};
        for (int q = i; q < n; ++q)
            if (hid[q] == hid[i] && kind[q] == kind[i]) { j.ent.push_back(q); done[(size_t) q] = 1; }
        jobs.push_back(std::move(j));
    }
    if (jobs.empty()) return true;
    m.prof_cpu_jobs += (long) jobs.size();
    if (st.trellis) return trellis_cpu_rows(l, hid, kind, xs, T, rows, err);
    if (m.epool) {
        namespace cp = strata::kernels::cpu;
        const cp::NativeFmt& f = *static_cast<const cp::NativeFmt*>(st.cpu.impl);
        // the activation of each token that one of them reads, once (the layer's vec_dot type)
        const auto tq0 = std::chrono::steady_clock::now();
        m.act_q.resize((size_t) T * cp::kNativeActBytes);
        std::vector<char> read((size_t) T, 0);
        for (const Job& j : jobs)
            for (int q : j.ent) read[(size_t) (q / K)] = 1;
        for (int t = 0; t < T; ++t) if (read[(size_t) t]) cp::native_quant_act(f, xs + (size_t) t * (size_t) N, m.act_q.data() + (size_t) t * cp::kNativeActBytes);
        // An expert in the host store is read there. Any other is read IN PLACE from the model file's mapping: its
        // three slices are not contiguous, so that job gets its own copy of the layer's geometry with the up and
        // down offsets pointing at its slices (the kernels only ever form blob + offset). No copy is made: copying
        // 2.6 MB out of the file cache cost about a millisecond an expert at every first or uncached use (MEASURED).
        std::vector<cp::ExpertJobMulti> mj, mj_place;
        std::vector<cp::NativeFmt> fmt_place;
        std::vector<int> la_used;                      // read-ahead slots this layer holds (released after the pool)
        std::vector<cp::ExpertJobMulti> la_def;        // read-ahead experts still being read
        std::vector<cp::NativeFmt> la_def_fmt;         // (their mapping format, for a late read)
        std::vector<int> la_def_slot, la_def_e, la_demand_q;
        bool any_f64 = false;
        // checked before any read-ahead slot is referenced, so the error leaves none held (Zeus review 01, Z6)
        for (const Job& j : jobs)
            if (j.kind != 3 && (int) j.ent.size() > cp::MAXT) { err = "replay: more tokens in a CPU expert job than the pool takes"; return false; }
        const uint8_t* gate_base = st.lt.get("ffn_gate_exps.weight")->data;
        const uint8_t* up_base = st.lt.get("ffn_up_exps.weight")->data;
        const uint8_t* down_base = st.lt.get("ffn_down_exps.weight")->data;
        for (const Job& j : jobs) {
            if (j.kind == 3) { any_f64 = true; continue; }
            cp::ExpertJobMulti x;
            x.nt = (int) j.ent.size();
            if (x.nt > cp::MAXT) { err = "replay: more tokens in a CPU expert job than the pool takes"; return false; }
            for (int q = 0; q < x.nt; ++q) {
                x.nact[q] = m.act_q.data() + (size_t) (j.ent[(size_t) q] / K) * cp::kNativeActBytes;
                x.out[q] = rows + (size_t) j.ent[(size_t) q] * (size_t) N;
            }
            m.prof_cpu_rows += x.nt;
            const uint8_t* stored = m.hs.at(l, j.expert).load(std::memory_order_acquire);
            if (stored != nullptr) {
                x.blob = stored;
                mj.push_back(x);
                continue;
            }
            const uint8_t* g0 = gate_base + (uint64_t) j.expert * st.lt.experts.gate_bytes;
            cp::NativeFmt f2 = f;
            f2.up_off = (size_t) ((uintptr_t) (up_base + (uint64_t) j.expert * st.lt.experts.up_bytes) - (uintptr_t) g0);
            f2.down_off = (size_t) ((uintptr_t) (down_base + (uint64_t) j.expert * st.lt.experts.down_bytes) - (uintptr_t) g0);
            if (m.la.on) {
                int slot = -1;
                bool reading = false;
                if (const uint8_t* b = m.la.get(l, j.expert, slot, reading)) {
                    x.blob = b;
                    mj.push_back(x);
                    la_used.push_back(slot);
                    m.la.n_hit.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
                if (reading) {
                    la_def.push_back(x);
                    la_def_fmt.push_back(f2);
                    la_def_slot.push_back(slot);
                    la_def_e.push_back(j.expert);
                    continue;
                }
                if (m.la.demand) {
                    const int q = m.la.claim(l, j.expert);
                    if (q >= 0) {
                        m.la.slots[(size_t) q].refs.fetch_add(1);
                        la_def.push_back(x);
                        la_def_fmt.push_back(f2);
                        la_def_slot.push_back(q);
                        la_def_e.push_back(j.expert);
                        m.la.slots[(size_t) q].bad.store(0);
                        m.la.slots[(size_t) q].parts.store(3);
                        for (int part = 0; part < 3; ++part) la_demand_q.push_back(q * 4 + part);
                        m.la.n_demand.fetch_add(1, std::memory_order_relaxed);
                        continue;
                    }
                }
            }
            x.blob = g0;
            mj_place.push_back(x);
            fmt_place.push_back(f2);
            m.prof_cpu_miss.fetch_add(1, std::memory_order_relaxed);
        }
        m.la.queue_demand(la_demand_q);
        const auto tc0 = std::chrono::steady_clock::now();
        if (m.prof) m.prof_cpu_part[0] += std::chrono::duration<double>(tc0 - tq0).count();
        for (size_t b0 = 0; b0 < mj.size(); b0 += cp::ExpertPool::kMaxSplitMulti)
            m.epool->run_split_multi_native(f, mj.data() + b0, (int) std::min<size_t>(cp::ExpertPool::kMaxSplitMulti, mj.size() - b0));
        if (!la_def.empty()) {
            // the slots still being read: those ready now run first as one stored batch, then the rest are waited
            // for against ONE deadline (QE_LOOKAHEAD_WAIT_US from here); ready ones run as stored, late ones in place
            const auto tw0 = std::chrono::steady_clock::now();
            std::vector<char> done(la_def.size(), 0);
            auto take = [&](size_t i) -> bool {   // ready with its key: joins the stored kernel
                AheadSlot& S = m.la.slots[(size_t) la_def_slot[i]];
                if (S.state.load() == 2 && S.l.load() == l && S.e.load() == la_def_e[i]) {
                    la_def[i].blob = m.la.buf + (size_t) la_def_slot[i] * m.la.slot_bytes;
                    la_used.push_back(la_def_slot[i]);
                    done[i] = 1;
                    return true;
                }
                return false;
            };
            auto run_batch = [&](std::vector<cp::ExpertJobMulti>& b) {
                for (size_t b0 = 0; b0 < b.size(); b0 += cp::ExpertPool::kMaxSplitMulti)
                    m.epool->run_split_multi_native(f, b.data() + b0, (int) std::min<size_t>(cp::ExpertPool::kMaxSplitMulti, b.size() - b0));
                b.clear();
            };
            std::vector<cp::ExpertJobMulti> ready;
            for (size_t i = 0; i < la_def.size(); ++i)
                if (take(i)) { ready.push_back(la_def[i]); m.la.n_wait.fetch_add(1, std::memory_order_relaxed); }
            run_batch(ready);
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::microseconds(m.la.wait_us);
            size_t left = 0;
            for (size_t i = 0; i < la_def.size(); ++i) left += done[i] ? 0 : 1;
            long long spin_us = 0;
            while (left > 0 && std::chrono::steady_clock::now() < deadline) {
                const auto ts0 = std::chrono::steady_clock::now();
                bool any = false;
                for (size_t i = 0; i < la_def.size(); ++i)
                    if (!done[i] && take(i)) { ready.push_back(la_def[i]); m.la.n_wait.fetch_add(1, std::memory_order_relaxed); --left; any = true; }
                if (any) run_batch(ready);
                else { _mm_pause(); spin_us += std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - ts0).count(); }
            }
            for (size_t i = 0; i < la_def.size(); ++i) {
                if (done[i]) continue;
                m.la.slots[(size_t) la_def_slot[i]].refs.fetch_sub(1);
                la_def[i].blob = gate_base + (uint64_t) la_def_e[i] * st.lt.experts.gate_bytes;
                mj_place.push_back(la_def[i]);
                fmt_place.push_back(la_def_fmt[i]);
                m.prof_cpu_miss.fetch_add(1, std::memory_order_relaxed);
                m.la.n_late.fetch_add(1, std::memory_order_relaxed);
            }
            m.la.wait_us_sum.fetch_add(spin_us, std::memory_order_relaxed);
            (void) tw0;
        }
        const auto tc1 = std::chrono::steady_clock::now();
        for (size_t i = 0; i < mj_place.size(); ++i) m.epool->run_split_multi_native(fmt_place[i], &mj_place[i], 1);
        for (int q : la_used) m.la.slots[(size_t) q].refs.fetch_sub(1);
        if (m.prof) {
            m.prof_cpu_part[1] += std::chrono::duration<double>(tc1 - tc0).count();
            m.prof_cpu_part[3] += std::chrono::duration<double>(std::chrono::steady_clock::now() - tc1).count();
        }
        if (!any_f64) return true;
        // (the float64 reference rows, a diagnostic mode, go through the engine's own pool below)
        jobs.erase(std::remove_if(jobs.begin(), jobs.end(), [](const Job& j) { return j.kind != 3; }), jobs.end());
    }
    // Three passes over the workers: (1) per expert, its blob and activations; (2) the gate/up rows of every expert
    // in pieces; (3) the down rows in pieces. With five or six experts in a layer a whole expert per worker left the
    // layer waiting for the slowest single expert; in pieces every worker is busy until the layer is done.
    struct Run {
        const uint8_t* blob = nullptr;
        std::vector<uint8_t> own;   // an expert past the host store's cap
        std::vector<float> gx, gy;
        experts::CpuExpertRun run;
    };
    std::vector<Run> runs(jobs.size());
    std::atomic<bool> failed{false};
    std::mutex err_mu;
    std::function<void(int)> prepare = [&](int ji) {
        Job& j = jobs[(size_t) ji];
        Run& r = runs[(size_t) ji];
        std::string e;
        r.blob = m.host_get(l, st.lt, j.expert, e);
        if (r.blob == nullptr) {
            if (!e.empty() || !m.model->expert_blob(st.lt, j.expert, r.own, e)) {
                std::lock_guard<std::mutex> lk(err_mu);
                err = e;
                failed.store(true);
                return;
            }
            r.blob = r.own.data();
            m.prof_cpu_miss.fetch_add(1, std::memory_order_relaxed);
        }
        if (j.kind == 3) {
            std::vector<double> y64((size_t) N);
            for (int q : j.ent) {
                experts::f64_expert_reference(st.lt.experts.gate_up_type, st.lt.experts.down_type, N, FF, r.blob,
                                              xs + (size_t) (q / K) * (size_t) N, y64.data());
                for (int64_t c = 0; c < N; ++c) rows[(size_t) q * (size_t) N + (size_t) c] = (float) y64[(size_t) c];
            }
            return;
        }
        const int nt = (int) j.ent.size();
        r.gx.resize((size_t) nt * (size_t) N);
        r.gy.resize((size_t) nt * (size_t) N);
        for (int q = 0; q < nt; ++q)
            std::memcpy(r.gx.data() + (size_t) q * (size_t) N, xs + (size_t) (j.ent[(size_t) q] / K) * (size_t) N, (size_t) N * 4);
        r.run.begin(st.cpu, r.blob, r.gx.data(), nt, r.gy.data());
    };
    const auto tc0 = std::chrono::steady_clock::now();
    m.pool.run((int) jobs.size(), prepare);
    if (failed.load()) return false;
    const auto tc1 = std::chrono::steady_clock::now();
    std::vector<int> live;
    for (size_t ji = 0; ji < jobs.size(); ++ji)
        if (jobs[ji].kind != 3) live.push_back((int) ji);
    if (live.empty()) return true;
    // pieces per expert: about two tasks per thread over the layer, at least one
    const int pieces = std::max(1, std::min(16, (2 * m.cpu_threads + (int) live.size() - 1) / (int) live.size()));
    auto bound = [](int64_t total, int piece, int pieces_) {   // piece boundaries on multiples of 64 rows
        if (piece >= pieces_) return (int) total;
        return (int) std::min<int64_t>(total, (total * piece / pieces_ + 63) / 64 * 64);
    };
    std::function<void(int)> gate_up = [&](int i) {
        runs[(size_t) live[(size_t) (i / pieces)]].run.gate_up(bound(FF, i % pieces, pieces), bound(FF, i % pieces + 1, pieces));
    };
    m.pool.run((int) live.size() * pieces, gate_up);
    const auto tc2 = std::chrono::steady_clock::now();
    for (int ji : live) runs[(size_t) ji].run.mid();
    const auto tc3 = std::chrono::steady_clock::now();
    std::function<void(int)> down = [&](int i) {
        runs[(size_t) live[(size_t) (i / pieces)]].run.down(bound(N, i % pieces, pieces), bound(N, i % pieces + 1, pieces));
    };
    m.pool.run((int) live.size() * pieces, down);
    if (m.prof) {
        const auto tc4 = std::chrono::steady_clock::now();
        auto sec = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };
        m.prof_cpu_part[0] += sec(tc0, tc1); m.prof_cpu_part[1] += sec(tc1, tc2); m.prof_cpu_part[2] += sec(tc2, tc3); m.prof_cpu_part[3] += sec(tc3, tc4);
        for (const Job& j : jobs) m.prof_cpu_rows += (long) j.ent.size();
    }
    for (int ji : live) {
        const Job& j = jobs[(size_t) ji];
        const Run& r = runs[(size_t) ji];
        for (size_t q = 0; q < j.ent.size(); ++q)
            std::memcpy(rows + (size_t) j.ent[q] * (size_t) N, r.gy.data() + q * (size_t) N, (size_t) N * 4);
    }
    return true;
}

// One token's combine and residual write; m.parts holds its ten expert rows.
bool GpuLayerReplay::back(int l, int t, float* out, std::string& err) {
    Impl& m = *p_;
    const auto& g = m.g;
    const int64_t N = g.n_embd, HC = g.hc, K = g.n_expert_used;
    cudaStream_t cs = m.cs;
    const sk::GrShapes gs{g.n_embd, g.hc, g.hc_lr};
    try {
        // ---- combine (verify.cpp:1763-1766) and the residual write (verify.cpp:1785 / the capture's 1809)
        const bool pd = m.t1_gr && m.t1_pend_on();   // the graph's front read the pending slots (t is 0)
        const float* gate = m.t1_gr && m.gate_with_router(1) ? m.sh_g.as<float>() : nullptr;   // the shared row's, from the router's launch
        if (m.ahead_now)   // the processor's rows come in at the layer's gate
            combine_when_ready(m.parts_w.as<float>(), m.rows_d, StepGates::ready(m.gates.card, l), m.gates.late(m.gates.card),
                               StepGates::waited(m.gates.card, l), m.ids.as<int32_t>(),
                               m.layers[(size_t) (l - m.lo)].tab.as<unsigned long long>(), m.w.as<float>(), m.shared.as<float>(), gate,
                               m.pend_bo.as<float>(), (int) N, (int) K, 1, cs);
        else if (gate != nullptr)
            sk::native_moe_combine_multi_gated(m.back_from_w ? m.parts_w.as<float>() : m.parts.as<float>(), m.w.as<float>(), m.shared.as<float>(),
                                               gate, pd ? m.pend_bo.as<float>() : m.bo.as<float>(), N, K, 1, cs);
        else
            sk::native_moe_combine_multi(m.back_from_w ? m.parts_w.as<float>() : m.parts.as<float>(), m.w.as<float>(), m.shared.as<float>(),
                                         pd ? m.pend_bo.as<float>() : m.bo.as<float>(), N, K, 1, cs);
        const bool last = l == (int) g.n_layers - 1;
        bool skip_keep = pd;
        if (pd) {
            // the pending slots already hold R before the write, this FFN output and inject; only the last layer's
            // written residual is read (head, draft layer)
            m.fold_pending = true;
            if (last) {
                sk::gr_write_multi(m.pend_R.as<float>(), m.pend_bo.as<float>(), m.pend_inj.as<float>(), gs, m.sv_R.as<float>(), 1, cs);
                sk::rlora_apply(m.sv_R.as<float>(), l, 1, HC * N, cs);
            }
        } else if (!last && sk::rlora().covers(l)) {
            // a layer with a residual branch (branch-layer verify.cpp:1790-1795): the write is made in place with
            // the fused read's own arithmetic, then the branch; the next layer reads it without a fold
            sk::fused_gr_fold(m.R.as<float>(), m.bo.as<float>(), m.inj_ffn.as<float>(), 1, cs);
            sk::rlora_apply(m.R.as<float>(), l, 1, HC * N, cs);
            if (!ok(cudaMemcpyAsync(m.pend_R.as<float>() + (size_t) t * (size_t) (HC * N), m.R.p, (size_t) (HC * N) * 4, cudaMemcpyDeviceToDevice, cs), "pending", err))
                return false;
            m.fold_pending = false;
        } else {
        m.fold_pending = true;
        // the next layer's pending write: R before the write, this layer's FFN output and inject (verify.cpp:1017)
        if (!m.dcopy({{m.pend_R.as<float>() + (size_t) t * (size_t) (HC * N), m.R.p, HC * N},
                      {m.pend_bo.as<float>() + (size_t) t * (size_t) N, m.bo.p, N},
                      {m.pend_inj.as<float>() + (size_t) t * (size_t) HC, m.inj_ffn.p, HC}}, "pending", err))
            return false;
        // one-token decode: the next layer restores R from the pending slot, and only the last layer's kept
        // residual is read (head, draft layer), so a middle layer's write and keep are dead (QE_T1_SKIPW=0 keeps them)
        const bool skipw = m.settings.t1_skipw;   // QE_T1_SKIPW
        skip_keep = skipw && m.t1_gr && !last && out == nullptr;
        if (!skip_keep) sk::gr_write_multi(m.R.as<float>(), m.bo.as<float>(), m.inj_ffn.as<float>(), gs, m.R.as<float>(), 1, cs);
        if (last) sk::rlora_apply(m.R.as<float>(), l, 1, HC * N, cs);   // verify.cpp:1788: no-op unless loaded
        }
        if (!skip_keep && !m.dcopy({{m.sv_R.as<float>() + (size_t) t * (size_t) (HC * N), m.R.p, HC * N}}, "residual keep", err))
            return false;
        if (out != nullptr &&
            (!ok(cudaMemcpyAsync(out, m.R.p, (size_t) (HC * N) * 4, cudaMemcpyDeviceToHost, cs), "residual out", err) ||
             !ok(cudaStreamSynchronize(cs), "layer sync", err)))
            return false;
    } catch (const std::exception& e) {
        err = "replay layer " + std::to_string(l) + ": " + e.what();
        return false;
    }
    return true;
}


// ---------------------------------------------------------------------------------------------- the whole model
// The window's embeddings, broadcast to the hc streams, as layer 0's input (verify.cpp:965-967). They land in the
// pending slots as a complete residual: layer 0 reads them without a fold.
bool GpuLayerReplay::embed_window(const int32_t* tokens, int T, std::string& err, const float* const* embd_rows, int part) {
    Impl& m = *p_;
    const int64_t N = m.g.n_embd, HC = m.g.hc;
    try {
        if ((part & 1) && !ok(cudaMemcpyAsync(m.tok_w.p, tokens, (size_t) T * 4, cudaMemcpyHostToDevice, m.cs), "tokens", err)) return false;
        if (!(part & 2)) return true;
        m.embed.gather_dev(m.tok_w.as<int32_t>(), T, m.emb_w.as<float>(), m.cs);
        // an image cell: the vision encoder's row in place of the pad token's embedding (Strata's prompt path copies
        // the same row over the gathered one, prefill.cpp:2242-2257)
        for (int t = 0; embd_rows != nullptr && t < T; ++t)
            if (embd_rows[t] != nullptr &&
                !ok(cudaMemcpyAsync(m.emb_w.as<float>() + (size_t) t * (size_t) N, embd_rows[t], (size_t) N * 4, cudaMemcpyHostToDevice, m.cs),
                    "image row", err))
                return false;
        sk::broadcast_streams(m.emb_w.as<float>(), m.pend_R.as<float>(), N, (int) HC, T, m.cs);
    } catch (const std::exception& e) { err = std::string("replay embedding: ") + e.what(); return false; }
    m.fold_pending = false;
    return true;
}

// The PLE's table rows of the next step's first n tokens, asked for as soon as those are known: they come from the SSD.
// The step collects them (gather_batch); after other tokens than these it reads its own.
void GpuLayerReplay::expect(const int32_t* tokens, int n) {
    Impl& m = *p_;
    if (!m.settings.ple_early || !m.cfg.full_model) return;
    int32_t prev[2] = {m.ple_prev[0], m.ple_prev[1]};
    uint32_t rows[sk::PLE_N_HEADS];
    for (int t = 0; t < n; ++t) {
        sk::ngram_rows(tokens + t, prev, 1, m.ple_consts, rows);
        m.ple_table.prefetch_rows(rows);
        prev[0] = prev[1];
        prev[1] = tokens[t];
    }
}

// The layer-1 PLE on a window (verify.cpp:1018-1124 with the --native switches): the n-gram rows from the table,
// layer 0's pending write made real, then the PLE block per token with its history. Leaves each token's residual
// in the pending slots, complete: layer 1 reads it without a fold.
bool GpuLayerReplay::ple_window(const int32_t* tokens, uint32_t* rows, int T, std::string& err, int part, uint8_t* block) {
    Impl& m = *p_;
    const int64_t N = m.g.n_embd, HC = m.g.hc;
    cudaStream_t cs = m.cs;
    const sk::GrShapes gs{m.g.n_embd, m.g.hc, m.g.hc_lr};
    try {
      if (part & 1) {   // the host side: the n-gram rows from the table (host memory) and their upload
        m.win_ple = true;
        m.win_ple_prev[0] = m.ple_prev[0];
        m.win_ple_prev[1] = m.ple_prev[1];
        for (int t = 0; t < T; ++t) {
            m.win_tokens[t] = tokens[t];
            sk::ngram_rows(tokens + t, m.ple_prev, 1, m.ple_consts, rows + t * sk::PLE_N_HEADS);
            m.ple_prev[0] = m.ple_prev[1];
            m.ple_prev[1] = tokens[t];
        }
        std::vector<float> emb(block != nullptr ? 0 : (size_t) T * (size_t) N);
        float* host = block != nullptr ? reinterpret_cast<float*>(block + m.ple_in_off) : emb.data();
        if (!m.ple_table.gather_batch(rows, (size_t) T, host, err)) return false;
        if (block == nullptr &&
            !ok(cudaMemcpyAsync(m.ple_w.p, emb.data(), emb.size() * 4, cudaMemcpyHostToDevice, cs), "ple rows", err)) return false;
      }
      if (part & 2) {
        float* R = m.pend_R.as<float>();
        float* normalized = (float*) (m.ple_scratch.as<uint8_t>() + sk::ple_block_scratch_bytes());
        const bool batch = T > 1;   // ple_batch_kv (the BF16 key and value, native postops)
        if (batch) {
            sk::bf16_gemv_fp32_mmvf_multi(m.ple_w.as<float>(), N, m.plew.key_bf16, m.xn_w.as<float>(), HC * N, N, HC * N, T, cs);
            sk::ple_key_lora_rows(m.plew, m.ple_w.as<float>(), N, m.xn_w.as<float>(), HC * N, T, cs);
            sk::bf16_gemv_fp32_mmvf_multi(m.ple_w.as<float>(), N, m.plew.value_bf16, m.z_w.as<float>(), N, N, N, T, cs);
            sk::gr_write_multi(R, m.pend_bo.as<float>(), m.pend_inj.as<float>(), gs, R, T, cs);
        }
        for (int t = 0; t < T; ++t) {
            float* Rt = R + (size_t) t * (size_t) (HC * N);
            if (!batch) sk::gr_write(Rt, m.pend_bo.as<float>() + (size_t) t * (size_t) N, m.pend_inj.as<float>() + (size_t) t * (size_t) HC, gs, Rt, cs);
            sk::PleOut po;
            po.normalized = normalized;
            po.result = Rt;
            if (batch)
                sk::ple_block_projected(m.xn_w.as<float>() + (size_t) t * (size_t) (HC * N), m.z_w.as<float>() + (size_t) t * (size_t) N,
                                        Rt, m.ple_hist.as<float>(), m.plew, po, m.ple_scratch.p, cs);
            else
                sk::ple_block(m.ple_w.as<float>() + (size_t) t * (size_t) N, Rt, m.ple_hist.as<float>(), m.plew, po, m.ple_scratch.p, cs);
            sk::ple_history_advance(m.ple_hist.as<float>(), normalized, cs);
            // the history after each row, for a commit that keeps fewer rows (verify.cpp:1119)
            const size_t HS = (size_t) sk::NG_HIST * (size_t) sk::NG_HC_DIM * 4;
            if (T > 1 && !ok(cudaMemcpyAsync(m.hist_snap.as<uint8_t>() + (size_t) t * HS, m.ple_hist.p, HS, cudaMemcpyDeviceToDevice, cs), "PLE snapshot", err))
                return false;
        }
      }
    } catch (const std::exception& e) { err = std::string("replay PLE: ") + e.what(); return false; }
    m.fold_pending = false;
    return true;
}

// The output head over a window (verify.cpp:1868-1903): the final hyper-connection mix of each token's written
// residual in one read, then the head's GGUF blocks on the window's columns. logits: [T][n_vocab] on the host.
bool GpuLayerReplay::head_window(int T, float* logits, std::string& err, int part) {
    Impl& m = *p_;
    const int64_t N = m.g.n_embd, HC = m.g.hc, V = m.g.n_vocab;
    cudaStream_t cs = m.cs;
    try {
      if (part & 2) {
        const WeightRef *hn = m.wt.find("output_hc_norm.weight"), *hd = m.wt.find("output_hc_down.weight"),
                        *hu = m.wt.find("output_hc_up.weight");
        if (!hn || !hd || !hu) { err = "replay: an output_hc_* weight is missing"; return false; }
        sk::FusedGrArgs fa[sk::kFusedGrMaxT];
        for (int t = 0; t < T; ++t) {
            fa[t].R = m.sv_R.as<float>() + (size_t) t * (size_t) (HC * N);
            fa[t].R_out = m.sv_R.as<float>() + (size_t) t * (size_t) (HC * N);
            fa[t].apply = false;
            fa[t].w_norm = (const float*) hn->data; fa[t].w_down = (const uint16_t*) hd->data;
            fa[t].w_up = (const uint16_t*) hu->data; fa[t].eps = EPS;
            fa[t].lo = m.lo_w.as<float>() + (size_t) t * (size_t) m.g.hc_lr; fa[t].rs = m.rs_w.as<float>() + (size_t) t * (size_t) HC;
            fa[t].mixed = m.head_mixed_w.as<float>() + (size_t) t * (size_t) N;
        }
        if (!(m.gr_fast && (T == 1 ? gr_read_fast(fa[0], m.xn_w.as<float>(), cs) : gr_read_fast_multi(fa, T, m.xn_w.as<float>(), cs))))
            sk::fused_gr_read_multi(fa, T, m.xn_w.as<float>(), cs);
        const bool float_head = m.head.loaded() && m.head.type() == sk::kSharedBf16;   // BF16 rows: the float input
        if (!float_head) sk::native_quantize_q8_1(m.head_mixed_w.as<float>(), m.xq_w.p, (int) N, T, cs);
        const bool split = m.split_now(T);
        if (split && m.head_split_mode == 1) {   // QE_HEAD_SPLIT=1: the two-read head (the same bits in every kept row)
            split_head_logits(m.split_head, m.xq_w.p, T, m.head_logits.as<float>(), cs);
        } else if (float_head) {
            sk::bf16_gemv_fp32_mmvf_multi(m.head_mixed_w.as<float>(), N, (const uint16_t*) m.head.weights(), m.head_logits.as<float>(), V, N, V, T, cs);
        } else if (!m.head.loaded()) {
            split_head_dense(m.split_head, m.xq_w.p, T, m.head_logits.as<float>(), cs);
        } else if (sk::native_mmvq_il_supported(m.head.type(), T, (int) V)) {
            if (T >= 2) sk::native_q8_1_interleave(m.xq_w.p, m.xil_w.p, (int) N, T, cs);
            sk::native_mmvq_il(m.head.type(), m.head.weights(), m.xq_w.p, m.xil_w.p, m.head_logits.as<float>(), (int) N, (int) V, T, cs);
        } else {
            sk::native_mmvq(m.head.type(), m.head.weights(), m.xq_w.p, m.head_logits.as<float>(), (int) N, (int) V, T, cs);
        }
        if (split && m.head_split_mode == 2) {   // shadow: the dense logits stay; the split ones are checked against them
            split_head_logits(m.split_head, m.xq_w.p, T, m.split_logits.as<float>(), cs);
            split_head_compare(m.split_head, m.head_logits.as<float>(), m.split_logits.as<float>(), T, m.split_stats.as<int>(), cs);
        }
        if (m.head_picks) {
            if (sk::argmax_rows_wanted()) {
                sk::argmax_rows(m.head_logits.as<float>(), T, (int) V, m.hp_arg_scr.p, m.hp_ids, cs);
            } else {
                sk::SamplerParams sp;
                sp.greedy = true;
                sp.temperature = 0.0f;
                sk::sample_tokens(m.head_logits.as<float>(), T, (int) V, nullptr, 0, sp, m.hp_ids, cs);
            }
            sk::logits_nonfinite_rows(m.head_logits.as<float>(), T, (int) V, m.hp_flags, cs);
        }
      }
      if (part & 1) {
        // the picks land in mapped page-locked memory: no copy behind the adaptive tier's transfers
        if (m.head_picks) {
            if (!ok(cudaStreamSynchronize(cs), "head sync", err)) return false;
        } else if (!ok(cudaMemcpyAsync(logits, m.head_logits.p, (size_t) T * (size_t) V * 4, cudaMemcpyDeviceToHost, cs), "logits", err) ||
                   !ok(cudaStreamSynchronize(cs), "head sync", err)) {
            return false;
        }
      }
    } catch (const std::exception& e) { err = std::string("replay head: ") + e.what(); return false; }
    return true;
}

bool GpuLayerReplay::set_cell_positions(const std::vector<int32_t>* thw, std::string& err) {
    Impl& m = *p_;
    const size_t cells = (size_t) position_cells();
    std::string e;
    if (!m.mrope.p && !m.mrope.alloc(cells * 3 * 4, e)) { err = e; return false; }
    std::vector<int32_t> ident;
    if (thw == nullptr) {
        ident.resize(cells * 3);
        for (size_t c = 0; c < cells; ++c) ident[c * 3] = ident[c * 3 + 1] = ident[c * 3 + 2] = (int32_t) c;
        thw = &ident;
    }
    if (thw->size() != cells * 3) { err = "replay: the position table has the wrong size"; return false; }
    if (!ok(cudaMemcpyAsync(m.mrope.p, thw->data(), cells * 3 * 4, cudaMemcpyHostToDevice, m.cs), "positions", err) ||
        !ok(cudaStreamSynchronize(m.cs), "positions sync", err))
        return false;
    sk::mrope_table_set(m.mrope.as<int32_t>());
    return true;
}

int64_t GpuLayerReplay::position_cells() const { return p_->max_cells + 64; }

std::string GpuLayerReplay::profile_report() {
    if (p_->use.on() && !p_->use.save()) std::fprintf(stderr, "istos: QE_EXPERT_USE: %s cannot be written\n", p_->use.file.c_str());
    Impl& m = *p_;
    std::string pc;
    if (m.tile_stats.p != nullptr) {   // QE_QSA_TILES=shadow: the counts so far
        unsigned long long n[2] = {};
        if (cudaMemcpyAsync(n, m.tile_stats.p, sizeof n, cudaMemcpyDeviceToHost, m.cs) == cudaSuccess &&
            cudaStreamSynchronize(m.cs) == cudaSuccess)
            std::fprintf(stderr, "istos: block score tiles shadow: %llu scores compared, %llu differ\n", n[0], n[1]);
    }
    if (m.prof && m.pc_chunks > 0) {
        char b[1024];
        std::snprintf(b, sizeof b, "prompt chunks: %ld (%ld tokens) %.0f ms: expert reads %.0f, router syncs %.0f (of it reading "
                      "during the routing %.0f), staging syncs %.0f, end syncs %.0f, inputs %.0f (of it PLE rows %.0f); experts staged %ld, read by the workers %ld, "
                      "read during the routing %ld (used %ld), staging halves reused %ld; ", m.pc_chunks,
                      m.pc_tokens, m.pc_total * 1e3, m.pc_read * 1e3, m.pc_router * 1e3, m.pc_spec_s * 1e3, m.pc_stage * 1e3,
                      m.pc_end * 1e3, m.pc_inputs * 1e3, m.pc_ple * 1e3, m.pc_staged, m.pc_file, m.pc_spec_read, m.pc_spec_hit, m.pc_reuse);
        m.pc_reuse = 0;
        m.pc_spec_read = m.pc_spec_hit = 0;
        m.pc_spec_s = 0;
        pc = b;
        if (const std::string io = m.ple_table.io_report(); !io.empty()) pc += io + "; ";
        m.pc_total = m.pc_read = m.pc_router = m.pc_stage = m.pc_end = m.pc_inputs = m.pc_ple = 0;
        m.pc_chunks = m.pc_tokens = m.pc_staged = m.pc_file = 0;
    }
    if (m.jt.on) pc += m.jt.report();
    if (!m.prof || m.prof_tokens == 0) return pc;
    static const char* names[Impl::P_N] = {"embed+ple", "front", "decide", "cpu_experts", "blob_read", "gpu_queue", "back", "head"};
    double total = 0;
    for (double v : m.prof_s) total += v;
    char buf[480];
    std::snprintf(buf, sizeof buf, "profile(%d): %ld tokens in %ld windows, %.1f ms/token;", m.prof, m.prof_tokens, m.prof_windows,
                  total * 1000.0 / (double) m.prof_tokens);
    std::string s = pc + buf;
    if (m.prof_native_plans) {
        std::snprintf(buf, sizeof buf, " native host plans %llu (%s H2D copies each);",
                      (unsigned long long) m.prof_native_plans, "5");
        s += buf;
        m.prof_native_plans = 0;
    }
    for (int i = 0; i < Impl::P_N; ++i) {
        std::snprintf(buf, sizeof buf, " %s %.2f", names[i], m.prof_s[i] * 1000.0 / (double) m.prof_tokens);
        s += buf;
        m.prof_s[i] = 0;
    }
    std::snprintf(buf, sizeof buf, " (ms/token); per token: cpu jobs %.1f, of them read in place %.2f, pcie blobs %.1f",
                  (double) m.prof_cpu_jobs / (double) m.prof_tokens, (double) m.prof_cpu_miss.load() / (double) m.prof_tokens,
                  (double) m.prof_pcie / (double) m.prof_tokens);
    s += buf;
    // Nested layer calls are part of the enclosing graph. Count only top-level dispatches.
    s += m.graphs ? "; graph dispatch enabled" : "; graph dispatch disabled";
    long launches = m.part_graphs.launches, failed = m.part_graphs.failed;
    auto report_graph = [&](const char* kind, int width, GraphCounts& counts) {
        if (counts.launches || counts.failed || counts.warmup || counts.plain || counts.launch_failed) {
            std::snprintf(buf, sizeof buf, "; graphs %s T%d: warmup %ld, captures %ld, launches %ld, capture failures %ld, plain %ld, launch failures %ld",
                          kind, width, counts.warmup, counts.captures, counts.launches, counts.failed, counts.plain, counts.launch_failed);
            s += buf;
        }
        counts = {};
    };
    report_graph("parts", 0, m.part_graphs);   // all widths, including commits
    for (int kind = 0; kind < 4; ++kind)
        for (int t = 2; t <= Impl::kMaxWindow; ++t) {
            auto& counts = m.window_graphs[kind][t];
            launches += counts.launches;
            failed += counts.failed;
            report_graph(kind == 0 ? "layers" : kind == 1 ? "full" : kind == 2 ? "split" : "front", t, counts);
        }
    std::snprintf(buf, sizeof buf, "; graph launches %ld, sequences left plain %ld; cache swaps %ld (trellis layers %ld); entries gpu %lld pcie %lld cpu %lld skipped %lld; layer steps without the router wait %lld",
                  launches, failed, m.n_swaps, m.n_swaps_trellis, (long long) m.n_gpu, (long long) m.n_pcie, (long long) m.n_cpu, (long long) m.n_skip, (long long) m.n_fast);
    m.n_swaps = 0;
    m.n_swaps_trellis = 0;
    m.n_gpu = m.n_pcie = m.n_cpu = m.n_skip = m.n_fast = 0;
    s += buf;
    if (m.prof_whole > 0) {
        std::snprintf(buf, sizeof buf, "; steps queued whole %ld: the card waited %.0f us a step for the processor, in %.1f layers",
                      m.prof_whole, m.prof_waited * 1e6 / (double) m.prof_whole, (double) m.prof_waits / (double) m.prof_whole);
        s += buf;
        m.prof_whole = m.prof_waits = 0;
        m.prof_waited = 0;
    }
    if (m.slot_by_size && m.n_swaps_nofit > 0) { s += "; swaps without a fitting slot " + std::to_string(m.n_swaps_nofit); m.n_swaps_nofit = 0; }
    if (m.lru) {
        size_t nfree = 0;
        for (const auto& f : m.lru_free) nfree += f.size();
        std::snprintf(buf, sizeof buf, "; lru admissions %ld (%.2f GiB), to staging %ld, free slots %zu",
                      m.n_lru_admit, (double) m.lru_admit_bytes / 1073741824.0, m.n_lru_nofit, nfree);
        s += buf;
        if (m.vc_on) {
            std::snprintf(buf, sizeof buf, "; variable context: lent from cell %lld, slots carved %ld (%.2f GiB), reclaims %ld, dropped %ld",
                          (long long) m.vc_cur, m.n_vc_carve, (double) m.vc_carve_bytes / 1073741824.0, m.n_vc_reclaim, m.n_vc_drop);
            s += buf;
        }
        m.n_lru_admit = m.n_lru_nofit = 0;
        m.lru_admit_bytes = 0;
    }
    std::snprintf(buf, sizeof buf, "; cpu parts ms/token: before the pool %.2f, pool (stored) %.2f, unused %.2f (%.2f), pool (in place) %.2f, cpu rows/token %.1f, threads %d",
                  m.prof_cpu_part[0] * 1000.0 / (double) m.prof_tokens, m.prof_cpu_part[1] * 1000.0 / (double) m.prof_tokens,
                  m.prof_cpu_part[2] * 1000.0 / (double) m.prof_tokens, (double) m.prof_first_use / (double) m.prof_tokens, m.prof_cpu_part[3] * 1000.0 / (double) m.prof_tokens,
                  (double) m.prof_cpu_rows / (double) m.prof_tokens, m.cpu_threads);
    s += buf;
    std::snprintf(buf, sizeof buf, "; adaptive tier ms/token: round %.2f (of it staging %.2f), copy wait %.2f; newcomers read from the file %ld",
                  m.prof_adapt_round * 1000.0 / (double) m.prof_tokens, m.prof_adapt_get * 1000.0 / (double) m.prof_tokens,
                  m.prof_adapt_wait * 1000.0 / (double) m.prof_tokens, m.n_adapt_file);
    m.n_adapt_file = 0;
    s += buf;
    std::snprintf(buf, sizeof buf, "; duplicate swap buffers recycled %ld (%llu bytes)",
                  m.n_adapt_recycled, (unsigned long long) m.adapt_recycled_bytes);
    s += buf;
    m.n_adapt_recycled = 0;
    m.adapt_recycled_bytes = 0;
    m.prof_adapt_round = m.prof_adapt_get = m.prof_adapt_wait = 0;
    if (m.prof_gpu && m.gp_layers > 0) {
        std::snprintf(buf, sizeof buf, "; trellis gpu ms/token: front %.2f, cached kernels %.2f, copy wait %.2f, miss kernels %.2f, copies %.2f (%ld layer windows)",
                      m.gp_s[0] * 1000.0 / (double) m.prof_tokens, m.gp_s[1] * 1000.0 / (double) m.prof_tokens, m.gp_s[2] * 1000.0 / (double) m.prof_tokens,
                      m.gp_s[3] * 1000.0 / (double) m.prof_tokens, m.gp_s[4] * 1000.0 / (double) m.prof_tokens, m.gp_layers);
        s += buf;
        std::snprintf(buf, sizeof buf, "; trellis front split ms/token: router %.2f, host wake %.2f, shared %.2f, plan exposed %.2f; host sync-to-first-kernel %.2f",
                      m.gp_s[5] * 1000.0 / (double) m.prof_tokens, m.gp_s[6] * 1000.0 / (double) m.prof_tokens, m.gp_s[7] * 1000.0 / (double) m.prof_tokens,
                      m.gp_s[8] * 1000.0 / (double) m.prof_tokens, m.prof_tr_plan * 1000.0 / (double) m.prof_tokens);
        s += buf;
        m.prof_tr_plan = 0.0;
        for (double& v : m.gp_s) v = 0;
        m.gp_layers = 0;
    }
    if (m.la.on) {
        std::snprintf(buf, sizeof buf, "; lookahead: submits %ld (skipped busy %ld), predicted %ld, read %ld (slots full %ld), hits %ld, waited %ld (%.2f ms/token), late %ld, busy %.2f ms/token, demand reads %ld (early %ld), PCIe from slots %ld",
                      m.la.n_sub.exchange(0), m.la.n_skip.exchange(0), m.la.n_pred.exchange(0), m.la.n_read.exchange(0), m.la.n_full.exchange(0),
                      m.la.n_hit.exchange(0), m.la.n_wait.exchange(0), (double) m.la.wait_us_sum.exchange(0) / 1000.0 / (double) m.prof_tokens,
                      m.la.n_late.exchange(0), (double) m.la.busy_us.exchange(0) / 1000.0 / (double) m.prof_tokens, m.la.n_demand.exchange(0), m.la.n_early.exchange(0), m.la.n_pchit.exchange(0));
        s += buf;
    }
    for (double& v : m.prof_cpu_part) v = 0;
    m.prof_first_use = 0;
    m.prof_cpu_rows = 0;
    m.prof_windows = m.prof_tokens = m.prof_cpu_jobs = m.prof_pcie = 0;
    m.prof_cpu_miss.store(0);
    return s;
}

// A whole step's position tables: into the page-locked image of its inputs, a single token's into buffers of its own.
bool GpuLayerReplay::step_tables(int64_t pos0, int T, std::string& err) {
    return T == 1 ? p_->one_inputs(pos0, err) : window_tables(pos0, T, err, p_->win_in_h);
}
// That image to the card: the tables, then the PLE's rows (a single token's tables have gone already).
bool GpuLayerReplay::send_inputs(int T, std::string& err) {
    Impl& m = *p_;
    const size_t from = T == 1 ? m.ple_in_off : 0, to = m.ple_in_off + (size_t) T * (size_t) m.g.n_embd * 4;
    return ok(cudaMemcpyAsync(m.win_in.as<uint8_t>() + from, m.win_in_h + from, to - from, cudaMemcpyHostToDevice, m.cs), "window inputs", err);
}

// The processor's side of a layer of a step that runs by itself: as soon as the card has chosen the layer's experts, the rows
// of those it does not hold are computed and the layer's gate is opened.
bool GpuLayerReplay::serve_layer(int l, int T, std::string& err) {
    Impl& m = *p_;
    const int n = T * StepGates::kPicks;
    const auto until = [&](auto there) {
        if (StepGates::wait(there, [&] {
                const cudaError_t e = cudaStreamQuery(m.cs);
                if (e != cudaErrorNotReady && e != cudaSuccess) err = std::string("replay: the step stopped on the card: ") + cudaGetErrorString(e);
                return e == cudaErrorNotReady;
            }))
            return true;
        if (err.empty()) err = "replay layer " + std::to_string(l) + ": the card ended the step before this layer";
        return false;
    };
    if (!until([&] { return m.gates.routed(l, T); })) return false;
    m.tick(Impl::P_FRONT);
    int32_t ids[Impl::kMaxWindow * StepGates::kPicks];
    int kind[Impl::kMaxWindow * 16];
    m.gates.chosen(l, T, ids);
    decide(l, ids, T, kind);
    if (m.routes.on) m.routes.decided(l, kind);
    if (m.use.on()) m.use.wrote(l, ids, n);
    unsigned long long mine = 0;   // the entries the processor computes
    for (int i = 0; i < n; ++i) mine |= (unsigned long long) (kind[i] == -1) << i;
    if (mine != 0 && !until([&] { return m.gates.sent(l); })) return false;
    m.tick(Impl::P_DECIDE);
    if (!cpu_rows(l, ids, kind, m.ahead_x + (size_t) l * (size_t) (Impl::kMaxWindow * m.g.n_embd), T, m.rows_h, err)) return false;
    m.gates.open(l, mine);
    m.tick(Impl::P_CPU);
    if (!m.roll_send(err, true)) return false;   // the layer before this one: its kernels have run
    m.roll_next = l;
    m.tick(Impl::P_GPUQ);
    return true;
}

// A decode step of a split model, queued whole (QE_SPLIT_AHEAD, step_gates.hpp). 1: done, 0: it could not be recorded and
// the caller goes layer by layer, -1: failed.
int GpuLayerReplay::split_ahead(const int32_t* tokens, int64_t pos0, int T, float* logits, std::string& err) {
    Impl& m = *p_;
    const int pieces = m.pieces();
    const auto slot = [&](int p) -> Impl::LayerState::GraphSlot& {
        return m.ahead_g[(size_t) (p == pieces - 1 && m.split_now(T) ? pieces : p)][(size_t) T];
    };
    if (!step_tables(pos0, T, err)) return -1;   // before a recording, which must copy no host memory
    for (int p = 0; p < pieces; ++p) {
        const bool known = slot(p).failed;
        if (m.ahead_graph(slot(p), [&] {
                m.fold_pending = true;   // (what a layer leaves; the embedding and the PLE leave a complete residual)
                if (p == 0 && !embed_window(tokens, T, err, nullptr, 2)) return false;
                if (p == 1 && !ple_window(tokens, nullptr, T, err, 2)) return false;
                for (int l = m.piece_start(p); l < m.piece_start(p + 1); ++l)
                    if (!step_window(l, nullptr, pos0, T, nullptr, err)) return false;
                return p < pieces - 1 || head_window(T, logits, err, 2);
            }))
            continue;
        if (!known) std::fprintf(stderr, "istos: a step of %d tokens could not be queued whole (%s): layer by layer\n", T, err.c_str());
        m.wtab_pos0 = -1;   // the position tables are in the host's block only
        err.clear();
        return 0;
    }
    int next = 0;   // the piece to launch
    const auto launch = [&] {
        if (next == 1) {   // the PLE's table rows, and with them the position tables
            uint32_t rows[Impl::kMaxWindow * sk::PLE_N_HEADS];
            if (!ple_window(tokens, rows, T, err, 1, m.win_in_h) || !send_inputs(T, err)) return false;
        }
        m.tick(Impl::P_EMBED);
        if (!ok(cudaGraphLaunch(slot(next).exec, m.cs), "split step", err)) return false;
        (void) cudaStreamQuery(m.cs);   // WDDM: hand it to the GPU now, not with the next launch
        ++next;
        m.tick(Impl::P_BACK);
        return true;
    };
    // The host stays ahead of the card with the pieces and serves its gates in between.
    const auto run = [&] {
        if (!embed_window(tokens, T, err, nullptr, 1)) return false;
        for (int l = 0; l < (int) m.g.n_layers; ++l) {
            while (next < pieces && (m.piece_start(next) <= l || !m.gates.routed(l, T)))
                if (!launch()) return false;
            if (!serve_layer(l, T, err)) return false;
        }
        return true;
    };
    m.gates.reset();
    // (then the host state the calls set while they ran: a launched graph did not run them)
    m.win_open = true;
    m.win_T = T;
    m.win_pos0 = pos0;
    m.fold_pending = true;
    {
        struct Served {   // whatever ends the host's part early, an exception too: no kernel waits on, and none is left running
            Impl& m;
            bool all = false;
            ~Served() {
                if (all) return;
                m.ahead_off = true;
                m.gates.give_up();
                (void) cudaStreamSynchronize(m.cs);
            }
        } served{m};
        served.all = run();
        if (!served.all) return -1;
    }
    if (!head_window(T, logits, err, 1)) return -1;
    m.tick(Impl::P_HEAD);
    if (m.prof) {
        ++m.prof_whole;
        for (int l = 0; l < (int) m.g.n_layers; ++l)
            if (const int32_t ns = m.gates.waited_ns(l); ns > 0) {
                ++m.prof_waits;
                m.prof_waited += ns * 1e-9;
            }
    }
    if (m.gates.gave_up()) {
        m.stalled = true;
        m.ahead_pause.begin();
        m.ahead_said = false;   // (the log says when steps are queued whole again)
        err = "the processor was held up for more than a second while the card waited for it; this reply is lost, the next " +
              std::to_string(m.ahead_pause.left) + " steps go layer by layer";
        return -1;
    }
    if (const int l = m.gates.differ(); l >= 0) {
        m.ahead_off = true;
        err = "replay layer " + std::to_string(l) + ": the processor and the card disagree about which experts the card has";
        return -1;
    }
    if (!m.ahead_said) {
        m.ahead_said = true;
        std::fprintf(stderr, "istos: decode steps are queued whole; the processor computes the experts that are not on the card\n");
    }
    return 1;
}

bool GpuLayerReplay::forward_window(const int32_t* tokens, int64_t pos0, int T, float* logits, const std::vector<int>& cap_layers,
                                    std::vector<std::vector<float>>* cap, std::string& err, const float* const* embd_rows,
                                    std::vector<std::vector<float>>* mid) {
    Impl& m = *p_;
    RoutingRecord::Window routing_of{m.routes};
    if (!m.cfg.full_model) { err = "replay: not created with the full model"; return false; }
    if (T < 1 || T > Impl::kMaxWindow) { err = "replay: window size"; return false; }
    const size_t keeps = cap != nullptr ? cap_layers.size() : 0, rows = (size_t) T * (size_t) (m.g.hc * m.g.n_embd);   // rows: floats of one layer
    if (mid != nullptr && cap == nullptr) { err = "replay: the residual between mixer and experts is kept beside the one after the layer only"; return false; }
    if (keeps > 0 && (cap->size() < keeps || (mid != nullptr && mid->size() < keeps))) { err = "replay: no place for every layer to keep"; return false; }
    for (size_t j = 0; j < keeps; ++j) {
        if (cap_layers[j] < 0 || cap_layers[j] >= (int) m.g.n_layers) { err = "replay: no layer " + std::to_string(cap_layers[j]) + " to keep"; return false; }
        if (mid != nullptr && sk::rlora().covers(cap_layers[j])) { err = "replay: no residual between mixer and experts at a layer with an adapter"; return false; }
    }
    if (!m.apply_pending(err)) return false;
    m.roll_begin();
    if (m.ram_adapt && !m.ram_tick(err)) return false;
    if (pos0 < 0 || pos0 + T > m.max_cells) { err = "replay: position outside the capacity"; return false; }
    if (!m.win_open && !m.vc_ensure(pos0 + T, err)) return false;
    if (m.trace) {   // (flushed each window: the server stops the engine without its destructor)
        std::fflush(m.trace);
        std::fprintf(m.trace, "W,%ld,%lld,%d\n", ++m.trace_win, (long long) pos0, T);
    }
    if (m.prof) { m.prof_t = std::chrono::steady_clock::now(); ++m.prof_windows; m.prof_tokens += T; }
    if (m.win_open) { err = "replay: the last window was not committed"; return false; }
    m.win_ple = false;
    m.win_full = false;
    if (m.head_pending || m.tail_pending) { err = "replay: the last window's deferred tail was not read"; return false; }
    if (keeps > 0 && !m.resid_room(keeps * rows * (mid != nullptr ? 2 : 1), err)) return false;
    if (m.routes.on) m.routes.begin(T);
    expect(tokens, T);
    uint32_t ple_rows[Impl::kMaxWindow * sk::PLE_N_HEADS];
    if (cap == nullptr && m.full_ok(T, embd_rows)) {
        // the device work of the window as one graph after the host's (full_g), or as two with the host's work beside
        // the first (front_g)
        const auto run = [&](Impl::WindowPart part, auto&& calls) {
            if (m.window_run(T, part, err, calls)) return true;
            if (err.empty()) err = "replay: the window's full graph failed";
            return false;
        };
        const auto first = [&]() -> bool {
            return embed_window(tokens, T, err, nullptr, 2) && step_window(0, nullptr, pos0, T, nullptr, err);
        };
        const auto rest = [&]() -> bool {
            if (!ple_window(tokens, ple_rows, T, err, 2)) return false;
            for (int k = 1; k < (int) m.g.n_layers; ++k)
                if (!step_window(k, nullptr, pos0, T, nullptr, err)) return false;
            return head_window(T, logits, err, 2);
        };
        uint8_t* const block = m.win_in_h;
        if (!embed_window(tokens, T, err, nullptr, 1)) return false;
        if (block != nullptr) {
            if (!run(Impl::WindowPart::Front, first)) return false;
            (void) cudaStreamQuery(m.cs);   // WDDM: hand layer 0 to the GPU now, not with the next launch
            if (!ple_window(tokens, ple_rows, T, err, 1, block) || !step_tables(pos0, T, err) || !send_inputs(T, err) ||
                !run(Impl::WindowPart::Rest, rest))
                return false;
        } else if (!ple_window(tokens, ple_rows, T, err, 1) || !window_tables(pos0, T, err) ||
                   !run(Impl::WindowPart::Full, [&]() -> bool { return first() && rest(); })) {
            return false;
        }
        // the host state the calls set while they ran (a launched graph did not run them)
        m.win_open = true;
        m.win_T = T;
        m.win_pos0 = pos0;
        m.tick(Impl::P_FRONT);
        m.win_full = true;
        if (m.defer_head_wait && m.defer_commit && m.mtp) {
            // no wait: fused_tail queues the accept, the commit and the draft behind the window (and starts the
            // adaptive round, fenced behind it); fused_tail_read waits once
            m.head_pending = true;
            return routing_of.through = true;
        }
        const bool okh = head_window(T, logits, err, 1);
        m.tick(Impl::P_HEAD);
        if (okh) { m.gp_collect(); m.jt.collect(); }
        if (okh && !m.defer_commit && !commit(T, err)) return false;
        if (okh && m.cfg.adapt_every > 0 && !m.gpu_set.empty() && m.as != nullptr &&
            ++m.adapt_windows % m.cfg.adapt_every == 0 && !m.adapt_round(err))
            return false;
        return routing_of.through = okh;
    }
    const int ahead = cap == nullptr && m.ahead_ok(T, embd_rows) ? split_ahead(tokens, pos0, T, logits, err) : 0;
    if (ahead < 0 || (ahead == 0 && !embed_window(tokens, T, err, embd_rows))) return false;
    m.tick(Impl::P_EMBED);
    for (int l = 0; ahead == 0 && l < (int) m.g.n_layers; ++l) {
        if (l == 1) {
            if (!ple_window(tokens, ple_rows, T, err)) return false;
            m.tick(Impl::P_EMBED);
        }
        if (l == 1 && cap == nullptr && m.whole_ok(T)) {
            // layers 1..n-1 in one graph (QE_WIN_WHOLE). Their position tables first: a capture copies no host memory
            if (!window_tables(pos0, T, err)) return false;
            if (!m.window_run(T, Impl::WindowPart::Layers, err, [&]() -> bool {
                for (int k = 1; k < (int) m.g.n_layers; ++k)
                    if (!step_window(k, nullptr, pos0, T, nullptr, err)) return false;
                return true;
            })) {
                if (err.empty()) err = "replay: the window's layer graph failed";
                return false;
            }
            break;
        }
        if (!step_window(l, nullptr, pos0, T, nullptr, err)) return false;
        for (size_t j = 0; j < keeps; ++j) {
            float* const after = m.resid_d.as<float>() + j * rows;
            if (cap_layers[j] == l && !m.resid_keep(l, T, after, mid != nullptr ? after + keeps * rows : nullptr, err)) return false;
        }
        m.roll_next = l;
    }
    if (keeps > 0 && !ok(cudaMemcpyAsync(m.resid_h, m.resid_d.p, keeps * rows * (mid != nullptr ? 8 : 4), cudaMemcpyDeviceToHost, m.cs), "residuals", err))
        return false;
    const bool okh = ahead > 0 || head_window(T, logits, err);
    m.tick(Impl::P_HEAD);
    if (okh) { m.gp_collect(); m.jt.collect(); }
    for (size_t j = 0; j < keeps && okh; ++j) {
        const float* const from = m.resid_h + j * rows;
        (*cap)[j].insert((*cap)[j].end(), from, from + rows);
        if (mid != nullptr) (*mid)[j].insert((*mid)[j].end(), from + keeps * rows, from + (keeps + 1) * rows);
    }
    if (okh && !m.defer_commit && !commit(T, err)) return false;
    // the round after the window, its copies landing while the caller commits and drafts (Strata: beside the commit)
    if (okh && m.cfg.adapt_every > 0 && !m.gpu_set.empty() && m.as != nullptr &&
        ++m.adapt_windows % m.cfg.adapt_every == 0 && !m.adapt_round(err))
        return false;
    return routing_of.through = okh;
}

bool GpuLayerReplay::watch_window(const int32_t* tokens, int64_t pos0, int T, float* logits, hooks::Watcher& w, std::string& err) {
    Impl& m = *p_;
    if (!m.cfg.full_model) { err = "replay: not created with the full model"; return false; }
    if (T < 1 || T > Impl::kMaxWindow) { err = "replay: window size"; return false; }
    if (m.win_open || m.head_pending || m.tail_pending) { err = "replay: the last window was not finished"; return false; }
    if (m.head_picks || m.routes.on) { err = "replay: a watched window keeps its scores and no routing record"; return false; }
    const int layers = (int) m.g.n_layers, first = (int) w.first_layer;
    if (first >= layers) { err = "replay: no such layer to start from"; return false; }
    for (int l = 0; l < layers; ++l)
        if (sk::rlora().covers(l)) { err = "replay: a model with an adapter cannot be watched"; return false; }
    if (!m.apply_pending(err)) return false;
    if (pos0 < 0 || pos0 + T > m.max_cells) { err = "replay: position outside the capacity"; return false; }
    if (!m.vc_ensure(pos0 + T, err)) return false;
    const size_t floats = (size_t) T * (size_t) (m.g.hc * m.g.n_embd);
    if (!m.resid_room(floats, err)) return false;
    struct Watching {
        Impl& m;
        const bool graphs;
        Watching(Impl& of, hooks::Watcher& w) : m(of), graphs(of.graphs) { m.graphs = false; m.watch = &w; }
        ~Watching() { m.graphs = graphs; m.watch = nullptr; }
    } watching(m, w);
    m.win_ple = false;
    m.win_full = false;
    uint32_t ple_rows[Impl::kMaxWindow * sk::PLE_N_HEADS];
    const auto put = [&](void* to) {   // resid_h, which the next layer will write again
        return ok(cudaMemcpyAsync(to, m.resid_h, floats * 4, cudaMemcpyHostToDevice, m.cs), "watched residual in", err) &&
               ok(cudaStreamSynchronize(m.cs), "watch sync", err);
    };
    if (first == 0) {
        if (!embed_window(tokens, T, err, nullptr)) return false;
    } else {
        std::memcpy(m.resid_h, w.before((uint32_t) pos0), floats * 4);
        if (!put(m.pend_R.p)) return false;
        m.fold_pending = false;
    }
    for (int l = first; l < layers; ++l) {
        // ple_window adds what the layer before left pending, and here the residual already holds that.
        if (l == 1 && (!ok(cudaMemsetAsync(m.pend_bo.p, 0, (size_t) T * (size_t) m.g.n_embd * 4, m.cs), "watched pending", err) ||
                       !ple_window(tokens, ple_rows, T, err)))
            return false;
        if (!step_window(l, nullptr, pos0, T, nullptr, err) || !m.resid_keep(l, T, m.resid_d.as<float>(), nullptr, err)) return false;
        void* const next = l == layers - 1 ? m.sv_R.p : m.pend_R.p;   // the head reads the one, the next layer the other
        if (!m.dcopy({{next, m.resid_d.p, (int64_t) floats}}, "residual", err)) return false;
        m.fold_pending = false;
        if (!w.sees_state((uint32_t) l)) continue;
        if (!ok(cudaMemcpyAsync(m.resid_h, m.resid_d.p, floats * 4, cudaMemcpyDeviceToHost, m.cs), "watched residual", err) ||
            !ok(cudaStreamSynchronize(m.cs), "watch sync", err))
            return false;
        if (w.state((uint32_t) l, m.resid_h, (uint32_t) T, (uint32_t) pos0) && !put(next)) return false;
    }
    return head_window(T, logits, err) && commit(T, err);
}

int64_t GpuLayerReplay::n_vocab() const { return p_->g.n_vocab; }

bool GpuLayerReplay::keep_routing(bool on, std::string& err) {
    Impl& m = *p_;
    if (on == m.routes.on) return true;
    if (!m.cfg.full_model) { err = "replay: the routing is kept for the whole model only"; return false; }
    if (m.head_pending || m.tail_pending) { err = "replay: the last window's deferred tail was not read"; return false; }
    if (on && m.routes.host == nullptr) {
        RoutingRecord r;
        r.shape((int) m.g.n_layers, Impl::kMaxWindow, (int) m.g.n_expert_used);
        void *host = nullptr, *card = nullptr;
        if (cudaHostAlloc(&host, r.bytes(), cudaHostAllocMapped) != cudaSuccess || cudaHostGetDevicePointer(&card, host, 0) != cudaSuccess) {
            (void) cudaGetLastError();
            if (host != nullptr) cudaFreeHost(host);
            err = "replay: no page-locked memory for the routing";
            return false;
        }
        std::memset(host, 0, r.bytes());
        r.place(host, card);
        m.routes = std::move(r);
    }
    m.drop_graphs();   // the recorded steps have the other router launches
    m.routes.on = on;
    m.routes.last = {};
    return true;
}

StepRouting GpuLayerReplay::routing() const { return p_->routes.last; }

void GpuLayerReplay::set_head_split(int k) {
    Impl& m = *p_;
    const int kk = m.head_split_mode != 0 ? std::max(0, std::min(k, 20)) : 0;
    if (kk == 0 && m.head_split_k != 0 && m.head_split_mode == 2) {   // the shadow counts so far
        int st[kShadowStats] = {};
        if (cudaMemcpyAsync(st, m.split_stats.p, sizeof st, cudaMemcpyDeviceToHost, m.cs) == cudaSuccess &&
            cudaStreamSynchronize(m.cs) == cudaSuccess) {
            if (st[0] > m.split_reported)
                std::fprintf(stderr, "istos: head split shadow: %d windows, %.3f%% of rows kept, %d kept scores differ, "
                             "%d rows missed, worst window %.2f%% kept, %d windows over 10%%\n",
                             st[0], 100.0 * (double) st[1] / ((double) st[0] * (double) m.g.n_vocab), st[2], st[3],
                             100.0 * (double) st[4] / (double) m.g.n_vocab, st[5]);
            m.split_reported = st[0];
        } else {
            (void) cudaGetLastError();
        }
    }
    if (kk > 0 && kk != m.head_split_k) split_head_set_k(m.split_head, kk, m.cs);   // (the kernels read it on the device)
    m.head_split_k = kk;
}

bool GpuLayerReplay::set_head_picks(bool on, std::string& err) {
    Impl& m = *p_;
    if (on && m.hp_ids == nullptr) {
        const size_t MT = (size_t) Impl::kMaxWindow;
        if (!m.hp_ids_d.alloc(MT * 4, err) || !m.hp_arg_scr.alloc((size_t) sk::argmax_rows_scratch_bytes((int) MT), err) ||
            !ok(cudaMemset(m.hp_arg_scr.p, 0, (size_t) sk::argmax_rows_scratch_bytes((int) MT)), "pick scratch", err))
            return false;
        if (cudaHostAlloc((void**) &m.hp_ids, MT * 4, cudaHostAllocMapped) != cudaSuccess ||
            cudaHostAlloc((void**) &m.hp_flags, MT * (size_t) sk::kNonfiniteBlocks * 4, cudaHostAllocMapped) != cudaSuccess) {
            err = "replay: no page-locked memory for the head picks";
            return false;
        }
    }
    m.head_picks = on;
    return true;
}

int32_t GpuLayerReplay::head_pick(int t) const { return ((volatile int32_t*) p_->hp_ids)[t]; }

bool GpuLayerReplay::head_row_finite(int t) const {
    for (int b = 0; b < sk::kNonfiniteBlocks; ++b)
        if (p_->hp_flags[(size_t) t * sk::kNonfiniteBlocks + (size_t) b] != 0) return false;
    return true;
}

int GpuLayerReplay::adapter_upload(const std::vector<float>& a, const std::vector<float>& b, int n, int rank, int layer,
                                   float scale, std::string& err) {
    Impl& m = *p_;
    auto slot = std::make_unique<sk::RloraSlot>();
    if (!sk::rlora_slot_upload(a, b, n, rank, layer, scale, *slot, err)) return -1;
    for (size_t i = 0; i < m.adapters.size(); ++i)
        if (!m.adapters[i]) { m.adapters[i] = std::move(slot); return (int) i; }
    m.adapters.push_back(std::move(slot));
    return (int) m.adapters.size() - 1;
}

void GpuLayerReplay::adapter_free(int handle) {
    Impl& m = *p_;
    if (handle < 0 || (size_t) handle >= m.adapters.size() || !m.adapters[(size_t) handle]) return;
    std::string e;
    // This deactivates whichever slot is active, and a graph captured with this slot active would launch its branch
    // on freed memory: the graphs go here, since the next activation of "none" may now keep them.
    m.drop_graphs();
    m.adapter_on = sk::rlora_activate(nullptr, e) ? -1 : Impl::kAdapterUnknown;
    sk::rlora_slot_free(*m.adapters[(size_t) handle]);
    m.adapters[(size_t) handle].reset();
}

bool GpuLayerReplay::adapter_activate(int handle, std::string& err) {
    Impl& m = *p_;
    if (handle < 0) handle = -1;
    if (handle >= 0 && ((size_t) handle >= m.adapters.size() || !m.adapters[(size_t) handle])) { err = "adapter: no such slot"; return false; }
    // The backend activates its request's adapter (or none) on every request. When that slot is already the active
    // one, no layer's write changes and the captured graphs stay. Dropping them on every request made each request
    // run its graphs plain twice and capture them again; since f78afa5 that includes the split-head window graphs.
    if (handle == m.adapter_on) return true;
    m.drop_graphs();   // a residual branch changes a layer's write (and what the next layer folds)
    m.adapter_on = Impl::kAdapterUnknown;
    if (!sk::rlora_activate(handle < 0 ? nullptr : m.adapters[(size_t) handle].get(), err)) return false;
    m.adapter_on = handle;
    return true;
}

bool GpuLayerReplay::pick_rows(int T, const PickSpec& spec, const std::vector<int32_t>& history, const int32_t* window, int32_t* out,
                               std::string& err, bool wait) {
    Impl& m = *p_;
    const int64_t V = m.g.n_vocab;
    constexpr int kPenaltyWindowCap = 4096;
    if (T < 1 || T > Impl::kMaxWindow) { err = "replay: pick_rows window out of range"; return false; }
    cudaStream_t cs = m.cs;
    try {
        std::string e;
        if (!m.pick_rows_out.p && !m.pick_rows_out.alloc((size_t) Impl::kMaxWindow * 4, e)) { err = e; return false; }
        sk::SamplerParams sp;
        sp.greedy = spec.greedy;
        sp.temperature = spec.temperature;
        sp.top_p = spec.top_p;
        sp.top_k = spec.top_k;
        sp.min_p = std::max(0.0f, std::min(1.0f, spec.min_p));
        sp.penalty_last_n = std::max(spec.penalty_last_n, 0);
        sp.penalty_repeat = spec.penalty_repeat;
        sp.penalty_freq = spec.penalty_freq;
        sp.penalty_present = spec.penalty_present;
        sp.seed = spec.seed;
        sp.counter = spec.counter;
        if (spec.logit_bias != nullptr && !spec.logit_bias->empty()) {
            if (spec.logit_bias->size() != (size_t) V) { err = "logit_bias vocabulary size mismatch"; return false; }
            if (*spec.logit_bias != m.pick_bias_host) {
                if (!m.pick_bias.p && !m.pick_bias.alloc((size_t) V * 4, e)) { err = e; return false; }
                if (!ok(cudaMemcpyAsync(m.pick_bias.p, spec.logit_bias->data(), (size_t) V * 4, cudaMemcpyHostToDevice, cs), "logit bias", err)) return false;
                m.pick_bias_host = *spec.logit_bias;
            }
            sp.logit_bias = m.pick_bias.as<float>();
        }
        const int h = std::min(sp.penalty_last_n, kPenaltyWindowCap);
        const int32_t* hist_dev = nullptr;
        if (h > 0) {   // row t: the last h tokens of history + window[0..t], -1 in the unused front slots
            if (!m.pick_rows_hist.p && !m.pick_rows_hist.alloc((size_t) Impl::kMaxWindow * (size_t) kPenaltyWindowCap * 4, e)) { err = e; return false; }
            m.pick_rows_h.assign((size_t) T * (size_t) h, -1);
            for (int t = 0; t < T; ++t) {
                const size_t len = history.size() + (size_t) (t + 1);   // the row's sequence length
                const int take = (int) std::min<size_t>((size_t) h, len);
                int32_t* rowv = m.pick_rows_h.data() + (size_t) t * (size_t) h;
                for (int j = 0; j < take; ++j) {
                    const size_t idx = len - (size_t) take + (size_t) j;   // index into history ++ window[0..t]
                    rowv[(size_t) (h - take + j)] = idx < history.size() ? history[idx] : window[idx - history.size()];
                }
            }
            if (!ok(cudaMemcpyAsync(m.pick_rows_hist.p, m.pick_rows_h.data(), (size_t) T * (size_t) h * 4, cudaMemcpyHostToDevice, cs), "history rows", err))
                return false;
            hist_dev = m.pick_rows_hist.as<int32_t>();
        }
        sk::sample_tokens(m.head_logits.as<float>(), T, (int) V, hist_dev, h, sp, m.pick_rows_out.as<int>(), cs);
        if (!wait) return true;   // fused_tail reads them on the device
        if (!ok(cudaMemcpyAsync(out, m.pick_rows_out.p, (size_t) T * 4, cudaMemcpyDeviceToHost, cs), "picks", err) ||
            !ok(cudaStreamSynchronize(cs), "picks sync", err))
            return false;
    } catch (const std::exception& e) { err = std::string("replay sampler: ") + e.what(); return false; }
    return true;
}

// Strata's per-request head sampling (verify.cpp:2547-2573, generate.cpp:12393-12431): the same kernel on the row,
// the draw's counter the row's position, the penalty window the tokens up to and including that position.
bool GpuLayerReplay::pick(int row, const PickSpec& spec, const std::vector<int32_t>& history, int32_t& token, std::string& err) {
    Impl& m = *p_;
    const int64_t V = m.g.n_vocab;
    constexpr int kPenaltyWindowCap = 4096;
    cudaStream_t cs = m.cs;
    try {
        std::string e;
        if (!m.pick_out.p && (!m.pick_out.alloc(4, e) || !m.pick_hist.alloc((size_t) kPenaltyWindowCap * 4, e))) { err = e; return false; }
        sk::SamplerParams sp;
        sp.greedy = spec.greedy;
        sp.temperature = spec.temperature;
        sp.top_p = spec.top_p;
        sp.top_k = spec.top_k;
        sp.min_p = std::max(0.0f, std::min(1.0f, spec.min_p));
        sp.penalty_last_n = std::max(spec.penalty_last_n, 0);
        sp.penalty_repeat = spec.penalty_repeat;
        sp.penalty_freq = spec.penalty_freq;
        sp.penalty_present = spec.penalty_present;
        sp.seed = spec.seed;
        sp.counter = spec.counter;
        if (spec.logit_bias != nullptr && !spec.logit_bias->empty()) {
            if (spec.logit_bias->size() != (size_t) V) { err = "logit_bias vocabulary size mismatch"; return false; }
            if (*spec.logit_bias != m.pick_bias_host) {
                if (!m.pick_bias.p && !m.pick_bias.alloc((size_t) V * 4, e)) { err = e; return false; }
                if (!ok(cudaMemcpyAsync(m.pick_bias.p, spec.logit_bias->data(), (size_t) V * 4, cudaMemcpyHostToDevice, cs), "logit bias", err)) return false;
                m.pick_bias_host = *spec.logit_bias;
            }
            sp.logit_bias = m.pick_bias.as<float>();
        }
        const int h = std::min(sp.penalty_last_n, kPenaltyWindowCap);
        const int32_t* hist_dev = nullptr;
        if (h > 0) {   // penalty_rows for one row: the last h tokens, -1 in the unused front slots
            std::vector<int32_t> rowv((size_t) h, -1);
            const int take = (int) std::min<size_t>((size_t) h, history.size());
            for (int j = 0; j < take; ++j) rowv[(size_t) (h - take + j)] = history[history.size() - (size_t) take + (size_t) j];
            if (!ok(cudaMemcpyAsync(m.pick_hist.p, rowv.data(), (size_t) h * 4, cudaMemcpyHostToDevice, cs), "history", err)) return false;
            hist_dev = m.pick_hist.as<int32_t>();
        }
        sk::sample_tokens(m.head_logits.as<float>() + (size_t) row * (size_t) V, 1, (int) V, hist_dev, h, sp, m.pick_out.as<int>(), cs);
        if (!ok(cudaMemcpyAsync(&token, m.pick_out.p, 4, cudaMemcpyDeviceToHost, cs), "pick", err) ||
            !ok(cudaStreamSynchronize(cs), "pick sync", err))
            return false;
    } catch (const std::exception& e) { err = std::string("replay sampler: ") + e.what(); return false; }
    return true;
}

bool GpuLayerReplay::step(int l, const float* in, int64_t pos, float* out, std::string& err) {
    return step_window(l, in, pos, 1, out, err);
}

// QE_TRACE_EXPERTS: layer l's router weights for the window, read back after a stream sync and written as the
// trace's R line (nothing without the trace file).
bool GpuLayerReplay::Impl::step_trace_weights(Impl& m, int l, int T, cudaStream_t cs, std::string& err) {
    const int64_t K = m.g.n_expert_used;
    const int n = (int) (T * K);
    if (m.trace) {   // the router weights (sv_w for a window of 2+ tokens, w for one token: front and the window router)
        std::vector<float> rw((size_t) n);
        const float* src = T > 1 ? m.sv_w.as<float>() : m.w.as<float>();
        if (!ok(cudaMemcpyAsync(rw.data(), src, (size_t) n * 4, cudaMemcpyDeviceToHost, cs), "trace weights", err) ||
            !ok(cudaStreamSynchronize(cs), "trace weights", err))
            return false;
        std::fprintf(m.trace, "R,%ld,%d,", m.trace_win, l);
        for (int i = 0; i < n; ++i) std::fprintf(m.trace, "%.5g%s", rw[(size_t) i], i + 1 < n ? ";" : "\n");
    }
    return true;
}

// The diagnostic switches on the window's expert plan, after decide(): QE_EXPERT_F64 and QE_REPLAY_FLIP override
// who computes entries, QE_REPLAY_DEBUG prints the plan (stderr). Host only; nothing can fail.
void GpuLayerReplay::Impl::step_plan_diagnostics(Impl& m, int l, const std::vector<int32_t>& hid,
                                                 std::vector<int>& kind, int64_t pos0, int T) {
    const int64_t K = m.g.n_expert_used;
    const int n = (int) (T * K);
    {   // QE_EXPERT_F64=1 (diagnostic): every routed expert in float64 on the CPU (unquantized activations): a
        // reference that no placement's activation rounding touches
        const bool all_f64 = m.settings.expert_f64;   // QE_EXPERT_F64
        if (all_f64) for (int i = 0; i < n; ++i) kind[(size_t) i] = 3;
    }
    {   // QE_REPLAY_FLIP=<layer>:<pos>:<expert>:<kind> (diagnostic): force who computes one expert in that window
        const char* flip = m.settings.replay_flip_or_null();   // QE_REPLAY_FLIP
        int fl = -1, fp = -1, fe = -1, fk = 0;
        if (flip != nullptr && std::sscanf(flip, "%d:%d:%d:%d", &fl, &fp, &fe, &fk) == 4 && fl == l && fp >= pos0 && fp < pos0 + T)
            for (int i = 0; i < n; ++i)
                if (hid[(size_t) i] == fe) kind[(size_t) i] = fk;
    }
    {   // QE_REPLAY_DEBUG=<layer>:<pos>: the expert plan of the window holding that position (stderr)
        const char* dbg = m.settings.replay_debug_or_null();   // QE_REPLAY_DEBUG
        int dl = -1, dp = -1;
        if (dbg != nullptr && std::sscanf(dbg, "%d:%d", &dl, &dp) == 2 && dl == l && dp >= pos0 && dp < pos0 + T) {
            const int64_t NE = m.g.n_expert;
            for (int t = 0; t < T; ++t) {
                std::fprintf(stderr, "plan L%d pos %lld:", l, (long long) (pos0 + t));
                for (int64_t k = 0; k < K; ++k) {
                    const int e = hid[(size_t) (t * K + k)];
                    const char set = m.cfg.gpu_set.empty() ? '?' : m.cfg.gpu_set[(size_t) l * (size_t) NE + (size_t) e] ? 'V'
                                     : m.cfg.ram_set[(size_t) l * (size_t) NE + (size_t) e] ? 'R' : 'S';
                    std::fprintf(stderr, " %d%c/%d", e, set, kind[(size_t) (t * K + k)]);
                }
                std::fprintf(stderr, "\n");
            }
        }
    }
}

// The window's routed experts on the GPU: the PCIe share resolved and uploaded, the groups planned, then the trellis
// kernels or the native grouped launch. One function: the PCIe lambdas and staging events span plan and launch.
bool GpuLayerReplay::Impl::step_gpu_experts(Impl& m, LayerState& st, int l, const std::vector<int32_t>& hid,
                                            const std::vector<int>& kind, bool hits_queued, int T, cudaStream_t cs,
                                            std::string& err) {
    const int64_t N = m.g.n_embd, K = m.g.n_expert_used;
    const int n = (int) (T * K);
    // the window's expert rows [T * K][N]: zeros, then the GPU's groups in ONE launch - an expert's entries
    // together, groups in order of first routing, the cache's before the PCIe share's (Strata's plan,
    // expert_source.cpp:3940-3990) - then the CPU's rows
    if (!hits_queued && !ok(cudaMemsetAsync(m.parts_w.p, 0, (size_t) n * (size_t) N * 4, cs), "parts zero", err)) return false;
    // the entries the device already planned and launched (their expert was in VRAM when the plan ran)
    std::vector<char> dev_had((size_t) n, 0);
    if (hits_queued)
        for (int i = 0; i < n; ++i) dev_had[(size_t) i] = st.tab_h[(size_t) hid[(size_t) i]] != 0;
    std::vector<unsigned long long> gptr;
    int n_pcie = 0;
    std::vector<int32_t> gstart, gdst, gtok;
    // the PCIe share's blobs, resolved before any upload: from the host store, or past its cap read from the
    // files by the readers into the page-locked staging (each was assembled and uploaded alone, with a sync, before)
    std::vector<const uint8_t*> pc_blob((size_t) n, nullptr);
    // trellis layers with the decode copy stream may defer this until the cached experts are launched
    const bool defer_pcie = m.early_hits && st.trellis && m.dps != nullptr;
    std::vector<char> from_slot((size_t) n, 0);
    auto resolve_pcie = [&]() -> bool {
        std::vector<int> need;
        const bool la_pc = m.la.on && m.la.buf_pinned;
        // the last uploads from slots: done long since; released once their event confirms it
        if (la_pc && !m.la.release_uploaded([&] { return ok(cudaEventSynchronize(m.la.pc_ev), "read-ahead copies", err); }))
            return false;
        for (int i = 0; i < n; ++i) {
            if (kind[(size_t) i] != 1) continue;
            bool first = true;
            for (int j = 0; j < i; ++j)
                if (hid[(size_t) j] == hid[(size_t) i]) { first = false; break; }
            if (!first) continue;
            if (la_pc && m.hs.at(l, hid[(size_t) i]).load(std::memory_order_acquire) == nullptr) {
                // a read-ahead slot holds (or is reading) it: the upload's source, held until the copy is done
                int slot = -1;
                bool reading = false;
                const uint8_t* b = m.la.get(l, hid[(size_t) i], slot, reading);
                if (b == nullptr && reading) {
                    const auto tw = std::chrono::steady_clock::now();
                    AheadSlot& S = m.la.slots[(size_t) slot];
                    while (S.state.load() == 1 &&
                           std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - tw).count() < m.la.wait_us)
                        _mm_pause();
                    if (S.state.load() == 2 && S.l.load() == l && S.e.load() == hid[(size_t) i]) b = m.la.buf + (size_t) slot * m.la.slot_bytes;
                    else S.refs.fetch_sub(1);
                    m.la.wait_us_sum.fetch_add(std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - tw).count(),
                                               std::memory_order_relaxed);
                }
                if (b != nullptr) {
                    pc_blob[(size_t) i] = b;
                    from_slot[(size_t) i] = 1;
                    m.la.pc_held.push_back(slot);
                    m.la.n_pchit.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
            }
            const auto tb = std::chrono::steady_clock::now();
            pc_blob[(size_t) i] = m.host_get(l, st.lt, hid[(size_t) i], err);
            if (m.prof) { m.prof_s[Impl::P_BLOB] += std::chrono::duration<double>(std::chrono::steady_clock::now() - tb).count(); m.prof_t += std::chrono::steady_clock::now() - tb; }
            if (!err.empty()) return false;
            if (pc_blob[(size_t) i] == nullptr && (int) need.size() < Impl::kStageBlobs) need.push_back(i);
        }
        if (!need.empty()) {
            const auto tb = std::chrono::steady_clock::now();
            std::atomic<bool> bad{false};
            std::function<void(int)> rd = [&](int k) {
                uint8_t* dst = m.pin_stage + (size_t) k * m.max_blob;
                std::string e2;
                if (m.model->expert_blob_read(st.lt, hid[(size_t) need[(size_t) k]], dst, e2)) pc_blob[(size_t) need[(size_t) k]] = dst;
                else bad.store(true);
            };
            m.read_pool().run((int) need.size(), rd);
            if (bad.load()) { err = "replay: an expert of the PCIe share could not be read"; return false; }
            if (m.prof) { m.prof_s[Impl::P_BLOB] += std::chrono::duration<double>(std::chrono::steady_clock::now() - tb).count(); m.prof_t += std::chrono::steady_clock::now() - tb; }
        }
        return true;
    };
    if (!defer_pcie && !resolve_pcie()) return false;
    // deferred PCIe uploads: (entry, its staging address), queued in the same order as the immediate path
    std::vector<std::pair<int, void*>> deferred;
    // the uploads of the PCIe share, on `up` after the staging's previous readers: the immediate path's code
    auto upload_pcie = [&](int i, void* staged, cudaStream_t up, bool& up_waited) -> bool {
        std::vector<uint8_t> own;
        const uint8_t* blob = pc_blob[(size_t) i];
        if (blob == nullptr) {   // past the staging's slots too: assembled alone (synchronised below)
            if (!m.model->expert_blob(st.lt, hid[(size_t) i], own, err)) return false;
            blob = own.data();
        }
        if (up != cs && !up_waited) {   // the staging's previous readers (an earlier layer's misses) are done
            if (!ok(cudaStreamWaitEvent(up, m.ev_dfree, 0), "decode staging wait", err)) return false;
            up_waited = true;
        }
        if (st.trellis && m.prof_gpu && !(m.gp_mask[(size_t) (l - m.lo)] & (1u << 5))) m.gp_rec(l, 5, up);
        m.jt.mark_first(l - m.lo, JoinTimes::CopyStart, up);
        if (m.trace) {
            const bool in_stage = m.pin_stage != nullptr && blob >= m.pin_stage && blob < m.pin_stage + (size_t) Impl::kStageBlobs * m.max_blob;
            const char* src = blob == own.data() ? "own" : from_slot[(size_t) i] ? "slot" : in_stage ? "file" : "store";
            std::fprintf(m.trace, "S,%ld,%d,%d,%s,%zu\n", m.trace_win, l, hid[(size_t) i], src, expert_bytes(st.lt, hid[(size_t) i]));
        }
        if (!ok(cudaMemcpyAsync(staged, blob, expert_bytes(st.lt, hid[(size_t) i]), cudaMemcpyHostToDevice, up), "pcie stage", err)) return false;
        if (from_slot[(size_t) i] && !ok(cudaEventRecord(m.la.pc_ev, up), "read-ahead copy event", err)) return false;
        // a blob assembled for this window only leaves scope: its transfer must be over first
        if (blob == own.data() && !ok(cudaStreamSynchronize(up), "pcie stage sync", err)) return false;
        return true;
    };
    // a trellis layer's misses go on the decode copy stream (after the staging's last readers), the cached experts'
    // kernels then run while they cross; res_groups: the groups of cached experts (they come first)
    // (QE_COPY_ASIDE: an ordinary layer's too, when its resident experts are launched already)
    cudaStream_t up = m.dps != nullptr && (st.trellis || (m.copy_aside && hits_queued)) ? m.dps : cs;
    bool up_waited = false;
    size_t res_groups = 0;
    // QE_PCIE_READY_FIRST: the deferred uploads, each as soon as its source is ready (see the switch)
    auto send = [&](int i, void* dst) -> bool { return upload_pcie(i, dst, up, up_waited); };
    auto ready_first_uploads = [&]() -> bool {
        const bool la_pc = m.la.on && m.la.buf_pinned;
        if (la_pc && !m.la.release_uploaded([&] { return ok(cudaEventSynchronize(m.la.pc_ev), "read-ahead copies", err); }))
            return false;
        const size_t base = (size_t) (l - m.lo) * (size_t) m.g.n_expert;
        std::vector<size_t> pend_slot, pend_read;
        std::vector<int> pslot;
        for (size_t k = 0; k < deferred.size(); ++k) {
            const int i = deferred[k].first, e = hid[(size_t) i];
            if (const uint8_t* hb = m.hs.at_index(base + (size_t) e).load(std::memory_order_acquire)) {
                pc_blob[(size_t) i] = hb;
                if (!send(i, deferred[k].second)) return false;
                continue;
            }
            if (la_pc) {
                int slot = -1;
                bool reading = false;
                if (const uint8_t* b = m.la.get(l, e, slot, reading)) {
                    pc_blob[(size_t) i] = b;
                    from_slot[(size_t) i] = 1;
                    m.la.pc_held.push_back(slot);
                    m.la.n_pchit.fetch_add(1, std::memory_order_relaxed);
                    if (!send(i, deferred[k].second)) return false;
                    continue;
                }
                if (reading) { pend_slot.push_back(k); pslot.push_back(slot); continue; }
            }
            pend_read.push_back(k);
        }
        if (!pend_slot.empty()) {   // in flight: each uploaded as it turns ready, against one deadline
            const auto tw = std::chrono::steady_clock::now();
            const auto deadline = tw + std::chrono::microseconds(m.la.wait_us);
            std::vector<char> done(pend_slot.size(), 0);
            size_t left = pend_slot.size();
            while (left > 0 && std::chrono::steady_clock::now() < deadline) {
                bool any = false;
                for (size_t q = 0; q < pend_slot.size(); ++q) {
                    if (done[q]) continue;
                    AheadSlot& S = m.la.slots[(size_t) pslot[q]];
                    const int i = deferred[pend_slot[q]].first;
                    const int sst = S.state.load();
                    if (sst == 2 && S.l.load() == l && S.e.load() == hid[(size_t) i]) {
                        pc_blob[(size_t) i] = m.la.buf + (size_t) pslot[q] * m.la.slot_bytes;
                        from_slot[(size_t) i] = 1;
                        m.la.pc_held.push_back(pslot[q]);
                        m.la.n_pchit.fetch_add(1, std::memory_order_relaxed);
                        if (!send(i, deferred[pend_slot[q]].second)) return false;
                        done[q] = 1;
                        --left;
                        any = true;
                    } else if (sst != 1) {   // failed or taken back: the fallback below
                        S.refs.fetch_sub(1);
                        pend_read.push_back(pend_slot[q]);
                        done[q] = 1;
                        --left;
                        any = true;
                    }
                }
                if (!any) _mm_pause();
            }
            for (size_t q = 0; q < pend_slot.size(); ++q)
                if (!done[q]) { m.la.slots[(size_t) pslot[q]].refs.fetch_sub(1); pend_read.push_back(pend_slot[q]); }
            m.la.wait_us_sum.fetch_add(std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - tw).count(),
                                       std::memory_order_relaxed);
        }
        // the rest as resolve_pcie does it: the host store (carved and filled on first use), then the readers
        std::vector<size_t> need;
        const auto tb = std::chrono::steady_clock::now();
        for (size_t k : pend_read) {
            const int i = deferred[k].first;
            pc_blob[(size_t) i] = m.host_get(l, st.lt, hid[(size_t) i], err);
            if (!err.empty()) return false;
            if (pc_blob[(size_t) i] != nullptr || (int) need.size() >= Impl::kStageBlobs) {
                if (!send(i, deferred[k].second)) return false;   // (null: whole, assembled alone in upload_pcie)
            } else {
                need.push_back(k);
            }
        }
        if (!need.empty()) {
            std::atomic<bool> bad{false};
            std::function<void(int)> rd = [&](int q) {
                uint8_t* dst = m.pin_stage + (size_t) q * m.max_blob;
                std::string e2;
                const int i = deferred[need[(size_t) q]].first;
                if (m.model->expert_blob_read(st.lt, hid[(size_t) i], dst, e2)) pc_blob[(size_t) i] = dst;
                else bad.store(true);
            };
            m.read_pool().run((int) need.size(), rd);
            if (bad.load()) { err = "replay: an expert of the PCIe share could not be read"; return false; }
            for (size_t k : need)
                if (!send(deferred[k].first, deferred[k].second)) return false;
        }
        if (m.prof && !pend_read.empty()) {
            const auto d = std::chrono::steady_clock::now() - tb;
            m.prof_s[Impl::P_BLOB] += std::chrono::duration<double>(d).count();
            m.prof_t += d;
        }
        return true;
    };
    // QE_TRELLIS_LRU: the window's kept entries refresh their ages in routing order; a window that fails before its
    // admissions are published leaves their slots to the free list (and the device table without the evicted)
    struct LruGuard {
        Impl& m; Impl::LayerState& st; int l;
        ~LruGuard() { if (m.lru && st.trellis && !m.lru_pend[(size_t) (l - m.lo)].empty()) { std::string e2; (void) m.lru_publish(st, l, false, e2); } }
    } lru_guard{m, st, l};
    if (m.lru && st.trellis) {
        int64_t* ts = m.lru_t.data() + (size_t) (l - m.lo) * (size_t) m.g.n_expert;
        for (int i = 0; i < n; ++i) {
            if (kind[(size_t) i] != 0 && kind[(size_t) i] != 1) continue;
            bool first = true;
            for (int j = 0; j < i && first; ++j) first = hid[(size_t) j] != hid[(size_t) i];
            if (first) ts[(size_t) hid[(size_t) i]] = ++m.lru_clock;
        }
        if (m.lru_decay) {
            const size_t li = (size_t) (l - m.lo), NE = (size_t) m.g.n_expert;
            float* sc = m.lru_s.data() + li * NE;
            for (int i = 0; i < n; ++i)
                if (kind[(size_t) i] == 0 || kind[(size_t) i] == 1) sc[(size_t) hid[(size_t) i]] += 1.0f;
            if (++m.lru_calls[li] % 4 == 0)
                for (size_t x = 0; x < NE; ++x) sc[x] *= 0.7f;
        }
    }
    for (int pass = 0; pass < 2; ++pass)
        for (int i = 0; i < n; ++i) {
            if (kind[(size_t) i] != pass) continue;
            if (pass == 0 && dev_had[(size_t) i]) continue;
            bool first = true;
            for (int j = 0; j < i; ++j)
                if (hid[(size_t) j] == hid[(size_t) i]) { first = false; break; }
            if (!first) continue;
            void* staged = nullptr;
            if (pass == 1) {   // the PCIe share: staged for this window only (QE_TRELLIS_LRU: into a slot)
                if (m.prof) ++m.prof_pcie;
                if (m.lru && st.trellis) staged = m.lru_take(st, l, hid[(size_t) i], hid.data(), n);
                if (staged == nullptr) {
                    staged = m.pcie_stage.as<uint8_t>() + (size_t) n_pcie * m.max_blob;
                    ++n_pcie;
                    if (n_pcie > m.pcie_cap) { err = "replay: more PCIe blobs in a window than the staging holds"; return false; }
                }
                if (defer_pcie) deferred.emplace_back(i, staged);
                else if (!upload_pcie(i, staged, up, up_waited)) return false;
            }
            void*& dev = pass == 1 ? staged : st.dev_blob[(size_t) hid[(size_t) i]];
            if (dev == nullptr) {
                std::vector<uint8_t> blob;
                if (!m.model->expert_blob(st.lt, hid[(size_t) i], blob, err)) return false;
                const size_t cap = std::max(blob.size(), m.slot_bytes_of(st, hid[(size_t) i]));
                dev = m.blob_alloc(cap, err);   // a slot: any expert of the layer (QE_SLOT_BY_SIZE: this expert's size)
                if (dev == nullptr) return false;
                if (pass == 0) st.dev_cap[(size_t) hid[(size_t) i]] = (uint32_t) cap;
                // on the replay's own stream: a synchronous cudaMemcpy from pageable memory may finish its transfer
                // after it returns, ordered only against blocking streams, and this stream is non-blocking
                if (!ok(cudaMemcpyAsync(dev, blob.data(), blob.size(), cudaMemcpyHostToDevice, cs), "expert upload", err)) return false;
                if (pass == 0 && !m.sync_tab(st, err)) return false;   // the device plans it from the next window on
            }
            gptr.push_back((unsigned long long) dev);
            if (pass == 0) ++res_groups;
            gstart.push_back((int32_t) gdst.size());
            for (int j = i; j < n; ++j)
                if (hid[(size_t) j] == hid[(size_t) i]) { gdst.push_back(j); gtok.push_back((int32_t) (j / K)); }
        }
    int32_t groups = (int32_t) gptr.size();
    gstart.push_back((int32_t) gdst.size());
    if (n_pcie > 0 && !st.trellis) m.jt.mark(l - m.lo, JoinTimes::CopyEnd, up);
    if (groups > 0) {
        const int64_t cap = (int64_t) Impl::kMaxWindow * K;
        std::vector<unsigned long long> eptr;
        if (st.trellis) {   // the trellis kernel takes one blob pointer an entry (entries in the groups' order)
            eptr.resize(gdst.size());
            for (size_t gi = 0; gi < gptr.size(); ++gi)
                for (int32_t x = gstart[gi]; x < gstart[gi + 1]; ++x) eptr[(size_t) x] = gptr[gi];
        }
        // the plan's arrays: from this layer's page-locked slot (no stream wait), or from the vectors
        const void *s_ptr = gptr.data(), *s_start = gstart.data(), *s_dst = gdst.data(), *s_tok = gtok.data(),
                   *s_groups = &groups, *s_eptr = eptr.data();
        bool plan_read = false;   // QE_HOST_READS: the card fetched the plan itself
        NativeGroupPlan native{m.grp_ptr.as<unsigned long long>(), m.grp_start.as<int32_t>(),
                               m.ent_dst.as<int32_t>(), m.ent_tok.as<int32_t>(), m.n_groups.as<int32_t>()};
        if (m.pin_plan_on && (int64_t) gdst.size() <= cap && (int64_t) gptr.size() <= cap) {
            uint8_t* slot = m.pin_plan + (size_t) l * m.plan_slot;
            const size_t c = (size_t) cap;
            uint8_t *p_ptr = slot, *p_start = p_ptr + 8 * c, *p_dst = p_start + 4 * (c + 1), *p_tok = p_dst + 4 * c,
                    *p_groups = p_tok + 4 * c, *p_eptr = p_groups + 8;
            std::memcpy(p_ptr, gptr.data(), gptr.size() * 8);
            std::memcpy(p_start, gstart.data(), gstart.size() * 4);
            std::memcpy(p_dst, gdst.data(), gdst.size() * 4);
            std::memcpy(p_tok, gtok.data(), gtok.size() * 4);
            std::memcpy(p_groups, &groups, 4);
            if (!eptr.empty()) std::memcpy(p_eptr, eptr.data(), eptr.size() * 8);
            s_ptr = p_ptr; s_start = p_start; s_dst = p_dst; s_tok = p_tok; s_groups = p_groups; s_eptr = p_eptr;
            if (m.pin_plan_d != nullptr && !st.trellis) {
                auto seen = [&](const uint8_t* p) { return (const void*) (m.pin_plan_d + (p - m.pin_plan)); };
                const DevCopy five[5] = {{m.grp_ptr.p, seen(p_ptr), (int64_t) gptr.size() * 2}, {m.grp_start.p, seen(p_start), (int64_t) gstart.size()},
                                         {m.ent_dst.p, seen(p_dst), (int64_t) gdst.size()}, {m.ent_tok.p, seen(p_tok), (int64_t) gtok.size()},
                                         {m.n_groups.p, seen(p_groups), 1}};
                copy_words(five, 5, cs);
                plan_read = true;
            }
        }
        // the native grouped launch's plan: only native_expert_grouped below reads it. A trellis layer uploads its
        // own plan instead, so these five copies are skipped there (Ares 015, speed item 1)
        if (!st.trellis && !plan_read && (!ok(cudaMemcpyAsync(m.grp_ptr.p, s_ptr, gptr.size() * 8, cudaMemcpyHostToDevice, cs), "plan", err) ||
            !ok(cudaMemcpyAsync(m.grp_start.p, s_start, gstart.size() * 4, cudaMemcpyHostToDevice, cs), "plan", err) ||
            !ok(cudaMemcpyAsync(m.ent_dst.p, s_dst, gdst.size() * 4, cudaMemcpyHostToDevice, cs), "plan", err) ||
            !ok(cudaMemcpyAsync(m.ent_tok.p, s_tok, gtok.size() * 4, cudaMemcpyHostToDevice, cs), "plan", err) ||
            !ok(cudaMemcpyAsync(m.n_groups.p, s_groups, 4, cudaMemcpyHostToDevice, cs), "plan", err)))
            return false;
        if (m.prof && !st.trellis) ++m.prof_native_plans;
        if (st.trellis) {
            (void) s_eptr;
            // the plan per projection and bit width (a mixed pack has up to four widths a projection; a uniform
            // pack one, which launches exactly as before): each entry's SEGMENT pointer (its expert's blob plus
            // the projection's offset in that expert's blob), its input and output rows, and the runs (an expert
            // and all its tokens in the window, decoded once). Built in this layer's page-locked slot and
            // uploaded once; rewritten only at this layer of the next window, after the window's read-back.
            const TrellisLayer& tl = *st.lt.trellis;
            const int n_ent = (int) gdst.size();
            const TrellisProj* projs[3] = {&tl.gate, &tl.up, &tl.down};
            struct Launch { int ph, q, k, n, nr; size_t o_ptr, o_x, o_o, o_r; };
            std::vector<Launch> ls;
            uint8_t* hs = m.tr_mix_h + (size_t) l * Impl::kTrMixSlot;
            size_t at = 0;
            auto put = [&](size_t bytes) { const size_t o = (at + 7) & ~(size_t) 7; at = o + bytes; return o; };
            std::vector<int> gexp(gptr.size());
            for (size_t gi = 0; gi < gptr.size(); ++gi) gexp[gi] = hid[(size_t) gdst[(size_t) gstart[gi]]];
            // phase 0: the cached experts' groups [0, res_groups); phase 1: the misses' (after their uploads)
            const bool split = up != cs;
            for (int ph = 0; ph < (split ? 2 : 1); ++ph)
            for (int q = 0; q < 3; ++q)
                for (int k : {1, 2, 3, 4, 8}) {   // 8: int8-row files, or an FP8 pack's
                    const size_t g_lo = split && ph == 1 ? res_groups : 0, g_hi = split && ph == 0 ? res_groups : gptr.size();
                    int n = 0, nr = 0;
                    for (size_t gi = g_lo; gi < g_hi; ++gi)
                        if (projs[q]->k(gexp[gi]) == k) { n += gstart[gi + 1] - gstart[gi]; ++nr; }
                    if (nr == 0) continue;
                    Launch L{ph, q, k, n, nr, put((size_t) n * 8), put((size_t) n * 4), put((size_t) n * 4), put((size_t) (nr + 1) * 4)};
                    if (at > Impl::kTrMixSlot) { err = "replay: the trellis plan does not fit its slot"; return false; }
                    auto* ptr = (unsigned long long*) (hs + L.o_ptr);
                    auto* xr = (int32_t*) (hs + L.o_x);
                    auto* orow = (int32_t*) (hs + L.o_o);
                    auto* runs = (int32_t*) (hs + L.o_r);
                    int idx = 0, r = 0;
                    runs[0] = 0;
                    for (size_t gi = g_lo; gi < g_hi; ++gi) {
                        const int e = gexp[gi];
                        if (projs[q]->k(e) != k) continue;
                        const size_t so = q == 0 ? 0 : q == 1 ? tl.gate_bytes(e) : tl.gate_bytes(e) + tl.up_bytes(e);
                        for (int32_t x = gstart[gi]; x < gstart[gi + 1]; ++x, ++idx) {
                            ptr[idx] = gptr[gi] + so;
                            xr[idx] = q < 2 ? gtok[(size_t) x] : x;          // gate/up read the token, down the entry's h
                            orow[idx] = q < 2 ? x : gdst[(size_t) x];        // gate/up write the entry's row, down its slot
                        }
                        runs[++r] = idx;
                    }
                    ls.push_back(L);
                }
            if (m.plan_mapped) {
                try {
                    trellis_copy_mapped(m.tr_mix_hd + (size_t) l * Impl::kTrMixSlot, m.tr_mix.p, at, cs);
                } catch (const std::exception& ex) {
                    err = std::string("trellis plan: ") + ex.what();
                    return false;
                }
            } else if (!ok(cudaMemcpyAsync(m.tr_mix.p, hs, at, cudaMemcpyHostToDevice, cs), "trellis plan", err)) {
                return false;
            }
            trellis_round_fp16(T == 1 ? m.mixed.as<float>() : m.sv_mixed.as<float>(), m.tr_x16.p, (int64_t) T * N, cs);
            const int64_t FFl = m.g.n_ff;
            float* sg = m.tr_scratch.as<float>();
            float* su = sg + (size_t) n_ent * (size_t) FFl;
            void* sh = su + (size_t) n_ent * (size_t) FFl;
            if (!ok(cudaMemsetAsync(sg, 0, (size_t) n_ent * (size_t) FFl * 8, cs), "trellis scratch", err)) return false;
            uint8_t* dm = m.tr_mix.as<uint8_t>();
            // the entries' rows: the cached experts' first ([0, n_res)), the misses' after (the groups' order)
            const int n_res = split ? gstart[res_groups] : n_ent;
            try {
                for (int ph = 0; ph < (split ? 2 : 1); ++ph) {
                const int e_lo = ph == 0 ? 0 : n_res, e_hi = split && ph == 0 ? n_res : n_ent;
                if (ph == 0) {
                    m.gp_rec(l, 1, cs);
                    if (m.prof_gpu && m.tr_sync_t.time_since_epoch().count() != 0) {   // this layer's own sync only
                        m.prof_tr_plan += std::chrono::duration<double>(std::chrono::steady_clock::now() - m.tr_sync_t).count();
                        m.tr_sync_t = std::chrono::steady_clock::time_point{};
                    }
                }
                if (ph == 1) {
                    if (e_lo == e_hi) break;
                    if (defer_pcie) {   // the cached experts are queued: now the misses' reads and copies
                        if (m.ready_first) {
                            if (!ready_first_uploads()) return false;
                        } else {
                            if (!resolve_pcie()) return false;
                            for (const auto& [di, dst] : deferred)
                                if (!upload_pcie(di, dst, up, up_waited)) return false;
                        }
                        deferred.clear();
                    }
                    m.gp_rec(l, 6, up);
                    m.jt.mark(l - m.lo, JoinTimes::CopyEnd, up);
                    if (!ok(cudaEventRecord(m.ev_dcopied, up), "decode copy event", err) ||
                        !ok(cudaStreamWaitEvent(cs, m.ev_dcopied, 0), "decode copy wait", err))
                        return false;
                    m.gp_rec(l, 3, cs);
                }
                for (int pass = 0; pass < 3; ++pass) {   // gate and up, then swiglu, then down
                    if (pass == 1) {
                        trellis_swiglu(sg + (size_t) e_lo * (size_t) FFl, su + (size_t) e_lo * (size_t) FFl,
                                       (uint8_t*) sh + (size_t) e_lo * (size_t) FFl * 2, (int64_t) (e_hi - e_lo) * FFl, cs);
                        continue;
                    }
                    std::vector<TrellisMvCall> multi;
                    for (const Launch& L : ls) {
                        if (L.ph != ph || (pass == 0) != (L.q < 2)) continue;
                        if (m.trellis_multi && !st.fp8) {
                            TrellisMvCall c;
                            c.k = L.k;
                            c.seg_ptr = (const unsigned long long*) (dm + L.o_ptr);
                            c.run_start = (const int32_t*) (dm + L.o_r);
                            c.n_runs = L.nr;
                            c.x_row = (const int32_t*) (dm + L.o_x);
                            c.x16 = L.q < 2 ? (const void*) m.tr_x16.p : (const void*) sh;
                            c.x_stride = L.q < 2 ? N : FFl;
                            c.out_row = (const int32_t*) (dm + L.o_o);
                            c.out = L.q == 0 ? sg : L.q == 1 ? su : m.parts_w.as<float>();
                            c.out_stride = L.q < 2 ? FFl : N;
                            c.lut = m.tr_table(st, L.q, L.k);
                            c.rows = L.q < 2 ? (int) FFl : (int) N;
                            c.cols = L.q < 2 ? (int) N : (int) FFl;
                            multi.push_back(c);
                            if ((int) multi.size() == kTrellisMvMulti) { trellis_mv_multi(multi.data(), (int) multi.size(), cs); multi.clear(); }
                            continue;
                        }
                        const auto* ptr = (const unsigned long long*) (dm + L.o_ptr);
                        const auto* xr = (const int32_t*) (dm + L.o_x);
                        const auto* orow = (const int32_t*) (dm + L.o_o);
                        const auto* runs = (const int32_t*) (dm + L.o_r);
                        if (st.fp8) {   // an FP8 pack (its k 8 is int8-row's too, so the pack decides): the FP8 product; down then its edit
                            if (L.q < 2)
                                fp8_mv(ptr, runs, L.nr, xr, m.tr_x16.p, N, orow, L.q == 0 ? sg : su, FFl, st.fp8_wo_gu, (int) FFl, (int) N, cs);
                            else {
                                fp8_mv(ptr, runs, L.nr, xr, sh, FFl, orow, m.parts_w.as<float>(), N, st.fp8_wo_d, (int) N, (int) FFl, cs);
                                fp8_edit_mv(ptr, L.n, st.fp8_edit, xr, sh, FFl, orow, m.parts_w.as<float>(), N, st.fp8_dir.as<float>(),
                                            (int) N, (int) FFl, cs);
                            }
                            continue;
                        }
                        const void* lut = m.tr_table(st, L.q, L.k);
                        if (L.q < 2)
                            trellis_mv(L.k, ptr, runs, L.nr, xr, m.tr_x16.p, N, orow, L.q == 0 ? sg : su, FFl, lut, (int) FFl, (int) N, cs);
                        else
                            trellis_mv(L.k, ptr, runs, L.nr, xr, sh, FFl, orow, m.parts_w.as<float>(), N, lut, (int) N, (int) FFl, cs);
                    }
                    if (!multi.empty()) trellis_mv_multi(multi.data(), (int) multi.size(), cs);
                }
                m.gp_rec(l, ph == 0 ? 2 : 4, cs);
                }
            } catch (const std::exception& ex) {
                err = std::string("replay layer ") + std::to_string(l) + ": " + ex.what();
                return false;
            }
            // the PCIe staging is free for the next layer's misses once these kernels are done
            if (split && !ok(cudaEventRecord(m.ev_dfree, cs), "decode staging event", err)) return false;
            if (!deferred.empty()) { err = "replay: deferred PCIe uploads were not queued"; return false; }
            if (m.lru && !m.lru_publish(st, l, true, err)) return false;
        } else {
        const bool aside = up != cs && n_pcie > 0;   // QE_COPY_ASIDE: these kernels wait for their copies
        if (aside && (!ok(cudaEventRecord(m.ev_dcopied, up), "decode copy event", err) ||
                      !ok(cudaStreamWaitEvent(cs, m.ev_dcopied, 0), "decode copy wait", err)))
            return false;
        const float* xs = T == 1 ? m.mixed.as<float>() : m.sv_mixed.as<float>();
        if (st.float16) {
            try {
                float16_expert_grouped(st.gpu_layout, native.ptr, native.start, native.groups, native.dst, native.tok,
                                       m.launch_cap(T, K, cap), T, xs, m.ex_scratch.p, m.parts_w.as<float>(), cs);
            } catch (const std::exception& ex) {
                err = "replay layer " + std::to_string(l) + ": " + ex.what();
                return false;
            }
        } else {
            if (!hits_queued)   // (queue_hits quantized this window's x already)
                sk::quantize_q8_1_rows(xs, T, N, m.nat_xq.p, cs);   // verify.cpp:1645
            sk::native_expert_grouped(st.gpu_layout, native.ptr, native.start, native.groups, native.dst, native.tok,
                                      m.launch_cap(T, K, cap), m.launch_cap(T, K, cap),
                                      m.nat_xq.p, m.ex_scratch.p, m.parts_w.as<float>(), cs);   // verify.cpp:1682
        }
        if (aside && !ok(cudaEventRecord(m.ev_dfree, cs), "decode staging event", err)) return false;
        }
        m.jt.mark(l - m.lo, JoinTimes::Missed, cs);
    }
    return true;
}

bool GpuLayerReplay::step_window(int l, const float* in, int64_t pos0, int T, float* out, std::string& err) {
    Impl& m = *p_;
    if (!m.cache_ready(err)) return false;
    if (l < m.lo || l >= m.hi) { err = "replay: layer " + std::to_string(l) + " not loaded"; return false; }
    Impl::LayerState& st = m.layers[(size_t) (l - m.lo)];
    const int64_t N = m.g.n_embd, HC = m.g.hc, K = m.g.n_expert_used;
    if (T < 1 || T > Impl::kMaxWindow) { err = "replay: window size"; return false; }
    const size_t row = (size_t) (HC * N);
    const int n = (int) (T * K);
    std::vector<int32_t> hid((size_t) n);
    std::vector<int> kind((size_t) n);
    m.h_x.resize((size_t) T * (size_t) N);
    if (m.rows_h == nullptr) m.h_parts.resize((size_t) n * (size_t) N);
    cudaStream_t cs = m.cs;
    bool with_rows = false;   // the combine starts by fetching the processor's rows (QE_HOST_READS)
    // the window's combine (below, after the host's expert plan; or straight after the front when the device
    // planned every expert: win_fast)
    auto win_back = [&]() -> bool {
        // the window's combine, straight into the next layer's pending slot; the residual rows stay as they were
        // before this layer's write (the next layer's read folds it). The written residual itself is only made
        // for the last layer (the head and the draft layer read it) and for a capture.
        const sk::GrShapes gs{m.g.n_embd, m.g.hc, m.g.hc_lr};
        const bool last = l == (int) m.g.n_layers - 1;
        try {
            Impl::LayerState::GraphSlot plain_b;
            plain_b.failed = true;
            const bool graph_last_w = m.settings.graph_last;   // QE_GRAPH_LAST
            const bool wgb = m.graphs && out == nullptr && (graph_last_w ? !sk::rlora().covers(l) : !last);
            if (!m.graph_run(wgb ? st.gsw[with_rows ? 4 : 2][T] : plain_b, 0, [&]() -> bool {
                    if (with_rows) rows_from_host(m.rows_d, m.rows_here_d(), m.parts_w.as<float>(), (int) N, n, cs);
                    if (m.ahead_now)   // the processor's rows come in at the layer's gate
                        combine_when_ready(m.parts_w.as<float>(), m.rows_d, StepGates::ready(m.gates.card, l), m.gates.late(m.gates.card),
                                           StepGates::waited(m.gates.card, l), m.rt_ids_w.as<int32_t>(),
                                           st.tab.as<unsigned long long>(), m.sv_w.as<float>(), m.sv_shared.as<float>(),
                                           m.sh_gcomb_on() ? m.sh_g_w.as<float>() : nullptr, m.pend_bo.as<float>(), (int) N, (int) K, T, cs);
                    else if (m.sh_gcomb_on())   // the shared row's gate applied in the combine (shared_launch deferred it)
                        sk::native_moe_combine_multi_gated(m.parts_w.as<float>(), m.sv_w.as<float>(), m.sv_shared.as<float>(),
                                                           m.sh_g_w.as<float>(), m.pend_bo.as<float>(), N, K, T, cs);
                    else
                        sk::native_moe_combine_multi(m.parts_w.as<float>(), m.sv_w.as<float>(), m.sv_shared.as<float>(), m.pend_bo.as<float>(), N, K, T, cs);
                    return true;
                })) {
                err = "replay layer " + std::to_string(l) + ": the window's combine graph failed";
                return false;
            }
            m.jt.mark(l - m.lo, JoinTimes::Done, cs);
            m.fold_pending = true;
            if (last || out != nullptr) {
                sk::gr_write_multi(m.pend_R.as<float>(), m.pend_bo.as<float>(), m.pend_inj.as<float>(), gs, m.sv_R.as<float>(), T, cs);
                if (last) sk::rlora_apply(m.sv_R.as<float>(), l, T, HC * N, cs);   // verify.cpp:1788: no-op unless loaded
                if (out != nullptr &&
                    (!ok(cudaMemcpyAsync(out, m.sv_R.p, (size_t) T * row * 4, cudaMemcpyDeviceToHost, cs), "residual out", err) ||
                     !ok(cudaStreamSynchronize(cs), "layer sync", err)))
                    return false;
            }
        } catch (const std::exception& e) {
            err = "replay layer " + std::to_string(l) + " (window write): " + e.what();
            return false;
        }
        m.tick(Impl::P_BACK);
        return true;
    };
    // every token up to its router (the recurrent state advances here), its buffers put aside
    // two or more tokens: the mixer in window form (the QSA's batched kernels; the GDN from the untouched state)
    const bool batched_attn = T >= 2;
    m.win_open = true;   // until commit()
    m.win_T = T;
    m.win_pos0 = pos0;
    // The whole model, two or more tokens, no residual branch at this layer: the layer in Strata's window form
    // (verify.cpp:1125-1640). Each read, the router and the shared expert run once over the window's rows, on the
    // rows where they are (the pending residual rows are read and updated in place); one read-back, one wait.
    const bool wb = T >= 2 && in == nullptr && m.cfg.full_model && !sk::rlora().covers(l);
    // the cache's share planned on the device (Strata's placement only; not with the diagnostics that override a
    // row's source, and not for a trellis layer, which has its own kernel)
    const bool row_override = m.settings.row_override;   // QE_EXPERT_F64 or QE_REPLAY_FLIP
    const bool hits_dev = m.dev_hits && m.ev_ids != nullptr && !row_override && !st.trellis &&
                          m.cfg.experts == ReplayConfig::Experts::Strata;
    // a fully resident trellis layer's own device plan (QE_TRELLIS_FAST: queue_trellis_fast), on the same conditions
    const bool tr_dev = st.trellis && m.trellis_fast_ok(st) && m.ev_ids != nullptr && !row_override &&
                        m.cfg.experts == ReplayConfig::Experts::Strata;
    bool hits_queued = false;
    // A window whose layer has every expert planned on the device (resident_fast, as the one-token fast path):
    // no read-back, no zeroing, no host wait; the combine follows the shared expert directly. The front and plan
    // graphs are keyed by it. QE_WIN_FAST=0 keeps the wait and the host's plan.
    const bool win_fast_on = m.settings.win_fast;   // QE_WIN_FAST
    const bool wfast = wb && win_fast_on && m.watch == nullptr && (hits_dev || tr_dev) && m.resident_fast(l, st);
    if (wb) {
        const bool wg = m.graphs && out == nullptr;   // (a capture reads rows back: plain launches)
        if (st.kind == LayerKind::Attention && !window_tables(pos0, T, err)) return false;
        Impl::LayerState::GraphSlot plain;   // never captured
        plain.failed = true;
        try {
          if (st.trellis) m.gp_rec(l, 0, cs);
          m.jt.mark(l - m.lo, JoinTimes::Start, cs);
          const bool okf = m.graph_run(wg ? st.gsw[0][T] : plain, (m.fold_pending ? 1 : 0) + (wfast ? 2 : 0), [&]() -> bool {
            const char* pfx[2] = {"hc_attn_", "hc_ffn_"};
            const WeightRef *wn[2], *wd[2], *wu[2], *wi[2];
            for (int h = 0; h < 2; ++h) {
                wn[h] = m.need(l, (std::string(pfx[h]) + "norm.weight").c_str(), err);
                wd[h] = m.need(l, (std::string(pfx[h]) + "down.weight").c_str(), err);
                wu[h] = m.need(l, (std::string(pfx[h]) + "up.weight").c_str(), err);
                wi[h] = m.need(l, (std::string(pfx[h]) + "inject.weight").c_str(), err);
                if (!wn[h] || !wd[h] || !wu[h] || !wi[h]) return false;
            }
            auto read = [&](int half, bool apply, const float* bo_prev, const float* inj_prev, float* inj_out, const GrQ8Images& images) {
                sk::FusedGrArgs fa[sk::kFusedGrMaxT];
                for (int t = 0; t < T; ++t) {
                    fa[t].R = m.pend_R.as<float>() + (size_t) t * row; fa[t].R_out = m.pend_R.as<float>() + (size_t) t * row;
                    fa[t].apply = apply;
                    fa[t].bo_prev = bo_prev + (size_t) t * (size_t) N; fa[t].inj_prev = inj_prev + (size_t) t * (size_t) HC;
                    fa[t].w_norm = (const float*) wn[half]->data; fa[t].w_down = (const uint16_t*) wd[half]->data;
                    fa[t].w_up = (const uint16_t*) wu[half]->data; fa[t].w_inject = (const uint16_t*) wi[half]->data;
                    fa[t].q8_down = (const uint8_t*) wd[half]->hc_q8; fa[t].q8_up = (const uint8_t*) wu[half]->hc_q8;
                    fa[t].q8_inject = (const uint8_t*) wi[half]->hc_q8;
                    fa[t].eps = EPS; fa[t].lo = m.lo_w.as<float>() + (size_t) t * (size_t) m.g.hc_lr;
                    fa[t].rs = m.rs_w.as<float>() + (size_t) t * (size_t) HC;
                    fa[t].inject_out = inj_out + (size_t) t * (size_t) HC; fa[t].mixed = m.sv_mixed.as<float>() + (size_t) t * (size_t) N;
                }
                if (st.gr8) return gr_q8_read(fa, T, m.xn_w.as<float>(), m.gr8_cnt.as<uint32_t>(), images, cs);
                if (m.gr_fast && gr_read_fast_multi(fa, T, m.xn_w.as<float>(), cs)) return false;   // (no q8_1 image)
                return sk::fused_gr_read_multi(fa, T, m.xn_w.as<float>(), cs);
            };
            // the attention-side read folds the last layer's pending write; then the mixer; then the FFN-side read
            // folds the mixer's. The FFN-side inject goes straight to the next layer's pending slot.
            GrQ8Images to_mixer, to_ffn;
            const int images = m.mixer_images(l, T, err);
            if (images > 0) to_mixer.native = m.xq_w.p;
            if (images == 2) to_mixer.interleaved = m.xil_w.p;
            const int input_q8 = read(0, m.fold_pending, m.pend_bo.as<float>(), m.pend_inj.as<float>(), m.sv_inja.as<float>(), to_mixer) ? std::max(images, 1) : 0;
            if (!m.capture_draft_tap(m.draft_taps, Impl::kMaxWindow, l, 0, T, m.sv_mixed.as<float>(), err)) return false;
            if (st.kind == LayerKind::Attention ? !attn_window(l, T, pos0, err, input_q8) : !gdn_window(l, T, err, input_q8)) return false;
            if (Impl::ffn_images(st, T)) {   // (the shared expert and queue_hits below rely on it)
                to_ffn.native = m.sh_q8_w.p;
                if (!st.float16) to_ffn.grouped = m.nat_xq.p;
            }
            read(1, true, m.bo_w.as<float>(), m.sv_inja.as<float>(), m.pend_inj.as<float>(), to_ffn);
            const WeightRef* w_router = m.need(l, "ffn_gate_inp.weight", err);
            if (!w_router) return false;
            const int64_t NE = m.g.n_expert, FF = m.g.n_ff;
            const float* xm = m.sv_mixed.as<float>();
            if (m.gate_with_router(T)) {   // (shared_launch relies on it)
                const WeightRef* w_gate = m.need(l, "ffn_gate_inp_shexp.weight", err);
                if (!w_gate) return false;
                const Bf16Rows gate{(const uint16_t*) w_gate->data, m.sh_g_w.as<float>(), 1, 1};
                bf16_rows(T, xm, N, N, {(const uint16_t*) w_router->data, m.rt_logits_w.as<float>(), NE, NE}, &gate, cs);
            } else
                sk::bf16_gemv_fp32_mmvf_multi(xm, N, (const uint16_t*) w_router->data, m.rt_logits_w.as<float>(), NE, N, NE, T, cs);
            m.route(l, (int) T, (wfast || m.ahead_now) && !st.trellis, m.rt_logits_w.as<float>(), m.rt_ids_w.as<int32_t>(), m.sv_w.as<float>(),
                    st.tab.as<unsigned long long>(), xm);
            if (m.ahead_now && !m.plan_done) {
                err = "the router cannot tell the host";
                return false;
            }
            if (wfast || m.ahead_now) return true;   // (nothing to read back, or the router's launch has told the host)
            if (m.kernel_nodes) {
                readback_mapped(m.pin_x_d, xm, (int) (T * N), m.pin_id_d, m.rt_ids_w.as<int32_t>(), n, cs);
                return true;
            }
            return (ok(cudaMemcpyAsync(m.pin_x, xm, (size_t) (T * N) * 4, cudaMemcpyDeviceToHost, cs), "x down", err)) &&
                   ok(cudaMemcpyAsync(m.pin_id, m.rt_ids_w.p, (size_t) n * 4, cudaMemcpyDeviceToHost, cs), "ids down", err);
          });
            auto shared_launch = [&]() -> bool {
                const float* xs = m.sv_mixed.as<float>();
                if (st.trellis) m.gp_rec(l, 9, cs);
                struct SharedDone { Impl& m; int l; bool tr; cudaStream_t s; ~SharedDone() { if (tr) m.gp_rec(l, 8, s); } }
                    shared_done_ev{m, l, st.trellis, cs};
                return m.graph_run(wg ? st.gsw[1][T] : plain, 0, [&]() -> bool {
                    const WeightRef *wgi = m.need(l, "ffn_gate_inp_shexp.weight", err), *wsg = m.need(l, "ffn_gate_shexp.weight", err),
                                    *wsu = m.need(l, "ffn_up_shexp.weight", err), *wsd = m.need(l, "ffn_down_shexp.weight", err);
                    if (!wgi || !wsg || !wsu || !wsd) return false;
                    const sk::NativeSharedWeights nsw = Impl::shared_weights(wsg, wsu, wsd, m.sh_q8_w.p);
                    // gate and up in one launch (native_mmvq_pair, bitwise the two calls; Zeus review 09, item 2a);
                    // QE_WIN_SH_PAIR=0: two launches
                    const bool sh_pair = m.settings.win_sh_pair;   // QE_WIN_SH_PAIR
                    sk::shared_expert_multi(T, xs, nullptr, nsw, (const uint16_t*) wgi->data, m.sh_gate_w.as<float>(),
                                            m.sh_up_w.as<float>(), m.sh_g_w.as<float>(), m.sv_shared.as<float>(), N, m.g.n_ff, cs,
                                            Impl::ffn_images(st, T) && st.sh_q8_in ? m.sh_q8_w.p : nullptr,
                                            (sh_pair && T >= 2 ? 2 : 0) | (wb && m.sh_gcomb_on() ? 1 : 0));
                    // deferred: the raw gate only (shared_expert_multi's own gemv for T >= 2); the combine scales
                    if (wb && m.sh_gcomb_on() && !m.gate_with_router(T))
                        sk::bf16_gemv_fp32_mmvf_multi(xs, N, (const uint16_t*) wgi->data, m.sh_g_w.as<float>(), 1, N, 1, T, cs);
                    return true;
                });
            };
            bool okw = okf, shared_done = false, ev_wait = false;
            if (okw && st.trellis) m.gp_rec(l, 7, cs);
            if (okw) m.jt.mark(l - m.lo, JoinTimes::Routed, cs);
            if (okw && (hits_dev || (tr_dev && wfast))) {
                okw = (wfast || m.ahead_now || ok(cudaEventRecord(m.ev_ids, cs), "ids event", err)) &&   // (nobody waits for it on those)
                      m.graph_run(wg ? st.gsw[3][T] : plain, wfast ? 1 : 0, [&]() -> bool {
                          if (st.trellis) return m.queue_trellis_fast(l, (int) T, m.rt_ids_w.as<int32_t>(), m.sv_mixed.as<float>(), err);
                          m.t1_fast = wfast || m.ahead_now;   // (the combine takes the other entries from the host's rows)
                          const bool r = m.queue_hits(l, T, m.rt_ids_w.as<int32_t>(), m.sv_mixed.as<float>(), err, Impl::ffn_images(st, T));
                          m.t1_fast = false;
                          return r;
                      });
                hits_queued = ev_wait = okw;
                if (okw) okw = shared_done = shared_launch();
            }
            if (okw && shared_done) m.jt.mark(l - m.lo, JoinTimes::Early, cs);
            if (wfast && okw && shared_done) {
                ++m.n_fast;
                m.jt.split(l - m.lo, nullptr, nullptr, T, 0);
                m.n_gpu += n;
                m.tick(Impl::P_FRONT);
                return win_back();
            }
            if (m.ahead_now) {
                if (okw && shared_done) return win_back();
                if (err.empty()) err = "replay layer " + std::to_string(l) + ": not to be queued ahead";
                return false;
            }
            if (okw && m.roll_next >= 0 && !m.roll_send(err)) return false;
            const bool okw_sync = okw && ok(ev_wait ? cudaEventSynchronize(m.ev_ids) : cudaStreamSynchronize(cs), "router sync", err);
            m.jt.host(l - m.lo, JoinTimes::Woke);
            if (m.prof_gpu) m.tr_sync_t = st.trellis ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if (!okw_sync) {
                if (err.empty()) err = "replay layer " + std::to_string(l) + ": the window's front graph failed";
                else err += " (layer " + std::to_string(l) + ", window of " + std::to_string(T) + " at " + std::to_string(pos0) + ")";
                return false;
            }
            const int64_t NE = m.g.n_expert, FF = m.g.n_ff;
            const float* xm = m.sv_mixed.as<float>();
            std::memcpy(m.h_x.data(), m.pin_x, (size_t) (T * N) * 4);
            if (m.la.on) m.la.submit(l, m.h_x.data(), T);
            if (m.check_finite)
                for (size_t i = 0; i < (size_t) (T * N); ++i)
                    if (!std::isfinite(m.h_x[i])) {
                        err = "replay layer " + std::to_string(l) + ": non-finite router input (row " + std::to_string(i / (size_t) N) + " of " + std::to_string(T) + ", pos0 " + std::to_string(pos0) + ")";
                        return false;
                    }
            std::memcpy(hid.data(), m.pin_id, (size_t) n * 4);
            for (int i = 0; i < n; ++i)
                if (hid[(size_t) i] < 0 || hid[(size_t) i] >= NE) { err = "replay: router id out of range"; return false; }
            (void) xm;
            const bool oks = shared_done || shared_launch();
            if (!shared_done) m.jt.mark(l - m.lo, JoinTimes::Early, cs);
            if (!oks) {
                if (err.empty()) err = "replay layer " + std::to_string(l) + ": the window's shared-expert graph failed";
                return false;
            }
        } catch (const std::exception& e) {
            err = "replay layer " + std::to_string(l) + " (window): " + e.what();
            return false;
        }
    }
    if (batched_attn && !wb) {
        for (int t = 0; t < T; ++t) {
            if (!front(l, in ? in + (size_t) t * row : nullptr, pos0 + t, nullptr, nullptr, err, 1, t)) return false;
            if (!ok(cudaMemcpyAsync(m.sv_R.as<float>() + (size_t) t * row, m.R.p, row * 4, cudaMemcpyDeviceToDevice, cs), "save", err) ||
                !ok(cudaMemcpyAsync(m.sv_mixed.as<float>() + (size_t) (t * N), m.mixed.p, (size_t) N * 4, cudaMemcpyDeviceToDevice, cs), "save", err) ||
                !ok(cudaMemcpyAsync(m.sv_inja.as<float>() + (size_t) (t * HC), m.inj_attn.p, (size_t) HC * 4, cudaMemcpyDeviceToDevice, cs), "save", err))
                return false;
        }
        if (st.kind == LayerKind::Attention ? !attn_window(l, T, pos0, err) : !gdn_window(l, T, err)) return false;
    }
    // A one-token window of the whole model (decode): its fixed launch sequences run as CUDA graphs.
    // (Ares review 72: the last layer too - it was left to plain launches with a host-planned expert step, about
    // 0.3-0.7 ms a token of waits; its only difference, rlora_apply, is a no-op on the uncovered layers taken here.
    // QE_GRAPH_LAST=0 restores the exclusion)
    const bool graph_last = m.settings.graph_last;   // QE_GRAPH_LAST
    const bool gr = (m.graphs || m.step_now) && T == 1 && in == nullptr && out == nullptr && m.cfg.full_model && !sk::rlora().covers(l) &&
                    (graph_last || l != (int) m.g.n_layers - 1);
    if (gr) {
        if (!m.step_now && !m.one_inputs(pos0, err)) return false;
        // Zeus review 10 item 2: a layer whose experts are all planned on the device never reads the router's
        // choice on the host (no read-back) and its grouped down kernels store every row of the K planned entries
        // (no zeroing first). QE_FAST_TAIL=0 keeps both. The graphs are keyed by it.
        const bool fast_tail = m.settings.fast_tail;   // QE_FAST_TAIL
        const bool fast = (hits_dev || tr_dev) && m.resident_fast(l, st);
        const bool tf = fast_tail && fast;
        m.jt.mark(l - m.lo, JoinTimes::Start, cs);
        const bool okf = m.graph_run(st.gs[0], (m.fold_pending ? 1 : 0) + (tf ? 2 : 0), [&] {
            m.gpart = 1;
            m.t1_pd = m.t1_pend_on();
            m.t1_fast = tf || m.ahead_now;
            const bool r = front(l, nullptr, pos0, m.pin_x, m.pin_id, err, 0, 0);
            m.t1_fast = false;
            m.t1_pd = false;
            m.gpart = 0;
            return r;
        });
        bool okw = okf, shared_done = false;
        if (okw) m.jt.mark(l - m.lo, JoinTimes::Routed, cs);
        if (okw && (hits_dev || (tr_dev && fast))) {
            okw = (fast || m.ahead_now || ok(cudaEventRecord(m.ev_ids, cs), "ids event", err)) &&   // (nobody waits for it on those)
                  m.graph_run(st.gs[3], tf ? 1 : 0, [&] {
                      if (st.trellis) return m.queue_trellis_fast(l, 1, m.ids.as<int32_t>(), m.mixed.as<float>(), err);
                      m.t1_fast = tf || m.ahead_now;
                      const bool r = m.queue_hits(l, 1, m.ids.as<int32_t>(), m.mixed.as<float>(), err, Impl::ffn_images(st, 1));
                      m.t1_fast = false;
                      return r;
                  });
            hits_queued = okw;
            if (okw) okw = shared_done = m.graph_run(st.gs[1], 0, [&] { return shared_expert(l, err, Impl::ffn_images(st, 1), m.gate_with_router(1)); });
        }
        if (okw && shared_done) m.jt.mark(l - m.lo, JoinTimes::Early, cs);
        if (m.ahead_now) {
            if (!okw || !shared_done) {
                if (err.empty()) err = "replay layer " + std::to_string(l) + ": not to be queued ahead";
                return false;
            }
            m.t1_gr = m.back_from_w = true;
            const bool r = back(l, 0, nullptr, err);
            m.t1_gr = m.back_from_w = false;
            return r;
        }
        if (fast && okw && shared_done) {   // every expert planned on the device: no wait, straight to the combine
            ++m.n_fast;
            m.jt.split(l - m.lo, nullptr, nullptr, 1, 0);
            m.n_gpu += K;
            m.tick(Impl::P_FRONT);
            const bool okb = m.graph_run(st.gs[2], 0, [&] {
                m.t1_gr = true;
                bool r;
                if (m.kernel_nodes) {
                    m.back_from_w = true;
                    r = back(l, 0, nullptr, err);
                    m.back_from_w = false;
                } else {
                    r = m.dcopy({{m.parts.p, m.parts_w.p, K * N}}, "restore", err) && back(l, 0, nullptr, err);
                }
                m.t1_gr = false;
                return r;
            });
            if (!okb) {
                if (err.empty()) err = "replay layer " + std::to_string(l) + ": the combine graph failed";
                return false;
            }
            m.jt.mark(l - m.lo, JoinTimes::Done, cs);
            if (st.gs[2].exec != nullptr) m.fold_pending = st.fold_after;
            else st.fold_after = m.fold_pending;
            m.tick(Impl::P_BACK);
            return true;
        }
        if (okw && m.roll_next >= 0 && !m.roll_send(err)) return false;
        if (!okw || !ok(hits_queued ? cudaEventSynchronize(m.ev_ids) : cudaStreamSynchronize(cs), "router sync", err)) {
            if (err.empty()) err = "replay layer " + std::to_string(l) + ": the front graph failed";
            return false;
        }
        m.jt.host(l - m.lo, JoinTimes::Woke);
        std::memcpy(m.h_x.data(), m.pin_x, (size_t) N * 4);
        if (m.la.on) m.la.submit(l, m.h_x.data(), 1);
        std::memcpy(hid.data(), m.pin_id, (size_t) K * 4);
        for (int64_t k = 0; k < K; ++k)
            if (hid[(size_t) k] < 0 || hid[(size_t) k] >= m.g.n_expert) { err = "replay: router id out of range"; return false; }
        if (!shared_done && !m.graph_run(st.gs[1], 0, [&] { return shared_expert(l, err, Impl::ffn_images(st, 1), m.gate_with_router(1)); })) {
            if (err.empty()) err = "replay layer " + std::to_string(l) + ": the shared-expert graph failed";
            return false;
        }
        if (!shared_done) m.jt.mark(l - m.lo, JoinTimes::Early, cs);
    }
    for (int t = 0; t < T && !gr && !wb; ++t) {
        if (batched_attn &&
            (!ok(cudaMemcpyAsync(m.R.p, m.sv_R.as<float>() + (size_t) t * row, row * 4, cudaMemcpyDeviceToDevice, cs), "restore", err) ||
             !ok(cudaMemcpyAsync(m.inj_attn.p, m.sv_inja.as<float>() + (size_t) (t * HC), (size_t) HC * 4, cudaMemcpyDeviceToDevice, cs), "restore", err) ||
             !ok(cudaMemcpyAsync(m.bo.p, m.bo_w.as<float>() + (size_t) (t * N), (size_t) N * 4, cudaMemcpyDeviceToDevice, cs), "restore", err)))
            return false;
        if (!front(l, in ? in + (size_t) t * row : nullptr, pos0 + t, m.h_x.data() + (size_t) t * (size_t) N,
                   hid.data() + (size_t) t * (size_t) K, err, batched_attn ? 2 : 0, t))
            return false;
        // a one-token window keeps its buffers where they are: nothing overwrites them before the combine
        if (T == 1) continue;
        if (!ok(cudaMemcpyAsync(m.sv_R.as<float>() + (size_t) t * row, m.R.p, row * 4, cudaMemcpyDeviceToDevice, cs), "save", err) ||
            !ok(cudaMemcpyAsync(m.sv_mixed.as<float>() + (size_t) (t * N), m.mixed.p, (size_t) N * 4, cudaMemcpyDeviceToDevice, cs), "save", err) ||
            !ok(cudaMemcpyAsync(m.sv_inj.as<float>() + (size_t) (t * HC), m.inj_ffn.p, (size_t) HC * 4, cudaMemcpyDeviceToDevice, cs), "save", err) ||
            !ok(cudaMemcpyAsync(m.sv_w.as<float>() + (size_t) (t * K), m.w.p, (size_t) K * 4, cudaMemcpyDeviceToDevice, cs), "save", err) ||
            !ok(cudaMemcpyAsync(m.sv_shared.as<float>() + (size_t) (t * N), m.shared.p, (size_t) N * 4, cudaMemcpyDeviceToDevice, cs), "save", err))
            return false;
    }
    m.tick(Impl::P_FRONT);
    if (!Impl::step_trace_weights(m, l, T, cs, err)) return false;
    decide(l, hid.data(), T, kind.data());
    m.jt.split(l - m.lo, hid.data(), kind.data(), T, (int) K);
    if (m.use.on()) m.use.wrote(l, hid.data(), n);
    if (m.la.demand) m.la.early(l, hid.data(), kind.data(), n);
    m.tick(Impl::P_DECIDE);
    m.jt.host(l - m.lo, JoinTimes::Decided);
    Impl::step_plan_diagnostics(m, l, hid, kind, pos0, T);
    if (m.routes.on && m.routes.last.tokens == T) m.routes.decided(l, kind.data());
    try {
        if (!Impl::step_gpu_experts(m, st, l, hid, kind, hits_queued, T, cs, err)) return false;
        // the CPU's rows are computed while the device works through the uploads and the grouped launch queued
        // above; every row depends only on its own expert and activations, so the order changes no bit
        m.tick(Impl::P_GPUQ);
        m.jt.host(l - m.lo, JoinTimes::Queued);
        if (m.join_flush) { (void) cudaStreamQuery(cs); if (m.dps != nullptr) (void) cudaStreamQuery(m.dps); }
        if (!cpu_rows(l, hid.data(), kind.data(), m.h_x.data(), T, m.rows_h != nullptr ? m.rows_h : m.h_parts.data(), err)) return false;
        m.tick(Impl::P_CPU);
        m.jt.host(l - m.lo, JoinTimes::Computed);
        m.jt.mark(l - m.lo, JoinTimes::Join, cs);
        if (m.rows_h != nullptr) {   // the last window step to read this memory is behind this layer's router wait
            int32_t* here = m.rows_here();
            for (int i = 0; i < n; ++i) with_rows |= (here[i] = kind[(size_t) i] == -1 || kind[(size_t) i] == 3) != 0;
            if (with_rows && !wb && !gr) rows_from_host(m.rows_d, m.rows_here_d(), m.parts_w.as<float>(), (int) N, n, cs);
        } else for (int i = 0; i < n; ++i)
            if ((kind[(size_t) i] == -1 || kind[(size_t) i] == 3) &&
                !ok(cudaMemcpyAsync(m.parts_w.as<float>() + (size_t) i * (size_t) N, m.h_parts.data() + (size_t) i * (size_t) N,
                                    (size_t) N * 4, cudaMemcpyHostToDevice, cs), "parts up", err))
                return false;
        if (m.rows_h == nullptr) m.jt.mark(l - m.lo, JoinTimes::RowsUp, cs);
    } catch (const std::exception& e) {
        err = "replay layer " + std::to_string(l) + " experts: " + e.what();
        return false;
    }
    if (m.watch != nullptr && m.watch->sees_experts((uint32_t) l)) {   // every expert's row, before the shares are applied
        if (with_rows && wb) rows_from_host(m.rows_d, m.rows_here_d(), m.parts_w.as<float>(), (int) N, n, cs);
        with_rows = false;
        std::vector<float> rows((size_t) n * (size_t) N), share((size_t) n);
        if (!ok(cudaMemcpyAsync(rows.data(), m.parts_w.p, rows.size() * 4, cudaMemcpyDeviceToHost, cs), "expert rows", err) ||
            !ok(cudaMemcpyAsync(share.data(), T == 1 ? m.w.p : m.sv_w.p, share.size() * 4, cudaMemcpyDeviceToHost, cs), "shares", err) ||
            !ok(cudaStreamSynchronize(cs), "watch sync", err))
            return false;
        if (m.watch->experts((uint32_t) l, reinterpret_cast<const uint32_t*>(hid.data()), share.data(), rows.data(), (uint32_t) T, (uint32_t) pos0) &&
            (!ok(cudaMemcpyAsync(m.parts_w.p, rows.data(), rows.size() * 4, cudaMemcpyHostToDevice, cs), "changed rows", err) ||
             !ok(cudaStreamSynchronize(cs), "watch sync", err)))
            return false;
    }
    if (wb) return win_back();
    if (gr) {
        Impl::LayerState::GraphSlot& joined = st.gs[with_rows ? 4 : 2];
        const bool okb = m.graph_run(joined, 0, [&] {
            if (with_rows) rows_from_host(m.rows_d, m.rows_here_d(), m.parts_w.as<float>(), (int) N, n, cs);
            m.t1_gr = true;
            bool r;
            if (m.kernel_nodes) {
                m.back_from_w = true;
                r = back(l, 0, nullptr, err);
                m.back_from_w = false;
            } else {
                r = m.dcopy({{m.parts.p, m.parts_w.p, K * N}}, "restore", err) && back(l, 0, nullptr, err);
            }
            m.t1_gr = false;
            return r;
        });
        if (!okb) {
            if (err.empty()) err = "replay layer " + std::to_string(l) + ": the combine graph failed";
            return false;
        }
        m.jt.mark(l - m.lo, JoinTimes::Done, cs);
        // back() sets the fold flag on the host; a launched graph did not run it
        if (joined.exec != nullptr) m.fold_pending = st.fold_after;
        else st.fold_after = m.fold_pending;
        m.tick(Impl::P_BACK);
        return true;
    }
    for (int t = 0; t < T; ++t) {
        if ((T > 1 &&
             (!ok(cudaMemcpyAsync(m.R.p, m.sv_R.as<float>() + (size_t) t * row, row * 4, cudaMemcpyDeviceToDevice, cs), "restore", err) ||
              !ok(cudaMemcpyAsync(m.inj_ffn.p, m.sv_inj.as<float>() + (size_t) (t * HC), (size_t) HC * 4, cudaMemcpyDeviceToDevice, cs), "restore", err) ||
              !ok(cudaMemcpyAsync(m.w.p, m.sv_w.as<float>() + (size_t) (t * K), (size_t) K * 4, cudaMemcpyDeviceToDevice, cs), "restore", err) ||
              !ok(cudaMemcpyAsync(m.shared.p, m.sv_shared.as<float>() + (size_t) (t * N), (size_t) N * 4, cudaMemcpyDeviceToDevice, cs), "restore", err))) ||
            !ok(cudaMemcpyAsync(m.parts.p, m.parts_w.as<float>() + (size_t) (t * K * N), (size_t) (K * N) * 4, cudaMemcpyDeviceToDevice, cs), "restore", err))
            return false;
        if (!back(l, t, out ? out + (size_t) t * row : nullptr, err)) return false;
    }
    m.tick(Impl::P_BACK);
    return true;
}


// ---------------------------------------------------------------------------------------------- the prompt path
// A prompt read's workspace: the largest chunk (up to prompt_max, no larger than the read needs) whose buffers
// leave QE_PROMPT_KEEP_FREE_MIB of VRAM free (default 1024: a warm Nano worker's growth margin; Nano itself is
// loaded only between requests, under the assistant's inference lock, and its gate needs 4096 + 1024 MiB free);
// freed again by prompt_end, so the decode afterwards has the VRAM it had before (Nano still fits). 5120 keeps
// Nano's whole reserve free during the read too (smaller chunks).
// Physical free VRAM of the replay's device (NVML, as nvidia-smi and the assistant's speech gate read it). On
// Windows' WDDM, cudaMemGetInfo does not see other processes' memory reliably (the driver can page it out to make
// room), so a check against it could push a resident speech worker out of VRAM. Falls back to cudaMemGetInfo when
// NVML is not available.
static bool physical_free(size_t& fr) {
#if defined(_WIN32)
    struct NvmlMem { unsigned long long total, free, used; };
    using InitFn = int (*)();
    using ByBusFn = int (*)(const char*, void**);
    using MemFn = int (*)(void*, NvmlMem*);
    static HMODULE lib = [] {
        HMODULE h = LoadLibraryA("nvml.dll");
        if (h == nullptr) h = LoadLibraryA("C:\\Windows\\System32\\nvml.dll");
        if (h == nullptr) h = LoadLibraryA("C:\\Program Files\\NVIDIA Corporation\\NVSMI\\nvml.dll");
        return h;
    }();
    static void* dev = [] () -> void* {
        if (lib == nullptr) return nullptr;
        auto init = (InitFn) GetProcAddress(lib, "nvmlInit_v2");
        auto bybus = (ByBusFn) GetProcAddress(lib, "nvmlDeviceGetHandleByPciBusId_v2");
        if (init == nullptr || bybus == nullptr || init() != 0) return nullptr;
        int d = 0;
        char bus[32] = {};
        if (cudaGetDevice(&d) != cudaSuccess || cudaDeviceGetPCIBusId(bus, (int) sizeof bus, d) != cudaSuccess) { (void) cudaGetLastError(); return nullptr; }
        void* h = nullptr;
        return bybus(bus, &h) == 0 ? h : nullptr;
    }();
    if (dev != nullptr) {
        static auto mem = (MemFn) GetProcAddress(lib, "nvmlDeviceGetMemoryInfo");
        NvmlMem mi{};
        if (mem != nullptr && mem(dev, &mi) == 0) { fr = (size_t) mi.free; return true; }
    }
#endif
    size_t tot = 0;
    if (cudaMemGetInfo(&fr, &tot) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    return true;
}

bool GpuLayerReplay::Impl::vc_reclaim(int64_t to, std::string& err) {
    if (to <= vc_cur) return true;
    for (const auto& pq : lru_pend)
        if (!pq.empty()) { err = "replay: variable context: a reclaim inside an open window"; return false; }
    if (!apply_pending(err)) return false;   // adaptive copies may still target a lent slot
    if (!ok(cudaDeviceSynchronize(), "variable context drain", err)) return false;
    const int64_t from = vc_cur, NE = g.n_expert;
    long dropped = 0;
    for (size_t li = 0; li < layers.size(); ++li) {
        LayerState& st = layers[li];
        bool changed = false;
        for (int e = 0; e < (int) NE; ++e) {
            void* d = st.dev_blob[(size_t) e];
            if (d == nullptr || !vc_in(d, from, to)) continue;
            st.dev_blob[(size_t) e] = nullptr;
            if (!st.dev_cap.empty()) st.dev_cap[(size_t) e] = 0;
            gpu_set[(size_t) (lo + (int) li) * (size_t) NE + (size_t) e] = 0;
            changed = true;
            ++dropped;
        }
        if (li < lru_free.size()) {
            auto& fr = lru_free[li];
            fr.erase(std::remove_if(fr.begin(), fr.end(), [&](const std::pair<void*, uint32_t>& f) { return vc_in(f.first, from, to); }),
                     fr.end());
        }
        if (changed && !sync_tab(st, err)) return false;
    }
    vc_cur = to;
    for (VcRegion& r : vc_reg) {
        uint8_t* a = r.buf + (size_t) from * vc_row;
        if (!ok(cudaMemsetAsync(a, 0, (size_t) (to - from) * vc_row, cs), "variable context zero", err)) return false;
        if (r.top < vc_low(r)) r.top = vc_low(r);   // (a slot straddling the boundary was dropped above)
    }
    if (!ok(cudaStreamSynchronize(cs), "variable context zero sync", err)) return false;
    ++n_vc_reclaim;
    n_vc_drop += dropped;
    std::fprintf(stderr, "istos: QE_VAR_CONTEXT: cells %lld-%lld returned to attention, %ld cached experts dropped\n",
                 (long long) from, (long long) to, dropped);
    return true;
}

bool GpuLayerReplay::Impl::lend_chunk(std::string& err) {
    if (blob_chunks.size() <= 1) return false;
    if (!apply_pending(err)) return false;   // no adaptive copy may still land in the chunk
    if (!ok(cudaStreamSynchronize(cs), "loan sync", err)) return false;
    const int64_t NE = g.n_expert;
    uint8_t* c = (uint8_t*) blob_chunks.back();
    const size_t sz = blob_chunk_sizes.back();
    CacheLoans::Lent ln;
    ln.bytes = sz;
    ln.used = CacheLoans::saved_used(sz, blob_chunk_size, blob_chunk_used);
    std::vector<char> changed(layers.size(), 0);
    // the chunk's experts, and their bytes back to the host before the chunk goes (QE_LOAN_HOST_COPY=0: no copy; read
    // from the file instead)
    const size_t total = CacheLoans::collect(
        ln, c, sz, lo, hi, (int) NE, [&](int l, int e) -> const void* { return layers[(size_t) (l - lo)].dev_blob[(size_t) e]; },
        [&](int l, int e) { return lent_bytes_of(l, e); });
    if (loans.host_copy) {
    // allocated before the cache is touched: no host memory means no loan (err left empty, so the read goes on
    // with smaller chunks or windows) rather than a fatal error with the experts already out (Zeus review 01, Z3)
    ln.host.reset(new (std::nothrow) uint8_t[std::max<size_t>(total, 1)]);
    if (!ln.host) {
        std::fprintf(stderr, "istos: no host memory for a %zu MiB loan copy; the read goes on without the loan\n", total >> 20);
        return false;
    }
    {
        const auto t0 = std::chrono::steady_clock::now();
        ln.registered = cudaHostRegister(ln.host.get(), std::max<size_t>(total, 1), cudaHostRegisterDefault) == cudaSuccess;
        if (!ln.registered) (void) cudaGetLastError();
        if (prof)
            std::fprintf(stderr, "istos: loan copy of %zu MiB %s in %.0f ms\n", total >> 20, ln.registered ? "page-locked" : "not page-locked",
                         std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    for (size_t i = 0; i < ln.ex.size(); ++i) {
        const size_t b = lent_bytes_of(ln.ex[i].first, ln.ex[i].second);
        if (!ok(cudaMemcpyAsync(ln.host.get() + ln.hoff[i], c + ln.off[i], b, cudaMemcpyDeviceToHost, cs), "loan copy", err))
            return loan_unwind(ln, c, changed, false, "the copy", err);
    }
    }   // loans.host_copy
    for (const auto& [l, e] : ln.ex) {   // the experts leave the cache only now
        layers[(size_t) (l - lo)].dev_blob[(size_t) e] = nullptr;
        gpu_set[(size_t) l * (size_t) NE + (size_t) e] = 0;
        changed[(size_t) (l - lo)] = 1;
    }
    for (size_t i = 0; i < layers.size(); ++i)
        if (changed[i] && !sync_tab(layers[i], err)) return loan_unwind(ln, c, changed, true, "the table update", err);
    if (settings.loan_fail_test == 1 && !loan_fail_done) {   // QE_LOAN_FAIL_TEST=1: as if the table update had failed
        loan_fail_done = true;
        err = "QE_LOAN_FAIL_TEST=1";
        return loan_unwind(ln, c, changed, true, "the table update", err);
    }
    if (!ok(cudaStreamSynchronize(cs), "loan sync", err)) return loan_unwind(ln, c, changed, true, "the sync", err);
    if (settings.loan_fail_test == 2 && !loan_fail_done) {   // QE_LOAN_FAIL_TEST=2: as if the sync had failed
        loan_fail_done = true;
        err = "QE_LOAN_FAIL_TEST=2";
        return loan_unwind(ln, c, changed, true, "the sync", err);
    }
    ln.pointed.assign(ln.ex.size(), 0);
    for (size_t i = 0; i < ln.ex.size() && ln.host; ++i) {
        std::atomic<uint8_t*>& hb = hs.at(ln.ex[i].first, ln.ex[i].second);
        uint8_t* expected = nullptr;
        if (hb.compare_exchange_strong(expected, ln.host.get() + ln.hoff[i])) ln.pointed[i] = 1;
    }
    cudaFree(c);
    blob_chunks.pop_back();
    blob_chunk_sizes.pop_back();
    blob_chunk_used = blob_chunk_size = 0;   // the next carve starts a fresh chunk
    loans.lent_bytes += sz;
    // always noted (rarely: the first five, then every 50th): a loan's host copy is page-locked RAM for the whole read
    if (prof || ++loans.n_loans <= 5 || loans.n_loans % 50 == 0)
        std::fprintf(stderr, "istos: lent a cache chunk of %zu MiB (%zu experts), host copy %zu MiB%s\n", sz >> 20, ln.ex.size(),
                     ln.host ? total >> 20 : (size_t) 0, ln.host ? (ln.registered ? " page-locked" : " not page-locked") : " (none: QE_LOAN_HOST_COPY=0)");
    loans.lent.push_back(std::move(ln));
    return true;
}

bool GpuLayerReplay::Impl::restore_lent(std::string& err) {
    if (loans.lent.empty()) return true;
    const int64_t NE = g.n_expert;
    std::vector<char> changed(layers.size(), 0);
    // A failure leaves the record lent (Zeus review 01, Z2): its experts leave the GPU again and its host copy, which
    // the host store may point at, stays allocated and registered, so a server that carries on after a cancelled read
    // computes those experts from valid bytes; a later prompt_end tries the restore again.
    while (!loans.lent.empty()) {
        void* c = nullptr;
        auto undo = [&](CacheLoans::Lent& ln) {
            (void) cudaStreamSynchronize(cs);
            (void) cudaGetLastError();
            if (c != nullptr) {
                for (const auto& [l, e] : ln.ex) {
                    LayerState& st = layers[(size_t) (l - lo)];
                    uint8_t* p = (uint8_t*) st.dev_blob[(size_t) e];
                    if (p != nullptr && p >= (uint8_t*) c && p < (uint8_t*) c + ln.bytes) {
                        st.dev_blob[(size_t) e] = nullptr;
                        gpu_set[(size_t) l * (size_t) NE + (size_t) e] = 0;
                        changed[(size_t) (l - lo)] = 1;
                    }
                }
                if (!blob_chunks.empty() && blob_chunks.back() == c) {
                    blob_chunks.pop_back();
                    blob_chunk_sizes.pop_back();
                }
                cudaFree(c);
                (void) cudaGetLastError();
            }
            // Even a failed allocation (c == nullptr) may follow a successful return of an older chunk.
            blob_chunk_used = blob_chunk_size = 0;
            for (size_t i = 0; i < layers.size(); ++i) {
                std::string e2;
                if (changed[i]) (void) sync_tab(layers[i], e2);
            }
            loans.lent.push_back(std::move(ln));
            return false;
        };
        CacheLoans::Lent ln = std::move(loans.lent.back());
        loans.lent.pop_back();
        if (cudaMalloc(&c, ln.bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            c = nullptr;
            err = "replay: the expert cache's loan could not be taken back (no VRAM)";
            return undo(ln);
        }
        blob_chunks.push_back(c);
        blob_chunk_sizes.push_back(ln.bytes);
        blob_chunk_size = ln.bytes;
        blob_chunk_used = ln.used;
        if (ln.host) {   // from the copy taken at the loan
            for (size_t i = 0; i < ln.ex.size(); ++i) {
                const auto [l, e] = ln.ex[i];
                LayerState& st = layers[(size_t) (l - lo)];
                uint8_t* dev = (uint8_t*) c + ln.off[i];
                if (!ok(cudaMemcpyAsync(dev, ln.host.get() + ln.hoff[i], lent_bytes_of(l, e), cudaMemcpyHostToDevice, cs), "loan upload", err))
                    return undo(ln);
                st.dev_blob[(size_t) e] = dev;
                gpu_set[(size_t) l * (size_t) NE + (size_t) e] = 1;
                changed[(size_t) (l - lo)] = 1;
            }
            if (!ok(cudaStreamSynchronize(cs), "loan upload", err)) return undo(ln);
            for (size_t i = 0; i < ln.ex.size(); ++i)
                if (ln.pointed[i]) hs.at(ln.ex[i].first, ln.ex[i].second).store(nullptr);
            if (ln.registered) cudaHostUnregister(ln.host.get());
            loans.lent_bytes -= ln.bytes;
            continue;
        }
        // the experts back: from the host store where they are, else read from the file into the staging
        for (size_t b0 = 0; b0 < ln.ex.size(); b0 += (size_t) kStageBlobs) {
            const int nb = (int) std::min<size_t>((size_t) kStageBlobs, ln.ex.size() - b0);
            const uint8_t* src[kStageBlobs] = {};
            std::atomic<bool> bad{false};
            std::function<void(int)> rd = [&](int i) {
                const auto [l, e] = ln.ex[b0 + (size_t) i];
                LayerState& st = layers[(size_t) (l - lo)];
                const uint8_t* h = hs.at(l, e).load(std::memory_order_acquire);
                if (h == nullptr) {
                    std::string e2;
                    uint8_t* dst = pin_stage + (size_t) i * max_blob;
                    if (!model->expert_blob_read(st.lt, e, dst, e2)) bad.store(true);
                    h = dst;
                }
                src[i] = h;
            };
            read_pool().run(nb, rd);
            if (bad.load()) { err = "replay: an expert of the loan could not be read back"; return undo(ln); }
            for (int i = 0; i < nb; ++i) {
                const auto [l, e] = ln.ex[b0 + (size_t) i];
                LayerState& st = layers[(size_t) (l - lo)];
                uint8_t* dev = (uint8_t*) c + ln.off[b0 + (size_t) i];
                if (!ok(cudaMemcpyAsync(dev, src[i], expert_bytes(st.lt, e), cudaMemcpyHostToDevice, cs), "loan upload", err))
                    return undo(ln);
                st.dev_blob[(size_t) e] = dev;
                gpu_set[(size_t) l * (size_t) NE + (size_t) e] = 1;
                changed[(size_t) (l - lo)] = 1;
            }
            if (!ok(cudaStreamSynchronize(cs), "loan upload", err)) return undo(ln);   // the staging is reused
        }
        loans.lent_bytes -= ln.bytes;
    }
    for (size_t i = 0; i < layers.size(); ++i)
        if (changed[i] && !sync_tab(layers[i], err)) return false;
    return true;
}

int GpuLayerReplay::prompt_begin(int64_t n, std::string& err, int64_t start) {
    Impl& m = *p_;
    if (!m.cache_ready(err)) return -1;
    if (prompt_chunk_max() <= 0 || n <= 0) return 0;
    const bool tune = m.settings.depth_auto;
    if (tune) {
        if (start < 0 || start > m.max_cells || n > m.max_cells - start) {
            err = "replay: prompt outside the configured context";
            return -1;
        }
        m.depth.trial = {};
        m.depth.trial.started = PromptDepthPolicy::Clock::now();
    }
    // QE_VERIFY_CACHE=1 (diagnostic): every cached expert's VRAM bytes against the model file's, and every stored
    // expert's host bytes too, before the read; mismatches are printed
    if (m.settings.verify_cache != 0) {   // QE_VERIFY_CACHE
        const int64_t NE = m.g.n_expert;
        std::vector<uint8_t> a(m.max_blob), b(m.max_blob);
        long n_dev = 0, bad_dev = 0, n_host = 0, bad_host = 0;
        long n_tr = 0, bad_tr = 0, dup_tr = 0, fail_tr = 0;
        if (!ok(cudaStreamSynchronize(m.cs), "verify", err)) return -1;
        if (m.dps != nullptr && !ok(cudaStreamSynchronize(m.dps), "verify", err)) return -1;
        for (int l = m.lo; l < m.hi; ++l) {
            Impl::LayerState& st = m.layers[(size_t) (l - m.lo)];
            if (st.trellis) {   // a packed layer's slots: each holder's own bytes, and no slot listed for two experts
                std::vector<std::pair<uintptr_t, int>> held;
                for (int e = 0; e < (int) NE; ++e) {
                    const void* dv = st.dev_blob[(size_t) e];
                    if (dv == nullptr) continue;
                    held.emplace_back((uintptr_t) dv, e);
                    if ((unsigned long long) (uintptr_t) dv != st.tab_h[(size_t) e]) {
                        if (++bad_tr <= 10) std::fprintf(stderr, "istos: verify: layer %d expert %d: device table entry differs from its slot\n", l, e);
                    }
                    const size_t bytes = expert_bytes(st.lt, e);
                    std::string e2;
                    ++n_tr;
                    if (!m.model->expert_blob_to(st.lt, e, b.data(), e2) ||
                        cudaMemcpy(a.data(), dv, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
                        (void) cudaGetLastError();
                        ++fail_tr;
                        continue;
                    }
                    if (std::memcmp(a.data(), b.data(), bytes) != 0) {
                        if (++bad_tr <= 10) std::fprintf(stderr, "istos: verify: packed expert %d of layer %d differs from the file\n", e, l);
                    }
                }
                std::sort(held.begin(), held.end());
                for (size_t k = 1; k < held.size(); ++k)
                    if (held[k].first == held[k - 1].first && ++dup_tr <= 10)
                        std::fprintf(stderr, "istos: verify: layer %d experts %d and %d share a slot\n", l, held[k - 1].second, held[k].second);
                continue;
            }
            const size_t bytes = (size_t) st.lt.experts.blob_bytes();
            for (int e = 0; e < (int) NE; ++e) {
                const void* dv = st.dev_blob[(size_t) e];
                const uint8_t* hv = m.hs.at(l, e).load();
                if (dv == nullptr && hv == nullptr) continue;
                std::string e2;
                if (!m.model->expert_blob_to(st.lt, e, b.data(), e2)) continue;
                if (dv != nullptr) {
                    ++n_dev;
                    if (cudaMemcpy(a.data(), dv, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) { (void) cudaGetLastError(); continue; }
                    if (std::memcmp(a.data(), b.data(), bytes) != 0) {
                        if (++bad_dev <= 10) std::fprintf(stderr, "istos: verify: cached expert %d of layer %d differs from the file\n", e, l);
                    }
                }
                if (hv != nullptr) {
                    ++n_host;
                    if (std::memcmp(hv, b.data(), bytes) != 0) {
                        if (++bad_host <= 10) std::fprintf(stderr, "istos: verify: stored expert %d of layer %d differs from the file\n", e, l);
                    }
                }
            }
        }
        std::fprintf(stderr, "istos: verify: %ld cached experts, %ld differ; %ld stored, %ld differ\n", n_dev, bad_dev, n_host, bad_host);
        size_t nfree = 0;
        for (const auto& f : m.lru_free) nfree += f.size();
        std::fprintf(stderr, "istos: verify: %ld packed slots checked, %ld differ, %ld shared, %ld unreadable; lru free slots %zu\n",
                     n_tr, bad_tr, dup_tr, fail_tr, nfree);
        // QE_VERIFY_CACHE=2: any packed mismatch, shared slot, unreadable slot, or no packed slot at all fails the read
        if (m.settings.verify_cache >= 2 && (bad_tr > 0 || dup_tr > 0 || fail_tr > 0 || n_tr == 0 || bad_dev > 0)) {
            err = "replay: QE_VERIFY_CACHE found a bad cache slot";
            return -1;
        }
    }
    // the read's memory policy (model/prompt_memory.hpp): the VRAM to leave free, the chunk sizes to try, and how
    // much of the expert cache it may borrow
    const size_t keep = m.settings.prompt_keep_free;   // QE_PROMPT_KEEP_FREE_MIB
    auto order = prompt_chunk_order(n, m.prompt_max);
    if (order.empty()) return 0;
    const size_t loan_cap = m.settings.prompt_loan_cap;   // QE_PROMPT_LOAN_MIB
    double room = 0.0;   // QE_RAM_ADAPT: the RAM free above the light level, less 512 MiB
    if (m.ram_adapt) {
        std::string e0;
        if (!m.ram_tick(e0)) { err = e0; return -1; }
        room = Impl::avail_gib() - m.ram_light - 0.5;
    }
    size_t loan_limit = prompt_loan_limit(loan_cap, m.lru, m.ram_adapt, room);
    if (tune) {
        // KV, model and draft state already exist. Recheck available memory every
        // request. Size the WHOLE suffix before taking any expert out of service.
        size_t free_bytes = 0;
        if (!physical_free(free_bytes)) return 0;
        room = Impl::avail_gib() - m.ram_light - 0.5;
        loan_limit = m.lru ? 0 : prompt_loan_limit(loan_limit, false, true, room);
        std::vector<PromptDepthPolicy::Option> candidates;
        const int ceiling = order.front();
        for (int c : order) {
            if (c > ceiling) continue;
            size_t need = 0;
            std::string e;
            if (!m.alloc_prompt_ws(c, e, &need)) continue;
            const auto loan = PromptDepthPolicy::required_loan(need, free_bytes, keep, loan_limit, m.blob_chunk_sizes);
            if (loan != PromptDepthPolicy::impossible) candidates.push_back({c,loan});
        }
        const int chosen = m.depth.select(start, n, candidates, m.settings.prompt_fixed);
        if (!chosen) return 0;
        order.clear();
        for (const auto& c : candidates) if (c.chunk <= chosen) order.push_back(c.chunk);
        m.depth.trial.rows = n;
        m.depth.trial.bucket = PromptDepthPolicy::bucket(start,n);
    }
    auto can_lend = [&]() {
        if (!tune) return m.loans.may_borrow(loan_limit);
        if (!PromptDepthPolicy::may_lend(loan_limit, m.loans.lent_bytes, m.blob_chunk_sizes)) return false;
        return Impl::avail_gib() >= m.ram_light + 0.5 + (double)m.blob_chunk_sizes.back() / 1073741824.0;
    };
    if (std::exchange(m.pw_kept, false) && m.pw->T >= n) {   // the last read's buffers hold this one
        if (m.prof) std::fprintf(stderr, "istos: prompt read of %lld tokens in the kept buffers of %d\n", (long long) n, m.pw->T);
        return m.pw->T;
    }
    for (int c : order) {
        for (;;) {
            m.pw.reset();
            std::string e;
            size_t fr = 0, need = 0;
            // estimated first, so a size that would cut into the reserve is never allocated even briefly
            if (m.alloc_prompt_ws(c, e, &need) && physical_free(fr) && fr < need + keep) {
                if (m.prof)
                    std::fprintf(stderr, "istos: prompt chunk %d would need %zu MiB, %zu MiB free; %zu MiB lent\n", c, need >> 20,
                                 fr >> 20, m.loans.lent_bytes >> 20);
                if (!can_lend()) break;
                if (!m.lend_chunk(err)) { if (!err.empty()) return -1; break; }
                continue;
            }
            const bool got = m.alloc_prompt_ws(c, e);
            if (!got) (void) cudaGetLastError();
            if (got && physical_free(fr) && fr >= keep) {
                if (tune) {
                    m.depth.trial.chunk = c;
                    m.depth.trial.loan = m.loans.lent_bytes;
                    std::fprintf(stderr, "istos: depth prompt n=%lld pos=%lld chunk=%d loan_mib=%zu free_mib=%zu\n",
                                 (long long)n, (long long)start, c, m.loans.lent_bytes >> 20, fr >> 20);
                }
                if (m.prof)
                    std::fprintf(stderr, "istos: prompt read of %lld tokens in chunks of %d (%zu MiB free after the buffers; %zu MiB of the cache lent)\n",
                                 (long long) n, c, fr >> 20, m.loans.lent_bytes >> 20);
                return c;
            }
            (void) cudaGetLastError();
            m.pw.reset();
            if (m.prof)
                std::fprintf(stderr, "istos: prompt chunk %d does not fit (%s, %zu MiB free; %zu MiB lent)\n", c,
                             got ? "allocated" : "no allocation", fr >> 20, m.loans.lent_bytes >> 20);
            // borrow another chunk of the cache for this size, up to the cap
            if (!can_lend()) break;
            if (!m.lend_chunk(err)) { if (!err.empty()) return -1; break; }
        }
    }
    if (!m.restore_lent(err)) return -1;
    return 0;   // no chunk leaves the reserve: the read goes through windows
}

bool GpuLayerReplay::prompt_end(std::string& err) {
    const bool measure = p_->settings.depth_auto && p_->depth.trial.chunk != 0;
    const auto t0 = measure ? PromptDepthPolicy::Clock::now() : PromptDepthPolicy::Clock::time_point{};
    // small buffers stay for the next read (QE_PROMPT_KEEP_TOKENS), but not with the depth tuning, which times whole reads
    p_->pw_kept = p_->pw && p_->pw->T <= p_->settings.prompt_keep_tokens && p_->loans.lent_bytes == 0 && !p_->settings.depth_auto;
    if (!p_->pw_kept) p_->pw.reset();
    const bool restored = p_->restore_lent(err);
    if (measure) {
        auto& t = p_->depth.trial;
        if (restored && t.done == t.rows) {
            const auto end = PromptDepthPolicy::Clock::now();
            const double ms = std::chrono::duration<double, std::milli>(end - t.started).count();
            const double ret = std::chrono::duration<double, std::milli>(end - t0).count();
            p_->depth.observe(ms);
            std::fprintf(stderr, "istos: depth finish chunk=%d rows=%lld ms=%.3f restore_ms=%.3f\n",
                         t.chunk, (long long)t.done, ms, ret);
        }
        t = {};
    }
    return restored;
}

int GpuLayerReplay::prompt_chunk_max() const {
    const Impl& m = *p_;
    // an active residual adapter is applied in the chunk too (QE_ADAPTER_PROMPT=0: such reads go through windows)
    return sk::rlora().loaded() && !m.adapter_prompt ? 0 : m.prompt_max;
}

// The prompt path's workspace for chunks of up to TTi tokens (every buffer scales with the chunk).
bool GpuLayerReplay::Impl::alloc_prompt_ws(int TTi, std::string& err, size_t* est) {
    Impl& m = *this;
    namespace mq = strata::prefill::mmq;
    const auto& g = m.g;
    const int64_t N = g.n_embd, HC = g.hc, D = HC * N, LR = g.hc_lr, C = g.ssm_conv_channels, ZV = g.ssm_value_dim;
    const int64_t HV = g.ssm_v_heads, NH = g.n_head, HD = g.head_dim, NKV = g.n_head_kv, IQ = g.idx_q_heads, ID = g.idx_key_dim;
    const int64_t NE = g.n_expert, K = g.n_expert_used, FF = g.n_ff;
    cudaStream_t cs = m.cs;
    (void) HV; (void) NE;
    auto w = std::make_unique<Impl::PromptWs>();
    const size_t TT = (size_t) TTi, f = 4, h = 2, TK = TT * (size_t) K;
    std::string e;
    size_t gub = 0, db = 0;
    for (const Impl::LayerState& st : m.layers) {
        gub = std::max(gub, (size_t) (st.lt.experts.gate_bytes + st.lt.experts.up_bytes));
        db = std::max(db, (size_t) st.lt.experts.down_bytes);
    }
    w->gub_cap = gub;
    w->db_cap = db;
    size_t xq = 0, hq = 0;
    for (const Impl::LayerState& st : m.layers) {
        (void) st;
        xq = std::max(xq, mq::q8_bytes((int64_t) TK, N));
        hq = std::max(hq, mq::q8_bytes((int64_t) TK, FF));
    }
    // Buffers that are never live at the same time share one arena (QE_PROMPT_ALIAS=0: each its own): a GDN layer's
    // mixer buffers, a QSA layer's, and the routed experts' (with the embedding and PLE scratch, used only before
    // layer 0 and at the start of layer 1, before any expert half of that layer). Each kind is fully rewritten
    // where it is used.
    struct Piece { Dev* d; size_t n; };
    const std::vector<Piece> gdn = {
        {&w->qkv, TT * (size_t) C * f}, {&w->z, TT * (size_t) ZV * f}, {&w->ab, TT * (size_t) (2 * HV) * f},
        {&w->gate, TT * (size_t) HV * f}, {&w->beta, TT * (size_t) HV * f}, {&w->hbuf, TT * (size_t) C * f},
        {&w->y, TT * (size_t) ZV * f}, {&w->y_h, TT * (size_t) ZV * h}};
    const std::vector<Piece> qsa = {
        {&w->Kc, TT * (size_t) (NKV * HD) * f}, {&w->Vc, TT * (size_t) (NKV * HD) * f},
        {&w->Qf, TT * (size_t) (NH * 2 * HD) * f}, {&w->q, TT * (size_t) (NH * HD) * f}, {&w->idx_raw, TT * (size_t) ID * f},
        {&w->q_idx, TT * (size_t) (IQ * ID) * f}, {&w->sel_ids, TT * (size_t) m.cap * 4},
        {&w->attn, TT * (size_t) (NH * HD) * f}, {&w->attn_h, TT * (size_t) (NH * HD) * h}};
    const std::vector<Piece> ffn = {
        {&w->logits, TT * (size_t) NE * f}, {&w->sgate, TT * (size_t) FF * f}, {&w->sup, TT * (size_t) FF * f},
        {&w->sh_h, TT * (size_t) FF * h}, {&w->shared, TT * (size_t) N * f}, {&w->sg, TT * f}, {&w->Xq, xq + 4096},
        {&w->GU, TK * (size_t) (2 * FF) * f}, {&w->H, TK * (size_t) FF * f}, {&w->Hq, hq + 4096}, {&w->Dm, TK * (size_t) N * f},
        {&w->emb, TT * (size_t) N * f}, {&w->e16, TT * (size_t) N * h}, {&w->val, TT * (size_t) N * f}};
    // the PLE block (layer 1) writes qkv and hbuf (gdn group) while reading emb, e16 and val (ffn group). With aliasing
    // every group starts at the arena's offset 0, so groups DO share memory: these five are disjoint only because of
    // where they fall in their groups (the gdn pieces end before emb starts). The layout below checks that and
    // refuses an overlapping one (Zeus review 02, Z8). gated is outside the arena. The PLE runs at a QSA layer's start
    // too: there qsa's buffers are not live yet, and the PLE's own outputs go to R before the layer's mixer starts.
    const bool alias = settings.prompt_alias;   // QE_PROMPT_ALIAS
    bool okv = true;
    auto al = [](size_t x) { return (x + 255) & ~(size_t) 255; };
    // A prompt_grouped layer runs none of the MMQ products, so its activation rows lie in Xq, and its scratch in GU, H and
    // Hq, which are neighbours in the arena (438 MiB less for chunks of 8,192 tokens on Qwen4-35B-A3B)
    const size_t gx_rows = TT * (size_t) (N / 32) * 36, gx_scratch = sk::native_expert_scratch_bytes((int64_t) TK, FF);
    const bool gx_shared = alias && gx_rows <= xq + 4096 &&
                           gx_scratch <= al(TK * (size_t) (2 * FF) * f) + al(TK * (size_t) FF * f) + hq + 4096;
    if (est != nullptr) {   // the same sizes as below, plus the GEMM's dequantisation scratch (fp16) and a margin
        size_t total = 0, big = 0;
        for (const auto* grp : {&gdn, &qsa, &ffn}) {
            size_t sg = 0;
            for (const Piece& pc : *grp) sg += al(pc.n);
            big = std::max(big, sg);
            total += sg;
        }
        size_t rest = 0;
        for (size_t n : {TT * 4, TT * (size_t) sk::kStepCount * 4, TT * (size_t) D * f, TT * (size_t) HC * f, TT * (size_t) D * h,
                         TT * (size_t) LR * f, TT * (size_t) LR * h, TT * (size_t) D * f, TT * (size_t) HC * f, TT * (size_t) N * f,
                         TT * (size_t) N * h, TT * (size_t) N * h, TT * (size_t) N * f,
                         (size_t) Impl::kSelBatch * (size_t) m.max_blocks * f, TK * 4, TK * f, TK * 4, TK * 4,
                         (size_t) (2 * (NE + NE / Impl::kGroup + 2) + Impl::kGroup + 2) * 4, TK * 4,
                         (size_t) Impl::kGroup * gub + Impl::kMmqTail, (size_t) Impl::kGroup * db + Impl::kMmqTail, TT * 4 * f,
                         m.ps == nullptr ? (size_t) 0 : (size_t) 2 * Impl::kGroup * m.max_blob})
            rest += al(n);
        if (m.any_prompt_grouped)
            rest += (gx_shared ? (size_t) 0 : al(gx_rows) + al(gx_scratch)) + al((size_t) (NE / Impl::kGroup + 2) * Impl::kGxSlot);
        const size_t scratch = (size_t) std::max<int64_t>(NH * 2 * HD * N, C * N) * 2;
        if (m.draft_taps.p) rest += al((size_t) kDraftTaps * TT * (size_t) N * f);
        *est = (alias ? big : total) + rest + scratch + ((size_t) 64 << 20);
        return true;
    }
    if (alias) {
        size_t big = 0;
        for (const auto* grp : {&gdn, &qsa, &ffn}) {
            size_t s = 0;
            for (const Piece& pc : *grp) s += al(pc.n);
            big = std::max(big, s);
        }
        okv = w->arena.alloc(big, e);
        std::vector<std::pair<const Dev*, std::pair<size_t, size_t>>> span;   // each piece's [offset, end) in the arena
        for (const auto* grp : {&gdn, &qsa, &ffn}) {
            size_t off = 0;
            for (const Piece& pc : *grp) {
                if (okv) pc.d->view(w->arena.as<uint8_t>() + off, pc.n);
                span.push_back({pc.d, {off, off + pc.n}});
                off += al(pc.n);
            }
        }
        auto at = [&](const Dev* d) {
            for (const auto& sp : span) if (sp.first == d) return sp.second;
            return std::pair<size_t, size_t>{0, 0};
        };
        for (const Dev* wr : {&w->qkv, &w->hbuf})
            for (const Dev* rd : {&w->emb, &w->e16, &w->val}) {
                const auto a = at(wr), b = at(rd);
                if (a.first < b.second && b.first < a.second) {
                    err = "replay: the prompt workspace's PLE buffers overlap in the shared arena (QE_PROMPT_ALIAS=0 avoids it)";
                    return false;
                }
            }
    } else {
        for (const auto* grp : {&gdn, &qsa, &ffn})
            for (const Piece& pc : *grp) okv = okv && pc.d->alloc(pc.n, e);
    }
    const bool okk = okv &&
        (!m.draft_taps.p || w->draft_taps.alloc((size_t) kDraftTaps * TT * (size_t) N * f, e)) &&
        w->tok.alloc(TT * 4, e) && w->steps.alloc(TT * (size_t) sk::kStepCount * 4, e) && w->R.alloc(TT * (size_t) D * f, e) &&
        w->grs.alloc(TT * (size_t) HC * f, e) && w->xn16.alloc(TT * (size_t) D * h, e) && w->lo.alloc(TT * (size_t) LR * f, e) &&
        w->lo16.alloc(TT * (size_t) LR * h, e) && w->gated.alloc(TT * (size_t) D * f, e) && w->inj.alloc(TT * (size_t) HC * f, e) &&
        w->mixed.alloc(TT * (size_t) N * f, e) && w->mixed_bf.alloc(TT * (size_t) N * h, e) && w->mixed_h.alloc(TT * (size_t) N * h, e) &&
        w->bo.alloc(TT * (size_t) N * f, e) &&
        w->sel_scores.alloc((size_t) Impl::kSelBatch * (size_t) m.max_blocks * f, e) &&
        w->ids.alloc(TK * 4, e) && w->w.alloc(TK * f, e) && w->slot.alloc(TK * 4, e) && w->src.alloc(TK * 4, e) &&
        w->bounds.alloc((size_t) (2 * (NE + NE / Impl::kGroup + 2) + Impl::kGroup + 2) * 4, e) && w->ident.alloc(TK * 4, e) &&
        w->grp_gu.alloc((size_t) Impl::kGroup * gub + Impl::kMmqTail, e) && w->grp_d.alloc((size_t) Impl::kGroup * db + Impl::kMmqTail, e) &&
        w->pgate.alloc(TT * 4 * f, e) &&
        (m.ps == nullptr || w->pstage.alloc((size_t) 2 * Impl::kGroup * m.max_blob, e)) &&
        (!m.any_trellis || (w->tr_ptr.alloc((size_t) (NE + Impl::kGroup) * 8, e) &&
                            w->tr_gmix.alloc((size_t) (NE / Impl::kGroup + 2) * Impl::kGrpSlot, e)));
    if (!okk) { err = "replay: no VRAM for the prompt path's workspace (" + e + ")"; return false; }
    if (m.any_prompt_grouped && gx_shared) {
        w->gx_q8.view(w->Xq.p, gx_rows);
        w->gx_scr.view(w->GU.p, gx_scratch);
    }
    if (m.any_prompt_grouped &&
        ((!gx_shared && (!w->gx_q8.alloc(gx_rows, e) || !w->gx_scr.alloc(gx_scratch, e))) ||
         !w->gx_plan.alloc((size_t) (NE / Impl::kGroup + 2) * Impl::kGxSlot, e) ||
         cudaHostAlloc((void**) &w->pin_gx, (size_t) (NE / Impl::kGroup + 2) * Impl::kGxSlot, cudaHostAllocDefault) != cudaSuccess)) {
        err = "replay: no memory for the prompt path's grouped expert buffers (" + e + ")";
        return false;
    }
    if ((m.any_trellis && cudaHostAlloc((void**) &w->pin_trptr, (size_t) (NE + Impl::kGroup) * 8, cudaHostAllocDefault) != cudaSuccess) ||
        (m.any_trellis && cudaHostAlloc((void**) &w->pin_trgmix, (size_t) (NE / Impl::kGroup + 2) * Impl::kGrpSlot, cudaHostAllocDefault) != cudaSuccess) ||
        cudaHostAlloc((void**) &w->pin_ids, TK * 4, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &w->pin_tab, (2 * TK + 2 * (size_t) NE + 64) * 4, cudaHostAllocDefault) != cudaSuccess) {
        err = "replay: no page-locked memory for the prompt path";
        return false;
    }
    // the dequantisation scratch: the largest dense projection (attn_q: 12288 x 2560)
    if (!w->gemm.init(cs, std::max<int64_t>(NH * 2 * HD * N, C * N), e)) { err = "replay: prompt GEMM: " + e; return false; }
    w->mmq = std::make_unique<mq::Context>();
    w->T = TTi;
    try { mq::iota(w->ident.as<int32_t>(), (int64_t) TK, cs); } catch (const std::exception& ex) { err = std::string("replay prompt: ") + ex.what(); return false; }
    m.pw = std::move(w);
    return true;
}

// The table rows of n tokens, each from the token and the two before it, into ple_hashed; prev moves along.
void GpuLayerReplay::Impl::hash_ple_rows(Impl& m, const int32_t* tokens, int n, int32_t* prev) {
    m.ple_hashed.resize((size_t) n * sk::PLE_N_HEADS);
    for (int t = 0; t < n; ++t) {
        sk::ngram_rows(&tokens[t], prev, 1, m.ple_consts, m.ple_hashed.data() + (size_t) t * sk::PLE_N_HEADS);
        prev[0] = prev[1];
        prev[1] = tokens[t];
    }
}

// The rows in ple_hashed, read into ple_rows; those that issue_batch asked for are waited for.
bool GpuLayerReplay::Impl::gather_ple_rows(Impl& m, int T, std::vector<float>& ple_rows, std::string& err) {
    const auto t0 = std::chrono::steady_clock::now();
    const bool read = m.ple_table.gather_batch(m.ple_hashed.data(), (size_t) T, ple_rows, err);
    m.pc_ple += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return read;
}

// The chunk's inputs: the tokens and step records uploaded, the embeddings broadcast to the residual streams and the
// PLE rows asked for (layer 1 waits for them and uploads them; with QE_PLE_AHEAD=0 they are read here, into the
// caller's ple_rows); ends with the sync hstep needs.
bool GpuLayerReplay::Impl::prompt_inputs(Impl& m, const PromptWs& w, float* R, const int32_t* tokens,
                                         std::vector<float>& ple_rows, int64_t pos0, int T, cudaStream_t cs,
                                         std::string& err) {
    namespace pf = strata::prefill;
    const auto& g = m.g;
    const int64_t N = g.n_embd;
    // ---- embeddings broadcast to the streams; the step records of every position
    std::vector<int32_t> hstep((size_t) T * sk::kStepCount);
    for (int t = 0; t < T; ++t) sk::qsa_step_fill(hstep.data() + (size_t) t * sk::kStepCount, pos0 + t, m.s);
    if (!ok(cudaMemcpyAsync(w.tok.p, tokens, (size_t) T * 4, cudaMemcpyHostToDevice, cs), "tokens", err) ||
        !ok(cudaMemcpyAsync(w.steps.p, hstep.data(), hstep.size() * 4, cudaMemcpyHostToDevice, cs), "steps", err))
        return false;
    m.embed.gather_dev(w.tok.as<int32_t>(), T, w.emb.as<float>(), cs);
    pf::gr_broadcast(w.emb.as<float>(), R, T, cs);
    // the PLE rows (layer 1), one table request. New text costs up to 16 random SSD reads a token (MEASURED 144 ms for
    // 4,096 tokens), so the request goes out here at the latest and is waited for where layer 1 needs it; the chunk
    // before this one has usually sent it already (prompt_ffn).
    if (m.lo <= 1 && m.hi > 1) {
        hash_ple_rows(m, tokens, T, m.ple_prev);
        if (m.settings.ple_ahead) m.ple_table.issue_batch(m.ple_hashed.data(), (size_t) T);
        else if (!gather_ple_rows(m, T, ple_rows, err)) return false;
    }
    if (!ok(cudaStreamSynchronize(cs), "prompt inputs", err)) return false;   // hstep leaves scope below; cheap
    return true;
}

// Layer 1's PLE block over the chunk: ple_rows uploaded, the key and value products and the post-ops; it syncs before
// returning, as ple_rows is pageable host memory.
bool GpuLayerReplay::Impl::prompt_ple(Impl& m, const PromptWs& w, strata::prefill::Gemm& gm, float* R,
                                      const std::vector<float>& ple_rows, int T, cudaStream_t cs, std::string& err) {
    namespace pf = strata::prefill;
    const auto& g = m.g;
    const int64_t N = g.n_embd;
    // ---- the PLE block over the chunk (prefill.cpp:2560-2596)
    if (!ok(cudaMemcpyAsync(w.emb.p, ple_rows.data(), ple_rows.size() * 4, cudaMemcpyHostToDevice, cs), "ple rows", err)) return false;
    float *key = w.qkv.as<float>(), *qn = w.hbuf.as<float>(), *pgated = w.gated.as<float>();   // [T][10240] each
    pf::to_bf16(w.emb.as<float>(), w.e16.as<uint16_t>(), (int64_t) T * N, cs);
    gm.bf16(w.e16.as<uint16_t>(), m.plew.key_bf16, key, T, sk::NG_HC_DIM, N);
    sk::ple_key_lora_rows(m.plew, w.emb.as<float>(), N, key, sk::NG_HC_DIM, T, cs);
    gm.bf16(w.e16.as<uint16_t>(), m.plew.value_bf16, w.val.as<float>(), T, N, N);
    sk::native_ple_postops_batch(key, R, w.val.as<float>(), m.ple_hist.as<float>(), m.plew, qn, pgated,
                                 w.pgate.as<float>(), T, cs);
    if (!ok(cudaStreamSynchronize(cs), "ple", err)) return false;   // ple_rows is pageable host memory
    return true;
}

// The hyper-connection read of one half of layer l: the norm, the down/up and inject projections and the mixed input
// (for the attention half, also the block drafter's tap).
bool GpuLayerReplay::Impl::prompt_hc_read(Impl& m, PromptWs& w, strata::prefill::Gemm& gm, float* R, int l, int half,
                                          int T, cudaStream_t cs, std::string& err) {
    namespace pf = strata::prefill;
    const auto& g = m.g;
    const int64_t N = g.n_embd, HC = g.hc, D = HC * N, LR = g.hc_lr;
    const char* pre = half == 0 ? "hc_attn_" : "hc_ffn_";
    const WeightRef *wn = m.need(l, (std::string(pre) + "norm.weight").c_str(), err),
                    *wd = m.need(l, (std::string(pre) + "down.weight").c_str(), err),
                    *wu = m.need(l, (std::string(pre) + "up.weight").c_str(), err),
                    *wi = m.need(l, (std::string(pre) + "inject.weight").c_str(), err);
    if (!wn || !wd || !wu || !wi) return false;
    const uint16_t *down = strata::core::NativeDense::hc_bf16_view(*wd, cs, 0, 0),
                   *up = strata::core::NativeDense::hc_bf16_view(*wu, cs, 1, 0);
    if (!down || !up || !wi->data) { err = "replay prompt: a hyper-connection projection has no BF16 values"; return false; }
    // ---- the hyper-connection read of this half
    pf::gr_norm_rs(R, (const float*) wn->data, EPS, w.grs.as<float>(), w.xn16.as<uint16_t>(), T, cs);
    gm.bf16(w.xn16.as<uint16_t>(), down, w.lo.as<float>(), T, LR, D);
    pf::gr_silu(w.lo.as<float>(), w.lo16.as<uint16_t>(), T, cs);
    gm.bf16(w.lo16.as<uint16_t>(), up, w.gated.as<float>(), T, D, LR);
    gm.bf16(w.xn16.as<uint16_t>(), (const uint16_t*) wi->data, w.inj.as<float>(), T, HC, D);
    pf::gr_mix_r(R, w.grs.as<float>(), (const float*) wn->data, w.gated.as<float>(), w.mixed.as<float>(),
                 w.mixed_bf.as<uint16_t>(), T, cs, w.mixed_h.as<uint16_t>());
    if (half == 0 && !m.capture_draft_tap(w.draft_taps, w.T, l, 0, T, w.mixed.as<float>(), err)) return false;
    return true;
}

// The GDN mixer of layer l over the chunk: the projections, gates, convolution and recurrence over the layer's state,
// and the output projection into bo.
bool GpuLayerReplay::Impl::prompt_gdn(Impl& m, const PromptWs& w, strata::prefill::Gemm& gm, const LayerState& st,
                                      int l, const uint16_t* xh, const uint16_t* xb, int T, cudaStream_t cs,
                                      std::string& err) {
    namespace pf = strata::prefill;
    const auto& g = m.g;
    const int64_t N = g.n_embd, C = g.ssm_conv_channels, ZV = g.ssm_value_dim;
    const int64_t HV = g.ssm_v_heads;
    const WeightRef *wqkv = m.need(l, "attn_qkv.weight", err), *wg = m.need(l, "attn_gate.weight", err),
                    *wout = m.need(l, "ssm_out.weight", err), *wa = m.need(l, "ssm_alpha.weight", err),
                    *wb = m.need(l, "ssm_beta.weight", err), *wc = m.need(l, "ssm_conv1d.weight", err),
                    *wnm = m.need(l, "ssm_norm.weight", err), *wdt = m.need(l, "ssm_dt.bias", err),
                    *wsa = m.need(l, "ssm_a", err);
    if (!wqkv || !wg || !wout || !wa || !wb || !wc || !wnm || !wdt || !wsa) return false;
    if (!wqkv->native_data || !wg->native_data || !wout->native_data) { err = "replay prompt: GDN projection not native"; return false; }
    float* state = st.gdn.as<float>();
    float* conv = state + g.ssm_state_size * HV * g.ssm_state_size;
    gm.native(xh, wqkv->native_type, wqkv->native_data, w.qkv.as<float>(), T, C, N);
    gm.native(xh, wg->native_type, wg->native_data, w.z.as<float>(), T, ZV, N);
    gm.bf16(xb, (const uint16_t*) wa->data, w.ab.as<float>(), T, HV, N, 2 * HV);
    gm.bf16(xb, (const uint16_t*) wb->data, w.ab.as<float>() + HV, T, HV, N, 2 * HV);
    pf::gdn_gates(w.ab.as<float>(), (const float*) wdt->data, (const float*) wsa->data, w.gate.as<float>(), w.beta.as<float>(), T, cs);
    pf::gdn_conv(conv, w.qkv.as<float>(), (const float*) wc->data, w.hbuf.as<float>(), T, EPS, cs);
    pf::gdn_recurrence(state, w.hbuf.as<float>(), w.gate.as<float>(), w.beta.as<float>(), w.z.as<float>(),
                       (const float*) wnm->data, EPS, w.y.as<float>(), w.y_h.as<uint16_t>(), T, cs);
    gm.native(w.y_h.as<uint16_t>(), wout->native_type, wout->native_data, w.bo.as<float>(), T, N, ZV);
    return true;
}

// The QSA attention mixer of layer l over the chunk: the projections, the K/V and indexer appends to the layer's
// cache, the block selection, the attention and the output projection into bo.
bool GpuLayerReplay::Impl::prompt_attention(Impl& m, const PromptWs& w, strata::prefill::Gemm& gm,
                                            const LayerState& st, int l, const uint16_t* xh, const uint16_t* xb,
                                            const int32_t* steps, int64_t pos0, int T, cudaStream_t cs,
                                            std::string& err) {
    namespace pf = strata::prefill;
    const auto& g = m.g;
    const int64_t N = g.n_embd;
    const int64_t NH = g.n_head, HD = g.head_dim, NKV = g.n_head_kv, IQ = g.idx_q_heads, ID = g.idx_key_dim;
    const WeightRef *wik = m.need(l, "indexer.k_proj.weight", err), *wq = m.need(l, "attn_q.weight", err),
                    *wk = m.need(l, "attn_k.weight", err), *wv = m.need(l, "attn_v.weight", err),
                    *wo = m.need(l, "attn_output.weight", err), *wiq = m.need(l, "indexer.q_proj.weight", err),
                    *wqn = m.need(l, "attn_q_norm.weight", err), *wkn = m.need(l, "attn_k_norm.weight", err),
                    *wiqn = m.need(l, "indexer.q_norm.weight", err), *wikn = m.need(l, "indexer.k_norm.weight", err);
    if (!wik || !wq || !wk || !wv || !wo || !wiq || !wqn || !wkn || !wiqn || !wikn) return false;
    if (!wq->native_data || !wo->native_data) { err = "replay prompt: QSA projection not native"; return false; }
    for (auto [wkv, dst] : {std::pair{wk, w.Kc.as<float>()}, std::pair{wv, w.Vc.as<float>()}}) {
        if (wkv->native_data) gm.native(xh, wkv->native_type, wkv->native_data, dst, T, NKV * HD, N);
        else if (wkv->data && !wkv->quantized()) gm.bf16(xb, (const uint16_t*) wkv->data, dst, T, NKV * HD, N);
        else { err = "replay prompt: QSA key/value projection neither native nor BF16"; return false; }
    }
    gm.native(xh, wq->native_type, wq->native_data, w.Qf.as<float>(), T, NH * 2 * HD, N);
    gm.bf16(xb, (const uint16_t*) wik->data, w.idx_raw.as<float>(), T, ID, N);
    // Before the selection width is exceeded every logical ID is used. Keep the
    // key append and pooling for later rows, but omit all dead query work.
    const bool bounded = m.settings.depth_auto;
    const bool identity = bounded && PromptDepthPolicy::all_selected(pos0 + T, m.cap);
    if (!identity) gm.bf16(xb, (const uint16_t*) wiq->data, w.q_idx.as<float>(), T, IQ * ID, N);
    pf::rms_rows(w.Kc.as<float>(), (const float*) wkn->data, (int64_t) T * NKV, HD, HD, EPS, cs);
    pf::rope(w.Kc.as<float>(), T, NKV, HD, NKV * HD, pos0, sk::rope_scaling(), cs);
    if (m.packed_kv()) m.append_kv_steps(st, steps, w.Kc.as<float>(), w.Vc.as<float>(), T);
    else if (m.float_kv())
        pf::kv_append(w.Kc.as<float>(), w.Vc.as<float>(), T, pos0, st.page_table.as<int32_t>(), m.s.page_size, st.k_q.as<uint16_t>(),
                      st.v_q.as<uint16_t>(), nullptr, nullptr, nullptr, nullptr, cs);
    else pf::kv_append(w.Kc.as<float>(), w.Vc.as<float>(), T, pos0, st.page_table.as<int32_t>(), m.s.page_size,
                       nullptr, nullptr, st.k_q.as<int8_t>(), st.v_q.as<int8_t>(), st.k_scale.as<uint16_t>(),
                       st.v_scale.as<uint16_t>(), cs);
    pf::split_q(w.Qf.as<float>(), w.q.as<float>(), T, cs);
    pf::rms_rows(w.q.as<float>(), (const float*) wqn->data, (int64_t) T * NH, HD, HD, EPS, cs);
    pf::rope(w.q.as<float>(), T, NH, HD, NH * HD, pos0, sk::rope_scaling(), cs);
    if (!identity) {
        pf::rms_rows(w.q_idx.as<float>(), (const float*) wiqn->data, (int64_t) T * IQ, ID, ID, EPS, cs);
        pf::rope(w.q_idx.as<float>(), T, IQ, ID, IQ * ID, pos0, sk::rope_scaling(), cs);
    }
    const sk::QsaIndexerBuffers ib{st.idx_tail.as<float>(), st.idx_dead.as<float>(), st.idx_pooled.as<float>(),
                                   st.idx_block_pos.as<int32_t>()};
    sk::native_qsa_indexer_append_batch(w.idx_raw.as<float>(), T, pos0, 0, (const float*) wikn->data, EPS, ib, m.s,
                                        m.max_cells, sk::rope_scaling(), cs);
    const int tiles = m.settings.qsa_tiles;
    if (tiles == 2 && m.tile_stats.p == nullptr &&
        (!m.tile_scores.alloc((size_t) Impl::kSelBatch * (size_t) m.max_blocks * sizeof(float), err) ||
         !m.tile_stats.alloc(2 * sizeof(unsigned long long), err) ||
         !ok(cudaMemsetAsync(m.tile_stats.p, 0, 2 * sizeof(unsigned long long), cs), "tile stats", err)))
        return false;
    for (int t0 = 0; t0 < T; t0 += Impl::kSelBatch) {
        const int nb = std::min(Impl::kSelBatch, T - t0);
        const int32_t* st0 = steps + (size_t) t0 * sk::kStepCount;
        int32_t* selected = w.sel_ids.as<int32_t>() + (size_t) t0 * (size_t) m.cap;
        const int64_t end = pos0 + t0 + nb;
        if (bounded && PromptDepthPolicy::all_selected(end, m.cap)) {
            // The reference kernel takes its identity branch before any score load.
            sk::qsa_block_topk_ref(w.sel_scores.as<float>(), st0, nb, m.max_blocks, m.cap, m.s, selected, cs);
            continue;
        }
        // No CUDA graph here. Keep the original score stride and tail cell.
        const int64_t reach = bounded ? PromptDepthPolicy::blocks(end, m.s.idx_block) : -1;
        const float* qi = w.q_idx.as<float>() + (size_t) t0 * (size_t) (IQ * ID);
        if (tiles != 1)
            sk::qsa_block_scores(st.idx_pooled.as<float>(), st.idx_dead.as<float>(), qi, st0, nb, m.max_blocks, m.s,
                                 w.sel_scores.as<float>(), cs, reach);
        if (tiles != 0)
            qsa_scores_tiled(st.idx_pooled.as<float>(), st.idx_dead.as<float>(), qi, st0, nb, m.max_blocks, end / m.s.idx_block,
                             tiles == 2 ? m.tile_scores.as<float>() : w.sel_scores.as<float>(), cs);
        if (tiles == 2)
            qsa_scores_compare(w.sel_scores.as<float>(), m.tile_scores.as<float>(), st0, nb, m.max_blocks,
                               m.tile_stats.as<unsigned long long>(), cs);
        sk::qsa_block_topk(w.sel_scores.as<float>(), st0, nb, m.max_blocks, m.cap, m.s, selected, cs, reach);
    }
    const auto pools = m.attn_pools(st);
    if (m.packed_keys()) sk::fwht256_inplace_cuda(w.q.as<float>(), T * NH, cs);
    if (!sk::qsa_prompt_attn_batch(w.q.as<float>(), pools, w.sel_ids.as<int32_t>(), steps, m.cap, m.s, w.attn.as<float>(), T, cs))
        for (int t0 = 0; t0 < T; t0 += Impl::kMaxWindow) {
            const int nb = std::min(Impl::kMaxWindow, T - t0);
            attn_decode_batch(w.q.as<float>() + (size_t) t0 * (size_t) (NH * HD), pools,
                              w.sel_ids.as<int32_t>() + (size_t) t0 * (size_t) m.cap, steps + (size_t) t0 * sk::kStepCount,
                              m.cap, m.s, m.attn_scratch_w.as<float>(), w.attn.as<float>() + (size_t) t0 * (size_t) (NH * HD), nb, cs);
        }
    if (m.packed_kv()) sk::fwht256_inplace_cuda(w.attn.as<float>(), T * NH, cs);
    pf::gate_attn(w.attn.as<float>(), w.Qf.as<float>(), w.attn_h.as<uint16_t>(), T, cs);
    gm.native(w.attn_h.as<uint16_t>(), wo->native_type, wo->native_data, w.bo.as<float>(), T, N, NH * HD);
    return true;
}

// The FFN half of layer l over the chunk: the router and shared expert, speculative reads, the grouping, the experts
// group by group and the combine into bo. One function: its syncs and events guard the buffers it refills. next: the
// n_next tokens of the chunk after this one, whose table rows are asked for while the card works (null: none).
bool GpuLayerReplay::Impl::prompt_ffn(Impl& m, const PromptWs& w, strata::prefill::Gemm& gm, LayerState& st, int l,
                                      const uint16_t* xh, const uint16_t* xb, int T, const int32_t* next, int n_next,
                                      cudaStream_t cs, std::string& err) {
    namespace pf = strata::prefill;
    namespace mq = strata::prefill::mmq;
    const auto& g = m.g;
    const int64_t N = g.n_embd;
    const int64_t NE = g.n_expert, K = g.n_expert_used, FF = g.n_ff;
    // ---- router, shared expert
    const WeightRef *wr = m.need(l, "ffn_gate_inp.weight", err), *wgi = m.need(l, "ffn_gate_inp_shexp.weight", err),
                    *wsg = m.need(l, "ffn_gate_shexp.weight", err), *wsu = m.need(l, "ffn_up_shexp.weight", err),
                    *wsd = m.need(l, "ffn_down_shexp.weight", err);
    if (!wr || !wgi || !wsg || !wsu || !wsd) return false;
    if (!wsg->native_data || !wsu->native_data || !wsd->native_data) { err = "replay prompt: shared expert not native"; return false; }
    gm.bf16(xb, (const uint16_t*) wr->data, w.logits.as<float>(), T, NE, N);
    pf::route(w.logits.as<float>(), w.ids.as<int32_t>(), w.w.as<float>(), T, NE, cs);
    if (!ok(cudaMemcpyAsync(w.pin_ids, w.ids.p, (size_t) (T * K) * 4, cudaMemcpyDeviceToHost, cs), "ids down", err)) return false;
    if (m.ev_idsdown != nullptr && !ok(cudaEventRecord(m.ev_idsdown, cs), "ids event", err)) return false;
    gm.native(xh, wsg->native_type, wsg->native_data, w.sgate.as<float>(), T, FF, N);
    gm.native(xh, wsu->native_type, wsu->native_data, w.sup.as<float>(), T, FF, N);
    pf::swiglu_pair(w.sgate.as<float>(), w.sup.as<float>(), w.sh_h.as<uint16_t>(), T, cs);
    gm.native(w.sh_h.as<uint16_t>(), wsd->native_type, wsd->native_data, w.shared.as<float>(), T, N, FF);
    gm.bf16(xb, (const uint16_t*) wgi->data, w.sg.as<float>(), T, 1, N);
    if (next != nullptr) {
        // tens of ms of host work for new text; the SSD then reads the rows while the other layers run
        int32_t prev[2] = {m.ple_prev[0], m.ple_prev[1]};
        hash_ple_rows(m, next, n_next, prev);
        m.ple_table.issue_batch(m.ple_hashed.data(), (size_t) n_next);
    }
    { const auto t0 = std::chrono::steady_clock::now();
    if (m.spec_slots < 0) {
        m.spec_slots = m.settings.prompt_spec;   // QE_PROMPT_SPEC
        if (m.spec_slots > 0 &&
            (cudaHostAlloc((void**) &m.spec_buf, (size_t) m.spec_slots * m.max_blob, cudaHostAllocDefault) != cudaSuccess ||
             cudaEventCreateWithFlags(&m.ev_spec, cudaEventDisableTiming) != cudaSuccess ||
             cudaEventCreateWithFlags(&m.ev_route, cudaEventDisableTiming) != cudaSuccess)) {
            (void) cudaGetLastError();
            m.spec_slots = 0;
        }
        m.spec_of.assign((size_t) NE, -1);
    }
    // no slot of an earlier layer (or of a chunk that failed partway) may be taken for this one
    std::fill(m.spec_of.begin(), m.spec_of.end(), -1);
    if (m.spec_slots > 0 && T >= 1024 && !st.trellis) {
        const auto ts0 = std::chrono::steady_clock::now();
        // the routing's event, then reads while it is not there (the previous layer's uploads from the
        // buffer must be over before it is refilled: ev_spec)
        if (!ok(cudaEventRecord(m.ev_route, cs), "route event", err) ||
            !ok(cudaEventSynchronize(m.ev_spec), "spec event", err))
            return false;
        std::vector<std::pair<float, int32_t>> cand;
        for (int32_t e = 0; e < (int32_t) NE; ++e)
            if (st.dev_blob[(size_t) e] == nullptr &&
                m.hs.at(l, e).load(std::memory_order_acquire) == nullptr)
                cand.emplace_back(m.heat.empty() ? 0.0f : m.heat[(size_t) l * (size_t) NE + (size_t) e], e);
        std::stable_sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        m.read_pool();   // starts the read threads; their count sizes the batch below
        const int batch = std::max(1, m.read_threads);
        int used = 0;
        bool not_ready = false;
        while (used < m.spec_slots && used < (int) cand.size() &&
               (not_ready = cudaEventQuery(m.ev_route) == cudaErrorNotReady)) {
            const int nb = std::min({batch, m.spec_slots - used, (int) cand.size() - used});
            std::function<void(int)> rd = [&](int k) {
                const int32_t e = cand[(size_t) (used + k)].second;
                std::string e2;
                if (m.model->expert_blob_read(st.lt, e, m.spec_buf + (size_t) (used + k) * m.max_blob, e2))
                    m.spec_of[(size_t) e] = used + k;
            };
            (m.read_threads > 1 ? m.rpool : m.pool).run(nb, rd);
            used += nb;
        }
        if (not_ready) (void) cudaGetLastError();   // only the query's not-ready status, no launch error
        m.pc_spec_read += used;
        m.pc_spec_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - ts0).count();
    }
    // the ids only (everything queued before them is done too: the page-locked tables and plans the
    // previous layer uploaded on this stream are free); the shared expert may still be running
    if (!ok(m.ev_idsdown != nullptr ? cudaEventSynchronize(m.ev_idsdown) : cudaStreamSynchronize(cs), "router sync", err)) return false;
    m.pc_router += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }
    // ---- the host's grouping: the chunk's routed pairs sorted by expert (pair order within one)
    const int n = (int) (T * K);
    std::vector<int32_t> cnt((size_t) NE, 0), off((size_t) NE + 1, 0), order;
    for (int i = 0; i < n; ++i) {
        const int32_t e = w.pin_ids[i];
        if (e < 0 || e >= NE) { err = "replay prompt: router id out of range"; return false; }
        ++cnt[(size_t) e];
    }
    if (m.use.on()) m.use.read(l, cnt.data());
    for (int64_t e = 0; e < NE; ++e) {
        off[(size_t) e + 1] = off[(size_t) e] + cnt[(size_t) e];
        if (cnt[(size_t) e] > 0) order.push_back((int32_t) e);
    }
    int32_t *slot_h = w.pin_tab, *src_h = w.pin_tab + n, *bounds_h = w.pin_tab + 2 * n;
    {
        std::vector<int32_t> fill(off.begin(), off.end() - 1);
        for (int i = 0; i < n; ++i) {
            const int32_t r = fill[(size_t) w.pin_ids[i]]++;
            slot_h[i] = r;
            src_h[r] = i / (int) K;
        }
    }
    const size_t ne = order.size(), ng = (ne + Impl::kGroup - 1) / Impl::kGroup;
    for (size_t j = 0; j < ne; ++j) bounds_h[j] = off[(size_t) order[j]];
    bounds_h[ne] = n;
    for (size_t gi = 0; gi < ng; ++gi)
        for (size_t i = 0; i <= (size_t) Impl::kGroup; ++i)
            bounds_h[ne + 1 + gi * (Impl::kGroup + 1) + i] =
                bounds_h[std::min(ne, gi * Impl::kGroup + i)] - bounds_h[gi * Impl::kGroup];
    const size_t nb_ints = ne + 1 + ng * (Impl::kGroup + 1);
    if (!ok(cudaMemcpyAsync(w.slot.p, slot_h, (size_t) n * 4, cudaMemcpyHostToDevice, cs), "slots", err) ||
        !ok(cudaMemcpyAsync(w.src.p, src_h, (size_t) n * 4, cudaMemcpyHostToDevice, cs), "sources", err) ||
        !ok(cudaMemcpyAsync(w.bounds.p, bounds_h, nb_ints * 4, cudaMemcpyHostToDevice, cs), "bounds", err))
        return false;
    // ---- the experts, sixteen to a launch, every one on the GPU: a cached expert is read where it
    // is, another one is staged from the host store for its group
    const int gt = st.lt.experts.gate_up_type, dt = st.lt.experts.down_type;
    const size_t gub = (size_t) (st.lt.experts.gate_bytes + st.lt.experts.up_bytes), db = (size_t) st.lt.experts.down_bytes;
    const size_t blob_bytes = (size_t) st.lt.experts.blob_bytes();
    if (st.prompt_grouped) sk::quantize_q8_1_rows(w.mixed.as<float>(), T, N, w.gx_q8.p, cs);
    else if (!st.trellis) mq::quantize(w.mixed.as<float>(), w.src.as<int32_t>(), w.Xq.p, gt, N, N, n, cs);
    // where each expert of a group comes from: the cache, the host store, or (past the store's cap)
    // the model file, assembled by the workers into one half of the page-locked staging. The next
    // group's reads run while the GPU works on this one (QE_PROMPT_OVERLAP=0: one group at a time);
    // a half is refilled once the uploads from it have completed (its event).
    const uint8_t* gsrc[2][Impl::kGroup] = {};
    auto read_group = [&](size_t gi, int hf) -> bool {
        const size_t j0 = gi * Impl::kGroup, j1 = std::min(ne, j0 + Impl::kGroup);
        const uint8_t** src = gsrc[hf];
        int need_read[Impl::kGroup], n_read = 0;
        for (size_t j = j0; j < j1; ++j) {
            const int32_t e = order[j];
            src[j - j0] = nullptr;
            if (!m.stage_all && st.dev_blob[(size_t) e] != nullptr) continue;
            src[j - j0] = m.hs.at(l, e).load(std::memory_order_acquire);
            if (src[j - j0] == nullptr && !m.spec_of.empty() && m.spec_of[(size_t) e] >= 0) {
                src[j - j0] = m.spec_buf + (size_t) m.spec_of[(size_t) e] * m.max_blob;
                ++m.pc_spec_hit;
            }
            if (src[j - j0] == nullptr) need_read[n_read++] = (int) (j - j0);
        }
        if (n_read == 0) return true;
        {
            const auto t0 = std::chrono::steady_clock::now();
            if (!ok(cudaEventSynchronize(m.ev_stage[hf]), "staging event", err)) return false;
            m.pc_stage += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        }
        std::atomic<bool> bad{false};
        std::function<void(int)> rd = [&](int i) {
            const int q = need_read[i];
            std::string e2;
            const uint8_t* got = m.host_get(l, st.lt, order[j0 + (size_t) q], e2);
            if (got == nullptr) {   // past the cap: this group's own copy
                uint8_t* dst = m.pin_stage + ((size_t) hf * Impl::kGroup + (size_t) q) * m.max_blob;
                if (!(m.prompt_readfile ? m.model->expert_blob_read(st.lt, order[j0 + (size_t) q], dst, e2)
                                        : m.model->expert_blob_to(st.lt, order[j0 + (size_t) q], dst, e2))) bad.store(true);
                got = dst;
            }
            src[q] = got;
        };
        const auto t0 = std::chrono::steady_clock::now();
        m.read_pool().run(n_read, rd);
        m.pc_read += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        m.pc_file += n_read;
        if (bad.load()) { err = "replay prompt: an expert could not be read"; return false; }
        return true;
    };
    if (ng > 0 && !read_group(0, 0)) return false;
    for (size_t gi = 0; gi < ng; ++gi) {
        const size_t j0 = gi * Impl::kGroup, j1 = std::min(ne, j0 + Impl::kGroup);
        const int ngx = (int) (j1 - j0);
        const int hf = (int) (gi & 1);
        const uint8_t** src = gsrc[hf];
        if (!m.prompt_overlap && gi > 0 && !read_group(gi, hf)) return false;
        int64_t maxr = 0;
        // the uploads on the copy stream into this half of the device staging, once the gathers of
        // the group that used the half before have read it; the group's work waits for them, so
        // the next group's uploads overlap this group's products (QE_PROMPT_COPY_STREAM=0: one stream)
        const bool cps = m.ps != nullptr;
        cudaStream_t up = cps ? m.ps : cs;
        uint8_t* stg = cps ? w.pstage.as<uint8_t>() + (size_t) hf * Impl::kGroup * m.max_blob : m.pcie_stage.as<uint8_t>();
        if (cps && !ok(cudaStreamWaitEvent(up, m.ev_gathered[hf], 0), "staging wait", err)) return false;
        bool staged_any = false;
        for (size_t j = j0; j < j1; ++j) {
            const int32_t e = order[j];
            if (!m.stage_all && st.dev_blob[(size_t) e] != nullptr) continue;
            if (!ok(cudaMemcpyAsync(stg + (j - j0) * m.max_blob, src[j - j0], expert_bytes(st.lt, e), cudaMemcpyHostToDevice, up), "expert stage", err)) return false;
            ++m.pc_staged;
            staged_any = true;
        }
        if (cps && staged_any && gi >= 2 && st.trellis) ++m.pc_reuse;   // trellis layers only: where the race was
        if (!ok(cudaEventRecord(m.ev_stage[hf], up), "staging event", err)) return false;   // the host half is free after this
        if (cps && (!ok(cudaEventRecord(m.ev_copied[hf], up), "staging event", err) ||
                    !ok(cudaStreamWaitEvent(cs, m.ev_copied[hf], 0), "staging wait", err)))
            return false;
        if (st.trellis) {
            // the group's launches, one per projection and bit width present (a uniform pack: one per
            // projection, as before): each expert's SEGMENT pointer and row range, built in this group's
            // slot of the page-locked array (rewritten only at the next layer, after its router sync),
            // then gate, up, swiglu and down on the tensor cores (model/trellis_gemm.hpp)
            const TrellisLayer& tl = *st.lt.trellis;
            const TrellisProj* projs[3] = {&tl.gate, &tl.up, &tl.down};
            uint8_t* hs = w.pin_trgmix + gi * Impl::kGrpSlot;
            size_t at = 0;
            auto put = [&](size_t bytes) { const size_t o = (at + 7) & ~(size_t) 7; at = o + bytes; return o; };
            struct GL { int q, k, n; int64_t maxr; size_t o_p, o_lo, o_hi; };
            std::vector<GL> gl;
            std::vector<const uint8_t*> devs((size_t) ngx);
            for (size_t j = j0; j < j1; ++j) {
                const int32_t e = order[j];
                maxr = std::max<int64_t>(maxr, cnt[(size_t) e]);
                const uint8_t* dev = m.stage_all ? nullptr : (const uint8_t*) st.dev_blob[(size_t) e];
                if (dev == nullptr) dev = stg + (j - j0) * m.max_blob;
                devs[j - j0] = dev;
            }
            for (int q = 0; q < 3; ++q)
                for (int k : {1, 2, 3, 4, 8}) {   // 8: int8-row files, or an FP8 pack's
                    int n = 0;
                    for (size_t j = j0; j < j1; ++j) n += projs[q]->k(order[j]) == k;
                    if (n == 0) continue;
                    GL L{q, k, n, 0, put((size_t) n * 8), put((size_t) n * 4), put((size_t) n * 4)};
                    if (at > Impl::kGrpSlot) { err = "replay prompt: the trellis group plan does not fit its slot"; return false; }
                    auto* ptr = (unsigned long long*) (hs + L.o_p);
                    auto* lo = (int32_t*) (hs + L.o_lo);
                    auto* hi = (int32_t*) (hs + L.o_hi);
                    int idx = 0;
                    for (size_t j = j0; j < j1; ++j) {
                        const int32_t e = order[j];
                        if (projs[q]->k(e) != k) continue;
                        const size_t so = q == 0 ? 0 : q == 1 ? tl.gate_bytes(e) : tl.gate_bytes(e) + tl.up_bytes(e);
                        ptr[idx] = (unsigned long long) (devs[j - j0] + so);
                        lo[idx] = bounds_h[j];
                        hi[idx] = bounds_h[j + 1];
                        L.maxr = std::max<int64_t>(L.maxr, cnt[(size_t) e]);
                        ++idx;
                    }
                    gl.push_back(L);
                }
            uint8_t* dg = w.tr_gmix.as<uint8_t>() + gi * Impl::kGrpSlot;
            if (!ok(cudaMemcpyAsync(dg, hs, at, cudaMemcpyHostToDevice, cs), "trellis group plan", err)) return false;
            const int64_t r0 = bounds_h[j0], nr = bounds_h[j1] - r0;
            try {
                for (int pass = 0; pass < 3; ++pass) {   // gate and up, then swiglu, then down
                    if (pass == 1) { trellis_swiglu_rows(w.GU.as<float>(), w.H.as<float>(), r0, nr, (int) FF, cs); continue; }
                    for (const GL& L : gl) {
                        if ((pass == 0) != (L.q < 2)) continue;
                        const auto* bp = (const unsigned long long*) (dg + L.o_p);
                        const auto* lo = (const int32_t*) (dg + L.o_lo);
                        const auto* hi = (const int32_t*) (dg + L.o_hi);
                        if (st.fp8) {   // an FP8 pack (its k 8 is int8-row's too, so the pack decides): the FP8 product; down then its edit
                            if (L.q < 2)
                                fp8_gemm(bp, lo, hi, L.n, (int) L.maxr, w.mixed.as<float>(), w.src.as<int32_t>(), N, w.GU.as<float>(),
                                         2 * FF, L.q == 0 ? 0 : (int) FF, (int) FF, (int) N, st.fp8_wo_gu, cs);
                            else {
                                fp8_gemm(bp, lo, hi, L.n, (int) L.maxr, w.H.as<float>(), nullptr, FF, w.Dm.as<float>(),
                                         N, 0, (int) N, (int) FF, st.fp8_wo_d, cs);
                                fp8_edit_rows(bp, lo, hi, L.n, (int) L.maxr, st.fp8_edit, w.H.as<float>(), w.Dm.as<float>(), N,
                                              st.fp8_dir.as<float>(), (int) N, (int) FF, cs);
                            }
                            continue;
                        }
                        const void* lut = m.tr_table(st, L.q, L.k);
                        if (L.q < 2)
                            trellis_gemm(bp, 0, lo, hi, L.n, (int) L.maxr, w.mixed.as<float>(), w.src.as<int32_t>(), N, w.GU.as<float>(),
                                         2 * FF, L.q == 0 ? 0 : (int) FF, (int) FF, (int) N, L.k, lut, cs);
                        else
                            trellis_gemm(bp, 0, lo, hi, L.n, (int) L.maxr, w.H.as<float>(), nullptr, FF, w.Dm.as<float>(),
                                         N, 0, (int) N, (int) FF, L.k, lut, cs);
                    }
                }
            } catch (const std::exception& ex) {
                err = std::string("replay prompt: ") + ex.what();
                return false;
            }
            // the kernels read the staged blobs in place (no gather copy, unlike the native path), so
            // this half of the device staging is free only after the last down launch (Ares 015 #1)
            if (cps && !ok(cudaEventRecord(m.ev_gathered[hf], cs), "staging event", err)) return false;
            if (m.prompt_overlap && gi + 1 < ng && !read_group(gi + 1, hf ^ 1)) return false;
            if (!m.prompt_overlap && !ok(cudaEventSynchronize(m.ev_stage[hf]), "staging event", err)) return false;
            continue;
        }
        if (st.prompt_grouped) {
            // no MMQ product for this layer's formats: the decode window's grouped kernel (gate/up, SwiGLU
            // and down in one call) over this group, reading the blobs in place; entries are the group's
            // sorted rows (ent_tok: their tokens' q8_1 rows, ent_dst: relative rows of Dm from r0)
            uint8_t* hs = w.pin_gx + gi * Impl::kGxSlot;
            auto* gptr = (unsigned long long*) hs;
            for (size_t j = j0; j < j1; ++j) {
                const int32_t e = order[j];
                const uint8_t* dev = m.stage_all ? nullptr : (const uint8_t*) st.dev_blob[(size_t) e];
                if (dev == nullptr) dev = stg + (j - j0) * m.max_blob;
                gptr[j - j0] = (unsigned long long) dev;
            }
            std::memcpy(hs + 8 * Impl::kGroup, &ngx, 4);
            uint8_t* dg = w.gx_plan.as<uint8_t>() + gi * Impl::kGxSlot;
            if (!ok(cudaMemcpyAsync(dg, hs, 8 * Impl::kGroup + 4, cudaMemcpyHostToDevice, cs), "grouped expert plan", err)) return false;
            const int64_t r0 = bounds_h[j0], nr = bounds_h[j1] - r0;
            try {
                sk::native_expert_grouped(st.gpu_layout, (const unsigned long long*) dg,
                                          w.bounds.as<int32_t>() + ne + 1 + gi * (Impl::kGroup + 1),
                                          (const int32_t*) (dg + 8 * Impl::kGroup), w.ident.as<int32_t>(),
                                          w.src.as<int32_t>() + r0, Impl::kGroup, std::max<int64_t>(nr, 1), w.gx_q8.p,
                                          w.gx_scr.p, w.Dm.as<float>() + (size_t) r0 * (size_t) N, cs, ngx);
            } catch (const std::exception& ex) {
                err = std::string("replay prompt: ") + ex.what();
                return false;
            }
            // the kernel reads the staged blobs in place: this half is free after it
            if (cps && !ok(cudaEventRecord(m.ev_gathered[hf], cs), "staging event", err)) return false;
            if (m.prompt_overlap && gi + 1 < ng && !read_group(gi + 1, hf ^ 1)) return false;
            if (!m.prompt_overlap && !ok(cudaEventSynchronize(m.ev_stage[hf]), "staging event", err)) return false;
            continue;
        }
        // the group's experts into the MMQ group buffers: one launch for the group (the same bytes as one
        // gather_native each; a prompt made 5,200 launches with ~22 ms of GPU idle between them, Nsight
        // 2026-12-05). Unaligned blobs or QE_PROMPT_GATHER_GROUP=0: one launch per expert, as before.
        const bool gather_group = m.settings.prompt_gather_group;   // QE_PROMPT_GATHER_GROUP
        mq::GatherGroup gg;
        gg.n = ngx;
        for (size_t j = j0; j < j1; ++j) {
            const int32_t e = order[j];
            maxr = std::max<int64_t>(maxr, cnt[(size_t) e]);
            const uint8_t* dev = m.stage_all ? nullptr : (const uint8_t*) st.dev_blob[(size_t) e];
            if (dev == nullptr) dev = stg + (j - j0) * m.max_blob;
            gg.blob[j - j0] = dev;
        }
        const size_t g_up = (size_t) st.lt.experts.gate_bytes, g_down = g_up + (size_t) st.lt.experts.up_bytes;
        if (!(gather_group && g_up == gub / 2 &&
              mq::gather_native_group(gg, g_up, gub / 2, g_down, db, w.grp_gu.p, gub, w.grp_d.p, db, cs, 0, nullptr,
                                      Impl::kMmqTail)))
            for (int q = 0; q < ngx; ++q) {
                const uint8_t* dev = gg.blob[q];
                mq::gather_native(dev, dev + g_up, gub / 2, dev + g_down, db, w.grp_gu.as<uint8_t>() + (size_t) q * gub,
                                  w.grp_d.as<uint8_t>() + (size_t) q * db, cs, nullptr, nullptr,
                                  q + 1 == ngx ? Impl::kMmqTail : 0);
            }
        if (cps && !ok(cudaEventRecord(m.ev_gathered[hf], cs), "staging event", err)) return false;
        const int64_t r0 = bounds_h[j0], nr = bounds_h[j1] - r0;
        mq::Product gu;
        gu.w = w.grp_gu.p; gu.type = gt; gu.w_rows = 2 * FF; gu.w_cols = N; gu.expert_bytes = gub;
        gu.n = ngx; gu.xq = w.Xq.p; gu.bounds = w.bounds.as<int32_t>() + j0; gu.ids = w.ident.as<int32_t>();
        gu.total_rows = n; gu.max_rows = maxr; gu.dst = w.GU.as<float>(); gu.ld_dst = 2 * FF;
        w.mmq->run(gu, cs);
        mq::swiglu(w.GU.as<float>() + (size_t) r0 * (size_t) (2 * FF), w.H.as<float>() + (size_t) r0 * (size_t) FF, nr, FF, false, cs);
        mq::quantize(w.H.as<float>() + (size_t) r0 * (size_t) FF, nullptr, w.Hq.p, dt, FF, FF, nr, cs);
        mq::Product dn;
        dn.w = w.grp_d.p; dn.type = dt; dn.w_rows = N; dn.w_cols = FF; dn.expert_bytes = db;
        dn.n = ngx; dn.xq = w.Hq.p; dn.bounds = w.bounds.as<int32_t>() + ne + 1 + gi * (Impl::kGroup + 1);
        dn.ids = w.ident.as<int32_t>(); dn.total_rows = nr; dn.max_rows = maxr;
        dn.dst = w.Dm.as<float>() + (size_t) r0 * (size_t) N; dn.ld_dst = N;
        w.mmq->run(dn, cs);
        // the next group's reads into the other half
        if (m.prompt_overlap && gi + 1 < ng && !read_group(gi + 1, hf ^ 1)) return false;
        if (!m.prompt_overlap && !ok(cudaEventSynchronize(m.ev_stage[hf]), "staging event", err)) return false;
    }
    if (m.ev_spec != nullptr) {
        if (!ok(cudaEventRecord(m.ev_spec, m.ps != nullptr ? m.ps : cs), "spec event", err)) return false;
        std::fill(m.spec_of.begin(), m.spec_of.end(), -1);
    }
    pf::moe_combine(w.Dm.as<float>(), w.slot.as<int32_t>(), w.w.as<float>(), w.shared.as<float>(), w.sg.as<float>(),
                    w.bo.as<float>(), T, cs);
    return true;
}

// One chunk of a prompt through every layer (the engine's scheduler; the kernel order of each block follows Strata's
// prefill.cpp run_impl: the hyper-connection read :2609-2674, GDN :2680-2702, QSA :2733-2955, router and shared
// expert :2965-3040, the quantised expert products :3918-3948, the combine :4075, the write :4162).
bool GpuLayerReplay::prompt_chunk(const int32_t* tokens, const int32_t* next_tokens, int64_t pos0, int T, std::string& err, int follow) {
    Impl& m = *p_;
    if (!m.cache_ready(err)) return false;
    namespace pf = strata::prefill;
    const auto& g = m.g;
    const int64_t N = g.n_embd, HC = g.hc, D = HC * N, LR = g.hc_lr, C = g.ssm_conv_channels;
    const int64_t HV = g.ssm_v_heads, NH = g.n_head, HD = g.head_dim, NKV = g.n_head_kv, IQ = g.idx_q_heads, ID = g.idx_key_dim;
    const int64_t NE = g.n_expert, K = g.n_expert_used, FF = g.n_ff;
    cudaStream_t cs = m.cs;
    if (m.prompt_max <= 0 || !m.cfg.full_model) { err = "replay: no batched prompt path"; return false; }
    if (T < 1 || T > m.prompt_max) { err = "replay: prompt chunk size"; return false; }
    struct ChunkTime { Impl& m; int T; std::chrono::steady_clock::time_point t0;
        ~ChunkTime() { m.pc_total += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); ++m.pc_chunks; m.pc_tokens += T; } }
        chunk_time{m, T, std::chrono::steady_clock::now()};
    if (pos0 < 0 || pos0 + T > m.max_cells) { err = "replay: position outside the capacity"; return false; }
    if (m.win_open) { err = "replay: the last window was not committed"; return false; }
    if (!m.vc_ensure(pos0 + T, err)) return false;
    // the prompt kernels are compiled for the model area's shapes (core/geometry.hpp, docs/MODEL_AREAS.md)
    if (constexpr strata::core::ModelGeometry c = strata::core::kCompiledGeometry;
        N != c.n_embd || HC != c.hc || NH != c.n_head || HD != c.head_dim || NKV != c.n_head_kv || IQ != c.idx_q_heads ||
        ID != c.idx_key_dim || FF != c.n_ff || K != c.n_expert_used || NE != c.n_expert || LR != c.hc_lr ||
        HV != c.ssm_v_heads || C != c.ssm_conv_channels) {
        err = "replay: the prompt kernels are built for this model's shapes only";
        return false;
    }
    // ---- the workspace: prompt_begin sizes it for the read; without it, one for this chunk
    if (!m.pw && !m.alloc_prompt_ws(std::min(m.prompt_max, std::max(T, 256)), err)) return false;
    if (T > m.pw->T) { err = "replay: prompt chunk larger than the workspace"; return false; }
    Impl::PromptWs& w = *m.pw;
    pf::Gemm& gm = w.gemm;
    float* R = w.R.as<float>();
    try {
        std::vector<float> ple_rows;
        if (!Impl::prompt_inputs(m, w, R, tokens, ple_rows, pos0, T, cs, err)) return false;
        m.pc_inputs += std::chrono::duration<double>(std::chrono::steady_clock::now() - chunk_time.t0).count();
        const int32_t* steps = w.steps.as<int32_t>();
        for (int l = m.lo; l < m.hi; ++l) {
            Impl::LayerState& st = m.layers[(size_t) (l - m.lo)];
            if (l == 1) {
                if (m.settings.ple_ahead && !Impl::gather_ple_rows(m, T, ple_rows, err)) return false;
                if (!Impl::prompt_ple(m, w, gm, R, ple_rows, T, cs, err)) return false;
            }
            for (int half = 0; half < 2; ++half) {
                if (!Impl::prompt_hc_read(m, w, gm, R, l, half, T, cs, err)) return false;
                const uint16_t *xh = w.mixed_h.as<uint16_t>(), *xb = w.mixed_bf.as<uint16_t>();
                if (half == 0 && st.kind == LayerKind::Gdn) {
                    if (!Impl::prompt_gdn(m, w, gm, st, l, xh, xb, T, cs, err)) return false;
                } else if (half == 0) {
                    if (!Impl::prompt_attention(m, w, gm, st, l, xh, xb, steps, pos0, T, cs, err)) return false;
                } else {
                    const bool ask = l == 1 && m.settings.ple_ahead && follow > 0;
                    if (!Impl::prompt_ffn(m, w, gm, st, l, xh, xb, T, ask ? tokens + T : nullptr, follow, cs, err)) return false;
                }
                // ---- the hyper-connection write of this half
                pf::gr_write(R, w.bo.as<float>(), w.inj.as<float>(), HC, T, cs);
                // the active residual branch after its layer's write, as Strata's prefill applies it (prefill.cpp:4166)
                if (half == 1 && m.adapter_prompt && sk::rlora().covers(l)) sk::rlora_apply(R, l, T, D, cs);
            }
        }
#if defined(QE_MODEL_QWEN4_35B)
        if (m.dflash2 && !m.extend_draft(w.draft_taps, w.T, T, pos0, "prompt", err)) return false;
#endif
        // ---- the draft layer's cells: the final residual rows with their next tokens, in one pass (QE_MTP_CHUNK=0: a
        // decode window's rows at a time, as before; so does the ring). Nothing reads R or the borrowed buffers after this.
        static const bool draft_chunk = [] { const char* v = std::getenv("QE_MTP_CHUNK"); return v == nullptr || std::atoi(v) != 0; }();
        if (m.mtp && next_tokens != nullptr && draft_chunk && !m.mtp->ring_active()) {
            const MtpDraft::PromptRows b{R, w.emb.as<float>(), w.val.as<float>(), w.gated.as<float>(), w.grs.as<float>(),
                                         w.lo.as<float>(), w.mixed.as<float>(), w.Kc.as<float>(), w.Vc.as<float>(),
                                         w.e16.as<uint16_t>(), w.xn16.as<uint16_t>(), w.lo16.as<uint16_t>(),
                                         w.mixed_h.as<uint16_t>(), w.tok.as<int32_t>()};
            if (!m.mtp->prefill_chunk(gm, b, next_tokens, T, pos0, err)) return false;
        } else if (m.mtp && next_tokens != nullptr)
            for (int t0 = 0; t0 < T; t0 += Impl::kMaxWindow) {
                const int nb = std::min(Impl::kMaxWindow, T - t0);
                if (!m.mtp->prefill(R + (size_t) t0 * (size_t) D, next_tokens + t0, nb, pos0 + t0, err)) return false;
            }
        { const auto t0 = std::chrono::steady_clock::now();
        if (!ok(cudaStreamSynchronize(cs), "prompt chunk", err)) return false;
        if (m.settings.depth_auto && m.depth.trial.chunk) m.depth.trial.done += T;
        m.pc_end += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }
    } catch (const std::exception& e) {
        err = std::string("replay prompt: ") + e.what();
        return false;
    }
    m.fold_pending = false;
    return true;
}

}  // namespace qe::model
