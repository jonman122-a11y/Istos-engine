// `istos score`: teacher-forced scoring of token sequences through the whole model, the engine side of
// tests/parity/m1_score_parity.py (M1).
//   istos score --tokens-file <file> --out <file> [--window 6] [--topk 1] [--tail-rank 0]
//                     [--capture-dir <dir> --capture-layers a,b,...] -- <Strata model args>
// The model args are Strata's (--pack, --native, --ple-gguf, --expert-profile, --expert-cache, --resident-budget-gib,
// --pcie-frac ...). Expert placement is derived from them exactly as Strata derives it with pinned placement: the
// profile's ranking fills the VRAM cache (cache slots x the largest blob, in bytes) and then the RAM budget, each up
// to the first expert that does not fit (checked against Strata's own counts: 4951 in VRAM; 8442 at 16 GiB and 11588
// at 22 GiB in RAM).
// Output: per sequence `SEQ <i> <n_ids>`, its `SC` rows (positions 1..n-1) and `DONE score <rows> <n_ids> <ms> ok`.
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <cstdlib>
#include <cmath>
#include <windows.h>
#endif
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "engine/protocol.hpp"
#include "experts/traffic_profile.hpp"
#include "hooks/adapter_file.hpp"
#include "hooks/capture.hpp"
#include "hooks/score.hpp"
#include "model/flash_next.hpp"
#include "model/layer_replay.hpp"
#include "strata/artifact/gguf_split.hpp"

namespace qe {

// Strata's residency sets for pinned placement, from its own arguments. Returns false with `err` on a bad profile.
bool strata_residency(const model::FlashNextModel& model, const std::string& profile, int64_t cache_slots,
                      double ram_budget_gib, std::vector<uint8_t>& gpu_set, std::vector<uint8_t>& ram_set,
                      int64_t& n_gpu, int64_t& n_ram, std::string& err, std::vector<uint8_t>* logical_set = nullptr,
                      std::vector<uint8_t>* logical_ram = nullptr, std::vector<int32_t>* rank_out = nullptr) {
    const auto& g = model.geometry();
    int32_t pl = 0, pe = 0;
    std::vector<RankedPair> ranked;
    if (!read_strp_ranking(profile, pl, pe, ranked, err)) return false;
    if (pl != g.n_layers || pe != g.n_expert) { err = "the expert profile is for another model"; return false; }
    if (rank_out != nullptr) {   // each (layer, expert)'s place in the ranking (QE_TRELLIS_LRU: the startup ages)
        rank_out->assign((size_t) (pl * pe), (int32_t) ranked.size());
        for (size_t r = 0; r < ranked.size(); ++r)
            (*rank_out)[(size_t) ranked[r].layer * (size_t) pe + (size_t) ranked[r].expert] = (int32_t) r;
    }
    std::vector<uint64_t> blob((size_t) g.n_layers);
    uint64_t max_blob = 0;
    // QE_SLOT_BY_SIZE=1: the VRAM tier too, each expert at its own bytes rounded to the cache's 256-byte carving
    // (layer_replay.cpp carves its slot at that size); the byte budget (--expert-cache slots x the largest blob) is
    // unchanged
    static const bool slot_size = [] { const char* v = std::getenv("QE_SLOT_BY_SIZE"); return v != nullptr && std::atoi(v) != 0; }();
    std::vector<std::vector<uint32_t>> own((size_t) g.n_layers);   // trellis layers only: each expert's own bytes
    for (int l = 0; l < g.n_layers; ++l) {
        model::LayerTensors lt;
        if (!model.layer(l, lt, err)) return false;
        blob[(size_t) l] = lt.experts.blob_bytes();
        max_blob = std::max(max_blob, blob[(size_t) l]);
        if (slot_size && lt.trellis != nullptr) {
            own[(size_t) l].resize((size_t) g.n_expert);
            for (int64_t e = 0; e < g.n_expert; ++e) own[(size_t) l][(size_t) e] = (uint32_t) model::expert_bytes(lt, (int) e);
        }
    }
    gpu_set.assign((size_t) (pl * pe), 0);
    ram_set.assign((size_t) (pl * pe), 0);
    if (logical_set != nullptr) {   // the default rule's VRAM prefix (slot-size bytes), for QE_SKIP_LOGICAL
        logical_set->assign((size_t) (pl * pe), 0);
        const uint64_t cb = (uint64_t) cache_slots * max_blob;
        uint64_t u = 0;
        for (const auto& rp : ranked) {
            const uint64_t b = blob[(size_t) rp.layer];
            if (u + b > cb) break;
            u += b;
            (*logical_set)[(size_t) rp.layer * (size_t) pe + (size_t) rp.expert] = 1;
        }
    }
    const uint64_t cache_bytes = (uint64_t) cache_slots * max_blob;
    const uint64_t ram_bytes = (uint64_t) (ram_budget_gib * 1073741824.0);
    uint64_t used = 0;
    size_t i = 0;
    n_gpu = n_ram = 0;
    for (; i < ranked.size(); ++i) {
        const auto& og = own[(size_t) ranked[i].layer];
        const uint64_t b = (slot_size && !og.empty()) ? (((uint64_t) og[(size_t) ranked[i].expert] + 255) & ~(uint64_t) 255)
                                                      : blob[(size_t) ranked[i].layer];
        if (used + b > cache_bytes) break;
        used += b;
        gpu_set[(size_t) ranked[i].layer * (size_t) pe + (size_t) ranked[i].expert] = 1;
        ++n_gpu;
    }
    if (logical_set != nullptr && logical_ram != nullptr) {   // the default rule's RAM prefix after its VRAM prefix
        logical_ram->assign((size_t) (pl * pe), 0);
        const uint64_t rb = (uint64_t) (ram_budget_gib * 1073741824.0);
        uint64_t u = 0;
        for (const auto& rp : ranked) {
            const size_t idx = (size_t) rp.layer * (size_t) pe + (size_t) rp.expert;
            if ((*logical_set)[idx]) continue;
            const uint64_t b = blob[(size_t) rp.layer];
            if (u + b > rb) break;
            u += b;
            (*logical_ram)[idx] = 1;
        }
    }
    used = 0;
    for (; i < ranked.size(); ++i) {
        const uint64_t b = blob[(size_t) ranked[i].layer];
        if (used + b > ram_bytes) break;
        used += b;
        ram_set[(size_t) ranked[i].layer * (size_t) pe + (size_t) ranked[i].expert] = 1;
        ++n_ram;
    }
    return true;
}

int score_command(const std::vector<std::string>& args) {
    std::string tokens_file, out_file, capture_dir, experts = "strata", adapter_path;
    // --batched-prefix-tail K: a sequence's positions before its last K are read through the batched prompt path (as a
    // generation's prompt is) and only the last K are scored, in windows: compared with a plain run's same rows, it
    // shows whether the batched path leaves the same state behind (K V cache, recurrent state) as windows do
    int batched_tail = 0;
    float adapter_scale = 1.0f;
    std::vector<int> cap_layers;
    int window = 0, topk = 1, tail_rank = 0;   // window 0: Strata's cap for the model args
    // --last-alone: a sequence's last position is read in a window of its own, the rest at the window width, as
    // generation reads a prompt (its last token is the first decode window): tests/parity/tail_skip_check.py
    bool last_alone = false;
    int dump_topk = 0;           // --dump-topk K --dump-file F: per row, the K most likely ids with their log-probs
    std::string dump_file;
    int keep = 0;   // --keep N (a check of the partial commit): each window keeps only its first N rows, the rest is read again
    std::vector<std::string> model_args;
    for (size_t i = 0; i < args.size(); ++i) {
        const std::string& a = args[i];
        auto val = [&]() -> std::string { return i + 1 < args.size() ? args[++i] : std::string(); };
        if (a == "--") { model_args.assign(args.begin() + (long long) i + 1, args.end()); break; }
        else if (a == "--tokens-file") tokens_file = val();
        else if (a == "--out") out_file = val();
        else if (a == "--window") window = std::atoi(val().c_str());
        else if (a == "--topk") topk = std::atoi(val().c_str());
        else if (a == "--keep") keep = std::atoi(val().c_str());
        else if (a == "--dump-topk") dump_topk = std::atoi(val().c_str());
        else if (a == "--dump-file") dump_file = val();
        else if (a == "--tail-rank") tail_rank = std::atoi(val().c_str());
        else if (a == "--experts") experts = val();
        else if (a == "--capture-dir") capture_dir = val();
        else if (a == "--adapter") adapter_path = val();
        else if (a == "--batched-prefix-tail") batched_tail = std::atoi(val().c_str());
        else if (a == "--last-alone") last_alone = true;
        else if (a == "--adapter-scale") adapter_scale = (float) std::atof(val().c_str());
        else if (a == "--capture-layers") {
            std::stringstream ss(val());
            std::string item;
            while (std::getline(ss, item, ',')) cap_layers.push_back(std::atoi(item.c_str()));
        }
        else { std::fprintf(stderr, "score: unknown argument %s\n", a.c_str()); return 2; }
    }
    if (tokens_file.empty() || out_file.empty() || window < 0 || window > 8) {
        std::fprintf(stderr, "score: --tokens-file and --out are required; --window is 1..8\n");
        return 2;
    }
    const auto pa = protocol::parse_engine_args(model_args);
    if (!pa.ok) { std::fprintf(stderr, "score: model args: %s\n", pa.error.c_str()); return 2; }
    if (window == 0) window = std::max(1, std::min(8, pa.args.verify_window() > 0 ? pa.args.verify_window() : 6));
    if (pa.args.pack.empty() || pa.args.native_gguf.empty() || pa.args.ple_gguf.empty()) {
        std::fprintf(stderr, "score: the model args need --pack, --native and --ple-gguf\n");
        return 2;
    }
    std::string err;
    std::vector<std::string> shards;
    try {
        shards = strata::gguf_split_paths(pa.args.native_gguf);
    } catch (const std::exception& e) { std::fprintf(stderr, "score: %s\n", e.what()); return 1; }
    auto model = model::FlashNextModel::open(shards.front(), err);
    if (!model) { std::fprintf(stderr, "score: %s\n", err.c_str()); return 1; }
    if (!pa.args.trellis_layers.empty()) {
        if (pa.args.trellis_dir.empty() || !model->attach_trellis(pa.args.trellis_dir, pa.args.trellis_layers, err)) {
            std::fprintf(stderr, "score: trellis layers: %s\n", pa.args.trellis_dir.empty() ? "--trellis-dir is missing" : err.c_str());
            return 1;
        }
        std::fprintf(stderr, "score: trellis experts for %zu layers\n", pa.args.trellis_layers.size());
    }
    const auto& g = model->geometry();
    // --capture-layers within the model (Zeus review 01, S7)
    for (int l : cap_layers)
        if (l < 0 || l >= (int) g.n_layers) {
            std::fprintf(stderr, "score: --capture-layers takes 0..%d (got %d)\n", (int) g.n_layers - 1, l);
            return 2;
        }

    model::ReplayConfig cfg;
    cfg.pack_dir = pa.args.pack;
    cfg.gguf_shards = shards;
    cfg.layer_lo = 0;
    cfg.layer_hi = (int) g.n_layers;
    cfg.full_model = true;
    cfg.ple_gguf = pa.args.ple_gguf;
    using Mode = model::ReplayConfig::Experts;
    cfg.experts = experts == "cpu" ? Mode::Cpu : experts == "gpu" ? Mode::Gpu : Mode::Strata;
    if (cfg.experts == Mode::Strata) {
        int64_t n_gpu = 0, n_ram = 0;
        if (pa.args.expert_profile.empty() || pa.args.expert_cache <= 0 ||
            !strata_residency(*model, pa.args.expert_profile, pa.args.expert_cache, pa.args.resident_budget_gib,
                              cfg.gpu_set, cfg.ram_set, n_gpu, n_ram, err)) {
            std::fprintf(stderr, "score: placement needs --expert-profile and --expert-cache (%s)\n", err.c_str());
            return 2;
        }
        const double frac = pa.args.pcie_frac < 0 ? 0.55 : pa.args.pcie_frac;
        cfg.pcie_num = std::max(0, std::min(256, (int) (frac * 256.0 + 0.5)));
        cfg.tail_rank = tail_rank;
        cfg.pool_workers = pa.args.pool_workers;
        std::fprintf(stderr, "score: placement: %lld experts in VRAM, %lld in pinned RAM, PCIe share %d/256, tail rank %d\n",
                     (long long) n_gpu, (long long) n_ram, cfg.pcie_num, tail_rank);
    }
    // sequences
    std::vector<std::vector<int32_t>> seqs;
    {
        std::ifstream f(tokens_file);
        if (!f) { std::fprintf(stderr, "score: cannot read %s\n", tokens_file.c_str()); return 1; }
        std::string line;
        while (std::getline(f, line)) {
            std::vector<int64_t> ids;
            std::string pe;
            if (line.empty() || line == "\r") continue;
            if (!protocol::parse_id_list(line, ids, pe) || ids.size() < 2) {
                std::fprintf(stderr, "score: a sequence needs at least two ids (%s)\n", pe.c_str());
                return 2;
            }
            seqs.emplace_back(ids.begin(), ids.end());
            cfg.max_positions = std::max<int64_t>(cfg.max_positions, (int64_t) ids.size() + 8);
        }
    }
    auto replay = model::GpuLayerReplay::create(cfg, *model, err);
    if (!replay) { std::fprintf(stderr, "score: %s\n", err.c_str()); return 1; }
    if (!adapter_path.empty()) {   // one residual adapter, active for every sequence
        hooks::AdapterFile f;
        if (!hooks::read_adapter_file(adapter_path, g.hc * g.n_embd, g.n_layers, f, err)) { std::fprintf(stderr, "score: adapter: %s\n", err.c_str()); return 1; }
        const int h = replay->adapter_upload(f.a, f.b, f.n, f.rank, f.layer, f.alpha * adapter_scale, err);
        if (h < 0 || !replay->adapter_activate(h, err)) { std::fprintf(stderr, "score: adapter: %s\n", err.c_str()); return 1; }
        std::fprintf(stderr, "score: adapter at layer %d, rank %d, scale %g\n", f.layer, f.rank, (double) (f.alpha * adapter_scale));
    }
    std::FILE* out = std::fopen(out_file.c_str(), "wb");
    if (!out) { std::fprintf(stderr, "score: cannot write %s\n", out_file.c_str()); return 1; }
    const int64_t V = replay->n_vocab();
    for (size_t si = 0; si < seqs.size(); ++si)   // token ids within the vocabulary, as serve checks (Zeus review 01, S7)
        for (int32_t t : seqs[si])
            if (t < 0 || (int64_t) t >= V) {
                std::fprintf(stderr, "score: sequence %zu has a token id %d outside the vocabulary (0..%lld)\n", si, (int) t,
                             (long long) (V - 1));
                std::fclose(out);
                return 2;
            }
    // --dump-topk: a binary record per row for distribution comparisons between two runs:
    //   header int32 'QTOP', K;  per row: int32 ids[K], float32 logprobs[K] (most likely first)
    std::FILE* dump = nullptr;
    if (dump_topk > 0 && !dump_file.empty()) {
        dump = std::fopen(dump_file.c_str(), "wb");
        if (!dump) { std::fprintf(stderr, "score: cannot write %s\n", dump_file.c_str()); return 1; }
        const int32_t head[2] = {0x504F5451, dump_topk};
        std::fwrite(head, 4, 2, dump);
    }
    std::vector<int32_t> top_ids((size_t) std::max(dump_topk, 1)), dump_order;
    std::vector<float> top_lp((size_t) std::max(dump_topk, 1));
    // QE_WS_TRIM_ROWS=N: every N rows the process's working set is trimmed (file-mapped pages it has touched go
    // back to the standby list), so a long run beside another job does not pin the machine's free memory
    const int64_t trim_rows = [] { const char* v = std::getenv("QE_WS_TRIM_ROWS"); return v ? (int64_t) std::atoll(v) : (int64_t) 0; }();
    int64_t rows_since_trim = 0;
#if defined(_WIN32)
    // (once now: loading touched gigabytes of the model file's mapping)
    if (trim_rows > 0) SetProcessWorkingSetSize(GetCurrentProcess(), (SIZE_T) -1, (SIZE_T) -1);
#endif
    std::vector<float> logits((size_t) window * (size_t) V);
    const size_t row = (size_t) (g.hc * g.n_embd);
    int failed = 0;
    for (size_t si = 0; si < seqs.size(); ++si) {
        const auto& ids = seqs[si];
        const int64_t P = (int64_t) ids.size() - 1;   // positions 0..n-2 are read; the last id is only a target
        const auto t0 = std::chrono::steady_clock::now();
        std::fprintf(out, "SEQ %zu %zu\n", si, ids.size());
        std::vector<std::vector<float>> cap(cap_layers.size());
        bool ok = replay->reset(err);
        int64_t rows = 0;
        replay->set_defer_commit(keep > 0);
        int64_t p_start = 0;
        if (batched_tail > 0 && P > (int64_t) batched_tail + 64 && replay->prompt_chunk_max() > 0) {
            const int64_t pre = P - batched_tail;
            const int64_t cmax = replay->prompt_begin(pre, err);
            ok = cmax >= 0;
            if (cmax == 0) std::fprintf(stderr, "score: sequence %zu: no prompt chunk fits; read in windows\n", si);
            for (int64_t q = 0; q < pre && ok && cmax > 0;) {
                const int Tc = (int) std::min<int64_t>(cmax, pre - q);
                ok = replay->prompt_chunk(ids.data() + q, ids.data() + q + 1, q, Tc, err);
                q += Tc;
            }
            std::string e2;
            const bool ended = replay->prompt_end(e2);
            if (ok && !ended) { ok = false; err = e2; }
            p_start = cmax > 0 ? pre : 0;
            if (ok) std::fprintf(stderr, "score: sequence %zu: %lld positions read batched, %lld scored in windows\n", si,
                                 (long long) p_start, (long long) (P - p_start));   // actual (0: fell back to windows)
        }
        for (int64_t p = p_start; p < P && ok;) {
            const int T = (int) std::min<int64_t>(window, last_alone && p < P - 1 ? P - 1 - p : P - p);
            const int kept = keep > 0 ? std::min(keep, T) : T;
            // QE_SCORE_COUNTS=1: the routed-entry counts (cumulative) before a sequence's last window, so a run's
            // tail-skipped entries split into the prefix's and the last window's (tests/parity/tail_skip_check.py)
            if (p + T >= P && std::getenv("QE_SCORE_COUNTS") != nullptr)
                std::fprintf(stderr, "score: sequence %zu before its last window (positions %lld-%lld): %s\n", si, (long long) p,
                             (long long) (p + T - 1), replay->expert_counts().c_str());
            ok = replay->forward_window(ids.data() + p, p, T, logits.data(), cap_layers, capture_dir.empty() ? nullptr : &cap, err);
            if (ok && keep > 0) ok = replay->commit(kept, err);
            p += kept;
            const int64_t p0 = p - kept;
            for (int t = 0; t < kept && ok; ++t) {
                const std::string line = hooks::format_score_row(logits.data() + (size_t) t * (size_t) V, V, p0 + t + 1,
                                                                 ids[(size_t) (p0 + t + 1)], topk, {});
                std::fprintf(out, "%s\n", line.c_str());
                ++rows;
                if (dump != nullptr) {
                    const float* lr = logits.data() + (size_t) t * (size_t) V;
                    double mx = lr[0];
                    for (int64_t v = 1; v < V; ++v) mx = std::max(mx, (double) lr[v]);
                    double se = 0;
                    for (int64_t v = 0; v < V; ++v) se += std::exp((double) lr[v] - mx);
                    const double lse = mx + std::log(se);
                    std::vector<int32_t>& order = dump_order;
                    if (order.size() != (size_t) V) { order.resize((size_t) V); }
                    for (int64_t v = 0; v < V; ++v) order[(size_t) v] = (int32_t) v;
                    std::partial_sort(order.begin(), order.begin() + dump_topk, order.end(),
                                      [&](int32_t x, int32_t y) { return lr[x] > lr[y] || (lr[x] == lr[y] && x < y); });
                    for (int j = 0; j < dump_topk; ++j) {
                        top_ids[(size_t) j] = order[(size_t) j];
                        top_lp[(size_t) j] = (float) ((double) lr[order[(size_t) j]] - lse);
                    }
                    std::fwrite(top_ids.data(), 4, (size_t) dump_topk, dump);
                    std::fwrite(top_lp.data(), 4, (size_t) dump_topk, dump);
                }
                if (trim_rows > 0 && ++rows_since_trim >= trim_rows) {
                    rows_since_trim = 0;
#if defined(_WIN32)
                    SetProcessWorkingSetSize(GetCurrentProcess(), (SIZE_T) -1, (SIZE_T) -1);
#endif
                }
            }
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (!ok) {
            std::fprintf(stderr, "score: sequence %zu: %s\n", si, err.c_str());
            std::fprintf(out, "ERR score: %s\n", err.c_str());
            ++failed;
            continue;
        }
        std::fprintf(out, "DONE score %lld %zu %.1f ok\n", (long long) rows, ids.size(), ms);
        std::fflush(out);
        std::fprintf(stderr, "score: sequence %zu: %lld rows in %.1f s\n", si, (long long) rows, ms / 1000.0);
        if (!capture_dir.empty() && !cap_layers.empty()) {
            hooks::CaptureLayout c;
            c.n_layers = g.n_layers; c.hc = g.hc; c.n_embd = g.n_embd; c.k = g.n_expert_used;
            c.from = 0; c.to = P;
            c.layers = cap_layers;
            c.token_ids.assign(ids.begin(), ids.begin() + P);
            c.extra = "\"engine\":\"istos 0.0.1\",\"replay\":\"score\"";
            hooks::CaptureWriter w;
            char name[64];
            std::snprintf(name, sizeof name, "/engine-seq%03zu.cap", si);
            bool wok = w.open(capture_dir + name, c, err);
            for (int64_t p = 0; p < P && wok; ++p) {
                std::vector<const float*> r;
                for (auto& v : cap) r.push_back(v.data() + (size_t) p * row);
                wok = w.write_record(r);
            }
            if (!wok || !w.finish(err)) std::fprintf(stderr, "score: capture: %s\n", err.c_str());
        }
    }
    if (dump) std::fclose(dump);
    std::fclose(out);
    std::fprintf(stderr, "score: %s\n", replay->expert_counts().c_str());
    if (std::getenv("QE_PROFILE") != nullptr)   // the per-phase profile, with the prompt path's staging counts
        std::fprintf(stderr, "score: %s\n", replay->profile_report().c_str());
    std::fprintf(stderr, "score: %zu sequences, %d failed\n", seqs.size(), failed);
    return failed == 0 && !seqs.empty() ? 0 : 1;
}

}  // namespace qe
