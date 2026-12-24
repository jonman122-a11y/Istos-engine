// `istos score`: teacher-forced scoring of token sequences through the whole model, the engine side of
// tests/parity/m1_score_parity.py (M1).
//   istos score --tokens-file <file> --out <file> [--window 6] [--topk 1] [--tail-rank 0]
//                     [--capture-dir <dir> --capture-layers a,b,...|all [--capture-sites res,router]] -- <Strata model args>
// The model args are Strata's (--pack, --native, --ple-gguf, --expert-profile, --expert-cache, --resident-budget-gib,
// --pcie-frac ...). Expert placement is derived from them exactly as Strata derives it with pinned placement: the
// profile's ranking fills the VRAM cache (cache slots x the largest blob, in bytes) and then the RAM budget, each up
// to the first expert that does not fit (checked against Strata's own counts: 4951 in VRAM; 8442 at 16 GiB and 11588
// at 22 GiB in RAM).
//   istos score --watch <request> --out <prefix> [--window 6] -- <the same model args>
// looks inside instead: the state after every layer, what every chosen expert adds, and what small changes do to the scores
// (hooks/watch.hpp). No expert is left out then, whatever the model args say.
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

#include "engine/hang_watch.hpp"
#include "engine/protocol.hpp"
#include "engine/score_recovery.hpp"
#include "engine/strata_residency.hpp"
#include "experts/traffic_profile.hpp"
#include "hooks/adapter_file.hpp"
#include "hooks/capture.hpp"
#include "hooks/score.hpp"
#include "hooks/watch.hpp"
#include "model/flash_next.hpp"
#include "model/layer_replay.hpp"
#include "strata/artifact/gguf_split.hpp"

namespace qe {
namespace {

// The whole model, window by window, for hooks::Watch.
struct WatchedReplay : hooks::Watched {
    model::GpuLayerReplay& replay;
    const int window;
    std::vector<float> scores;

    WatchedReplay(model::GpuLayerReplay& r, const model::FlashNextModel& model, int rows, const char* name) : replay(r), window(rows) {
        const auto& g = model.geometry();
        arch = name;
        layers = (U) g.n_layers;
        width = (U) (g.hc * g.n_embd);
        added = (U) g.n_embd;
        vocab = (U) r.n_vocab();
        picks = (U) g.n_expert_used;
        scores.resize((size_t) window * vocab);
    }
    void read(const U* ids, U count, hooks::Watcher& w, const std::function<void(U, U, const float*)>& seen) override {
        std::string err;
        hooks::need(std::all_of(ids, ids + count, [&](U id) { return id < vocab; }), "a word outside the model's vocabulary");
        hooks::need(replay.reset(err), err);
        for (U p = 0; p < count;) {
            const U rows = std::min<U>((U) window, count - p);
            hooks::need(replay.watch_window(reinterpret_cast<const int32_t*>(ids) + p, p, (int) rows, scores.data(), w, err), err);
            hang::note_output();
            seen(p, rows, scores.data());
            p += rows;
        }
    }
};

}  // namespace

int score_command(const std::vector<std::string>& args) {
    hang::start("scoring");   // hang_watch.hpp: a stuck score exits instead of holding the GPU
    std::string watch_file, tokens_file, out_file, capture_dir, experts = "strata", adapter_path;
    // --batched-prefix-tail K: a sequence's positions before its last K are read through the batched prompt path (as a
    // generation's prompt is) and only the last K are scored, in windows: compared with a plain run's same rows, it
    // shows whether the batched path leaves the same state behind (K V cache, recurrent state) as windows do
    int batched_tail = 0;
    float adapter_scale = 1.0f;
    std::vector<int> cap_layers;
    bool cap_all = false, cap_res = true, cap_mid = false, cap_router = false;   // --capture-sites: as SCORE's capsite=
    int window = 0, topk = 1, tail_rank = 0;   // window 0: Strata's cap for the model args
    // --last-alone: a sequence's last position is read in a window of its own, the rest at the window width, as
    // generation reads a prompt (its last token is the first decode window): tests/parity/tail_skip_check.py
    bool last_alone = false;
    int dump_topk = 0;           // --dump-topk K --dump-file F: per row, the K most likely ids with their log-probs
    std::string dump_file;
    // --as-written (with --capture-sites router): each sequence is read a second time the way a reply is written, the card
    // picking the words, which is when a split model's steps are queued whole; the routing kept then is compared with the first
    bool as_written = false;
    int keep = 0;   // --keep N (a check of the partial commit): each window keeps only its first N rows, the rest is read again
    std::vector<std::string> model_args;
    for (size_t i = 0; i < args.size(); ++i) {
        const std::string& a = args[i];
        auto val = [&]() -> std::string { return i + 1 < args.size() ? args[++i] : std::string(); };
        if (a == "--") { model_args.assign(args.begin() + (long long) i + 1, args.end()); break; }
        else if (a == "--tokens-file") tokens_file = val();
        else if (a == "--out") out_file = val();
        else if (a == "--watch") watch_file = val();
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
        else if (a == "--as-written") as_written = true;
        else if (a == "--adapter-scale") adapter_scale = (float) std::atof(val().c_str());
        else if (a == "--capture-layers") {
            std::stringstream ss(val());
            std::string item;
            while (std::getline(ss, item, ','))
                if (item == "all") cap_all = true;
                else cap_layers.push_back(std::atoi(item.c_str()));
        }
        else if (a == "--capture-sites") {
            std::stringstream ss(val());
            std::string item;
            cap_res = cap_mid = cap_router = false;
            while (std::getline(ss, item, ','))
                if (item == "res") cap_res = true;
                else if (item == "mid") cap_mid = true;
                else if (item == "router") cap_router = true;
                else { std::fprintf(stderr, "score: --capture-sites takes res, mid and/or router\n"); return 2; }
            if (!cap_res && !cap_mid && !cap_router) { std::fprintf(stderr, "score: --capture-sites names no site\n"); return 2; }
        }
        else { std::fprintf(stderr, "score: unknown argument %s\n", a.c_str()); return 2; }
    }
    if (!watch_file.empty() && !tokens_file.empty()) { std::fprintf(stderr, "score: --watch brings its own texts\n"); return 2; }
    if (!watch_file.empty()) tail_rank = 0;
    if ((tokens_file.empty() && watch_file.empty()) || out_file.empty() || window < 0 || window > 8) {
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
    if (cap_all) {
        cap_layers.clear();
        for (int l = 0; l < (int) g.n_layers; ++l) cap_layers.push_back(l);
    }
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
        placement::RankedPlan plan;   // standalone score: the physical VRAM and RAM sets only (strata_residency.hpp)
        if (pa.args.expert_profile.empty() || pa.args.expert_cache <= 0 ||
            !strata_residency(*model, pa.args.expert_profile, pa.args.expert_cache, pa.args.resident_budget_gib,
                              placement::RankedOptions{}, plan, err)) {
            std::fprintf(stderr, "score: placement needs --expert-profile and --expert-cache (%s)\n", err.c_str());
            return 2;
        }
        cfg.gpu_set = std::move(plan.gpu);
        cfg.ram_set = std::move(plan.ram);
        const int64_t n_gpu = plan.n_gpu, n_ram = plan.n_ram;
        const double frac = pa.args.pcie_frac < 0 ? 0.55 : pa.args.pcie_frac;
        cfg.pcie_num = std::max(0, std::min(256, (int) (frac * 256.0 + 0.5)));
        cfg.tail_rank = tail_rank;
        cfg.pool_workers = pa.args.pool_workers;
        std::fprintf(stderr, "score: placement: %lld experts in VRAM, %lld in pinned RAM, PCIe share %d/256, tail rank %d\n",
                     (long long) n_gpu, (long long) n_ram, cfg.pcie_num, tail_rank);
    }
    if (!watch_file.empty()) {
        auto replay = model::GpuLayerReplay::create(cfg, *model, err);
        if (!replay) { std::fprintf(stderr, "score: %s\n", err.c_str()); return 1; }
#if defined(QE_MODEL_QWEN4_35B)
        WatchedReplay seen(*replay, *model, window, "qwen4");
#else
        WatchedReplay seen(*replay, *model, window, "flash-next");
#endif
        try {
            hooks::Watch(seen, watch_file).run(out_file);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "score: watch: %s\n", e.what());
            return 1;
        }
        std::fprintf(stderr, "score: %s\n", replay->expert_counts().c_str());
        return 0;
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
    const int64_t V = replay->n_vocab();
    if (dump_topk < 0 || dump_topk > V) {
        std::fprintf(stderr, "score: --dump-topk must be within the vocabulary\n");
        return 2;
    }
    for (size_t si = 0; si < seqs.size(); ++si)   // token ids within the vocabulary, as serve checks (Zeus review 01, S7)
        for (int32_t t : seqs[si])
            if (t < 0 || (int64_t) t >= V) {
                std::fprintf(stderr, "score: sequence %zu has a token id %d outside the vocabulary (0..%lld)\n", si, (int) t,
                             (long long) (V - 1));
                return 2;
            }
    if (seqs.empty()) { std::fprintf(stderr, "score: no sequences\n"); return 1; }
    score_detail::ScoreFile score_output, dump_output;
    if (!score_output.open(out_file)) { std::fprintf(stderr, "score: cannot stage %s\n", out_file.c_str()); return 1; }
    std::FILE* out = score_output.get();
    // --dump-topk: a binary record per row for distribution comparisons between two runs:
    //   header int32 'QTOP', K;  per row: int32 ids[K], float32 logprobs[K] (most likely first)
    std::FILE* dump = nullptr;
    if (dump_topk > 0 && !dump_file.empty()) {
        if (!dump_output.open(dump_file)) { std::fprintf(stderr, "score: cannot stage %s\n", dump_file.c_str()); return 1; }
        dump = dump_output.get();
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
    const bool capture = !capture_dir.empty(), keep_res = capture && cap_res, keep_mid = capture && cap_mid, keep_routes = capture && cap_router;
    if (!replay->keep_routing(keep_routes, err)) { std::fprintf(stderr, "score: %s\n", err.c_str()); return 1; }
    int64_t by_kind[6] = {};   // the recorded entries by who computed them, StepRouting::kind + 2
    if (as_written && (!keep_routes || keep > 0)) { std::fprintf(stderr, "score: --as-written needs --capture-sites router and no --keep\n"); return 2; }
    int64_t written_by[6] = {}, written_other = 0, written_all = 0;   // --as-written: the same, and the entries with another expert
    double written_apart = 0;                                         // and how far apart their weights are at most
    for (size_t si = 0; si < seqs.size(); ++si) {
        const auto& ids = seqs[si];
        const int64_t P = (int64_t) ids.size() - 1;   // positions 0..n-2 are read; the last id is only a target
        const auto t0 = std::chrono::steady_clock::now();
        int64_t p_start = 0;
        bool tried_batch = false;
        if (!score_detail::start_sequence(*replay, ids, keep > 0, batched_tail, p_start, tried_batch, err)) {
            std::fprintf(stderr, "score: sequence %zu: %s\nscore: discarding this run's score and dump\n", si, err.c_str());
            return 1;
        }
        if (tried_batch) {
            if (p_start == 0) std::fprintf(stderr, "score: sequence %zu: no prompt chunk fits; read in windows\n", si);
            std::fprintf(stderr, "score: sequence %zu: %lld positions read batched, %lld scored in windows\n", si,
                         (long long) p_start, (long long) (P - p_start));
        }
        std::fprintf(out, "SEQ %zu %zu\n", si, ids.size());
        std::vector<std::vector<float>> cap(cap_layers.size()), mid(cap_layers.size());
        hooks::RouterRows routes;
        routes.start(cap_layers, g.n_expert_used);
        int64_t rows = 0;
        for (int64_t p = p_start; p < P;) {
            const int T = (int) std::min<int64_t>(window, last_alone && p < P - 1 ? P - 1 - p : P - p);
            const int kept = keep > 0 ? std::min(keep, T) : T;
            // QE_SCORE_COUNTS=1: the routed-entry counts (cumulative) before a sequence's last window, so a run's
            // tail-skipped entries split into the prefix's and the last window's (tests/parity/tail_skip_check.py)
            if (p + T >= P && std::getenv("QE_SCORE_COUNTS") != nullptr)
                std::fprintf(stderr, "score: sequence %zu before its last window (positions %lld-%lld): %s\n", si, (long long) p,
                             (long long) (p + T - 1), replay->expert_counts().c_str());
            if (!replay->forward_window(ids.data() + p, p, T, logits.data(), cap_layers, keep_res || keep_mid ? &cap : nullptr, err, nullptr,
                                        keep_mid ? &mid : nullptr) ||
                (keep > 0 && !replay->commit(kept, err))) {
                std::fprintf(stderr, "score: sequence %zu: %s\nscore: discarding this run's score and dump\n", si, err.c_str());
                return 1;
            }
            if (((keep_res || keep_mid) && !score_detail::keep_capture_rows(cap, row, (size_t) rows, T, kept)) ||
                (keep_mid && !score_detail::keep_capture_rows(mid, row, (size_t) rows, T, kept))) {
                std::fprintf(stderr, "score: sequence %zu: incomplete capture at position %lld\n", si, (long long) p);
                return 1;
            }
            if (keep_routes) {
                const model::StepRouting r = replay->routing();
                routes.add(r.ids, r.weights, T, kept);
                for (size_t i = 0, n = r.at(r.layers); i < n; ++i) ++by_kind[r.kind[i] + 2];
            }
            p += kept;
            const int64_t p0 = p - kept;
            for (int t = 0; t < kept; ++t) {
                const std::string line = hooks::format_score_row(logits.data() + (size_t) t * (size_t) V, V, p0 + t + 1,
                                                                 ids[(size_t) (p0 + t + 1)], topk, {});
                std::fprintf(out, "%s\n", line.c_str());
                hang::note_output();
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
        std::fprintf(out, "DONE score %lld %zu %.1f ok\n", (long long) rows, ids.size(), ms);
        std::fflush(out);
        std::fprintf(stderr, "score: sequence %zu: %lld rows in %.1f s\n", si, (long long) rows, ms / 1000.0);
        if (as_written) {
            hooks::RouterRows again;
            again.start(cap_layers, g.n_expert_used);
            bool ok = replay->set_head_picks(true, err) &&
                      score_detail::start_sequence(*replay, ids, false, batched_tail, p_start, tried_batch, err);
            for (int64_t p = p_start; p < P && ok;) {
                const int T = (int) std::min<int64_t>(window, last_alone && p < P - 1 ? P - 1 - p : P - p);
                ok = replay->forward_window(ids.data() + p, p, T, nullptr, {}, nullptr, err);
                if (!ok) break;
                const model::StepRouting r = replay->routing();
                again.add(r.ids, r.weights, T, T);
                for (size_t i = 0, n = r.at(r.layers); i < n; ++i) ++written_by[r.kind[i] + 2];
                p += T;
            }
            std::string off;
            if (!replay->set_head_picks(false, off) || !ok) {
                std::fprintf(stderr, "score: sequence %zu as written: %s\n", si, (ok ? off : err).c_str());
                return 1;
            }
            for (size_t j = 0; j < cap_layers.size(); ++j)
                for (size_t i = 0; i < routes.ids[j].size(); ++i, ++written_all) {
                    written_other += again.ids[j][i] != routes.ids[j][i];
                    written_apart = std::max(written_apart, (double) std::fabs(again.weights[j][i] - routes.weights[j][i]));
                }
        }
        if (capture && !cap_layers.empty()) {
            hooks::CaptureLayout c;
            c.n_layers = g.n_layers; c.hc = g.hc; c.n_embd = g.n_embd; c.k = g.n_expert_used;
            c.from = p_start; c.to = P;
            c.layers = cap_layers;
            c.res = keep_res;
            c.mid = keep_mid;
            c.router = keep_routes;
            c.token_ids.assign(ids.begin() + p_start, ids.begin() + P);
            c.extra = "\"engine\":\"istos 0.0.1\",\"replay\":\"score\"";
            hooks::CaptureWriter w;
            char name[64];
            std::snprintf(name, sizeof name, "/engine-seq%03zu.cap", si);
            bool wok = w.open(capture_dir + name, c, err);
            for (int64_t p = 0; p < rows && wok; ++p) {
                std::vector<const float*> r;
                if (keep_res)
                    for (auto& v : cap) r.push_back(v.data() + (size_t) p * row);
                if (keep_mid)
                    for (auto& v : mid) r.push_back(v.data() + (size_t) p * row);
                wok = keep_routes ? w.write_record(r, routes.ids_at((size_t) p), routes.weights_at((size_t) p)) : w.write_record(r);
                if (!wok) err = "record write failed";
            }
            if (!wok || !w.finish(err)) {
                std::fprintf(stderr, "score: capture: %s\n", err.c_str());
                return 1;
            }
        }
    }
    const bool score_closed = score_output.close();
    const bool dump_closed = dump_output.close();
    if (!score_closed || !dump_closed) {
        std::fprintf(stderr, "score: could not write complete score or dump\n");
        return 1;
    }
    if (!dump_output.publish() || !score_output.publish()) {
        std::fprintf(stderr, "score: could not publish score or dump\n");
        return 1;
    }
    std::fprintf(stderr, "score: %s\n", replay->expert_counts().c_str());
    if (as_written)
        std::fprintf(stderr, "score: read again as written: %lld of %lld entries with another expert, weights at most %.3g apart; "
                             "gpu-resident %lld, gpu-pcie %lld, cpu %lld, tail-skipped %lld\n", (long long) written_other,
                     (long long) written_all, written_apart, (long long) written_by[2], (long long) written_by[3],
                     (long long) written_by[1], (long long) written_by[0]);
    if (keep_routes)
        std::fprintf(stderr, "score: recorded entries: gpu-resident %lld, gpu-pcie %lld, cpu %lld, tail-skipped %lld\n", (long long) by_kind[2],
                     (long long) by_kind[3], (long long) (by_kind[1] + by_kind[5]), (long long) by_kind[0]);
    if (std::getenv("QE_PROFILE") != nullptr)   // the per-phase profile, with the prompt path's staging counts
        std::fprintf(stderr, "score: %s\n", replay->profile_report().c_str());
    std::fprintf(stderr, "score: %zu sequences, 0 failed\n", seqs.size());
    return 0;
}

}  // namespace qe
