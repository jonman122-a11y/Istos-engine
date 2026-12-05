// `istos layer-replay`: the engine side of tests/parity/m0_layer_parity.py (see that file for the contract).
//   istos layer-replay --manifest <tsv> --in-layer <L0> --layers <L1,...> [--chain] [--max-positions N] -- <model args>
// Each manifest line is "<input capture>\t<output capture>". For every input sequence the engine replays the target
// layers from the captured residuals (independent: layer L from the capture's residual after L-1; chain: the first
// target from the capture, later ones from the engine's own output) and writes the residuals after each target layer
// as a STRCAP01 capture with the input's token ids and range.
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "engine/protocol.hpp"
#include "experts/traffic_profile.hpp"
#include "hooks/capture.hpp"
#include "model/flash_next.hpp"
#include "model/layer_replay.hpp"
#include "strata/artifact/gguf_split.hpp"

namespace qe {

int layer_replay_command(const std::vector<std::string>& args) {
    std::string manifest;
    int in_layer = -1;
    std::vector<int> layers;
    bool chain = false;
    int64_t max_positions = 8192;
    std::string experts = "cpu", profile;
    int64_t gpu_top = 0, ram_top = 0;
    int tail_rank = 7;
    double pcie_frac = 0.55;
    int window = 1, window_first = 0;
    bool pending = false;   // --chain-pending: chain through the pending write, not the materialised residual   // expert-plan window (Strata's SCORE: 6); the first window may be shorter
    std::vector<std::string> model_args;
    for (size_t i = 0; i < args.size(); ++i) {
        const std::string& a = args[i];
        auto val = [&]() -> std::string { return i + 1 < args.size() ? args[++i] : std::string(); };
        if (a == "--") { model_args.assign(args.begin() + (long long) i + 1, args.end()); break; }
        else if (a == "--manifest") manifest = val();
        else if (a == "--in-layer") in_layer = std::atoi(val().c_str());
        else if (a == "--layers") {
            std::stringstream ss(val());
            std::string item;
            while (std::getline(ss, item, ',')) layers.push_back(std::atoi(item.c_str()));
        }
        else if (a == "--chain") chain = true;
        else if (a == "--chain-pending") { chain = true; pending = true; }
        else if (a == "--max-positions") max_positions = std::atoll(val().c_str());
        else if (a == "--experts") experts = val();              // cpu | gpu | f64 | strata
        else if (a == "--profile") profile = val();              // STRP ranking (strata mode)
        else if (a == "--gpu-top") gpu_top = std::atoll(val().c_str());   // the first N ranked pairs are in VRAM
        else if (a == "--ram-top") ram_top = std::atoll(val().c_str());   // the next N are in pinned RAM
        else if (a == "--tail-rank") tail_rank = std::atoi(val().c_str());
        else if (a == "--pcie-frac") pcie_frac = std::atof(val().c_str());
        else if (a == "--window") window = std::atoi(val().c_str());
        else if (a == "--window-first") window_first = std::atoi(val().c_str());
        else { std::fprintf(stderr, "layer-replay: unknown argument %s\n", a.c_str()); return 2; }
    }
    if (manifest.empty() || layers.empty()) { std::fprintf(stderr, "layer-replay: --manifest and --layers are required\n"); return 2; }
    const auto pa = protocol::parse_engine_args(model_args);
    if (!pa.ok) { std::fprintf(stderr, "layer-replay: model args: %s\n", pa.error.c_str()); return 2; }
    if (pa.args.pack.empty() || pa.args.native_gguf.empty()) {
        std::fprintf(stderr, "layer-replay: the model args need --pack and --native\n");
        return 2;
    }
    std::string err;
    std::vector<std::string> shards;
    try {
        shards = strata::gguf_split_paths(pa.args.native_gguf);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "layer-replay: %s\n", e.what());
        return 1;
    }
    auto model = model::FlashNextModel::open(shards.front(), err);
    if (!model) { std::fprintf(stderr, "layer-replay: %s\n", err.c_str()); return 1; }
    if (chain && in_layer != layers.front() - 1) { std::fprintf(stderr, "layer-replay: --chain needs --in-layer = first layer - 1\n"); return 2; }
    const int lo = layers.front();
    const int hi = layers.back() + 1;
    model::ReplayConfig cfg;
    cfg.pack_dir = pa.args.pack;
    cfg.gguf_shards = shards;
    cfg.layer_lo = lo;
    cfg.layer_hi = hi;
    cfg.max_positions = max_positions;
    using Mode = model::ReplayConfig::Experts;
    if (experts == "cpu") cfg.experts = Mode::Cpu;
    else if (experts == "gpu") cfg.experts = Mode::Gpu;
    else if (experts == "f64") cfg.experts = Mode::F64;
    else if (experts == "strata") cfg.experts = Mode::Strata;
    else { std::fprintf(stderr, "layer-replay: --experts is cpu, gpu, f64 or strata\n"); return 2; }
    if (cfg.experts == Mode::Strata) {
        int32_t pl = 0, pe = 0;
        std::vector<RankedPair> ranked;
        if (profile.empty() || gpu_top <= 0 || !read_strp_ranking(profile, pl, pe, ranked, err)) {
            std::fprintf(stderr, "layer-replay: --experts strata needs --profile and --gpu-top (%s)\n", err.c_str());
            return 2;
        }
        const auto& gg = model->geometry();
        if (pl != gg.n_layers || pe != gg.n_expert) { std::fprintf(stderr, "layer-replay: the profile is for another model\n"); return 2; }
        cfg.gpu_set.assign((size_t) (pl * pe), 0);
        cfg.ram_set.assign((size_t) (pl * pe), 0);
        for (size_t i = 0; i < ranked.size(); ++i) {
            const size_t at = (size_t) ranked[i].layer * (size_t) pe + (size_t) ranked[i].expert;
            if ((int64_t) i < gpu_top) cfg.gpu_set[at] = 1;
            else if ((int64_t) i < gpu_top + ram_top) cfg.ram_set[at] = 1;
        }
        cfg.tail_rank = tail_rank;
        cfg.pcie_num = std::max(0, std::min(256, (int) (pcie_frac * 256.0 + 0.5)));   // generate.cpp:8940
    }
    auto replay = model::GpuLayerReplay::create(cfg, *model, err);
    if (!replay) { std::fprintf(stderr, "layer-replay: %s\n", err.c_str()); return 1; }

    std::ifstream man(manifest);
    if (!man) { std::fprintf(stderr, "layer-replay: cannot read %s\n", manifest.c_str()); return 1; }
    std::string line;
    int done = 0, failed = 0;
    const auto& g = model->geometry();
    const size_t row = (size_t) (g.hc * g.n_embd);
    while (std::getline(man, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const size_t tab = line.find('\t');
        if (tab == std::string::npos) continue;
        const std::string in_path = line.substr(0, tab), out_path = line.substr(tab + 1);
        hooks::CaptureReader in;
        if (!in.open(in_path, err) || !in.complete() || in.layout().from != 0) {
            std::fprintf(stderr, "layer-replay: %s: %s\n", in_path.c_str(), err.empty() ? "unusable capture" : err.c_str());
            ++failed;
            continue;
        }
        const int64_t P = in.records();
        // inputs: the capture's residual after each target's predecessor (independent) or after in_layer (chain)
        std::vector<std::vector<float>> src(layers.size());
        bool ok = true;
        for (size_t j = 0; j < layers.size() && ok; ++j) {
            const int from = chain ? (j == 0 ? in_layer : -1) : layers[j] - 1;
            if (from >= 0) ok = in.read_res(from, src[j], err);
        }
        if (!ok || !replay->reset(err)) {
            std::fprintf(stderr, "layer-replay: %s: %s\n", in_path.c_str(), err.c_str());
            ++failed;
            continue;
        }
        std::vector<std::vector<float>> outv(layers.size(), std::vector<float>((size_t) P * row));
        // windows of `window` positions (the first one `window_first` if given); a layer finishes a window before
        // the next layer reads it, so chain mode works window by window
        for (int64_t p = 0; p < P && ok;) {
            const int64_t want = p == 0 && window_first > 0 ? window_first : window;
            const int T = (int) std::min<int64_t>(std::max<int64_t>(want, 1), P - p);
            for (size_t j = 0; j < layers.size() && ok; ++j) {
                const float* x = chain && j > 0 ? (pending ? nullptr : outv[j - 1].data() + (size_t) p * row)
                                                : src[j].data() + (size_t) p * row;
                ok = replay->step_window(layers[j], x, p, T, outv[j].data() + (size_t) p * row, err);
            }
            ok = ok && replay->commit(T, err);   // the whole window is kept
            p += T;
        }
        if (!ok) {
            std::fprintf(stderr, "layer-replay: %s: %s\n", in_path.c_str(), err.c_str());
            ++failed;
            continue;
        }
        hooks::CaptureLayout c = in.layout();
        c.layers = layers;
        c.res = true;
        c.router = false;
        c.extra = std::string("\"engine\":\"istos 0.0.1\",\"replay\":\"") + (chain ? "chain" : "independent") + "\",\"experts\":\"" + experts + "\"";
        hooks::CaptureWriter w;
        if (!w.open(out_path, c, err)) { std::fprintf(stderr, "layer-replay: %s\n", err.c_str()); ++failed; continue; }
        for (int64_t p = 0; p < P && ok; ++p) {
            std::vector<const float*> rows;
            for (auto& o : outv) rows.push_back(o.data() + (size_t) p * row);
            ok = w.write_record(rows);
        }
        if (!ok || !w.finish(err)) { std::fprintf(stderr, "layer-replay: writing %s failed %s\n", out_path.c_str(), err.c_str()); ++failed; continue; }
        ++done;
        std::fprintf(stderr, "layer-replay: %s: %lld positions\n", out_path.c_str(), (long long) P);
    }
    std::fprintf(stderr, "layer-replay: experts=%s; %s\n", experts.c_str(), replay->expert_counts().c_str());
    std::fprintf(stderr, "layer-replay: %d sequences written, %d failed\n", done, failed);
    return failed == 0 && done > 0 ? 0 : 1;
}

}  // namespace qe
