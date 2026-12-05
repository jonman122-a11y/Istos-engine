// qe_fit: the engine's adapter fit (src/train/fit.*) from a plan file. Usage: qe_fit <plan.txt>
//
// Plan, one directive per line (paths without spaces):
//   model <main shard>          manifest <file>         (tests/training/ref_layer.py's manifest format)
//   level <L>   rank <k>   a0 <file: k x 10240 float32>   lr <x>   kl_weight <x>   out <dir>
//   keep_decoded <0|1>          (default 1: every layer's dense matrices stay decoded)
//   expert_cache_mib <n>        (default 0: off) decoded routed experts kept across passes, LRU; one expert is 19.7 MB
//                               and a long row at depth touches a few hundred per layer, so a few GB suits short rows
//   head_cache <0|1>            (default 0) keep the decoded output matrix (about 2.5 GB) instead of decoding per pass
//   pin_rows_mib <n>            (default 2048) row residuals page-locked in place up to n MiB for faster uploads
//                               (same bytes; 0: none). Locked pages cannot be paged out: mind the RAM floor
//   row <id> <residual file: T x 10240 float32> <T> <lo> <n> <targets file: n float32 token ids>
//   base <id>                   (a preserve row: its base log-probs, computed before the first step)
//   step <train id> <preserve id | ->   ("-": ce only, no KL term: E5's timing step)
// Writes <out>/log.tsv (step, train, preserve, ce, kl, ms), <out>/a.f32, <out>/b.f32, <out>/adapter.srlora
// (SRLORA01, loadable by the engine's --adapter and the serve's /v1/adapters) and <out>/summary.txt.
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "train/fit.hpp"

using namespace qe::train;

namespace {

bool read_floats(const std::string& path, size_t n, std::vector<float>& v, std::string& err) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { err = "cannot open " + path; return false; }
    if ((size_t)f.tellg() != n * 4) { err = path + ": expected " + std::to_string(n) + " floats"; return false; }
    v.resize(n);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(v.data()), (std::streamsize)(n * 4));
    return (bool)f;
}

bool write_floats(const std::string& path, const std::vector<float>& v) {
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(v.data()), (std::streamsize)(v.size() * 4));
    return (bool)f;
}

// SRLORA01 (flash_deeper_layer.write_srlora; the engine's --adapter format): magic, int32 n, rank, layer,
// float32 alpha (1), then A [rank, n] and B [n, rank] float32.
bool write_srlora(const std::string& path, const std::vector<float>& a, const std::vector<float>& b, int rank,
                  int layer) {
    for (float v : a) if (!std::isfinite(v)) return false;
    for (float v : b) if (!std::isfinite(v)) return false;
    std::ofstream f(path, std::ios::binary);
    const int32_t hdr[3] = {10240, rank, layer};
    const float alpha = 1.0f;
    f.write("SRLORA01", 8);
    f.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    f.write(reinterpret_cast<const char*>(&alpha), 4);
    f.write(reinterpret_cast<const char*>(a.data()), (std::streamsize)(a.size() * 4));
    f.write(reinterpret_cast<const char*>(b.data()), (std::streamsize)(b.size() * 4));
    return (bool)f;
}

int fail(const std::string& e) {
    std::fprintf(stderr, "qe_fit: %s\n", e.c_str());
    return 1;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) { std::fprintf(stderr, "usage: qe_fit <plan.txt>\n"); return 2; }
    auto t_start = std::chrono::steady_clock::now();
    std::ifstream pf(argv[1]);
    if (!pf) return fail(std::string("cannot open ") + argv[1]);
    std::map<std::string, std::string> kv;
    std::map<std::string, FitRow> rows;
    std::vector<std::string> bases;
    std::vector<std::pair<std::string, std::string>> steps;
    std::string line, err;
    while (std::getline(pf, line)) {
        std::istringstream s(line);
        std::string k;
        if (!(s >> k) || k[0] == '#') continue;
        if (k == "row") {
            FitRow r;
            std::string res, tgt;
            if (!(s >> r.id >> res >> r.T >> r.lo >> r.n >> tgt)) return fail("bad row line: " + line);
            if (!read_floats(res, (size_t)r.T * 10240, r.residual, err)) return fail(err);
            std::vector<float> tf;
            if (!read_floats(tgt, (size_t)r.n, tf, err)) return fail(err);
            r.targets.assign(tf.begin(), tf.end());
            rows[r.id] = std::move(r);
        } else if (k == "base") {
            std::string id;
            s >> id;
            bases.push_back(id);
        } else if (k == "step") {
            std::string a, b;
            if (!(s >> a >> b)) return fail("bad step line: " + line);
            steps.emplace_back(a, b);
        } else {
            std::string v;
            s >> v;
            kv[k] = v;
        }
    }
    for (const char* need : {"model", "manifest", "level", "rank", "a0", "lr", "kl_weight", "out"})
        if (!kv.count(need)) return fail(std::string("plan needs ") + need);
    const int level = std::stoi(kv["level"]), rank = std::stoi(kv["rank"]);
    const double lr = std::stod(kv["lr"]);
    const float klw = std::stof(kv["kl_weight"]);
    const bool keep = !kv.count("keep_decoded") || kv["keep_decoded"] != "0";
    const size_t cache_bytes = kv.count("expert_cache_mib") ? (size_t)std::stoull(kv["expert_cache_mib"]) << 20 : 0;
    const bool head_cache = kv.count("head_cache") && kv["head_cache"] != "0";
    // rows page-locked in place for faster uploads (same bytes); the rows map outlives the Fitter
    const size_t pin_bytes = (size_t)std::stoull(kv.count("pin_rows_mib") ? kv["pin_rows_mib"] : "2048") << 20;
    const std::string out = kv["out"];
    for (auto& s : steps)
        if (!rows.count(s.first) || (s.second != "-" && !rows.count(s.second))) return fail("step names an unknown row: " + s.first + " " + s.second);
    for (auto& id : bases) if (!rows.count(id)) return fail("base names an unknown row: " + id);

    std::vector<float> a0;
    if (!read_floats(kv["a0"], (size_t)rank * 10240, a0, err)) return fail(err);
    PackedStore store;
    if (!load_packed(kv["model"], kv["manifest"], level + 1, 48, true, store, err)) return fail(err);
    auto t_loaded = std::chrono::steady_clock::now();
    Fitter fit(store, level, rank);
    if (!fit.init(a0, keep, err, cache_bytes, head_cache, pin_bytes)) return fail(err);
    for (auto& id : bases) if (!fit.base(rows[id], err)) return fail("base " + id + ": " + err);
    cudaDeviceSynchronize();
    auto t_ready = std::chrono::steady_clock::now();

    std::FILE* lg = std::fopen((out + "/log.tsv").c_str(), "w");
    if (!lg) return fail("cannot write " + out + "/log.tsv");
    std::fprintf(lg, "step\ttrain\tpreserve\tce\tkl\tms\n");
    double total_ms = 0;
    for (size_t i = 0; i < steps.size(); ++i) {
        FitStepLog l;
        const FitRow* pres = steps[i].second == "-" ? nullptr : &rows[steps[i].second];
        if (!fit.step(rows[steps[i].first], pres, lr, klw, l, err)) return fail(err);
        std::fprintf(lg, "%zu\t%s\t%s\t%.9g\t%.9g\t%.3f\n", i, l.train.c_str(), l.preserve.c_str(), l.ce, l.kl, l.ms);
        std::fflush(lg);
        total_ms += l.ms;
        std::fprintf(stderr, "step %zu/%zu %s ce %.5f kl %.6f %.0f ms\n", i + 1, steps.size(), l.train.c_str(), l.ce,
                     l.kl, l.ms);
    }
    std::fclose(lg);
    std::vector<float> a, b;
    if (!fit.adapter(a, b, err)) return fail(err);
    if (!write_floats(out + "/a.f32", a) || !write_floats(out + "/b.f32", b)) return fail("cannot write the adapter");
    if (!write_srlora(out + "/adapter.srlora", a, b, rank, level)) return fail("cannot write adapter.srlora");
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    auto secs = [](auto x, auto y) { return std::chrono::duration<double>(y - x).count(); };
    std::FILE* sm = std::fopen((out + "/summary.txt").c_str(), "w");
    if (sm) {
        std::fprintf(sm, "level %d\nrank %d\nsteps %zu\npacked_bytes %zu\nload_seconds %.3f\nready_seconds %.3f\n"
                         "step_ms_total %.1f\nstep_ms_mean %.1f\ndevice_used_bytes_at_end %zu\nkeep_decoded %d\n",
                     level, rank, steps.size(), store.bytes, secs(t_start, t_loaded), secs(t_start, t_ready), total_ms,
                     steps.empty() ? 0.0 : total_ms / steps.size(), total_b - free_b, (int)keep);
        std::fclose(sm);
    }
    return 0;
}
