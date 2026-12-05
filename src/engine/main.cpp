// Istos Engine entry point (istos.exe; istos-qwen4.exe in the Qwen4 area): `plan` (placement from a profile), `layer-replay` (the M0 parity run,
// CUDA build), and `--serve` with Strata's argument list (parsed and checked; no generation backend yet).
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <chrono>
#include <thread>
#include <algorithm>
#include <utility>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#include "experts/formats.hpp"
#include "experts/traffic_profile.hpp"
#include "engine/protocol.hpp"
#include "engine/serve_loop.hpp"
#include "engine/model_area.hpp"
#if defined(QE_HAVE_CUDA)
#include "engine/model_backend.hpp"
#include "model/layer_replay.hpp"
#endif
#include "placement/static_plan.hpp"

namespace {

int plan_command(int argc, char** argv) {
    // usage: istos plan <profile.bin> <expert_bytes> <vram_gib> <ram_gib> [top_k]
    if (argc < 6) {
        std::fprintf(stderr, "usage: istos plan <STRP profile> <bytes per expert> <vram GiB> <ram GiB> [top_k]\n");
        return 2;
    }
    int32_t layers = 0, experts = 0;
    std::vector<qe::RankedPair> ranked;
    std::string err;
    if (!qe::read_strp_ranking(argv[2], layers, experts, ranked, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }
    const int32_t top_k = argc > 6 ? std::atoi(argv[6]) : 10;
    auto profile = qe::prior_from_ranking(layers, experts, ranked, top_k);
    std::vector<int64_t> bytes(static_cast<size_t>(layers), std::atoll(argv[3]));
    const double gib = 1024.0 * 1024.0 * 1024.0;
    qe::TierBudget budget{static_cast<int64_t>(std::atof(argv[4]) * gib), static_cast<int64_t>(std::atof(argv[5]) * gib)};
    auto plan = qe::plan_static(profile, bytes, budget);
    std::printf("profile: %d layers x %d experts, %s\n", layers, experts, profile.source.c_str());
    std::printf("hit fractions (from a ranking prior, not a measurement): vram %.3f ram %.3f file %.3f\n",
                plan.vram_hit, plan.ram_hit, plan.file_hit);
    std::printf("expected bytes/token: pcie %.3e file %.3e\n", plan.pcie_bytes_per_token, plan.file_bytes_per_token);
    return 0;
}

// Serve's working-set trim (both off by default): QE_WS_TRIM_BELOW_GIB=N empties the process's working set whenever the
// system's available RAM falls below N GiB (checked once a second); QE_WS_TRIM_SEC=S also does it every S seconds.
// The model file's mapped pages touched by generation (cold experts read in place) otherwise stay in the working set
// and are not "available" until Windows trims them, so a long run drifts down to a RAM floor. Page-locked memory (the
// host store, the stagings) is locked and stays; mapped pages go to the standby list and fault back cheaply.
// (QE_WS_TRIM_REWARM, touching the newest in-place experts back in after a trim, is parked: parked/QE_WS_TRIM_REWARM.patch)
void start_ws_trim() {
#if defined(_WIN32)
    const char* b = std::getenv("QE_WS_TRIM_BELOW_GIB");
    const char* s = std::getenv("QE_WS_TRIM_SEC");
    const double below = b ? std::atof(b) : 0.0, every = s ? std::atof(s) : 0.0;
    if (below <= 0.0 && every <= 0.0) return;
    std::fprintf(stderr, "istos: working-set trim: below %.1f GiB available, every %.0f s (0: off)\n", below, every);
    std::thread([below, every] {
        auto last = std::chrono::steady_clock::now();
        long trims = 0;
        for (;;) {
            std::this_thread::sleep_for(std::chrono::seconds(1));
            MEMORYSTATUSEX ms{};
            ms.dwLength = sizeof(ms);
            GlobalMemoryStatusEx(&ms);
            const double avail = (double) ms.ullAvailPhys / 1073741824.0;
            const auto now = std::chrono::steady_clock::now();
            const bool low = below > 0.0 && avail < below;
            const bool due = every > 0.0 && std::chrono::duration<double>(now - last).count() >= every;
            if (low || due) {
                SetProcessWorkingSetSize(GetCurrentProcess(), (SIZE_T) -1, (SIZE_T) -1);
                last = now;
                MEMORYSTATUSEX m2{};
                m2.dwLength = sizeof(m2);
                GlobalMemoryStatusEx(&m2);
                const double after = (double) m2.ullAvailPhys / 1073741824.0;
                if (++trims <= 3 || trims % 100 == 0)
                    std::fprintf(stderr, "istos: working-set trim %ld (%s): available %.1f -> %.1f GiB\n", trims,
                                 low ? "low" : "periodic", avail, after);
            }
        }
    }).detach();
#endif
}

#if defined(QE_HAVE_CUDA)
}  // namespace
namespace qe { int nano_speak_command(const std::vector<std::string>& args); }
namespace {
// Nano stage 3 test hook (ENGINE_NANO.md): QE_NANO_COSPEAK="--t3|<file>|--s3gen|<file>|--ids|<file>|..." runs nano-speak
// on a thread in this serve process, so speech shares the language model's CUDA context (its kernels on a
// default-priority stream; QE_STREAM_HIGH=1 raises the decode's). Its lines go to stderr; stdout stays the protocol.
void start_nano_cospeak() {
    const char* v = std::getenv("QE_NANO_COSPEAK");
    if (v == nullptr || *v == 0) return;
    std::vector<std::string> a;
    std::string cur;
    for (const char* c = v;; ++c) {
        if (*c == '|' || *c == 0) {
            if (!cur.empty()) a.push_back(cur);
            cur.clear();
            if (*c == 0) break;
        } else {
            cur += *c;
        }
    }
    a.push_back("--log-stderr");
    std::thread([a] {
        const int rc = qe::nano_speak_command(a);
        std::fprintf(stderr, "istos: in-process nano-speak ended, rc=%d\n", rc);
    }).detach();
}
#endif

int serve_command(const std::vector<std::string>& args) {
    // Strata's command line: serve passes `--serve <args>`; an unknown flag is fatal (exit 2) before READY.
    const auto r = qe::protocol::parse_engine_args(args);
    if (!r.ok) {
        std::fprintf(stderr, "%s\n", r.error.c_str());
        return r.exit_code;
    }
    if (r.args.batch > 0) {
        std::fprintf(stderr, "istos: --batch is not supported\n");
        return 2;
    }
    for (const auto& i : r.args.ignored) std::fprintf(stderr, "istos: accepted, not used yet: %s\n", i.c_str());
    // model areas: a model of another shape runs in that area's binary (src/engine/model_area.hpp)
    if (const int handed = qe::area::hand_over_if_needed(r.args.native_gguf); handed >= 0) return handed;
#if defined(QE_HAVE_CUDA)
    std::string err;
    auto backend = qe::make_model_backend(r.args, err);
    if (!backend) {   // before READY: serve reports a start failure
        std::fprintf(stderr, "istos: %s\n", err.c_str());
        return 1;
    }
    start_ws_trim();
    start_nano_cospeak();
    qe::serve::LineQueue queue;
    qe::serve::start_stdin_reader(queue);
    qe::serve::LoopOptions opt;
    opt.max_context = r.args.max_context;
    opt.vision = r.args.vision;
    opt.adapter_slots = r.args.adapter_slots;
    opt.score_capture = r.args.score_capture;
    const int rc = qe::serve::run_serve(*backend, opt, queue, [](const std::string& line) {
        std::fwrite(line.data(), 1, line.size(), stdout);
        std::fflush(stdout);
    });
    std::fflush(stdout);
    std::_Exit(rc);   // the detached stdin reader may still be blocked in a read: leave without waiting for it
#else
    std::fprintf(stderr, "istos: this is the CPU-only build: no model backend; not ready\n");
    return 1;
#endif
}

}  // namespace

namespace qe {
int layer_replay_command(const std::vector<std::string>& args);
int score_command(const std::vector<std::string>& args);
int trellis_check_command(const std::vector<std::string>& args);
int nano_t3_check_command(const std::vector<std::string>& args);
int nano_s3gen_check_command(const std::vector<std::string>& args);
int nano_speak_command(const std::vector<std::string>& args);
}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);   // the protocol needs unbuffered stdout
    if (argc >= 2 && std::strcmp(argv[1], "plan") == 0) return plan_command(argc, argv);
    if (argc >= 2 && (std::strcmp(argv[1], "layer-replay") == 0 || std::strcmp(argv[1], "score") == 0 ||
                      std::strcmp(argv[1], "trellis-check") == 0 || std::strcmp(argv[1], "nano-t3-check") == 0 ||
                      std::strcmp(argv[1], "nano-s3gen-check") == 0 ||
                      std::strcmp(argv[1], "nano-speak") == 0)) {
#if defined(QE_HAVE_CUDA)
        if (std::strcmp(argv[1], "nano-speak") == 0) return qe::nano_speak_command(std::vector<std::string>(argv + 2, argv + argc));
        if (std::strcmp(argv[1], "nano-s3gen-check") == 0) return qe::nano_s3gen_check_command(std::vector<std::string>(argv + 2, argv + argc));
        if (std::strcmp(argv[1], "nano-t3-check") == 0) return qe::nano_t3_check_command(std::vector<std::string>(argv + 2, argv + argc));
        if (std::strcmp(argv[1], "trellis-check") == 0) return qe::trellis_check_command(std::vector<std::string>(argv + 2, argv + argc));
        if (std::strcmp(argv[1], "score") == 0) return qe::score_command(std::vector<std::string>(argv + 2, argv + argc));
        return qe::layer_replay_command(std::vector<std::string>(argv + 2, argv + argc));
#else
        std::fprintf(stderr, "layer-replay and score need the CUDA build (build-cuda.cmd)\n");
        return 2;
#endif
    }
    const std::vector<std::string> all(argv + 1, argv + argc);
    for (const auto& a : all)
        if (a == "--serve") return serve_command(all);
#if defined(QE_MODEL_QWEN4_35B)
    std::printf("Istos Engine 0.0.1 (Qwen4-35B-A3B area, istos-qwen4)\n");
#else
    std::printf("Istos Engine 0.0.1 (Flash-Next area, istos)\n");
#endif
    std::printf("commands: plan, layer-replay (CUDA build), --serve <Strata args> (CUDA build: SCORE and greedy GEN)\n");
    return 0;
}
