// Istos Engine entry point (istos.exe; istos-qwen4.exe in the Qwen4 area): `plan` (placement from a profile), `layer-replay` (the M0 parity run,
// CUDA build), and `--serve` with Strata's argument list (CUDA build for generation).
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
#include "engine/hang_watch.hpp"
#include "engine/model_area.hpp"
#include "engine/settings.hpp"
#include "engine/journal.hpp"
#include "engine/telemetry.hpp"
#include "engine/ws_trim.hpp"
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
    // Only Local loads here; Delegated returns the other binary's exit code whatever its sign, Failed returns 1.
    if (const auto h = qe::area::hand_over_if_needed(r.args.native_gguf); h.kind != qe::area::Handover::Kind::Local)
        return h.exit_code;
    qe::settings::apply(qe::area::compiled().name);   // the owner's settings file (engine/settings.hpp)
    qe::telemetry::start(qe::area::compiled().name);   // journal + Istos Monitor status (engine/telemetry.hpp)
#if defined(QE_HAVE_CUDA)
    qe::hang::start("loading the model");   // after the area handover: a parent waiting on its child is not hung
    if (const char* t = std::getenv("QE_HANG_TEST_SLEEP"); t && *t) {   // test hook: a stall before any GPU work
        qe::hang::set_phase("QE_HANG_TEST_SLEEP");
        std::this_thread::sleep_for(std::chrono::duration<double>(std::atof(t)));
    }
    std::string err;
    auto backend = qe::make_model_backend(r.args, err);
    if (!backend) {   // before READY: serve reports a start failure
        std::fprintf(stderr, "istos: %s\n", err.c_str());
        return 1;
    }
    qe::ws_trim::start();   // shared, on by default (engine/ws_trim.hpp)
    start_nano_cospeak();
    qe::serve::LineQueue queue;
    qe::serve::start_stdin_reader(queue);
    qe::serve::LoopOptions opt;
    opt.max_context = r.args.max_context;
    opt.vision = r.args.vision;
    opt.dflash2 = !r.args.dflash2_dir.empty();
    opt.adapter_slots = r.args.adapter_slots;
    opt.score_capture = r.args.score_capture;
    const int rc = qe::serve::run_serve(*backend, opt, queue, [](const std::string& line) {
        std::fwrite(line.data(), 1, line.size(), stdout);
        std::fflush(stdout);
    });
    std::fflush(stdout);
    qe::journal::exit_now(rc);   // the detached stdin reader may still be blocked in a read: leave without waiting for it
#else
    std::fprintf(stderr, "istos: this is the CPU-only build: no model backend; not ready\n");
    return 1;
#endif
}

}  // namespace

namespace qe {
int deepseek_worker_command();
int deepseek_router_command(int argc);
int layer_replay_command(const std::vector<std::string>& args);
int score_command(const std::vector<std::string>& args);
int trellis_check_command(const std::vector<std::string>& args);
int float16_check_command(const std::vector<std::string>& args);
int nano_t3_check_command(const std::vector<std::string>& args);
int nano_s3gen_check_command(const std::vector<std::string>& args);
int nano_speak_command(const std::vector<std::string>& args);
}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);   // the protocol needs unbuffered stdout
    if (argc >= 2 && std::strcmp(argv[1], "deepseek-router") == 0) return qe::deepseek_router_command(argc);
    if ((argc >= 2 && std::strcmp(argv[1], "deepseek") == 0) ||
        (argc >= 3 && std::strcmp(argv[1], "--serve") == 0 && std::strcmp(argv[2], "deepseek") == 0))
        return qe::deepseek_worker_command();
    if (argc >= 2 && std::strcmp(argv[1], "plan") == 0) return plan_command(argc, argv);
    if (argc >= 2 && (std::strcmp(argv[1], "layer-replay") == 0 || std::strcmp(argv[1], "score") == 0 ||
                      std::strcmp(argv[1], "trellis-check") == 0 || std::strcmp(argv[1], "nano-t3-check") == 0 ||
                      std::strcmp(argv[1], "nano-s3gen-check") == 0 || std::strcmp(argv[1], "float16-check") == 0 ||
                      std::strcmp(argv[1], "nano-speak") == 0)) {
#if defined(QE_HAVE_CUDA)
        if (std::strcmp(argv[1], "nano-speak") == 0) return qe::nano_speak_command(std::vector<std::string>(argv + 2, argv + argc));
        if (std::strcmp(argv[1], "nano-s3gen-check") == 0) return qe::nano_s3gen_check_command(std::vector<std::string>(argv + 2, argv + argc));
        if (std::strcmp(argv[1], "nano-t3-check") == 0) return qe::nano_t3_check_command(std::vector<std::string>(argv + 2, argv + argc));
        if (std::strcmp(argv[1], "float16-check") == 0) return qe::float16_check_command(std::vector<std::string>(argv + 2, argv + argc));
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
    std::printf("Istos Engine 0.0.1 (%s area, %s)\n", qe::area::compiled().name, qe::area::compiled().exe);
    std::printf("commands: --serve <engine args> (CUDA build: the line protocol)\n"
                "          score, layer-replay, trellis-check, float16-check (CUDA build: research)\n"
                "          plan\n"
                "          nano-speak, nano-t3-check, nano-s3gen-check (CUDA build: speech)\n"
                "          deepseek, deepseek-router\n"
                "Model support and runtime settings are described in docs/MODEL_AREAS.md\n");
    return 0;
}
