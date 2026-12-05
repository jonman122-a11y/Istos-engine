// istos nano-s3gen-check: Nano's S3Gen flow in the engine against the PyTorch reference (ENGINE_NANO.md stage 2).
//
//   istos nano-s3gen-check --weights s3gen_fable.qnano --ref s3gen_ref.qnano [--wav-out engine.wav] [--seed 1201]
//
// Encoder: the reference phrase tokens -> h [2T, 512] and mu [80, 2T] against ref.h / ref.mu. Decoder: each estimator
// call on PyTorch's own step inputs (ref.x0 at t 0 -> 0.5, ref.x1 at 0.5 -> 1) with the engine's mu, against ref.dxdt0
// / ref.dxdt1; then the whole solve from ref.z against ref.mel. HiFT: F0 from ref.mel against ref.f0; the wave from
// ref.mel with PyTorch's source (ref.source) against ref.wav; then the engine alone (its mel, its own sine source from
// --seed), timed, written to --wav-out (16-bit PCM, 24 kHz, before the fade and watermark) for listening and Whisper.
// Errors: max absolute and relative to the reference's RMS. GPU: under the exclusive lifecycle.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "nano/qnano.hpp"
#include "nano/s3gen.hpp"

namespace qe {
namespace {

struct Err { double max_abs = 0.0, rel = 0.0; };

// a (engine) against r (reference); `transpose_rc`: the reference is [cols, rows] of a's [rows, cols]
Err compare(const std::vector<float>& a, const std::vector<float>& r, int rows = 0, int cols = 0) {
    Err e;
    double ss = 0.0, rr = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const size_t j = rows ? (size_t) (i % rows) * cols + i / rows : i;   // a [cols, rows] vs r [rows, cols]
        const double d = (double) a[i] - r[j];
        e.max_abs = std::max(e.max_abs, std::fabs(d));
        ss += d * d;
        rr += (double) r[j] * r[j];
    }
    e.rel = rr > 0 ? std::sqrt(ss / rr) : 0.0;
    return e;
}

}  // namespace

int nano_s3gen_check_command(const std::vector<std::string>& args) {
    std::string weights, ref_path, wav_out;
    uint64_t seed = 1201;
    for (size_t i = 0; i + 1 < args.size(); i += 2) {
        if (args[i] == "--weights") weights = args[i + 1];
        else if (args[i] == "--ref") ref_path = args[i + 1];
        else if (args[i] == "--wav-out") wav_out = args[i + 1];
        else if (args[i] == "--seed") seed = std::strtoull(args[i + 1].c_str(), nullptr, 10);
        else { std::fprintf(stderr, "nano-s3gen-check: unknown option %s\n", args[i].c_str()); return 2; }
    }
    if (weights.empty() || ref_path.empty()) { std::fprintf(stderr, "nano-s3gen-check: --weights and --ref are required\n"); return 2; }
    std::string err;
    nano::QFile ref;
    if (!nano::read_qnano(ref_path, ref, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    auto need = [&](const char* n) -> const nano::QTensor* {
        const nano::QTensor* t = ref.find(n);
        if (!t) std::fprintf(stderr, "nano-s3gen-check: the reference lacks %s\n", n);
        return t;
    };
    const nano::QTensor *tp = need("ref.tokens_phrase"), *rh = need("ref.h"), *rmu = need("ref.mu"), *x0 = need("ref.x0"),
                        *d0 = need("ref.dxdt0"), *x1 = need("ref.x1"), *d1 = need("ref.dxdt1"), *z = need("ref.z"),
                        *rmel = need("ref.mel"), *rf0 = need("ref.f0"), *rsrc = need("ref.source"), *rwav = need("ref.wav");
    if (!tp || !rh || !rmu || !x0 || !d0 || !x1 || !d1 || !z || !rmel || !rf0 || !rsrc || !rwav) return 1;
    cudaStream_t cs = nullptr;
    if (cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking) != cudaSuccess) { std::fprintf(stderr, "no CUDA stream\n"); return 1; }
    using Clock = std::chrono::steady_clock;
    auto t0 = Clock::now();
    auto flow = nano::S3GenFlow::load(weights, cs, err);
    if (!flow) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    std::printf("nano s3gen flow: loaded in %.2f s, %.1f MiB, voice prompt %d tokens / %d frames\n",
                std::chrono::duration<double>(Clock::now() - t0).count(), flow->device_bytes() / 1048576.0,
                flow->prompt_tokens(), flow->prompt_frames());
    std::vector<int32_t> toks;
    for (float v : tp->data) toks.push_back((int32_t) v);
    std::vector<float> mu, h;
    auto te = Clock::now();
    if (!flow->encode(toks, &mu, &h, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    const double enc_ms = 1000.0 * std::chrono::duration<double>(Clock::now() - te).count();
    const int F = flow->frames();
    if ((int) rmu->shape[0] != F) { std::fprintf(stderr, "frames %d against the reference's %lld\n", F, (long long) rmu->shape[0]); return 1; }
    const Err eh = compare(h, rh->data), emu = compare(mu, rmu->data, F, 80);   // mu [80, F] vs ref [F, 80]
    std::printf("encoder (%zu tokens -> %d frames, %.1f ms): h max |error| %.3g (rel %.3g); mu max |error| %.3g (rel %.3g)\n",
                toks.size(), F, enc_ms, eh.max_abs, eh.rel, emu.max_abs, emu.rel);
    std::vector<float> dx;
    if (!flow->estimate(x0->data, 0.0f, 0.5f, dx, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    const Err e0 = compare(dx, d0->data);
    if (!flow->estimate(x1->data, 0.5f, 1.0f, dx, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    const Err e1 = compare(dx, d1->data);
    std::printf("decoder steps (engine mu, PyTorch inputs): dxdt0 max |error| %.3g (rel %.3g); dxdt1 max |error| %.3g (rel %.3g)\n",
                e0.max_abs, e0.rel, e1.max_abs, e1.rel);
    std::vector<float> mel;
    auto ts = Clock::now();
    if (!flow->solve(z->data, mel, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    const double sol_ms = 1000.0 * std::chrono::duration<double>(Clock::now() - ts).count();
    if (mel.size() != rmel->data.size()) { std::fprintf(stderr, "mel size %zu against %zu\n", mel.size(), rmel->data.size()); return 1; }
    const Err em = compare(mel, rmel->data);
    std::printf("solve (2 steps, %.1f ms): phrase mel [80, %zu] max |error| %.3g (rel %.3g)\n", sol_ms, mel.size() / 80, em.max_abs, em.rel);
    // HiFT on PyTorch's mel and source
    std::vector<float> wav, f0;
    if (!flow->vocode(rmel->data, &rsrc->data, seed, wav, &f0, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    const Err ef0 = compare(f0, rf0->data), ew = compare(wav, rwav->data);
    std::printf("HiFT (PyTorch mel and source): F0 max |error| %.3g Hz (rel %.3g); wave [%zu] max |error| %.3g (rel %.3g)\n",
                ef0.max_abs, ef0.rel, wav.size(), ew.max_abs, ew.rel);
    // the engine alone: its own mel and its own source
    auto tv = Clock::now();
    if (!flow->vocode(mel, nullptr, seed, wav, nullptr, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    const double voc_ms = 1000.0 * std::chrono::duration<double>(Clock::now() - tv).count();
    const double audio_s = wav.size() / 24000.0;
    std::printf("engine alone: encode %.1f + solve %.1f + HiFT %.1f ms for %.2f s of audio (%.1fx real time)\n", enc_ms, sol_ms,
                voc_ms, audio_s, audio_s / ((enc_ms + sol_ms + voc_ms) / 1000.0));
    if (!wav_out.empty()) {
        FILE* f = std::fopen(wav_out.c_str(), "wb");
        if (f) {
            const uint32_t n = (uint32_t) wav.size(), rate = 24000, bytes = n * 2, riff = 36 + bytes, fmt_len = 16, byte_rate = rate * 2;
            const uint16_t pcm = 1, ch = 1, align = 2, bits = 16;
            std::fwrite("RIFF", 1, 4, f); std::fwrite(&riff, 4, 1, f); std::fwrite("WAVEfmt ", 1, 8, f);
            std::fwrite(&fmt_len, 4, 1, f); std::fwrite(&pcm, 2, 1, f); std::fwrite(&ch, 2, 1, f); std::fwrite(&rate, 4, 1, f);
            std::fwrite(&byte_rate, 4, 1, f); std::fwrite(&align, 2, 1, f); std::fwrite(&bits, 2, 1, f);
            std::fwrite("data", 1, 4, f); std::fwrite(&bytes, 4, 1, f);
            for (float v : wav) {
                const int16_t q = (int16_t) std::lround(std::max(-1.0f, std::min(1.0f, v)) * 32767.0f);
                std::fwrite(&q, 2, 1, f);
            }
            std::fclose(f);
            std::printf("wrote %s\n", wav_out.c_str());
        }
    }
    cudaStreamDestroy(cs);
    const bool pass = eh.rel < 1e-3 && emu.rel < 1e-3 && e0.rel < 1e-3 && e1.rel < 1e-3 && em.rel < 2e-3 && ef0.rel < 1e-3 &&
                      ew.rel < 5e-3;
    std::printf("%s\n", pass ? "PASS" : "CHECK: an error above the fp32 tolerance (relative 1e-3; 2e-3 solved mel; 5e-3 wave)");
    return pass ? 0 : 3;
}

}  // namespace qe
