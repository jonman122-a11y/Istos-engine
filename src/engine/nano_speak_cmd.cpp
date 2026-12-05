// istos nano-speak: text token ids -> speech with Nano entirely in the engine (T3 + S3Gen flow + HiFT), timed.
//
//   istos nano-speak --t3 t3_fable.qnano --s3gen s3gen_fable.qnano --ids texts.ids [--stream] [--seconds 0]
//                          [--out results.jsonl] [--wav-dir dir] [--seed 1201] [--wait-log <compare log>]
//
// --ids: one phrase per line, T3 text ids (tools/nano/tokenize_texts.py). Whole mode follows ChatterboxTurboTTS.generate:
// T3 samples the speech tokens, then S3Gen decodes them plus three silence tokens (4299) once. --stream follows
// voice/nano_streaming.py: every 40 speech tokens the whole prefix is decoded (fixed noise seed 991), the part up to
// 4800 samples before its end is emitted with a 960-sample blend into what follows, and the final decode supplies the
// rest. Each decode's first 960 samples get S3Gen's trim fade (480 zeros, then a raised-cosine ramp). No watermark yet.
// One warm-up phrase, excluded. Phrases repeat until --seconds have passed (0: each phrase once). Each JSON line:
// phrase, tokens, first_s (first playable audio), total_s, audio_s, gaps/gap_s (simulated playback from the first
// chunk), chunks, t3_s, s3gen_s. --wait-log: start only once that file shows "rep 0: ok" (beside a leased compare_arms run).
// --ahead S (stage 3): pace generation to playback, as a voice that keeps talking: one playback clock runs across the
// phrases; the next phrase starts once at most S seconds of audio are still queued, and generation pauses whenever more
// than S seconds are queued; gaps are then the times the queue ran dry (the phrase's start included), and first_s is
// counted from the phrase's start. 0 (default): unpaced, each phrase timed on its own as before.
// --log-stderr: progress lines to stderr (in-process: stdout is the serve protocol). In the serve process,
// QE_NANO_COSPEAK="<these arguments separated by |>" runs this command on a thread beside the language model.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <cuda_runtime.h>

#include "nano/s3gen.hpp"
#include "nano/t3.hpp"

namespace qe {
namespace {

using Clock = std::chrono::steady_clock;
double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

struct Nano {
    std::unique_ptr<nano::T3> t3;
    std::unique_ptr<nano::S3GenFlow> s3;
    double s3_s = 0.0;
    // speech tokens -> wave (trim fade applied); noise from `seed`
    bool decode(const std::vector<int32_t>& toks, uint64_t seed, std::vector<float>& wav, std::string& err) {
        const auto t = Clock::now();
        if (!s3->encode(toks, nullptr, nullptr, err)) return false;
        const int F = s3->frames();
        std::mt19937_64 rng(seed);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> z((size_t) 80 * F), mel;
        for (float& v : z) v = nd(rng);
        if (!s3->solve(z, mel, err) || !s3->vocode(mel, nullptr, seed, wav, nullptr, err)) return false;
        for (size_t i = 0; i < wav.size() && i < 960; ++i)
            wav[i] *= i < 480 ? 0.0f : (float) ((std::cos(3.14159265358979323846 * (1.0 - (double) (i - 480) / 479.0)) + 1.0) / 2.0);
        s3_s += since(t);
        return true;
    }
};

std::vector<float> blend_start(const std::vector<float>& part, const std::vector<float>& prev) {
    std::vector<float> r(part);
    const size_t n = std::min({prev.size(), r.size(), (size_t) 960});
    if (n > 1)
        for (size_t i = 0; i < n; ++i) {
            const float w = (float) i / (float) (n - 1);
            r[i] = prev[i] * (1.0f - w) + r[i] * w;
        }
    return r;
}

}  // namespace

int nano_speak_command(const std::vector<std::string>& args) {
    std::string t3p, s3p, ids_path, out_path, wav_dir, wait_log;
    bool stream = false;
    double seconds = 0.0, ahead = 0.0;
    FILE* say = stdout;
    uint64_t seed = 1201;
    for (size_t i = 0; i < args.size(); ++i) {
        const std::string& k = args[i];
        auto val = [&]() -> std::string { return i + 1 < args.size() ? args[++i] : std::string(); };
        if (k == "--t3") t3p = val();
        else if (k == "--s3gen") s3p = val();
        else if (k == "--ids") ids_path = val();
        else if (k == "--out") out_path = val();
        else if (k == "--wav-dir") wav_dir = val();
        else if (k == "--wait-log") wait_log = val();
        else if (k == "--stream") stream = true;
        else if (k == "--seconds") seconds = std::atof(val().c_str());
        else if (k == "--ahead") ahead = std::atof(val().c_str());
        else if (k == "--log-stderr") say = stderr;
        else if (k == "--seed") seed = std::strtoull(val().c_str(), nullptr, 10);
        else { std::fprintf(stderr, "nano-speak: unknown option %s\n", k.c_str()); return 2; }
    }
    if (t3p.empty() || s3p.empty() || ids_path.empty()) { std::fprintf(stderr, "nano-speak: --t3, --s3gen and --ids are required\n"); return 2; }
    std::vector<std::vector<int32_t>> phrases;
    {
        std::ifstream in(ids_path);
        std::string line;
        while (std::getline(in, line)) {
            std::istringstream ls(line);
            std::vector<int32_t> p;
            int32_t v;
            while (ls >> v) p.push_back(v);
            if (!p.empty()) phrases.push_back(p);
        }
    }
    if (phrases.empty()) { std::fprintf(stderr, "nano-speak: no phrases in %s\n", ids_path.c_str()); return 2; }
    if (!wait_log.empty()) {   // start inside a leased run: once its log shows a completed request
        const auto t0 = Clock::now();
        for (;;) {
            std::ifstream f(wait_log);
            std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            if (s.find("rep 0: ok") != std::string::npos) break;
            if (since(t0) > 900) { std::fprintf(stderr, "nano-speak: no completed request seen\n"); return 1; }
            std::this_thread::sleep_for(std::chrono::seconds(2));
        }
    }
    cudaStream_t cs = nullptr;
    if (cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking) != cudaSuccess) { std::fprintf(stderr, "no CUDA stream\n"); return 1; }
    std::string err;
    Nano n;
    const auto tl = Clock::now();
    n.t3 = nano::T3::load(t3p, cs, err);
    if (n.t3) n.s3 = nano::S3GenFlow::load(s3p, cs, err);
    if (!n.t3 || !n.s3) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    const double load_s = since(tl);
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    const nano::SampleSpec spec;
    const int stop = n.t3->config().stop_speech, start_tok = n.t3->config().start_speech;
    FILE* out = out_path.empty() ? nullptr : std::fopen(out_path.c_str(), "w");
    if (out) std::fprintf(out, "{\"mode\":\"nano-speak\",\"stream\":%s,\"load_s\":%.3f,\"weights_mib\":%.1f}\n", stream ? "true" : "false",
                          load_s, (n.t3->device_bytes() + n.s3->device_bytes()) / 1048576.0);
    size_t longest = 0;   // the warm-up phrase: the longest, so the decoder's scratch is grown before timing starts
    for (size_t i = 0; i < phrases.size(); ++i)
        if (phrases[i].size() > phrases[longest].size()) longest = i;
    Clock::time_point run_start = Clock::now(), play_end = run_start;
    bool playing = false;   // paced: the playback clock has started
    double busy_s = 0.0;
    int done = 0;
    for (size_t it = 0;; ++it) {
        const bool warm = it == 0;
        const size_t pi = warm ? longest : (it - 1) % phrases.size();
        if (it == 1) run_start = Clock::now();
        if (!warm && ahead > 0.0 && playing) {   // wait until the queued audio is down to `ahead`
            const auto at = play_end - std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(ahead));
            if (at > Clock::now()) std::this_thread::sleep_until(at);
        }
        if (!warm && seconds <= 0.0 && it - 1 >= phrases.size()) break;
        if (!warm && seconds > 0.0 && since(run_start) > seconds) break;
        n.s3_s = 0.0;
        std::vector<std::pair<double, double>> chunks;   // (seconds after the start, audio seconds)
        std::vector<float> all;
        const auto t0 = Clock::now();
        int pgaps = 0;
        double pgap_s = 0.0;
        auto emit = [&](const std::vector<float>& w) {
            chunks.emplace_back(since(t0), w.size() / 24000.0);
            all.insert(all.end(), w.begin(), w.end());
            if (warm || ahead <= 0.0) return;
            const auto now = Clock::now();
            if (!playing || now > play_end) {
                if (playing) { ++pgaps; pgap_s += std::chrono::duration<double>(now - play_end).count(); }
                play_end = now;
                playing = true;
            }
            play_end += std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(w.size() / 24000.0));
            const auto at = play_end - std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(ahead));
            if (at > Clock::now()) std::this_thread::sleep_until(at);   // more than `ahead` queued: let playback catch up
        };
        if (!n.t3->begin(phrases[pi], err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        std::vector<int32_t> hist{start_tok}, toks;
        size_t pos = 0;
        std::vector<float> prev;
        double t3_s = 0.0;
        auto tt = Clock::now();
        for (int k = 0; k < 1000; ++k) {
            const int32_t tok = nano::sample_speech(n.t3->logits(), hist, spec, uni(rng));
            if (tok < 0 || tok == stop) break;
            if (k == 0) hist.clear();
            hist.push_back(tok);
            if (tok < 6561) toks.push_back(tok);
            if (stream && toks.size() >= 40 && (toks.size() - 40) % 40 == 0) {
                t3_s += since(tt);
                std::vector<float> w;
                if (!n.decode(toks, 991, w, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
                if (w.size() > 4800 && w.size() - 4800 > pos) {
                    const size_t end = w.size() - 4800;
                    std::vector<float> part(w.begin() + (long) pos, w.begin() + (long) end);
                    emit(blend_start(part, prev));
                    prev.assign(w.begin() + (long) end, w.begin() + (long) std::min(w.size(), end + 960));
                    pos = end;
                }
                tt = Clock::now();
            }
            if (!n.t3->step(tok, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        }
        t3_s += since(tt);
        std::vector<int32_t> fin(toks);
        fin.insert(fin.end(), {4299, 4299, 4299});
        std::vector<float> w;
        if (!n.decode(fin, 991, w, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        if (pos >= w.size()) { std::fprintf(stderr, "nano-speak: the streamed prefix passed the final audio\n"); return 1; }
        std::vector<float> rest(w.begin() + (long) pos, w.end());
        emit(stream ? blend_start(rest, prev) : rest);
        const double total = since(t0);
        double play_end = chunks[0].first, gap_s = 0.0, audio = 0.0;
        int gaps = 0;
        for (auto [at, dur] : chunks) {
            if (at > play_end + 1e-3) { ++gaps; gap_s += at - play_end; play_end = at; }
            play_end += dur;
            audio += dur;
        }
        if (warm) continue;
        if (ahead > 0.0) { gaps = pgaps; gap_s = pgap_s; }
        busy_s += t3_s + n.s3_s;
        ++done;
        if (out)
            std::fprintf(out, "{\"started_unix\":%.3f,\"phrase\":%zu,\"tokens\":%zu,\"first_s\":%.4f,\"total_s\":%.4f,\"audio_s\":%.3f,"
                              "\"gaps\":%d,\"gap_s\":%.3f,\"chunks\":%zu,\"t3_s\":%.4f,\"s3gen_s\":%.4f}\n",
                         std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count() - total, pi,
                         toks.size(), chunks[0].first, total, audio, gaps, gap_s, chunks.size(), t3_s, n.s3_s);
        if (!wav_dir.empty() && it <= phrases.size()) {   // the first pass's waves, for listening and Whisper
            const std::string p = wav_dir + "/phrase" + std::to_string(pi) + (stream ? "_stream" : "_whole") + ".wav";
            if (FILE* f = std::fopen(p.c_str(), "wb")) {
                const uint32_t ns = (uint32_t) all.size(), rate = 24000, bytes = ns * 2, riff = 36 + bytes, fl = 16, br = rate * 2;
                const uint16_t pcm = 1, ch = 1, al = 2, bits = 16;
                std::fwrite("RIFF", 1, 4, f); std::fwrite(&riff, 4, 1, f); std::fwrite("WAVEfmt ", 1, 8, f); std::fwrite(&fl, 4, 1, f);
                std::fwrite(&pcm, 2, 1, f); std::fwrite(&ch, 2, 1, f); std::fwrite(&rate, 4, 1, f); std::fwrite(&br, 4, 1, f);
                std::fwrite(&al, 2, 1, f); std::fwrite(&bits, 2, 1, f); std::fwrite("data", 1, 4, f); std::fwrite(&bytes, 4, 1, f);
                for (float v : all) {
                    const int16_t q = (int16_t) std::lround(std::max(-1.0f, std::min(1.0f, v)) * 32767.0f);
                    std::fwrite(&q, 2, 1, f);
                }
                std::fclose(f);
            }
        }
        std::fprintf(say, "phrase %zu: %zu tokens, first audio %.3f s, total %.3f s for %.2f s of audio, gaps %d (%.2f s), T3 %.3f + S3Gen %.3f s\n",
                    pi, toks.size(), chunks[0].first, total, audio, gaps, gap_s, t3_s, n.s3_s);
    }
    const double wall = since(run_start);
    if (out) {
        std::fprintf(out, "{\"summary\":true,\"phrases\":%d,\"wall_s\":%.2f,\"busy_s\":%.2f,\"ahead\":%.2f}\n", done, wall, busy_s, ahead);
        std::fclose(out);
    }
    std::fprintf(say, "nano-speak: %d phrases (%s%s), load %.2f s, %.1f MiB of weights, GPU free at load %.2f GiB, busy %.0f%% of %.0f s\n", done,
                 stream ? "streamed" : "whole", ahead > 0.0 ? ", paced" : "", load_s, (n.t3->device_bytes() + n.s3->device_bytes()) / 1048576.0,
                 free_b / 1073741824.0, wall > 0 ? 100.0 * busy_s / wall : 0.0, wall);
    std::fflush(say);
    cudaStreamDestroy(cs);
    return 0;
}

}  // namespace qe
