// istos nano-t3-check: Nano's T3 in the engine against the PyTorch reference (ENGINE_NANO.md stage 1).
//
//   istos nano-t3-check --weights t3_fable.qnano --ref t3_ref.qnano [--gen-text-ids "id id ..."]
//                             [--seed 1201] [--tokens-out tokens.txt]
//
// Teacher forcing: the reference text, then the reference's sampled tokens one by one; each step's raw speech logits
// are compared with PyTorch's (max absolute error, argmax agreement). Then a free generation of the same text with the
// engine's sampler (its own RNG), timed, its tokens written for S3Gen in Python. GPU: under the exclusive lifecycle.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "nano/qnano.hpp"
#include "nano/t3.hpp"

namespace qe {

int nano_t3_check_command(const std::vector<std::string>& args) {
    std::string weights, ref_path, tokens_out, gen_ids_text;
    uint64_t seed = 1201;
    for (size_t i = 0; i + 1 < args.size(); i += 2) {
        if (args[i] == "--weights") weights = args[i + 1];
        else if (args[i] == "--ref") ref_path = args[i + 1];
        else if (args[i] == "--tokens-out") tokens_out = args[i + 1];
        else if (args[i] == "--seed") seed = std::strtoull(args[i + 1].c_str(), nullptr, 10);
        else if (args[i] == "--gen-text-ids") gen_ids_text = args[i + 1];
        else { std::fprintf(stderr, "nano-t3-check: unknown option %s\n", args[i].c_str()); return 2; }
    }
    if (weights.empty() || ref_path.empty()) { std::fprintf(stderr, "nano-t3-check: --weights and --ref are required\n"); return 2; }
    std::string err;
    nano::QFile ref;
    if (!nano::read_qnano(ref_path, ref, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    const nano::QTensor *rt = ref.find("ref.text_ids"), *rk = ref.find("ref.tokens"), *rl = ref.find("ref.logits");
    if (!rt || !rk || !rl || rl->shape.size() != 2 || rl->shape[0] != rk->numel()) { std::fprintf(stderr, "nano-t3-check: bad reference\n"); return 1; }
    cudaStream_t cs = nullptr;
    if (cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking) != cudaSuccess) { std::fprintf(stderr, "no CUDA stream\n"); return 1; }
    using Clock = std::chrono::steady_clock;
    auto t0 = Clock::now();
    auto t3 = nano::T3::load(weights, cs, err);
    if (!t3) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    const double load_s = std::chrono::duration<double>(Clock::now() - t0).count();
    const int V = t3->config().speech_vocab;
    if (rl->shape[1] != V) { std::fprintf(stderr, "nano-t3-check: reference vocabulary differs\n"); return 1; }
    std::printf("nano t3: loaded in %.2f s, %.1f MiB on the GPU, voice prefix %d positions\n", load_s,
                (double) t3->device_bytes() / 1048576.0, t3->config().prefix_len);

    std::vector<int32_t> text;
    for (float v : rt->data) text.push_back((int32_t) v);
    const int S = (int) rk->numel();
    double max_abs = 0.0, sum_abs = 0.0;
    int argmax_ok = 0;
    auto compare = [&](int s) {
        const std::vector<float>& lg = t3->logits();
        const float* r = rl->data.data() + (size_t) s * (size_t) V;
        int a = 0, b = 0;
        for (int i = 0; i < V; ++i) {
            const double d = std::fabs((double) lg[(size_t) i] - (double) r[i]);
            max_abs = std::max(max_abs, d);
            sum_abs += d;
            if (lg[(size_t) i] > lg[(size_t) a]) a = i;
            if (r[i] > r[b]) b = i;
        }
        argmax_ok += a == b;
    };
    auto tb = Clock::now();
    if (!t3->begin(text, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    const double prefill_ms = 1000.0 * std::chrono::duration<double>(Clock::now() - tb).count();
    compare(0);
    auto ts = Clock::now();
    for (int s = 1; s < S; ++s) {
        if (!t3->step((int32_t) rk->data[(size_t) s - 1], err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        compare(s);
    }
    const double step_ms = S > 1 ? 1000.0 * std::chrono::duration<double>(Clock::now() - ts).count() / (S - 1) : 0.0;
    std::printf("teacher forcing: %d steps, logits max |error| %.3g, mean %.3g, argmax agrees %d/%d; text prefill %.2f ms "
                "(%zu tokens), %.3f ms a step\n",
                S, max_abs, sum_abs / ((double) S * V), argmax_ok, S, prefill_ms, text.size(), step_ms);

    // the sampler: the engine's distribution from PyTorch's own logits, against PyTorch's processed distribution
    if (const nano::QTensor* rp = ref.find("ref.probs"); rp != nullptr && rp->shape.size() == 2 && rp->shape[1] == V) {
        const int K = (int) rp->shape[0];
        double tv_max = 0.0;
        int support_ok = 0;
        std::vector<int32_t> hist{t3->config().start_speech};
        for (int s = 0; s < K && s < S; ++s) {
            std::vector<float> lg(rl->data.begin() + (size_t) s * V, rl->data.begin() + (size_t) (s + 1) * V);
            const std::vector<double> p = nano::speech_probs(lg, hist, nano::SampleSpec{});
            const float* q = rp->data.data() + (size_t) s * V;
            double tv = 0.0;
            bool same = !p.empty();
            for (int i = 0; i < V && same; ++i) {
                tv += 0.5 * std::fabs(p[(size_t) i] - (double) q[i]);
                same = (p[(size_t) i] > 0.0) == (q[i] > 0.0f);
            }
            tv_max = std::max(tv_max, tv);
            support_ok += same;
            if (s == 0) hist.clear();
            hist.push_back((int32_t) rk->data[(size_t) s]);
        }
        std::printf("sampler: %d steps, the same kept tokens on %d, total variation max %.3g\n", K, support_ok, tv_max);
        if (support_ok != K || tv_max > 1e-4) { std::printf("CHECK: the sampler's distribution differs from PyTorch's\n"); return 3; }
    }

    // free generation with the engine's sampler
    if (!gen_ids_text.empty()) {
        text.clear();
        std::istringstream in(gen_ids_text);
        int32_t id;
        while (in >> id) text.push_back(id);
    }
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    nano::SampleSpec spec;
    std::vector<int32_t> hist{t3->config().start_speech}, out;
    auto tg = Clock::now();
    if (!t3->begin(text, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    for (int n = 0; n < 1000; ++n) {
        const int32_t tok = nano::sample_speech(t3->logits(), hist, spec, uni(rng));
        if (tok < 0 || tok == t3->config().stop_speech) break;
        out.push_back(tok);
        if (n == 0) hist.clear();
        hist.push_back(tok);
        if (!t3->step(tok, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    }
    const double gen_s = std::chrono::duration<double>(Clock::now() - tg).count();
    std::printf("generation: %zu speech tokens in %.3f s (%.3f ms a token, %.1f tokens/s; 25 tokens are 1 s of audio)\n",
                out.size(), gen_s, out.empty() ? 0.0 : 1000.0 * gen_s / out.size(), out.size() / std::max(gen_s, 1e-9));
    if (!tokens_out.empty()) {
        FILE* f = std::fopen(tokens_out.c_str(), "w");
        if (f) {
            for (size_t i = 0; i < out.size(); ++i) std::fprintf(f, "%s%d", i ? " " : "", out[i]);
            std::fprintf(f, "\n");
            std::fclose(f);
        }
    }
    cudaStreamDestroy(cs);
    const bool pass = max_abs < 2e-2 && argmax_ok == S;
    std::printf("%s\n", pass ? "PASS" : "CHECK: logits differ beyond the fp32 tolerance (2e-2) or an argmax disagrees");
    return pass ? 0 : 3;
}

}  // namespace qe
