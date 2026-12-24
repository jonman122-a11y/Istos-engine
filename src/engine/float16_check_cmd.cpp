// `istos float16-check [--seed S]`: the card's 16-bit expert kernel (model/float16_expert.hpp) against float64, on made-up
// weights: no file is needed. A model file has its experts in one type; this runs BF16 and F16, alone and mixed, with
// experts that serve one token, a few and a whole window.
//
// Per pair of types it prints the largest relative L2 error of an output row. The exit code is 1 when one is above 1e-6,
// when an entry's bits change with the other tokens its expert serves, or when a row that no entry names was written.
// About 100 MiB of card memory, a few seconds.
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "ggml.h"
#include "model/float16_expert.hpp"
#include "strata/core/geometry.hpp"

namespace qe {

namespace {

constexpr int kTokens = 8;
constexpr double kLimit = 1e-6;
// the tokens each expert serves: a whole window, three, one, a whole window in another order, two
const std::vector<std::vector<int>> kServes = {{0, 1, 2, 3, 4, 5, 6, 7}, {1, 4, 6}, {3}, {7, 5, 3, 1, 6, 4, 2, 0}, {2, 7}};
struct Types { int gate_up, down; };
constexpr Types kTypes[] = {{GGML_TYPE_BF16, GGML_TYPE_BF16}, {GGML_TYPE_F16, GGML_TYPE_F16}, {GGML_TYPE_BF16, GGML_TYPE_F16}, {GGML_TYPE_F16, GGML_TYPE_BF16}};

struct CardMemory {
    void* p = nullptr;
    ~CardMemory() { cudaFree(p); }
};

// n weights of a normal distribution in the type's 16 bits, and what they are exactly
void make(int type, size_t n, std::mt19937& rng, std::vector<uint16_t>& bits, std::vector<float>& exact) {
    std::normal_distribution<float> d(0.0f, 0.02f);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    const size_t at = bits.size();
    bits.resize(at + n);
    exact.resize(at + n);
    if (type == GGML_TYPE_BF16) {
        ggml_fp32_to_bf16_row(v.data(), (ggml_bf16_t*) (bits.data() + at), (int64_t) n);
        ggml_bf16_to_fp32_row((const ggml_bf16_t*) (bits.data() + at), exact.data() + at, (int64_t) n);
    } else {
        ggml_fp32_to_fp16_row(v.data(), (ggml_fp16_t*) (bits.data() + at), (int64_t) n);
        ggml_fp16_to_fp32_row((const ggml_fp16_t*) (bits.data() + at), exact.data() + at, (int64_t) n);
    }
}

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

}  // namespace

int float16_check_command(const std::vector<std::string>& args) {
    uint32_t seed = 1;
    for (size_t i = 0; i < args.size(); ++i) {
        if (args[i] == "--seed" && i + 1 < args.size()) seed = (uint32_t) std::strtoul(args[++i].c_str(), nullptr, 10);
        else { std::fprintf(stderr, "float16-check: unknown argument %s\n", args[i].c_str()); return 2; }
    }
    const int64_t N = strata::core::kCompiledGeometry.n_embd, F = strata::core::kCompiledGeometry.n_ff;
    if (!model::float16_expert_fits(GGML_TYPE_BF16, GGML_TYPE_F16, N, F)) {
        std::fprintf(stderr, "float16-check: the kernel does not take this build's experts (%lld x %lld)\n", (long long) N, (long long) F);
        return 1;
    }
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<float> x((size_t) (kTokens * N));
    for (auto& v : x) v = normal(rng);
    // the plan: one group an expert, the entries' rows in reverse order, and one row (the last) that no entry names
    std::vector<int32_t> start = {0}, token;
    for (const auto& s : kServes) {
        token.insert(token.end(), s.begin(), s.end());
        start.push_back((int32_t) token.size());
    }
    const int entries = (int) token.size(), groups = (int) kServes.size();
    std::vector<int32_t> row((size_t) entries);
    for (int e = 0; e < entries; ++e) row[(size_t) e] = entries - 1 - e;
    bool good = true;
    try {
        cudaStream_t cs = nullptr;
        check(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking), "stream");
        for (const auto [gate_up, down] : kTypes) {
            const auto layout = model::float16_expert_layout(gate_up, down, N, F);
            const size_t rows_bytes = (size_t) (entries + 1) * (size_t) N * 4;
            std::vector<double> want((size_t) entries * (size_t) N);
            std::vector<uint16_t> blobs;
            for (int g = 0; g < groups; ++g) {
                std::vector<float> w;
                std::vector<uint16_t> bits;
                make(gate_up, (size_t) (2 * F * N), rng, bits, w);
                make(down, (size_t) (N * F), rng, bits, w);
                if (bits.size() * 2 != layout.bytes) throw std::runtime_error("the expert's size");
                blobs.insert(blobs.end(), bits.begin(), bits.end());
                for (int e = start[(size_t) g]; e < start[(size_t) g + 1]; ++e) {
                    const float* in = x.data() + (size_t) token[(size_t) e] * (size_t) N;
                    std::vector<double> h((size_t) F);
                    for (int64_t r = 0; r < F; ++r) {
                        double a = 0, b = 0;
                        for (int64_t c = 0; c < N; ++c) {
                            a += (double) w[(size_t) (r * N + c)] * in[c];
                            b += (double) w[(size_t) ((F + r) * N + c)] * in[c];
                        }
                        h[(size_t) r] = a / (1 + std::exp(-a)) * b;
                    }
                    double* out = want.data() + (size_t) row[(size_t) e] * (size_t) N;
                    for (int64_t r = 0; r < N; ++r)
                        for (int64_t c = 0; c < F; ++c) out[r] += (double) w[(size_t) (2 * F * N + r * F + c)] * h[(size_t) c];
                }
            }
            CardMemory weights, rest;   // rest: x, the output rows, the scratch, then the plan
            const size_t x_bytes = x.size() * 4, scratch = strata::kernels::native_expert_scratch_bytes(entries, F);
            const size_t plan_at = (x_bytes + rows_bytes + scratch + 255) & ~(size_t) 255;
            check(cudaMalloc(&weights.p, blobs.size() * 2), "weights");
            check(cudaMalloc(&rest.p, plan_at + (size_t) groups * 8 + (size_t) (groups + 2 + 2 * entries) * 4 + 256), "buffers");
            check(cudaMemcpy(weights.p, blobs.data(), blobs.size() * 2, cudaMemcpyHostToDevice), "weights up");
            auto* base = static_cast<uint8_t*>(rest.p);
            auto* d_x = reinterpret_cast<float*>(base);
            auto* d_out = reinterpret_cast<float*>(base + x_bytes);
            void* d_scratch = base + x_bytes + rows_bytes;
            check(cudaMemcpy(d_x, x.data(), x_bytes, cudaMemcpyHostToDevice), "inputs up");
            // one launch pair over the groups [g0, g1) with only the entries [e0, e1); the rows come back
            const auto run = [&](const std::vector<std::pair<int, std::pair<int, int>>>& plan, int tokens) {
                std::vector<unsigned long long> at;
                std::vector<int32_t> s = {0}, dst, tok;
                for (const auto& [g, es] : plan) {
                    at.push_back((unsigned long long) (static_cast<uint8_t*>(weights.p) + (size_t) g * layout.bytes));
                    for (int e = es.first; e < es.second; ++e) { dst.push_back(row[(size_t) e]); tok.push_back(token[(size_t) e]); }
                    s.push_back((int32_t) dst.size());
                }
                const int32_t count = (int32_t) plan.size();
                auto* d_at = reinterpret_cast<unsigned long long*>(base + plan_at);
                auto* d_s = reinterpret_cast<int32_t*>(d_at + at.size());
                int32_t *d_count = d_s + s.size(), *d_dst = d_count + 1, *d_tok = d_dst + dst.size();
                check(cudaMemcpy(d_at, at.data(), at.size() * 8, cudaMemcpyHostToDevice), "plan up");
                check(cudaMemcpy(d_s, s.data(), s.size() * 4, cudaMemcpyHostToDevice), "plan up");
                check(cudaMemcpy(d_count, &count, 4, cudaMemcpyHostToDevice), "plan up");
                check(cudaMemcpy(d_dst, dst.data(), dst.size() * 4, cudaMemcpyHostToDevice), "plan up");
                check(cudaMemcpy(d_tok, tok.data(), tok.size() * 4, cudaMemcpyHostToDevice), "plan up");
                check(cudaMemset(d_out, 0x7f, rows_bytes), "rows");
                // (one group more than there are: the kernels read the count on the card)
                model::float16_expert_grouped(layout, d_at, d_s, d_count, d_dst, d_tok, count + 1, tokens, d_x, d_scratch, d_out, cs);
                check(cudaStreamSynchronize(cs), "the kernels");
                std::vector<float> got(rows_bytes / 4);
                check(cudaMemcpy(got.data(), d_out, rows_bytes, cudaMemcpyDeviceToHost), "rows down");
                return got;
            };
            std::vector<std::pair<int, std::pair<int, int>>> all;
            for (int g = 0; g < groups; ++g) all.push_back({g, {start[(size_t) g], start[(size_t) g + 1]}});
            const std::vector<float> got = run(all, kTokens);
            double worst = 0;
            int other_bits = 0, stray = 0;
            for (int g = 0; g < groups; ++g)
                for (int e = start[(size_t) g]; e < start[(size_t) g + 1]; ++e) {
                    const size_t r = (size_t) row[(size_t) e] * (size_t) N;
                    double off = 0, size = 0;
                    for (size_t c = r; c < r + (size_t) N; ++c) {
                        off += (got[c] - want[c]) * (got[c] - want[c]);
                        size += want[c] * want[c];
                    }
                    worst = std::max(worst, std::isfinite(off) ? std::sqrt(off / size) : 1.0);
                    const std::vector<float> alone = run({{g, {e, e + 1}}}, 1);
                    other_bits += std::memcmp(alone.data() + r, got.data() + r, (size_t) N * 4) != 0;
                }
            for (size_t c = (size_t) entries * (size_t) N; c < got.size(); ++c) {
                uint32_t bits;
                std::memcpy(&bits, &got[c], 4);
                stray += bits != 0x7f7f7f7fu;
            }
            const bool pass = worst <= kLimit && other_bits == 0 && stray == 0;
            good = good && pass;
            std::printf("float16-check: gate/up %s, down %s: %d entries of %d experts, worst relative error %.3g, %d with other bits alone, "
                        "%d stray values: %s\n", ggml_type_name((ggml_type) gate_up), ggml_type_name((ggml_type) down), entries, groups, worst,
                        other_bits, stray, pass ? "ok" : "FAILED");
        }
        cudaStreamDestroy(cs);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "float16-check: %s\n", e.what());
        return 1;
    }
    return good ? 0 : 1;
}

}  // namespace qe
