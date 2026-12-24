// Experts stored in 16-bit floats on the processor (experts/float16_rows.hpp), on made-up weights: no file is needed.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "experts/dispatch.hpp"
#include "ggml.h"
#include "qe_test.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/pool.hpp"

namespace {

namespace cpu = strata::kernels::cpu;
constexpr int kF16 = 1, kBf16 = 30, kQ8_0 = 8;

std::vector<float> normal(size_t n, uint32_t seed, float size) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> d(0.0f, size);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
}

void put(int type, const std::vector<float>& values, int64_t row, std::vector<uint8_t>& blob) {
    const size_t at = blob.size();
    blob.resize(at + ggml_row_size((ggml_type) type, row) * (values.size() / (size_t) row));
    if (type == kBf16) ggml_fp32_to_bf16_row(values.data(), (ggml_bf16_t*) (blob.data() + at), (int64_t) values.size());
    else if (type == kF16) ggml_fp32_to_fp16_row(values.data(), (ggml_fp16_t*) (blob.data() + at), (int64_t) values.size());
    else ggml_quantize_chunk((ggml_type) type, values.data(), blob.data() + at, 0, (int64_t) values.size() / row, row, nullptr);
}

// an expert of Qwen4-35B-A3B's shape: gate and up 512 x 2048, down 2048 x 512
struct Made {
    int64_t N = 2048, F = 512;
    int gu, d;
    std::vector<uint8_t> blob;
    qe::experts::CpuExpertKernel k;
    bool ok = false;
    Made(int gate_up, int down, uint32_t seed) : gu(gate_up), d(down) {
        put(gu, normal((size_t) (N * F), seed, 0.02f), N, blob);
        put(gu, normal((size_t) (N * F), seed + 1, 0.02f), N, blob);
        put(d, normal((size_t) (N * F), seed + 2, 0.02f), F, blob);
        std::string err;
        ok = qe::experts::bind_cpu_expert(gu, d, N, F, k, err) && k.blob_bytes == blob.size();
        if (!ok) std::printf("  %s\n", err.c_str());
    }
};

double apart(const std::vector<double>& want, const float* got) {
    double e = 0, s = 0;
    for (size_t i = 0; i < want.size(); ++i) { e += (got[i] - want[i]) * (got[i] - want[i]); s += want[i] * want[i]; }
    return std::sqrt(e / s);
}

}  // namespace

TEST(sixteen_bit_experts_take_the_input_unrounded) {
    for (int type : {kBf16, kF16}) {
        Made m(type, type, 11);
        CHECK(m.ok);
        if (!m.ok || !cpu::cpu_avx2_ok()) return;
        CHECK(m.k.blob_bytes == 6291456 && m.k.multi_token_min == 1);
        const auto x = normal((size_t) m.N, 5, 1.0f);
        std::vector<float> y((size_t) m.N), rounded((size_t) m.N);
        std::vector<double> want((size_t) m.N);
        qe::experts::cpu_expert_forward(m.k, m.blob.data(), x.data(), 1, y.data());
        CHECK(qe::experts::f64_expert_reference(type, type, m.N, m.F, m.blob.data(), x.data(), want.data()));
        CHECK(qe::experts::ggml_expert_reference(type, type, m.N, m.F, m.blob.data(), x.data(), rounded.data()));
        const double own = apart(want, y.data()), ggml = apart(want, rounded.data());
        std::printf("  type %d: %.2g from float64 (ggml-cpu, which rounds the input: %.2g)\n", type, own, ggml);
        CHECK(own < 1e-6);
        CHECK(own < ggml / 10);
    }
}

TEST(sixteen_bit_experts_are_the_same_bits_in_any_group_and_partition) {
    // the last two: only one side of the expert is in 16 bits, the other keeps ggml-cpu's product
    const int types[4][2] = {{kBf16, kBf16}, {kF16, kF16}, {kBf16, kQ8_0}, {kQ8_0, kBf16}};
    for (const auto& ty : types) {
        Made m(ty[0], ty[1], 40);
        CHECK(m.ok);
        if (!m.ok || !cpu::cpu_avx2_ok()) return;
        const int most = 11, N = (int) m.N, F = (int) m.F;
        const auto x = normal((size_t) (most * N), 77, 1.0f);
        std::vector<float> alone((size_t) (most * N));
        for (int t = 0; t < most; ++t) qe::experts::cpu_expert_forward(m.k, m.blob.data(), x.data() + t * N, 1, alone.data() + t * N);
        for (int nt = 1; nt <= most; ++nt) {
            std::vector<float> group((size_t) (nt * N)), parts((size_t) (nt * N));
            qe::experts::cpu_expert_forward(m.k, m.blob.data(), x.data(), nt, group.data());
            CHECK(std::memcmp(group.data(), alone.data(), group.size() * 4) == 0);
            qe::experts::CpuExpertRun r;
            r.begin(m.k, m.blob.data(), x.data(), nt, parts.data());
            for (int c : {300, 17, 0}) r.gate_up(c, c == 300 ? F : c == 17 ? 300 : 17);
            r.mid();
            for (int c : {1999, 64, 0}) r.down(c, c == 1999 ? N : c == 64 ? 1999 : 64);
            CHECK(std::memcmp(parts.data(), alone.data(), parts.size() * 4) == 0);
        }
    }
}

TEST(sixteen_bit_experts_through_the_pool) {
    Made a(kBf16, kBf16, 100), b(kBf16, kBf16, 200);
    CHECK(a.ok && b.ok);
    if (!a.ok || !b.ok || !cpu::cpu_avx2_ok()) return;
    const auto& f = *static_cast<const cpu::NativeFmt*>(a.k.impl);
    const int N = (int) a.N, T = 3;
    const auto x = normal((size_t) (T * N), 9, 1.0f);
    std::vector<uint8_t> act((size_t) T * cpu::kNativeActBytes);
    for (int t = 0; t < T; ++t) cpu::native_quant_act(f, x.data() + t * N, act.data() + (size_t) t * cpu::kNativeActBytes);
    std::vector<float> got((size_t) (2 * T * N)), want((size_t) (2 * T * N));
    cpu::ExpertJobMulti jobs[2];
    for (int e = 0; e < 2; ++e) {
        const Made& m = e == 0 ? a : b;
        jobs[e].blob = m.blob.data();
        jobs[e].nt = T - e;   // the second expert serves the last two tokens only
        for (int t = e; t < T; ++t) {
            jobs[e].nact[t - e] = act.data() + (size_t) t * cpu::kNativeActBytes;
            jobs[e].out[t - e] = got.data() + (e * T + t) * N;
        }
        qe::experts::cpu_expert_forward(m.k, m.blob.data(), x.data() + e * N, T - e, want.data() + (e * T + e) * N);
    }
    cpu::ExpertPool pool(3, false);
    pool.run_split_multi_native(f, jobs, 2);
    CHECK(std::memcmp(got.data(), want.data(), got.size() * 4) == 0);
}
