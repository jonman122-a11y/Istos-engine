// Numerically check the draft proposal path using only generated target features.
// The real GGUF lends its embedding and head. The Python reference consumes the
// same embeddings, taps and head logits and checks all seven block positions.
#include "model/dflash2.hpp"
#include "strata/core/native_head.hpp"
#include "strata/artifact/gguf_split.hpp"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace {
void check(cudaError_t e) {
    if (e != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(e));
}
constexpr int H = 2048, V = 248320, Rank = 256, B = 8, Anchor = 1007, Mask = 248077;
template <class T> void write(const std::filesystem::path& dir, const std::string& name, const std::vector<T>& v) {
    std::ofstream f(dir / name, std::ios::binary);
    if (!f.write(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(T)))
        throw std::runtime_error("cannot write " + name);
}
struct Stream {
    cudaStream_t s{};
    Stream() {
        check(cudaStreamCreate(&s));
    }
    ~Stream() {
        cudaStreamDestroy(s);
    }
};
struct Mem {
    float* p{};
    explicit Mem(size_t n) {
        check(cudaMalloc(reinterpret_cast<void**>(&p), n * sizeof(float)));
    }
    ~Mem() {
        if (p)
            cudaFree(p);
    }
};
void run(const char* checkpoint, const char* target, const std::filesystem::path& output, int total) {
    if (total < 1 || total > 2064)
        throw std::runtime_error("fixture length must be 1..2064");
    std::filesystem::create_directories(output);
    Stream stream;
    strata::core::NativeEmbed embed;
    strata::core::NativeHead head;
    auto shards = strata::gguf_split_paths(target);
    std::string error;
    if (!embed.load(shards, H, V, error) || !head.load(shards, H, V, error))
        throw std::runtime_error(error);
    auto model = qe::model::DFlash2::create(checkpoint, &embed, &head, 64, stream.s, error);
    if (!model)
        throw std::runtime_error(error);
    // Fixed CPU integer generator, exact FP32 dyadic values, order [tap,position,dimension].
    std::vector<float> taps(5ULL * total * H);
    uint32_t state = 11921731;
    for (auto& v : taps) {
        state = 1664525u * state + 1013904223u;
        v = float(int(state >> 16) - 32768) * (1.0f / 8192);
    }
    Mem dev(5ULL * 64 * H), emb(2 * H);
    embed.gather_one(Anchor, emb.p, stream.s);
    embed.gather_one(Mask, emb.p + H, stream.s);
    std::vector<float> embedding(2 * H);
    check(cudaMemcpyAsync(embedding.data(), emb.p, 2 * H * sizeof(float), cudaMemcpyDeviceToHost, stream.s));
    std::vector<float> context(size_t(total) * H);
    bool compensated = false;
    for (int start = 0; start < total;) {
        const int n = std::min(start ? 64 : 3, total - start);
        const float* t[5];
        for (int i = 0; i < 5; i++) {
            float* base = dev.p + i * 64 * H;
            check(cudaMemcpyAsync(base, taps.data() + (size_t(i) * total + start) * H, n * H * sizeof(float),
                                  cudaMemcpyHostToDevice, stream.s));
            t[i] = base;
        }
        if (!model->extend(t, n, start, error))
            throw std::runtime_error(error);
        if (!copy_dflash2_fixture_context(*model, n, context.data() + size_t(start) * H, compensated, error))
            throw std::runtime_error(error);
        start += n;
        // Prime both graph sizes on a different anchor and history. The
        // compared invocation must fetch fresh positions on replay.
        if ((model->tuning_flags() & 2) && start < total && (start == 3 || (start > 512 && start - n <= 512))) {
            int32_t scratch[7];
            int count = 0;
            if (!model->draft(Anchor + 1, 7, scratch, count, error) || count != 7)
                throw std::runtime_error(error);
        }
    }
    std::vector<int32_t> ids(7);
    int n = 0;
    if (!model->draft(Anchor, 7, ids.data(), n, error) || n != 7)
        throw std::runtime_error(error);
    std::vector<float> hidden(7 * H), selector(7 * Rank), logits(7 * V);
    if (!copy_dflash2_fixture(*model, hidden.data(), selector.data(), logits.data(), error))
        throw std::runtime_error(error);
    write(output, "taps.f32", taps);
    write(output, "context.f32", context);
    write(output, "compensated.u8", std::vector<uint8_t>{uint8_t(compensated)});
    write(output, "tuning.u8", std::vector<uint8_t>{uint8_t(model->tuning_flags())});
    write(output, "embedding.f32", embedding);
    write(output, "hidden.f32", hidden);
    write(output, "projection.f32", selector);
    write(output, "logits.f32", logits);
    write(output, "ids.i32", ids);
    std::printf("Qwen4 DFlash2 synthetic fixture completed, %d history positions, seven proposals.\n", total);
}
} // namespace
int main(int argc, char** argv) {
    if (argc != 4 && argc != 5) {
        std::fprintf(stderr, "qe_dflash2_fixture DRAFT_DIR TARGET_GGUF OUTPUT_DIR [history positions, default 13]\n");
        return 2;
    }
    try {
        run(argv[1], argv[2], argv[3], argc == 5 ? std::stoi(argv[4]) : 13);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "DFlash2 fixture: %s\n", e.what());
        return 1;
    }
}
