// Time the production Q6_K vocabulary head on the actual served weights. No generation or file writes.
#include "strata/core/native_head.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include <cuda_runtime.h>

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace sk = strata::kernels;
constexpr int width = 2560, vocab = 248320, repeats = 48;

void check(cudaError_t e, const char* action) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(action) + ": " + cudaGetErrorString(e));
}

struct Buffer {
    void* p = nullptr;
    explicit Buffer(size_t bytes) { check(cudaMalloc(&p, bytes), "allocate"); }
    ~Buffer() { cudaFree(p); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    float* floats() const { return static_cast<float*>(p); }
};

struct Event {
    cudaEvent_t e{};
    Event() { check(cudaEventCreate(&e), "event"); }
    ~Event() { cudaEventDestroy(e); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
};

void run(const std::vector<std::string>& shards) {
    strata::core::NativeHead head;
    std::string error;
    if (!head.load(shards, width, vocab, error)) throw std::runtime_error(error);
    if (head.type() != 14) throw std::runtime_error("this screen requires a Q6_K output head");
    cudaDeviceProp device{};
    int ordinal = 0;
    check(cudaGetDevice(&ordinal), "device");
    check(cudaGetDeviceProperties(&device, ordinal), "device properties");
    const int cc = 10 * device.major + device.minor;
    std::printf("device,%s,%d\n", device.name, cc);
    cudaStream_t stream{};
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    try {
        Event begin, end;
        std::mt19937 rng(117);
        std::uniform_real_distribution<float> value(-1.f, 1.f);
        for (int t = 1; t <= 4; ++t) {
            const size_t xbytes = size_t(t) * width * sizeof(float);
            const size_t ybytes = size_t(t) * vocab * sizeof(float);
            Buffer input(xbytes), q(sk::native_q8_1_bytes(width, t)), il(sk::native_q8_1_il_bytes(width, t)), y(ybytes);
            std::vector<float> x(size_t(t) * width), reference(size_t(t) * vocab), actual(reference.size());
            for (auto& f : x) f = value(rng);
            check(cudaMemcpyAsync(input.p, x.data(), xbytes, cudaMemcpyHostToDevice, stream), "input");
            sk::native_quantize_q8_1(input.floats(), q.p, width, t, stream);
            const int stock = sk::native_mmvq_il_supported(14, t, vocab) ? sk::native_mmvq_il_rows_for(cc, 14, t, vocab) : 0;
            auto launch = [&](int rows) {
                if (!rows) {
                    sk::native_mmvq(14, head.weights(), q.p, y.floats(), width, vocab, t, stream);
                } else {
                    if (t > 1) sk::native_q8_1_interleave(q.p, il.p, width, t, stream);
                    sk::native_mmvq_il(14, head.weights(), q.p, il.p, y.floats(), width, vocab, t, stream);
                }
            };
            auto read = [&](std::vector<float>& out) {
                check(cudaMemcpyAsync(out.data(), y.p, ybytes, cudaMemcpyDeviceToHost, stream), "read output");
                check(cudaStreamSynchronize(stream), "read sync");
            };
            launch(0);
            read(reference);
            for (float f : reference) if (!std::isfinite(f)) throw std::runtime_error("nonfinite reference logit");
            constexpr std::array<int, 4> choices{0, 1, 2, 4};
            for (int r : choices) {
                sk::native_mmvq_il_tune(r);
                if (r && !sk::native_mmvq_il_supported(14, t, vocab)) throw std::runtime_error("requested kernel unavailable");
                launch(r);
                read(actual);
                if (std::memcmp(actual.data(), reference.data(), ybytes) != 0) throw std::runtime_error("head parity failure");
                for (int j = 0; j < 12; ++j) launch(r);
            }
            check(cudaStreamSynchronize(stream), "warm up");
            for (int pass = 0; pass < 8; ++pass) {
                for (int slot = 0; slot < 4; ++slot) {
                    const int i = pass < 4 ? (pass + slot) % 4 : (7 - pass + 3 - slot) % 4;
                    const int r = choices[i];
                    sk::native_mmvq_il_tune(r);
                    check(cudaEventRecord(begin.e, stream), "start");
                    for (int j = 0; j < repeats; ++j) launch(r);
                    check(cudaEventRecord(end.e, stream), "end");
                    check(cudaEventSynchronize(end.e), "timing sync");
                    float ms = 0;
                    check(cudaEventElapsedTime(&ms, begin.e, end.e), "elapsed");
                    std::printf("sample,%d,%d,%d,%d,%.4f\n", t, pass, r, stock, ms * 1000.0 / repeats);
                }
            }
            sk::native_mmvq_il_tune(0);
        }
    } catch (...) {
        cudaStreamDestroy(stream);
        throw;
    }
    check(cudaStreamDestroy(stream), "destroy stream");
}
}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--check-head-override") == 0) {
        // Run in a fresh process with STRATA_MMVQ_IL_ROWS=14:2:248320=2.
        return strata::kernels::native_mmvq_il_rows_for(86, 14, 2, 248320) == 2 &&
               strata::kernels::native_mmvq_il_rows_for(86, 14, 2, 12288) == 0 &&
               strata::kernels::native_mmvq_il_rows_for(86, 14, 2, 10240) == 1 &&
               strata::kernels::native_mmvq_il_rows_for(86, 14, 3, 248320) == 2 &&
               strata::kernels::native_mmvq_il_rows_for(86, 13, 2, 248320) == 1 ? 0 : 1;
    }
    if (argc < 2) { std::fprintf(stderr, "usage: qe_head_rows <model shards in order>\n"); return 2; }
    try { run(std::vector<std::string>(argv + 1, argv + argc)); }
    catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
    return 0;
}
