// Compare a producer compiled without fast math against the engine's separately compiled native quantizer.
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace sk = strata::kernels;
namespace {
struct Block { half2 ds; int8_t qs[32]; };
static_assert(sizeof(Block) == 36);

template <bool NativeRounding>
__global__ void produce(const float* x, Block* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    float xi = x[i], peak = fabsf(xi), sum = xi;
    for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, d));
    for (int d = 16; d; d >>= 1) {
        const float peer = __shfl_xor_sync(0xffffffffu, sum, d);
        sum = NativeRounding ? sk::q8_1_native_add(sum, peer) : sum + peer;
    }
    const float s = sk::q8_1_finite(NativeRounding ? sk::q8_1_native_div(peak, 127.0f) : peak / 127.0f);
    out[i / 32].qs[i % 32] = sk::q8_1_quant<NativeRounding>(xi, s, peak);
    if (i % 32 == 0) out[i / 32].ds = sk::q8_1_ds(s, sum);
}

void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
struct DeviceBuffer {
    void* p{};
    explicit DeviceBuffer(size_t n) { check(cudaMalloc(&p, n)); }
    ~DeviceBuffer() { cudaFree(p); }
    DeviceBuffer(const DeviceBuffer&) = delete;
};
struct Stream {
    cudaStream_t p{};
    Stream() { check(cudaStreamCreateWithFlags(&p, cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(p); }
    Stream(const Stream&) = delete;
};
int run() {
    constexpr int groups = 32768, n = groups * 32;
    std::mt19937 gen(4268);
    std::uniform_real_distribution<float> unit(-1, 1);
    std::vector<float> x(n);
    for (int g = 0; g < groups; ++g) {
        const float peak = std::ldexp(.5f + .5f * std::abs(unit(gen)), g % 31 - 15);
        x[g * 32] = peak;
        for (int j = 1; j < 32; ++j) {
            const float tie = (peak / 127.f) * ((int)(gen() % 249) - 124 + .5f);
            float value = tie;
            if (j % 4 == 0) value = peak * unit(gen);
            if (j % 4 == 2) value = std::nextafter(tie, std::numeric_limits<float>::lowest());
            if (j % 4 == 3) value = std::nextafter(tie, std::numeric_limits<float>::max());
            x[g * 32 + j] = value;
        }
    }
    for (int j = 0; j < 32; ++j) {
        x[j] = j % 2 == 0 ? 0.f : -0.f;
        x[32 + j] = (j % 2 == 0 ? 1.f : -1.f) * std::numeric_limits<float>::denorm_min();
    }
    const size_t bytes = groups * sizeof(Block);
    DeviceBuffer in(n * sizeof(float)), ref(bytes), trial(bytes);
    Stream stream;
    check(cudaMemcpyAsync(in.p, x.data(), n * sizeof(float), cudaMemcpyHostToDevice, stream.p));
    sk::native_quantize_q8_1((const float*)in.p, ref.p, n, 1, stream.p);
    std::vector<uint8_t> expected(bytes), got(bytes);
    check(cudaMemcpyAsync(expected.data(), ref.p, bytes, cudaMemcpyDeviceToHost, stream.p));
    int bad[2] = {};
    for (int mode = 0; mode < 2; ++mode) {
        if (mode) produce<true><<<n / 128, 128, 0, stream.p>>>((const float*)in.p, (Block*)trial.p);
        else produce<false><<<n / 128, 128, 0, stream.p>>>((const float*)in.p, (Block*)trial.p);
        check(cudaGetLastError());
        check(cudaMemcpyAsync(got.data(), trial.p, bytes, cudaMemcpyDeviceToHost, stream.p));
        check(cudaStreamSynchronize(stream.p));
        for (size_t i = 0; i < bytes; ++i) {
            if (got[i] != expected[i]) {
                if (bad[mode] < 3) std::printf("mode %d mismatch at block %zu byte %zu: %u versus %u\n",
                    mode, i / sizeof(Block), i % sizeof(Block), (unsigned)got[i], (unsigned)expected[i]);
                ++bad[mode];
            }
        }
    }
    std::printf("blocks %d bytes %zu legacy_differences %d candidate_differences %d\n", groups, bytes, bad[0], bad[1]);
    return bad[0] != 0 && bad[1] == 0 ? 0 : 1;
}
}
int main() {
    try { return run(); }
    catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
}
