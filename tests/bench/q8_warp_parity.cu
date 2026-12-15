// Istos's warp-per-row Q8_0 matrix-vector (QE_Q8_WARP, native_q8_0_warp_mmvq) against the default one-column kernel
// on the Qwen4 dense shapes: every output must be bitwise equal; then both are timed on weights cycled through more
// copies than L2 holds (the decode case: each matrix is read once per token). One JSON line on stdout.
// Synthetic weights and activations only. Run on an idle GPU.
#include "strata/kernels/native_mmvq.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace sk = strata::kernels;
namespace {
void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
struct DeviceBuffer {
    void* p{};
    explicit DeviceBuffer(size_t n) { check(cudaMalloc(&p, n)); }
    ~DeviceBuffer() { cudaFree(p); }
    DeviceBuffer(const DeviceBuffer&) = delete;
};

struct Shape { int n_in, n_out; const char* what; };

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int run() {
    const Shape shapes[] = {{2048, 8192, "attn_qkv/q"}, {2048, 4096, "attn_gate"}, {4096, 2048, "attn_output/ssm_out"},
                            {2048, 512, "attn_k/v, shexp gate/up"}, {8192, 256, "hc down"}, {2048, 32, "ssm alpha/beta"}};
    cudaStream_t s{};
    check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    cudaEvent_t e0{}, e1{};
    check(cudaEventCreate(&e0));
    check(cudaEventCreate(&e1));
    std::mt19937 gen(6221);
    std::uniform_int_distribution<int> q(-127, 127);
    std::uniform_real_distribution<float> unit(-1.f, 1.f);
    bool all_equal = true;
    std::string out = "{\"shapes\":[";
    for (size_t si = 0; si < sizeof(shapes) / sizeof(shapes[0]); ++si) {
        const Shape sh = shapes[si];
        const size_t nb = size_t(sh.n_in) / 32;
        const size_t wbytes = size_t(sh.n_out) * nb * 34;
        const int copies = int(std::max<size_t>(2, (96ull << 20) / wbytes + 1));   // > 96 MiB in all: past L2
        std::vector<uint8_t> host(wbytes);
        DeviceBuffer w(wbytes * copies), xf(size_t(sh.n_in) * 4), xq(nb * 36);
        DeviceBuffer y_ref(size_t(sh.n_out) * 4 * copies), y_new(size_t(sh.n_out) * 4 * copies);
        for (int c = 0; c < copies; ++c) {
            for (size_t b = 0; b < size_t(sh.n_out) * nb; ++b) {
                const __half d = __float2half(std::ldexp(0.5f + 0.5f * std::abs(unit(gen)), -int(gen() % 12)));
                std::memcpy(&host[b * 34], &d, 2);
                for (int j = 0; j < 32; ++j) host[b * 34 + 2 + j] = uint8_t(int8_t(q(gen)));
            }
            check(cudaMemcpy(static_cast<uint8_t*>(w.p) + wbytes * c, host.data(), wbytes, cudaMemcpyHostToDevice));
        }
        std::vector<float> x(sh.n_in);
        for (auto& v : x) v = unit(gen) * 3.f;
        check(cudaMemcpy(xf.p, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
        sk::native_quantize_q8_1(static_cast<const float*>(xf.p), xq.p, sh.n_in, 1, s);
        auto wc = [&](int c) { return static_cast<const uint8_t*>(w.p) + wbytes * c; };
        auto yr = [&](int c) { return static_cast<float*>(y_ref.p) + size_t(sh.n_out) * c; };
        auto yn = [&](int c) { return static_cast<float*>(y_new.p) + size_t(sh.n_out) * c; };
        // kernel k: 0 default, 1 and 2 the two Istos forms
        auto call = [&](int k, int c) {
            if (k == 0) { sk::native_q8_0_mmvq(wc(c), xq.p, yr(c), sh.n_in, sh.n_out, 1, s); return true; }
            return sk::native_q8_0_warp_mmvq(wc(c), xq.p, yn(c), sh.n_in, sh.n_out, s, k);
        };
        std::vector<uint32_t> a(size_t(sh.n_out) * copies), b(a.size());
        for (int c = 0; c < copies; ++c) call(0, c);
        check(cudaStreamSynchronize(s));
        check(cudaMemcpy(a.data(), y_ref.p, a.size() * 4, cudaMemcpyDeviceToHost));
        bool taken[3] = {true, true, true};
        size_t diff[3] = {};
        for (int k = 1; k < 3; ++k) {
            check(cudaMemsetAsync(y_new.p, 0xff, b.size() * 4, s));
            for (int c = 0; c < copies; ++c) taken[k] = call(k, c) && taken[k];
            check(cudaStreamSynchronize(s));
            check(cudaMemcpy(b.data(), y_new.p, b.size() * 4, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < a.size(); ++i) diff[k] += a[i] != b[i];
            all_equal = all_equal && taken[k] && diff[k] == 0;
        }
        // timing: one CUDA graph per kernel of `copies` calls (each copy once: past L2), as the engine's decode graph
        // runs them; 21 replays per kernel, interleaved; median per call.
        cudaGraphExec_t ex[3] = {};
        for (int k = 0; k < 3; ++k) {
            cudaGraph_t g{};
            check(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
            for (int c = 0; c < copies; ++c) call(k, c);
            check(cudaStreamEndCapture(s, &g));
            check(cudaGraphInstantiate(&ex[k], g, 0));
            check(cudaGraphDestroy(g));
            check(cudaGraphLaunch(ex[k], s));
        }
        check(cudaStreamSynchronize(s));
        std::vector<double> t[3];
        for (int rep = 0; rep < 63; ++rep) {
            const int k = rep % 3;
            check(cudaEventRecord(e0, s));
            check(cudaGraphLaunch(ex[k], s));
            check(cudaEventRecord(e1, s));
            check(cudaEventSynchronize(e1));
            float ms = 0;
            check(cudaEventElapsedTime(&ms, e0, e1));
            t[k].push_back(1000.0 * ms / copies);
        }
        for (auto& e : ex) cudaGraphExecDestroy(e);
        const double u0 = median(t[0]), u1 = median(t[1]), u2 = median(t[2]);
        char line[768];
        std::snprintf(line, sizeof line,
                      "%s{\"n_in\":%d,\"n_out\":%d,\"what\":\"%s\",\"copies\":%d,\"warp_taken\":%s,\"warp_differences\":%zu,"
                      "\"row_taken\":%s,\"row_differences\":%zu,\"default_us\":%.2f,\"warp_us\":%.2f,\"row_us\":%.2f,"
                      "\"default_gbps\":%.0f,\"warp_gbps\":%.0f,\"row_gbps\":%.0f}",
                      si ? "," : "", sh.n_in, sh.n_out, sh.what, copies, taken[1] ? "true" : "false", diff[1],
                      taken[2] ? "true" : "false", diff[2], u0, u1, u2, wbytes / u0 / 1e3, wbytes / u1 / 1e3, wbytes / u2 / 1e3);
        out += line;
    }
    // groups: the matvecs a Qwen4 decode layer runs on one activation (GDN qkv + gate; QSA k + v + q), as one
    // native_q8_0_mmvq_group launch against separate calls: bitwise equal, then timed as graphs over layer copies
    out += "],\"groups\":[";
    struct G { const char* what; std::vector<int> outs; };
    const G groups[] = {{"gdn qkv+gate", {8192, 4096}}, {"qsa k+v+q", {512, 512, 8192}}};
    for (size_t gi = 0; gi < 2; ++gi) {
        const int n_in = 2048;
        const size_t nb = n_in / 32;
        const auto& outs = groups[gi].outs;
        size_t layer_bytes = 0, layer_rows = 0;
        for (int o : outs) { layer_bytes += size_t(o) * nb * 34; layer_rows += size_t(o); }
        const int layers = int(std::max<size_t>(2, (96ull << 20) / layer_bytes + 1));
        DeviceBuffer w(layer_bytes * layers), xf(size_t(n_in) * 4), xq(nb * 36);
        DeviceBuffer ya(layer_rows * 4 * layers), yb(layer_rows * 4 * layers);
        std::vector<uint8_t> host(layer_bytes);
        for (int c = 0; c < layers; ++c) {
            for (size_t b = 0; b < layer_bytes / 34; ++b) {
                const __half d = __float2half(std::ldexp(0.5f + 0.5f * std::abs(unit(gen)), -int(gen() % 12)));
                std::memcpy(&host[b * 34], &d, 2);
                for (int j = 0; j < 32; ++j) host[b * 34 + 2 + j] = uint8_t(int8_t(q(gen)));
            }
            check(cudaMemcpy(static_cast<uint8_t*>(w.p) + layer_bytes * c, host.data(), layer_bytes, cudaMemcpyHostToDevice));
        }
        std::vector<float> x(n_in);
        for (auto& v : x) v = unit(gen) * 3.f;
        check(cudaMemcpy(xf.p, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
        sk::native_quantize_q8_1(static_cast<const float*>(xf.p), xq.p, n_in, 1, s);
        auto run_layer = [&](int c, bool grouped) {
            sk::NativeQ8Mat mats[sk::kQ8GroupMax];
            size_t woff = layer_bytes * c, yoff = layer_rows * c;
            float* ybase = static_cast<float*>((grouped ? yb : ya).p);
            for (size_t i = 0; i < outs.size(); ++i) {
                mats[i] = {static_cast<const uint8_t*>(w.p) + woff, ybase + yoff, outs[i]};
                woff += size_t(outs[i]) * nb * 34;
                yoff += size_t(outs[i]);
            }
            if (grouped) return sk::native_q8_0_mmvq_group(mats, int(outs.size()), xq.p, n_in, s);
            for (size_t i = 0; i < outs.size(); ++i) sk::native_q8_0_mmvq(mats[i].weights, xq.p, mats[i].y, n_in, outs[i], 1, s);
            return true;
        };
        bool gtaken = true;
        check(cudaMemsetAsync(yb.p, 0xff, layer_rows * 4 * layers, s));
        for (int c = 0; c < layers; ++c) { run_layer(c, false); gtaken = run_layer(c, true) && gtaken; }
        check(cudaStreamSynchronize(s));
        std::vector<uint32_t> ra(layer_rows * layers), rb(ra.size());
        check(cudaMemcpy(ra.data(), ya.p, ra.size() * 4, cudaMemcpyDeviceToHost));
        check(cudaMemcpy(rb.data(), yb.p, rb.size() * 4, cudaMemcpyDeviceToHost));
        size_t gdiff = 0;
        for (size_t i = 0; i < ra.size(); ++i) gdiff += ra[i] != rb[i];
        all_equal = all_equal && gtaken && gdiff == 0;
        cudaGraphExec_t ex[2] = {};
        for (int k = 0; k < 2; ++k) {
            cudaGraph_t g{};
            check(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
            for (int c = 0; c < layers; ++c) run_layer(c, k == 1);
            check(cudaStreamEndCapture(s, &g));
            check(cudaGraphInstantiate(&ex[k], g, 0));
            check(cudaGraphDestroy(g));
            check(cudaGraphLaunch(ex[k], s));
        }
        check(cudaStreamSynchronize(s));
        std::vector<double> t[2];
        for (int rep = 0; rep < 42; ++rep) {
            const int k = rep % 2;
            check(cudaEventRecord(e0, s));
            check(cudaGraphLaunch(ex[k], s));
            check(cudaEventRecord(e1, s));
            check(cudaEventSynchronize(e1));
            float ms = 0;
            check(cudaEventElapsedTime(&ms, e0, e1));
            t[k].push_back(1000.0 * ms / layers);
        }
        for (auto& e : ex) cudaGraphExecDestroy(e);
        char line[512];
        std::snprintf(line, sizeof line,
                      "%s{\"what\":\"%s\",\"layers\":%d,\"taken\":%s,\"differences\":%zu,\"separate_us\":%.2f,\"group_us\":%.2f}",
                      gi ? "," : "", groups[gi].what, layers, gtaken ? "true" : "false", gdiff, median(t[0]), median(t[1]));
        out += line;
    }
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, 0));
    out += std::string("],\"device\":\"") + prop.name + "\",\"pass\":" + (all_equal ? "true" : "false") + "}";
    std::printf("%s\n", out.c_str());
    return all_equal ? 0 : 1;
}
}  // namespace
int main() {
    try { return run(); }
    catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
}
