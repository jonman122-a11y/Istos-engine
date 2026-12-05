// Vendored from Strata (MIT licence), speed-v2 tree 78c1fda0, path src/kernels/cuda/cvec.cu.
// Copyright (c) 2026 Niko1221 and the Strata contributors. Full notice: vendor/strata/LICENSE.
// Unmodified except for this note.
// src/kernels/cuda/cvec.cu - see include/strata/kernels/cvec.hpp.
#include "strata/kernels/cvec.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>

namespace strata::kernels {
namespace {

constexpr int THREADS = 256;
constexpr int MAXK = 16;   // n_embd up to 4096, held in registers between the dot and the update

Cvec g_cvec;                 // the description; its device pointers are the uploading device's
bool g_on_host = false;
// the tables on every device that holds them (a layer split applies the vector on several)
constexpr int kDevices = 64;
struct DevTables { float* dir = nullptr; float* s = nullptr; int* on = nullptr; };
DevTables g_dev[kDevices];
std::vector<float> g_dir_host, g_s_host;
int cur_device() {
    int d = 0;
    if (cudaGetDevice(&d) != cudaSuccess || d < 0 || d >= kDevices) d = 0;
    return d;
}
bool upload_here(std::string& err) {
    DevTables& t = g_dev[cur_device()];
    if (t.dir != nullptr) return true;
    const int flag = g_on_host ? 1 : 0;
    if (cudaMalloc(&t.dir, g_dir_host.size() * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&t.s, g_s_host.size() * sizeof(float)) != cudaSuccess || cudaMalloc(&t.on, sizeof(int)) != cudaSuccess ||
        cudaMemcpy(t.dir, g_dir_host.data(), g_dir_host.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(t.s, g_s_host.data(), g_s_host.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(t.on, &flag, sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "control vector: device allocation failed";
        t = DevTables{};
        return false;
    }
    return true;
}

// the fused hyper-connection read's gate (fused_gr.cu), so a write done here is bitwise the one it would have folded
__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + __expf(-x)); }

// one block per (stream, token): the pending write, then h . v over the stream, then the update
__global__ void cvec_kernel(float* __restrict__ R, const float* __restrict__ dir, const float* __restrict__ s_l,
                            const int* __restrict__ on, int mode, int64_t layer, int n, int hc, int64_t r_ld,
                            const float* __restrict__ bo, int64_t bo_ld, const float* __restrict__ inj,
                            int64_t inj_ld, int write) {
    const int c = blockIdx.x;
    const int64_t t = blockIdx.y;
    float* r = R + t * r_ld + (int64_t) c * n;
    const float s = s_l[layer];
    const bool steer = *on != 0 && s != 0.0f;   // uniform over the block
    if (!steer && !write) return;
    const float* v = dir + layer * n;
    const float w = write ? 2.0f * sigmoidf_(inj[t * inj_ld + c] / (float) hc) : 0.0f;
    const float* b = write ? bo + t * bo_ld : nullptr;
    float x[MAXK];
    float dot = 0.0f;
#pragma unroll
    for (int k = 0; k < MAXK; ++k) {
        const int d = threadIdx.x + k * THREADS;
        if (d < n) {
            float xv = r[d];
            if (write) xv = fmaf(b[d], w, xv);
            x[k] = xv;
            if (steer && mode == 0) dot = fmaf(xv, v[d], dot);
        }
    }
    if (steer && mode == 0) {
        __shared__ float part[THREADS / 32];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
        if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = dot;
        __syncthreads();
        if (threadIdx.x < 32) {
            float p = threadIdx.x < THREADS / 32 ? part[threadIdx.x] : 0.0f;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) p += __shfl_xor_sync(0xffffffffu, p, o);
            if (threadIdx.x == 0) part[0] = p;
        }
        __syncthreads();
        dot = part[0] * s;   // s (h . v)
    }
#pragma unroll
    for (int k = 0; k < MAXK; ++k) {
        const int d = threadIdx.x + k * THREADS;
        if (d < n) {
            float xv = x[k];
            if (steer) xv = mode == 0 ? fmaf(-dot, v[d], xv) : xv + v[d];
            r[d] = xv;
        }
    }
}

}  // namespace

const Cvec& cvec() { return g_cvec; }

bool cvec_upload(const std::vector<float>& dir, const std::vector<float>& s, int mode, int first, int last,
                 int64_t n_embd, int64_t hc, std::string& err) {
    if (n_embd < 1 || n_embd > (int64_t) THREADS * MAXK) { err = "control vector: unsupported n_embd"; return false; }
    if (s.empty() || dir.size() != s.size() * (size_t) n_embd) { err = "control vector: bad table sizes"; return false; }
    int prev = 0;   // a new vector replaces the old one on every device
    cudaGetDevice(&prev);
    for (int d = 0; d < kDevices; ++d) {
        if (g_dev[d].dir == nullptr) continue;
        cudaSetDevice(d);
        cudaDeviceSynchronize();
        cudaFree(g_dev[d].dir);
        cudaFree(g_dev[d].s);
        cudaFree(g_dev[d].on);
        g_dev[d] = DevTables{};
    }
    cudaSetDevice(prev);
    g_dir_host = dir;
    g_s_host = s;
    g_on_host = true;
    if (!upload_here(err)) return false;
    const DevTables& t = g_dev[cur_device()];
    g_cvec.dir = t.dir;
    g_cvec.s = t.s;
    g_cvec.on = t.on;
    g_cvec.mode = mode;
    g_cvec.first = first;
    g_cvec.last = last;
    g_cvec.n_embd = n_embd;
    g_cvec.hc = hc;
    g_cvec.steered.assign(s.size(), false);
    for (size_t l = 0; l < s.size(); ++l) g_cvec.steered[l] = s[l] != 0.0f;
    return true;
}

bool cvec_replicate(std::string& err) { return !g_cvec.loaded() || upload_here(err); }

void cvec_set_enabled(bool on) {
    if (!g_cvec.loaded() || on == g_on_host) return;
    int prev = 0;
    cudaGetDevice(&prev);
    const int v = on ? 1 : 0;
    for (int d = 0; d < kDevices; ++d) {
        if (g_dev[d].on == nullptr) continue;
        cudaSetDevice(d);
        cudaDeviceSynchronize();   // nothing in flight may still read the flag
        cudaMemcpy(g_dev[d].on, &v, sizeof(int), cudaMemcpyHostToDevice);
    }
    cudaSetDevice(prev);
    g_on_host = on;
}

bool cvec_enabled() { return g_cvec.loaded() && g_on_host; }

// ---- Claude train-t4t7: per-request variants of the loaded tables (see cvec.hpp)
const std::vector<float>& cvec_base_dir() { return g_dir_host; }
const std::vector<float>& cvec_base_s() { return g_s_host; }

bool cvec_set_tables(const std::vector<float>& dir, const std::vector<float>& s, std::string& err) {
    if (!g_cvec.loaded()) { err = "control vector: none is loaded"; return false; }
    if (dir.size() != g_dir_host.size() || s.size() != g_s_host.size()) { err = "control vector: bad table sizes"; return false; }
    for (size_t l = 0; l < s.size(); ++l)
        if (s[l] != 0.0f && !g_cvec.covers((int64_t) l)) {
            err = "control vector: layer " + std::to_string(l) + " is not covered by the loaded vector";
            return false;
        }
    int prev = 0;
    cudaGetDevice(&prev);
    bool ok = true;
    for (int d = 0; d < kDevices && ok; ++d) {
        if (g_dev[d].dir == nullptr) continue;
        cudaSetDevice(d);
        cudaDeviceSynchronize();   // nothing in flight may still read the tables
        ok = cudaMemcpy(g_dev[d].dir, dir.data(), dir.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(g_dev[d].s, s.data(), s.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
    }
    cudaSetDevice(prev);
    if (!ok) err = "control vector: the table upload failed";
    return ok;
}

bool cvec_tables(const float** dir, const float** s, const int** on) {
    if (!g_cvec.loaded()) return false;
    const DevTables& t = g_dev[cur_device()];
    if (t.dir == nullptr) return false;
    *dir = t.dir; *s = t.s; *on = t.on;
    return true;
}

void cvec_apply(float* R, int64_t layer, int64_t T, int64_t r_ld, const float* bo, int64_t bo_ld, const float* inj,
                int64_t inj_ld, bool write, void* stream) {
    if (!g_cvec.loaded() || T < 1) return;
    const DevTables& t = g_dev[cur_device()];
    if (t.dir == nullptr) throw std::runtime_error("cvec_apply: the control vector is not on this device (cvec_replicate)");
    const dim3 grid((unsigned) g_cvec.hc, (unsigned) T);
    cvec_kernel<<<grid, THREADS, 0, (cudaStream_t) stream>>>(R, t.dir, t.s, t.on, g_cvec.mode, layer,
                                                            (int) g_cvec.n_embd, (int) g_cvec.hc, r_ld, bo, bo_ld,
                                                            inj, inj_ld, write ? 1 : 0);
    if (cudaPeekAtLastError() != cudaSuccess) throw std::runtime_error("cvec_apply: launch failed");
}

// ---- Claude ext v1: low-rank residual branch (see cvec.hpp) ----
namespace {
constexpr int RL_THREADS = 256;
constexpr int RL_MAX_RANK = 64;
Rlora g_rlora;
int g_rlora_device = -1;

__global__ void rlora_kernel(float* __restrict__ R, int64_t r_ld, const float* __restrict__ A,
                             const float* __restrict__ B, int n, int rank, float scale) {
    float* x = R + (int64_t) blockIdx.x * r_ld;
    __shared__ float t[RL_MAX_RANK];
    __shared__ float part[RL_THREADS / 32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int r = 0; r < rank; ++r) {
        const float* a = A + (int64_t) r * n;
        float acc = 0.0f;
        for (int d = threadIdx.x; d < n; d += RL_THREADS) acc = fmaf(a[d], x[d], acc);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
        if (lane == 0) part[warp] = acc;
        __syncthreads();
        if (threadIdx.x == 0) {
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < RL_THREADS / 32; ++w) s += part[w];
            t[r] = s * scale;
        }
        __syncthreads();
    }
    // every read of x is done (the last __syncthreads above); now the in-place update
    for (int d = threadIdx.x; d < n; d += RL_THREADS) {
        const float* b = B + (int64_t) d * rank;
        float y = 0.0f;
        for (int r = 0; r < rank; ++r) y = fmaf(b[r], t[r], y);
        x[d] += y;
    }
}
}  // namespace

const Rlora& rlora() { return g_rlora; }

bool rlora_upload(const std::vector<float>& a, const std::vector<float>& b, int n, int rank, int layer, float scale,
                  std::string& err) {
    if (g_rlora.loaded()) { err = "res-lora: already loaded"; return false; }
    if (n < 1 || rank < 1 || rank > RL_MAX_RANK || layer < 0) { err = "res-lora: bad shape"; return false; }
    if (a.size() != (size_t) rank * n || b.size() != (size_t) n * rank) { err = "res-lora: bad table sizes"; return false; }
    if (!std::isfinite(scale)) { err = "res-lora: scale not finite"; return false; }
    for (float v : a) if (!std::isfinite(v)) { err = "res-lora: A not finite"; return false; }
    for (float v : b) if (!std::isfinite(v)) { err = "res-lora: B not finite"; return false; }
    float *da = nullptr, *db = nullptr;
    if (cudaMalloc(&da, a.size() * sizeof(float)) != cudaSuccess || cudaMalloc(&db, b.size() * sizeof(float)) != cudaSuccess ||
        cudaMemcpy(da, a.data(), a.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(db, b.data(), b.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(da); cudaFree(db);
        err = "res-lora: device allocation failed";
        return false;
    }
    g_rlora.a = da; g_rlora.b = db; g_rlora.n = n; g_rlora.rank = rank; g_rlora.layer = layer; g_rlora.scale = scale;
    g_rlora_device = cur_device();
    return true;
}

// ---- Claude train-t1t2: runtime slots (see cvec.hpp) ----
namespace { bool g_rlora_startup = false; bool g_rlora_runtime = false; }

bool rlora_slot_upload(const std::vector<float>& a, const std::vector<float>& b, int n, int rank, int layer,
                       float scale, RloraSlot& out, std::string& err) {
    out = RloraSlot{};
    if (n < 1 || rank < 1 || rank > RL_MAX_RANK || layer < 0) { err = "adapter: bad shape"; return false; }
    if (a.size() != (size_t) rank * n || b.size() != (size_t) n * rank) { err = "adapter: bad table sizes"; return false; }
    if (!std::isfinite(scale)) { err = "adapter: scale not finite"; return false; }
    for (float v : a) if (!std::isfinite(v)) { err = "adapter: A not finite"; return false; }
    for (float v : b) if (!std::isfinite(v)) { err = "adapter: B not finite"; return false; }
    float *da = nullptr, *db = nullptr;
    if (cudaMalloc(&da, a.size() * sizeof(float)) != cudaSuccess || cudaMalloc(&db, b.size() * sizeof(float)) != cudaSuccess ||
        cudaMemcpy(da, a.data(), a.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(db, b.data(), b.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(da); cudaFree(db);
        (void) cudaGetLastError();
        err = "adapter: device allocation failed";
        return false;
    }
    out.a = da; out.b = db; out.n = n; out.rank = rank; out.layer = layer; out.scale = scale; out.device = cur_device();
    return true;
}

void rlora_slot_free(RloraSlot& s) {
    if (s.a == nullptr && s.b == nullptr) return;
    int prev = 0;
    cudaGetDevice(&prev);
    if (s.device >= 0) cudaSetDevice(s.device);
    cudaDeviceSynchronize();
    cudaFree(s.a);
    cudaFree(s.b);
    cudaSetDevice(prev);
    s = RloraSlot{};
}

bool rlora_activate(const RloraSlot* s, std::string& err) {
    if (g_rlora_startup || (g_rlora.loaded() && !g_rlora_runtime)) {
        g_rlora_startup = true;
        err = "adapter: a start-up --res-lora branch is loaded";
        return false;
    }
    cudaDeviceSynchronize();   // nothing in flight may still read the old branch
    if (s == nullptr || s->a == nullptr) {
        g_rlora = Rlora{};
        g_rlora_device = -1;
        g_rlora_runtime = false;
        return true;
    }
    g_rlora.a = s->a; g_rlora.b = s->b; g_rlora.n = s->n; g_rlora.rank = s->rank; g_rlora.layer = s->layer;
    g_rlora.scale = s->scale;
    g_rlora_device = s->device;
    g_rlora_runtime = true;
    return true;
}

void rlora_apply(float* R, int64_t layer, int64_t T, int64_t r_ld, void* stream) {
    if (!g_rlora.covers(layer) || T < 1) return;
    if (cur_device() != g_rlora_device) throw std::runtime_error("rlora_apply: the branch is on another device");
    if (r_ld < g_rlora.n) throw std::runtime_error("rlora_apply: row stride below n");
    rlora_kernel<<<(unsigned) T, RL_THREADS, 0, (cudaStream_t) stream>>>(R, r_ld, g_rlora.a, g_rlora.b, g_rlora.n,
                                                                        g_rlora.rank, g_rlora.scale);
    if (cudaPeekAtLastError() != cudaSuccess) throw std::runtime_error("rlora_apply: launch failed");
}

}  // namespace strata::kernels
