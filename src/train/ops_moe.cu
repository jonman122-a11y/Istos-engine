// M7 moe ops. See ops_moe.hpp.
#include <algorithm>
#include <map>

#include "train/ops_basic.hpp"
#include "train/ops_moe.hpp"

namespace qe::train {

DevInts::~DevInts() { if (p) cudaFree(p); }
bool DevInts::alloc(size_t count, std::string& err) {
    if (p) { cudaFree(p); p = nullptr; n = 0; }
    if (!count) return true;
    QE_TRAIN_CUDA(cudaMalloc(&p, count * sizeof(int)));
    n = count;
    return true;
}
bool DevInts::upload(const std::vector<int>& h, std::string& err) {
    if (h.size() != n && !alloc(h.size(), err)) return false;
    if (n) QE_TRAIN_CUDA(cudaMemcpy(p, h.data(), n * sizeof(int), cudaMemcpyHostToDevice));
    return true;
}

namespace {

constexpr int kT = 256;
constexpr float kClamp = 6.103515625e-5f;

__device__ inline float bsum(float v, float* sh) {
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int s = kT / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    float r = sh[0];
    __syncthreads();
    return r;
}
__device__ inline float bmax(float v, float* sh) {
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int s = kT / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) sh[threadIdx.x] = fmaxf(sh[threadIdx.x], sh[threadIdx.x + s]);
        __syncthreads();
    }
    float r = sh[0];
    __syncthreads();
    return r;
}

// softmax max and sum for one token row
__device__ inline void softmax_stats(const float* l, int E, float* sh, float& mx, float& sum) {
    float m = -3.0e38f;
    for (int i = threadIdx.x; i < E; i += kT) m = fmaxf(m, l[i]);
    mx = bmax(m, sh);
    float s = 0.f;
    for (int i = threadIdx.x; i < E; i += kT) s += expf(l[i] - mx);
    sum = bsum(s, sh);
}

__global__ void router_fwd_k(const float* logits, const int* ids, float* w, int E, int K) {
    __shared__ float sh[kT];
    const int t = blockIdx.x;
    const float* l = logits + (size_t)t * E;
    float mx, sum;
    softmax_stats(l, E, sh, mx, sum);
    if (threadIdx.x == 0) {
        float g[32], s = 0.f;
        for (int k = 0; k < K; k++) { g[k] = expf(l[ids[t * K + k]] - mx) / sum; s += g[k]; }
        const float sc = fmaxf(s, kClamp);
        for (int k = 0; k < K; k++) w[t * K + k] = g[k] / sc;
    }
}

__global__ void router_bwd_k(const float* logits, const int* ids, const float* dw, float* dl, int E, int K) {
    __shared__ float sh[kT];
    __shared__ float sdg[32], sc_c;
    const int t = blockIdx.x;
    const float* l = logits + (size_t)t * E;
    float mx, sum;
    softmax_stats(l, E, sh, mx, sum);
    if (threadIdx.x == 0) {
        float g[32], s = 0.f, dot = 0.f;
        for (int k = 0; k < K; k++) { g[k] = expf(l[ids[t * K + k]] - mx) / sum; s += g[k]; dot += dw[t * K + k] * g[k]; }
        const float sc = fmaxf(s, kClamp);
        const float ds = s >= kClamp ? -dot / (sc * sc) : 0.f;
        float c = 0.f;
        for (int k = 0; k < K; k++) {
            sdg[k] = dw[t * K + k] / sc + ds;   // d p[ids[k]]
            c += g[k] * sdg[k];
        }
        sc_c = c;
    }
    __syncthreads();
    const float c = sc_c;
    for (int i = threadIdx.x; i < E; i += kT) {
        float dp = 0.f;
        for (int k = 0; k < K; k++) if (ids[t * K + k] == i) dp += sdg[k];
        const float p = expf(l[i] - mx) / sum;
        dl[(size_t)t * E + i] = p * (dp - c);
    }
}

__global__ void gather_rows_k(const float* src, const int* tok, float* dst, int D) {
    const float* s = src + (size_t)tok[blockIdx.x] * D;
    float* d = dst + (size_t)blockIdx.x * D;
    for (int i = threadIdx.x; i < D; i += kT) d[i] = s[i];
}

// out[t] += w[t,slot] * y[row]
__global__ void scatter_w_k(const float* y, const int* tok, const int* slot, const float* w, float* out, int D, int K) {
    const int r = blockIdx.x;
    const float wk = w[tok[r] * K + slot[r]];
    for (int i = threadIdx.x; i < D; i += kT) atomicAdd(out + (size_t)tok[r] * D + i, wk * y[(size_t)r * D + i]);
}

__global__ void scatter_add_k(const float* y, const int* tok, float* out, int D) {
    const int r = blockIdx.x;
    for (int i = threadIdx.x; i < D; i += kT) atomicAdd(out + (size_t)tok[r] * D + i, y[(size_t)r * D + i]);
}

// dw[t,slot] = dot(dh[row], hq[row]); dh[row] *= w[t,slot]
__global__ void rowdot_scale_k(float* dh, const float* hq, const int* tok, const int* slot, const float* w, float* dw,
                               int F, int K) {
    __shared__ float sh[kT];
    const int r = blockIdx.x;
    float* d = dh + (size_t)r * F;
    const float* h = hq + (size_t)r * F;
    float s = 0.f;
    for (int i = threadIdx.x; i < F; i += kT) s += d[i] * h[i];
    s = bsum(s, sh);
    const int o = tok[r] * K + slot[r];
    if (threadIdx.x == 0) dw[o] = s;
    const float wk = w[o];
    for (int i = threadIdx.x; i < F; i += kT) d[i] *= wk;
}

}  // namespace

bool moe_router_fwd(const float* logits, const int* ids, float* w, int T, int E, int K, std::string& err) {
    if (K < 1 || K > 32) { err = "moe_router: K out of range"; return false; }
    if (T) router_fwd_k<<<T, kT>>>(logits, ids, w, E, K);
    QE_TRAIN_CUDA(cudaGetLastError());
    return true;
}

bool moe_router_bwd(const float* logits, const int* ids, const float* dw, float* dlogits, int T, int E, int K,
                    std::string& err) {
    if (K < 1 || K > 32) { err = "moe_router: K out of range"; return false; }
    if (T) router_bwd_k<<<T, kT>>>(logits, ids, dw, dlogits, E, K);
    QE_TRAIN_CUDA(cudaGetLastError());
    return true;
}

namespace {
bool grow(DevBuf& b, size_t n, std::string& err) { return b.n >= n ? true : b.alloc(n, err, false); }
}

// Routes to the expert grouping (host), the row maps uploaded, scratch grown; a and b sized R*F (save) or nmax*F.
static bool plan_rows(const int* ids, int T, int D, int F, int K, bool save, MoeState& st, std::string& err) {
    if (D % 32 || F % 32) { err = "moe_experts: D and F must be multiples of 32"; return false; }
    st.T = T; st.K = K; st.D = D; st.F = F;
    std::vector<int> h((size_t)T * K);
    if (!h.empty()) QE_TRAIN_CUDA(cudaMemcpy(h.data(), ids, h.size() * sizeof(int), cudaMemcpyDeviceToHost));
    std::map<int, std::vector<int>> rows;
    for (size_t r = 0; r < h.size(); r++) {
        if (h[r] < 0) { err = "moe_experts: negative expert id"; return false; }
        rows[h[r]].push_back((int)r);
    }
    st.used.clear(); st.off.assign(1, 0); st.row_t.clear(); st.row_slot.clear();
    int nmax = 0;
    for (auto& kv : rows) {
        st.used.push_back(kv.first);
        for (int r : kv.second) { st.row_t.push_back(r / K); st.row_slot.push_back(r % K); }
        st.off.push_back((int)st.row_t.size());
        nmax = std::max(nmax, (int)kv.second.size());
    }
    if (!st.d_row_t.upload(st.row_t, err) || !st.d_row_slot.upload(st.row_slot, err)) return false;
    const size_t R = save ? (size_t)T * K : (size_t)nmax;
    if (!grow(st.a, R * F, err) || !grow(st.b, R * F, err) || !grow(st.xq, (size_t)T * D, err) ||
        !grow(st.sD1, (size_t)nmax * D, err) || !grow(st.sD2, (size_t)nmax * D, err) ||
        !grow(st.sF0, (size_t)nmax * F, err) || !grow(st.sF1, (size_t)nmax * F, err) ||
        !grow(st.sF2, (size_t)nmax * F, err) || !grow(st.sF3, (size_t)nmax * F, err))
        return false;
    return true;
}

// One expert's forward on its rows r0..r0+n-1: a, b written (where the caller says), hq into sF0, out += w * y.
static bool expert_fwd(Blas& blas, const float* g, const float* u, const float* d, const float* w, float* out,
                       float* a, float* b, int r0, int n, int D, int F, int K, MoeState& st, std::string& err) {
    gather_rows_k<<<n, kT>>>(st.xq.p, st.d_row_t.p + r0, st.sD1.p, D);
    if (!linear_fwd(blas, st.sD1.p, g, a, n, D, F, err) || !linear_fwd(blas, st.sD1.p, u, b, n, D, F, err)) return false;
    if (!swiglu_fwd(a, b, st.sF0.p, (size_t)n * F, err) || !q8_1_round(st.sF0.p, (size_t)n * F, err)) return false;
    if (!linear_fwd(blas, st.sF0.p, d, st.sD2.p, n, F, D, err)) return false;
    scatter_w_k<<<n, kT>>>(st.sD2.p, st.d_row_t.p + r0, st.d_row_slot.p + r0, w, out, D, K);
    QE_TRAIN_CUDA(cudaGetLastError());
    return true;
}

// One expert's backward from dout; hq must be in sF0 (the backward alone recomputes it from a, b first).
static bool expert_bwd(Blas& blas, const float* g, const float* u, const float* d, const float* w, const float* dout,
                       float* dx, float* dw, const float* a, const float* b, int r0, int n, int D, int F, int K,
                       MoeState& st, std::string& err) {
    gather_rows_k<<<n, kT>>>(dout, st.d_row_t.p + r0, st.sD1.p, D);
    if (!linear_bwd(blas, st.sD1.p, d, st.sF1.p, n, F, D, err)) return false;   // dh_raw = dO Down
    rowdot_scale_k<<<n, kT>>>(st.sF1.p, st.sF0.p, st.d_row_t.p + r0, st.d_row_slot.p + r0, w, dw, F, K);
    QE_TRAIN_CUDA(cudaGetLastError());
    if (!swiglu_bwd(a, b, st.sF1.p, st.sF2.p, st.sF3.p, (size_t)n * F, err)) return false;
    if (!linear_bwd(blas, st.sF2.p, g, st.sD2.p, n, D, F, err) ||
        !linear_bwd(blas, st.sF3.p, u, st.sD2.p, n, D, F, err, true))
        return false;
    scatter_add_k<<<n, kT>>>(st.sD2.p, st.d_row_t.p + r0, dx, D);
    QE_TRAIN_CUDA(cudaGetLastError());
    return true;
}

static bool prepare_x(const float* x, float* out, MoeState& st, std::string& err) {
    QE_TRAIN_CUDA(cudaMemcpyAsync(st.xq.p, x, (size_t)st.T * st.D * sizeof(float), cudaMemcpyDeviceToDevice));
    if (!q8_1_round(st.xq.p, (size_t)st.T * st.D, err)) return false;
    QE_TRAIN_CUDA(cudaMemsetAsync(out, 0, (size_t)st.T * st.D * sizeof(float)));
    return true;
}

bool moe_experts_fwd(Blas& blas, ExpertWeights& W, const float* x, const int* ids, const float* w, float* out, int T,
                     int D, int F, int K, MoeState& st, std::string& err) {
    if (!plan_rows(ids, T, D, F, K, true, st, err) || !prepare_x(x, out, st, err)) return false;
    for (size_t i = 0; i < st.used.size(); i++) {
        const int r0 = st.off[i], n = st.off[i + 1] - r0;
        const float *g, *u, *d;
        if (!W.get(st.used[i], &g, &u, &d, err)) return false;
        if (!expert_fwd(blas, g, u, d, w, out, st.a.p + (size_t)r0 * F, st.b.p + (size_t)r0 * F, r0, n, D, F, K, st, err))
            return false;
    }
    return true;
}

bool moe_experts_fwdbwd(Blas& blas, ExpertWeights& W, const float* x, const int* ids, const float* w,
                        const float* dout, float* out, float* dx, float* dw, int T, int D, int F, int K, MoeState& st,
                        std::string& err) {
    if (!plan_rows(ids, T, D, F, K, false, st, err) || !prepare_x(x, out, st, err)) return false;
    QE_TRAIN_CUDA(cudaMemsetAsync(dx, 0, (size_t)T * D * sizeof(float)));
    for (size_t i = 0; i < st.used.size(); i++) {
        const int r0 = st.off[i], n = st.off[i + 1] - r0;
        const float *g, *u, *d;
        if (!W.get(st.used[i], &g, &u, &d, err)) return false;
        // a, b in the scratch; hq stays in sF0 from the forward half for the backward half
        if (!expert_fwd(blas, g, u, d, w, out, st.a.p, st.b.p, r0, n, D, F, K, st, err) ||
            !expert_bwd(blas, g, u, d, w, dout, dx, dw, st.a.p, st.b.p, r0, n, D, F, K, st, err))
            return false;
    }
    return true;
}

bool moe_experts_bwd(Blas& blas, ExpertWeights& W, MoeState& st, const float* w, const float* dout, float* dx,
                     float* dw, std::string& err) {
    const int D = st.D, F = st.F, K = st.K;
    QE_TRAIN_CUDA(cudaMemsetAsync(dx, 0, (size_t)st.T * D * sizeof(float)));
    for (size_t i = 0; i < st.used.size(); i++) {
        const int r0 = st.off[i], n = st.off[i + 1] - r0;
        const float *g, *u, *d;
        if (!W.get(st.used[i], &g, &u, &d, err)) return false;
        const float* a = st.a.p + (size_t)r0 * F;
        const float* b = st.b.p + (size_t)r0 * F;
        // hq recomputed (sF0) from the saved a, b
        if (!swiglu_fwd(a, b, st.sF0.p, (size_t)n * F, err) || !q8_1_round(st.sF0.p, (size_t)n * F, err)) return false;
        if (!expert_bwd(blas, g, u, d, w, dout, dx, dw, a, b, r0, n, D, F, K, st, err)) return false;
    }
    return true;
}

}  // namespace qe::train
