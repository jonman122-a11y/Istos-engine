// M7 gated-delta-rule mixer core. See ops_gdn.hpp. Thread layout of the scans: one block per value head, one thread per
// value column v; the head's state column S[:, v] (128 floats) lives in registers. Every reduction has a fixed order.
#include <algorithm>

#include "train/ops_gdn.hpp"

namespace qe::train {
namespace {

constexpr int NH = kGdnHeads, NKH = kGdnKeyHeads, D = kGdnDim, QKV = kGdnQkv, CHUNK = kGdnChunk;
constexpr int QOFF = 0, KOFF = 2048, VOFF = 4096;
constexpr size_t S16 = (size_t)D * D;            // one head's state
constexpr size_t SALL = (size_t)NH * S16;        // all heads
constexpr float kEps = 1e-6f;

__device__ inline float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ inline float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// ---- gates ----
__global__ void gates_fwd_k(const float* b, const float* al, const float* dtb, const float* a, float* beta, float* decay,
                            size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= n) return;
    int h = (int)(i % NH);
    float x = al[i] + dtb[h];
    float sp = x > 20.0f ? x : log1pf(expf(x));
    beta[i] = sigm(b[i]);
    decay[i] = expf(sp * a[h]);
}

__global__ void gates_bwd_k(const float* b, const float* al, const float* dtb, const float* a, const float* dbeta,
                            const float* ddecay, float* db, float* dal, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= n) return;
    int h = (int)(i % NH);
    float x = al[i] + dtb[h];
    float sp = x > 20.0f ? x : log1pf(expf(x));
    float dec = expf(sp * a[h]);
    float be = sigm(b[i]);
    db[i] = dbeta[i] * be * (1.0f - be);
    dal[i] = ddecay[i] * dec * a[h] * (x > 20.0f ? 1.0f : sigm(x));
}

// ---- forward prologue ----
__device__ inline float conv_pre(const float* raw, const float* w, int t, int c) {
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int tt = t - 3 + j;
        if (tt >= 0) s += w[c * 4 + j] * raw[(size_t)tt * QKV + c];
    }
    return s;
}

__global__ void conv_fwd_k(const float* raw, const float* w, float* cv, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= n) return;
    int t = (int)(i / QKV), c = (int)(i % QKV);
    float p = conv_pre(raw, w, t, c);
    cv[i] = p * sigm(p);
}

// L2-normalise q and k: one warp per (t, {q,k}, key head).
__global__ void qk_norm_k(const float* cv, float* qn, float* kn, float* rq, float* rk, int T) {
    size_t wid = (blockIdx.x * (size_t)blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (wid >= (size_t)T * 32) return;
    int t = (int)(wid / 32), rem = (int)(wid % 32);
    int isk = rem / 16, kh = rem % 16;
    const float4 x = *reinterpret_cast<const float4*>(cv + (size_t)t * QKV + (isk ? KOFF : QOFF) + kh * D + lane * 4);
    float s = warp_sum(x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w);
    float r = rsqrtf(s + kEps);
    float4 y = make_float4(x.x * r, x.y * r, x.z * r, x.w * r);
    size_t o = ((size_t)t * NKH + kh) * D + lane * 4;
    *reinterpret_cast<float4*>((isk ? kn : qn) + o) = y;
    if (lane == 0) (isk ? rk : rq)[(size_t)t * NKH + kh] = r;
}

// ---- the scans ----
// FWD: positions [0, T): writes checkpoints (state before position i, i % CHUNK == 0), e = v - S'^T k and the pre-norm
// core c. !FWD (chunk recompute): positions [lo, hi) from state_in; dumps the state before each position.
template <bool FWD>
__global__ void __launch_bounds__(128, 1)
scan_k(int lo, int hi, const float* qn, const float* kn, const float* cv, const float* beta, const float* decay,
       const float* state_in, float* ckpt, float* dump, float* c_out, float* e_buf) {
    __shared__ float kvb[2][D], qvb[2][D];
    const int h = blockIdx.x, v = threadIdx.x, kh = h % NKH;
    float s[D];
#pragma unroll
    for (int k = 0; k < D; ++k) s[k] = state_in ? state_in[(size_t)h * S16 + (size_t)k * D + v] : 0.f;
    const float isq = rsqrtf((float)D);
    for (int i = lo; i < hi; ++i) {
        const int buf = (i - lo) & 1;
        if (FWD) {
            if (i % CHUNK == 0) {
                float* cp = ckpt + (size_t)(i / CHUNK) * SALL + (size_t)h * S16 + v;
#pragma unroll
                for (int k = 0; k < D; ++k) cp[(size_t)k * D] = s[k];
            }
        } else {
            float* dp = dump + (size_t)(i - lo) * SALL + (size_t)h * S16 + v;
#pragma unroll
            for (int k = 0; k < D; ++k) dp[(size_t)k * D] = s[k];
        }
        kvb[buf][v] = kn[((size_t)i * NKH + kh) * D + v];
        qvb[buf][v] = qn[((size_t)i * NKH + kh) * D + v];
        __syncthreads();
        const float d = decay[(size_t)i * NH + h], b = beta[(size_t)i * NH + h];
        const float* kv = kvb[buf];
        const float* qv = qvb[buf];
        float e;
        if (FWD) {
            float u0 = 0.f, u1 = 0.f, u2 = 0.f, u3 = 0.f;
#pragma unroll
            for (int k = 0; k < D; k += 4) {
                u0 += s[k] * kv[k]; u1 += s[k + 1] * kv[k + 1]; u2 += s[k + 2] * kv[k + 2]; u3 += s[k + 3] * kv[k + 3];
            }
            const float u = ((u0 + u1) + (u2 + u3)) * d;
            e = cv[(size_t)i * QKV + VOFF + h * D + v] - u;
            e_buf[((size_t)i * NH + h) * D + v] = e;
        } else {
            e = e_buf[((size_t)i * NH + h) * D + v];
        }
        const float delta = e * b;
        float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
#pragma unroll
        for (int k = 0; k < D; k += 4) {
            s[k] = s[k] * d + kv[k] * delta; s[k + 1] = s[k + 1] * d + kv[k + 1] * delta;
            s[k + 2] = s[k + 2] * d + kv[k + 2] * delta; s[k + 3] = s[k + 3] * d + kv[k + 3] * delta;
            if (FWD) {
                c0 += s[k] * qv[k]; c1 += s[k + 1] * qv[k + 1]; c2 += s[k + 2] * qv[k + 2]; c3 += s[k + 3] * qv[k + 3];
            }
        }
        if (FWD) c_out[((size_t)i * NH + h) * D + v] = ((c0 + c1) + (c2 + c3)) * isq;
    }
}

// out = c * rsqrt(mean(c^2)+eps) * gnorm * sigmoid(z): one warp per (t, h).
__global__ void core_out_k(const float* c, const float* z, const float* gn, float* out, size_t rows) {
    size_t wid = (blockIdx.x * (size_t)blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (wid >= rows) return;
    const size_t o = wid * D + lane * 4;
    float4 cc = *reinterpret_cast<const float4*>(c + o), zz = *reinterpret_cast<const float4*>(z + o);
    float4 gg = *reinterpret_cast<const float4*>(gn + lane * 4);
    float r = rsqrtf(warp_sum(cc.x * cc.x + cc.y * cc.y + cc.z * cc.z + cc.w * cc.w) / D + kEps);
    float4 y = make_float4(cc.x * r * gg.x * sigm(zz.x), cc.y * r * gg.y * sigm(zz.y), cc.z * r * gg.z * sigm(zz.z),
                           cc.w * r * gg.w * sigm(zz.w));
    *reinterpret_cast<float4*>(out + o) = y;
}

// ---- backward ----
// Per (t, h): d z and d c (through the output norm and gate).
__global__ void core_out_bwd_k(const float* c, const float* z, const float* gn, const float* dout, float* dc, float* dz,
                               size_t rows) {
    size_t wid = (blockIdx.x * (size_t)blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (wid >= rows) return;
    const size_t o = wid * D + lane * 4;
    float cc[4], zz[4], gg[4], dd[4];
    for (int j = 0; j < 4; ++j) { cc[j] = c[o + j]; zz[j] = z[o + j]; gg[j] = gn[lane * 4 + j]; dd[j] = dout[o + j]; }
    float ss = 0.f;
    for (int j = 0; j < 4; ++j) ss += cc[j] * cc[j];
    const float r = rsqrtf(warp_sum(ss) / D + kEps);
    float dyg[4], dzv[4], p = 0.f;
    for (int j = 0; j < 4; ++j) {
        float sg = sigm(zz[j]);
        dyg[j] = dd[j] * gg[j] * sg;
        dzv[j] = dd[j] * (cc[j] * r) * gg[j] * sg * (1.0f - sg);
        p += dyg[j] * cc[j];
    }
    const float k = r * r * r * warp_sum(p) / D;
    float dcv[4];
    for (int j = 0; j < 4; ++j) dcv[j] = r * dyg[j] - cc[j] * k;
    for (int j = 0; j < 4; ++j) { dc[o + j] = dcv[j]; dz[o + j] = dzv[j]; }
}

// Reduce 16 per-thread partials (one per output j) over the block's 128 threads. Output j lands in the lane with
// (tid & 7) == 0 of thread group j = tid >> 3. red: [16][129].
__device__ inline float reduce16(const float (&p)[16], float* red, int tid) {
#pragma unroll
    for (int j = 0; j < 16; ++j) red[j * 129 + tid] = p[j];
    __syncthreads();
    const int j = tid >> 3, sub = tid & 7;
    float a = 0.f;
#pragma unroll
    for (int m = 0; m < 16; ++m) a += red[j * 129 + sub + 8 * m];
    a += __shfl_xor_sync(0xffffffffu, a, 4);
    a += __shfl_xor_sync(0xffffffffu, a, 2);
    a += __shfl_xor_sync(0xffffffffu, a, 1);
    return a;
}

// Reverse scan over positions [lo, hi) (descending). dump holds the state before each position (chunk-relative).
// dSbuf carries the state gradient across chunks (read at start, written at end).
__global__ void __launch_bounds__(128, 1)
rscan_k(int lo, int hi, const float* qn, const float* kn, const float* beta, const float* decay, const float* e_buf,
        const float* dc, const float* dump, float* dSbuf, float* dq_out, float* dk_out, float* dcv, float* dbeta,
        float* ddecay) {
    __shared__ float kvb[2][D], qvb[2][D];
    __shared__ float red[2][2][16 * 129];
    __shared__ float sm_dq[D], sm_dk[D];
    __shared__ float sc[2][4];
    const int h = blockIdx.x, v = threadIdx.x, kh = h % NKH, lane = v & 31, wp = v >> 5;
    const int j0 = v >> 3;
    const bool lead = (v & 7) == 0;
    const float isq = rsqrtf((float)D);
    float dS[D];
#pragma unroll
    for (int k = 0; k < D; ++k) dS[k] = dSbuf[(size_t)h * S16 + (size_t)k * D + v];
    int par = 0;
    for (int i = hi - 1; i >= lo; --i) {
        const int buf = (hi - 1 - i) & 1;
        kvb[buf][v] = kn[((size_t)i * NKH + kh) * D + v];
        qvb[buf][v] = qn[((size_t)i * NKH + kh) * D + v] * isq;
        __syncthreads();
        const float* kv = kvb[buf];
        const float* qs = qvb[buf];
        const float d = decay[(size_t)i * NH + h], b = beta[(size_t)i * NH + h];
        const float e = e_buf[((size_t)i * NH + h) * D + v];
        const float dcc = dc[((size_t)i * NH + h) * D + v];
        const float delta = e * b;
        const float* Sp = dump + (size_t)(i - lo) * SALL + (size_t)h * S16 + v;
        float ddl = 0.f;
#pragma unroll
        for (int kb = 0; kb < 8; ++kb) {
            float pq[16], pk[16];
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int k = kb * 16 + j;
                const float si = Sp[(size_t)k * D] * d + kv[k] * delta;
                const float dsi = dS[k] + qs[k] * dcc;
                dS[k] = dsi;
                ddl += dsi * kv[k];
                pq[j] = si * dcc;
                pk[j] = dsi * delta;
            }
            float rq_ = reduce16(pq, red[par][0], v);
            float rk_ = reduce16(pk, red[par][1], v);
            par ^= 1;
            if (lead) { sm_dq[kb * 16 + j0] = rq_; sm_dk[kb * 16 + j0] = rk_; }
        }
        const float du = -ddl * b;
        dcv[(size_t)i * QKV + VOFF + h * D + v] = ddl * b;
        float dd = 0.f;
#pragma unroll
        for (int kb = 0; kb < 8; ++kb) {
            float pk[16];
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int k = kb * 16 + j;
                const float sprev = Sp[(size_t)k * D];
                const float dsp = dS[k] + kv[k] * du;
                pk[j] = sprev * d * du;
                dd += dsp * sprev;
                dS[k] = d * dsp;
            }
            float rk_ = reduce16(pk, red[par][1], v);
            par ^= 1;
            if (lead) sm_dk[kb * 16 + j0] += rk_;
        }
        float a = warp_sum(ddl * e), g = warp_sum(dd);
        if (lane == 0) { sc[0][wp] = a; sc[1][wp] = g; }
        __syncthreads();
        dq_out[((size_t)i * NH + h) * D + v] = sm_dq[v] * isq;
        dk_out[((size_t)i * NH + h) * D + v] = sm_dk[v];
        if (v == 0) {
            dbeta[(size_t)i * NH + h] = (sc[0][0] + sc[0][1]) + (sc[0][2] + sc[0][3]);
            ddecay[(size_t)i * NH + h] = (sc[1][0] + sc[1][1]) + (sc[1][2] + sc[1][3]);
        }
    }
#pragma unroll
    for (int k = 0; k < D; ++k) dSbuf[(size_t)h * S16 + (size_t)k * D + v] = dS[k];
}

// Normalisation backward of q and k, summing the three value heads that share a key head; writes dcv q/k sections.
__global__ void qk_norm_bwd_k(const float* dq, const float* dk, const float* qn, const float* kn, const float* rq,
                              const float* rk, float* dcv, int T) {
    size_t wid = (blockIdx.x * (size_t)blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (wid >= (size_t)T * 32) return;
    int t = (int)(wid / 32), rem = (int)(wid % 32);
    int isk = rem / 16, kh = rem % 16;
    const float* g = isk ? dk : dq;
    float a[4] = {0, 0, 0, 0};
    for (int r = 0; r < 3; ++r) {
        float4 x = *reinterpret_cast<const float4*>(g + ((size_t)t * NH + kh + 16 * r) * D + lane * 4);
        a[0] += x.x; a[1] += x.y; a[2] += x.z; a[3] += x.w;
    }
    const size_t o = ((size_t)t * NKH + kh) * D + lane * 4;
    float4 nn = *reinterpret_cast<const float4*>((isk ? kn : qn) + o);
    float n[4] = {nn.x, nn.y, nn.z, nn.w};
    float p = 0.f;
    for (int j = 0; j < 4; ++j) p += a[j] * n[j];
    p = warp_sum(p);
    const float r = (isk ? rk : rq)[(size_t)t * NKH + kh];
    float4 y = make_float4(r * (a[0] - n[0] * p), r * (a[1] - n[1] * p), r * (a[2] - n[2] * p), r * (a[3] - n[3] * p));
    *reinterpret_cast<float4*>(dcv + (size_t)t * QKV + (isk ? KOFF : QOFF) + kh * D + lane * 4) = y;
}

// dcv *= silu'(pre) (in place), pre recomputed from raw.
__global__ void conv_act_bwd_k(const float* raw, const float* w, float* dcv, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= n) return;
    int t = (int)(i / QKV), c = (int)(i % QKV);
    float p = conv_pre(raw, w, t, c), s = sigm(p);
    dcv[i] *= s * (1.0f + p * (1.0f - s));
}

__global__ void conv_bwd_k(const float* dpre, const float* w, float* draw, int T, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= n) return;
    int t = (int)(i / QKV), c = (int)(i % QKV);
    float a = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int tt = t + 3 - j;
        if (tt < T) a += w[c * 4 + j] * dpre[(size_t)tt * QKV + c];
    }
    draw[i] = a;
}

inline unsigned blocks(size_t n, int th) { return (unsigned)((n + th - 1) / th); }

}  // namespace

size_t gdn_ws_bytes(int T) {
    size_t t = (size_t)T, nch = (t + CHUNK - 1) / CHUNK;
    size_t f = t * QKV * 2 + t * NKH * D * 2 + t * NKH * 2 + t * NH * D * 5 + nch * SALL + (size_t)CHUNK * SALL + SALL;
    return f * sizeof(float);
}

bool GdnWs::alloc(int Tn, std::string& err) {
    if (Tn <= T && dS.p) return true;
    size_t t = (size_t)Tn, nch = (t + CHUNK - 1) / CHUNK;
    if (!cv.alloc(t * QKV, err, false) || !qn.alloc(t * NKH * D, err, false) || !kn.alloc(t * NKH * D, err, false) ||
        !rq.alloc(t * NKH, err, false) || !rk.alloc(t * NKH, err, false) || !c.alloc(t * NH * D, err, false) ||
        !e.alloc(t * NH * D, err, false) || !ckpt.alloc(nch * SALL, err, false) ||
        !dump.alloc((size_t)CHUNK * SALL, err, false) || !dS.alloc(SALL, err, false) ||
        !dc.alloc(t * NH * D, err, false) || !dq.alloc(t * NH * D, err, false) || !dk.alloc(t * NH * D, err, false) ||
        !dcv.alloc(t * QKV, err, false))
        return false;
    T = Tn;
    return true;
}

bool gdn_gates_fwd(const float* b_lin, const float* alpha, const float* dt_bias, const float* a, float* beta,
                   float* decay, int T, std::string& err) {
    size_t n = (size_t)T * NH;
    if (!n) return true;
    gates_fwd_k<<<blocks(n, 256), 256>>>(b_lin, alpha, dt_bias, a, beta, decay, n);
    QE_TRAIN_CUDA(cudaGetLastError());
    return true;
}

bool gdn_gates_bwd(const float* b_lin, const float* alpha, const float* dt_bias, const float* a, const float* dbeta,
                   const float* ddecay, float* db_lin, float* dalpha, int T, std::string& err) {
    size_t n = (size_t)T * NH;
    if (!n) return true;
    gates_bwd_k<<<blocks(n, 256), 256>>>(b_lin, alpha, dt_bias, a, dbeta, ddecay, db_lin, dalpha, n);
    QE_TRAIN_CUDA(cudaGetLastError());
    return true;
}

bool gdn_core_fwd(GdnWs& ws, const float* raw, const float* z, const float* beta, const float* decay,
                  const float* conv_w, const float* gnorm, float* out, int T, std::string& err) {
    if (T <= 0) return true;
    if (!ws.alloc(T, err)) return false;
    const size_t n = (size_t)T * QKV, rows = (size_t)T * NH;
    conv_fwd_k<<<blocks(n, 256), 256>>>(raw, conv_w, ws.cv.p, n);
    qk_norm_k<<<blocks((size_t)T * 32 * 32, 256), 256>>>(ws.cv.p, ws.qn.p, ws.kn.p, ws.rq.p, ws.rk.p, T);
    scan_k<true><<<NH, 128>>>(0, T, ws.qn.p, ws.kn.p, ws.cv.p, beta, decay, nullptr, ws.ckpt.p, nullptr, ws.c.p, ws.e.p);
    core_out_k<<<blocks(rows * 32, 256), 256>>>(ws.c.p, z, gnorm, out, rows);
    QE_TRAIN_CUDA(cudaGetLastError());
    return true;
}

bool gdn_core_bwd(GdnWs& ws, const float* raw, const float* z, const float* beta, const float* decay,
                  const float* conv_w, const float* gnorm, const float* dout, float* draw, float* dz, float* dbeta,
                  float* ddecay, int T, std::string& err) {
    if (T <= 0) return true;
    if (ws.T < T) { err = "gdn_core_bwd: workspace smaller than T (run gdn_core_fwd first)"; return false; }
    const size_t n = (size_t)T * QKV, rows = (size_t)T * NH;
    QE_TRAIN_CUDA(cudaMemset(ws.dS.p, 0, SALL * sizeof(float)));
    core_out_bwd_k<<<blocks(rows * 32, 256), 256>>>(ws.c.p, z, gnorm, dout, ws.dc.p, dz, rows);
    const int nch = (T + CHUNK - 1) / CHUNK;
    for (int c = nch - 1; c >= 0; --c) {
        const int lo = c * CHUNK, hi = std::min(T, lo + CHUNK);
        scan_k<false><<<NH, 128>>>(lo, hi, ws.qn.p, ws.kn.p, ws.cv.p, beta, decay, ws.ckpt.p + (size_t)c * SALL, nullptr,
                                   ws.dump.p, nullptr, ws.e.p);
        rscan_k<<<NH, 128>>>(lo, hi, ws.qn.p, ws.kn.p, beta, decay, ws.e.p, ws.dc.p, ws.dump.p, ws.dS.p, ws.dq.p,
                             ws.dk.p, ws.dcv.p, dbeta, ddecay);
    }
    qk_norm_bwd_k<<<blocks((size_t)T * 32 * 32, 256), 256>>>(ws.dq.p, ws.dk.p, ws.qn.p, ws.kn.p, ws.rq.p, ws.rk.p,
                                                             ws.dcv.p, T);
    conv_act_bwd_k<<<blocks(n, 256), 256>>>(raw, conv_w, ws.dcv.p, n);
    conv_bwd_k<<<blocks(n, 256), 256>>>(ws.dcv.p, conv_w, draw, T, n);
    QE_TRAIN_CUDA(cudaGetLastError());
    return true;
}

}  // namespace qe::train
