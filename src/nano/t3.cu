// Nano's T3 on the GPU (see t3.hpp).
#include "nano/t3.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <unordered_set>

#include <cublas_v2.h>

#include "nano/qnano.hpp"

namespace qe::nano {
namespace {

constexpr int kHeadDim = 64;
constexpr int kCacheCap = 2048;   // positions: the 376 voice prefix + text + up to 1,000 speech tokens fit

bool ck(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string("nano t3: ") + what + ": " + cudaGetErrorString(e);
    return false;
}
bool ckb(cublasStatus_t s, const char* what, std::string& err) {
    if (s == CUBLAS_STATUS_SUCCESS) return true;
    err = std::string("nano t3: ") + what + ": cuBLAS status " + std::to_string((int) s);
    return false;
}

// out[t] = (ids ? table[ids[t]] : table[t]) + wpe[pos0 + t], n columns
__global__ void embed_rows(float* out, const float* table, const int32_t* ids, const float* wpe, int pos0, int n) {
    const int t = blockIdx.x;
    const float* src = table + (size_t) (ids ? ids[t] : t) * n;
    const float* pe = wpe + (size_t) (pos0 + t) * n;
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[(size_t) t * n + i] = src[i] + pe[i];
}

__device__ float block_sum(float v, float* sh) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    if (l == 0) sh[w] = v;
    __syncthreads();
    const int nw = (blockDim.x + 31) >> 5;
    v = threadIdx.x < nw ? sh[threadIdx.x] : 0.0f;
    if (w == 0)
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (threadIdx.x == 0) sh[0] = v;
    __syncthreads();
    const float r = sh[0];
    __syncthreads();
    return r;
}
__device__ float block_max(float v, float* sh) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    if (l == 0) sh[w] = v;
    __syncthreads();
    const int nw = (blockDim.x + 31) >> 5;
    v = threadIdx.x < nw ? sh[threadIdx.x] : -INFINITY;
    if (w == 0)
        for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    if (threadIdx.x == 0) sh[0] = v;
    __syncthreads();
    const float r = sh[0];
    __syncthreads();
    return r;
}

// y[row] = LayerNorm(x[row]) * w + b (two passes: mean, then variance)
__global__ void layer_norm(float* y, const float* x, const float* w, const float* b, int n, float eps) {
    __shared__ float sh[32];
    const float* xr = x + (size_t) blockIdx.x * n;
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += xr[i];
    const float mean = block_sum(s, sh) / (float) n;
    float v = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { const float d = xr[i] - mean; v += d * d; }
    const float rstd = rsqrtf(block_sum(v, sh) / (float) n + eps);
    float* yr = y + (size_t) blockIdx.x * n;
    for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = (xr[i] - mean) * rstd * w[i] + b[i];
}

__global__ void add_bias(float* y, const float* b, int n, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) y[i] += b[i % n];
}
__global__ void gelu_new_bias(float* y, const float* b, int n, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const float x = y[i] + b[i % n];
    y[i] = 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}
// x += y + b (the residual write after a projection)
__global__ void residual_bias(float* x, const float* y, const float* b, int n, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) x[i] += y[i] + b[i % n];
}
// the window's keys and values into the cache rows pos0..pos0+T-1 (qkv rows: q | k | v, each n wide)
__global__ void store_kv(float* kc, float* vc, const float* qkv, int pos0, int n) {
    const int t = blockIdx.x;
    const float* r = qkv + (size_t) t * 3 * n;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        kc[(size_t) (pos0 + t) * n + i] = r[n + i];
        vc[(size_t) (pos0 + t) * n + i] = r[2 * n + i];
    }
}
// causal attention: query t (position pos0 + t), head blockIdx.y, over cache positions 0..pos0 + t
__global__ void attention(float* out, const float* qkv, const float* kc, const float* vc, int pos0, int n, float scale) {
    extern __shared__ float sc[];
    __shared__ float q[kHeadDim];
    __shared__ float red[32];
    __shared__ float part[2][kHeadDim];
    const int t = blockIdx.x, h = blockIdx.y, nk = pos0 + t + 1;
    const float* qr = qkv + (size_t) t * 3 * n + h * kHeadDim;
    if (threadIdx.x < kHeadDim) q[threadIdx.x] = qr[threadIdx.x];
    __syncthreads();
    float mx = -INFINITY;
    for (int j = threadIdx.x; j < nk; j += blockDim.x) {
        const float* kr = kc + (size_t) j * n + h * kHeadDim;
        float d = 0.0f;
        for (int i = 0; i < kHeadDim; ++i) d += q[i] * kr[i];
        d *= scale;
        sc[j] = d;
        mx = fmaxf(mx, d);
    }
    mx = block_max(mx, red);
    float sum = 0.0f;
    for (int j = threadIdx.x; j < nk; j += blockDim.x) { const float e = __expf(sc[j] - mx); sc[j] = e; sum += e; }
    sum = block_sum(sum, red);
    // 128 threads: d = tid % 64, half = tid / 64 takes every other key
    const int d = threadIdx.x & (kHeadDim - 1), half = threadIdx.x >> 6;
    float acc = 0.0f;
    for (int j = half; j < nk; j += 2) acc += sc[j] * vc[(size_t) j * n + h * kHeadDim + d];
    part[half][d] = acc;
    __syncthreads();
    if (threadIdx.x < kHeadDim) out[(size_t) t * n + h * kHeadDim + d] = (part[0][d] + part[1][d]) / sum;
}

}  // namespace

struct T3::Impl {
    cudaStream_t cs = nullptr;
    cublasHandle_t blas = nullptr;
    std::vector<void*> allocs;
    struct Layer { float *ln1_w, *ln1_b, *attn_w, *attn_b, *proj_w, *proj_b, *ln2_w, *ln2_b, *fc_w, *fc_b, *fcp_w, *fcp_b; float *kc, *vc; };
    std::vector<Layer> layers;
    float *wpe = nullptr, *lnf_w = nullptr, *lnf_b = nullptr, *speech_emb = nullptr, *text_emb = nullptr, *head_w = nullptr,
          *head_b = nullptr, *prefix = nullptr;
    float *x = nullptr, *h = nullptr, *qkv = nullptr, *att = nullptr, *mlp = nullptr, *logits = nullptr;
    int32_t* ids = nullptr;
    size_t bytes = 0;
    ~Impl() {
        for (void* a : allocs) cudaFree(a);
        if (blas) cublasDestroy(blas);
    }
    float* dev(size_t n, std::string& err) {
        void* p = nullptr;
        if (!ck(cudaMalloc(&p, n * 4), "cudaMalloc", err)) return nullptr;
        allocs.push_back(p);
        bytes += n * 4;
        return (float*) p;
    }
    float* upload(const QFile& f, const std::string& name, std::initializer_list<int64_t> shape, std::string& err) {
        const QTensor* t = f.find(name);
        if (t == nullptr) { err = "nano t3: missing tensor " + name; return nullptr; }
        if (t->shape != std::vector<int64_t>(shape)) { err = "nano t3: tensor " + name + " has an unexpected shape"; return nullptr; }
        float* d = dev(t->data.size(), err);
        if (d && !ck(cudaMemcpy(d, t->data.data(), t->data.size() * 4, cudaMemcpyHostToDevice), "upload", err)) return nullptr;
        return d;
    }
    // Y[T, out] = X[T, in] W[in, out] (row-major), fp32
    bool gemm(const float* X, const float* W, float* Y, int T, int in, int out, std::string& err) {
        const float one = 1.0f, zero = 0.0f;
        return ckb(cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, out, T, in, &one, W, out, X, in, &zero, Y, out), "sgemm", err);
    }
};

std::unique_ptr<T3> T3::load(const std::string& path, cudaStream_t stream, std::string& err) {
    QFile f;
    if (!read_qnano(path, f, err)) return nullptr;
    std::unique_ptr<T3> t(new T3());
    t->p_ = std::make_unique<Impl>();
    Impl& m = *t->p_;
    T3Config& c = t->cfg_;
    c.n_layer = (int) f.meta_int("n_layer", 12);
    c.n_embd = (int) f.meta_int("n_embd", 768);
    c.n_head = (int) f.meta_int("n_head", 12);
    c.n_positions = (int) f.meta_int("n_positions", 8196);
    c.speech_vocab = (int) f.meta_int("speech_vocab", 6563);
    c.text_vocab = (int) f.meta_int("text_vocab", 50276);
    c.start_speech = (int) f.meta_int("start_speech", 6561);
    c.stop_speech = (int) f.meta_int("stop_speech", 6562);
    c.prefix_len = (int) f.meta_int("prefix_len", 376);
    c.ln_eps = (float) f.meta_double("ln_eps", 1e-5);
    if (c.n_embd != c.n_head * kHeadDim || c.n_embd % 4 != 0 || c.prefix_len >= kCacheCap) {
        err = "nano t3: unsupported shapes (head size must be 64, the prefix shorter than the cache)";
        return nullptr;
    }
    m.cs = stream;
    if (!ckb(cublasCreate(&m.blas), "cublasCreate", err) || !ckb(cublasSetStream(m.blas, stream), "cublasSetStream", err) ||
        !ckb(cublasSetMathMode(m.blas, CUBLAS_DEFAULT_MATH), "math mode", err))
        return nullptr;
    const int64_t E = c.n_embd;
    if (!(m.wpe = m.upload(f, "tfmr.wpe.weight", {c.n_positions, E}, err))) return nullptr;
    for (int l = 0; l < c.n_layer; ++l) {
        const std::string p = "tfmr.h." + std::to_string(l) + ".";
        Impl::Layer L{};
        if (!(L.ln1_w = m.upload(f, p + "ln_1.weight", {E}, err)) || !(L.ln1_b = m.upload(f, p + "ln_1.bias", {E}, err)) ||
            !(L.attn_w = m.upload(f, p + "attn.c_attn.weight", {E, 3 * E}, err)) || !(L.attn_b = m.upload(f, p + "attn.c_attn.bias", {3 * E}, err)) ||
            !(L.proj_w = m.upload(f, p + "attn.c_proj.weight", {E, E}, err)) || !(L.proj_b = m.upload(f, p + "attn.c_proj.bias", {E}, err)) ||
            !(L.ln2_w = m.upload(f, p + "ln_2.weight", {E}, err)) || !(L.ln2_b = m.upload(f, p + "ln_2.bias", {E}, err)) ||
            !(L.fc_w = m.upload(f, p + "mlp.c_fc.weight", {E, 4 * E}, err)) || !(L.fc_b = m.upload(f, p + "mlp.c_fc.bias", {4 * E}, err)) ||
            !(L.fcp_w = m.upload(f, p + "mlp.c_proj.weight", {4 * E, E}, err)) || !(L.fcp_b = m.upload(f, p + "mlp.c_proj.bias", {E}, err)) ||
            !(L.kc = m.dev((size_t) kCacheCap * E, err)) || !(L.vc = m.dev((size_t) kCacheCap * E, err)))
            return nullptr;
        m.layers.push_back(L);
    }
    if (!(m.lnf_w = m.upload(f, "tfmr.ln_f.weight", {E}, err)) || !(m.lnf_b = m.upload(f, "tfmr.ln_f.bias", {E}, err)) ||
        !(m.speech_emb = m.upload(f, "speech_emb.weight", {c.speech_vocab, E}, err)) ||
        !(m.text_emb = m.upload(f, "text_emb.weight", {c.text_vocab, E}, err)) ||
        !(m.head_w = m.upload(f, "speech_head.weight", {c.speech_vocab, E}, err)) ||
        !(m.head_b = m.upload(f, "speech_head.bias", {c.speech_vocab}, err)) ||
        !(m.prefix = m.upload(f, "voice.prefix", {c.prefix_len, E}, err)))
        return nullptr;
    const size_t rows = kCacheCap;
    if (!(m.x = m.dev(rows * E, err)) || !(m.h = m.dev(rows * E, err)) || !(m.qkv = m.dev(rows * 3 * E, err)) ||
        !(m.att = m.dev(rows * E, err)) || !(m.mlp = m.dev(rows * 4 * E, err)) || !(m.logits = m.dev((size_t) c.speech_vocab, err)))
        return nullptr;
    {
        void* p = nullptr;
        if (!ck(cudaMalloc(&p, rows * 4), "cudaMalloc ids", err)) return nullptr;
        m.allocs.push_back(p);
        m.ids = (int32_t*) p;
    }
    t->logits_h_.assign((size_t) c.speech_vocab, 0.0f);
    // the voice prefix's keys and values, once
    embed_rows<<<c.prefix_len, 256, 0, m.cs>>>(m.x, m.prefix, nullptr, m.wpe, 0, (int) E);
    if (!t->forward(m.x, c.prefix_len, 0, false, err)) return nullptr;
    if (!ck(cudaStreamSynchronize(m.cs), "prefix", err)) return nullptr;
    t->pos_ = c.prefix_len;
    t->dev_bytes_ = m.bytes;
    return t;
}

T3::~T3() = default;

// x_dev_rows must be p_->x (the residual stream, embeddings already in place)
bool T3::forward(const float* x_dev_rows, int T, int pos0, bool want_logits, std::string& err) {
    Impl& m = *p_;
    const int E = cfg_.n_embd;
    if (x_dev_rows != m.x || T < 1 || pos0 < 0 || pos0 + T > kCacheCap || pos0 + T > cfg_.n_positions) {
        err = "nano t3: window outside the cache";
        return false;
    }
    const int tot = T * E, tb = 256;
    const float scale = 1.0f / std::sqrt((float) kHeadDim);
    for (const Impl::Layer& L : m.layers) {
        layer_norm<<<T, 256, 0, m.cs>>>(m.h, m.x, L.ln1_w, L.ln1_b, E, cfg_.ln_eps);
        if (!m.gemm(m.h, L.attn_w, m.qkv, T, E, 3 * E, err)) return false;
        add_bias<<<(3 * tot + tb - 1) / tb, tb, 0, m.cs>>>(m.qkv, L.attn_b, 3 * E, 3 * tot);
        store_kv<<<T, 256, 0, m.cs>>>(L.kc, L.vc, m.qkv, pos0, E);
        attention<<<dim3(T, cfg_.n_head), 128, (size_t) (pos0 + T) * 4, m.cs>>>(m.att, m.qkv, L.kc, L.vc, pos0, E, scale);
        if (!m.gemm(m.att, L.proj_w, m.h, T, E, E, err)) return false;
        residual_bias<<<(tot + tb - 1) / tb, tb, 0, m.cs>>>(m.x, m.h, L.proj_b, E, tot);
        layer_norm<<<T, 256, 0, m.cs>>>(m.h, m.x, L.ln2_w, L.ln2_b, E, cfg_.ln_eps);
        if (!m.gemm(m.h, L.fc_w, m.mlp, T, E, 4 * E, err)) return false;
        gelu_new_bias<<<(4 * tot + tb - 1) / tb, tb, 0, m.cs>>>(m.mlp, L.fc_b, 4 * E, 4 * tot);
        if (!m.gemm(m.mlp, L.fcp_w, m.h, T, 4 * E, E, err)) return false;
        residual_bias<<<(tot + tb - 1) / tb, tb, 0, m.cs>>>(m.x, m.h, L.fcp_b, E, tot);
    }
    if (!ck(cudaGetLastError(), "launch", err)) return false;
    if (!want_logits) return true;
    // the last row: final LayerNorm, then the speech head (nn.Linear: W [vocab, E], y = W h + b)
    layer_norm<<<1, 256, 0, m.cs>>>(m.h, m.x + (size_t) (T - 1) * E, m.lnf_w, m.lnf_b, E, cfg_.ln_eps);
    const float one = 1.0f, zero = 0.0f;
    if (!ckb(cublasSgemv(m.blas, CUBLAS_OP_T, E, cfg_.speech_vocab, &one, m.head_w, E, m.h, 1, &zero, m.logits, 1), "sgemv", err))
        return false;
    add_bias<<<(cfg_.speech_vocab + tb - 1) / tb, tb, 0, m.cs>>>(m.logits, m.head_b, cfg_.speech_vocab, cfg_.speech_vocab);
    if (!ck(cudaMemcpyAsync(logits_h_.data(), m.logits, logits_h_.size() * 4, cudaMemcpyDeviceToHost, m.cs), "logits", err)) return false;
    return ck(cudaStreamSynchronize(m.cs), "logits sync", err);
}

bool T3::begin(const std::vector<int32_t>& text_ids, std::string& err) {
    Impl& m = *p_;
    const int Tt = (int) text_ids.size(), E = cfg_.n_embd, pos0 = cfg_.prefix_len;
    if (Tt < 1 || pos0 + Tt + 1 > kCacheCap) { err = "nano t3: text too long for the cache"; return false; }
    for (int32_t id : text_ids)
        if (id < 0 || id >= cfg_.text_vocab) { err = "nano t3: a text token outside the vocabulary"; return false; }
    std::vector<int32_t> ids(text_ids);
    ids.push_back(cfg_.start_speech);
    if (!ck(cudaMemcpyAsync(m.ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice, m.cs), "ids", err)) return false;
    embed_rows<<<Tt, 256, 0, m.cs>>>(m.x, m.text_emb, m.ids, m.wpe, pos0, E);
    embed_rows<<<1, 256, 0, m.cs>>>(m.x + (size_t) Tt * E, m.speech_emb, m.ids + Tt, m.wpe, pos0 + Tt, E);
    if (!forward(m.x, Tt + 1, pos0, true, err)) return false;
    pos_ = pos0 + Tt + 1;
    return true;
}

bool T3::step(int32_t token, std::string& err) {
    Impl& m = *p_;
    if (token < 0 || token >= cfg_.speech_vocab) { err = "nano t3: a speech token outside the vocabulary"; return false; }
    if (pos_ + 1 > kCacheCap) { err = "nano t3: the phrase is longer than the cache"; return false; }
    if (!ck(cudaMemcpyAsync(m.ids, &token, 4, cudaMemcpyHostToDevice, m.cs), "id", err)) return false;
    embed_rows<<<1, 256, 0, m.cs>>>(m.x, m.speech_emb, m.ids, m.wpe, pos_, cfg_.n_embd);
    if (!forward(m.x, 1, pos_, true, err)) return false;
    ++pos_;
    return true;
}

std::vector<double> speech_probs(const std::vector<float>& logits, const std::vector<int32_t>& history, const SampleSpec& s) {
    const int V = (int) logits.size();
    std::vector<float> sc(logits);
    if (s.temperature > 0.0f && s.temperature != 1.0f)
        for (float& v : sc) v /= s.temperature;
    if (s.top_k > 0 && s.top_k < V) {   // TopKLogitsWarper: keep scores >= the k-th largest
        std::vector<float> tmp(sc);
        std::nth_element(tmp.begin(), tmp.begin() + (s.top_k - 1), tmp.end(), std::greater<float>());
        const float kth = tmp[(size_t) (s.top_k - 1)];
        for (float& v : sc) if (v < kth) v = -INFINITY;
    }
    if (s.top_p < 1.0f) {   // TopPLogitsWarper: ascending sort, drop the low tail whose cumulative mass <= 1 - p
        std::vector<int> idx((size_t) V);
        std::iota(idx.begin(), idx.end(), 0);
        std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return sc[(size_t) a] < sc[(size_t) b]; });
        const float mx = sc[(size_t) idx.back()];
        double z = 0.0;
        for (int i : idx) z += std::isinf(sc[(size_t) i]) ? 0.0 : std::exp((double) sc[(size_t) i] - mx);
        double cum = 0.0;
        for (int r = 0; r < V - 1; ++r) {   // the largest is always kept
            const float v = sc[(size_t) idx[(size_t) r]];
            cum += std::isinf(v) ? 0.0 : std::exp((double) v - mx) / z;
            if (cum <= 1.0 - (double) s.top_p) sc[(size_t) idx[(size_t) r]] = -INFINITY;
        }
    }
    if (s.repetition_penalty != 1.0f) {   // RepetitionPenaltyLogitsProcessor, once per distinct token
        std::unordered_set<int32_t> seen;
        for (int32_t t : history)
            if (t >= 0 && t < V && seen.insert(t).second) {
                float& v = sc[(size_t) t];
                v = v < 0.0f ? v * s.repetition_penalty : v / s.repetition_penalty;
            }
    }
    float mx = -INFINITY;
    for (float v : sc) mx = std::max(mx, v);
    if (std::isinf(mx)) return {};
    double z = 0.0;
    std::vector<double> p((size_t) V);
    for (int i = 0; i < V; ++i) { p[(size_t) i] = std::isinf(sc[(size_t) i]) ? 0.0 : std::exp((double) sc[(size_t) i] - mx); z += p[(size_t) i]; }
    for (double& v : p) v /= z;
    return p;
}

int32_t sample_speech(const std::vector<float>& logits, const std::vector<int32_t>& history, const SampleSpec& s, double u) {
    const std::vector<double> p = speech_probs(logits, history, s);
    if (p.empty()) return -1;
    double acc = 0.0;
    for (size_t i = 0; i < p.size(); ++i) {
        acc += p[i];
        if (p[i] > 0.0 && acc > u) return (int32_t) i;
    }
    for (size_t i = p.size(); i-- > 0;) if (p[i] > 0.0) return (int32_t) i;
    return -1;
}

}  // namespace qe::nano
