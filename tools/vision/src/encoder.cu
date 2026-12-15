// istos-vision GPU encoder. Own kernels; cuBLAS for the matrix products. See encoder.hpp for the precision modes.
#include "encoder.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "gguf_reader.hpp"

namespace istos::vision {

namespace {

using bf16 = __nv_bfloat16;

#define IV_CUDA(x)                                                                                   \
    do {                                                                                             \
        cudaError_t e_ = (x);                                                                        \
        if (e_ != cudaSuccess) { err = std::string(#x) + ": " + cudaGetErrorString(e_); return false; } \
    } while (0)
#define IV_BLAS(x)                                                                                   \
    do {                                                                                             \
        cublasStatus_t s_ = (x);                                                                     \
        if (s_ != CUBLAS_STATUS_SUCCESS) { err = std::string(#x) + ": cuBLAS status " + std::to_string((int) s_); return false; } \
    } while (0)
#define IV_LAUNCHED()                                                                                \
    do {                                                                                             \
        cudaError_t e_ = cudaGetLastError();                                                         \
        if (e_ != cudaSuccess) { err = std::string("kernel launch: ") + cudaGetErrorString(e_); return false; } \
    } while (0)

// Scores of one attention chunk (all heads x a block of query rows x all keys), float32. 256 MiB bounds the
// workspace whatever the picture's patch count.
constexpr size_t kScoreBudgetFloats = (size_t) 64 << 20;
// More patches than this is refused (with a fixed 1,024-token budget a 50,000 x 1 px strip needs 28,620).
constexpr int kMaxPatches = 65536;

inline unsigned blocks_for(size_t n, unsigned t) { return (unsigned) ((n + t - 1) / t); }

// ------------------------------------------------------------------------------------------------- kernels

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// block-wide reduction (blockDim.x a multiple of 32, <= 1024); every thread gets the result
template <bool Max>
__device__ float block_reduce(float v, float* scratch) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = Max ? warp_max(v) : warp_sum(v);
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    float r = lane < nw ? scratch[lane] : (Max ? -INFINITY : 0.0f);
    if (warp == 0) {
        r = Max ? warp_max(r) : warp_sum(r);
        if (lane == 0) scratch[32] = r;
    }
    __syncthreads();
    r = scratch[32];
    __syncthreads();
    return r;
}

// patches[i][c*p*p + ky*p + kx] = pixels[c][py*p + ky][px*p + kx], (py, px) of sequence position i
__global__ void k_im2col(const float* pixels, const int* order, int h, int w, int p, int npx, int n, float* patches) {
    const int kdim = 3 * p * p;
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t) n * kdim) return;
    const int i = (int) (idx / kdim), j = (int) (idx % kdim);
    const int c = j / (p * p), ky = (j / p) % p, kx = j % p;
    const int rc = order[i], py = rc / npx, px = rc % npx;
    patches[idx] = pixels[((size_t) c * h + py * p + ky) * w + px * p + kx];
}

// out = (a + b) + bias (bias over columns)
__global__ void k_sum_bias(const float* a, const float* b, const float* bias, float* out, size_t n, int cols) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = (a[i] + b[i]) + bias[i % cols];
}

// out = a + b
__global__ void k_add(const float* a, const float* b, float* out, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

// y[r] = ((x[r] - mean) * 1/sqrt(var + eps)) * w + b, mean and variance over the row, float32 out
__global__ void k_layer_norm(const float* x, const float* w, const float* b, float* y, int cols, float eps) {
    __shared__ float scratch[33];
    const float* xr = x + (size_t) blockIdx.x * cols;
    float* yr = y + (size_t) blockIdx.x * cols;
    float s = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) s += xr[c];
    const float mean = block_reduce<false>(s, scratch) / (float) cols;
    float v = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        const float d = xr[c] - mean;
        v += d * d;
    }
    const float var = block_reduce<false>(v, scratch) / (float) cols;
    const float scale = 1.0f / sqrtf(var + eps);
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        yr[c] = ((xr[c] - mean) * scale) * w[c] + b[c];
    }
}

// qkv[r][c] += bias[c]
__global__ void k_bias_inplace(float* y, const float* bias, size_t n, int cols) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += bias[i % cols];
}

// RoPE on the Q and K thirds of qkv [n][3C]: in each head, pair k = (k, k + hd/2) turns by cs/sn[token][k]
__global__ void k_rope_qk(float* qkv, const float* cs, const float* sn, int n, int width, int heads, int hd) {
    const int half = hd / 2;
    const size_t total = (size_t) n * 2 * heads * half;
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int k = (int) (idx % half);
    const int head = (int) ((idx / half) % heads);
    const int part = (int) ((idx / ((size_t) half * heads)) % 2);   // 0 Q, 1 K
    const int t = (int) (idx / ((size_t) half * heads * 2));
    float* v = qkv + (size_t) t * 3 * width + (size_t) part * width + (size_t) head * hd;
    const float c = cs[(size_t) t * half + k], s = sn[(size_t) t * half + k];
    const float x0 = v[k], x1 = v[k + half];
    v[k] = x0 * c - x1 * s;
    v[k + half] = x0 * s + x1 * c;
}

// softmax(scale * row) in place; rows of n_keys; row r sits at s + (r / rows_per_head) * head_stride + (r % rph) * n
__global__ void k_softmax(float* s, int rows_per_head, size_t head_stride, int n_keys, float scale) {
    __shared__ float scratch[33];
    const int r = blockIdx.x;
    float* row = s + (size_t) (r / rows_per_head) * head_stride + (size_t) (r % rows_per_head) * n_keys;
    float m = -INFINITY;
    for (int j = threadIdx.x; j < n_keys; j += blockDim.x) m = fmaxf(m, row[j] * scale);
    m = block_reduce<true>(m, scratch);
    float sum = 0.0f;
    for (int j = threadIdx.x; j < n_keys; j += blockDim.x) {
        const float e = expf(row[j] * scale - m);
        row[j] = e;
        sum += e;
    }
    const float inv = 1.0f / block_reduce<false>(sum, scratch);
    for (int j = threadIdx.x; j < n_keys; j += blockDim.x) row[j] *= inv;
}

__global__ void k_to_bf16(const float* x, bf16* y, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2bfloat16_rn(x[i]);
}

// x = hi + mid + lo (+ a remainder below 2^-24 |x|): each part BF16, each subtraction exact in float32
__global__ void k_split3(const float* x, bf16* hi, bf16* mid, bf16* lo, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = x[i];
    const bf16 h = __float2bfloat16_rn(v);
    const float r1 = v - __bfloat162float(h);
    const bf16 m = __float2bfloat16_rn(r1);
    const float r2 = r1 - __bfloat162float(m);
    hi[i] = h;
    mid[i] = m;
    lo[i] = __float2bfloat16_rn(r2);
}

// x = (y + bias) + x
__global__ void k_bias_residual(float* x, const float* y, const float* bias, size_t n, int cols) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = (y[i] + bias[i % cols]) + x[i];
}

__device__ __forceinline__ float gelu_tanh(float x) {
    const float c = 0.79788456080286535587989211986876f, a = 0.044715f;
    return 0.5f * x * (1.0f + tanhf(c * x * (1.0f + a * x * x)));
}

__device__ __forceinline__ float gelu_erf(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
}

// out = gelu(y + bias), float32; exact erf (the original merger, nn.GELU()) or the tanh form
__global__ void k_bias_gelu(const float* y, const float* bias, float* out, size_t n, int cols, bool exact) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = y[i] + bias[i % cols];
    out[i] = exact ? gelu_erf(v) : gelu_tanh(v);
}

// out = y + bias
__global__ void k_bias(const float* y, const float* bias, float* out, size_t n, int cols) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = y[i] + bias[i % cols];
}

// ------------------------------------------------------------------------------------------- device memory

template <typename T> struct Dev {
    T* p = nullptr;
    size_t n = 0;
    Dev() = default;
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    ~Dev() { if (p) cudaFree(p); }
    bool ensure(size_t count, std::string& err) {
        if (count <= n) return true;
        if (p) cudaFree(p);
        p = nullptr;
        n = 0;
        IV_CUDA(cudaMalloc(&p, count * sizeof(T)));
        n = count;
        return true;
    }
    size_t bytes() const { return n * sizeof(T); }
};

struct BlockW {
    const bf16 *qkv_w, *out_w, *up_w, *down_w;
    const float *qkv_b, *out_b, *up_b, *down_b, *ln1_w, *ln1_b, *ln2_w, *ln2_b;
};

}  // namespace

struct Encoder::Impl {
    VisionConfig cfg;
    EncodeOptions opt;
    std::vector<float> pos_table;
    cublasHandle_t blas = nullptr;
    // weights: one device arena
    uint8_t* arena = nullptr;
    size_t arena_bytes = 0;
    const float *patch_w0 = nullptr, *patch_w1 = nullptr, *patch_b = nullptr, *post_w = nullptr, *post_b = nullptr;
    const bf16 *mm0_w = nullptr, *mm2_w = nullptr;
    const float *mm0_b = nullptr, *mm2_b = nullptr;
    std::vector<BlockW> blocks;
    // workspace
    Dev<float> pixels, patches, x, tmp, act, qkv, attn, pos, cs, sn, scores, hidden;
    Dev<bf16> hb;
    Dev<int> order;

    ~Impl() {
        if (blas) cublasDestroy(blas);
        if (arena) cudaFree(arena);
    }

    bool read_config(const GgufFile& g, std::string& err);
    bool upload_weights(const GgufFile& g, std::string& err);
    bool gemm_bf16(const bf16* xin, const bf16* w, float* y, int rows, int in, int out, float beta, std::string& err);
    bool gemm_w(const float* xin, const bf16* w, float* y, int rows, int in, int out, std::string& err);
    bool gemm_f32(const float* xin, const float* w, float* y, int rows, int in, int out, float beta, std::string& err);
    bool attention(int n, std::string& err);
    bool dump(const StageSink* sink, const std::string& name, const float* dev, size_t rows, size_t cols,
              std::string& err);
};

Encoder::Encoder() : impl_(std::make_unique<Impl>()) {}
Encoder::~Encoder() = default;
const VisionConfig& Encoder::config() const { return impl_->cfg; }
void Encoder::set_options(const EncodeOptions& o) { impl_->opt = o; }
const EncodeOptions& Encoder::options() const { return impl_->opt; }
const std::vector<float>& Encoder::position_table() const { return impl_->pos_table; }
size_t Encoder::weight_bytes() const { return impl_->arena_bytes; }

size_t Encoder::workspace_bytes() const {
    const Impl& m = *impl_;
    return m.pixels.bytes() + m.patches.bytes() + m.x.bytes() + m.tmp.bytes() + m.act.bytes() + m.qkv.bytes() + m.attn.bytes() +
           m.pos.bytes() + m.cs.bytes() + m.sn.bytes() + m.scores.bytes() + m.hidden.bytes() + m.hb.bytes() +
           m.order.bytes();
}

bool Encoder::Impl::read_config(const GgufFile& g, std::string& err) {
    std::string proj;
    if (!g.get_string("clip.projector_type", proj) || proj != "qwen3vl_merger") {
        err = "projector '" + proj + "' is not qwen3vl_merger (the only one istos-vision implements)";
        return false;
    }
    bool has_vision = false, use_gelu = false;
    g.get_bool("clip.has_vision_encoder", has_vision);
    g.get_bool("clip.use_gelu", use_gelu);
    if (!has_vision) { err = "the mmproj file has no vision encoder"; return false; }
    // the converter writes use_gelu = true for every qwen3vl file whatever the checkpoint's hidden_act, so the flag
    // carries no information; a file without it did not come from that converter
    if (!use_gelu) { err = "clip.use_gelu is not set: not a qwen3vl_merger file this code knows"; return false; }
    std::vector<bool> deep;
    if (g.get_bool_array("clip.vision.is_deepstack_layers", deep))
        for (bool d : deep)
            if (d) { err = "deepstack layers are not implemented"; return false; }
    int64_t v = 0;
    auto need = [&](const char* key, int& out) {
        if (!g.get_int(key, v) || v <= 0) { err = std::string("missing ") + key; return false; }
        out = (int) v;
        return true;
    };
    if (!need("clip.vision.image_size", cfg.image_size) || !need("clip.vision.patch_size", cfg.patch) ||
        !need("clip.vision.embedding_length", cfg.width) || !need("clip.vision.feed_forward_length", cfg.ffn) ||
        !need("clip.vision.block_count", cfg.blocks) || !need("clip.vision.attention.head_count", cfg.heads) ||
        !need("clip.vision.projection_dim", cfg.proj_dim))
        return false;
    cfg.merge = 2;
    if (g.get_int("clip.vision.spatial_merge_size", v)) cfg.merge = (int) v;
    double eps = 1e-6;
    g.get_float("clip.vision.attention.layer_norm_epsilon", eps);
    cfg.eps = (float) eps;
    std::vector<double> mean, sd;
    if (g.get_float_array("clip.vision.image_mean", mean) && mean.size() == 3)
        for (int c = 0; c < 3; ++c) cfg.mean[c] = (float) mean[c];
    if (g.get_float_array("clip.vision.image_std", sd) && sd.size() == 3)
        for (int c = 0; c < 3; ++c) cfg.std_[c] = (float) sd[c];
    if (cfg.merge != 2) { err = "spatial merge " + std::to_string(cfg.merge) + " is not implemented (2 only)"; return false; }
    if (cfg.width % cfg.heads != 0 || cfg.head_dim() % 4 != 0) { err = "head size must be a multiple of 4"; return false; }
    const GgufTensor* pt = g.tensor("v.position_embd.weight");
    if (!pt || pt->dims.size() != 2 || (int) pt->dims[0] != cfg.width) { err = "bad v.position_embd.weight"; return false; }
    cfg.pos_side = (int) std::lround(std::sqrt((double) pt->dims[1]));
    if ((uint64_t) cfg.pos_side * cfg.pos_side != pt->dims[1]) { err = "the position table is not square"; return false; }
    return true;
}

bool Encoder::Impl::upload_weights(const GgufFile& g, std::string& err) {
    const int C = cfg.width, F = cfg.ffn, P = cfg.proj_dim;
    struct Want { std::string name; uint32_t type; std::vector<uint64_t> dims; const void** slot; };
    std::vector<Want> want;
    auto f32 = [&](const std::string& n, std::vector<uint64_t> d, const float** s) {
        want.push_back({n, kGgmlF32, std::move(d), (const void**) s});
    };
    auto b16 = [&](const std::string& n, std::vector<uint64_t> d, const bf16** s) {
        want.push_back({n, kGgmlBF16, std::move(d), (const void**) s});
    };
    const uint64_t pp = (uint64_t) cfg.patch;
    f32("v.patch_embd.weight", {pp, pp, 3, (uint64_t) C}, &patch_w0);
    f32("v.patch_embd.weight.1", {pp, pp, 3, (uint64_t) C}, &patch_w1);
    f32("v.patch_embd.bias", {(uint64_t) C}, &patch_b);
    blocks.resize(cfg.blocks);
    for (int i = 0; i < cfg.blocks; ++i) {
        const std::string p = "v.blk." + std::to_string(i) + ".";
        BlockW& b = blocks[i];
        b16(p + "attn_qkv.weight", {(uint64_t) C, 3ull * C}, &b.qkv_w);
        f32(p + "attn_qkv.bias", {3ull * C}, &b.qkv_b);
        b16(p + "attn_out.weight", {(uint64_t) C, (uint64_t) C}, &b.out_w);
        f32(p + "attn_out.bias", {(uint64_t) C}, &b.out_b);
        b16(p + "ffn_up.weight", {(uint64_t) C, (uint64_t) F}, &b.up_w);
        f32(p + "ffn_up.bias", {(uint64_t) F}, &b.up_b);
        b16(p + "ffn_down.weight", {(uint64_t) F, (uint64_t) C}, &b.down_w);
        f32(p + "ffn_down.bias", {(uint64_t) C}, &b.down_b);
        f32(p + "ln1.weight", {(uint64_t) C}, &b.ln1_w);
        f32(p + "ln1.bias", {(uint64_t) C}, &b.ln1_b);
        f32(p + "ln2.weight", {(uint64_t) C}, &b.ln2_w);
        f32(p + "ln2.bias", {(uint64_t) C}, &b.ln2_b);
    }
    f32("v.post_ln.weight", {(uint64_t) C}, &post_w);
    f32("v.post_ln.bias", {(uint64_t) C}, &post_b);
    b16("mm.0.weight", {4ull * C, 4ull * C}, &mm0_w);
    f32("mm.0.bias", {4ull * C}, &mm0_b);
    b16("mm.2.weight", {4ull * C, (uint64_t) P}, &mm2_w);
    f32("mm.2.bias", {(uint64_t) P}, &mm2_b);

    // check every tensor first, then one arena (256-byte aligned slots)
    std::vector<size_t> at(want.size());
    size_t total = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        const GgufTensor* t = g.tensor(want[i].name);
        if (!t) { err = "missing tensor " + want[i].name; return false; }
        if (t->type != want[i].type) {
            err = want[i].name + ": type " + std::to_string(t->type) + ", expected " + std::to_string(want[i].type);
            return false;
        }
        if (t->dims != want[i].dims) { err = want[i].name + ": unexpected shape"; return false; }
        at[i] = total;
        total += (t->bytes() + 255) / 256 * 256;
    }
    IV_CUDA(cudaMalloc(&arena, total));
    arena_bytes = total;
    std::vector<uint8_t> host;
    for (size_t i = 0; i < want.size(); ++i) {
        const GgufTensor* t = g.tensor(want[i].name);
        if (!g.read(*t, host, err)) return false;
        IV_CUDA(cudaMemcpy(arena + at[i], host.data(), host.size(), cudaMemcpyHostToDevice));
        *want[i].slot = arena + at[i];
    }
    // the position table stays on the host too: its per-picture interpolation is CPU work
    const GgufTensor* pt = g.tensor("v.position_embd.weight");
    if (pt->type != kGgmlF32) { err = "v.position_embd.weight must be F32"; return false; }
    if (!g.read(*pt, host, err)) return false;
    pos_table.resize(pt->count());
    std::memcpy(pos_table.data(), host.data(), host.size());
    return true;
}

// y[rows][out] = x[rows][in] . W[out][in]^T + beta * y, BF16 inputs, FP32 accumulate and output
bool Encoder::Impl::gemm_bf16(const bf16* xin, const bf16* w, float* y, int rows, int in, int out, float beta,
                              std::string& err) {
    const float one = 1.0f;
    IV_BLAS(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, out, rows, in, &one, w, CUDA_R_16BF, in, xin, CUDA_R_16BF, in,
                         &beta, y, CUDA_R_32F, out, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    return true;
}

// y = x . W^T for a float32 input and BF16 weights, at the chosen activation precision (encoder.hpp)
bool Encoder::Impl::gemm_w(const float* xin, const bf16* w, float* y, int rows, int in, int out, std::string& err) {
    const size_t cnt = (size_t) rows * in;
    const unsigned T = 256;
    if (opt.act == Act::BF16) {
        k_to_bf16<<<blocks_for(cnt, T), T>>>(xin, hb.p, cnt);
        IV_LAUNCHED();
        return gemm_bf16(hb.p, w, y, rows, in, out, 0.0f, err);
    }
    bf16 *hi = hb.p, *mid = hb.p + cnt, *lo = hb.p + 2 * cnt;
    k_split3<<<blocks_for(cnt, T), T>>>(xin, hi, mid, lo, cnt);
    IV_LAUNCHED();
    // smallest part first, so the large terms are added last
    return gemm_bf16(lo, w, y, rows, in, out, 0.0f, err) && gemm_bf16(mid, w, y, rows, in, out, 1.0f, err) &&
           gemm_bf16(hi, w, y, rows, in, out, 1.0f, err);
}

// y = x . W^T + beta * y, all float32
bool Encoder::Impl::gemm_f32(const float* xin, const float* w, float* y, int rows, int in, int out, float beta,
                             std::string& err) {
    const float one = 1.0f;
    IV_BLAS(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, out, rows, in, &one, w, in, xin, in, &beta, y, out));
    return true;
}

// attn[n][C] = softmax(Q K^T / sqrt(hd)) V per head, from qkv [n][3C] (RoPE applied), in query-row chunks
bool Encoder::Impl::attention(int n, std::string& err) {
    const int C = cfg.width, H = cfg.heads, hd = cfg.head_dim(), ld = 3 * C;
    const float scale = 1.0f / sqrtf((float) hd);
    const int rows = (int) std::max<size_t>(1, std::min<size_t>((size_t) n, kScoreBudgetFloats / ((size_t) H * n)));
    if (!scores.ensure((size_t) H * rows * n, err)) return false;
    const float one = 1.0f, zero = 0.0f;
    const long long head_stride = (long long) rows * n;
    for (int q0 = 0; q0 < n; q0 += rows) {
        const int qr = std::min(rows, n - q0);
        // S[h][q][k] = Q[q0+q] . K[k]  (column-major: S^T = K^T' Q^T)
        IV_BLAS(cublasSgemmStridedBatched(blas, CUBLAS_OP_T, CUBLAS_OP_N, n, qr, hd, &one, qkv.p + C, ld, hd,
                                          qkv.p + (size_t) q0 * ld, ld, hd, &zero, scores.p, n, head_stride, H));
        k_softmax<<<(unsigned) (H * qr), 256>>>(scores.p, qr, (size_t) head_stride, n, scale);
        IV_LAUNCHED();
        // O[q0+q][h*hd + d] = sum_k P[h][q][k] V[k][h*hd + d]
        IV_BLAS(cublasSgemmStridedBatched(blas, CUBLAS_OP_N, CUBLAS_OP_N, hd, qr, n, &one, qkv.p + 2 * C, ld, hd,
                                          scores.p, n, head_stride, &zero, attn.p + (size_t) q0 * C, C, hd, H));
    }
    return true;
}

bool Encoder::Impl::dump(const StageSink* sink, const std::string& name, const float* dev, size_t rows, size_t cols,
                         std::string& err) {
    if (!sink || !*sink) return true;
    std::vector<float> h(rows * cols);
    IV_CUDA(cudaMemcpy(h.data(), dev, h.size() * sizeof(float), cudaMemcpyDeviceToHost));
    (*sink)(name, h.data(), rows, cols);
    return true;
}

bool Encoder::load(const std::string& mmproj_path, std::string& err) {
    Impl& m = *impl_;
    GgufFile g;
    if (!g.open(mmproj_path, err)) return false;
    if (!m.read_config(g, err)) return false;
    if (cublasCreate(&m.blas) != CUBLAS_STATUS_SUCCESS) { err = "cuBLAS did not start"; return false; }
    IV_BLAS(cublasSetMathMode(m.blas, CUBLAS_DEFAULT_MATH));   // no TF32 for the float32 products
    return m.upload_weights(g, err);
}

bool Encoder::encode(const Prepared& p, std::vector<float>& out, std::string& err, const StageSink* sink) {
    Impl& m = *impl_;
    const VisionConfig& c = m.cfg;
    const int C = c.width, F = c.ffn, hd = c.head_dim(), half = hd / 2;
    const int H = p.npy * c.patch, W = p.npx * c.patch, K = 3 * c.patch * c.patch;
    const int n = p.npx * p.npy;
    if (p.npx % 2 || p.npy % 2 || n <= 0) { err = "the patch grid is not a multiple of the 2x2 merge"; return false; }
    if (n > kMaxPatches) { err = "the picture needs " + std::to_string(n) + " patches (limit " + std::to_string(kMaxPatches) + ")"; return false; }
    const int nt = n / 4;
    const size_t nc = (size_t) n * C;
    const EncodeOptions& o = m.opt;
    const float eps = o.eps < 0.0f ? c.eps : o.eps;

    // per-picture tables on the host, in the mode's arithmetic
    const std::vector<int> order = merge_window_order(p.npx, p.npy, 2);
    const bool qwen = o.mode == Mode::Qwen;
    const std::vector<float> pos = qwen
        ? interpolate_positions_qwen(m.pos_table.data(), c.pos_side, C, p.npx, p.npy, order)
        : interpolate_positions(m.pos_table.data(), c.pos_side, C, p.npx, p.npy, order);
    std::vector<float> cs, sn;
    if (qwen) rope_tables_qwen(order, p.npx, hd, c.rope_theta, cs, sn);
    else rope_tables(order, p.npx, hd, c.rope_theta, cs, sn);
    const size_t wide = (size_t) n * std::max(C, F);   // the largest product input (merger: nt * 4C = n * C)

    if (!m.pixels.ensure((size_t) 3 * H * W, err) || !m.patches.ensure((size_t) n * K, err) || !m.x.ensure(nc, err) ||
        !m.tmp.ensure(wide, err) || !m.act.ensure(wide, err) || !m.qkv.ensure(nc * 3, err) || !m.attn.ensure(nc, err) ||
        !m.pos.ensure(nc, err) || !m.cs.ensure((size_t) n * half, err) || !m.sn.ensure((size_t) n * half, err) ||
        !m.hb.ensure(wide * (o.act == Act::F32 ? 3 : 1), err) || !m.order.ensure((size_t) n, err) ||
        !m.hidden.ensure((size_t) nt * 4 * C, err))
        return false;
    IV_CUDA(cudaMemcpy(m.pixels.p, p.pixels.data(), p.pixels.size() * sizeof(float), cudaMemcpyHostToDevice));
    IV_CUDA(cudaMemcpy(m.order.p, order.data(), order.size() * sizeof(int), cudaMemcpyHostToDevice));
    IV_CUDA(cudaMemcpy(m.pos.p, pos.data(), pos.size() * sizeof(float), cudaMemcpyHostToDevice));
    IV_CUDA(cudaMemcpy(m.cs.p, cs.data(), cs.size() * sizeof(float), cudaMemcpyHostToDevice));
    IV_CUDA(cudaMemcpy(m.sn.p, sn.data(), sn.size() * sizeof(float), cudaMemcpyHostToDevice));

    const unsigned T = 256;
    // patch embedding: both temporal kernels over the same picture, summed, + bias; then + positions
    k_im2col<<<blocks_for((size_t) n * K, T), T>>>(m.pixels.p, m.order.p, H, W, c.patch, p.npx, n, m.patches.p);
    IV_LAUNCHED();
    if (!m.gemm_f32(m.patches.p, m.patch_w0, m.x.p, n, K, C, 0.0f, err)) return false;
    if (!m.gemm_f32(m.patches.p, m.patch_w1, m.tmp.p, n, K, C, 0.0f, err)) return false;
    k_sum_bias<<<blocks_for(nc, T), T>>>(m.x.p, m.tmp.p, m.patch_b, m.tmp.p, nc, C);
    IV_LAUNCHED();
    if (!m.dump(sink, "patch_embed", m.tmp.p, n, C, err) || !m.dump(sink, "pos_embed", m.pos.p, n, C, err)) return false;
    k_add<<<blocks_for(nc, T), T>>>(m.tmp.p, m.pos.p, m.x.p, nc);
    IV_LAUNCHED();
    if (!m.dump(sink, "embed", m.x.p, n, C, err)) return false;

    for (int li = 0; li < c.blocks; ++li) {
        const BlockW& b = m.blocks[li];
        // attention
        k_layer_norm<<<(unsigned) n, T>>>(m.x.p, b.ln1_w, b.ln1_b, m.act.p, C, eps);
        IV_LAUNCHED();
        if (!m.gemm_w(m.act.p, b.qkv_w, m.qkv.p, n, C, 3 * C, err)) return false;
        k_bias_inplace<<<blocks_for(nc * 3, T), T>>>(m.qkv.p, b.qkv_b, nc * 3, 3 * C);
        IV_LAUNCHED();
        k_rope_qk<<<blocks_for((size_t) n * 2 * c.heads * half, T), T>>>(m.qkv.p, m.cs.p, m.sn.p, n, C, c.heads, hd);
        IV_LAUNCHED();
        if (!m.attention(n, err)) return false;
        if (!m.gemm_w(m.attn.p, b.out_w, m.tmp.p, n, C, C, err)) return false;
        k_bias_residual<<<blocks_for(nc, T), T>>>(m.x.p, m.tmp.p, b.out_b, nc, C);
        IV_LAUNCHED();
        // feed-forward
        k_layer_norm<<<(unsigned) n, T>>>(m.x.p, b.ln2_w, b.ln2_b, m.act.p, C, eps);
        IV_LAUNCHED();
        if (!m.gemm_w(m.act.p, b.up_w, m.tmp.p, n, C, F, err)) return false;
        k_bias_gelu<<<blocks_for((size_t) n * F, T), T>>>(m.tmp.p, b.up_b, m.act.p, (size_t) n * F, F, o.vit_erf);
        IV_LAUNCHED();
        if (!m.gemm_w(m.act.p, b.down_w, m.tmp.p, n, F, C, err)) return false;
        k_bias_residual<<<blocks_for(nc, T), T>>>(m.x.p, m.tmp.p, b.down_b, nc, C);
        IV_LAUNCHED();
        char name[16];
        std::snprintf(name, sizeof name, "block_%02d", li);
        if (!m.dump(sink, name, m.x.p, n, C, err)) return false;
    }

    // merger: post LayerNorm; four consecutive rows (one 2x2 window) are one 4C row as stored
    k_layer_norm<<<(unsigned) n, T>>>(m.x.p, m.post_w, m.post_b, m.tmp.p, C, eps);
    IV_LAUNCHED();
    if (!m.dump(sink, "post_ln", m.tmp.p, n, C, err)) return false;
    if (!m.gemm_w(m.tmp.p, m.mm0_w, m.hidden.p, nt, 4 * C, 4 * C, err)) return false;
    const size_t nh = (size_t) nt * 4 * C;
    k_bias_gelu<<<blocks_for(nh, T), T>>>(m.hidden.p, m.mm0_b, m.act.p, nh, 4 * C, o.merger_erf);
    IV_LAUNCHED();
    if (!m.dump(sink, "merger_hidden", m.act.p, nt, 4 * C, err)) return false;
    if (!m.gemm_w(m.act.p, m.mm2_w, m.qkv.p, nt, 4 * C, c.proj_dim, err)) return false;
    const size_t no = (size_t) nt * c.proj_dim;
    k_bias<<<blocks_for(no, T), T>>>(m.qkv.p, m.mm2_b, m.attn.p, no, c.proj_dim);
    IV_LAUNCHED();
    out.resize(no);
    IV_CUDA(cudaMemcpy(out.data(), m.attn.p, no * sizeof(float), cudaMemcpyDeviceToHost));
    if (!m.dump(sink, "output", m.attn.p, nt, c.proj_dim, err)) return false;
    return true;
}

}  // namespace istos::vision
