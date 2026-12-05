// Nano's S3Gen flow on the GPU (see s3gen.hpp).
#include "nano/s3gen.hpp"

#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <map>

#include <cublas_v2.h>

#include "nano/qnano.hpp"

namespace qe::nano {
namespace {

bool ck(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string("nano s3gen: ") + what + ": " + cudaGetErrorString(e);
    return false;
}
bool ckb(cublasStatus_t s, const char* what, std::string& err) {
    if (s == CUBLAS_STATUS_SUCCESS) return true;
    err = std::string("nano s3gen: ") + what + ": cuBLAS status " + std::to_string((int) s);
    return false;
}
inline int nb(long n, int b = 256) { return (int) ((n + b - 1) / b); }

// ------------------------------------------------------------------ kernels

__device__ float warp_sum(float v) { for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o); return v; }
__device__ float warp_max(float v) { for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o)); return v; }
__device__ float block_sum(float v, float* sh) {
    v = warp_sum(v);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = (blockDim.x + 31) >> 5;
    if (l == 0) sh[w] = v;
    __syncthreads();
    v = threadIdx.x < nw ? sh[threadIdx.x] : 0.0f;
    if (w == 0) v = warp_sum(v);
    if (threadIdx.x == 0) sh[0] = v;
    __syncthreads();
    const float r = sh[0];
    __syncthreads();
    return r;
}
__device__ float block_max(float v, float* sh) {
    v = warp_max(v);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = (blockDim.x + 31) >> 5;
    if (l == 0) sh[w] = v;
    __syncthreads();
    v = threadIdx.x < nw ? sh[threadIdx.x] : -INFINITY;
    if (w == 0) v = warp_max(v);
    if (threadIdx.x == 0) sh[0] = v;
    __syncthreads();
    const float r = sh[0];
    __syncthreads();
    return r;
}
__device__ float mish(float x) { return x * tanhf(log1pf(__expf(x))); }   // x tanh(softplus(x))
__device__ float silu(float x) { return x / (1.0f + __expf(-x)); }
__device__ float gelu_erf(float x) { return 0.5f * x * (1.0f + erff(x * 0.70710678118654752f)); }

// LayerNorm of each row of x [rows, n] (row-major), in place allowed
__global__ void ln_rows(float* y, const float* x, const float* w, const float* b, int n, float eps) {
    __shared__ float sh[32];
    const float* xr = x + (size_t) blockIdx.x * n;
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += xr[i];
    const float mean = block_sum(s, sh) / n;
    float v = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { const float d = xr[i] - mean; v += d * d; }
    const float rstd = rsqrtf(block_sum(v, sh) / n + eps);
    float* yr = y + (size_t) blockIdx.x * n;
    for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = (xr[i] - mean) * rstd * w[i] + b[i];
}
// LayerNorm over the channels of x [C, T] at each time (CausalBlock1D: Transpose, LayerNorm, Transpose), then Mish
__global__ void ln_channels_mish(float* y, const float* x, const float* w, const float* b, int C, int T, float eps) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    float s = 0.0f;
    for (int c = 0; c < C; ++c) s += x[(size_t) c * T + t];
    const float mean = s / C;
    float v = 0.0f;
    for (int c = 0; c < C; ++c) { const float d = x[(size_t) c * T + t] - mean; v += d * d; }
    const float rstd = rsqrtf(v / C + eps);
    for (int c = 0; c < C; ++c) y[(size_t) c * T + t] = mish((x[(size_t) c * T + t] - mean) * rstd * w[c] + b[c]);
}
// im2col for a 1D convolution on x [Cin, Tin]: col[(ci*K + k), t] = x[ci, t*stride + k*dil - padL] (0 outside)
__global__ void im2col(float* col, const float* x, int Cin, int Tin, int K, int Tout, int stride, int dil, int padL) {
    const long i = (long) blockIdx.x * blockDim.x + threadIdx.x;
    const long total = (long) Cin * K * Tout;
    if (i >= total) return;
    const int t = (int) (i % Tout);
    const long ck_ = i / Tout;
    const int k = (int) (ck_ % K), ci = (int) (ck_ / K);
    const int src = t * stride + k * dil - padL;
    col[i] = (src >= 0 && src < Tin) ? x[(size_t) ci * Tin + src] : 0.0f;
}
__global__ void add_bias_rows(float* y, const float* b, int C, int T) {   // y [C, T] += b[c]
    const long i = (long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (long) C * T) y[i] += b[i / T];
}
__global__ void add_bias_cols(float* y, const float* b, int n, long total) {   // y [T, n] += b
    const long i = (long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) y[i] += b[i % n];
}
__global__ void act_inplace(float* y, long n, int kind, float a) {   // 0 silu, 1 gelu(erf), 2 leaky relu(a), 3 mish
    const long i = (long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float x = y[i];
    y[i] = kind == 0 ? silu(x) : kind == 1 ? gelu_erf(x) : kind == 2 ? (x >= 0.0f ? x : a * x) : mish(x);
}
__global__ void axpy(float* y, const float* x, float a, long n) {   // y += a x
    const long i = (long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += a * x[i];
}
__global__ void scale(float* y, float a, long n) {
    const long i = (long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] *= a;
}
__global__ void add_col_vec(float* y, const float* v, int C, int T) {   // y [C, T] += v[c] (a time embedding's mlp)
    const long i = (long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (long) C * T) y[i] += v[i / T];
}
__global__ void transpose(float* y, const float* x, int R, int Cc) {   // x [R, Cc] -> y [Cc, R]
    __shared__ float tile[32][33];
    int c = blockIdx.x * 32 + threadIdx.x, r = blockIdx.y * 32 + threadIdx.y;
    for (int j = 0; j < 32; j += 8)
        if (c < Cc && r + j < R) tile[threadIdx.y + j][threadIdx.x] = x[(size_t) (r + j) * Cc + c];
    __syncthreads();
    c = blockIdx.y * 32 + threadIdx.x; r = blockIdx.x * 32 + threadIdx.y;
    for (int j = 0; j < 32; j += 8)
        if (c < R && r + j < Cc) y[(size_t) (r + j) * R + c] = tile[threadIdx.x][threadIdx.y + j];
}
__global__ void gather_rows(float* y, const float* table, const int32_t* ids, int n) {
    const int t = blockIdx.x;
    for (int i = threadIdx.x; i < n; i += blockDim.x) y[(size_t) t * n + i] = table[(size_t) ids[t] * n + i];
}
// row-wise softmax of s [rows, n] in place
__global__ void softmax_rows(float* s, int n) {
    __shared__ float sh[32];
    float* r = s + (size_t) blockIdx.x * n;
    float m = -INFINITY;
    for (int i = threadIdx.x; i < n; i += blockDim.x) m = fmaxf(m, r[i]);
    m = block_max(m, sh);
    float z = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { const float e = __expf(r[i] - m); r[i] = e; z += e; }
    z = block_sum(z, sh);
    const float inv = 1.0f / z;
    for (int i = threadIdx.x; i < n; i += blockDim.x) r[i] *= inv;
}
// relative-position scores: ac [H, T, T], bd [H, T, 2T-1] -> s = (ac[i][j] + bd[i][T-1-i+j]) * scale, softmax
__global__ void relpos_softmax(float* ac, const float* bd, int T, float sc) {
    __shared__ float sh[32];
    const int i = blockIdx.x, h = blockIdx.y;
    float* r = ac + ((size_t) h * T + i) * T;
    const float* b = bd + ((size_t) h * T + i) * (2 * T - 1);
    float m = -INFINITY;
    for (int j = threadIdx.x; j < T; j += blockDim.x) { const float v = (r[j] + b[T - 1 - i + j]) * sc; r[j] = v; m = fmaxf(m, v); }
    m = block_max(m, sh);
    float z = 0.0f;
    for (int j = threadIdx.x; j < T; j += blockDim.x) { const float e = __expf(r[j] - m); r[j] = e; z += e; }
    z = block_sum(z, sh);
    const float inv = 1.0f / z;
    for (int j = threadIdx.x; j < T; j += blockDim.x) r[j] *= inv;
}
// q [T, H*64] + bias[H, 64] -> out
__global__ void add_head_bias(float* out, const float* q, const float* bias, int n, long total) {
    const long i = (long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) out[i] = q[i] + bias[i % n];
}
// ESPnet relative positional encoding rows k = 0..2T-2 for relative position T-1-k, d columns
__global__ void espnet_pos(float* pe, int T, int d) {
    const int k = blockIdx.x;
    const float pos = (float) (T - 1 - k);
    for (int c = threadIdx.x; c < d / 2; c += blockDim.x) {
        const float div = __expf((float) (2 * c) * -(logf(10000.0f) / d));
        pe[(size_t) k * d + 2 * c] = sinf(pos * div);
        pe[(size_t) k * d + 2 * c + 1] = cosf(pos * div);
    }
}
// nearest x2 upsampling along time with a left pad: x [C, T] -> y [C, 2T + padL] (zeros first)
__global__ void up2_pad(float* y, const float* x, int C, int T, int padL) {
    const long i = (long) blockIdx.x * blockDim.x + threadIdx.x;
    const int To = 2 * T + padL;
    if (i >= (long) C * To) return;
    const int c = (int) (i / To), t = (int) (i % To);
    y[i] = t < padL ? 0.0f : x[(size_t) c * T + (t - padL) / 2];
}
// sinusoidal time embedding (matcha SinusoidalPosEmb, scale 1000): out[320]
__global__ void time_emb(float* out, float t, int dim) {
    const int i = threadIdx.x, half = dim / 2;
    if (i >= half) return;
    const float e = __expf((float) i * -(logf(10000.0f) / (half - 1)));
    const float a = 1000.0f * t * e;
    out[i] = sinf(a);
    out[half + i] = cosf(a);
}
__global__ void concat_rows(float* y, const float* a, int na, const float* b, int nb_, int T) {   // [na,T]+[nb,T] -> [na+nb, T]
    const long i = (long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long) (na + nb_) * T) return;
    const int c = (int) (i / T), t = (int) (i % T);
    y[i] = c < na ? a[(size_t) c * T + t] : b[(size_t) (c - na) * T + t];
}
__global__ void fill_cols(float* y, const float* v, int C, int T) {   // y [C, T] = v[c]
    const long i = (long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (long) C * T) y[i] = v[i / T];
}


// ------------------------------------------------------------------ HiFT kernels

__global__ void elu_inplace(float* y, long n) {
    const long i = (long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { const float x = y[i]; y[i] = x > 0.0f ? x : expm1f(x); }
}
// Snake: x + 1/(alpha + 1e-9) sin^2(alpha x), alpha per channel; x [C, T] -> y
__global__ void snake(float* y, const float* x, const float* alpha, int C, int T) {
    const long i = (long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long) C * T) return;
    const float a = alpha[i / T], v = x[i], s = sinf(v * a);
    y[i] = v + (1.0f / (a + 1e-9f)) * s * s;
}
// ConvTranspose1d: x [Cin, Tin], w [Cin, Cout, K] -> y [Cout, Tout], y[co][t] = b + sum x[ci][s] w[ci][co][k], t = s*stride - pad + k
__global__ void conv_transpose1d(float* y, const float* x, const float* w, const float* b, int Cin, int Tin, int Cout, int K,
                                 int stride, int pad, int Tout) {
    const long i = (long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long) Cout * Tout) return;
    const int co = (int) (i / Tout), t = (int) (i % Tout);
    float acc = b[co];
    for (int k = (t + pad) % stride; k < K; k += stride) {
        const int s = (t + pad - k) / stride;
        if (s < 0 || s >= Tin) continue;
        for (int ci = 0; ci < Cin; ++ci) acc += x[(size_t) ci * Tin + s] * w[((size_t) ci * Cout + co) * K + k];
    }
    y[i] = acc;
}
// ReflectionPad1d((1, 0)): x [C, T] -> y [C, T + 1]
__global__ void reflect_left1(float* y, const float* x, int C, int T) {
    const long i = (long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long) C * (T + 1)) return;
    const int c = (int) (i / (T + 1)), t = (int) (i % (T + 1));
    y[i] = x[(size_t) c * T + (t == 0 ? 1 : t - 1)];
}
// torch.stft(s, 16, 4, 16, hann, center=True, reflect): s [L] -> out [18, L/4 + 1] (9 real rows, then 9 imaginary)
__global__ void stft16(float* out, const float* s, int L, int nF) {
    const int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= nF) return;
    float fr[16];
    for (int k = 0; k < 16; ++k) {
        int m = f * 4 + k - 8;                       // reflect padding of 8 on both sides
        if (m < 0) m = -m;
        if (m >= L) m = 2 * (L - 1) - m;
        const float wv = 0.5f - 0.5f * cospif((float) k / 8.0f);
        fr[k] = s[m] * wv;
    }
    for (int j = 0; j < 9; ++j) {
        float re = 0.0f, im = 0.0f;
        for (int k = 0; k < 16; ++k) {
            const float a = (float) (j * k) / 8.0f;   // 2 pi j k / 16 = pi (j k / 8)
            re += fr[k] * cospif(a);
            im -= fr[k] * sinpif(a);
        }
        out[(size_t) j * nF + f] = re;
        out[(size_t) (9 + j) * nF + f] = im;
    }
}
// torch.istft(mag e^{i phase}, 16, 4, 16, hann, center=True) from x [18, nF] (exp of rows 0-8, sin of rows 9-17)
__global__ void istft16(float* wav, const float* x, int nF, int L, float limit) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= L) return;
    const int m = n + 8;                              // the centred signal's sample in the padded overlap-add
    float acc = 0.0f, env = 0.0f;
    for (int f = max(0, (m - 15 + 3) / 4); f <= m / 4 && f < nF; ++f) {
        const int k = m - 4 * f;
        if (k < 0 || k > 15) continue;
        float v = 0.0f;
        for (int j = 0; j <= 8; ++j) {
            const float mag = fminf(__expf(x[(size_t) j * nF + f]), 100.0f), ph = sinf(x[(size_t) (9 + j) * nF + f]);
            const float re = mag * cosf(ph), im = mag * sinf(ph);
            const float a = (float) (j * k) / 8.0f;
            const float term = re * cospif(a) - im * sinpif(a);
            v += (j == 0 || j == 8) ? (j == 0 ? re : re * cospif(a)) : 2.0f * term;   // irfft: DC and Nyquist once, real parts
        }
        v /= 16.0f;
        const float wv = 0.5f - 0.5f * cospif((float) k / 8.0f);
        acc += v * wv;
        env += wv * wv;
    }
    const float y = env > 1e-11f ? acc / env : 0.0f;
    wav[n] = fminf(fmaxf(y, -limit), limit);
}
// the F0 head: c [512, T] -> f0[t] = |w . c[:, t] + b|
__global__ void f0_head(float* f0, const float* c, const float* w, const float* b, int C, int T) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    float acc = b[0];
    for (int i = 0; i < C; ++i) acc += w[i] * c[(size_t) i * T + t];
    f0[t] = fabsf(acc);
}
// SineGen + SourceModuleHnNSF: per sample n (f0 upsampled x480 nearest), 9 harmonics, phase[h] (h 0 has 0),
// theta = 2 pi frac(cumsum(f0 (h+1) / sr)), sine = 0.1 sin(theta + phase); uv = f0 > 10; noise amp uv*0.003 +
// (1-uv)*0.1/3; s = tanh(sum_h lw[h] (sine uv + noise) + lb). cum[n] holds the running phase of the fundamental (in cycles).
__device__ uint64_t mix64(uint64_t z) {
    z += 0x9E3779B97F4A7C15ull; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
__device__ float gauss(uint64_t seed, uint64_t idx) {
    const uint64_t a = mix64(seed ^ (idx * 2 + 1)), b = mix64(seed ^ (idx * 2 + 2));
    const float u1 = ((a >> 40) + 1.0f) / 16777217.0f, u2 = (b >> 40) / 16777216.0f;
    return sqrtf(-2.0f * logf(u1)) * cospif(2.0f * u2);
}
__global__ void sine_source(float* s, const double* cum, const float* f0, const float* phase, const float* lw, const float* lb,
                            int L, int up, uint64_t seed) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= L) return;
    const float fv = f0[n / up];
    const float uv = fv > 10.0f ? 1.0f : 0.0f;
    const float namp = uv * 0.003f + (1.0f - uv) * (0.1f / 3.0f);
    float acc = lb[0];
    for (int h = 0; h < 9; ++h) {
        const double c = cum[n] * (h + 1);
        const double fr = c - floor(c);
        const float sine = 0.1f * sinf((float) (6.283185307179586 * fr) + phase[h]);
        acc += lw[h] * (sine * uv + namp * gauss(seed, (uint64_t) n * 9 + h));
    }
    s[n] = tanhf(acc);
}

}  // namespace

// ------------------------------------------------------------------ module

struct S3GenFlow::Impl {
    cudaStream_t cs = nullptr;
    cublasHandle_t blas = nullptr;
    std::map<std::string, float*> w;
    std::map<std::string, std::vector<int64_t>> shape;
    std::vector<void*> allocs;
    size_t bytes = 0;
    int prompt_tokens = 0, prompt_frames = 0, frames = 0;
    std::vector<int32_t> prompt;
    // per-call buffers (grown as needed)
    std::map<std::string, std::pair<float*, size_t>> buf;
    float* mu = nullptr;      // [80, F]
    float* spks = nullptr;    // [80]
    float* cond = nullptr;    // [80, F]
    int32_t* ids = nullptr;
    size_t ids_cap = 0;

    ~Impl() {
        for (void* a : allocs) cudaFree(a);
        for (auto& [k, v] : buf) cudaFree(v.first);
        if (ids) cudaFree(ids);
        if (blas) cublasDestroy(blas);
    }
    const float* W(const std::string& name) const {
        auto it = w.find(name);
        return it == w.end() ? nullptr : it->second;
    }
    // A named scratch buffer of at least n floats. Grown with a quarter's headroom, never shrunk: cudaFree waits for the
    // whole device, so beside Pack A in one process (stage 3) a free per call would stall its decode.
    float* B(const std::string& name, size_t n, std::string& err) {
        auto& e = buf[name];
        if (e.second < n) {
            if (e.first) cudaFree(e.first);
            e.first = nullptr; e.second = 0;
            const size_t cap = n + n / 4;
            if (!ck(cudaMalloc(&e.first, cap * 4), "scratch", err)) return nullptr;
            e.second = cap;
        }
        return e.first;
    }
    // y [T, out] = x [T, in] W^T (+ b): nn.Linear with W [out, in]
    bool linear(const float* x, const std::string& name, float* y, int T, int in, int out, std::string& err, bool bias = true) {
        const float* Wt = W(name + ".weight");
        if (!Wt) { err = "nano s3gen: missing " + name + ".weight"; return false; }
        const float one = 1.0f, zero = 0.0f;
        if (!ckb(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, out, T, in, &one, Wt, in, x, in, &zero, y, out), "linear", err)) return false;
        if (bias) {
            const float* b = W(name + ".bias");
            if (!b) { err = "nano s3gen: missing " + name + ".bias"; return false; }
            add_bias_cols<<<nb((long) T * out), 256, 0, cs>>>(y, b, out, (long) T * out);
        }
        return true;
    }
    // y [Cout, Tout] = conv1d(x [Cin, Tin]) with weight [Cout, Cin, K], padding padL (and padR), stride, dilation
    bool conv1d(const float* x, const std::string& name, float* y, int Cin, int Tin, int Cout, int K, int padL, int padR,
                int stride, int dil, int& Tout, std::string& err, bool bias = true) {
        const float* Wt = W(name + ".weight");
        if (!Wt) { err = "nano s3gen: missing " + name + ".weight"; return false; }
        Tout = (Tin + padL + padR - dil * (K - 1) - 1) / stride + 1;
        const float one = 1.0f, zero = 0.0f;
        if (K == 1 && stride == 1 && padL == 0 && padR == 0) {
            if (!ckb(cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, Tout, Cout, Cin, &one, x, Tin, Wt, Cin, &zero, y, Tout), "conv1x1", err)) return false;
        } else {
            float* col = B("col", (size_t) Cin * K * Tout, err);
            if (!col) return false;
            im2col<<<nb((long) Cin * K * Tout), 256, 0, cs>>>(col, x, Cin, Tin, K, Tout, stride, dil, padL);
            if (!ckb(cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, Tout, Cout, Cin * K, &one, col, Tout, Wt, Cin * K, &zero, y, Tout), "conv", err)) return false;
        }
        if (bias) {
            const float* b = W(name + ".bias");
            if (!b) { err = "nano s3gen: missing " + name + ".bias"; return false; }
            add_bias_rows<<<nb((long) Cout * Tout), 256, 0, cs>>>(y, b, Cout, Tout);
        }
        return true;
    }
    // softmax(q k^T * scale) v for H heads of 64 on rows [T, H*64]; out [T, H*64]
    bool attention(const float* q, const float* k, const float* v, float* out, int T, int H, std::string& err) {
        const int D = 64, L = H * D;
        float* S = B("scores", (size_t) H * T * T, err);
        if (!S) return false;
        const float sc = 1.0f / std::sqrt((float) D), one = 1.0f, zero = 0.0f;
        if (!ckb(cublasSgemmStridedBatched(blas, CUBLAS_OP_T, CUBLAS_OP_N, T, T, D, &sc, k, L, D, q, L, D, &zero, S, T,
                                           (long long) T * T, H), "scores", err)) return false;
        softmax_rows<<<H * T, 256, 0, cs>>>(S, T);
        return ckb(cublasSgemmStridedBatched(blas, CUBLAS_OP_N, CUBLAS_OP_N, D, T, T, &one, v, L, D, S, T, (long long) T * T,
                                             &zero, out, L, D, H), "attend", err);
    }
};

std::unique_ptr<S3GenFlow> S3GenFlow::load(const std::string& path, cudaStream_t stream, std::string& err) {
    QFile f;
    if (!read_qnano(path, f, err)) return nullptr;
    std::unique_ptr<S3GenFlow> s(new S3GenFlow());
    s->p_ = std::make_unique<Impl>();
    Impl& m = *s->p_;
    m.cs = stream;
    if (!ckb(cublasCreate(&m.blas), "cublasCreate", err) || !ckb(cublasSetStream(m.blas, stream), "stream", err) ||
        !ckb(cublasSetMathMode(m.blas, CUBLAS_DEFAULT_MATH), "math mode", err))
        return nullptr;
    for (const auto& [name, t] : f.tensors) {
        if (name.rfind("flow.", 0) != 0 && name.rfind("voice.", 0) != 0 && name.rfind("mel2wav.", 0) != 0) continue;
        void* p = nullptr;
        if (!ck(cudaMalloc(&p, t.data.size() * 4), "cudaMalloc", err) ||
            !ck(cudaMemcpy(p, t.data.data(), t.data.size() * 4, cudaMemcpyHostToDevice), "upload", err))
            return nullptr;
        m.allocs.push_back(p);
        m.bytes += t.data.size() * 4;
        m.w[name] = (float*) p;
        m.shape[name] = t.shape;
    }
    const QTensor* pt = f.find("voice.prompt_token");
    const QTensor* pf = f.find("voice.prompt_feat");
    if (!pt || !pf || pf->shape.size() != 2 || pf->shape[1] != 80 || !f.find("voice.embedding")) {
        err = "nano s3gen: the export lacks the voice";
        return nullptr;
    }
    for (float v : pt->data) m.prompt.push_back((int32_t) v);
    m.prompt_tokens = (int) m.prompt.size();
    m.prompt_frames = (int) pf->shape[0];
    // the speaker vector, once: F.normalize(embedding) then the affine layer to 80
    {
        const QTensor* e = f.find("voice.embedding");
        double n2 = 0.0;
        for (float v : e->data) n2 += (double) v * v;
        std::vector<float> en(e->data.size());
        const double inv = 1.0 / std::max(std::sqrt(n2), 1e-12);
        for (size_t i = 0; i < en.size(); ++i) en[i] = (float) (e->data[i] * inv);
        float* d = m.B("spk_in", en.size(), err);
        if (!d || !ck(cudaMemcpy(d, en.data(), en.size() * 4, cudaMemcpyHostToDevice), "spk", err)) return nullptr;
        if (!ck(cudaMalloc((void**) &m.spks, 80 * 4), "spks", err)) return nullptr;
        m.allocs.push_back(m.spks);
        if (!m.linear(d, "flow.spk_embed_affine_layer", m.spks, 1, (int) en.size(), 80, err)) return nullptr;
    }
    if (!ck(cudaStreamSynchronize(stream), "load", err)) return nullptr;
    return s;
}

S3GenFlow::~S3GenFlow() = default;
int S3GenFlow::prompt_tokens() const { return p_->prompt_tokens; }
int S3GenFlow::prompt_frames() const { return p_->prompt_frames; }
size_t S3GenFlow::device_bytes() const { return p_->bytes; }
int S3GenFlow::frames() const { return p_->frames; }

bool S3GenFlow::encode(const std::vector<int32_t>& phrase, std::vector<float>* mu_out, std::vector<float>* h_out, std::string& err) {
    Impl& m = *p_;
    std::vector<int32_t> ids(m.prompt);
    for (int32_t t : phrase) {
        if (t < 0 || t >= 6561) { err = "nano s3gen: a speech token outside the vocabulary"; return false; }
        ids.push_back(t);
    }
    const int T = (int) ids.size(), D = 512, H = 8;
    if ((size_t) T > m.ids_cap) {
        if (m.ids) cudaFree(m.ids);
        m.ids = nullptr;
        if (!ck(cudaMalloc((void**) &m.ids, (size_t) (T + T / 4) * 4), "ids", err)) return false;
        m.ids_cap = (size_t) (T + T / 4);
    }
    if (!ck(cudaMemcpyAsync(m.ids, ids.data(), (size_t) T * 4, cudaMemcpyHostToDevice, m.cs), "ids", err)) return false;
    const int T2 = 2 * T;
    float *x = m.B("ex", (size_t) T2 * D, err), *y = m.B("ey", (size_t) T2 * D, err), *n = m.B("en", (size_t) T2 * D, err),
          *q = m.B("eq", (size_t) T2 * D, err), *k = m.B("ek", (size_t) T2 * D, err), *v = m.B("ev", (size_t) T2 * D, err),
          *qu = m.B("equ", (size_t) T2 * D, err), *qv = m.B("eqv", (size_t) T2 * D, err), *ff = m.B("eff", (size_t) T2 * 2048, err),
          *pe = m.B("epe", (size_t) (2 * T2) * D, err), *pp = m.B("epp", (size_t) (2 * T2) * D, err),
          *ct = m.B("ect", (size_t) D * (T2 + 8), err), *ct2 = m.B("ect2", (size_t) D * (T2 + 8), err);
    if (!x || !y || !n || !q || !k || !v || !qu || !qv || !ff || !pe || !pp || !ct || !ct2) return false;
    float* bd = m.B("ebd", (size_t) H * T2 * (2 * T2 - 1), err);
    if (!bd) return false;
    // input layer: embedding, Linear, LayerNorm, x sqrt(512)
    gather_rows<<<T, 256, 0, m.cs>>>(y, m.W("flow.input_embedding.weight"), m.ids, D);
    auto input_layer = [&](const std::string& pre, float* in, float* out, int TT) -> bool {
        if (!m.linear(in, pre + ".out.0", out, TT, D, D, err)) return false;
        ln_rows<<<TT, 256, 0, m.cs>>>(out, out, m.W(pre + ".out.1.weight"), m.W(pre + ".out.1.bias"), D, 1e-5f);
        scale<<<nb((long) TT * D), 256, 0, m.cs>>>(out, std::sqrt((float) D), (long) TT * D);
        return true;
    };
    auto layer = [&](const std::string& pre, int TT) -> bool {   // a Conformer layer on x [TT, D], positions in pp
        ln_rows<<<TT, 256, 0, m.cs>>>(n, x, m.W(pre + ".norm_mha.weight"), m.W(pre + ".norm_mha.bias"), D, 1e-5f);
        if (!m.linear(n, pre + ".self_attn.linear_q", q, TT, D, D, err) || !m.linear(n, pre + ".self_attn.linear_k", k, TT, D, D, err) ||
            !m.linear(n, pre + ".self_attn.linear_v", v, TT, D, D, err) ||
            !m.linear(pe, pre + ".self_attn.linear_pos", pp, 2 * TT - 1, D, D, err, false))
            return false;
        add_head_bias<<<nb((long) TT * D), 256, 0, m.cs>>>(qu, q, m.W(pre + ".self_attn.pos_bias_u"), D, (long) TT * D);
        add_head_bias<<<nb((long) TT * D), 256, 0, m.cs>>>(qv, q, m.W(pre + ".self_attn.pos_bias_v"), D, (long) TT * D);
        float* S = m.B("scores", (size_t) H * TT * TT, err);
        if (!S) return false;
        const float one = 1.0f, zero = 0.0f;
        if (!ckb(cublasSgemmStridedBatched(m.blas, CUBLAS_OP_T, CUBLAS_OP_N, TT, TT, 64, &one, k, D, 64, qu, D, 64, &zero, S, TT,
                                           (long long) TT * TT, H), "ac", err) ||
            !ckb(cublasSgemmStridedBatched(m.blas, CUBLAS_OP_T, CUBLAS_OP_N, 2 * TT - 1, TT, 64, &one, pp, D, 64, qv, D, 64, &zero, bd,
                                           2 * TT - 1, (long long) TT * (2 * TT - 1), H), "bd", err))
            return false;
        relpos_softmax<<<dim3(TT, H), 256, 0, m.cs>>>(S, bd, TT, 1.0f / 8.0f);
        if (!ckb(cublasSgemmStridedBatched(m.blas, CUBLAS_OP_N, CUBLAS_OP_N, 64, TT, TT, &one, v, D, 64, S, TT, (long long) TT * TT,
                                           &zero, n, D, 64, H), "attend", err))
            return false;
        if (!m.linear(n, pre + ".self_attn.linear_out", y, TT, D, D, err)) return false;
        axpy<<<nb((long) TT * D), 256, 0, m.cs>>>(x, y, 1.0f, (long) TT * D);
        ln_rows<<<TT, 256, 0, m.cs>>>(n, x, m.W(pre + ".norm_ff.weight"), m.W(pre + ".norm_ff.bias"), D, 1e-5f);
        if (!m.linear(n, pre + ".feed_forward.w_1", ff, TT, D, 2048, err)) return false;
        act_inplace<<<nb((long) TT * 2048), 256, 0, m.cs>>>(ff, (long) TT * 2048, 0, 0.0f);
        if (!m.linear(ff, pre + ".feed_forward.w_2", y, TT, 2048, D, err)) return false;
        axpy<<<nb((long) TT * D), 256, 0, m.cs>>>(x, y, 1.0f, (long) TT * D);
        return true;
    };
    const std::string E = "flow.encoder";
    if (!input_layer(E + ".embed", y, x, T)) return false;
    espnet_pos<<<2 * T - 1, 256, 0, m.cs>>>(pe, T, D);
    // pre-lookahead: [D, T]; pad right 3, conv k4, leaky relu (0.01), pad left 2, conv k3, plus the input
    transpose<<<dim3(nb(D, 32), nb(T, 32)), dim3(32, 8), 0, m.cs>>>(ct, x, T, D);
    int To = 0;
    if (!m.conv1d(ct, E + ".pre_lookahead_layer.conv1", ct2, D, T, D, 4, 0, 3, 1, 1, To, err)) return false;
    act_inplace<<<nb((long) D * To), 256, 0, m.cs>>>(ct2, (long) D * To, 2, 0.01f);
    if (!m.conv1d(ct2, E + ".pre_lookahead_layer.conv2", ct, D, To, D, 3, 2, 0, 1, 1, To, err)) return false;
    transpose<<<dim3(nb(T, 32), nb(D, 32)), dim3(32, 8), 0, m.cs>>>(y, ct, D, T);
    axpy<<<nb((long) T * D), 256, 0, m.cs>>>(x, y, 1.0f, (long) T * D);
    for (int l = 0; l < 6; ++l)
        if (!layer(E + ".encoders." + std::to_string(l), T)) return false;
    // up layer: [D, T] -> nearest x2, pad left 4, conv k5 -> [D, 2T]
    transpose<<<dim3(nb(D, 32), nb(T, 32)), dim3(32, 8), 0, m.cs>>>(ct, x, T, D);
    float* upb = m.B("eup", (size_t) D * (T2 + 4), err);
    if (!upb) return false;
    up2_pad<<<nb((long) D * (T2 + 4)), 256, 0, m.cs>>>(upb, ct, D, T, 4);
    if (!m.conv1d(upb, E + ".up_layer.conv", ct2, D, T2 + 4, D, 5, 0, 0, 1, 1, To, err)) return false;
    transpose<<<dim3(nb(T2, 32), nb(D, 32)), dim3(32, 8), 0, m.cs>>>(y, ct2, D, T2);
    if (!input_layer(E + ".up_embed", y, x, T2)) return false;
    espnet_pos<<<2 * T2 - 1, 256, 0, m.cs>>>(pe, T2, D);
    for (int l = 0; l < 4; ++l)
        if (!layer(E + ".up_encoders." + std::to_string(l), T2)) return false;
    ln_rows<<<T2, 256, 0, m.cs>>>(x, x, m.W(E + ".after_norm.weight"), m.W(E + ".after_norm.bias"), D, 1e-5f);
    if (h_out) {
        h_out->resize((size_t) T2 * D);
        if (!ck(cudaMemcpyAsync(h_out->data(), x, h_out->size() * 4, cudaMemcpyDeviceToHost, m.cs), "h", err)) return false;
    }
    // projection to 80: [T2, 80], then mu [80, T2]
    if (!m.linear(x, "flow.encoder_proj", y, T2, D, 80, err)) return false;
    m.mu = m.B("mu", (size_t) 80 * T2, err);
    m.cond = m.B("cond", (size_t) 80 * T2, err);
    if (!m.mu || !m.cond) return false;
    transpose<<<dim3(nb(80, 32), nb(T2, 32)), dim3(32, 8), 0, m.cs>>>(m.mu, y, T2, 80);
    // condition: the prompt mel [prompt_frames, 80] in the first frames (transposed), zeros after
    if (!ck(cudaMemsetAsync(m.cond, 0, (size_t) 80 * T2 * 4, m.cs), "cond", err)) return false;
    float* pfT = m.B("pfT", (size_t) 80 * m.prompt_frames, err);
    if (!pfT) return false;
    transpose<<<dim3(nb(80, 32), nb(m.prompt_frames, 32)), dim3(32, 8), 0, m.cs>>>(pfT, m.W("voice.prompt_feat"), m.prompt_frames, 80);
    if (!ck(cudaMemcpy2DAsync(m.cond, (size_t) T2 * 4, pfT, (size_t) m.prompt_frames * 4, (size_t) std::min(m.prompt_frames, T2) * 4, 80,
                              cudaMemcpyDeviceToDevice, m.cs), "cond copy", err))
        return false;
    m.frames = T2;
    if (mu_out) {
        mu_out->resize((size_t) 80 * T2);
        if (!ck(cudaMemcpyAsync(mu_out->data(), m.mu, mu_out->size() * 4, cudaMemcpyDeviceToHost, m.cs), "mu", err)) return false;
    }
    return ck(cudaStreamSynchronize(m.cs), "encode", err);
}

// the decoder estimator on the device: x [80, F] -> out [80, F]
static bool decoder_forward(S3GenFlow::Impl& m, const float* xin, float t, float r, float* out, std::string& err) {
    const int F = m.frames, Cd = 256, H = 8, L = 512;
    // QE_NANO_DUMP=<dir> (debugging): the first call writes named intermediates there as raw float32 files
    static const char* dump_dir = std::getenv("QE_NANO_DUMP");
    static bool dumped = false;
    const bool dumping = dump_dir != nullptr && *dump_dir && !dumped;
    auto dump = [&](const char* name, const float* d, size_t n) {
        if (!dumping) return;
        std::vector<float> h(n);
        cudaMemcpyAsync(h.data(), d, n * 4, cudaMemcpyDeviceToHost, m.cs);
        cudaStreamSynchronize(m.cs);
        if (FILE* f = std::fopen((std::string(dump_dir) + "/" + name + ".bin").c_str(), "wb")) {
            std::fwrite(h.data(), 4, n, f);
            std::fclose(f);
        }
    };
    const std::string P = "flow.decoder.estimator";
    // time embeddings: t and r through the sinusoid (320) and time_mlp, then mixed
    float *te = m.B("te", 2048, err), *tm = m.B("tm", 1024, err), *temb = m.B("temb", 2048, err), *tmix = m.B("tmix", 1024, err);
    if (!te || !tm || !temb || !tmix) return false;
    for (int which = 0; which < 2; ++which) {
        time_emb<<<1, 256, 0, m.cs>>>(te, which == 0 ? t : r, 320);
        if (!m.linear(te, P + ".time_mlp.linear_1", tm, 1, 320, 1024, err)) return false;
        act_inplace<<<nb(1024), 256, 0, m.cs>>>(tm, 1024, 0, 0.0f);
        if (!m.linear(tm, P + ".time_mlp.linear_2", temb + which * 1024, 1, 1024, 1024, err)) return false;
    }
    if (!m.linear(temb, P + ".time_embed_mixer", tmix, 1, 2048, 1024, err, false)) return false;
    dump("temb_t", temb, 1024);
    dump("temb_mix", tmix, 1024);
    // input: [x | mu | spks | cond] -> [320, F]
    float *a = m.B("da", (size_t) 512 * F, err), *b = m.B("db", (size_t) 512 * F, err), *c = m.B("dc", (size_t) 512 * F, err),
          *skip = m.B("dskip", (size_t) Cd * F, err), *rows = m.B("drows", (size_t) F * Cd, err), *rn = m.B("drn", (size_t) F * Cd, err),
          *q = m.B("dq", (size_t) F * L, err), *k = m.B("dk", (size_t) F * L, err), *v = m.B("dv", (size_t) F * L, err),
          *o = m.B("do", (size_t) F * L, err), *ffb = m.B("dff", (size_t) F * 1024, err), *mlpo = m.B("dmlp", 256, err),
          *tact = m.B("dtact", 1024, err);
    if (!a || !b || !c || !skip || !rows || !rn || !q || !k || !v || !o || !ffb || !mlpo || !tact) return false;
    if (!ck(cudaMemcpyAsync(a, xin, (size_t) 80 * F * 4, cudaMemcpyDeviceToDevice, m.cs), "x", err) ||
        !ck(cudaMemcpyAsync(a + (size_t) 80 * F, m.mu, (size_t) 80 * F * 4, cudaMemcpyDeviceToDevice, m.cs), "mu", err))
        return false;
    fill_cols<<<nb((long) 80 * F), 256, 0, m.cs>>>(a + (size_t) 160 * F, m.spks, 80, F);
    if (!ck(cudaMemcpyAsync(a + (size_t) 240 * F, m.cond, (size_t) 80 * F * 4, cudaMemcpyDeviceToDevice, m.cs), "cond", err)) return false;
    // Mish of the mixed time embedding, shared by every ResNet block's mlp
    if (!ck(cudaMemcpyAsync(tact, tmix, 1024 * 4, cudaMemcpyDeviceToDevice, m.cs), "tact", err)) return false;
    act_inplace<<<nb(1024), 256, 0, m.cs>>>(tact, 1024, 3, 0.0f);
    int To = 0;
    // CausalBlock1D: conv k3 (pad left 2), LayerNorm over channels, Mish
    auto cblock = [&](const std::string& pre, const float* in, float* outb, int Cin) -> bool {
        if (!m.conv1d(in, pre + ".block.0", outb, Cin, F, Cd, 3, 2, 0, 1, 1, To, err)) return false;
        ln_channels_mish<<<nb(F, 128), 128, 0, m.cs>>>(outb, outb, m.W(pre + ".block.2.weight"), m.W(pre + ".block.2.bias"), Cd, F, 1e-5f);
        return true;
    };
    // CausalResnetBlock1D: in [Cin, F] -> out [256, F]
    auto resnet = [&](const std::string& pre, const float* in, float* outb, int Cin) -> bool {
        if (!cblock(pre + ".block1", in, c, Cin)) return false;
        if (!m.linear(tact, pre + ".mlp.1", mlpo, 1, 1024, Cd, err)) return false;
        add_col_vec<<<nb((long) Cd * F), 256, 0, m.cs>>>(c, mlpo, Cd, F);
        if (!cblock(pre + ".block2", c, outb, Cd)) return false;
        if (!m.conv1d(in, pre + ".res_conv", c, Cin, F, Cd, 1, 0, 0, 1, 1, To, err)) return false;
        axpy<<<nb((long) Cd * F), 256, 0, m.cs>>>(outb, c, 1.0f, (long) Cd * F);
        return true;
    };
    // 4 transformer blocks on x [256, F] (in place through rows [F, 256])
    auto tblocks = [&](const std::string& pre, float* xb) -> bool {
        transpose<<<dim3(nb(F, 32), nb(Cd, 32)), dim3(32, 8), 0, m.cs>>>(rows, xb, Cd, F);
        for (int i = 0; i < 4; ++i) {
            const std::string p = pre + "." + std::to_string(i);
            ln_rows<<<F, 256, 0, m.cs>>>(rn, rows, m.W(p + ".norm1.weight"), m.W(p + ".norm1.bias"), Cd, 1e-5f);
            if (!m.linear(rn, p + ".attn1.to_q", q, F, Cd, L, err, false) || !m.linear(rn, p + ".attn1.to_k", k, F, Cd, L, err, false) ||
                !m.linear(rn, p + ".attn1.to_v", v, F, Cd, L, err, false) || !m.attention(q, k, v, o, F, H, err) ||
                !m.linear(o, p + ".attn1.to_out.0", rn, F, L, Cd, err))
                return false;
            axpy<<<nb((long) F * Cd), 256, 0, m.cs>>>(rows, rn, 1.0f, (long) F * Cd);
            ln_rows<<<F, 256, 0, m.cs>>>(rn, rows, m.W(p + ".norm3.weight"), m.W(p + ".norm3.bias"), Cd, 1e-5f);
            if (!m.linear(rn, p + ".ff.net.0.proj", ffb, F, Cd, 1024, err)) return false;
            act_inplace<<<nb((long) F * 1024), 256, 0, m.cs>>>(ffb, (long) F * 1024, 1, 0.0f);
            if (!m.linear(ffb, p + ".ff.net.2", rn, F, 1024, Cd, err)) return false;
            axpy<<<nb((long) F * Cd), 256, 0, m.cs>>>(rows, rn, 1.0f, (long) F * Cd);
        }
        transpose<<<dim3(nb(Cd, 32), nb(F, 32)), dim3(32, 8), 0, m.cs>>>(xb, rows, F, Cd);
        return true;
    };
    // down stage: resnet 320 -> 256, transformers, keep the skip, causal conv k3
    dump("in", a, (size_t) 320 * F);
    if (!resnet(P + ".down_blocks.0.0", a, b, 320)) return false;
    dump("down_res", b, (size_t) Cd * F);
    if (!tblocks(P + ".down_blocks.0.1", b)) return false;
    dump("down_tf", b, (size_t) Cd * F);
    if (!ck(cudaMemcpyAsync(skip, b, (size_t) Cd * F * 4, cudaMemcpyDeviceToDevice, m.cs), "skip", err)) return false;
    if (!m.conv1d(b, P + ".down_blocks.0.2", a, Cd, F, Cd, 3, 2, 0, 1, 1, To, err)) return false;
    // 12 mid stages
    for (int s = 0; s < 12; ++s) {
        const std::string pm = P + ".mid_blocks." + std::to_string(s);
        if (!resnet(pm + ".0", a, b, Cd)) return false;
        if (s == 0) dump("mid0_res", b, (size_t) Cd * F);
        if (!tblocks(pm + ".1", b)) return false;
        if (s == 0) dump("mid0_tf", b, (size_t) Cd * F);
        if (s == 11) dump("mid11_tf", b, (size_t) Cd * F);
        std::swap(a, b);
    }
    // up stage: [x | skip] -> 512, resnet 512 -> 256, transformers, causal conv k3
    concat_rows<<<nb((long) 512 * F), 256, 0, m.cs>>>(b, a, Cd, skip, Cd, F);
    if (!resnet(P + ".up_blocks.0.0", b, a, 512)) return false;
    dump("up_res", a, (size_t) Cd * F);
    if (!tblocks(P + ".up_blocks.0.1", a)) return false;
    dump("up_tf", a, (size_t) Cd * F);
    if (!m.conv1d(a, P + ".up_blocks.0.2", b, Cd, F, Cd, 3, 2, 0, 1, 1, To, err)) return false;
    // final causal block and the 1x1 projection to 80
    if (!cblock(P + ".final_block", b, a, Cd)) return false;
    dump("final_block", a, (size_t) Cd * F);
    if (dumping) dumped = true;
    return m.conv1d(a, P + ".final_proj", out, Cd, F, 80, 1, 0, 0, 1, 1, To, err);
}

bool S3GenFlow::estimate(const std::vector<float>& x, float t, float r, std::vector<float>& dxdt, std::string& err) {
    Impl& m = *p_;
    const size_t n = (size_t) 80 * m.frames;
    if (m.frames == 0 || x.size() != n) { err = "nano s3gen: estimate before encode, or a wrong x size"; return false; }
    float *xd = m.B("est_x", n, err), *od = m.B("est_o", n, err);
    if (!xd || !od || !ck(cudaMemcpyAsync(xd, x.data(), n * 4, cudaMemcpyHostToDevice, m.cs), "x", err)) return false;
    if (!decoder_forward(m, xd, t, r, od, err)) return false;
    dxdt.resize(n);
    if (!ck(cudaMemcpyAsync(dxdt.data(), od, n * 4, cudaMemcpyDeviceToHost, m.cs), "dxdt", err)) return false;
    return ck(cudaStreamSynchronize(m.cs), "estimate", err);
}

bool S3GenFlow::solve(const std::vector<float>& z, std::vector<float>& mel, std::string& err) {
    Impl& m = *p_;
    const int F = m.frames;
    const size_t n = (size_t) 80 * F;
    if (F == 0 || z.size() != n) { err = "nano s3gen: solve before encode, or a wrong noise size"; return false; }
    float *xd = m.B("sol_x", n, err), *od = m.B("sol_o", n, err);
    if (!xd || !od || !ck(cudaMemcpyAsync(xd, z.data(), n * 4, cudaMemcpyHostToDevice, m.cs), "z", err)) return false;
    const float ts[3] = {0.0f, 0.5f, 1.0f};
    for (int s = 0; s < 2; ++s) {
        if (!decoder_forward(m, xd, ts[s], ts[s + 1], od, err)) return false;
        axpy<<<nb((long) n), 256, 0, m.cs>>>(xd, od, ts[s + 1] - ts[s], (long) n);
    }
    const int Fp = F - m.prompt_frames;
    if (Fp <= 0) { err = "nano s3gen: no phrase frames"; return false; }
    mel.resize((size_t) 80 * Fp);
    if (!ck(cudaMemcpy2DAsync(mel.data(), (size_t) Fp * 4, xd + m.prompt_frames, (size_t) F * 4, (size_t) Fp * 4, 80,
                              cudaMemcpyDeviceToHost, m.cs), "mel", err))
        return false;
    return ck(cudaStreamSynchronize(m.cs), "solve", err);
}


bool S3GenFlow::vocode(const std::vector<float>& mel, const std::vector<float>* source, uint64_t seed, std::vector<float>& wav,
                       std::vector<float>* f0_out, std::string& err) {
    Impl& m = *p_;
    if (mel.empty() || mel.size() % 80) { err = "nano s3gen: the mel must be [80, frames]"; return false; }
    const int Tm = (int) (mel.size() / 80), up = 480, L = Tm * up, nF = L / 4 + 1;
    const std::string P = "mel2wav";
    float *x = m.B("hm", mel.size(), err), *a = m.B("ha", (size_t) 512 * Tm, err), *b = m.B("hb", (size_t) 512 * Tm, err),
          *f0 = m.B("hf0", Tm, err), *src = m.B("hsrc", L, err), *sst = m.B("hsst", (size_t) 18 * nF, err);
    if (!x || !a || !b || !f0 || !src || !sst) return false;
    if (!ck(cudaMemcpyAsync(x, mel.data(), mel.size() * 4, cudaMemcpyHostToDevice, m.cs), "mel", err)) return false;
    int To = 0;
    // F0: 5 x (conv k3 pad 1, ELU), then |linear|
    const float* in = x;
    int cin = 80;
    float* bufs[2] = {a, b};
    for (int l = 0; l < 5; ++l) {
        float* o = bufs[l & 1];
        if (!m.conv1d(in, P + ".f0_predictor.condnet." + std::to_string(2 * l), o, cin, Tm, 512, 3, 1, 1, 1, 1, To, err)) return false;
        elu_inplace<<<nb((long) 512 * Tm), 256, 0, m.cs>>>(o, (long) 512 * Tm);
        in = o;
        cin = 512;
    }
    f0_head<<<nb(Tm, 128), 128, 0, m.cs>>>(f0, in, m.W(P + ".f0_predictor.classifier.weight"), m.W(P + ".f0_predictor.classifier.bias"), 512, Tm);
    if (f0_out) {
        f0_out->resize(Tm);
        if (!ck(cudaMemcpyAsync(f0_out->data(), f0, (size_t) Tm * 4, cudaMemcpyDeviceToHost, m.cs), "f0", err)) return false;
    }
    // the source signal
    if (source) {
        if ((int) source->size() != L) { err = "nano s3gen: the source must have 480 samples a frame"; return false; }
        if (!ck(cudaMemcpyAsync(src, source->data(), (size_t) L * 4, cudaMemcpyHostToDevice, m.cs), "source", err)) return false;
    } else {
        // the fundamental's running phase in cycles (double, on the host: one value a sample is cheap next to the convolutions)
        std::vector<float> f0h(Tm);
        if (!ck(cudaMemcpyAsync(f0h.data(), f0, (size_t) Tm * 4, cudaMemcpyDeviceToHost, m.cs), "f0", err) ||
            !ck(cudaStreamSynchronize(m.cs), "f0 sync", err))
            return false;
        std::vector<double> cum(L);
        double c = 0.0;
        for (int n = 0; n < L; ++n) { c += (double) f0h[n / up] / 24000.0; c -= std::floor(c); cum[n] = c; }
        uint64_t st = seed * 0x9E3779B97F4A7C15ull + 1;
        float ph[9];
        ph[0] = 0.0f;
        for (int hh = 1; hh < 9; ++hh) {
            st ^= st << 13; st ^= st >> 7; st ^= st << 17;
            ph[hh] = (float) (((st >> 11) * (1.0 / 9007199254740992.0)) * 6.283185307179586 - 3.141592653589793);
        }
        double* cumd = (double*) m.B("hcum", (size_t) L * 2, err);   // L doubles in a float scratch (256-byte aligned)
        float* phd = m.B("hph", 9, err);
        if (!phd || !cumd) return false;
        if (!ck(cudaMemcpyAsync(cumd, cum.data(), (size_t) L * 8, cudaMemcpyHostToDevice, m.cs), "cum", err) ||
            !ck(cudaMemcpyAsync(phd, ph, 9 * 4, cudaMemcpyHostToDevice, m.cs), "phase", err)) return false;
        sine_source<<<nb(L), 256, 0, m.cs>>>(src, cumd, f0, phd, m.W(P + ".m_source.l_linear.weight"), m.W(P + ".m_source.l_linear.bias"),
                                             L, up, seed);
        if (!ck(cudaStreamSynchronize(m.cs), "source", err)) return false;   // cum is reused by the next call
    }
    stft16<<<nb(nF, 128), 128, 0, m.cs>>>(sst, src, L, nF);
    // decode
    float* h = m.B("hh", (size_t) 512 * Tm, err);
    if (!h || !m.conv1d(x, P + ".conv_pre", h, 80, Tm, 512, 7, 3, 3, 1, 1, To, err)) return false;
    const int rates[3] = {8, 5, 3}, ks[3] = {16, 11, 7}, sk[3] = {7, 7, 11}, rk[3] = {3, 7, 11}, dil[3] = {1, 3, 5};
    const int sdk[3] = {30, 6, 1}, sds[3] = {15, 3, 1}, sdp[3] = {7, 1, 0};
    int C = 512, T = Tm;
    for (int i = 0; i < 3; ++i) {
        const int Co = C / 2;
        const int Tu = (T - 1) * rates[i] - 2 * ((ks[i] - rates[i]) / 2) + ks[i];
        const int Tn = i == 2 ? Tu + 1 : Tu;
        float *u = m.B("hu", (size_t) Co * Tn, err), *si = m.B("hsi", (size_t) Co * Tn, err), *xs = m.B("hxs", (size_t) Co * Tn, err),
              *t1 = m.B("ht1", (size_t) Co * Tn, err), *t2 = m.B("ht2", (size_t) Co * Tn, err), *rb = m.B("hrb", (size_t) Co * Tn, err);
        if (!u || !si || !xs || !t1 || !t2 || !rb) return false;
        act_inplace<<<nb((long) C * T), 256, 0, m.cs>>>(h, (long) C * T, 2, 0.1f);
        const std::string un = P + ".ups." + std::to_string(i);
        float* ut = i == 2 ? t1 : u;
        conv_transpose1d<<<nb((long) Co * Tu), 256, 0, m.cs>>>(ut, h, m.W(un + ".weight"), m.W(un + ".bias"), C, T, Co, ks[i], rates[i],
                                                               (ks[i] - rates[i]) / 2, Tu);
        if (i == 2) reflect_left1<<<nb((long) Co * Tn), 256, 0, m.cs>>>(u, t1, Co, Tu);
        int Ts = 0;
        if (!m.conv1d(sst, P + ".source_downs." + std::to_string(i), si, 18, nF, Co, sdk[i], sdp[i], sdp[i], sds[i], 1, Ts, err)) return false;
        if (Ts != Tn) { err = "nano s3gen: source and upsampled lengths differ (" + std::to_string(Ts) + " vs " + std::to_string(Tn) + ")"; return false; }
        // a ResBlock in place on z [Co, Tn]
        auto resblock = [&](const std::string& pre, float* z, int k) -> bool {
            for (int j = 0; j < 3; ++j) {
                const std::string js = std::to_string(j);
                snake<<<nb((long) Co * Tn), 256, 0, m.cs>>>(t1, z, m.W(pre + ".activations1." + js + ".alpha"), Co, Tn);
                int t_ = 0;
                if (!m.conv1d(t1, pre + ".convs1." + js, t2, Co, Tn, Co, k, (k * dil[j] - dil[j]) / 2, (k * dil[j] - dil[j]) / 2, 1, dil[j], t_, err))
                    return false;
                snake<<<nb((long) Co * Tn), 256, 0, m.cs>>>(t1, t2, m.W(pre + ".activations2." + js + ".alpha"), Co, Tn);
                if (!m.conv1d(t1, pre + ".convs2." + js, t2, Co, Tn, Co, k, (k - 1) / 2, (k - 1) / 2, 1, 1, t_, err)) return false;
                axpy<<<nb((long) Co * Tn), 256, 0, m.cs>>>(z, t2, 1.0f, (long) Co * Tn);
            }
            return true;
        };
        if (!resblock(P + ".source_resblocks." + std::to_string(i), si, sk[i])) return false;
        axpy<<<nb((long) Co * Tn), 256, 0, m.cs>>>(u, si, 1.0f, (long) Co * Tn);
        if (!ck(cudaMemsetAsync(xs, 0, (size_t) Co * Tn * 4, m.cs), "xs", err)) return false;
        for (int j = 0; j < 3; ++j) {
            if (!ck(cudaMemcpyAsync(rb, u, (size_t) Co * Tn * 4, cudaMemcpyDeviceToDevice, m.cs), "rb", err)) return false;
            if (!resblock(P + ".resblocks." + std::to_string(i * 3 + j), rb, rk[j])) return false;
            axpy<<<nb((long) Co * Tn), 256, 0, m.cs>>>(xs, rb, 1.0f / 3.0f, (long) Co * Tn);
        }
        h = m.B(i & 1 ? "hh" : "hh2", (size_t) Co * Tn, err);
        if (!h || !ck(cudaMemcpyAsync(h, xs, (size_t) Co * Tn * 4, cudaMemcpyDeviceToDevice, m.cs), "h", err)) return false;
        C = Co;
        T = Tn;
    }
    act_inplace<<<nb((long) C * T), 256, 0, m.cs>>>(h, (long) C * T, 2, 0.01f);   // F.leaky_relu default slope
    float* post = m.B("hpost", (size_t) 18 * T, err);
    if (!post || !m.conv1d(h, P + ".conv_post", post, C, T, 18, 7, 3, 3, 1, 1, To, err)) return false;
    if (T != nF) { err = "nano s3gen: HiFT frames differ from the source's STFT frames"; return false; }
    float* w = m.B("hwav", L, err);
    if (!w) return false;
    istft16<<<nb(L), 256, 0, m.cs>>>(w, post, nF, L, 0.99f);
    wav.resize(L);
    if (!ck(cudaMemcpyAsync(wav.data(), w, (size_t) L * 4, cudaMemcpyDeviceToHost, m.cs), "wav", err)) return false;
    return ck(cudaStreamSynchronize(m.cs), "vocode", err);
}

}  // namespace qe::nano
