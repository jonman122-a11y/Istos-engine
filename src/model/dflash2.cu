// Qwen4 DFlash 2 reference path. The BF16 checkpoint is used directly. FP32 sums
// and a shared quantized target head keep this implementation independent of a
// specific draft packer. Model contract: RadixArk/Qwen4-35B-A3B-Dflash2.
#include "model/dflash2.hpp"
#include "areas/image/st_file.hpp"
#include "strata/core/native_head.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "util/json.hpp"
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cub/block/block_radix_sort.cuh>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <vector>

namespace qe::model {
namespace {
using Bf = __nv_bfloat16;
constexpr int H = 2048, F = 6144, D = 128, Heads = 16, KV = 256;
constexpr int Vocab = 248320, Mask = 248077, Window = 2048, Block = 8;
constexpr int Groups = H / 16, Rank = 256, Top = 16;
constexpr int Tile = 512;
constexpr int ceil_div(int a, int b) {
    return (a + b - 1) / b;
}
void check(cudaError_t status, const char* label) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(label) + ": " + cudaGetErrorString(status));
}
void blas_check(cublasStatus_t status, const char* label) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(label) + " cublas status " + std::to_string(int(status)));
}
template <class T> struct Device {
    T* ptr = nullptr;
    Device() = default;
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    ~Device() {
        if (ptr)
            cudaFree(ptr);
    }
    void alloc(size_t elements) {
        check(cudaMalloc(reinterpret_cast<void**>(&ptr), elements * sizeof(T)), "draft device allocation");
    }
};
void validate_config(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file || file.tellg() < 1 || file.tellg() > 65536)
        throw std::runtime_error("expected a bounded DFlash 2 config.json");
    file.seekg(0);
    std::string config((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>()), err;
    auto root = qe::json::parse(config, err);
    if (!root)
        throw std::runtime_error(err);
    auto number = [](const json::Value& obj, const char* key, double want) {
        auto* v = obj.get(key);
        if (!v || v->as_double() != want)
            throw std::runtime_error(std::string("incompatible DFlash 2 config: ") + key);
    };
    number(*root, "hidden_size", H);
    number(*root, "vocab_size", Vocab);
    number(*root, "draft_vocab_size", Vocab);
    number(*root, "num_hidden_layers", 5);
    number(*root, "intermediate_size", F);
    number(*root, "num_attention_heads", Heads);
    number(*root, "num_key_value_heads", 2);
    number(*root, "head_dim", D);
    number(*root, "sliding_window", Window);
    number(*root, "rope_theta", 10000000);
    number(*root, "rms_norm_eps", 1e-6);
    auto* causal = root->get("is_causal");
    if (!causal || causal->kind != json::Value::Kind::Bool || !causal->b)
        throw std::runtime_error("expected causal block attention");
    auto* cfg = root->get("dflash_config");
    if (!cfg)
        throw std::runtime_error("missing dflash_config");
    number(*cfg, "block_size", Block);
    number(*cfg, "mask_token_id", Mask);
    number(*cfg, "conv_group_size", 16);
    number(*cfg, "conv_kernel_size", 2);
    number(*cfg, "selector_rank", Rank);
    number(*cfg, "selector_top_k", Top);
    auto* taps = cfg->get("target_layer_ids");
    if (!taps || taps->items.size() != 5)
        throw std::runtime_error("expected five target layer ids");
    for (int i = 0; i < 5; ++i)
        if (taps->items[i].as_int() != 19 + 4 * i)
            throw std::runtime_error("unexpected target layer id");
}
__device__ float warp_sum(float x) {
    for (int shift = 16; shift; shift >>= 1)
        x += __shfl_down_sync(0xffffffff, x, shift);
    return x;
}
template <bool Compensate>
__global__ void cast_bf(const float* x, Bf* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const float value = x[i];
    const Bf high = __float2bfloat16(value);
    out[i] = high;
    if constexpr (Compensate)
        out[n + i] = __float2bfloat16(value - __bfloat162float(high));
}
__global__ void combine_projection(const float* pair, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        out[i] = pair[i] + pair[n + i];
}
// One CTA per row/head. Neox RoPE rotates the first and second halves together.
__global__ void norm(float* x, const Bf* w, float* out, int width, int heads, long long start, bool rope,
                     const int* position = nullptr) {
    int row = blockIdx.x, j = threadIdx.x;
    int off = row * width;
    float sum = 0;
    for (int i = j; i < width; i += blockDim.x)
        sum = fmaf(x[off + i], x[off + i], sum);
    __shared__ float partial[8], scale;
    sum = warp_sum(sum);
    if ((j & 31) == 0)
        partial[j / 32] = sum;
    __syncthreads();
    if (j < 32) {
        float t = j < 8 ? partial[j] : 0;
        t = warp_sum(t);
        if (j == 0)
            scale = rsqrtf(t / width + 1e-6f);
    }
    __syncthreads();
    if (rope) {
        if (j < D / 2) {
            float a = x[off + j] * scale * __bfloat162float(w[j]);
            float b = x[off + j + D / 2] * scale * __bfloat162float(w[j + D / 2]);
            float angle = float((position ? *position : start) + row / heads) * powf(10000000.0f, -float(j) / (D / 2));
            float sn, cs;
            sincosf(angle, &sn, &cs);
            out[off + j] = a * cs - b * sn;
            out[off + j + D / 2] = a * sn + b * cs;
        }
    } else
        for (int i = j; i < width; i += blockDim.x)
            out[off + i] = x[off + i] * scale * __bfloat162float(w[i]);
}
__global__ void convolve(const float* input, const Bf* base, const float* delta, float* out, int side) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i >= H)
        return;
    int b = side * 2 * H + i, g = t * 4 * Groups + side * 2 * Groups + i / 16;
    float value = (__bfloat162float(base[b]) + delta[g]) * input[t * H + i];
    if (t > 0)
        value = fmaf(__bfloat162float(base[b + H]) + delta[g + Groups], input[(t - 1) * H + i], value);
    if (side)
        out[t * H + i] += value;
    else
        out[t * H + i] = value;
}
__global__ void silu_mul(float* g, const float* up, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        g[i] = (g[i] / (1.0f + expf(-g[i]))) * up[i];
}
__global__ void ring_write(const float* key, const float* value, Bf* kr, Bf* vr, long long begin) {
    int r = blockIdx.x, i = threadIdx.x, dest = int((begin + r) % Window) * KV + i;
    kr[dest] = __float2bfloat16(key[r * KV + i]);
    vr[dest] = __float2bfloat16(value[r * KV + i]);
}
// One warp computes each QK dot. History is read from the committed-context
// ring. The 2,048-key window includes the current block row itself.
__global__ void attn_scores(const float* q, const Bf* ctx, const float* kb, float* scores, long long start, int history,
                            int rows, int stride, const int* position) {
    if (position) {
        start = *position;
        history = min(*position, Window);
    }
    int h = blockIdx.y, r = blockIdx.z, lane = threadIdx.x % 32;
    int s = blockIdx.x * 8 + threadIdx.x / 32;
    if (s >= stride)
        return;
    float dot = 0;
    const int query = history + r;
    if (s <= query && query - s < Window) {
        const float* qr = q + (r * Heads + h) * D;
        int kvhead = h / (Heads / 2);
        if (s < history) {
            const Bf* k = ctx + (int((start - history + s) % Window) * 2 + kvhead) * D;
            for (int j = lane; j < D; j += 32)
                dot = fmaf(qr[j], __bfloat162float(k[j]), dot);
        } else {
            const float* k = kb + ((s - history) * 2 + kvhead) * D;
            for (int j = lane; j < D; j += 32)
                dot = fmaf(qr[j], k[j], dot);
        }
        dot = warp_sum(dot) * rsqrtf(float(D));
    } else
        dot = -CUDART_INF_F;
    if (lane == 0)
        scores[(r * Heads + h) * stride + s] = dot;
}
__global__ void attn_softmax(float* scores, int stride) {
    float* row = scores + blockIdx.x * stride;
    const int j = threadIdx.x;
    __shared__ float tmp[256];
    float mx = -CUDART_INF_F;
    for (int i = j; i < stride; i += 256)
        mx = fmaxf(mx, row[i]);
    tmp[j] = mx;
    __syncthreads();
    for (int k = 128; k; k >>= 1) {
        if (j < k)
            tmp[j] = fmaxf(tmp[j], tmp[j + k]);
        __syncthreads();
    }
    mx = tmp[0];
    __syncthreads();
    float sum = 0;
    for (int i = j; i < stride; i += 256) {
        float e = expf(row[i] - mx);
        row[i] = e;
        sum += e;
    }
    tmp[j] = sum;
    __syncthreads();
    for (int k = 128; k; k >>= 1) {
        if (j < k)
            tmp[j] += tmp[j + k];
        __syncthreads();
    }
    float scale = 1.0f / tmp[0];
    for (int i = j; i < stride; i += 256)
        row[i] *= scale;
}
constexpr int AttnTile = 32;
__global__ void attn_values(const Bf* ctx, const float* vb, const float* scores, float* parts, long long start,
                            int history, int stride, int tiles, const int* position) {
    if (position) {
        start = *position;
        history = min(*position, Window);
    }
    int h = blockIdx.y, r = blockIdx.z, tile = blockIdx.x, d = threadIdx.x;
    int at = (r * Heads + h) * stride, kvhead = h / (Heads / 2), last = min(history + r + 1, (tile + 1) * AttnTile);
    float sum = 0;
    for (int j = max(tile * AttnTile, history + r + 1 - Window); j < last; j++) {
        float value = j < history ? __bfloat162float(ctx[(int((start - history + j) % Window) * 2 + kvhead) * D + d])
                                  : vb[((j - history) * 2 + kvhead) * D + d];
        sum = fmaf(scores[at + j], value, sum);
    }
    parts[((r * Heads + h) * tiles + tile) * D + d] = sum;
}
__global__ void combine_attn(const float* parts, float* out, int tiles) {
    int row = blockIdx.x, d = threadIdx.x;
    float sum = 0;
    for (int tile = 0; tile < tiles; tile++)
        sum += parts[(row * tiles + tile) * D + d];
    out[row * D + d] = sum;
}
using Key = unsigned long long;
__global__ void top_tiles(const float* logits, const Key* input, Key* result, int width, int stride, bool stable) {
    using Sort = cub::BlockRadixSort<Key, 128, 4>;
    __shared__ typename Sort::TempStorage storage;
    Key keys[4];
    for (int j = 0; j < 4; j++) {
        int i = blockIdx.x * Tile + threadIdx.x * 4 + j;
        if (i >= width) {
            keys[j] = 0;
            continue;
        }
        if (input) {
            keys[j] = input[blockIdx.y * stride + i];
            continue;
        }
        float v = logits[blockIdx.y * stride + i];
        unsigned u = __float_as_uint(v);
        unsigned hi = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
        keys[j] = isfinite(v) ? (Key(hi) << 32) | (0xffffffffu - unsigned(i)) : 0;
    }
    // Equal scores enter in ascending ID order, also across adjacent merged tiles.
    // CUB's stable radix sort preserves that order without sorting the ID bits.
    Sort(storage).SortDescending(keys, stable ? 32 : 0, 64);
    if (threadIdx.x < 4)
        for (int j = 0; j < 4; j++)
            result[(blockIdx.y * gridDim.x + blockIdx.x) * Top + threadIdx.x * 4 + j] = keys[j];
}
__global__ void select_path(const Key* top, const float* logits, const float* g, const Bf* pred, const Bf* succ,
                            int anchor, int* result, int n, int vocab) {
    int j = threadIdx.x, lane = j % 32, warp = j / 32;
    __shared__ int previous;
    __shared__ float projected[Rank], scores[Top];
    if (j == 0)
        previous = anchor;
    __syncthreads();
    for (int row = 0; row < n; ++row) {
        projected[j] = __bfloat162float(pred[previous * Rank + j]) * g[row * Rank + j];
        __syncthreads();
        for (int candidate = warp; candidate < Top; candidate += 8) {
            int id = int(0xffffffffu - unsigned(top[row * Top + candidate]));
            float sum = 0;
            if (id >= 0 && id < vocab) {
                for (int d = lane; d < Rank; d += 32)
                    sum = fmaf(projected[d], __bfloat162float(succ[id * Rank + d]), sum);
                sum = warp_sum(sum);
                if (!lane)
                    scores[candidate] = logits[row * vocab + id] + sum;
            } else if (!lane)
                scores[candidate] = -CUDART_INF_F;
        }
        __syncthreads();
        if (!j) {
            int best = 0;
            for (int i = 1; i < Top; i++)
                if (scores[i] > scores[best])
                    best = i;
            int id = int(0xffffffffu - unsigned(top[row * Top + best]));
            result[row] = id;
            previous = (id >= 0 && id < vocab) ? id : 0;
        }
        __syncthreads();
    }
}
} // namespace

struct DFlash2::Impl {
    struct Layer {
        const Bf *q = nullptr, *k = nullptr, *v = nullptr, *o = nullptr, *gate = nullptr, *up = nullptr,
                 *down = nullptr;
        const Bf *attn_proj = nullptr, *mlp_proj = nullptr, *attn_base = nullptr, *mlp_base = nullptr;
        const Bf *input_norm = nullptr, *post_norm = nullptr, *qnorm = nullptr, *knorm = nullptr;
        Device<Bf> k_ring, v_ring;
    };
    cudaStream_t stream = nullptr;
    cublasHandle_t blas = nullptr;
    const strata::core::NativeEmbed* embed = nullptr;
    const strata::core::NativeHead* head = nullptr;
    int chunk = 0;
    bool compensate = false;
    // Research only. 1 = interleaved head and score-only sort, 2 = capture
    // the transformer, 4 = keep remainders through the first two layers.
    int tune = 0;
    cudaGraphExec_t graphs[Block][2]{};
    int64_t next = 0;
    Device<Bf> weight, matrix_input;
    const Bf *fc = nullptr, *context_norm = nullptr, *final_norm = nullptr, *selection = nullptr, *pred = nullptr,
             *succ = nullptr;
    std::array<Layer, 5> layers;
    Device<float> join, x, normed, delta, prepared, q, k, v, attention, z, g, u, scores, parts, logits, selector;
    Device<unsigned char> head_q8, head_il;
    Device<Key> top_a, top_b;
    Device<int> ids;
    ~Impl() {
        for (auto& pair : graphs)
            for (auto graph : pair)
                if (graph)
                    cudaGraphExecDestroy(graph);
        if (blas)
            cublasDestroy(blas);
    }

    void load(const std::string& dir) {
        auto root = std::filesystem::u8path(dir);
        validate_config(root / "config.json");
        auto path = root / "model.safetensors";
        qe::image::StFile file;
        std::string error;
        if (!qe::image::read_safetensors(dir + "/model.safetensors", file, error))
            throw std::runtime_error(error);
        uint64_t bytes = file.file_bytes - file.data_offset;
        if (bytes == 0 || bytes % 2 || bytes > (1ULL << 30))
            throw std::runtime_error("invalid Qwen4 drafter weight size");
        // Upload the file tensor-by-tensor with a bounded staging buffer.
        weight.alloc(bytes / 2);
        std::ifstream src(path, std::ios::binary);
        if (!src.seekg(static_cast<std::streamoff>(file.data_offset)))
            throw std::runtime_error("cannot open drafter tensor data");
        std::vector<char> host(8 << 20);
        for (size_t offset = 0; offset < bytes;) {
            size_t part = std::min<size_t>(host.size(), bytes - offset);
            if (!src.read(host.data(), static_cast<std::streamsize>(part)))
                throw std::runtime_error("short read of drafter weights");
            check(cudaMemcpy(reinterpret_cast<char*>(weight.ptr) + offset, host.data(), part, cudaMemcpyHostToDevice),
                  "upload draft weights");
            offset += part;
        }
        auto get = [&](const std::string& name, std::initializer_list<int64_t> dims) -> const Bf* {
            const auto* t = file.find(name);
            if (!t || t->dtype != "BF16" || t->begin % 2 || t->shape != std::vector<int64_t>(dims))
                throw std::runtime_error("wrong or missing BF16 drafter tensor " + name);
            return weight.ptr + t->begin / 2;
        };
        fc = get("fc.weight", {H, 5 * H});
        context_norm = get("hidden_norm.weight", {H});
        final_norm = get("norm.weight", {H});
        selection = get("candidate_selector.hidden_projection.weight", {Rank, H});
        pred = get("candidate_selector.predecessor_codebook", {Vocab, Rank});
        succ = get("candidate_selector.successor_codebook", {Vocab, Rank});
        for (int i = 0; i < 5; i++) {
            std::string p = "layers." + std::to_string(i) + ".";
            Layer& l = layers[i];
            l.q = get(p + "self_attn.q_proj.weight", {H, H});
            l.o = get(p + "self_attn.o_proj.weight", {H, H});
            l.k = get(p + "self_attn.k_proj.weight", {KV, H});
            l.v = get(p + "self_attn.v_proj.weight", {KV, H});
            l.gate = get(p + "mlp.gate_proj.weight", {F, H});
            l.up = get(p + "mlp.up_proj.weight", {F, H});
            l.down = get(p + "mlp.down_proj.weight", {H, F});
            l.attn_proj = get(p + "attention_conv.kernel_projection.weight", {4 * Groups, H});
            l.mlp_proj = get(p + "mlp_conv.kernel_projection.weight", {4 * Groups, H});
            l.attn_base = get(p + "attention_conv.base_kernel", {2, 2, H});
            l.mlp_base = get(p + "mlp_conv.base_kernel", {2, 2, H});
            l.input_norm = get(p + "input_layernorm.weight", {H});
            l.post_norm = get(p + "post_attention_layernorm.weight", {H});
            l.qnorm = get(p + "self_attn.q_norm.weight", {D});
            l.knorm = get(p + "self_attn.k_norm.weight", {D});
            l.k_ring.alloc(Window * KV);
            l.v_ring.alloc(Window * KV);
        }
        const size_t cap = std::max(chunk, Block);
        const char* mode = std::getenv("QE_DFLASH2_COMPENSATE");
        compensate = mode && std::string(mode) == "1";
        if (const char* flags = std::getenv("QE_DFLASH2_TUNE")) {
            if (flags[0] < '0' || flags[0] > '7' || flags[1])
                throw std::runtime_error("expected QE_DFLASH2_TUNE in 0..7");
            tune = flags[0] - '0';
        }
        if ((tune & 4) && !compensate)
            throw std::runtime_error("partial compensation requires QE_DFLASH2_COMPENSATE");
        matrix_input.alloc(cap * 5 * H * (compensate ? 2 : 1));
        // Once the joined taps have been cast, their buffer is free for GEMM
        // results. History projects at most cap x H, draft rows at most Block x F.
        join.alloc(compensate ? std::max(cap * 5 * H, size_t(2 * Block * F)) : cap * 5 * H);
        x.alloc(cap * H);
        normed.alloc(cap * H);
        delta.alloc(Block * 4 * Groups);
        prepared.alloc(Block * H);
        q.alloc(Block * H);
        k.alloc(cap * KV);
        v.alloc(cap * KV);
        attention.alloc(Block * H);
        z.alloc(Block * H);
        g.alloc(Block * F);
        u.alloc(Block * F);
        scores.alloc(Block * Heads * (Window + Block));
        parts.alloc(Block * H * ceil_div(Window + Block, AttnTile));
        logits.alloc((Block - 1) * Vocab);
        selector.alloc(Block * Rank);
        head_q8.alloc(strata::kernels::native_q8_1_bytes(H, Block));
        if (tune & 1)
            head_il.alloc(strata::kernels::native_q8_1_il_bytes(H, Block));
        top_a.alloc((Block - 1) * ceil_div(Vocab, Tile) * Top);
        top_b.alloc((Block - 1) * ceil_div(ceil_div(Vocab, Tile) * Top, Tile) * Top);
        ids.alloc(Block + 1);
        blas_check(cublasCreate(&blas), "create");
        blas_check(cublasSetStream(blas, stream), "set stream");
    }
    bool precise(const Layer& l) const {
        return compensate && (!(tune & 4) || &l < &layers[2]);
    }
    void prepare(const float* input, int width, int rows, bool both) {
        int n = width * rows;
        if (both)
            cast_bf<true><<<ceil_div(n, 256), 256, 0, stream>>>(input, matrix_input.ptr, n);
        else
            cast_bf<false><<<ceil_div(n, 256), 256, 0, stream>>>(input, matrix_input.ptr, n);
    }
    void linear(const Bf* w, int in, int out, int rows, float* dest, bool both) {
        // Row-major W[out,in] and X[rows,in] are column-major W^T and X^T.
        const float one = 1.0f, zero = 0.0f;
        // Stack the rounded inputs and their BF16 remainders as two row groups
        // so they share one weight projection. Recombine before nonlinearities.
        float* result = both ? join.ptr : dest;
        int batch = both ? 2 * rows : rows;
        blas_check(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, out, batch, in, &one, w, CUDA_R_16BF, in,
                                matrix_input.ptr, CUDA_R_16BF, in, &zero, result, CUDA_R_32F, out, CUBLAS_COMPUTE_32F,
                                CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                   "BF16 projection");
        if (both) {
            int n = rows * out;
            combine_projection<<<ceil_div(n, 256), 256, 0, stream>>>(result, dest, n);
        }
    }
    void extend(const float* const taps[5], int rows, int64_t begin) {
        if (begin != next || rows <= 0 || rows > chunk)
            throw std::runtime_error("draft context must extend contiguous committed positions");
        for (int j = 0; j < 5; j++) {
            if (!taps[j])
                throw std::runtime_error("null feature tap");
            check(cudaMemcpy2DAsync(join.ptr + j * H, 5 * H * sizeof(float), taps[j], H * sizeof(float),
                                    H * sizeof(float), rows, cudaMemcpyDeviceToDevice, stream),
                  "copy target taps");
        }
        prepare(join.ptr, 5 * H, rows, compensate);
        linear(fc, 5 * H, H, rows, x.ptr, compensate);
        norm<<<rows, 256, 0, stream>>>(x.ptr, context_norm, normed.ptr, H, 1, 0, false);
        // The leading rows are the high parts, shared by both precision modes.
        prepare(normed.ptr, H, rows, compensate);
        for (auto& l : layers) {
            linear(l.k, H, KV, rows, k.ptr, precise(l));
            linear(l.v, H, KV, rows, v.ptr, precise(l));
            norm<<<rows * 2, 256, 0, stream>>>(k.ptr, l.knorm, k.ptr, D, 2, begin, true);
            ring_write<<<rows, KV, 0, stream>>>(k.ptr, v.ptr, l.k_ring.ptr, l.v_ring.ptr, begin);
        }
        check(cudaGetLastError(), "commit context");
        next += rows;
    }
    void sublayer_input(const Bf* nw, const Bf* dw, const Bf* base, int rows, bool both) {
        norm<<<rows, 256, 0, stream>>>(x.ptr, nw, normed.ptr, H, 1, 0, false);
        prepare(normed.ptr, H, rows, both);
        linear(dw, H, 4 * Groups, rows, delta.ptr, both);
        convolve<<<dim3(H / 256, rows), 256, 0, stream>>>(normed.ptr, base, delta.ptr, prepared.ptr, 0);
        prepare(prepared.ptr, H, rows, both);
    }
    void transformer(int count, int history, const int* position) {
        const int rows = count + 1, stride = history + rows;
        const int tiles = ceil_div(stride, AttnTile);
        for (auto& l : layers) {
            bool both = precise(l);
            sublayer_input(l.input_norm, l.attn_proj, l.attn_base, rows, both);
            linear(l.q, H, H, rows, q.ptr, both);
            linear(l.k, H, KV, rows, k.ptr, both);
            linear(l.v, H, KV, rows, v.ptr, both);
            norm<<<rows * Heads, 256, 0, stream>>>(q.ptr, l.qnorm, q.ptr, D, Heads, next, true, position);
            norm<<<rows * 2, 256, 0, stream>>>(k.ptr, l.knorm, k.ptr, D, 2, next, true, position);
            attn_scores<<<dim3(ceil_div(stride, 8), Heads, rows), 256, 0, stream>>>(
                q.ptr, l.k_ring.ptr, k.ptr, scores.ptr, next, history, rows, stride, position);
            attn_softmax<<<rows * Heads, 256, 0, stream>>>(scores.ptr, stride);
            attn_values<<<dim3(tiles, Heads, rows), D, 0, stream>>>(l.v_ring.ptr, v.ptr, scores.ptr, parts.ptr, next,
                                                                    history, stride, tiles, position);
            combine_attn<<<rows * Heads, D, 0, stream>>>(parts.ptr, attention.ptr, tiles);
            prepare(attention.ptr, H, rows, both);
            linear(l.o, H, H, rows, z.ptr, both);
            convolve<<<dim3(H / 256, rows), 256, 0, stream>>>(z.ptr, l.attn_base, delta.ptr, x.ptr, 1);
            sublayer_input(l.post_norm, l.mlp_proj, l.mlp_base, rows, both);
            linear(l.gate, H, F, rows, g.ptr, both);
            linear(l.up, H, F, rows, u.ptr, both);
            silu_mul<<<ceil_div(rows * F, 256), 256, 0, stream>>>(g.ptr, u.ptr, rows * F);
            prepare(g.ptr, F, rows, both);
            linear(l.down, F, H, rows, z.ptr, both);
            convolve<<<dim3(H / 256, rows), 256, 0, stream>>>(z.ptr, l.mlp_base, delta.ptr, x.ptr, 1);
        }
        norm<<<count, 256, 0, stream>>>(x.ptr + H, final_norm, normed.ptr, H, 1, 0, false);
        const bool full = compensate && !(tune & 4);
        prepare(normed.ptr, H, count, full);
        linear(selection, H, Rank, count, selector.ptr, full);
    }
    void run_transformer(int count) {
        const int history = int(std::min<int64_t>(next, Window));
        if (!(tune & 2))
            return transformer(count, history, nullptr);
        // Position travels with the input IDs on every replay. Masked padding
        // bounds the shapes without changing the absolute sliding window.
        int wide = history > 512;
        auto& exec = graphs[count][wide];
        if (!exec) {
            cudaGraph_t graph{};
            check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "start draft graph");
            try {
                transformer(count, wide ? Window : 512, ids.ptr + Block);
            } catch (...) {
                cudaStreamEndCapture(stream, &graph);
                if (graph)
                    cudaGraphDestroy(graph);
                throw;
            }
            auto ended = cudaStreamEndCapture(stream, &graph);
            if (ended != cudaSuccess || !graph) {
                if (graph)
                    cudaGraphDestroy(graph);
                throw std::runtime_error("failed to capture DFlash transformer");
            }
            auto status = cudaGraphInstantiate(&exec, graph, 0);
            cudaGraphDestroy(graph);
            check(status, "instantiate draft graph");
        }
        check(cudaGraphLaunch(exec, stream), "launch draft graph");
    }
    void draft(int32_t anchor, int count, int32_t* output) {
        if (next < 1 || anchor < 0 || anchor >= Vocab || count < 1 || count >= Block || !output ||
            ((tune & 2) && next > std::numeric_limits<int>::max()))
            throw std::runtime_error("invalid draft anchor, context or width");
        std::array<int, Block + 1> host_ids;
        host_ids.fill(Mask);
        host_ids[0] = anchor;
        host_ids[Block] = (tune & 2) ? int(next) : 0;
        check(cudaMemcpyAsync(ids.ptr, host_ids.data(), sizeof(host_ids), cudaMemcpyHostToDevice, stream),
              "set draft anchor");
        embed->gather_dev(ids.ptr, count + 1, x.ptr, stream);
        run_transformer(count);
        strata::kernels::native_quantize_q8_1(normed.ptr, head_q8.ptr, H, count, stream);
        if ((tune & 1) && strata::kernels::native_mmvq_il_supported(head->type(), count, Vocab)) {
            if (count >= 2)
                strata::kernels::native_q8_1_interleave(head_q8.ptr, head_il.ptr, H, count, stream);
            strata::kernels::native_mmvq_il(head->type(), head->weights(), head_q8.ptr, head_il.ptr, logits.ptr,
                                             H, Vocab, count, stream);
        } else {
            strata::kernels::native_mmvq(head->type(), head->weights(), head_q8.ptr, logits.ptr, H, Vocab, count, stream);
        }
        head->add_lora_rows(normed.ptr, logits.ptr, count, stream);
        int width = Vocab, tile_count = ceil_div(width, Tile);
        top_tiles<<<dim3(tile_count, count), 128, 0, stream>>>(logits.ptr, nullptr, top_a.ptr, width, Vocab, tune & 1);
        Key* in = top_a.ptr;
        Key* out = top_b.ptr;
        while (tile_count > 1) {
            width = tile_count * Top;
            tile_count = ceil_div(width, Tile);
            top_tiles<<<dim3(tile_count, count), 128, 0, stream>>>(nullptr, in, out, width, width, tune & 1);
            std::swap(in, out);
        }
        select_path<<<1, 256, 0, stream>>>(in, logits.ptr, selector.ptr, pred, succ, anchor, ids.ptr, count, Vocab);
        check(cudaGetLastError(), "draft block");
        check(cudaMemcpyAsync(output, ids.ptr, count * sizeof(int), cudaMemcpyDeviceToHost, stream),
              "return proposals");
        check(cudaStreamSynchronize(stream), "finish draft");
        for (int i = 0; i < count; i++)
            if (output[i] < 0 || output[i] >= Vocab)
                throw std::runtime_error("nonfinite draft distribution");
    }
};

DFlash2::DFlash2() : impl_(new Impl()) {}
DFlash2::~DFlash2() = default;
std::unique_ptr<DFlash2> DFlash2::create(const std::string& dir, const strata::core::NativeEmbed* embed,
                                         const strata::core::NativeHead* head, int max_rows, void* stream,
                                         std::string& err) {
    try {
        if (!embed || !embed->bytes() || !head || !head->loaded() || !head->row_bytes() ||
            head->weight_bytes() / head->row_bytes() != Vocab || max_rows <= 0 || max_rows > Window || !stream)
            throw std::runtime_error("Qwen4 target embedding/head, stream or chunk geometry unavailable");
        auto result = std::unique_ptr<DFlash2>(new DFlash2);
        auto& m = *result->impl_;
        m.embed = embed;
        m.head = head;
        m.chunk = max_rows;
        m.stream = static_cast<cudaStream_t>(stream);
        m.load(dir);
        return result;
    } catch (const std::exception& e) {
        err = std::string("DFlash 2: ") + e.what();
        return {};
    }
}
bool DFlash2::extend(const float* const taps[5], int rows, int64_t begin, std::string& err) {
    try {
        impl_->extend(taps, rows, begin);
        return true;
    } catch (const std::exception& e) {
        err = std::string("DFlash 2: ") + e.what();
        return false;
    }
}
bool DFlash2::draft(int32_t anchor, int max_steps, int32_t* output, int& count, std::string& err) {
    count = 0;
    try {
        int steps = std::min(Block - 1, max_steps);
        impl_->draft(anchor, steps, output);
        count = steps;
        return true;
    } catch (const std::exception& e) {
        err = std::string("DFlash 2: ") + e.what();
        return false;
    }
}
void DFlash2::reset() {
    impl_->next = 0;
}
int64_t DFlash2::position() const {
    return impl_->next;
}
int DFlash2::tuning_flags() const {
    return impl_->tune;
}
// Standalone fixture only. extend() leaves the normalized history in normed
// until the next extend or draft. The supplied count is the just-extended chunk.
bool copy_dflash2_fixture_context(const DFlash2& draft, int rows, float* context, bool& compensated, std::string& err) {
    try {
        const auto& m = *draft.impl_;
        if (!context || rows <= 0 || rows > m.chunk || rows > m.next)
            throw std::runtime_error("fixture: invalid context chunk");
        compensated = m.compensate;
        check(cudaMemcpyAsync(context, m.normed.ptr, rows * H * sizeof(float), cudaMemcpyDeviceToHost, m.stream),
              "fixture context");
        check(cudaStreamSynchronize(m.stream), "fixture context copy");
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}
// For the standalone fixture runner, immediately after draft(...,7,...).
// The caller supplies FP32 arrays of 7x2048, 7x256, and 7x248320.
bool copy_dflash2_fixture(const DFlash2& draft, float* normalized, float* projection, float* logits, std::string& err) {
    try {
        const auto& m = *draft.impl_;
        check(cudaMemcpyAsync(normalized, m.normed.ptr, 7 * H * sizeof(float), cudaMemcpyDeviceToHost, m.stream),
              "fixture hidden");
        check(cudaMemcpyAsync(projection, m.selector.ptr, 7 * Rank * sizeof(float), cudaMemcpyDeviceToHost, m.stream),
              "fixture selector");
        check(cudaMemcpyAsync(logits, m.logits.ptr, 7 * Vocab * sizeof(float), cudaMemcpyDeviceToHost, m.stream),
              "fixture logits");
        const int history = int(std::min<int64_t>(m.next, Window));
        const int stride = ((m.tune & 2) ? (history > 512 ? Window : 512) : history) + Block;
        std::vector<float> probabilities(Block * Heads * stride);
        check(cudaMemcpyAsync(probabilities.data(), m.scores.ptr, probabilities.size() * sizeof(float),
                              cudaMemcpyDeviceToHost, m.stream), "fixture attention probabilities");
        check(cudaStreamSynchronize(m.stream), "fixture copy");
        // Inspect actual final-layer softmax support across the heads on synthetic inputs.
        for (int r = 0; r < Block; ++r) {
            const int64_t absolute_query = m.next + r;
            const int64_t expected_first = std::max<int64_t>(0, absolute_query - 2047);
            int64_t first = -1;
            int count = 0;
            for (int j = 0; j < stride; ++j) {
                const int64_t key = m.next - history + j;
                bool positive = false;
                for (int h = 0; h < Heads; ++h) {
                    const float weight = probabilities[(r * Heads + h) * stride + j];
                    if (!std::isfinite(weight) || weight < 0)
                        throw std::runtime_error("fixture: invalid attention probability");
                    positive |= weight > 0;
                }
                if (positive) {
                    if (first < 0) first = key;
                    ++count;
                    if (key < expected_first || key > absolute_query)
                        throw std::runtime_error("fixture: attention weight outside per-query window");
                }
            }
            if (first != expected_first || count != absolute_query - expected_first + 1)
                throw std::runtime_error("fixture: incorrect first visible key or visible count");
        }
        if (m.tune & 1) {
            // Exercise ties within and across tiles, including the final merge.
            // Synthetic fixture only, after the real logits have been copied out.
            std::vector<float> ties(Vocab, -2.f);
            for (int i = 0; i < Vocab; i += 127)
                ties[i] = 1.f;
            check(cudaMemcpyAsync(m.logits.ptr, ties.data(), Vocab * sizeof(float), cudaMemcpyHostToDevice, m.stream),
                  "fixture tie input");
            int width = Vocab, tiles = ceil_div(width, Tile);
            top_tiles<<<tiles, 128, 0, m.stream>>>(m.logits.ptr, nullptr, m.top_a.ptr, width, width, true);
            Key* in = m.top_a.ptr;
            Key* out = m.top_b.ptr;
            while (tiles > 1) {
                width = tiles * Top;
                tiles = ceil_div(width, Tile);
                top_tiles<<<tiles, 128, 0, m.stream>>>(nullptr, in, out, width, width, true);
                std::swap(in, out);
            }
            std::array<Key, Top> winners{};
            check(cudaMemcpyAsync(winners.data(), in, sizeof(winners), cudaMemcpyDeviceToHost, m.stream),
                  "fixture tie output");
            check(cudaStreamSynchronize(m.stream), "fixture tie check");
            for (int j = 0; j < Top; j++)
                if (int(0xffffffffu - unsigned(winners[j])) != j * 127)
                    throw std::runtime_error("fixture: incorrect score tie ordering");
        }
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}
} // namespace qe::model
