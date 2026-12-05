// M7 layers: see ops_layer.hpp. Every step names the trainer's line it follows.
#include <cstring>

#include <fstream>
#include <list>
#include <sstream>

#include "train/ops_layer.hpp"
#include "train/ops_attention.hpp"
#include "train/ops_basic.hpp"
#include "train/ops_dequant.hpp"
#include "train/ops_gdn.hpp"
#include "train/ops_moe.hpp"

namespace qe::train {
namespace {

constexpr int kHc = 4, kEmbd = 2560, kN = kHc * kEmbd, kLow = 320, kExperts = 512, kTopK = 10, kFf = 640;
constexpr float kEps = 1e-6f;

inline unsigned grid(size_t n) { return (unsigned)((n + 255) / 256); }

// top-k of a softmax row by the logits (softmax is monotone): one block per token, k rounds of a block argmax;
// ties go to the lower index.
__global__ void topk_k(const float* logits, int* ids, int E, int K) {
    __shared__ float sv[256];
    __shared__ int si[256];
    __shared__ int chosen[32];
    const int t = blockIdx.x;
    const float* row = logits + (size_t)t * E;
    for (int r = 0; r < K; ++r) {
        float bv = __int_as_float(0xff800000);   // -inf
        int bi = 0x7fffffff;
        for (int j = threadIdx.x; j < E; j += blockDim.x) {
            bool taken = false;
            for (int c = 0; c < r; ++c) taken |= chosen[c] == j;
            float v = row[j];
            if (!taken && (v > bv || (v == bv && j < bi))) { bv = v; bi = j; }
        }
        sv[threadIdx.x] = bv;
        si[threadIdx.x] = bi;
        __syncthreads();
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                float ov = sv[threadIdx.x + s];
                int oi = si[threadIdx.x + s];
                if (ov > sv[threadIdx.x] || (ov == sv[threadIdx.x] && oi < si[threadIdx.x])) {
                    sv[threadIdx.x] = ov; si[threadIdx.x] = oi;
                }
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) { chosen[r] = si[0]; ids[(size_t)t * K + r] = si[0]; }
        __syncthreads();
    }
}

// qg [T, 24, 2, 256] <-> q, gate [T, 24, 256]
__global__ void split_qg_k(const float* qg, float* q, float* g, size_t n) {   // n = T * 24 * 256
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= n) return;
    size_t c = i % 256, th = i / 256;
    q[i] = qg[(th * 2 + 0) * 256 + c];
    g[i] = qg[(th * 2 + 1) * 256 + c];
}

__global__ void join_qg_k(const float* q, const float* g, float* qg, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= n) return;
    size_t c = i % 256, th = i / 256;
    qg[(th * 2 + 0) * 256 + c] = q[i];
    qg[(th * 2 + 1) * 256 + c] = g[i];
}

__global__ void copy_k(const float* a, float* d, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) d[i] = a[i];
}

// out[i] = a[i] + b[i] (accumulate b into a when a == out)
bool acc(float* a, const float* b, size_t n, std::string& err) { return add(a, b, a, n, err); }

bool copy(const float* a, float* d, size_t n, std::string& err) {
    if (n) copy_k<<<grid(n), 256>>>(a, d, n);
    QE_TRAIN_CUDA(cudaGetLastError());
    return true;
}

// A dense weight decoded to float32 (or the F32 tensor itself).
struct Dense {
    const float* p = nullptr;
    DevBuf own;
    int64_t out = 0, in = 0;
    bool quantized = false;
};

bool decode_dense(const PackedTensor& t, Dense& d, std::string& err) {
    d.out = t.out; d.in = t.in; d.quantized = is_quantized(t.qtype);
    if (t.qtype == 0) { d.p = static_cast<const float*>(t.dev); return true; }
    if (!d.own.alloc((size_t)(t.out * t.in), err, false)) return false;
    if (!dequant_rows(t.dev, t.qtype, t.out * t.in, d.own.p, err)) return false;
    d.p = d.own.p;
    return true;
}

// Decoded expert matrices kept across passes, least recently used out first. Each row decodes each used expert twice
// per layer (the forward, then the backward's recompute and backward in one pass: moe_experts_fwdbwd), the decode is
// deterministic, and the cached floats are exactly what a fresh decode of the same bytes writes: a hit changes no result, it only skips the decode. Budget 0
// (the default) keeps nothing. Layers share one cache through the workspace; the key is (layer, expert).
struct ExpertCache {
    struct Entry {
        int64_t key = -1;
        DevBuf g, u, d;
        size_t bytes() const { return (g.n + u.n + d.n) * sizeof(float); }
    };
    size_t budget = 0, used = 0;
    std::list<Entry> lru;                                 // front = most recently used
    std::map<int64_t, std::list<Entry>::iterator> index;
    std::list<Entry> spare;                               // one evicted entry whose buffers the next miss reuses

    // The entry for `key`, decoded through fill(entry) on a miss; null when the entry cannot fit the budget at all
    // (the caller then decodes into its scratch as without a cache) or when the decode failed (failed = true).
    // `need` = the entry's bytes once decoded.
    template <class Fill>
    Entry* get(int64_t key, size_t need, Fill fill, bool& failed) {
        failed = false;
        auto it = index.find(key);
        if (it != index.end()) {
            lru.splice(lru.begin(), lru, it->second);
            return &lru.front();
        }
        if (budget == 0 || need > budget) return nullptr;
        while (used + need > budget && !lru.empty()) {
            index.erase(lru.back().key);
            used -= lru.back().bytes();
            if (spare.empty()) spare.splice(spare.begin(), lru, std::prev(lru.end()));
            else lru.pop_back();
        }
        if (spare.empty()) spare.emplace_back();
        lru.splice(lru.begin(), spare, spare.begin());
        Entry& e = lru.front();
        e.key = key;
        if (!fill(e)) {
            lru.pop_front();   // a half-decoded entry must never be served
            failed = true;
            return nullptr;
        }
        index[key] = lru.begin();
        used += e.bytes();
        return &e;
    }
};

// Routed experts from the packed stacks: expert e's slice of gate, up, down decoded into one scratch each, or served
// from the shared cache when it has a budget.
struct PackedExperts : ExpertWeights {
    const PackedTensor *gate = nullptr, *up = nullptr, *down = nullptr;
    DevBuf g, u, d;
    int layer = 0;
    ExpertCache* cache = nullptr;
    bool slice(const PackedTensor& t, int e, DevBuf& out, std::string& err) {
        int vals = 0, bytes = 0;
        if (!dequant_block_geometry(t.qtype, vals, bytes)) { err = "experts: unsupported type " + std::to_string(t.qtype); return false; }
        const int64_t n = t.out * t.in;
        const size_t per = (size_t)(n / vals) * bytes;
        if (out.n != (size_t)n && !out.alloc((size_t)n, err, false)) return false;
        return dequant_rows(static_cast<const uint8_t*>(t.dev) + per * (size_t)e, t.qtype, n, out.p, err);
    }
    bool get(int e, const float** pg, const float** pu, const float** pd, std::string& err) override {
        if (cache && cache->budget > 0) {
            const size_t need = (size_t)(gate->out * gate->in + up->out * up->in + down->out * down->in) * sizeof(float);
            bool failed = false;
            ExpertCache::Entry* hit = cache->get(
                (int64_t)layer * kExperts + e, need,
                [&](ExpertCache::Entry& en) {
                    return slice(*gate, e, en.g, err) && slice(*up, e, en.u, err) && slice(*down, e, en.d, err);
                },
                failed);
            if (failed) return false;
            if (hit) { *pg = hit->g.p; *pu = hit->u.p; *pd = hit->d.p; return true; }
        }
        if (!slice(*gate, e, g, err) || !slice(*up, e, u, err) || !slice(*down, e, d, err)) return false;
        *pg = g.p; *pu = u.p; *pd = d.p;
        return true;
    }
};

}  // namespace

bool is_quantized(int qtype) { return qtype != 0 && qtype != 1 && qtype != 30; }

// ---------------------------------------------------------------- the layer

struct LayerWorkspace {
    std::map<std::string, DevBuf> buf;   // activations (forward with saves) and scratch, grown on demand
    AttnWs attn;
    GdnWs gdn;
    MoeState moe;
    DevInts ids_scratch;
    ExpertCache experts;   // decoded routed experts shared by the layers (budget 0: off)
};

std::shared_ptr<LayerWorkspace> make_layer_workspace() { return std::make_shared<LayerWorkspace>(); }

void set_expert_cache_budget(LayerWorkspace& ws, size_t bytes) {
    ExpertCache& c = ws.experts;
    c.budget = bytes;
    while (c.used > bytes && !c.lru.empty()) {   // a smaller budget drops the oldest entries now
        c.used -= c.lru.back().bytes();
        c.index.erase(c.lru.back().key);
        c.lru.pop_back();
    }
    if (bytes == 0) c.spare.clear();
}

struct TrainLayer::Impl {
    std::shared_ptr<LayerWorkspace> ws;
    std::map<std::string, DevBuf>& buf;
    AttnWs& attn;
    GdnWs& gdn;
    MoeState& moe;
    DevInts& ids_scratch;
    TensorSet t;
    std::map<std::string, Dense> w;
    PackedExperts experts;

    explicit Impl(std::shared_ptr<LayerWorkspace> s)
        : ws(s ? std::move(s) : make_layer_workspace()), buf(ws->buf), attn(ws->attn), gdn(ws->gdn), moe(ws->moe),
          ids_scratch(ws->ids_scratch) {}

    float* B(const std::string& name, size_t n, std::string& err) {
        DevBuf& b = buf[name];
        if (b.n < n && !b.alloc(n, err, false)) return nullptr;
        return b.p;
    }
    const Dense& W(const std::string& n) { return w.at(n); }

    // y = x W^T with the trainer's lin(): Q8_1 rounding of the input when the weight is quantized.
    bool lin(Blas& b, const float* x, const std::string& name, float* y, int rows, std::string& err) {
        const Dense& d = W(name);
        const float* in = x;
        if (d.quantized) {
            float* xq = B("lin.xq", (size_t)rows * d.in, err);
            if (!xq || !copy(x, xq, (size_t)rows * d.in, err) || !q8_1_round(xq, (size_t)rows * d.in, err)) return false;
            in = xq;
        }
        return linear_fwd(b, in, d.p, y, rows, (int)d.in, (int)d.out, err);
    }
    // dx (+)= dy W (straight-through: the gradient goes to the unrounded input)
    bool lin_bwd(Blas& b, const float* dy, const std::string& name, float* dx, int rows, bool accumulate, std::string& err) {
        const Dense& d = W(name);
        return linear_bwd(b, dy, d.p, dx, rows, (int)d.in, (int)d.out, err, accumulate);
    }

    // hyper-connection read (Layer.hc): xn = rms(x), gate = up(silu(down(xn) / 4)), m = mean_h xn sigmoid(gate),
    // inject = inject(xn). Saves xn, a, g under the prefix.
    bool hc_fwd(Blas& b, const std::string& which, const float* x, int T, float* m, float* inject, std::string& err) {
        float* xn = B(which + ".xn", (size_t)T * kN, err);
        float* a = B(which + ".a", (size_t)T * kLow, err);
        float* s = B(which + ".s", (size_t)T * kLow, err);
        float* g = B(which + ".g", (size_t)T * kN, err);
        if (!xn || !a || !s || !g) return false;
        return rmsnorm_fwd(x, W("hc_" + which + "_norm").p, xn, T * kHc, kEmbd, kHc, kEps, err) &&
               lin(b, xn, "hc_" + which + "_down", a, T, err) && silu_fwd(a, s, (size_t)T * kLow, 0.25f, err) &&
               lin(b, s, "hc_" + which + "_up", g, T, err) && hc_mix_fwd(xn, g, m, T, kHc, kEmbd, err) &&
               lin(b, xn, "hc_" + which + "_inject", inject, T, err);
    }
    // dx (accumulated into dx) from dm [T, 2560] and dinject [T, 4]
    bool hc_bwd(Blas& b, const std::string& which, const float* x, const float* dm, const float* dinject, int T,
                float* dx, std::string& err) {
        float* xn = buf[which + ".xn"].p;
        float* a = buf[which + ".a"].p;
        float* g = buf[which + ".g"].p;
        float* dxn = B("hc.dxn", (size_t)T * kN, err);
        float* dg = B("hc.dg", (size_t)T * kN, err);
        float* ds = B("hc.ds", (size_t)T * kLow, err);
        float* da = B("hc.da", (size_t)T * kLow, err);
        float* dxr = B("hc.dxr", (size_t)T * kN, err);
        if (!dxn || !dg || !ds || !da || !dxr) return false;
        return hc_mix_bwd(xn, g, dm, dxn, dg, T, kHc, kEmbd, err) &&
               lin_bwd(b, dg, "hc_" + which + "_up", ds, T, false, err) &&
               silu_bwd(a, ds, da, (size_t)T * kLow, 0.25f, err) &&
               lin_bwd(b, da, "hc_" + which + "_down", dxn, T, true, err) &&
               lin_bwd(b, dinject, "hc_" + which + "_inject", dxn, T, true, err) &&
               rmsnorm_bwd(x, W("hc_" + which + "_norm").p, dxn, dxr, T * kHc, kEmbd, kHc, kEps, err) &&
               acc(dx, dxr, (size_t)T * kN, err);
    }
};

TrainLayer::TrainLayer(int layer, const TensorSet& tensors, std::shared_ptr<LayerWorkspace> ws)
    : layer_(layer), m_(new Impl(std::move(ws))) {
    m_->t = tensors;
    m_->experts.layer = layer;
    m_->experts.cache = &m_->ws->experts;
}
TrainLayer::~TrainLayer() = default;

bool TrainLayer::decode(std::string& err) {
    for (const auto& kv : m_->t) {
        if (kv.second.count != 1) continue;   // routed experts stay packed
        if (!decode_dense(kv.second, m_->w[kv.first], err)) { err = kv.first + ": " + err; return false; }
    }
    auto find = [&](const char* n) -> const PackedTensor* {
        auto it = m_->t.find(n);
        return it == m_->t.end() ? nullptr : &it->second;
    };
    m_->experts.gate = find("ffn_gate_exps");
    m_->experts.up = find("ffn_up_exps");
    m_->experts.down = find("ffn_down_exps");
    if (!m_->experts.gate || !m_->experts.up || !m_->experts.down) { err = "layer: routed experts missing"; return false; }
    return true;
}

void TrainLayer::release() { m_->w.clear(); m_->buf.clear(); }

bool TrainLayer::forward(Blas& b, const float* r_in, float* r_out, int T, int* routes, bool choose, std::string& err) {
    return forward_impl(b, r_in, r_out, T, routes, choose, false, err);
}

bool TrainLayer::forward_impl(Blas& b, const float* r_in, float* r_out, int T, int* routes, bool choose,
                              bool defer_experts, std::string& err) {
    Impl& m = *m_;
    const size_t TN = (size_t)T * kN, TE = (size_t)T * kEmbd;
    float* m1 = m.B("m1", TE, err);
    float* inj1 = m.B("inj1", (size_t)T * kHc, err);
    float* o = m.B("o", TE, err);
    float* r1 = m.B("r1", TN, err);
    if (!m1 || !inj1 || !o || !r1) return false;
    // -- mixer read
    if (!m.hc_fwd(b, "attn", r_in, T, m1, inj1, err)) return false;
    if (attention()) {   // Layer.attention
        float* qg = m.B("qg", (size_t)T * 12288, err);
        float* q = m.B("q", (size_t)T * 6144, err);
        float* gt = m.B("gate", (size_t)T * 6144, err);
        float* k = m.B("k", (size_t)T * 512, err);
        float* v = m.B("v", (size_t)T * 512, err);
        float* core = m.B("core", (size_t)T * 6144, err);
        if (!qg || !q || !gt || !k || !v || !core) return false;
        if (!m.lin(b, m1, "attn_q", qg, T, err) || !m.lin(b, m1, "attn_k", k, T, err) || !m.lin(b, m1, "attn_v", v, T, err))
            return false;
        split_qg_k<<<grid((size_t)T * 6144), 256>>>(qg, q, gt, (size_t)T * 6144);
        QE_TRAIN_CUDA(cudaGetLastError());
        if (!attention_fwd(b, m.attn, q, gt, k, v, m.W("attn_q_norm").p, m.W("attn_k_norm").p, T, 0, core, err)) return false;
        if (!m.lin(b, core, "attn_output", o, T, err)) return false;
    } else {             // RecurrentLayer.attention
        float* raw = m.B("raw", (size_t)T * kGdnQkv, err);
        float* z = m.B("z", (size_t)T * 6144, err);
        float* bl = m.B("blin", (size_t)T * 48, err);
        float* al = m.B("alin", (size_t)T * 48, err);
        float* beta = m.B("beta", (size_t)T * 48, err);
        float* decay = m.B("decay", (size_t)T * 48, err);
        float* core = m.B("core", (size_t)T * 6144, err);
        if (!raw || !z || !bl || !al || !beta || !decay || !core) return false;
        if (!m.lin(b, m1, "attn_qkv", raw, T, err) || !m.lin(b, m1, "attn_gate", z, T, err) ||
            !m.lin(b, m1, "ssm_beta", bl, T, err) || !m.lin(b, m1, "ssm_alpha", al, T, err))
            return false;
        if (!gdn_gates_fwd(bl, al, m.W("ssm_dt.bias").p, m.W("ssm_a").p, beta, decay, T, err)) return false;
        if (!m.gdn.alloc(T, err)) return false;
        if (!gdn_core_fwd(m.gdn, raw, z, beta, decay, m.W("ssm_conv1d").p, m.W("ssm_norm").p, core, T, err)) return false;
        if (!m.lin(b, core, "ssm_out", o, T, err)) return false;
    }
    if (!combine_fwd(r_in, o, inj1, r1, T, kHc, kEmbd, err)) return false;
    // -- FFN read
    float* m2 = m.B("m2", TE, err);
    float* inj2 = m.B("inj2", (size_t)T * kHc, err);
    float* logits = m.B("rlogits", (size_t)T * kExperts, err);
    float* wts = m.B("rw", (size_t)T * kTopK, err);
    float* ye = m.B("ye", TE, err);
    float* sg = m.B("sg", (size_t)T * kFf, err);
    float* su = m.B("su", (size_t)T * kFf, err);
    float* sh = m.B("sh", (size_t)T * kFf, err);
    float* sd = m.B("sd", TE, err);
    float* sgate = m.B("sgate", (size_t)T, err);
    float* y2 = m.B("y2", TE, err);
    if (!m2 || !inj2 || !logits || !wts || !ye || !sg || !su || !sh || !sd || !sgate || !y2) return false;
    if (!m.hc_fwd(b, "ffn", r1, T, m2, inj2, err)) return false;
    // DeepMixin.experts: ids from the probabilities (or given), weights gathered from the live probabilities
    if (!m.lin(b, m2, "ffn_gate_inp", logits, T, err)) return false;
    if (choose) {
        topk_k<<<T, 256>>>(logits, routes, kExperts, kTopK);
        QE_TRAIN_CUDA(cudaGetLastError());
    }
    if (!moe_router_fwd(logits, routes, wts, T, kExperts, kTopK, err)) return false;
    if (!defer_experts && !moe_experts_fwd(b, m.experts, m2, routes, wts, ye, T, kEmbd, kFf, kTopK, m.moe, err))
        return false;
    // shared expert: lin(silu(lin(x, gate_shexp)) * lin(x, up_shexp), down_shexp) * sigmoid(lin(x, gate_inp_shexp))
    if (!m.lin(b, m2, "ffn_gate_shexp", sg, T, err) || !m.lin(b, m2, "ffn_up_shexp", su, T, err) ||
        !swiglu_fwd(sg, su, sh, (size_t)T * kFf, err) || !m.lin(b, sh, "ffn_down_shexp", sd, T, err) ||
        !m.lin(b, m2, "ffn_gate_inp_shexp", sgate, T, err) || !sigmoid_mul_fwd(sd, sgate, y2, TE, kEmbd, err))
        return false;
    if (defer_experts) return true;
    if (!acc(y2, ye, TE, err)) return false;
    return combine_fwd(r1, y2, inj2, r_out, T, kHc, kEmbd, err);
}

bool TrainLayer::backward(Blas& b, const float* r_in, const float* dr_out, float* dr_in, int T, const int* routes,
                          std::string& err) {
    Impl& m = *m_;
    const size_t TN = (size_t)T * kN, TE = (size_t)T * kEmbd;
    // recompute the saved activations up to the routed experts (r_out itself is not needed)
    if (!forward_impl(b, r_in, nullptr, T, const_cast<int*>(routes), false, true, err)) return false;
    float* r1 = m.buf["r1"].p;
    float* dr1 = m.B("dr1", TN, err);
    float* dy2 = m.B("dy2", TE, err);
    float* dinj2 = m.B("dinj2", (size_t)T * kHc, err);
    float* dm2 = m.B("dm2", TE, err);
    float* dsd = m.B("dsd", TE, err);
    float* dsgate = m.B("dsgate", (size_t)T, err);
    float* dsh = m.B("dsh", (size_t)T * kFf, err);
    float* dsg = m.B("dsg", (size_t)T * kFf, err);
    float* dsu = m.B("dsu", (size_t)T * kFf, err);
    float* dme = m.B("dme", TE, err);
    float* dw = m.B("dw", (size_t)T * kTopK, err);
    float* dlog = m.B("dlog", (size_t)T * kExperts, err);
    if (!dr1 || !dy2 || !dinj2 || !dm2 || !dsd || !dsgate || !dsh || !dsg || !dsu || !dme || !dw || !dlog) return false;
    // second write: r_out = r1 + y2 * s(inj2). dy2 first (it needs no y2); dinj2 once y2 is complete below.
    if (!copy(dr_out, dr1, TN, err)) return false;
    if (!combine_bwd(nullptr, m.buf["inj2"].p, dr_out, dy2, nullptr, T, kHc, kEmbd, err)) return false;
    // shared expert
    if (!sigmoid_mul_bwd(m.buf["sd"].p, m.buf["sgate"].p, dy2, dsd, dsgate, TE, kEmbd, err)) return false;
    if (!m.lin_bwd(b, dsd, "ffn_down_shexp", dsh, T, false, err)) return false;
    if (!swiglu_bwd(m.buf["sg"].p, m.buf["su"].p, dsh, dsg, dsu, (size_t)T * kFf, err)) return false;
    if (!m.lin_bwd(b, dsg, "ffn_gate_shexp", dm2, T, false, err) || !m.lin_bwd(b, dsu, "ffn_up_shexp", dm2, T, true, err) ||
        !m.lin_bwd(b, dsgate, "ffn_gate_inp_shexp", dm2, T, true, err))
        return false;
    // routed experts, forward and backward in one pass (each expert fetched once); then y2 = shared + routed as
    // the forward has it, and dinj2 from it
    float* ye = m.buf["ye"].p;
    float* y2 = m.buf["y2"].p;
    if (!moe_experts_fwdbwd(b, m.experts, m.buf["m2"].p, routes, m.buf["rw"].p, dy2, ye, dme, dw, T, kEmbd, kFf,
                            kTopK, m.moe, err))
        return false;
    if (!acc(y2, ye, TE, err)) return false;
    if (!combine_bwd(y2, m.buf["inj2"].p, dr_out, nullptr, dinj2, T, kHc, kEmbd, err)) return false;
    // router
    if (!acc(dm2, dme, TE, err)) return false;
    if (!moe_router_bwd(m.buf["rlogits"].p, routes, dw, dlog, T, kExperts, kTopK, err)) return false;
    if (!m.lin_bwd(b, dlog, "ffn_gate_inp", dm2, T, true, err)) return false;
    // second read
    if (!m.hc_bwd(b, "ffn", r1, dm2, dinj2, T, dr1, err)) return false;
    // first write: r1 = r_in + o * s(inj1)
    float* dout_ = m.B("do", TE, err);
    float* dinj1 = m.B("dinj1", (size_t)T * kHc, err);
    float* dm1 = m.B("dm1", TE, err);
    if (!dout_ || !dinj1 || !dm1) return false;
    if (!combine_bwd(m.buf["o"].p, m.buf["inj1"].p, dr1, dout_, dinj1, T, kHc, kEmbd, err)) return false;
    if (!copy(dr1, dr_in, TN, err)) return false;
    float* dcore = m.B("dcore", (size_t)T * 6144, err);
    if (!dcore) return false;
    if (attention()) {
        float* dq = m.B("dq", (size_t)T * 6144, err);
        float* dg = m.B("dgt", (size_t)T * 6144, err);
        float* dk = m.B("dk", (size_t)T * 512, err);
        float* dv = m.B("dv", (size_t)T * 512, err);
        float* dqg = m.B("dqg", (size_t)T * 12288, err);
        if (!dq || !dg || !dk || !dv || !dqg) return false;
        if (!m.lin_bwd(b, dout_, "attn_output", dcore, T, false, err)) return false;
        if (!attention_bwd(b, m.attn, m.buf["q"].p, m.buf["gate"].p, m.buf["k"].p, m.W("attn_q_norm").p,
                           m.W("attn_k_norm").p, dcore, dq, dg, dk, dv, err))
            return false;
        join_qg_k<<<grid((size_t)T * 6144), 256>>>(dq, dg, dqg, (size_t)T * 6144);
        QE_TRAIN_CUDA(cudaGetLastError());
        if (!m.lin_bwd(b, dqg, "attn_q", dm1, T, false, err) || !m.lin_bwd(b, dk, "attn_k", dm1, T, true, err) ||
            !m.lin_bwd(b, dv, "attn_v", dm1, T, true, err))
            return false;
    } else {
        float* draw = m.B("draw", (size_t)T * kGdnQkv, err);
        float* dz = m.B("dz", (size_t)T * 6144, err);
        float* dbeta = m.B("dbeta", (size_t)T * 48, err);
        float* ddecay = m.B("ddecay", (size_t)T * 48, err);
        float* dbl = m.B("dbl", (size_t)T * 48, err);
        float* dal = m.B("dal", (size_t)T * 48, err);
        if (!draw || !dz || !dbeta || !ddecay || !dbl || !dal) return false;
        if (!m.lin_bwd(b, dout_, "ssm_out", dcore, T, false, err)) return false;
        if (!gdn_core_bwd(m.gdn, m.buf["raw"].p, m.buf["z"].p, m.buf["beta"].p, m.buf["decay"].p, m.W("ssm_conv1d").p,
                          m.W("ssm_norm").p, dcore, draw, dz, dbeta, ddecay, T, err))
            return false;
        if (!gdn_gates_bwd(m.buf["blin"].p, m.buf["alin"].p, m.W("ssm_dt.bias").p, m.W("ssm_a").p, dbeta, ddecay, dbl,
                           dal, T, err))
            return false;
        if (!m.lin_bwd(b, draw, "attn_qkv", dm1, T, false, err) || !m.lin_bwd(b, dz, "attn_gate", dm1, T, true, err) ||
            !m.lin_bwd(b, dbl, "ssm_beta", dm1, T, true, err) || !m.lin_bwd(b, dal, "ssm_alpha", dm1, T, true, err))
            return false;
    }
    return m.hc_bwd(b, "attn", r_in, dm1, dinj1, T, dr_in, err);
}

// ---------------------------------------------------------------- the head

struct TrainHead::Impl {
    TensorSet t;
    Dense norm, down, up;
    std::map<std::string, DevBuf> buf;
    DevBuf full;   // the whole decoded output matrix when keep_output is on (survives release())
    bool full_ok = false;
    float* B(const std::string& name, size_t n, std::string& err) {
        DevBuf& b = buf[name];
        if (b.n < n && !b.alloc(n, err, false)) return nullptr;
        return b.p;
    }
};

TrainHead::TrainHead(const TensorSet& tensors) : m_(new Impl) { m_->t = tensors; }
TrainHead::~TrainHead() = default;

int TrainHead::vocab() const { return (int)m_->t.at("output").out; }

bool TrainHead::decode(std::string& err) {
    return decode_dense(m_->t.at("output_hc_norm"), m_->norm, err) &&
           decode_dense(m_->t.at("output_hc_down"), m_->down, err) && decode_dense(m_->t.at("output_hc_up"), m_->up, err);
}

void TrainHead::release() { m_->buf.clear(); }

// The output matrix decoded once, in the same blocks the per-pass path decodes (each block from the same bytes with
// the same call, so every row holds the same floats); kept until the head is destroyed.
const float* TrainHead::output_matrix(std::string& err) {
    Impl& m = *m_;
    if (m.full_ok) return m.full.p;
    const PackedTensor& out = m.t.at("output");
    int vals = 0, bytes = 0;
    if (!dequant_block_geometry(out.qtype, vals, bytes)) { err = "head: output type"; return nullptr; }
    const size_t row_bytes = (size_t)(out.in / vals) * bytes;
    const int V = (int)out.out;
    if (m.full.n != (size_t)V * kEmbd && !m.full.alloc((size_t)V * kEmbd, err, false)) return nullptr;
    for (int r0 = 0; r0 < V; r0 += block_rows) {
        const int rows = std::min(block_rows, V - r0);
        if (!dequant_rows(static_cast<const uint8_t*>(out.dev) + row_bytes * (size_t)r0, out.qtype, (int64_t)rows * kEmbd,
                          m.full.p + (size_t)r0 * kEmbd, err))
            return nullptr;
    }
    m.full_ok = true;
    return m.full.p;
}

// Layer.head: z = rms(r) n; low = silu(z_flat down^T / 4); h = mean_h z sigmoid(low up^T); logits = q8(h) out^T
// The hidden part: z, a, s, g, h saved, hq = q8(h[lo:lo+n]). The backward needs only these, not the logits.
bool TrainHead::hidden(Blas& b, const float* r, int T, int lo, int n, std::string& err) {
    Impl& m = *m_;
    float* z = m.B("z", (size_t)T * kN, err);
    float* a = m.B("a", (size_t)T * kLow, err);
    float* s = m.B("s", (size_t)T * kLow, err);
    float* g = m.B("g", (size_t)T * kN, err);
    float* h = m.B("h", (size_t)T * kEmbd, err);
    float* hq = m.B("hq", (size_t)n * kEmbd, err);
    if (!z || !a || !s || !g || !h || !hq) return false;
    if (!rmsnorm_fwd(r, m.norm.p, z, T * kHc, kEmbd, kHc, kEps, err) ||
        !linear_fwd(b, z, m.down.p, a, T, kN, kLow, err) || !silu_fwd(a, s, (size_t)T * kLow, 0.25f, err) ||
        !linear_fwd(b, s, m.up.p, g, T, kLow, kN, err) || !hc_mix_fwd(z, g, h, T, kHc, kEmbd, err))
        return false;
    return copy(h + (size_t)lo * kEmbd, hq, (size_t)n * kEmbd, err) && q8_1_round(hq, (size_t)n * kEmbd, err);
}

bool TrainHead::forward(Blas& b, const float* r, int T, int lo, int n, float* logits, std::string& err) {
    Impl& m = *m_;
    if (!hidden(b, r, T, lo, n, err)) return false;
    const float* hq = m.buf["hq"].p;
    const PackedTensor& out = m.t.at("output");
    int vals = 0, bytes = 0;
    if (!dequant_block_geometry(out.qtype, vals, bytes)) { err = "head: output type"; return false; }
    const size_t row_bytes = (size_t)(out.in / vals) * bytes;
    const int V = (int)out.out;
    float* wb = m.B("wblock", (size_t)block_rows * kEmbd, err);
    float* lb = m.B("lblock", (size_t)n * block_rows, err);
    if (!wb || !lb) return false;
    const float* full = keep_output ? output_matrix(err) : nullptr;
    if (keep_output && !full) return false;
    for (int r0 = 0; r0 < V; r0 += block_rows) {
        const int rows = std::min(block_rows, V - r0);
        const float* wsrc = full ? full + (size_t)r0 * kEmbd : wb;
        if (!full && !dequant_rows(static_cast<const uint8_t*>(out.dev) + row_bytes * (size_t)r0, out.qtype,
                                   (int64_t)rows * kEmbd, wb, err))
            return false;
        // lb [n, rows] = hq wb^T, then into logits[:, r0:r0+rows]
        if (!linear_fwd(b, hq, wsrc, lb, n, kEmbd, rows, err)) return false;
        QE_TRAIN_CUDA(cudaMemcpy2D(logits + r0, (size_t)V * 4, lb, (size_t)rows * 4, (size_t)rows * 4, n,
                                   cudaMemcpyDeviceToDevice));
    }
    return true;
}

bool TrainHead::backward(Blas& b, const float* r, int T, int lo, int n, const float* dlogits, float* dr,
                         std::string& err) {
    Impl& m = *m_;
    if (!hidden(b, r, T, lo, n, err)) return false;   // recompute the saved activations (the logits are not needed)
    const PackedTensor& out = m.t.at("output");
    int vals = 0, bytes = 0;
    if (!dequant_block_geometry(out.qtype, vals, bytes)) { err = "head: output type"; return false; }
    const size_t row_bytes = (size_t)(out.in / vals) * bytes;
    const int V = (int)out.out;
    float* wb = keep_output ? nullptr : m.B("wblock", (size_t)block_rows * kEmbd, err);
    if (!keep_output && !wb) return false;
    const float* full = keep_output ? output_matrix(err) : nullptr;
    if (keep_output && !full) return false;
    float* db = m.B("dblock", (size_t)n * block_rows, err);
    float* dh = m.B("dh", (size_t)T * kEmbd, err);
    if (!db || !dh) return false;
    QE_TRAIN_CUDA(cudaMemset(dh, 0, (size_t)T * kEmbd * 4));
    float* dhr = dh + (size_t)lo * kEmbd;
    for (int r0 = 0; r0 < V; r0 += block_rows) {
        const int rows = std::min(block_rows, V - r0);
        const float* wsrc = full ? full + (size_t)r0 * kEmbd : wb;
        if (!full && !dequant_rows(static_cast<const uint8_t*>(out.dev) + row_bytes * (size_t)r0, out.qtype,
                                   (int64_t)rows * kEmbd, wb, err))
            return false;
        QE_TRAIN_CUDA(cudaMemcpy2D(db, (size_t)rows * 4, dlogits + r0, (size_t)V * 4, (size_t)rows * 4, n,
                                   cudaMemcpyDeviceToDevice));
        if (!linear_bwd(b, db, wsrc, dhr, n, kEmbd, rows, err, r0 > 0)) return false;   // straight through q8
    }
    float* dz = m.B("dz", (size_t)T * kN, err);
    float* dg = m.B("dg", (size_t)T * kN, err);
    float* ds = m.B("ds", (size_t)T * kLow, err);
    float* da = m.B("da", (size_t)T * kLow, err);
    if (!dz || !dg || !ds || !da) return false;
    return hc_mix_bwd(m.buf["z"].p, m.buf["g"].p, dh, dz, dg, T, kHc, kEmbd, err) &&
           linear_bwd(b, dg, m.up.p, ds, T, kLow, kN, err) && silu_bwd(m.buf["a"].p, ds, da, (size_t)T * kLow, 0.25f, err) &&
           linear_bwd(b, da, m.down.p, dz, T, kN, kLow, err, true) &&
           rmsnorm_bwd(r, m.norm.p, dz, dr, T * kHc, kEmbd, kHc, kEps, err);
}

PackedStore::~PackedStore() {
    for (void* p : owned) cudaFree(p);
}

bool load_packed(const std::string& model, const std::string& manifest, int lo, int hi, bool head, PackedStore& s,
                   std::string& err) {
    std::ifstream mf(manifest);
    if (!mf) { err = "cannot open manifest " + manifest; return false; }
    std::ifstream f(model, std::ios::binary);
    if (!f) { err = "cannot open model " + model; return false; }
    std::string line;
    std::vector<char> host;
    while (std::getline(mf, line)) {
        std::istringstream ss(line);
        std::string scope, name;
        PackedTensor t;
        unsigned long long off = 0, bytes = 0;
        long long count, out, in;
        if (!(ss >> scope >> name >> t.qtype >> count >> out >> in >> off >> bytes)) continue;
        if (scope == "head" ? !head : (std::atoi(scope.c_str()) < lo || std::atoi(scope.c_str()) >= hi)) continue;
        t.count = count; t.out = out; t.in = in; t.bytes = bytes;
        host.resize(bytes);
        f.seekg((std::streamoff)off);
        f.read(host.data(), (std::streamsize)bytes);
        if (!f) { err = "short read " + scope + " " + name; return false; }
        void* dev = nullptr;
        QE_TRAIN_CUDA(cudaMalloc(&dev, bytes));
        s.owned.push_back(dev);
        s.bytes += bytes;
        QE_TRAIN_CUDA(cudaMemcpy(dev, host.data(), bytes, cudaMemcpyHostToDevice));
        t.dev = dev;
        s.scopes[scope][name] = t;
    }
    return true;
}

}  // namespace qe::train
