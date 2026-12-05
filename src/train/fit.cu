// M7 fit (see fit.hpp). Each pass: branch, layers level+1..47 choosing routes (one residual kept per layer), head on
// the scored rows, loss; backward through the head, the layers (each recomputing its forward on its kept residual
// with the same routes) and the branch, whose A/B gradients accumulate over the step's two rows.
#include <map>

#include "train/fit.hpp"
#include "train/ops_fit.hpp"
#include "train/ops_head.hpp"

namespace qe::train {
namespace {
constexpr int kN = 10240;
constexpr int kTopK = 10;

bool ensure(DevBuf& b, size_t n, std::string& err) { return b.n >= n || b.alloc(n, err, false); }
}  // namespace

struct Fitter::Impl {
    const PackedStore& store;
    int level, rank;
    bool keep = true;
    std::shared_ptr<LayerWorkspace> ws;   // one workspace for every layer (they run one at a time)
    std::vector<std::unique_ptr<TrainLayer>> layers;
    std::unique_ptr<TrainHead> head;
    Blas b;
    DevBuf A, B, dA, dB, mA, vA, mB, vB;
    int t = 0;
    DevBuf x, u, du, grad, gnext, logits, dlogits, loss;
    std::vector<DevBuf> res;
    int* routes = nullptr;
    size_t routes_n = 0;
    int32_t* targets = nullptr;   // the train row's targets, kept across steps (grown on demand)
    size_t targets_n = 0;
    std::map<std::string, DevBuf> bases;
    // Row residuals page-locked in place (cudaHostRegister) up to pin_budget bytes, so their upload each forward is a
    // direct DMA instead of a staged pageable copy. Same bytes either way.
    size_t pin_budget = 0, pinned_bytes = 0;
    std::map<const void*, bool> pinned;   // host pointer -> registered (false: tried and left pageable)

    Impl(const PackedStore& s, int lv, int k) : store(s), level(lv), rank(k) {}
    ~Impl() {
        if (routes) cudaFree(routes);
        if (targets) cudaFree(targets);
        for (auto& kv : pinned) if (kv.second) cudaHostUnregister(const_cast<void*>(kv.first));
    }

    void pin(const FitRow& row) {
        const void* p = row.residual.data();
        if (!p || pinned.count(p)) return;
        const size_t bytes = row.residual.size() * sizeof(float);
        bool ok = false;
        if (pinned_bytes + bytes <= pin_budget) {
            ok = cudaHostRegister(const_cast<void*>(p), bytes, cudaHostRegisterDefault) == cudaSuccess;
            if (ok) pinned_bytes += bytes;
            else cudaGetLastError();   // clear it: the row stays pageable, the copy below still works
        }
        pinned[p] = ok;
    }

    bool layer_fwd(size_t i, const float* in, float* out, int T, int* r, std::string& err) {
        TrainLayer& l = *layers[i];
        if (!keep && !l.decode(err)) return false;
        if (!l.forward(b, in, out, T, r, true, err)) { err = "layer " + std::to_string(l.layer()) + ": " + err; return false; }
        if (!keep) l.release();
        return true;
    }
    bool layer_bwd(size_t i, const float* in, const float* dout, float* din, int T, const int* r, std::string& err) {
        TrainLayer& l = *layers[i];
        if (!keep && !l.decode(err)) return false;
        if (!l.backward(b, in, dout, din, T, r, err)) { err = "layer " + std::to_string(l.layer()) + " backward: " + err; return false; }
        if (!keep) l.release();
        return true;
    }

    // forward to the scored rows' logits
    bool forward(const FitRow& row, std::string& err) {
        const int T = row.T, L = (int)layers.size();
        const size_t TN = (size_t)T * kN;
        if (row.residual.size() != TN || (int)row.targets.size() != row.n || row.lo < 0 || row.lo + row.n > T) {
            err = "row " + row.id + ": inconsistent sizes";
            return false;
        }
        if (!ensure(x, TN, err) || !ensure(u, (size_t)T * rank, err) || !ensure(du, (size_t)T * rank, err) ||
            !ensure(grad, TN, err) || !ensure(gnext, TN, err))
            return false;
        res.resize(L + 1);
        for (auto& r : res) if (!ensure(r, TN, err)) return false;
        if (routes_n < (size_t)L * T * kTopK) {
            if (routes) cudaFree(routes);
            routes = nullptr;
            QE_TRAIN_CUDA(cudaMalloc(&routes, (size_t)L * T * kTopK * sizeof(int)));
            routes_n = (size_t)L * T * kTopK;
        }
        const size_t V = (size_t)head->vocab();
        if (!ensure(logits, (size_t)row.n * V, err) || !ensure(dlogits, (size_t)row.n * V, err)) return false;
        pin(row);
        QE_TRAIN_CUDA(cudaMemcpy(x.p, row.residual.data(), TN * sizeof(float), cudaMemcpyHostToDevice));
        if (!branch_fwd(b, x.p, A.p, B.p, u.p, res[0].p, T, kN, rank, 1.0f, err)) return false;
        for (int i = 0; i < L; ++i)
            if (!layer_fwd(i, res[i].p, res[i + 1].p, T, routes + (size_t)i * T * kTopK, err)) return false;
        return head->forward(b, res[L].p, T, row.lo, row.n, logits.p, err);
    }

    // backward from dlogits, accumulating dA, dB
    bool backward(const FitRow& row, std::string& err) {
        const int T = row.T, L = (int)layers.size();
        if (!head->backward(b, res[L].p, T, row.lo, row.n, dlogits.p, grad.p, err)) return false;
        for (int i = L - 1; i >= 0; --i) {
            if (!layer_bwd(i, res[i].p, grad.p, gnext.p, T, routes + (size_t)i * T * kTopK, err)) return false;
            std::swap(grad, gnext);
        }
        return branch_bwd(b, x.p, A.p, B.p, u.p, grad.p, du.p, grad.p, dA.p, dB.p, T, kN, rank, 1.0f, true, err);
    }

    bool read_loss(float& v, std::string& err) {
        QE_TRAIN_CUDA(cudaMemcpy(&v, loss.p, sizeof(float), cudaMemcpyDeviceToHost));
        return true;
    }
};

Fitter::Fitter(const PackedStore& store, int level, int rank) : m_(new Impl(store, level, rank)) {}
Fitter::~Fitter() = default;
int Fitter::steps() const { return m_->t; }

bool Fitter::init(const std::vector<float>& a0, bool keep_decoded, std::string& err, size_t expert_cache_bytes,
                  bool head_cache, size_t pin_bytes) {
    Impl& m = *m_;
    m.keep = keep_decoded;
    m.pin_budget = pin_bytes;
    const size_t ka = (size_t)m.rank * kN;
    if (a0.size() != ka) { err = "a0: expected rank x 10240 floats"; return false; }
    for (int l = m.level + 1; l < 48; ++l) {
        auto it = m.store.scopes.find(std::to_string(l));
        if (it == m.store.scopes.end()) { err = "store has no layer " + std::to_string(l); return false; }
        if (!m.ws) { m.ws = make_layer_workspace(); set_expert_cache_budget(*m.ws, expert_cache_bytes); }
        m.layers.emplace_back(new TrainLayer(l, it->second, m.ws));
        if (m.keep && !m.layers.back()->decode(err)) { err = "layer " + std::to_string(l) + " decode: " + err; return false; }
    }
    auto h = m.store.scopes.find("head");
    if (h == m.store.scopes.end()) { err = "store has no head"; return false; }
    m.head.reset(new TrainHead(h->second));
    m.head->keep_output = head_cache;
    if (!m.head->decode(err)) return false;
    // A = a0, B = 0 (fit_level_deep), gradients and Adam moments zero
    return m.A.upload(a0, err) && m.B.alloc(ka, err) && m.dA.alloc(ka, err) && m.dB.alloc(ka, err) &&
           m.mA.alloc(ka, err) && m.vA.alloc(ka, err) && m.mB.alloc(ka, err) && m.vB.alloc(ka, err) &&
           m.loss.alloc(1, err) && m.b.init(err);
}

bool Fitter::base(const FitRow& row, std::string& err) {
    Impl& m = *m_;
    if (!m.forward(row, err)) return false;
    DevBuf& out = m.bases[row.id];
    const size_t nv = (size_t)row.n * m.head->vocab();
    return out.alloc(nv, err, false) && log_softmax(m.logits.p, out.p, row.n, m.head->vocab(), err);
}

bool Fitter::step(const FitRow& train, const FitRow* preserve, double lr, float kl_weight, FitStepLog& log,
                  std::string& err) {
    Impl& m = *m_;
    auto bs = preserve ? m.bases.find(preserve->id) : m.bases.end();
    if (preserve && bs == m.bases.end()) { err = "no base for preserve row " + preserve->id; return false; }
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0);
    const size_t ka = (size_t)m.rank * kN;
    QE_TRAIN_CUDA(cudaMemset(m.dA.p, 0, ka * sizeof(float)));
    QE_TRAIN_CUDA(cudaMemset(m.dB.p, 0, ka * sizeof(float)));
    // ce on the train row
    if (m.targets_n < train.targets.size()) {
        if (m.targets) cudaFree(m.targets);
        m.targets = nullptr;
        m.targets_n = 0;
        QE_TRAIN_CUDA(cudaMalloc(&m.targets, train.targets.size() * sizeof(int32_t)));
        m.targets_n = train.targets.size();
    }
    int32_t* tg = m.targets;
    QE_TRAIN_CUDA(cudaMemcpy(tg, train.targets.data(), train.targets.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    if (!m.forward(train, err) ||
        !ce_fwd_bwd(m.logits.p, tg, m.loss.p, m.dlogits.p, train.n, m.head->vocab(), 1.0f, err) ||
        !m.read_loss(log.ce, err) || !m.backward(train, err)) {
        err = "train row " + train.id + ": " + err;
        return false;
    }
    // kl_weight x KL on the preserve row
    if (preserve && (!m.forward(*preserve, err) ||
                     !kl_fwd_bwd(m.logits.p, bs->second.p, m.loss.p, m.dlogits.p, preserve->n, m.head->vocab(),
                                 kl_weight, err) ||
                     !m.read_loss(log.kl, err) || !m.backward(*preserve, err))) {
        err = "preserve row " + preserve->id + ": " + err;
        return false;
    }
    ++m.t;
    if (!adam_step(m.A.p, m.dA.p, m.mA.p, m.vA.p, ka, m.t, lr, err) ||
        !adam_step(m.B.p, m.dB.p, m.mB.p, m.vB.p, ka, m.t, lr, err))
        return false;
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    cudaEventElapsedTime(&log.ms, e0, e1);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    log.train = train.id;
    log.preserve = preserve ? preserve->id : "-";
    return true;
}

bool Fitter::adapter(std::vector<float>& a, std::vector<float>& b, std::string& err) const {
    return m_->A.download(a, err) && m_->B.download(b, err);
}

}  // namespace qe::train
