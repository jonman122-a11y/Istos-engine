#include "model/flash_next.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "experts/formats.hpp"
#include "strata/artifact/gguf_reader.hpp"

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

namespace qe::model {
namespace {

// What Strata's verify window reads per layer (record_window, pre/post lambdas).
const std::vector<std::string_view> kHc = {
    "hc_attn_norm.weight", "hc_attn_down.weight", "hc_attn_up.weight", "hc_attn_inject.weight",
    "hc_ffn_norm.weight",  "hc_ffn_down.weight",  "hc_ffn_up.weight",  "hc_ffn_inject.weight"};
const std::vector<std::string_view> kGdn = {
    "attn_qkv.weight", "attn_gate.weight", "ssm_out.weight", "ssm_alpha.weight", "ssm_beta.weight",
    "ssm_conv1d.weight", "ssm_norm.weight", "ssm_dt.bias", "ssm_a"};
const std::vector<std::string_view> kAttn = {
    "indexer.k_proj.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
    "indexer.q_proj.weight", "attn_q_norm.weight", "attn_k_norm.weight", "indexer.q_norm.weight",
    "indexer.k_norm.weight"};
const std::vector<std::string_view> kFfn = {
    "ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight",
    "ffn_down_shexp.weight", "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};

std::vector<std::string_view> join(std::initializer_list<const std::vector<std::string_view>*> parts) {
    std::vector<std::string_view> v;
    for (auto* p : parts) v.insert(v.end(), p->begin(), p->end());
    return v;
}

}  // namespace

const TensorRef* LayerTensors::get(std::string_view suffix) const {
    for (const auto& [k, v] : by_suffix)
        if (k == suffix) return &v;
    return nullptr;
}

const std::vector<std::string_view>& required_suffixes(LayerKind kind) {
    static const auto gdn = join({&kHc, &kGdn, &kFfn});
    static const auto attn = join({&kHc, &kAttn, &kFfn});
    return kind == LayerKind::Gdn ? gdn : attn;
}

FlashNextModel::~FlashNextModel() = default;

const std::string& FlashNextModel::path() const { return f_->path(); }

std::unique_ptr<FlashNextModel> FlashNextModel::open(const std::string& gguf_path, std::string& err) {
    std::unique_ptr<FlashNextModel> m(new FlashNextModel());
    try {
        m->f_ = std::make_unique<strata::GgufFile>(gguf_path);
    } catch (const std::exception& e) {
        err = std::string("model: ") + e.what();
        return nullptr;
    }
    const std::string ge = strata::read_geometry(*m->f_, m->g_);
    if (!ge.empty()) { err = "model: " + ge; return nullptr; }
    if (m->g_.family != strata::ModelFamily::Qwen4Exp) {
        err = "model: not a qwen4exp (Flash-Next family) file";
        return nullptr;
    }
    return m;
}

LayerKind FlashNextModel::kind(int layer) const {
    return strata::core::is_qsa_layer(g_, layer) ? LayerKind::Attention : LayerKind::Gdn;
}

bool FlashNextModel::layer(int l, LayerTensors& out, std::string& err) const {
    if (l < 0 || l >= g_.n_layers) { err = "model: layer " + std::to_string(l) + " outside 0.." + std::to_string(g_.n_layers - 1); return false; }
    out = LayerTensors{};
    out.layer = l;
    out.kind = kind(l);
    const std::string pfx = "blk." + std::to_string(l) + ".";
    for (std::string_view suf : required_suffixes(out.kind)) {
        const std::string name = pfx + std::string(suf);
        const strata::TensorInfo* t = f_->find(name);
        if (t == nullptr) { err = "model: " + name + " is missing"; return false; }
        if (!format_info((int32_t) t->type)) {
            err = "model: " + name + " has type " + std::to_string(t->type) + ", unknown to the format registry";
            return false;
        }
        TensorRef r;
        r.name = name;
        r.type = (int32_t) t->type;
        r.shape = t->shape;
        r.file_offset = f_->data_start() + t->offset;
        r.bytes = strata::tensor_payload_bytes(*t);
        r.data = f_->tensor_data(*t);
        if (r.bytes == 0 || r.file_offset + r.bytes > f_->file_size()) {
            err = "model: " + name + " has no valid payload";
            return false;
        }
        out.by_suffix.emplace_back(std::string(suf), std::move(r));
    }
    // routed experts: [n_embd, n_ff, n_expert] gate/up and [n_ff, n_embd, n_expert] down (GGUF order)
    const TensorRef* gate = out.get("ffn_gate_exps.weight");
    const TensorRef* up = out.get("ffn_up_exps.weight");
    const TensorRef* down = out.get("ffn_down_exps.weight");
    const auto N = (uint64_t) g_.n_embd, F = (uint64_t) g_.n_ff, E = (uint64_t) g_.n_expert;
    auto shape_is = [](const TensorRef* t, std::initializer_list<uint64_t> s) {
        return t->shape == std::vector<uint64_t>(s);
    };
    if (!shape_is(gate, {N, F, E}) || !shape_is(up, {N, F, E}) || !shape_is(down, {F, N, E})) {
        err = "model: layer " + std::to_string(l) + " routed expert shapes differ from the geometry";
        return false;
    }
    if (gate->type != up->type) { err = "model: gate and up expert types differ"; return false; }
    ExpertFormat& ef = out.experts;
    ef.gate_up_type = gate->type;
    ef.down_type = down->type;
    ef.n_embd = g_.n_embd;
    ef.n_ff = g_.n_ff;
    ef.n_expert = g_.n_expert;
    auto per = [&](const TensorRef* t, int64_t rows, int64_t width, uint64_t& dst) {
        auto b = matrix_bytes(t->type, rows, width);
        if (!b || (uint64_t) *b * E != t->bytes) return false;
        dst = (uint64_t) *b;
        return true;
    };
    if (!per(gate, g_.n_ff, g_.n_embd, ef.gate_bytes) || !per(up, g_.n_ff, g_.n_embd, ef.up_bytes) ||
        !per(down, g_.n_embd, g_.n_ff, ef.down_bytes)) {
        err = "model: layer " + std::to_string(l) + " expert bytes disagree with the registry's block geometry";
        return false;
    }
    ef.served_bytes = ef.gate_bytes + ef.up_bytes + ef.down_bytes;
    if ((size_t) l < trellis_.size() && trellis_[(size_t) l]) {
        const TrellisLayer& t = *trellis_[(size_t) l];
        out.trellis = &t;
        // (a mixed pack: the largest k; every expert's own k comes from the TrellisLayer)
        ef.gate_up_type = kTrellisTypeBase + std::max(t.gate.max_k(), t.up.max_k());
        ef.down_type = kTrellisTypeBase + t.down.max_k();
        ef.gate_bytes = t.gate_bytes();
        ef.up_bytes = t.up_bytes();
        ef.down_bytes = t.down_bytes();
        // the slot: the largest complete expert (Ares 015, speed item 3; the old sum-of-largest-segments rule,
        // QE_TRELLIS_SLOT_SUM, was retired)
        ef.slot_bytes = t.blob_bytes();
    }
    return true;
}

bool FlashNextModel::attach_trellis(const std::string& dir, const std::vector<int>& layers, std::string& err) {
    trellis_.resize((size_t) g_.n_layers);
    for (int l : layers) {
        if (l < 0 || l >= g_.n_layers) { err = "model: trellis layer " + std::to_string(l) + " outside the model"; return false; }
        auto t = TrellisLayer::open(dir, l, g_.n_embd, g_.n_ff, g_.n_expert, err);
        if (!t) return false;
        trellis_[(size_t) l] = std::move(t);
    }
    return true;
}

bool FlashNextModel::expert_blob(const LayerTensors& lt, int expert, std::vector<uint8_t>& blob, std::string& err) const {
    if (expert < 0 || expert >= lt.experts.n_expert) { err = "model: expert outside the layer"; return false; }
    blob.resize(expert_bytes(lt, expert));
    return expert_blob_to(lt, expert, blob.data(), err);
}

bool FlashNextModel::expert_blob_to(const LayerTensors& lt, int expert, uint8_t* dst, std::string& err) const {
    if (expert < 0 || expert >= lt.experts.n_expert) { err = "model: expert outside the layer"; return false; }
    if (lt.trellis != nullptr) {
        lt.trellis->copy_blob(expert, dst);
        return true;
    }
    const ExpertFormat& ef = lt.experts;
    std::memcpy(dst, lt.get("ffn_gate_exps.weight")->data + (uint64_t) expert * ef.gate_bytes, ef.gate_bytes);
    std::memcpy(dst + ef.gate_bytes, lt.get("ffn_up_exps.weight")->data + (uint64_t) expert * ef.up_bytes,
                ef.up_bytes);
    std::memcpy(dst + ef.gate_bytes + ef.up_bytes,
                lt.get("ffn_down_exps.weight")->data + (uint64_t) expert * ef.down_bytes, ef.down_bytes);
    return true;
}

bool FlashNextModel::expert_blob_read(const LayerTensors& lt, int expert, uint8_t* dst, std::string& err) const {
#if defined(_WIN32)
    if (lt.trellis != nullptr && expert >= 0 && expert < lt.experts.n_expert && lt.trellis->read_blob(expert, dst)) return true;
    if (lt.trellis != nullptr || expert < 0 || expert >= lt.experts.n_expert) return expert_blob_to(lt, expert, dst, err);
    // the mapping's base: any tensor's data pointer less its file offset
    const auto& ts = f_->tensors();
    if (ts.empty()) return expert_blob_to(lt, expert, dst, err);
    const uint8_t* base = f_->tensor_data(ts[0]) - f_->data_start() - ts[0].offset;
    struct Handle {
        HANDLE h = INVALID_HANDLE_VALUE;
        std::string path;
        ~Handle() { if (h != INVALID_HANDLE_VALUE) CloseHandle(h); }
    };
    thread_local Handle th;
    if (th.h == INVALID_HANDLE_VALUE || th.path != f_->path()) {
        if (th.h != INVALID_HANDLE_VALUE) CloseHandle(th.h);
        th.h = CreateFileA(f_->path().c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_RANDOM_ACCESS, nullptr);
        th.path = f_->path();
        if (th.h == INVALID_HANDLE_VALUE) return expert_blob_to(lt, expert, dst, err);
    }
    const ExpertFormat& ef = lt.experts;
    const uint8_t* src[3] = {lt.get("ffn_gate_exps.weight")->data + (uint64_t) expert * ef.gate_bytes,
                             lt.get("ffn_up_exps.weight")->data + (uint64_t) expert * ef.up_bytes,
                             lt.get("ffn_down_exps.weight")->data + (uint64_t) expert * ef.down_bytes};
    const uint64_t len[3] = {ef.gate_bytes, ef.up_bytes, ef.down_bytes};
    uint8_t* out = dst;
    for (int r = 0; r < 3; ++r) {
        uint64_t done = 0;
        while (done < len[r]) {
            OVERLAPPED ov{};
            const uint64_t off = (uint64_t) (src[r] - base) + done;
            ov.Offset = (DWORD) (off & 0xffffffffu);
            ov.OffsetHigh = (DWORD) (off >> 32);
            const DWORD want = (DWORD) std::min<uint64_t>(len[r] - done, (uint64_t) 1 << 30);
            DWORD got = 0;
            if (!ReadFile(th.h, out + done, want, &got, &ov) || got == 0) return expert_blob_to(lt, expert, dst, err);
            done += got;
        }
        out += len[r];
    }
    return true;
#else
    return expert_blob_to(lt, expert, dst, err);
#endif
}

bool FlashNextModel::expert_blob_read_part(const LayerTensors& lt, int expert, int part, uint8_t* dst_blob, std::string& err) const {
    if (lt.trellis != nullptr || expert < 0 || expert >= lt.experts.n_expert || part < 0 || part > 2) {
        err = "model: expert_blob_read_part takes a served expert's slice";
        return false;
    }
    const ExpertFormat& ef = lt.experts;
    const char* names[3] = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
    const uint64_t len[3] = {ef.gate_bytes, ef.up_bytes, ef.down_bytes};
    const uint64_t at[3] = {0, ef.gate_bytes, ef.gate_bytes + ef.up_bytes};
    const uint8_t* src = lt.get(names[part])->data + (uint64_t) expert * len[part];
    uint8_t* out = dst_blob + at[part];
#if defined(_WIN32)
    const auto& ts = f_->tensors();
    if (!ts.empty()) {
        const uint8_t* base = f_->tensor_data(ts[0]) - f_->data_start() - ts[0].offset;
        struct Handle {
            HANDLE h = INVALID_HANDLE_VALUE;
            std::string path;
            ~Handle() { if (h != INVALID_HANDLE_VALUE) CloseHandle(h); }
        };
        thread_local Handle th;
        if (th.h == INVALID_HANDLE_VALUE || th.path != f_->path()) {
            if (th.h != INVALID_HANDLE_VALUE) CloseHandle(th.h);
            th.h = CreateFileA(f_->path().c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_RANDOM_ACCESS, nullptr);
            th.path = f_->path();
        }
        if (th.h != INVALID_HANDLE_VALUE) {
            uint64_t done = 0;
            while (done < len[part]) {
                OVERLAPPED ov{};
                const uint64_t off = (uint64_t) (src - base) + done;
                ov.Offset = (DWORD) (off & 0xffffffffu);
                ov.OffsetHigh = (DWORD) (off >> 32);
                DWORD got = 0;
                if (!ReadFile(th.h, out + done, (DWORD) (len[part] - done), &got, &ov) || got == 0) break;
                done += got;
            }
            if (done == len[part]) return true;
        }
    }
#endif
    std::memcpy(out, src, len[part]);
    return true;
}

void FlashNextModel::prefetch_experts(const LayerTensors& lt, const int* experts, int n) const {
#if defined(_WIN32)
    if (lt.trellis != nullptr) return;   // (its blobs live in the host store)
    const ExpertFormat& ef = lt.experts;
    const uint8_t* base[3] = {lt.get("ffn_gate_exps.weight")->data, lt.get("ffn_up_exps.weight")->data,
                              lt.get("ffn_down_exps.weight")->data};
    const uint64_t per[3] = {ef.gate_bytes, ef.up_bytes, ef.down_bytes};
    std::vector<WIN32_MEMORY_RANGE_ENTRY> ranges;
    ranges.reserve((size_t) n * 3);
    for (int i = 0; i < n; ++i) {
        if (experts[i] < 0 || experts[i] >= ef.n_expert) continue;
        for (int r = 0; r < 3; ++r) {
            WIN32_MEMORY_RANGE_ENTRY x;
            x.VirtualAddress = (PVOID) (base[r] + (uint64_t) experts[i] * per[r]);
            x.NumberOfBytes = (SIZE_T) per[r];
            ranges.push_back(x);
        }
    }
    if (!ranges.empty()) (void) PrefetchVirtualMemory(GetCurrentProcess(), (ULONG_PTR) ranges.size(), ranges.data(), 0);
#else
    (void) lt; (void) experts; (void) n;
#endif
}

void FlashNextModel::touch_experts(const LayerTensors& lt, const int* experts, int n) const {
    if (lt.trellis != nullptr) return;
    const ExpertFormat& ef = lt.experts;
    const uint8_t* base[3] = {lt.get("ffn_gate_exps.weight")->data, lt.get("ffn_up_exps.weight")->data,
                              lt.get("ffn_down_exps.weight")->data};
    const uint64_t per[3] = {ef.gate_bytes, ef.up_bytes, ef.down_bytes};
    volatile uint8_t sink = 0;
    for (int i = 0; i < n; ++i) {
        if (experts[i] < 0 || experts[i] >= ef.n_expert) continue;
        for (int r = 0; r < 3; ++r) {
            const uint8_t* p0 = base[r] + (uint64_t) experts[i] * per[r];
            for (uint64_t o = 0; o < per[r]; o += 4096) sink = (uint8_t) (sink + p0[o]);
            if (per[r] > 0) sink = (uint8_t) (sink + p0[per[r] - 1]);
        }
    }
}

}  // namespace qe::model
