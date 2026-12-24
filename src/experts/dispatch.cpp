#include "experts/dispatch.hpp"

#include "experts/float16_rows.hpp"

#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

#include "ggml-cpu.h"
#include "ggml.h"
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/native_expert.hpp"

namespace qe::experts {

namespace cpu = strata::kernels::cpu;

CpuExpertKernel::CpuExpertKernel(CpuExpertKernel&& o) noexcept { *this = std::move(o); }
CpuExpertKernel& CpuExpertKernel::operator=(CpuExpertKernel&& o) noexcept {
    if (this != &o) {
        delete static_cast<cpu::NativeFmt*>(impl);
        gate_up_type = o.gate_up_type; down_type = o.down_type; n_embd = o.n_embd; n_ff = o.n_ff;
        blob_bytes = o.blob_bytes; multi_token_min = o.multi_token_min; impl = o.impl;
        o.impl = nullptr;
    }
    return *this;
}
CpuExpertKernel::~CpuExpertKernel() { delete static_cast<cpu::NativeFmt*>(impl); }

bool bind_cpu_expert(int gate_up_type, int down_type, int64_t n_embd, int64_t n_ff, CpuExpertKernel& k, std::string& err) {
    auto f = std::make_unique<cpu::NativeFmt>();
    if (!cpu::native_fmt(gate_up_type, down_type, n_embd, n_ff, *f, err)) return false;
    // 16-bit float rows take the input unrounded (float16_rows.hpp); a CPU without AVX2 keeps ggml-cpu's
    const auto own = [](int type, int64_t n) { return (type == GGML_TYPE_BF16 || type == GGML_TYPE_F16) && n % 32 == 0 && cpu::cpu_avx2_ok(); };
    if (own(gate_up_type, n_embd)) { f->own_gate_up = float16_gate_up; f->gu_act = GGML_TYPE_F32; f->act_bytes = (size_t) n_embd * 4; }
    if (own(down_type, n_ff)) { f->own_down = float16_down; f->d_act = GGML_TYPE_F32; f->h_bytes = (size_t) n_ff * 4; }
    if (f->act_bytes > cpu::kNativeActBytes || f->h_bytes > cpu::kNativeHBytes) { err = "native experts: activation larger than the pool's buffers"; return false; }
    delete static_cast<cpu::NativeFmt*>(k.impl);
    k.gate_up_type = gate_up_type;
    k.down_type = down_type;
    k.n_embd = n_embd;
    k.n_ff = n_ff;
    k.blob_bytes = f->bytes;
    k.multi_token_min = f->own_gate_up ? 1 : cpu::native_gu_mt_min(gate_up_type);
    k.impl = f.release();
    return true;
}

struct CpuExpertRun::S {
    const cpu::NativeFmt* f = nullptr;
    const uint8_t* blob = nullptr;
    int nt = 0;
    std::vector<uint8_t> act, hq;
    std::vector<float> h;
    std::vector<const void*> ap, hp;
    std::vector<float*> hrow, yrow;
    std::vector<cpu::ActQ> a2;
    std::vector<const cpu::ActQ*> ap2;
};

CpuExpertRun::CpuExpertRun() : s_(new S) {}
CpuExpertRun::~CpuExpertRun() { delete s_; }
CpuExpertRun::CpuExpertRun(CpuExpertRun&& o) noexcept : s_(o.s_) { o.s_ = nullptr; }
CpuExpertRun& CpuExpertRun::operator=(CpuExpertRun&& o) noexcept {
    if (this != &o) { delete s_; s_ = o.s_; o.s_ = nullptr; }
    return *this;
}

void CpuExpertRun::begin(const CpuExpertKernel& k, const uint8_t* blob, const float* x, int nt, float* y) {
    S& s = *s_;
    const auto& f = *static_cast<const cpu::NativeFmt*>(k.impl);
    s.f = &f;
    s.blob = blob;
    s.nt = nt;
    s.act.resize((size_t) nt * cpu::kNativeActBytes);
    s.hq.resize((size_t) nt * cpu::kNativeHBytes);
    s.h.resize((size_t) nt * (size_t) f.n_ff);
    s.ap.resize((size_t) nt);
    s.hp.resize((size_t) nt);
    s.hrow.resize((size_t) nt);
    s.yrow.resize((size_t) nt);
    for (int t = 0; t < nt; ++t) {
        cpu::native_quant_act(f, x + (size_t) t * (size_t) f.n_embd, s.act.data() + (size_t) t * cpu::kNativeActBytes);
        s.ap[(size_t) t] = s.act.data() + (size_t) t * cpu::kNativeActBytes;
        s.hrow[(size_t) t] = s.h.data() + (size_t) t * (size_t) f.n_ff;
        s.yrow[(size_t) t] = y + (size_t) t * (size_t) f.n_embd;
    }
}

void CpuExpertRun::gate_up(int r0, int r1) {
    S& s = *s_;
    cpu::native_gu_rows(*s.f, s.blob, s.ap.data(), s.nt, s.hrow.data(), r0, r1);
}

void CpuExpertRun::mid() {
    S& s = *s_;
    const auto& f = *s.f;
    if (cpu::q2_native_kernels(f.d_type)) {
        // Q2_0 down rows: Strata's pool takes its own Q2_0 kernels and their activation form, not ggml's dot
        // (pool.cpp mode 6 and its act_quant_any; ggml-cpu has only a scalar Q2_0 dot on x86)
        s.a2.resize((size_t) s.nt);
        s.ap2.resize((size_t) s.nt);
        for (int t = 0; t < s.nt; ++t) {
            cpu::act_quant_any(s.hrow[(size_t) t], (int) f.n_ff, s.a2[(size_t) t]);
            s.ap2[(size_t) t] = &s.a2[(size_t) t];
        }
        return;
    }
    for (int t = 0; t < s.nt; ++t) {
        cpu::native_quant_h(f, s.hrow[(size_t) t], s.hq.data() + (size_t) t * cpu::kNativeHBytes);
        s.hp[(size_t) t] = s.hq.data() + (size_t) t * cpu::kNativeHBytes;
    }
}

void CpuExpertRun::down(int c0, int c1) {
    S& s = *s_;
    const auto& f = *s.f;
    if (cpu::q2_native_kernels(f.d_type))
        cpu::q2_rows_any(s.blob + f.down_off, f.d_row, (int) (f.n_ff / 64), s.ap2.data(), s.nt, s.yrow.data(), c0, c1);
    else
        cpu::native_down_rows(f, s.blob, s.hp.data(), s.nt, s.yrow.data(), c0, c1);
}

void cpu_expert_forward(const CpuExpertKernel& k, const uint8_t* blob, const float* x, int nt, float* y) {
    CpuExpertRun r;
    r.begin(k, blob, x, nt, y);
    r.gate_up(0, (int) k.n_ff);
    r.mid();
    r.down(0, (int) k.n_embd);
}

bool ggml_expert_reference(int gu, int dt, int64_t n_embd, int64_t n_ff, const uint8_t* blob, const float* x, float* y) {
    static std::once_flag once;
    std::call_once(once, [] { ggml_cpu_init(); });
    const ggml_type_traits_cpu* tg = ggml_get_type_traits_cpu((ggml_type) gu);
    const ggml_type_traits_cpu* td = ggml_get_type_traits_cpu((ggml_type) dt);
    if (!tg || !tg->vec_dot || !td || !td->vec_dot) return false;
    const ggml_type_traits_cpu* ag = ggml_get_type_traits_cpu(tg->vec_dot_type);
    const ggml_type_traits_cpu* ad = ggml_get_type_traits_cpu(td->vec_dot_type);
    if (!ag || !ag->from_float || !ad || !ad->from_float) return false;
    const size_t gu_row = ggml_row_size((ggml_type) gu, n_embd), d_row = ggml_row_size((ggml_type) dt, n_ff);
    const size_t up_off = gu_row * (size_t) n_ff, down_off = 2 * up_off;
    std::vector<uint8_t> a(ggml_row_size(tg->vec_dot_type, n_embd)), hq(ggml_row_size(td->vec_dot_type, n_ff));
    ag->from_float(x, a.data(), n_embd);
    std::vector<float> h((size_t) n_ff);
    for (int64_t r = 0; r < n_ff; ++r) {
        float g = 0.f, u = 0.f;
        tg->vec_dot((int) n_embd, &g, 0, blob + (size_t) r * gu_row, 0, a.data(), 0, 1);
        tg->vec_dot((int) n_embd, &u, 0, blob + up_off + (size_t) r * gu_row, 0, a.data(), 0, 1);
        h[(size_t) r] = (g / (1.f + std::exp(-g))) * u;
    }
    ad->from_float(h.data(), hq.data(), n_ff);
    for (int64_t c = 0; c < n_embd; ++c) {
        float s = 0.f;
        td->vec_dot((int) n_ff, &s, 0, blob + down_off + (size_t) c * d_row, 0, hq.data(), 0, 1);
        y[c] = s;
    }
    return true;
}

bool f64_expert_reference(int gu, int dt, int64_t n_embd, int64_t n_ff, const uint8_t* blob, const float* x, double* y) {
    const ggml_type_traits* tg = ggml_get_type_traits((ggml_type) gu);
    const ggml_type_traits* td = ggml_get_type_traits((ggml_type) dt);
    if (!tg || !tg->to_float || !td || !td->to_float) return false;
    const size_t gu_row = ggml_row_size((ggml_type) gu, n_embd), d_row = ggml_row_size((ggml_type) dt, n_ff);
    const size_t up_off = gu_row * (size_t) n_ff, down_off = 2 * up_off;
    std::vector<float> wg((size_t) n_embd), wu((size_t) n_embd), wd((size_t) n_ff);
    std::vector<double> h((size_t) n_ff);
    for (int64_t r = 0; r < n_ff; ++r) {
        tg->to_float(blob + (size_t) r * gu_row, wg.data(), n_embd);
        tg->to_float(blob + up_off + (size_t) r * gu_row, wu.data(), n_embd);
        double g = 0, u = 0;
        for (int64_t i = 0; i < n_embd; ++i) { g += (double) wg[(size_t) i] * x[i]; u += (double) wu[(size_t) i] * x[i]; }
        h[(size_t) r] = g / (1.0 + std::exp(-g)) * u;
    }
    for (int64_t c = 0; c < n_embd; ++c) {
        td->to_float(blob + down_off + (size_t) c * d_row, wd.data(), n_ff);
        double s = 0;
        for (int64_t i = 0; i < n_ff; ++i) s += (double) wd[(size_t) i] * h[(size_t) i];
        y[c] = s;
    }
    return true;
}

}  // namespace qe::experts
