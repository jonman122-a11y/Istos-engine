// Expert dispatch: from a layer's (gate/up, down) formats to the routine that computes one routed expert.
//
// The CPU side binds the vendored Strata CPU kernels (ggml-cpu's vec_dot for a lone token, Strata's AVX-512/AVX2
// multi-token kernels for groups), exactly as Strata's pool computes an expert: quantize x with the gate/up type's
// vec_dot type, h[r] = silu(gate_r . x) * (up_r . x), quantize h with the down type's vec_dot type, y[c] = down_c . h.
// Experts in 16-bit floats (BF16, F16) take x and h unrounded instead (float16_rows.hpp).
// The GPU side (grouped kernels per format) is bound in the CUDA build (layer graph); this header is CPU-only.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace qe::experts {

struct CpuExpertKernel {
    int gate_up_type = -1, down_type = -1;
    int64_t n_embd = 0, n_ff = 0;
    size_t blob_bytes = 0;
    int multi_token_min = 2;     // from this many tokens the gate/up rows go to Strata's multi-token kernel
    void* impl = nullptr;        // strata::kernels::cpu::NativeFmt (owned)
    CpuExpertKernel() = default;
    CpuExpertKernel(const CpuExpertKernel&) = delete;
    CpuExpertKernel& operator=(const CpuExpertKernel&) = delete;
    CpuExpertKernel(CpuExpertKernel&& o) noexcept;
    CpuExpertKernel& operator=(CpuExpertKernel&& o) noexcept;
    ~CpuExpertKernel();
};

// False (with a reason) when the formats have no CPU routine; the registry entry must then be GPU-only.
bool bind_cpu_expert(int gate_up_type, int down_type, int64_t n_embd, int64_t n_ff, CpuExpertKernel& k, std::string& err);

// y[t] = expert(x[t]) for `nt` tokens. x: nt * n_embd floats, y: nt * n_embd floats. `blob` is the expert's native
// blob [gate | up | down]. Single-threaded; the pool splits rows across workers in the engine.
void cpu_expert_forward(const CpuExpertKernel& k, const uint8_t* blob, const float* x, int nt, float* y);

// The same computation in row ranges, so the engine's workers can share one expert: begin(), gate_up() over any
// partition of [0, n_ff), mid(), down() over any partition of [0, n_embd). Every row is computed by the same kernel
// call as in cpu_expert_forward with the same token count, so the partition changes no bit.
class CpuExpertRun {
public:
    CpuExpertRun();
    ~CpuExpertRun();
    CpuExpertRun(CpuExpertRun&&) noexcept;
    CpuExpertRun& operator=(CpuExpertRun&&) noexcept;
    void begin(const CpuExpertKernel& k, const uint8_t* blob, const float* x, int nt, float* y);
    void gate_up(int r0, int r1);
    void mid();
    void down(int c0, int c1);
private:
    struct S;
    S* s_ = nullptr;
};

// The same arithmetic written directly against ggml-cpu's public type traits (no Strata code): the reference the
// one-token path must equal bit for bit. Returns false if ggml has no traits for a type.
bool ggml_expert_reference(int gate_up_type, int down_type, int64_t n_embd, int64_t n_ff, const uint8_t* blob,
                           const float* x, float* y);

// A float64 reference from ggml's dequantized weights and unquantized activations (no activation rounding): the
// semantic check, compared with a tolerance.
bool f64_expert_reference(int gate_up_type, int down_type, int64_t n_embd, int64_t n_ff, const uint8_t* blob,
                          const float* x, double* y);

}  // namespace qe::experts
