// An expert stored in 16-bit floats (BF16, ggml type 30; F16, type 1), its rows against float32 inputs.
//
// ggml-cpu rounds the input of such a row to 16 bits first. A model kept at its original precision serves as the measure for
// others, so these rows take the input as it is: weights widened to float32 (exact), fused multiply-adds, 32 sums a token,
// added up in one order. A token's result is the same alone and in any group.
#pragma once

#include <cstdint>

namespace strata::kernels::cpu { struct NativeFmt; }

namespace qe::experts {

// NativeFmt's own_gate_up and own_down (strata/kernels/cpu/native_expert.hpp). Built for AVX2: bind_cpu_expert sets them only
// on a CPU with AVX2, FMA and F16C, and for rows of whole groups of 32 values.
void float16_gate_up(const strata::kernels::cpu::NativeFmt& f, const uint8_t* blob, const void* const* x, int nt,
                     float* const* h, int r0, int r1);
void float16_down(const strata::kernels::cpu::NativeFmt& f, const uint8_t* blob, const void* const* h, int nt,
                  float* const* y, int r0, int r1);

}  // namespace qe::experts
