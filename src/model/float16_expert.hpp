// Routed experts kept in 16 bits (BF16 or IEEE half, both exact in float32) on the card: the decode window's grouped
// product for a model whose experts were never quantized. The vendored native_expert_grouped serves the quantized
// formats, from inputs rounded to 8 bits (q8_1). Here nothing is rounded: float32 inputs, float32 sums, a float32 hidden
// vector, as experts/float16_rows.hpp has it on the processor. The two add in another order, so they agree to float32's
// rounding and not bit for bit.
#pragma once

#include <cstddef>
#include <cstdint>

#include "strata/kernels/iq_kernels.hpp"

namespace qe::model {

// Whether the kernels below take experts of these GGUF types and sizes: each type BF16 (30) or F16 (1), both widths
// whole multiples of 256.
bool float16_expert_fits(int gate_up_type, int down_type, int64_t n_embd, int64_t n_ff) noexcept;

// The expert's blob as the engine holds it: gate's rows, up's rows (n_ff of n_embd weights each), then down's (n_embd
// of n_ff).
strata::kernels::NativeExpertLayout float16_expert_layout(int gate_up_type, int down_type, int64_t n_embd, int64_t n_ff) noexcept;

// native_expert_grouped with the float32 rows x [token][n_embd] as its input: group g's blob is at grp_ptr[g] (on the
// card, or page-locked memory the card reads), its entries [grp_start[g], grp_start[g + 1]) take token ent_tok[e] and
// store row ent_dst[e] of `out` (n_embd floats). The counts are read on the card. cap_groups: the most groups the plan
// can hold; tokens: the most entries one group can have (it only chooses how many tokens a kernel holds at a time). An
// entry's bits depend on its expert and its token alone. scratch: native_expert_scratch_bytes for the plan's entries.
void float16_expert_grouped(const strata::kernels::NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                            const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups, int tokens,
                            const float* x, void* scratch, float* out, void* stream);

}  // namespace qe::model
