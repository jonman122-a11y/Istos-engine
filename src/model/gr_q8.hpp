// The hyper-connection read with 8-bit projections (STRATA_HC_Q8=1), its matrices arranged for the card.
#pragma once

#include "strata/kernels/fused_gr.hpp"

#include <cstddef>
#include <cstdint>

namespace qe::model {

// Every layer reads its residual twice: down (four streams of 2048 values -> 256), a gate, up (256 -> 4 x 2048) and
// the mix of the streams. With 8-bit projections (Q8_0) that went through strata's first version of those kernels,
// which fetch the matrices two bytes at a time and one row after the other: with four tokens a down took 9.1 us and an
// up 14.3 us, 80 of each a step, for matrices the card can fetch in 2.4 us each.
//
// Here the matrices lie in another order in the same memory: the sixteen bytes a thread needs of a row stand together,
// the block scales behind them. One fetch replaces twelve (down) or six (up), and every fetch of a thread is under way
// before its first product. The rows' sums run together through one warp reduction instead of one reduction a row and
// token. Every value is computed with strata's operations in strata's order, so the results are the same bits.
//
// QE_GR_Q8=0 keeps strata's kernels and the file's order. Only for the geometry below (Qwen4-35B-A3B), not on Pascal.

// Whether this build, this card's geometry and the switch allow it.
bool gr_q8_applies(int64_t n_embd, int64_t hc, int64_t hc_lr);
// The bytes of one matrix (down or up), before and after; of the four inject rows.
size_t gr_q8_matrix_bytes();
size_t gr_q8_inject_bytes();
// Writes the matrix `from` (the GGUF's Q8_0 rows) into `to` in the new order; two different places.
void gr_q8_arrange_down(const void* from, void* to, void* stream);
void gr_q8_arrange_up(const void* from, void* to, void* stream);
void gr_q8_arrange_inject(const void* from, void* to, void* stream);
// The BF16 rows of an arranged matrix, exactly fused_gr_dequant_q8_0's of the GGUF's order (the prompt path reads those).
void gr_q8_down_to_bf16(const void* q8, uint16_t* bf16, void* stream);
void gr_q8_up_to_bf16(const void* q8, uint16_t* bf16, void* stream);
void gr_q8_inject_to_bf16(const void* q8, uint16_t* bf16, void* stream);

// The images of `mixed` that the read's users would make in launches of their own (null: not wanted). Written for reads
// of up to four tokens, the same bytes as those launches write.
struct GrQ8Images {
    void* native = nullptr;        // native_quantize_q8_1(mixed, native, N, T)
    void* interleaved = nullptr;   // native_q8_1_interleave(native, interleaved, N, T), two tokens or more
    void* grouped = nullptr;       // quantize_q8_1_rows(mixed, T, N, grouped): the experts' (another rounding of x / d)
};
// What gr_q8_read needs besides the caller's buffers: `floats` of scratch for T tokens, and counters that hold zero
// before the first read and again after each.
constexpr size_t gr_q8_scratch_floats(int T) { return (size_t) (T < 4 ? T : 4) * (260 * 16 + 5 * 16 * 4); }
constexpr int kGrQ8Counters = 5;

// fused_gr_read_multi for a[0..T) (1..kFusedGrMaxT tokens) whose q8_down and q8_up are arranged matrices, and q8_inject
// arranged rows where it is set (else the inject rows are w_inject's BF16). The per-token buffers must lie evenly spaced. Returns whether the images were written. Throws where it cannot serve the read.
bool gr_q8_read(const strata::kernels::FusedGrArgs* a, int T, float* scratch, uint32_t* counters, const GrQ8Images& images,
                void* stream);

}  // namespace qe::model
