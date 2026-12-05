// FP8 experts (an FP8 pack, model/trellis_pack.hpp "qfp8e") on the GPU: the trellis kernels' launch shapes and plans,
// with the weight read as fp16(e4m3 byte * its 128 x 128 block scale) instead of decoded from a code table.
//
// Arithmetic (the reference is fp8_expert_reference): x and the hidden vector rounded to fp16; a weight is
// fp16(e4m3 * scale), as the replay teacher's dense fp16 expert holds it; float32 sums; down then gets the abliteration
// edit as y -= r (s . h16), s the segment's edit vector, r the pack's direction (fp8_edit_*).
#pragma once

#include <cstddef>
#include <cstdint>

namespace qe::model {

// The decode product: trellis_mv's plan (model/trellis_expert.hpp) for one projection of an FP8 pack: segment
// pointers seg_ptr[i], runs sharing a segment, input row x_row[i] of x16 (fp16), ADDED to row out_row[i] of out.
// weight_off: the segment's weight region (its scales are at 0). rows / cols: multiples of 128.
void fp8_mv(const unsigned long long* seg_ptr, const int32_t* run_start, int n_runs, const int32_t* x_row, const void* x16,
            int64_t x_stride, const int32_t* out_row, float* out, int64_t out_stride, int64_t weight_off, int rows, int cols,
            void* stream);

// The edit for n_ent decode entries: out[out_row[i]][j] -= dir[j] * (s_i . h16[x_row[i]]), s_i the float32 [n_ff]
// vector at edit_off of down segment seg_ptr[i]. dir: device float [n_embd].
void fp8_edit_mv(const unsigned long long* seg_ptr, int n_ent, int64_t edit_off, const int32_t* x_row, const void* h16,
                 int64_t x_stride, const int32_t* out_row, float* out, int64_t out_stride, const float* dir, int n_embd,
                 int n_ff, void* stream);

// The batched prompt product: trellis_gemm's contract (model/trellis_gemm.hpp) for an FP8 projection.
void fp8_gemm(const unsigned long long* segs, const int32_t* row_lo, const int32_t* row_hi, int n_exp, int max_rows,
              const float* X, const int32_t* x_src, int64_t ldx, float* Y, int64_t ldy, int y_col0, int rows, int cols,
              int64_t weight_off, void* stream);

// The edit for the batched path: for expert q's rows r in [row_lo[q], row_hi[q]):
// Y[r][j] -= dir[j] * (s_q . H[r]), s_q at edit_off of down segment segs[q]; H rows hold fp16 values as float (ld n_ff).
void fp8_edit_rows(const unsigned long long* segs, const int32_t* row_lo, const int32_t* row_hi, int n_exp, int max_rows,
                   int64_t edit_off, const float* H, float* Y, int64_t ldy, const float* dir, int n_embd, int n_ff, void* stream);

}  // namespace qe::model
