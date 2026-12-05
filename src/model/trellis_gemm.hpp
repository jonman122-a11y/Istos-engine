// Trellis experts in the batched prompt path: a grouped product over many rows per expert on the tensor cores.
// For each expert q of a group, rows [bounds[q], bounds[q + 1]) of the chunk's expert-sorted rows:
//   Y[r][y_col0 + f] = scale[f] * sum_c lut[index(f, c)] * fp16(X[x_src[r]][c])
// with fp16 operands (the table values and the rounded inputs are exact in fp16) and float32 accumulation (WMMA
// 16x16x16), the decode kernel's arithmetic up to summation order (model/trellis_expert.hpp). A block decodes a 64-row
// by 16-column slice of the expert's tiles into shared memory once for up to 64 of its input rows.
#pragma once

#include <cstddef>
#include <cstdint>

namespace qe::model {

// blobs: device array of n_exp device pointers (each expert's blob, or directly its segment with seg_off 0); seg_off:
// the projection's segment offset in the blob; row_lo / row_hi: device, the n_exp experts' absolute row ranges
// [row_lo[q], row_hi[q]) (contiguous bounds b: row_lo = b, row_hi = b + 1); max_rows: the largest range (sizes the grid); X: [..][ldx] float, read at row x_src[r] (x_src nullptr: row r); Y: [..][ldy]
// float, written at row r, columns y_col0 .. y_col0 + rows - 1. rows / cols: the projection's output and input sizes
// (multiples of 64 and 16); k: bits per weight (1..4); lut: device fp16 [4096]. Throws std::runtime_error.
void trellis_gemm(const unsigned long long* blobs, uint64_t seg_off, const int32_t* row_lo, const int32_t* row_hi, int n_exp, int max_rows,
                  const float* X, const int32_t* x_src, int64_t ldx, float* Y, int64_t ldy, int y_col0, int rows, int cols,
                  int k, const void* lut, void* stream);

// H[r][i] = fp16(silu(GU[r][i]) * GU[r][ff + i]) stored as float (the decode kernel's h16 values) for rows
// [r0, r0 + n_rows); GU rows have ld 2 * ff.
void trellis_swiglu_rows(const float* GU, float* H, int64_t r0, int64_t n_rows, int ff, void* stream);

}  // namespace qe::model
