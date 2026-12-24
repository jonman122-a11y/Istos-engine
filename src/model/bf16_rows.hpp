// Products of the small BF16 matrices (router, shared expert's gate, indexer) with the rows of a decode step.
#pragma once

#include <cstdint>

namespace qe::model {

// strata's bf16_gemv_fp32_mmvf_multi gives every matrix row a block of its own, and each block fetches the inputs of all
// tokens again: a router (256 rows, 1 MB) took 1.5 times as long with four tokens as with one. Here a block takes four
// rows, all its fetches are under way before the first product, and the sums of its rows and tokens run together. A
// second matrix on the same input can share the launch: the shared expert's gate goes with the router. The operations
// and their order are strata's, so the results are the same bits.
//
// QE_BF16_ROWS=0 keeps strata's launches. Not on Pascal.

struct Bf16Rows {
    const uint16_t* w = nullptr;   // [rows][n_in] BF16
    float* y = nullptr;            // y[t * ldy + r]
    int64_t ldy = 0;
    int64_t rows = 0;
};
// Whether bf16_rows serves this shape. A fixed property of the process, so callers may plan by it.
bool bf16_rows_apply(int64_t n_in, int T);
// y = w x for the T tokens x[t * ldx + i]; `more`: a second matrix on the same input (null: none). Throws on a failed launch.
void bf16_rows(int T, const float* x, int64_t ldx, int64_t n_in, const Bf16Rows& first, const Bf16Rows* more, void* stream);

}  // namespace qe::model
