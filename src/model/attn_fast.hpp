// The attention of a decode step's rows (and of the draft layer) over the selected cells of an INT8 cache.
#pragma once

#include "strata/kernels/qsa_decode_attn.hpp"

#include <cstdint>

namespace qe::model {

// strata's qsa_decode_attn_batch reads the values of a block's 64 cells one after the other, each step of the loop
// waiting for its cell before it asks for the next: a launch took 33 us or more, however short the text. Here a block
// asks for many cells at once, keeps the query in registers instead of reading it again for every cell, and sums the
// eight heads' products together. The operations on the numbers and their order are strata's: the results are the same bits.
//
// A place of the selection without a cell is read at row 0 of the pools and given weight 0, so row 0 must hold finite
// values. It does: the engine's pages lie in the order of the text, and the first token fills row 0.
//
// QE_ATTN_FAST=0 keeps strata's kernels; so do other cache formats, other head counts and Pascal. Same arguments as
// strata::kernels::qsa_decode_attn_batch.
void attn_decode_batch(const float* q, const strata::kernels::QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                       int64_t cap, const strata::kernels::QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream);

}  // namespace qe::model
