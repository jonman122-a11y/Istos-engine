// The block scores of the sparse attention (QSA) for a prompt batch, in tiles: the same bits as strata's qsa_block_scores.
// That kernel launches one thread block per eight context blocks and query over the whole window, and most of them find
// nothing to score. This one covers the filled part of the context only and reads every key once for 32 queries.
// QE_QSA_TILES selects it in layer_replay.cpp; see qsa_tiles.cu for the arithmetic.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace qe::model {

// Scores of `nq` queries whose step records are at `steps` (strata's kStepCount fields each, positions rising) against the
// pooled index keys: scores[q * max_blocks + b] for every b up to the query's own last block. `full_blocks` is the last
// query's count of completed blocks. Launches only.
void qsa_scores_tiled(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int nq,
                      int64_t max_blocks, int64_t full_blocks, float* scores, cudaStream_t stream);

// Shadow check: adds the scores compared and those whose bits differ to stats[0] and stats[1] (device memory).
void qsa_scores_compare(const float* a, const float* b, const int32_t* steps, int nq, int64_t max_blocks,
                        unsigned long long* stats, cudaStream_t stream);

}  // namespace qe::model
