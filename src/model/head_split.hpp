// The Q6_K output head in two reads (Hermes E2, ported by Artemis): the window's logits for every vocabulary row that
// can reach a bounded top-k, the same bits as the dense head (strata's IlQ6K kernel), with the lowest finite float in
// every other row. QE_HEAD_SPLIT selects it in layer_replay.cpp; see head_split.cu for the bound and the arithmetic.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>

namespace qe::model {

// The head reordered once at load (1,688 bytes a row against Q6_K's 1,680): the four leading bits of each weight, its
// two trailing bits, the int8 sub-scales and fp16 block scales unchanged, and two norms per row. Device memory.
struct SplitHead {
    int64_t rows = 0, n_in = 0;           // vocabulary rows, row width (a multiple of 256)
    void* hi = nullptr;                   // [rows][n_in / 16] uint2: weight pairs' leading nibbles, in order
    uint32_t* lo = nullptr;               // [rows][n_in / 16] the trailing bit pairs (byte order kSplitOrder)
    int8_t* s = nullptr;                  // [rows][n_in / 16] Q6_K sub-scales
    uint16_t* d = nullptr;                // [rows][n_in / 256] Q6_K block scales (fp16 bits)
    float* bound = nullptr;               // [rows][2]: ||w - m||_2 and ||w||_2, rounded up (m: the midpoint row)
    // the window's scratch (kMaxT positions)
    void* act = nullptr;                  // [kMaxT][n_in / 16] int4: the q8_1 values, 16 a group, in split order
    float* xd = nullptr;                  // [kMaxT][n_in / 32] the q8_1 block scales
    float* xnorm = nullptr;               // [kMaxT] ||x||_2 of the q8_1 values, rounded up
    float* upper = nullptr;               // [kMaxT][rows] the upper bound of each row's score
    float* seeds = nullptr;               // [kMaxT][kBuckets] the exact scores of the bucket winners
    float* cut = nullptr;                 // [kMaxT] the k-th seed score
    unsigned long long* keys = nullptr;   // [kMaxT][kBuckets] (midpoint score, row) maxima
    int* count = nullptr;                 // kept rows
    int* k = nullptr;                     // the cut's rank (1..20), read by the kernels: a captured graph follows it
    int* ids = nullptr;                   // [rows] kept row ids
    size_t bytes = 0;                     // device bytes held
    static constexpr int kMaxT = 4, kBuckets = 256;
};

// Reorder the device Q6_K head `q6k` (rows x n_in / 256 blocks of 210 bytes) into `h`, then decode both layouts and
// compare every weight (false and a message on any difference, a non-Q6_K row width or an allocation failure).
bool split_head_build(const void* q6k, int64_t rows, int64_t n_in, SplitHead& h, std::string& err, cudaStream_t stream);
void split_head_free(SplitHead& h);

// The rank k (1..20) of the cut the next windows use, written to h.k on `stream` (a captured graph reads it there).
void split_head_set_k(const SplitHead& h, int k, cudaStream_t stream);

// The logits of T (1..kMaxT) positions from the head's q8_1 activation (T x n_in / 32 blocks, as native_quantize_q8_1
// writes them): every row whose upper bound reaches the k-th (h.k) seed score of some position gets its exact score
// (the dense head's bits), every other row the lowest finite float. A non-finite midpoint score is written as is, so
// logits_nonfinite_rows still sees it. Launches only (graph-capturable); `logits` holds T x rows floats.
void split_head_logits(const SplitHead& h, const void* x_q8_1, int T, float* logits, cudaStream_t stream);

// Every row's exact score (the dense head's bits), any T. With it the file's own Q6_K blocks need not stay on the card.
void split_head_dense(const SplitHead& h, const void* x_q8_1, int T, float* logits, cudaStream_t stream);

// Shadow check of a split result against the dense head's: counts (accumulated into `stats`, kShadowStats ints, device
// memory) windows, kept rows, kept rows whose bits differ from dense, dropped rows whose dense score reaches the cut
// of a position (a bound failure), the most rows kept in one window, and the windows that kept over 10% of the rows
// (the slow ones: a flat distribution keeps many). Launches only.
inline constexpr int kShadowStats = 6;
void split_head_compare(const SplitHead& h, const float* dense, const float* split, int T, int* stats, cudaStream_t stream);

}  // namespace qe::model
