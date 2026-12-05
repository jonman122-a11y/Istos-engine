// M7 dequant ops: decode packed GGUF weight rows to float32 on the GPU, bit-exactly the values the Python trainer's
// decoders produce (scripts/team_testing/flash_compact_deep.py dequant(), which is bit-exact against gguf-py and, for
// Q2_0, Strata). See common.hpp for the conventions.
//
// Every float32 operation is performed in the trainer's order with explicit round-to-nearest intrinsics (no fused
// multiply-add), so the results match bit for bit.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>
#include <string>

namespace qe::train {

// ggml type ids: 8 Q8_0, 12 Q4_K, 13 Q5_K, 14 Q6_K, 18 IQ3_XXS, 20 IQ4_NL, 21 IQ3_S, 22 IQ2_S, 23 IQ4_XS, 30 BF16,
// 42 Q2_0 (Strata's: F16 scale + 64 two-bit codes, value (q - 1) * d).
// Values per block and bytes per block; false for an unsupported type.
bool dequant_block_geometry(int qtype, int& values, int& bytes);

// Decode contiguous blocks. packed_device holds n_values / values-per-block blocks; n_values must be a multiple of
// the block size; out_device receives n_values floats.
bool dequant_rows(const void* packed_device, int qtype, int64_t n_values, float* out_device, std::string& err,
                  cudaStream_t stream = 0);

}  // namespace qe::train
