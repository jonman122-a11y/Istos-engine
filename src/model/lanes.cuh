// Device helpers shared by the kernels of a decode step (gr_q8.cu, bf16_rows.cu, attn_fast.cu). For .cu files only.
#pragma once

#include <cuda_fp16.h>

#include <cstdint>

#if defined(QE_PASCAL)
#define QE_GRID_CONSTANT   // __grid_constant__ needs sm_70
#else
#define QE_GRID_CONSTANT __grid_constant__
#endif

namespace qe::model::lanes {

__device__ __forceinline__ float moved(float v, int o) { return __shfl_xor_sync(0xffffffffu, v, o); }   // the value of lane ^ o
__device__ __forceinline__ float half_of(uint32_t h) { return __half2float(__ushort_as_half((unsigned short) h)); }
// Asks for a 128-byte line without waiting for it, as NVIDIA's CCCL does it (cub transform.cuh).
__device__ __forceinline__ void prefetch_line(const void* p) {
    asm volatile("prefetch.global.L2 [%0];" : : "l"(__cvta_generic_to_global(p)) : "memory");
}

// d * q for the four int8 of a word. The byte with its sign bit turned (q + 128) goes into the low mantissa bits of
// 2^19 + b or 2^11 + b, and one fused step takes the rest off: d comes from an fp16 (11 significant bits), so every term
// and the result are exact - d * (float) q without the card's narrow int-to-float unit. A zero is always +0.
__device__ __forceinline__ void four(uint32_t q, float d, float* w) {
    const uint32_t lo = q << 4, hi = q >> 12;
    const float c19 = d * -524416.0f, c11 = d * -2176.0f;   // -(2^19 + 128), -(2^11 + 128)
    w[0] = fmaf(__uint_as_float((lo & 0x00000ff0u) ^ 0x49000800u), d, c19);
    w[1] = fmaf(__uint_as_float((lo & 0x000ff000u) ^ 0x45080000u), d, c11);
    w[2] = fmaf(__uint_as_float((hi & 0x00000ff0u) ^ 0x49000800u), d, c19);
    w[3] = fmaf(__uint_as_float((hi & 0x000ff000u) ^ 0x45080000u), d, c11);
}

}  // namespace qe::model::lanes
