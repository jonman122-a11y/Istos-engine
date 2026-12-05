// Vendored from Strata (MIT licence), speed-v2 tree 78c1fda0, path include/strata/kernels/q8_1_finite.hpp.
// Copyright (c) 2026 Niko1221 and the Strata contributors. Full notice: vendor/strata/LICENSE.
// Local changes match fused Q8 arithmetic to the standalone CUDA quantizer.
// include/strata/kernels/q8_1_finite.hpp - #606: the q8_1 activation block's scale and sum, kept finite.
//
// A q8_1 block stores its scale d = amax / 127 and the sum of its 32 raw activations as fp16. A sum past 65504 (one
// massive-activation dimension among 32 values is enough) rounds to inf, and d does past amax = 8.3M; the dot
// products then read inf * 0 = NaN, and a NaN in the residual ends as one token repeated (ggml-org/llama.cpp#23606
// is the same defect). Clamped to the largest finite half, such a block gives an approximate product instead of NaN,
// and the values are held to the int8 range they then exceed. Every block that was finite before is stored bit for
// bit as before: values in (65504, 65520) round to 65504 anyway, and a finite block's |x / d| is at most 127. A NaN
// stays NaN (the comparisons are false for it), so STRATA_DBG_NAN still sees one.
#pragma once

#include <cuda_fp16.h>

namespace strata::kernels {

constexpr float kHalfMax = 65504.0f;

__device__ __forceinline__ float q8_1_finite(const float v) {
    return fabsf(v) > kHalfMax ? copysignf(kHalfMax, v) : v;
}

// The standalone CUDA quantizer uses --use_fast_math. Its producers also compute
// the network in these translation units, which require standard float division. Match
// the standalone quantizer locally without changing any upstream activation arithmetic.
__device__ __forceinline__ float q8_1_native_div(float x, float d) {
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
    float q;
    asm("div.approx.ftz.f32 %0, %1, %2;" : "=f"(q) : "f"(x), "f"(d));
    return q;
#else
    return x / d;
#endif
}

__device__ __forceinline__ float q8_1_native_add(float x, float y) {
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
    float sum;
    asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(sum) : "f"(x), "f"(y));
    return sum;
#else
    return x + y;
#endif
}

/// The block's quantized value of `xi` for the (finite) scale `d`; `amax` = 0 is an all-zero block.
template <bool FusedProducer = false>
__device__ __forceinline__ int8_t q8_1_quant(const float xi, const float d, const float amax) {
    if (amax == 0.0f) return 0;
    const float q = roundf(FusedProducer ? q8_1_native_div(xi, d) : xi / d);
    return (int8_t) (q > 127.0f ? 127.0f : q < -127.0f ? -127.0f : q);
}

__device__ __forceinline__ half2 q8_1_ds(const float d, const float sum) {
    return make_half2(__float2half(q8_1_finite(d)), __float2half(q8_1_finite(sum)));
}

}  // namespace strata::kernels
