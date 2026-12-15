// src/areas/deepseek41/ds41_t16.hpp - the T16 trellis expert types (GGUF types 1010, 1011, 1012: 1.5, 2 and 2.5
// bits per weight) of the dsx T16 DeepSeek-V4.1-Flash file, CPU reference side. Based on the dsx MIT format specification.
//
// One expert matrix (k inputs -> n outputs) is one blob: trellis | suh f16[k] | svh f16[n], and
//     y = svh * had128( had128(x * suh) . W_inner )
// with had128 the orthonormal Walsh-Hadamard transform (natural order) over each consecutive 128 values.
// W_inner [k][n] is stored as 16x16 tiles in tile-column order (tile (kb, nb) at nb * k/16 + kb), each one circular
// bit stream of 256K bits (byte 0 = bits 0..7, most significant first). Position t = input t % 16, output t / 16;
// its 16-bit state is the window ending (exclusive) at end(t), and the value comes from a 511-entry table.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace qe::ds41::t16 {

constexpr uint32_t kTypeK15 = 1010, kTypeK2 = 1011, kTypeK25 = 1012;

/// Twice the bits per weight (3, 4, 5) for a T16 type, 0 for any other type.
inline int k2_of(uint32_t type) {
    return type == kTypeK15 ? 3 : type == kTypeK2 ? 4 : type == kTypeK25 ? 5 : 0;
}
inline const char* type_name(uint32_t type) {
    return type == kTypeK15 ? "T16_K1.5" : type == kTypeK2 ? "T16_K2" : type == kTypeK25 ? "T16_K2.5" : "?";
}
/// Bytes of one 16x16 tile (32K) and of one expert's blob.
inline uint64_t tile_bytes(int k2) { return (uint64_t) 16 * (uint64_t) k2; }
inline uint64_t trellis_bytes(int64_t k, int64_t n, int k2) { return (uint64_t) (k / 16) * (uint64_t) (n / 16) * tile_bytes(k2); }
inline uint64_t matrix_bytes(int64_t k, int64_t n, int k2) { return trellis_bytes(k, n, k2) + 2 * (uint64_t) k + 2 * (uint64_t) n; }

inline float half_to_float(uint16_t h) {
    const uint32_t s = (uint32_t) (h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023;
    uint32_t b;
    if (e == 0) {
        if (m == 0) b = s;
        else {   // subnormal: m * 2^-24
            float f = (float) m * 5.9604644775390625e-8f;
            std::memcpy(&b, &f, 4);
            b |= s;
        }
    } else if (e == 31) b = s | 0x7F800000u | (m << 13);
    else b = s | ((e + 112) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}

/// Round a double to the nearest fp16 (ties to even), once. Finite normal/subnormal range only (enough here).
inline uint16_t double_to_half(double v) {
    const uint16_t s = std::signbit(v) ? 0x8000 : 0;
    double a = std::fabs(v);
    if (a == 0) return s;
    if (a >= 65520.0) return (uint16_t) (s | 0x7C00);
    int ex;
    std::frexp(a, &ex);            // a = f * 2^ex, f in [0.5, 1)
    int e = ex - 1;                // a in [2^e, 2^(e+1))
    if (e < -14) e = -14;          // subnormals share the 2^-24 step
    const double step = std::ldexp(1.0, e - 10);
    double q = a / step;           // exact (power-of-two scale)
    double fl = std::floor(q);
    const double rem = q - fl;
    if (rem > 0.5 || (rem == 0.5 && std::fmod(fl, 2.0) != 0)) fl += 1;
    // fl * step, re-encoded
    const double r = fl * step;
    if (r >= 65520.0) return (uint16_t) (s | 0x7C00);
    int rx;
    std::frexp(r, &rx);
    int re = rx - 1;
    if (re < -14) return (uint16_t) (s | (uint16_t) std::lround(r / std::ldexp(1.0, -24)));   // subnormal
    const uint16_t mant = (uint16_t) std::lround(r / std::ldexp(1.0, re - 10)) - 1024;
    return (uint16_t) (s | (uint16_t) ((re + 15) << 10) | mant);
}

/// The 511 code values as fp16 bit patterns: fp16(fma(fp16(1024 + b), fp16 0x20E6, fp16 0xCA1E)), b = 0..510.
/// The product of two fp16 values and its sum with a third are exact in double, so this rounds once.
inline const std::vector<uint16_t>& value_table_bits() {
    static const std::vector<uint16_t> t = [] {
        std::vector<uint16_t> v(511);
        const double mul = half_to_float(0x20E6), add = half_to_float(0xCA1E);
        for (int b = 0; b < 511; ++b) v[(size_t) b] = double_to_half((double) (1024 + b) * mul + add);
        return v;
    }();
    return t;
}
inline const std::vector<float>& value_table() {
    static const std::vector<float> t = [] {
        std::vector<float> v(511);
        for (int b = 0; b < 511; ++b) v[(size_t) b] = half_to_float(value_table_bits()[(size_t) b]);
        return v;
    }();
    return t;
}
/// Code index b (0..510) of a 16-bit state.
inline int code_of(uint32_t state) {
    const uint32_t p = (state * 0x3A2Fu) & 0xFFFFu;
    return (int) ((p & 0xFF) + (p >> 8));
}

/// First bit of position t's 16-bit window in a tile stream of 256K bits (depends only on t and K).
inline uint32_t window_start(int t, int k2) {
    const uint32_t nbits = 128u * (uint32_t) k2, t1 = (uint32_t) t + 1;
    const uint32_t end = (k2 & 1) ? t1 * (uint32_t) (k2 / 2) + t1 / 2 : t1 * (uint32_t) (k2 / 2);
    return (end + nbits - 16) % nbits;
}
/// Position t's state in one tile (bits read MSB first, wrapping around the stream).
inline uint32_t tile_state(const uint8_t* tile, int t, int k2) {
    const uint32_t nbits = 128u * (uint32_t) k2;
    uint32_t pos = window_start(t, k2), s = 0;
    for (int i = 0; i < 16; ++i) {
        s = (s << 1) | ((tile[pos >> 3] >> (7 - (pos & 7))) & 1u);
        if (++pos == nbits) pos = 0;
    }
    return s;
}

/// W_inner [k][n] of one expert blob as fp16 bit patterns (the stored values exactly).
inline void decode_inner_bits(const uint8_t* blob, int64_t k, int64_t n, int k2, uint16_t* w) {
    const auto& vt = value_table_bits();
    const int64_t kt = k / 16, nt = n / 16;
    const uint64_t tb = tile_bytes(k2);
    for (int64_t nb = 0; nb < nt; ++nb)
        for (int64_t kb = 0; kb < kt; ++kb) {
            const uint8_t* tile = blob + (uint64_t) (nb * kt + kb) * tb;
            for (int t = 0; t < 256; ++t) {
                const int64_t i = kb * 16 + t % 16, o = nb * 16 + t / 16;
                w[i * n + o] = vt[(size_t) code_of(tile_state(tile, t, k2))];
            }
        }
}

/// Orthonormal Walsh-Hadamard transform (natural order) in place over each consecutive 128 values.
template <typename T>
inline void had128(T* v, int64_t len) {
    for (int64_t b = 0; b < len; b += 128) {
        T* x = v + b;
        for (int h = 1; h < 128; h *= 2)
            for (int i = 0; i < 128; i += 2 * h)
                for (int j = i; j < i + h; ++j) {
                    const T a = x[j], c = x[j + h];
                    x[j] = a + c;
                    x[j + h] = a - c;
                }
        const T sc = (T) (1.0 / std::sqrt(128.0));
        for (int i = 0; i < 128; ++i) x[i] *= sc;
    }
}

/// y = svh * had128(had128(x * suh) . W_inner) for one expert blob, in double (the CPU reference).
inline void forward_ref(const uint8_t* blob, int64_t k, int64_t n, int k2, const float* x, std::vector<uint16_t>& w,
                        double* y) {
    w.resize((size_t) (k * n));
    decode_inner_bits(blob, k, n, k2, w.data());
    const uint8_t* sc = blob + trellis_bytes(k, n, k2);
    uint16_t hv;
    std::vector<double> xs((size_t) k), z((size_t) n, 0.0);
    for (int64_t i = 0; i < k; ++i) {
        std::memcpy(&hv, sc + 2 * i, 2);
        xs[(size_t) i] = (double) x[i] * half_to_float(hv);
    }
    had128(xs.data(), k);
    for (int64_t i = 0; i < k; ++i) {
        const double a = xs[(size_t) i];
        const uint16_t* row = w.data() + i * n;
        for (int64_t o = 0; o < n; ++o) z[(size_t) o] += a * half_to_float(row[o]);
    }
    had128(z.data(), n);
    for (int64_t o = 0; o < n; ++o) {
        std::memcpy(&hv, sc + 2 * k + 2 * o, 2);
        y[o] = z[(size_t) o] * half_to_float(hv);
    }
}

}  // namespace qe::ds41::t16
