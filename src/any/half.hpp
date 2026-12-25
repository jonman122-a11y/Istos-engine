// Half precision and BF16 to and from 32 bits, for the file's reader and the processor's programs.
#pragma once
#include <cstdint>
#include <cstring>

namespace any {

inline float half(uint16_t h) {   // exact
    const uint32_t sign = uint32_t(h & 0x8000) << 16, e = h >> 10 & 31, m = h & 1023;
    uint32_t bits;
    if (!e) { const float v = float(m) * 5.9604644775390625e-8f; return sign ? -v : v; }
    bits = e == 31 ? sign | 0x7f800000u | m << 13 : sign | (e + 112) << 23 | m << 13;
    float f; std::memcpy(&f, &bits, 4); return f;
}
inline float brain(uint16_t h) { const uint32_t b = uint32_t(h) << 16; float f; std::memcpy(&f, &b, 4); return f; }

// To the nearest, ties to even, as GLSL's packHalf2x16 does on the cards this was checked on.
inline uint16_t to_half(float f) {
    uint32_t x; std::memcpy(&x, &f, 4);
    const uint32_t s = (x >> 16) & 0x8000u, mag = x & 0x7fffffffu;
    if (mag >= 0x7f800000u) return uint16_t(s | 0x7c00u | (mag > 0x7f800000u ? 0x200u : 0u));
    if (mag >= 0x477ff000u) return uint16_t(s | 0x7c00u);          // rounds to infinity
    if (mag < 0x33000001u) return uint16_t(s);                      // rounds to zero
    const int e = int(mag >> 23) - 127;
    uint32_t m = (mag & 0x7fffffu) | 0x800000u;
    if (e < -14) {                                                   // subnormal
        const int shift = -e - 1;                                    // 14..24
        const uint32_t kept = m >> shift, rest = m & ((1u << shift) - 1), halfway = 1u << (shift - 1);
        return uint16_t(s | (kept + ((rest > halfway) || (rest == halfway && (kept & 1)))));
    }
    const uint32_t kept = m >> 13, rest = m & 0x1fffu;
    const uint32_t h = (uint32_t(e + 15) << 10) + (kept & 0x3ffu) + ((rest > 0x1000u) || (rest == 0x1000u && (kept & 1)));
    return uint16_t(s | h);
}

}  // namespace any
