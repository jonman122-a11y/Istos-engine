// What the processor's fast kernels read and compute. Plain declarations only: cpu_avx2.cpp and cpu_avx512.cpp are
// compiled for instructions this computer may lack, so they share no inline code with the rest. cpu_scalar.cpp is the same
// arithmetic in plain C++: it defines every result to the last bit, and the other two must give exactly its bits.
//
// A matrix is packed once at load (cpu_pack.hpp) into one of three forms:
//   Strips  the experts' formats of 1 to 3 bits (IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S): 4-bit codes into a table of
//           16 values, four rows side by side. Here it took 8 experts of a layer from
//           0.52 ms to 0.23 ms.
//   Codes   the formats of 4 to 8 bits: 4 bits or a signed byte a weight, and for each group of 16 a small scale and, in some
//           formats, a small offset, which a float of the block of 256 (or 32) turns into a and b. weight = value * a + b.
//   Floats  everything else (F32, and F16 or BF16 widened at load): 32-bit floats, a row after the other.
#pragma once
#include <cstddef>
#include <cstdint>

namespace any::cpu {

// A format's two tables. A weight is value[code] * d * scale[s]: a 4-bit code of its own, a scale d for its block of
// 256, and a 4-bit s for each half of its group of 32. The values of codes 8 to 15 are those of 0 to 7 negated.
struct Values { float value[16], scale[16]; };

// Strips of four streams: rows 4s to 4s + 3 of a matrix.
struct Strips {
    const uint8_t* codes;    // 64-byte aligned; a strip is `lines` lines of 64 bytes, a line a group of 32 of each stream:
                             // byte j of a stream's 16 holds weight j in its low half and weight j + 16 in its high half
    const uint8_t* scales;   // 4 bytes a line, one a stream: s of the first 16 weights (low half) and of the others
    const uint16_t* d;       // 4 half floats a block of 8 lines, one a stream
    const Values* values;
    uint32_t lines, strips;  // lines = n0 / 32, a multiple of 8
};

// The formats of 4 to 8 bits, with as few bytes a weight as the file itself has: a word of the model reads every dense matrix
// once, at the speed of memory, so bytes are time ( two floats for every 16 weights made a 4-bit weight cost 12 bits).
//
// A weight is value(code) * a + b. Its code is 4 bits (two a byte: weight 2i in the low half of byte i, weight 2i + 1 in the
// high half) or a signed byte. value(code) is values[code] where there is a table of 16 (4-bit codes only), else the code
// itself (0 to 15, or the signed byte). a and b belong to a group of 16 weights and are made when the row is read:
//     a = d[block] * float(sa[group])        b = dm[block] * float(sb[group])
// each one rounded product, `block` being so many groups (16 for the formats with blocks of 256, 2 for those of 32). sb and dm
// are null where the format has no offsets. With these, float(value) * a + b (a rounded product, then a rounded sum) is the
// bits decode_row gives for the weight.
struct Codes {
    const uint8_t* q;        // 64-byte aligned; row r at q + r * stride
    const int8_t* values;    // 16 of them, or null
    const int8_t* sa;        // row r, group g: sa[r * groups + g]
    const int8_t* sb;        // the same for the offsets, or null
    const float* d;          // row r, block k: d[r * blocks + k]
    const float* dm;         // the same for the offsets, or null
    uint32_t n0, groups;     // numbers a row (a multiple of 32), n0 / 16
    uint32_t blocks, each;   // blocks a row, and groups a block: groups == blocks * each
    uint32_t bits;           // 4 or 8
    size_t stride;           // bytes of q from a row to the next, a multiple of 64: at least n0 / 2 or n0, the rest zeros
};

// The formats of strips, and their grids with a code a byte: four codes to an entry of IQ3's, eight to the others (cpu_pack.hpp).
enum class Form { iq3_s, iq3_xxs, iq2_s, iq2_xs, iq2_xxs, iq1_m };
struct Grids {
    const uint32_t *iq3_s, *iq3_xxs;                      // 512, 256
    const uint64_t *iq2_s, *iq2_xs, *iq2_xxs, *iq1_m;     // 1024, 512, 256, 4096 (the grid's entry, and 2048 where an eighth is taken away)
    const uint64_t *signs, *even;                         // 8 where a weight is negative: by eight bits, and by seven whose eighth makes their number even
};

struct Kernels {
    const char* name;

    // A row of the file (`blocks` blocks of 256 weights, block_bytes each) as a stream of a strip: group g's 16 bytes at codes + 64g.
    void (*unpack)(const Grids& t, Form form, const uint8_t* row, uint32_t blocks, size_t block_bytes, uint8_t* codes);

    // The sum of a[i] * b[i]. Sixteen running sums; element i adds its product to sum i % 16, fused (one rounding), in order.
    // The result adds the sums i and i + 8, then i and i + 4, i + 2, i + 1. The other kernels fold their sums the same way.
    float (*dot)(const float* a, const float* b, size_t n);

    // out[4s + k] = stream k of strip s . x, for the strips from..to. Sixteen running sums to a stream; weight j of a group of
    // 32 (j < 16) adds (w[j] * x[j]) * lo to sum j, the product rounded and the addition fused, then weight j + 16 adds
    // (w[j + 16] * x[j + 16]) * hi to sum j; lines in order. w is value[code], lo and hi are d * scale[s] of the two halves.
    void (*sums)(const Strips& m, const float* x, float* out, uint32_t from, uint32_t to);

    // The rows from..to of a matrix in codes, times `words` inputs at once (1 to 8): out[(r - from) * words + t] = row r . x[t].
    // For each input sixteen running sums; group g adds (float(value(code[j])) * x[t][16g + j]) * a[g] to sum j, the product
    // rounded and the addition fused, groups in order. Where there are offsets the result is the folded sums plus
    // dot(b of the row, sx[t], groups), sx[t][g] being the sum of x[t] over group g, which the caller made. Every input's
    // result is what the same call with that input alone gives, to the last bit: a matrix is read once for a window of words.
    void (*rows)(const Codes& m, const float* const* x, const float* const* sx, uint32_t words, float* out, uint32_t from, uint32_t to);

    // Row r of a matrix in codes as floats: out[i] = float(value(code[i])) * a[g] + b[g], the product rounded, then the sum
    // rounded (not fused; nothing is added where there are no offsets): the bits that decode_row gives for the same weight.
    void (*floats)(const Codes& m, uint32_t r, float* out);

    // sx[g] = the sum of x over group g, for g < groups: x[16g] + x[16g + 1] + ... in that order.
    void (*group_sums)(const float* x, uint32_t groups, float* sx);

    // The loops between the products (WRITENORM and DELTA). Every product and every sum here is rounded by itself, none is
    // fused, and a long sum goes to sixteen running sums as in dot().
    // state[i] = (state[i] + open * own[i]) + shared * more[i], the last part only where more is not null. Returns the sum of
    // the squares of what it wrote.
    float (*blend)(float* state, const float* own, float open, const float* more, float shared, size_t n);
    // out[i] = (x[i] * scale) * w[i], and where halves is not null halves[i] = that number as shorter() has it: a 32nd of it,
    // held to the largest half, rounded away from zero at a tie, and 0x7e00 for what is no number or infinite.
    void (*scaled)(const float* x, float scale, const float* w, float* out, uint16_t* halves, size_t n);
    // s[i] *= keep, then known = the sum of s[i] * k[i] and said = the sum of s[i] * q[i].
    void (*decay)(float* s, float keep, const float* k, const float* q, size_t n, float* known, float* said);
    // s[i] += step * k[i].
    void (*add)(float* s, float step, const float* k, size_t n);
};

extern const Kernels scalar_kernels, avx2_kernels, avx512_kernels;

// The fastest the processor and the system can run: AVX-512 (F, BW, DQ, VL) with the system keeping the wide registers, else
// AVX2 with FMA and F16C, else the plain ones. ISTOS_CPU_KERNELS=scalar|avx2|avx512 asks for one of them.
const Kernels& kernels();

}  // namespace any::cpu
