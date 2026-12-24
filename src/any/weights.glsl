// Decode 32 weights of a row: group g of the row that starts at word `row`. One body per format, chosen at build time.
// The bit layouts are those of align_row() in gguf.hpp.
// MOST_CHOSEN: the most words read in one go, so the most that one expert gathers.
#define MOST_CHOSEN 2048
// codes() leaves the scaling to the caller: a weight is s[half] * c + m[half], where a half is 16 weights. A product with an
// input then scales once per half and not once per weight.
#if defined(Q_F32) || defined(Q_BF16) || defined(Q_Q4_K) || defined(Q_Q5_K) || defined(Q_Q8_0)
// The same words, four at a time: these formats lie on multiples of 16 bytes, and one wide read costs a lane as much as a narrow one.
layout(std430, binding = 0) readonly buffer W4 { uvec4 w4[]; };
#endif
#include "short.glsl"
uint byteAt(uint base, uint i) { return bitfieldExtract(w[base + (i >> 2)], int((i & 3u) << 3), 8); }
vec4 spread(uint u) { return vec4(u & 255u, (u >> 8) & 255u, (u >> 16) & 255u, u >> 24); }
#if defined(Q_IQ4_NL) || defined(Q_IQ4_XS)
// -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113: eight codes n of a word at once, to bytes moved up by
// 139. A byte is 16 (n + 1, or n for 0 and from 8 on) + a rest below 16, and the rest's bits are plain functions of the code's
// bits. The first, third, ... code go to x, the others to y. Looked up one by one they cost twice the time of a whole product.
uvec2 curve(uint v) {
    uint a = v, b = v >> 1, c = v >> 2, d = v >> 3;
    uint more = (~d & (a | b | c)) & 0x11111111u;
    uint r3 = ((~d & ((~c & (~a | b)) | (c & ~b))) | (d & ((~b & ~c) | (a & b & c)))) & 0x11111111u;
    uint r2 = ((~d & (~a & ~(b ^ c))) | (d & ((b & (c | ~a)) | (~a & ~b & ~c)))) & 0x11111111u;
    uint r1 = (~d & ((a & ~c) | (~a & ~b & c))) & 0x11111111u;
    uint r0 = ((~d & ((a & ~b & ~c) | (b & c))) | (d & (a & b & ~c))) & 0x11111111u;
    uint high = v + more, low = r0 | (r1 << 1) | (r2 << 2) | (r3 << 3);
    return uvec2(((high & 0x0f0f0f0fu) << 4) | (low & 0x0f0f0f0fu), (high & 0xf0f0f0f0u) | ((low >> 4) & 0x0f0f0f0fu));
}
#endif
#if defined(Q_Q5_0) || defined(Q_Q5_1)
// The fifth bits of four neighbours, each at bit 4 of its byte.
uint fifth(uint high, uint j) { uint b = high >> (4u * j); return ((b & 1u) << 4) | ((b & 2u) << 11) | ((b & 4u) << 18) | ((b & 8u) << 25); }
#endif
#if defined(Q_IQ1_S) || defined(Q_IQ1_M) || defined(Q_IQ2_XXS) || defined(Q_IQ2_XS) || defined(Q_IQ2_S) || defined(Q_IQ3_XXS) || defined(Q_IQ3_S)
// IQ1 to IQ3 name groups of weights by their place in a codebook (grids.h).
#include "grids.h"
// Every codebook, one after another, as grid_bytes() of gguf.hpp lays them out: a byte a value, eight or four to an entry. As a
// constant inside the shader a codebook was read several times slower, and from its 2 or 3-bit codes a third slower.
layout(std430, binding = 4) readonly buffer Grids { uint grid[]; };
const uint book =
#if defined(Q_IQ1_S) || defined(Q_IQ1_M)
    0;
#else
    4 * (GRID_IQ1_WORDS
#ifndef Q_IQ2_XXS
    + GRID_IQ2_XXS_WORDS
#ifndef Q_IQ2_XS
    + GRID_IQ2_XS_WORDS
#ifndef Q_IQ2_S
    + GRID_IQ2_S_WORDS
#endif
#endif
#endif
    )
#ifdef Q_IQ3_S
    + 2 * GRID_IQ3_XXS_WORDS
#endif
    ;
#endif
#ifdef STAGED   // the program copies the codebook into shared memory before it reads weights: stage() and a barrier
const uint book_words =
#if defined(Q_IQ1_S) || defined(Q_IQ1_M)
    4 * GRID_IQ1_WORDS;
#elif defined(Q_IQ2_XXS)
    4 * GRID_IQ2_XXS_WORDS;
#elif defined(Q_IQ2_XS)
    4 * GRID_IQ2_XS_WORDS;
#elif defined(Q_IQ2_S)
    4 * GRID_IQ2_S_WORDS;
#elif defined(Q_IQ3_XXS)
    2 * GRID_IQ3_XXS_WORDS;
#else
    2 * GRID_IQ3_S_WORDS;
#endif
shared uint staged[book_words];
void stage() { for (uint i = gl_LocalInvocationIndex; i < book_words; i += gl_WorkGroupSize.x) staged[i] = grid[book + i]; }
uvec2 eight(uint i) { return uvec2(staged[2u * i], staged[2u * i + 1u]); }
uint four(uint i) { return staged[i]; }
#else
uvec2 eight(uint i) { return uvec2(grid[book + 2u * i], grid[book + 2u * i + 1u]); }
uint four(uint i) { return grid[book + i]; }
#endif
// Four values, those negative whose bit is set, the first by the lowest: signed bytes, or moved up by 128 to be spread.
uint turned(uint e, uint bits) {
    uint t = ((bits & 15u) * 0x00204081u) & 0x01010101u;   // a bit to a byte
    uint v = (e ^ ((t << 8) - t)) + t;
#ifdef INT_IN
    v ^= 0x80808080u;
#endif
    return v;
}
#ifdef INT_IN
#define MOVED 0.0
#define AROUND_ZERO   // nothing to add to the products: m is 0
// Codes 0 to 2 that stand for c - 1.125 or c - 0.875, as eight times that.
uint eighths(uint e, bool lower) { return ((e << 3) + (lower ? 0x77777777u : 0x79797979u)) ^ 0x80808080u; }
#else
#define MOVED -128.0
#endif
// Sign tables hold the seven bits of their index and a parity bit on top.
uint even(uint signs) { return signs | (uint(bitCount(signs)) << 7); }
#endif
#if defined(Q_F32) || defined(Q_F16) || defined(Q_BF16)
#define PLAIN
#endif

#ifdef INT_IN   // the codes as four signed bytes to a word, for the card's integer dot product
#define CODES uvec4 c[2]
#define PUT(j, v) c[j] = v
#define WORD(j, v) c[(j) >> 2][(j) & 3u] = (v)   // one word of four codes at a time
// Codes go in around zero: the input's rounding is multiplied by them, and unmoved ones would double the error. half_ is half their
// range, fill the bits from there to the top of a byte.
uvec4 centred(uvec4 v, uint half_, uint fill) { v ^= half_ * 0x01010101u; return v | (v & (half_ * 0x01010101u)) * fill; }
uint centred(uint v, uint half_, uint fill) { v ^= half_ * 0x01010101u; return v | (v & (half_ * 0x01010101u)) * fill; }
#else
#define CODES vec4 c[8]
#define WORD(j, v) c[j] = spread(v)
#define PUT(j, v) c[4u * (j)] = spread((v).x), c[4u * (j) + 1u] = spread((v).y), c[4u * (j) + 2u] = spread((v).z), c[4u * (j) + 3u] = spread((v).w)
#endif

void codes(uint row, uint g, out CODES, out vec2 s, out vec2 m) {
    s = vec2(1);
    m = vec2(0);
#if defined(Q_F32)
    for (uint j = 0; j < 8; ++j) {
        c[j] = uintBitsToFloat(w4[(row >> 2) + g * 8u + j]);
    }
#elif defined(Q_F16)
    for (uint j = 0; j < 8; ++j) { uint a = row + g * 16u + j * 2u; c[j] = vec4(unpackHalf2x16(w[a]), unpackHalf2x16(w[a + 1u])); }
#elif defined(Q_BF16)
    for (uint j = 0; j < 4; ++j) {
        uvec4 e = w4[(row >> 2) + g * 4u + j], high = e & 0xffff0000u, low = e << 16;
        c[2u * j] = uintBitsToFloat(uvec4(low.x, high.x, low.y, high.y));
        c[2u * j + 1u] = uintBitsToFloat(uvec4(low.z, high.z, low.w, high.w));
    }
#elif defined(Q_Q4_0) || defined(Q_IQ4_NL)
    uint u = row + (g >> 1) * 9u, side = g & 1u, at = u + 1u + side * 4u;
    s = vec2(unpackHalf2x16(w[u])[side]);
    for (uint j = 0; j < 4; ++j) {
        uint v = w[at + j];
#ifdef Q_IQ4_NL
        uvec2 e = curve(v);
        c[j] = spread(e.x);
        c[j + 4] = spread(e.y);
    }
    m = -139.0 * s;
#else
        c[j] = spread(v & 0x0f0f0f0fu);
        c[j + 4] = spread((v >> 4) & 0x0f0f0f0fu);
    }
    m = -8.0 * s;
#endif
#elif defined(Q_Q4_1)
    uint u = row + g * 5u;
    vec2 h = unpackHalf2x16(w[u]);
    s = h.xx;
    m = h.yy;
    for (uint j = 0; j < 4; ++j) { uint v = w[u + 1u + j]; c[j] = spread(v & 0x0f0f0f0fu); c[j + 4] = spread((v >> 4) & 0x0f0f0f0fu); }
#elif defined(Q_Q5_0)
    uint u = row + (g >> 1) * 11u, side = g & 1u, at = u + 3u + side * 4u, high = w[u + 1u + side];
    s = vec2(unpackHalf2x16(w[u])[side]);
    m = -16.0 * s;
    for (uint j = 0; j < 4; ++j) {
        uint v = w[at + j];
        c[j] = spread((v & 0x0f0f0f0fu) | fifth(high, j));
        c[j + 4] = spread(((v >> 4) & 0x0f0f0f0fu) | fifth(high, j + 4u));
    }
#elif defined(Q_Q5_1)
    uint u = row + g * 6u, high = w[u + 1u];
    vec2 h = unpackHalf2x16(w[u]);
    s = h.xx;
    m = h.yy;
    for (uint j = 0; j < 4; ++j) {
        uint v = w[u + 2u + j];
        c[j] = spread((v & 0x0f0f0f0fu) | fifth(high, j));
        c[j + 4] = spread(((v >> 4) & 0x0f0f0f0fu) | fifth(high, j + 4u));
    }
#elif defined(Q_Q8_0)
    // 256 weights in 17 reads of 16 bytes: the eight scales, then two reads for each 32 weights.
    uint u = (row >> 2) + (g >> 3) * 17u, b = g & 7u, at = u + 1u + b * 2u;
    s = vec2(unpackHalf2x16(w4[u][b >> 1])[b & 1u]);
    m = -128.0 * s;
    for (uint j = 0; j < 2; ++j) {
        uvec4 v = w4[at + j] ^ 0x80808080u;   // signed bytes, moved up by 128
        c[4u * j] = spread(v.x);
        c[4u * j + 1u] = spread(v.y);
        c[4u * j + 2u] = spread(v.z);
        c[4u * j + 3u] = spread(v.w);
    }
#elif defined(Q_IQ4_XS)
    uint u = row + (g >> 3) * 34u, b = g & 7u, head = w[u], at = u + 2u + b * 4u;
    uint n = ((w[u + 1u] >> (4u * b)) & 15u) | (((head >> (16u + 2u * b)) & 3u) << 4);
    s = vec2(unpackHalf2x16(head).x * (float(n) - 32.0));
#ifdef INT_IN   // the codes are unsigned bytes: moved down by 128 they are signed ones
    for (uint j = 0; j < 4; ++j) { uvec2 e = curve(w[at + j]) ^ 0x80808080u; WORD(j, e.x); WORD(j + 4u, e.y); }
    m = -11.0 * s;
#else
    for (uint j = 0; j < 4; ++j) { uvec2 e = curve(w[at + j]); c[j] = spread(e.x); c[j + 4] = spread(e.y); }
    m = -139.0 * s;
#endif
#elif defined(Q_Q4_K) || defined(Q_Q5_K)
#ifdef Q_Q4_K
    uint u = (row >> 2) + (g >> 3) * 9u, at = u + 1u;
#else
    uint u = (row >> 2) + (g >> 3) * 11u, at = u + 3u;
#endif
    uint b = g & 7u, r = (b & 3u) << 3;
    uvec4 head = w4[u];
    vec2 d = unpackHalf2x16(head.x);
    uint s0 = head.y >> r, s1 = head.z >> r, s2 = head.w >> r;
    bool first = b < 4u;
    s = vec2(d.x * float(first ? s0 & 63u : (s2 & 15u) | ((s0 >> 2) & 48u)));
    m = vec2(-d.y * float(first ? s1 & 63u : ((s2 >> 4) & 15u) | ((s1 >> 2) & 48u)));
    at += (b >> 1) * 2u;
    uint shift = 4u * (b & 1u);
    for (uint j = 0; j < 2; ++j) {
        uvec4 v = (w4[at + j] >> shift) & 0x0f0f0f0fu;
#ifdef Q_Q5_K
        v |= ((w4[u + 1u + j] >> b) & 0x01010101u) << 4;
#endif
#ifdef INT_IN
#ifdef Q_Q5_K
        v = centred(v, 16u, 14u);
#else
        v = centred(v, 8u, 30u);
#endif
#endif
        PUT(j, v);
    }
#ifdef INT_IN
#ifdef Q_Q5_K
    m += 16.0 * s;
#else
    m += 8.0 * s;
#endif
#endif
#elif defined(Q_Q6_K)
    uint u = row + (g >> 3) * 53u, b = g & 7u, n = b >> 2, k = b & 3u;
    int sc = int(w[u + 48u + (b >> 1)]), side = int((b & 1u) << 4);
    s = unpackHalf2x16(w[u + 52u]).x * vec2(bitfieldExtract(sc, side, 8), bitfieldExtract(sc, side + 8, 8));
    m = -32.0 * s;
    uint low = u + n * 16u + (k & 1u) * 8u, high = u + 32u + n * 8u, shift = 4u * (k >> 1);
    for (uint j = 0; j < 8; ++j) {
        uint v = ((w[low + j] >> shift) & 0x0f0f0f0fu) | (((w[high + j] >> (2u * k)) & 0x03030303u) << 4);
#ifdef INT_IN
        v = centred(v, 32u, 6u);
#endif
        WORD(j, v);
    }
#ifdef INT_IN
    m = vec2(0);
#endif
#elif defined(Q_Q3_K)
    uint u = row + (g >> 3) * 28u, b = g & 7u, at = u + 8u + (b >> 2) * 8u;
    float d = unpackHalf2x16(w[u + 27u]).x;
    for (uint h = 0; h < 2; ++h) {
        uint i = b * 2u + h;
        uint low = i < 8u ? byteAt(u + 24u, i) & 15u : byteAt(u + 24u, i - 8u) >> 4;
        s[h] = d * (float(low | (((byteAt(u + 26u, i & 3u) >> (2u * (i >> 2))) & 3u) << 4)) - 32.0);
    }
    m = -4.0 * s;
    for (uint j = 0; j < 8; ++j) c[j] = spread(((w[at + j] >> (2u * (b & 3u))) & 0x03030303u) | (((w[u + j] >> b) & 0x01010101u) << 2));
#elif defined(Q_IQ1_S)
    uint u = row + (g >> 3) * 13u, b = g & 7u, four_ = w[u + 1u + b], h = w[u + 9u + (b >> 1)] >> ((b & 1u) << 4);
    s = vec2(unpackHalf2x16(w[u]).x * float(2u * ((h >> 12) & 7u) + 1u));
    bool lower = (h & 0x8000u) != 0u;
    for (uint l = 0; l < 4; ++l) {
        uvec2 e = eight(((four_ >> (8u * l)) & 255u) | (((h >> (3u * l)) & 7u) << 8));
#ifdef INT_IN
        WORD(2u * l, eighths(e.x, lower));
        WORD(2u * l + 1u, eighths(e.y, lower));
#else
        c[2u * l] = spread(e.x) + (lower ? -1.125 : -0.875);   // a code c stands for c - 1
        c[2u * l + 1u] = spread(e.y) + (lower ? -1.125 : -0.875);
#endif
    }
#ifdef INT_IN
    s *= 0.125;
#endif
#elif defined(Q_IQ1_M)
    // The scale's four nibbles are the tops of the four halves that hold the scales of the groups.
    uint u = row + (g >> 3) * 14u, b = g & 7u, low = w[u + b], high = w[u + 8u + (b >> 1)] >> ((b & 1u) << 4);
    uint sc0 = w[u + 12u], sc1 = w[u + 13u];
    float d = unpackHalf2x16(((sc0 >> 12) & 15u) | ((sc0 >> 24) & 0xf0u) | ((sc1 >> 4) & 0xf00u) | ((sc1 >> 16) & 0xf000u)).x;
    uint scales = w[u + 12u + (b >> 2)] >> (((b >> 1) & 1u) << 4) >> (6u * (b & 1u));
    s = d * vec2(2u * (uvec2(scales, scales >> 3) & 7u) + 1u);
    for (uint l = 0; l < 4; ++l) {
        uint n = high >> (4u * l);
        bool lower = (n & 8u) != 0u;
        uvec2 e = eight(((low >> (8u * l)) & 255u) | ((n & 7u) << 8));
#ifdef INT_IN
        WORD(2u * l, eighths(e.x, lower));
        WORD(2u * l + 1u, eighths(e.y, lower));
#else
        c[2u * l] = spread(e.x) + (lower ? -1.125 : -0.875);   // a code c stands for c - 1
        c[2u * l + 1u] = spread(e.y) + (lower ? -1.125 : -0.875);
#endif
    }
#ifdef INT_IN
    s *= 0.125;
#endif
#elif defined(Q_IQ2_XXS)
    uint u = row + (g >> 3) * 17u, b = g & 7u, four_ = w[u + 1u + 2u * b], signs = w[u + 2u + 2u * b];
    s = vec2(unpackHalf2x16(w[u]).x * (0.5 + float(signs >> 28)) * 0.25);
    m = MOVED * s;
    for (uint l = 0; l < 4; ++l) {
        uvec2 e = eight((four_ >> (8u * l)) & 255u);
        uint bits = even((signs >> (7u * l)) & 127u);
        WORD(2u * l, turned(e.x, bits));
        WORD(2u * l + 1u, turned(e.y, bits >> 4));
    }
#elif defined(Q_IQ2_XS)
    uint u = row + (g >> 3) * 19u, b = g & 7u, scales = byteAt(u + 17u, b);
    s = unpackHalf2x16(w[u]).x * (0.5 + vec2(uvec2(scales, scales >> 4) & 15u)) * 0.25;
    m = MOVED * s;
    for (uint l = 0; l < 4; ++l) {
        uint k = w[u + 1u + 2u * b + (l >> 1)] >> ((l & 1u) << 4);
        uvec2 e = eight(k & 511u);
        uint bits = even((k >> 9) & 127u);
        WORD(2u * l, turned(e.x, bits));
        WORD(2u * l + 1u, turned(e.y, bits >> 4));
    }
#elif defined(Q_IQ2_S)
    uint u = row + (g >> 3) * 21u, b = g & 7u, four_ = w[u + 1u + b], signs = w[u + 9u + b], high = byteAt(u + 17u, b), scales = byteAt(u + 19u, b);
    s = unpackHalf2x16(w[u]).x * (0.5 + vec2(uvec2(scales, scales >> 4) & 15u)) * 0.25;
    m = MOVED * s;
    for (uint l = 0; l < 4; ++l) {
        uvec2 e = eight(((four_ >> (8u * l)) & 255u) | (((high >> (2u * l)) & 3u) << 8));
        WORD(2u * l, turned(e.x, signs >> (8u * l)));
        WORD(2u * l + 1u, turned(e.y, signs >> (8u * l + 4u)));
    }
#elif defined(Q_IQ3_XXS)
    uint u = row + (g >> 3) * 25u, b = g & 7u, signs = w[u + 17u + b];
    s = vec2(unpackHalf2x16(w[u]).x * (0.5 + float(signs >> 28)) * 0.5);
    m = MOVED * s;
    for (uint j = 0; j < 8; ++j) {
        uint bits = even((signs >> (7u * (j >> 1))) & 127u) >> (4u * (j & 1u));
        WORD(j, turned(four((w[u + 1u + 2u * b + (j >> 2)] >> (8u * (j & 3u))) & 255u), bits));
    }
#elif defined(Q_IQ3_S)
    uint u = row + (g >> 3) * 28u, b = g & 7u, signs = w[u + 19u + b], high = byteAt(u + 17u, b);
    s = vec2(unpackHalf2x16(w[u]).x * float(1u + 2u * ((byteAt(u + 27u, b >> 1) >> ((b & 1u) << 2)) & 15u)));
    m = MOVED * s;
    for (uint j = 0; j < 8; ++j) {
        uint i = ((w[u + 1u + 2u * b + (j >> 2)] >> (8u * (j & 3u))) & 255u) | (((high >> j) & 1u) << 8);
        WORD(j, turned(four(i), signs >> (4u * j)));
    }
#elif defined(Q_Q2_K)
    uint u = row + (g >> 3) * 21u, b = g & 7u, at = u + 4u + (b >> 2) * 8u;
    vec2 d = unpackHalf2x16(w[u + 20u]);
    for (uint h = 0; h < 2; ++h) { uint q = byteAt(u, b * 2u + h); s[h] = d.x * float(q & 15u); m[h] = -d.y * float(q >> 4); }
    for (uint j = 0; j < 8; ++j) c[j] = spread((w[at + j] >> (2u * (b & 3u))) & 0x03030303u);
#else
#error "Name a weight format"
#endif
}

#ifndef INT_IN
void unpack(uint row, uint g, out vec4 v[8]) {
    vec2 s, m;
    codes(row, g, v, s, m);
#ifndef PLAIN
    for (uint j = 0; j < 8; ++j) v[j] = s[j >> 2] * v[j] + m[j >> 2];
#endif
}
#endif

// 32 inputs times 32 weights s * c + m, for the programs that multiply one word or a few. The steps are fused in a fixed order (`precise`):
// left to itself the compiler fuses them in one way for one input and in another for two, and a word written alone then differs from the
// same word in a window of drafts. --self-test compares the bits.
float four_by_four(vec4 v, vec4 c) { precise float r = fma(v.w, c.w, fma(v.z, c.z, fma(v.y, c.y, v.x * c.x))); return r; }
vec2 bulk(vec4 a[8]) {   // the inputs' sums, for the formats that add a constant to their weights
    precise vec4 low = a[0] + a[1] + a[2] + a[3], high = a[4] + a[5] + a[6] + a[7];
    precise vec2 all = vec2(low.x + low.y + low.z + low.w, high.x + high.y + high.z + high.w);
    return all;
}
float product_of(vec4 a[8], vec4 c[8], vec2 s, vec2 m, vec2 bulk_) {
    precise vec2 sum = vec2(four_by_four(a[0], c[0]) + four_by_four(a[1], c[1]) + four_by_four(a[2], c[2]) + four_by_four(a[3], c[3]),
                            four_by_four(a[4], c[4]) + four_by_four(a[5], c[5]) + four_by_four(a[6], c[6]) + four_by_four(a[7], c[7]));
#ifdef PLAIN
    precise float all = sum.x + sum.y;
#else
    precise float all = four_by_four(vec4(s, m), vec4(sum, bulk_));
#endif
    return all;
}
