// A stored key or value of width d: d/2 words of two halves, or with KV8 a scale for
// every 32 values and then d/4 words of four bytes.
#ifdef KV8
#define KV_WORDS(d) (((d) >> 2) + ((d) >> 5))
#define KV_READ(b, row, c) (uintBitsToFloat(b[(row) + ((c) >> 3)]) * unpackSnorm4x8(b[(row) + (d >> 5) + (c)]))
#else
#define KV_WORDS(d) ((d) >> 1)
#define KV_READ(b, row, c) vec4(unpackHalf2x16(b[(row) + 2 * (c)]), unpackHalf2x16(b[(row) + 2 * (c) + 1]))
#endif
