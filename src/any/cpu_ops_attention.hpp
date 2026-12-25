// Attention on the processor: the programs of ops.comp that rotate and store keys and values, score them against
// queries, take the softmax and blend the values. Each computes what the shader of the same name computes, in the same
// buffers.
//
// The stores (context.glsl). A stored row of width d is
//   PACKED: d/2 words of two halves, value i in half i of the row;
//   KV8:    d/32 words that are float scales, then d/4 words of four signed bytes. Value i is
//           scale[i / 32] * max(byte[i] / 127, -1).
// A row of scores is n numbers in a line of (n + 3) & ~3.
//
// Sums. A score is a dot product in 16 running sums (dot16). A blend adds a cell's value times its share, cell after cell
// in rising order; BLEND1 keeps the shader's own partial sums. Every number of an answer is computed by one task, and the
// tasks are cut by fixed sizes, so the answer is the same whatever the number of threads.
//
// Buffers. Before it spreads its work a program checks that what its numbers make it read and write lies inside the buffers
// it was given (r.b[i].bytes), and throws std::runtime_error with its name if not: a card would read or write its
// neighbours there. The check is made on the thread that asked, since a task of the team must not throw. Rows named by a
// list of cells are known only while reading: those are checked in the tasks, left unread, and reported after.
#pragma once
#include "cpu_run.hpp"
#include "gguf.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace any::cpu {
namespace att {

// f(i) for every i below n: over the team when there is work for it, else in a loop.
template <class F> inline void spread(const Run& r, size_t n, double work, F&& f) {
    if (work < 50000.0 || n <= 1 || !r.team) { for (size_t i = 0; i < n; ++i) f(i); return; }
    r.each(n, f);
}

// The fixed order of a long sum: element i goes to sum i % 16, and the sums are added pairwise by halves.
inline float fold16(const float* s) {
    return (((s[0] + s[8]) + (s[4] + s[12])) + ((s[2] + s[10]) + (s[6] + s[14])))
         + (((s[1] + s[9]) + (s[5] + s[13])) + ((s[3] + s[11]) + (s[7] + s[15])));
}
inline float dot16(const float* a, const float* b, size_t n) {
    float s[16] = {};
    size_t i = 0;
    for (; i + 16 <= n; i += 16) for (size_t j = 0; j < 16; ++j) s[j] += a[i + j] * b[i + j];
    for (size_t j = 0; i + j < n; ++j) s[j] += a[i + j] * b[i + j];
    return fold16(s);
}
inline float sum16(const float* a, size_t n) {
    float s[16] = {};
    size_t i = 0;
    for (; i + 16 <= n; i += 16) for (size_t j = 0; j < 16; ++j) s[j] += a[i + j];
    for (size_t j = 0; i + j < n; ++j) s[j] += a[i + j];
    return fold16(s);
}

// A program stops here, on the thread that was asked for it, when its numbers would take it out of a buffer.
inline void inside(bool ok, const char* program, const char* what) {
    if (!ok) throw std::runtime_error(std::string(program) + ": " + what + " would leave its buffer");
}

inline float bits_float(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
inline uint32_t float_bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
inline float half(uint16_t h) {   // from_half, with the ordinary numbers first
    const uint32_t e = (h >> 10) & 31u;
    if (e - 1u < 30u) return bits_float(uint32_t(h >> 15) << 31 | (e + 112u) << 23 | uint32_t(h & 1023u) << 13);
    return from_half(h);
}

// KV_WORDS: the words of a stored row.
inline uint64_t kv_words(bool kv8, uint32_t d) { return kv8 ? uint64_t(d >> 2) + (d >> 5) : uint64_t(d >> 1); }

// KV_READ for a whole row: the (d / 4) * 4 values of stored row `row`.
inline void kv_row(bool kv8, const Span& b, uint64_t row, uint32_t d, float* out) {
    const uint32_t dd = (d >> 2) * 4;
    if (!kv8) {
        const uint16_t* h = b.h() + row * kv_words(false, d) * 2;
        for (uint32_t i = 0; i < dd; ++i) out[i] = half(h[i]);
        return;
    }
    const uint32_t* w = b.u() + row * kv_words(true, d);
    const int8_t* bytes = reinterpret_cast<const int8_t*>(w + (d >> 5));
    for (uint32_t i = 0; i < dd; ++i) {
        // The scale is word i / 32 of the row whatever d is, as the shader reads it.
        const float unit = bits_float(w[i >> 5]);
        out[i] = unit * (std::max)(float(bytes[i]) / 127.0f, -1.0f);
    }
}

// TURN: the heads of each token split, rotated by position and written a row a head.
// u: tokens, heads, width, first position, first row in the store, rows per head in the store, rotated width, layout
// (0: neighbours turn together, 1: the two halves do). f: magnitude, rows of a ring as bits (0: none).
// b0: x[token][head][width]. b1: cosine and sine of each position and rate, [position][rotated width / 2][2]. b2: the answer.
// The numbers past the rotated width are copied, without the magnitude.
// kind 0 ("turn"): floats, row (head * rows + place) * width. kind 1 ("store"): PACKED. kind 2 ("store8"): KV8.
// In a ring the place of a token is (first row + token) % ring.
inline float turned_value(const float* x, const float* wave, uint32_t i, uint32_t pos, uint32_t turned, bool pairs, float magnitude) {
    if (i >= turned) return x[i];
    const uint32_t half_ = turned / 2;
    const uint32_t k = pairs ? i >> 1 : i % half_;
    const bool second = pairs ? (i & 1u) != 0 : i >= half_;
    const float* a = wave + 2 * (size_t(pos) * half_ + k);
    const float c = a[0], s = a[1];
    const float first = x[pairs ? k * 2 : k], other = x[pairs ? k * 2 + 1 : k + half_];
    return magnitude * (second ? other * c + first * s : first * c - other * s);
}
template <int kind> inline void turn(const Run& r) {
    const uint32_t T = r.u(0), heads = r.u(1), d = r.u(2), pos0 = r.u(3), row0 = r.u(4), rows = r.u(5), turned = r.u(6);
    const bool pairs = r.u(7) == 0;
    const float magnitude = r.f(0);
    const uint32_t ring = r.fu(1);
    const float* x = r.b[0].f();
    const float* wave = r.b[1].f();
    const Span y = r.b[2];
    if (!T || !heads || !d) return;
    {
        const char* name = kind == 0 ? "turn" : kind == 1 ? "store" : "store8";
        // Of a row the first min(rotated width, width) numbers turn. A pair may reach one number past them.
        const uint32_t m = (std::min)(turned, d), half_ = turned / 2;
        inside(m == 0 || pairs || half_ != 0, name, "a rotated width of 1 in halves");
        const uint64_t reach = m == 0 ? d : (std::max)(uint64_t(d), pairs ? uint64_t((m - 1) | 1u) + 1 : uint64_t((std::min)(m, half_)) + half_);
        inside((uint64_t(T) * heads - 1) * d + reach <= r.b[0].floats(), name, "x");
        if (m != 0) {
            const uint64_t last = uint64_t(pos0 + T - 1) * half_ + (pairs ? (m - 1) >> 1 : (std::min)(m, half_) - 1);
            inside(2 * (last + 1) <= r.b[1].floats(), name, "the rotation");
        }
        // The last row written: of the last head, the highest place a token takes.
        const uint64_t top = ring != 0 ? (uint64_t(row0 % ring) + T > ring ? ring - 1 : uint64_t(row0 % ring) + T - 1) : uint64_t(row0) + T - 1;
        const uint64_t all = uint64_t(heads - 1) * rows + top + 1;
        // A row of halves of an odd width shares a word with the next row, which another task writes.
        if constexpr (kind == 1) inside(d % 2 == 0, name, "a row of an odd width");
        inside(all * (kind == 0 ? uint64_t(d) * 4 : kv_words(kind == 2, d) * 4) <= r.b[2].bytes, name, "the answer");
    }
    spread(r, size_t(T) * heads, double(T) * heads * d * 4, [&](size_t at) {
        const uint32_t t = uint32_t(at / heads), h = uint32_t(at % heads), pos = pos0 + t;
        const float* from = x + (size_t(t) * heads + h) * d;
        const uint64_t place = uint64_t(h) * rows + (ring != 0 ? (row0 + t) % ring : row0 + t), to = place * d;
        const auto value = [&](uint32_t i) { return turned_value(from, wave, i, pos, turned, pairs, magnitude); };
        if constexpr (kind == 0) {
            float* out = y.f() + to;
            for (uint32_t i = 0; i < d; ++i) out[i] = value(i);
        } else if constexpr (kind == 1) {
            // The shader's `near` before packing: the float's bits rounded to the 11 digits a half keeps, halves upward in
            // size. to_half then has nothing to round in the range of ordinary halves.
            const auto near_half = [](float v) { return to_half(bits_float((float_bits(v) + 0x1000u) & 0xffffe000u)); };
            uint16_t* out = y.h();
            for (uint32_t i = 0; i < d; i += 2) {
                const uint64_t word = (to + i) >> 1;
                out[word * 2] = near_half(value(i));
                out[word * 2 + 1] = near_half(i + 1 < d ? value(i + 1) : 0.0f);
            }
        } else {
            // A scale for every 32 values: the largest size among them, at least 1e-20. A byte: value / scale * 127, rounded.
            const uint64_t row = place * kv_words(true, d);
            uint32_t* scales = y.u() + row;
            int8_t* bytes = reinterpret_cast<int8_t*>(y.u() + row + (d >> 5));
            for (uint32_t g = 0; g < d >> 5; ++g) {
                float v[32], top = 1e-20f;
                for (uint32_t i = 0; i < 32; ++i) { v[i] = value(g * 32 + i); top = (std::max)(top, std::fabs(v[i])); }
                scales[g] = float_bits(top);
                // UNSURE: packSnorm4x8 rounds with GLSL's round(), whose direction at an exact half is the card's choice. Here a
                // half goes to the even number (nearbyint in the default rounding mode).
                for (uint32_t i = 0; i < 32; ++i)
                    bytes[g * 32 + i] = int8_t(std::nearbyint((std::min)((std::max)(v[i] / top, -1.0f), 1.0f) * 127.0f));
            }
        }
    });
}

// Whether the token at position `now` hears the stored row `at`, which holds position `pos`: not what comes after it, and
// with a window only the last `window` positions.
inline bool hears(uint32_t pos, uint32_t now, uint32_t window) { return pos <= now && (window == 0 || pos + window > now); }

// SCORE: s[head][token][position] = q . k * scale, or -1e30 where the token does not hear the position.
// u: tokens, positions, width, rows per stored head, first head, query heads per stored head, first position of the chunk,
// window. f: scale, rows of a ring as bits (0: none).
// b0: q[head][token][width], heads counted from 0. b1: the stored keys. b2: s[head - first head][token], a line each.
// The number of heads scored is not among the numbers: it is the card's workgroups in z (r.gz), as attend() dispatches it.
// In a ring a row holds the newest position that maps to it: with `last` the chunk's last position, last - (last - row) % ring.
// A task takes 16 positions, and reads each key once for the heads that share it.
template <bool kv8> inline void score(const Run& r) {
    const uint32_t T = r.u(0), n = r.u(1), d = r.u(2), rows = r.u(3), head0 = r.u(4), group = r.u(5), first = r.u(6), window = r.u(7);
    const uint32_t ring = r.fu(1), heads = r.gz, dd = (d >> 2) * 4, line = (n + 3) & ~3u, last = first + T - 1;
    const float scale = r.f(0);
    if (!T || !n || !group || !heads) return;
    const float* q = r.b[0].f();
    const Span keys = r.b[1];
    float* s = r.b[2].f();
    {
        const char* name = kv8 ? "score8" : "score";
        inside((uint64_t(head0) + heads) * T * dd <= r.b[0].floats(), name, "the queries");
        inside((uint64_t((head0 + heads - 1) / group) * rows + n) * kv_words(kv8, d) * 4 <= keys.bytes, name, "the stored keys");
        inside((uint64_t(heads) * T - 1) * line + n <= r.b[2].floats(), name, "the scores");
    }
    spread(r, (size_t(n) + 15) / 16, double(n) * T * heads * d, [&](size_t block) {
        thread_local std::vector<float> key;
        key.resize(dd);
        const uint32_t end = uint32_t((std::min)(size_t(n), block * 16 + 16));
        for (uint32_t at = uint32_t(block * 16); at < end; ++at) {
            const uint32_t pos = ring != 0 && last >= ring ? last - (last - at) % ring : at;
            uint64_t held = ~uint64_t(0);
            for (uint32_t z = 0; z < heads; ++z) {
                const uint32_t head = head0 + z;
                const uint64_t row = uint64_t(head / group) * rows + at;
                for (uint32_t t = 0; t < T; ++t) {
                    float& out = s[(size_t(z) * T + t) * line + at];
                    if (!hears(pos, first + t, window)) { out = -1e30f; continue; }
                    if (held != row) { kv_row(kv8, keys, row, d, key.data()); held = row; }
                    out = dot16(key.data(), q + (size_t(head) * T + t) * dd, dd) * scale;
                }
            }
        }
    });
}

// SCORE1: one token. s[head][cell] = q . k * scale, or -1e30 where the token does not hear the cell.
// u: cells, width, rows per stored head, query heads per stored head, position of the token, window, heads a workgroup
// (not needed here). f: scale, rows of a ring as bits (0: none), then of a small window of tokens how many there are
// (0 counts as 1) and which one this is, as bits.
// b0: q[head][token of the window][width]. b1: the stored keys. b2: s[head], a line each. b3 (LIST): the i-th cell taken is
// row cell[i] of the store.
// The number of stored heads is not among the numbers: it is the card's workgroups in z (r.gz), as attend_few() dispatches
// it; the workgroups in y cover the query heads of a stored head, all of them.
// Whether a cell is heard goes by the row it is read from (the listed row, with LIST), in a ring by the position that row
// holds now. The SPLIT programs write the same numbers to the same places. Their eight lanes take width / 32 groups of four
// numbers each, so of a width that is not a multiple of 32 they leave the last (width / 4) % 8 groups out of the sum; that
// is copied here.
// The shader starts some keys at another number (`skip`), for the card's cache. That changes only the order of its sum,
// except in a SPLIT program that leaves groups out: there it says which ones, and is copied.
// A task takes 64 cells, and reads each key once for the heads that share it.
template <bool kv8, bool list, bool split> inline void score1(const Run& r) {
    const uint32_t n = r.u(0), d = r.u(1), rows = r.u(2), group = r.u(3), now = r.u(4), window = r.u(5);
    const uint32_t ring = r.fu(1), T = (std::max)(1u, r.fu(2)), t = r.fu(3), stores = r.gz, dd = (d >> 2) * 4, line = (n + 3) & ~3u;
    const float scale = r.f(0);
    if (!n || !group || !stores) return;
    const float* q = r.b[0].f();
    const Span keys = r.b[1];
    float* s = r.b[2].f();
    const uint32_t* cell = r.b[3].u();
    // The groups of four a SPLIT program sums, and whether the shader starts keys at different numbers.
    const uint32_t wide = d >> 2, taken = split ? wide & ~7u : wide, words = uint32_t(kv_words(kv8, d));
    {
        const char* name = kv8 ? (split ? (list ? "score18sl" : "score18s") : (list ? "score18l" : "score18"))
                               : (split ? (list ? "score1sl" : "score1s") : (list ? "score1l" : "score1"));
        const uint64_t heads = uint64_t(stores) * group;
        inside(((heads - 1) * T + t + 1) * dd <= r.b[0].floats(), name, "the queries");
        inside((heads - 1) * line + n <= r.b[2].floats(), name, "the scores");
        // The highest row read: of the cells the token hears (the others are not read here), in the last stored head.
        uint64_t most = n;
        if constexpr (list) {
            inside(n <= r.b[3].floats(), name, "the list of cells");
            most = 0;
            for (uint32_t at = 0; at < n; ++at) {
                const uint32_t from = cell[at], pos = ring != 0 && now >= ring ? now - (now - from) % ring : from;
                if (hears(pos, now, window)) most = (std::max)(most, uint64_t(from) + 1);
            }
        }
        inside(most == 0 || (uint64_t(stores - 1) * rows + most) * words * 4 <= keys.bytes, name, "the stored keys");
    }
    const bool skips = taken != wide && (words & 127u) == 0;
    spread(r, (size_t(n) + 63) / 64, double(n) * stores * group * d, [&](size_t block) {
        thread_local std::vector<float> key;
        key.resize(dd);
        const uint32_t end = uint32_t((std::min)(size_t(n), block * 64 + 64));
        for (uint32_t at = uint32_t(block * 64); at < end; ++at) {
            const uint32_t from = list ? cell[at] : at;
            const uint32_t pos = ring != 0 && now >= ring ? now - (now - from) % ring : from;
            const bool seen = hears(pos, now, window);
            // The numbers summed: all of them, or `taken` groups from group `skip` on and around to the first.
            const uint32_t skip = skips ? (at / (std::max)(1u, 1024u / words) * 8u) % wide : 0u;
            const uint32_t n0 = (std::min)(taken, wide - skip) * 4, n1 = taken * 4 - n0;
            for (uint32_t z = 0; z < stores; ++z) {
                if (seen) kv_row(kv8, keys, uint64_t(z) * rows + from, d, key.data());
                for (uint32_t h = 0; h < group; ++h) {
                    const size_t head = size_t(z) * group + h;
                    if (!seen) { s[head * line + at] = -1e30f; continue; }
                    const float* query = q + (head * T + t) * dd;
                    float sum = dot16(key.data() + skip * 4, query + skip * 4, n0);
                    if (n1) sum += dot16(key.data(), query, n1);
                    s[head * line + at] = sum * scale;
                }
            }
        }
    });
}

// SOFT: the softmax of each row in place. u: rows, n. b0: the rows, a line of (n + 3) & ~3 each.
// The largest number of a row counts as at least -1e30, as in the shader. The sum of the exponentials is a sum16.
inline void soft(const Run& r) {
    const uint32_t rows = r.u(0), n = r.u(1), line = (n + 3) & ~3u;
    float* s = r.b[0].f();
    if (!rows) return;
    inside(uint64_t(rows - 1) * line + n <= r.b[0].floats(), "soft", "the rows");
    spread(r, rows, double(rows) * n * 8, [&](size_t row) {
        float* a = s + row * line;
        float top = -1e30f;
        for (uint32_t i = 0; i < n; ++i) top = (std::max)(top, a[i]);
        for (uint32_t i = 0; i < n; ++i) a[i] = std::exp(a[i] - top);
        const float share = 1.0f / sum16(a, n);
        for (uint32_t i = 0; i < n; ++i) a[i] *= share;
    });
}

// BLEND: o[token][head][width] = the sum over the positions of s[head][token][position] * v[position].
// u: tokens, positions, width, rows per stored head, first head, query heads per stored head, all query heads.
// b0: s[head - first head][token], a line each. b1: the stored values. b2: o[token][head of all], (width / 4) * 4 numbers.
// The number of heads blended is not among the numbers: it is the card's workgroups in z (r.gz), as attend() dispatches it.
// A position whose share is zero is not read. The sum goes position after position, rising.
// A task takes the heads of one stored head and 8 tokens, and reads each value once for them.
template <bool kv8> inline void blend(const Run& r) {
    const uint32_t T = r.u(0), n = r.u(1), d = r.u(2), rows = r.u(3), head0 = r.u(4), group = r.u(5), all = r.u(6);
    const uint32_t heads = r.gz, dd = (d >> 2) * 4, line = (n + 3) & ~3u;
    if (!T || !heads || !group) return;
    const float* s = r.b[0].f();
    const Span values = r.b[1];
    float* o = r.b[2].f();
    {
        const char* name = kv8 ? "blend8" : "blend";
        inside(n == 0 || (uint64_t(heads) * T - 1) * line + n <= r.b[0].floats(), name, "the shares");
        inside(n == 0 || (uint64_t((head0 + heads - 1) / group) * rows + n) * kv_words(kv8, d) * 4 <= values.bytes, name, "the stored values");
        inside((uint64_t(T - 1) * all + head0 + heads) * dd <= r.b[2].floats(), name, "the answer");
    }
    const uint32_t store0 = head0 / group, stores = (head0 + heads - 1) / group - store0 + 1, spans = (T + 7) / 8;
    spread(r, size_t(stores) * spans, double(n) * T * heads * d, [&](size_t task) {
        const uint32_t store = store0 + uint32_t(task / spans), t0 = uint32_t(task % spans) * 8, t1 = (std::min)(T, t0 + 8);
        const uint32_t h0 = (std::max)(head0, store * group), h1 = (std::min)(head0 + heads, (store + 1) * group), tokens = t1 - t0;
        thread_local std::vector<float> value, acc;
        value.resize(dd);
        acc.assign(size_t(h1 - h0) * tokens * dd, 0.0f);
        for (uint32_t at = 0; at < n; ++at) {
            bool read = false;
            for (uint32_t h = h0; h < h1; ++h) for (uint32_t t = t0; t < t1; ++t) {
                const float a = s[(size_t(h - head0) * T + t) * line + at];
                if (a == 0.0f) continue;
                if (!read) { kv_row(kv8, values, uint64_t(store) * rows + at, d, value.data()); read = true; }
                float* sum = acc.data() + (size_t(h - h0) * tokens + (t - t0)) * dd;
                const float* v = value.data();
                for (uint32_t j = 0; j < dd; ++j) sum[j] += a * v[j];
            }
        }
        if (!dd) return;
        for (uint32_t h = h0; h < h1; ++h) for (uint32_t t = t0; t < t1; ++t)
            std::memcpy(o + (size_t(t) * all + h) * dd, acc.data() + (size_t(h - h0) * tokens + (t - t0)) * dd, size_t(dd) * 4);
    });
}

// BLEND1: one token. The sums of each run of cells: o[head][column][run] = the sum over the run's cells of
// s[head][cell] * v[cell], four numbers a column. With one run that is the answer, o[head][width]; else ADDRUNS adds the runs.
// u: cells, width, rows per stored head, query heads per stored head, cells a run, runs, cols (8 or 16), heads a workgroup
// (not needed here).
// b0: s[head], a line each. b1: the stored values. b2: o, number ((head * (width / 4) + column) * runs + run) * 4 + 0..3.
// b3 (LIST): the i-th cell taken is row cell[i] of the store.
// The number of stored heads is not among the numbers: it is the card's workgroups in z (r.gz), as attend_few() dispatches it.
// Run r is the cells from r * (cells a run) to the next run or the last cell; a run past the last cell is zeros.
// The sum is the shader's: 64 / cols partial sums, cell number c of a run into partial sum c % (64 / cols), each in rising
// order of the cells, then the partial sums added in their order to zero. A cell whose share is zero adds nothing; the
// shader leaves it out only when four heads' shares are all zero, which gives the same sum for finite values.
// A task takes one stored head and one run, and reads each value once for the heads that share it.
template <bool kv8, bool list> inline void blend1(const Run& r) {
    const uint32_t n = r.u(0), d = r.u(1), rows = r.u(2), group = r.u(3), run_cells = r.u(4), runs = r.u(5), cols = r.u(6);
    const uint32_t stores = r.gz, wide = d >> 2, dd = wide * 4, line = (n + 3) & ~3u;
    if (!cols || cols > 64 || !group || !runs || !stores) return;
    const uint32_t parts = 64 / cols;
    const float* s = r.b[0].f();
    const Span values = r.b[1];
    float* o = r.b[2].f();
    const uint32_t* cell = r.b[3].u();
    const char* name = kv8 ? (list ? "blend18l" : "blend18") : (list ? "blend1l" : "blend1");
    const uint64_t words = kv_words(kv8, d), held = words ? values.bytes / (words * 4) : ~uint64_t(0);   // stored rows the buffer holds
    {
        const uint64_t heads = uint64_t(stores) * group;
        inside(n == 0 || (heads - 1) * line + n <= r.b[0].floats(), name, "the shares");
        inside(heads * wide * runs * 4 <= r.b[2].floats(), name, "the answer");
        if constexpr (list) inside(n <= r.b[3].floats(), name, "the list of cells");
        else inside(n == 0 || uint64_t(stores - 1) * rows + n <= held, name, "the stored values");
    }
    // LIST: a listed row past the store is not read, and the program throws when its tasks are done.
    std::atomic<bool> outside{false};
    spread(r, size_t(stores) * runs, double(n) * stores * group * d, [&](size_t task) {
        const uint32_t z = uint32_t(task / runs), run = uint32_t(task % runs);
        const uint32_t from = run * run_cells, to = (std::min)(n, from + run_cells);
        thread_local std::vector<float> value, acc;
        value.resize(dd);
        acc.assign(size_t(parts) * group * dd, 0.0f);
        for (uint32_t at = from; at < to; ++at) {
            const uint32_t part = (at - from) % parts;
            bool read = false;
            for (uint32_t h = 0; h < group; ++h) {
                const float a = s[(size_t(z) * group + h) * line + at];
                if (a == 0.0f) continue;
                if (!read) {
                    const uint64_t row = uint64_t(z) * rows + (list ? cell[at] : at);
                    if (row >= held) { outside.store(true, std::memory_order_relaxed); break; }
                    kv_row(kv8, values, row, d, value.data());
                    read = true;
                }
                float* sum = acc.data() + (size_t(part) * group + h) * dd;
                const float* v = value.data();
                for (uint32_t j = 0; j < dd; ++j) sum[j] += a * v[j];
            }
        }
        for (uint32_t h = 0; h < group; ++h) {
            const size_t head = size_t(z) * group + h;
            for (uint32_t j = 0; j < dd; ++j) {
                float total = 0.0f;
                for (uint32_t i = 0; i < parts; ++i) total += acc[(size_t(i) * group + h) * dd + j];
                o[((head * wide + (j >> 2)) * runs + run) * 4 + (j & 3u)] = total;
            }
        }
    });
    inside(!outside.load(), name, "a listed row of the stored values");
}

// CHOSEN: the score of a cell that was not taken becomes -1e30.
// u: cells, line, blocks a token, tokens, words a block.
// b0: s[head][token], a row of `line` numbers each. b1: the blocks' scores, [token][blocks a token]. b2: four whole numbers
// a token: the lowest score taken (its bits without the sign), the first block taken of that score, the first word taken of
// that block, and the number of finished blocks.
// The number of rows is not among the numbers: it is the card's workgroups in y (r.gy), as keep_chosen() dispatches it;
// row % tokens is the row's token.
// Kept: a cell of block j at or past the number of finished blocks (the unfinished block, or every cell); a block that
// scores higher than the lowest taken; one that scores the same and lies before the first taken of that score; and of that
// first block the words before the first word taken.
inline void chosen(const Run& r) {
    const uint32_t n = r.u(0), line = r.u(1), blocks = r.u(2), tokens = r.u(3), b = r.u(4), rows = r.gy;
    if (!tokens || !b) return;
    float* s = r.b[0].f();
    const uint32_t* score = r.b[1].u();
    const uint32_t* pick = r.b[2].u();
    if (!rows || !n) return;
    inside(uint64_t(rows - 1) * line + n <= r.b[0].floats(), "chosen", "the scores");
    const uint32_t some = (std::min)(rows, tokens);   // the tokens that have a row
    inside(uint64_t(some) * 4 <= r.b[2].floats(), "chosen", "pick");
    for (uint32_t t = 0; t < some; ++t)   // a token reads the scores of its finished blocks that hold cells
        inside(uint64_t(t) * blocks + (std::min)(pick[t * 4 + 3], (n - 1) / b + 1) <= r.b[1].floats(), "chosen", "the blocks' scores");
    spread(r, rows, double(rows) * n * 4, [&](size_t row) {
        const size_t t = row % tokens;
        const uint32_t* k = pick + t * 4;
        float* a = s + row * line;
        for (uint32_t c = 0; c < n; ++c) {
            const uint32_t j = c / b;
            if (j >= k[3]) continue;
            const uint32_t mine = score[t * blocks + j] & 0x7fffffffu;
            if (mine > k[0] || (mine == k[0] && j < k[1]) || (j == k[1] && c - j * b < k[2])) continue;
            a[c] = -1e30f;
        }
    });
}

}  // namespace att

inline void add_attention(Table& table) {
    table["turn"] = &att::turn<0>;
    table["store"] = &att::turn<1>;
    table["store8"] = &att::turn<2>;
    table["score"] = &att::score<false>;
    table["score8"] = &att::score<true>;
    table["score1"] = &att::score1<false, false, false>;
    table["score18"] = &att::score1<true, false, false>;
    table["score1l"] = &att::score1<false, true, false>;
    table["score18l"] = &att::score1<true, true, false>;
    // The SPLIT programs write to the same places; they differ only for a width that is not a multiple of 32 (see score1).
    table["score1s"] = &att::score1<false, false, true>;
    table["score18s"] = &att::score1<true, false, true>;
    table["score1sl"] = &att::score1<false, true, true>;
    table["score18sl"] = &att::score1<true, true, true>;
    table["soft"] = &att::soft;
    table["blend"] = &att::blend<false>;
    table["blend8"] = &att::blend<true>;
    table["blend1"] = &att::blend1<false, false>;
    table["blend18"] = &att::blend1<true, false>;
    table["blend1l"] = &att::blend1<false, true>;
    table["blend18l"] = &att::blend1<true, true>;
    table["chosen"] = &att::chosen;
}

}  // namespace any::cpu
