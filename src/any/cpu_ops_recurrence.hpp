// The processor's programs of the recurrent layers: the convolution before a recurrence (ops.comp CONV, CONVKEYS),
// the recurrence of the Mamba kind (ops.comp MAMBA) and Qwen4's (recur.comp: "delta", "delta_narrow", "delta_oct").
//
// A state is stored as the shaders store it: [head][column][deep] reals, and every column walks through the words by itself.
// Sums: a dot product over a column runs in sixteen sums (dot16 below), which is not the order of any card's lanes; the
// answers differ from a card's in the last digits, as the cards' differ from each other. They do not depend on the threads.
#pragma once
#include "cpu_run.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace any::cpu {
namespace recurrence {

// Sixteen sums into one, by halves: ((s0+s8)+(s4+s12))+((s2+s10)+(s6+s14)), the same of the odd ones, then the two.
inline float fold16(const float* s) {
    float a[8], b[4];
    for (int i = 0; i < 8; ++i) a[i] = s[i] + s[i + 8];
    for (int i = 0; i < 4; ++i) b[i] = a[i] + a[i + 4];
    return (b[0] + b[2]) + (b[1] + b[3]);
}
// The dot product in a fixed order: element i goes to sum i % 16, each sum in the order of i, then fold16.
inline float dot16(const float* a, const float* b, size_t n) {
    float s[16] = {};
    size_t i = 0;
    for (; i + 16 <= n; i += 16) for (size_t j = 0; j < 16; ++j) s[j] += a[i + j] * b[i + j];
    for (; i < n; ++i) s[i % 16] += a[i] * b[i];
    return fold16(s);
}
// The same of a with itself.
inline float squares16(const float* a, size_t n) { return dot16(a, a, n); }

inline float soft(float v) { return v > 20.0f ? v : std::log(1.0f + std::exp(v)); }
inline float silu(float v) { return v / (1.0f + std::exp(-(std::min)((std::max)(v, -80.0f), 80.0f))); }

// Throws unless binding i holds so many reals: a program here neither reads nor writes past a buffer. (A card's program
// that does so reads zeros or nothing; here it would be another buffer's memory.) The sizes are counted in 64 bits.
inline void holds(const Run& r, int i, uint64_t reals, const char* program) {
    if (uint64_t(r.b[size_t(i)].bytes) / 4 < reals)
        throw std::runtime_error(std::string(program) + ": binding " + std::to_string(i) + " holds " + std::to_string(r.b[size_t(i)].bytes / 4) +
                                 " reals, and " + std::to_string(reals) + " are needed");
}

// Below this many multiply-adds a job is not spread over the team.
constexpr uint64_t small_job = 50000;
// Columns of a head that one task takes through all the words: their states (16 x 128 reals) stay near the processor.
constexpr uint32_t columns_a_task = 16;

// f(head, first column, one past the last) for every head and every run of columns_a_task columns. No two calls share a column.
template <class F> void each_columns(const Run& r, uint32_t heads, uint32_t width, uint64_t work, const F& f) {
    const uint32_t runs = (width + columns_a_task - 1) / columns_a_task;
    const auto one = [&](size_t i) {
        const uint32_t head = uint32_t(i / runs), from = uint32_t(i % runs) * columns_a_task;
        f(head, from, (std::min)(width, from + columns_a_task));
    };
    if (work < small_job) { for (size_t i = 0; i < size_t(heads) * runs; ++i) one(i); return; }
    r.each(size_t(heads) * runs, one);
}

// CONV: each channel mixed over its last few words, then SiLU.
// b0 x: [taps - 1 + words][channels], the rows before the first word first. b1 tap: [channel][taps]. b2 y: [word][channel].
// b3 bias: [channel]. u: words, channels, taps, bias?
// The sum starts at the bias and takes the taps in their order, as the shader's does.
inline void conv(const Run& r) {
    const uint32_t T = r.u(0), n = r.u(1), taps = r.u(2);
    const bool biased = r.u(3) != 0;
    const float *x = r.b[0].f(), *tap = r.b[1].f(), *bias = r.b[3].f();
    float* y = r.b[2].f();
    if (!T || !n) return;
    holds(r, 0, (uint64_t(T) + (std::max)(taps, 1u) - 1) * n, "conv");
    holds(r, 1, uint64_t(n) * taps, "conv");
    holds(r, 2, uint64_t(T) * n, "conv");
    if (biased) holds(r, 3, n, "conv");
    const auto word = [&](size_t t) {
        for (uint32_t c = 0; c < n; ++c) {
            float s = biased ? bias[c] : 0.0f;
            for (uint32_t i = 0; i < taps; ++i) s += x[(t + i) * n + c] * tap[size_t(c) * taps + i];
            y[t * n + c] = silu(s);
        }
    };
    if (uint64_t(T) * n * taps < small_job) { for (uint32_t t = 0; t < T; ++t) word(t); return; }
    r.each(T, word);
}

// CONVKEYS: CONV for Qwen4's kind of recurrence, with what follows it.
// b0 x, b1 tap, b2 y, b3 bias: as CONV. b4 before: [taps - 1][channels], the inputs the next step begins with.
// b5 tail: [taps - 1 + words][channels], a copy of every row of x (only with u[5]; else the binding is not written).
// u: words, channels, taps, bias?, channels of keys and queries, leave the whole window's inputs too? f: eps, scale.
// The channels go in runs of 128. Every run that begins below u[4] comes out as y * scale / sqrt(sum of its squares / 128 + eps):
// the divisor is 128 also for a last run that the channels do not fill, whose missing channels count as zeros.
// The sum of a run's squares is squares16 over its 128 channels.
// before is written by the last word alone: row i - 1 is row words - 1 + i of x, for i from 1. tail's row t is written by
// word t, and the last word writes the rows after its own as well, so every row has one writer.
inline void convkeys(const Run& r) {
    const uint32_t T = r.u(0), n = r.u(1), taps = r.u(2), unit = r.u(4);
    const bool biased = r.u(3) != 0, whole = r.u(5) != 0;
    const float eps = r.f(0), scale = r.f(1);
    const float *x = r.b[0].f(), *tap = r.b[1].f(), *bias = r.b[3].f();
    float *y = r.b[2].f(), *before = r.b[4].f(), *tail = r.b[5].f();
    if (!T || !n) return;
    const uint64_t rows = uint64_t(T) + (std::max)(taps, 1u) - 1;
    holds(r, 0, rows * n, "convkeys");
    holds(r, 1, uint64_t(n) * taps, "convkeys");
    holds(r, 2, uint64_t(T) * n, "convkeys");
    if (biased) holds(r, 3, n, "convkeys");
    if (taps > 1) holds(r, 4, uint64_t(taps - 1) * n, "convkeys");
    if (whole) holds(r, 5, rows * n, "convkeys");
    const auto word = [&](size_t t) {
        const bool last = t == size_t(T) - 1;
        for (uint32_t from = 0; from < n; from += 128) {
            const uint32_t count = (std::min)(128u, n - from);
            float run[128] = {};
            for (uint32_t j = 0; j < count; ++j) {
                const uint32_t c = from + j;
                float s = biased ? bias[c] : 0.0f;
                for (uint32_t i = 0; i < taps; ++i) s += x[(t + i) * n + c] * tap[size_t(c) * taps + i];
                run[j] = silu(s);
            }
            if (from < unit) {
                const float by = 1.0f / std::sqrt(squares16(run, 128) / 128.0f + eps) * scale;
                for (uint32_t j = 0; j < count; ++j) run[j] *= by;
            }
            std::memcpy(y + t * n + from, run, size_t(count) * 4);
        }
        if (whole) std::memcpy(tail + t * n, x + t * n, size_t(n) * 4);
        if (last && taps > 1) {
            std::memcpy(before, x + (t + 1) * n, size_t(taps - 1) * n * 4);
            if (whole) std::memcpy(tail + (t + 1) * n, x + (t + 1) * n, size_t(taps - 1) * n * 4);
        }
    };
    if (uint64_t(T) * n * taps < small_job) { for (uint32_t t = 0; t < T; ++t) word(t); return; }
    r.each(T, word);
}

// MAMBA: a recurrence whose head's state is a square, of which every column evolves by itself.
// b0 a: per word, u[5] apart (rounded down to four): the values [head][column], then what to take [group][deep], then what
//   to say [group][deep]. The values' length is rounded down to four as the shader's is (heads * width >> 2).
// b2 y: [word][head][column]. b3 fixed: offset, then rate, then pass, of each head. b4 state: [head][column][deep], read and
// written. b5 in: the step size of head h of word t at t * u[7] + u[6] + h.
// u: words, heads, groups, width, deep, apart, where the step sizes start, how far apart they are.
// Neighbouring heads share a group: g = head / (heads / groups).
// Of a word: dt = soft(in + offset), state = state * exp(dt * rate) + take * (value * dt), y = state . say + value * pass.
// The dot product is dot16 over the column (the shader adds it four by four in the order of the column).
// The shader keeps a column in 32 registers of four, so deep is at most 128 there; nothing here depends on that.
inline void mamba(const Run& r) {
    const uint32_t T = r.u(0), heads = r.u(1), groups = r.u(2), width = r.u(3), deep = (r.u(4) >> 2) * 4;
    const size_t apart = size_t(r.u(5) >> 2) * 4, start = r.u(6), stride = r.u(7);
    if (!T || !heads || !groups || !width || heads < groups) return;
    const float *a = r.b[0].f(), *fixed = r.b[3].f(), *in = r.b[5].f();
    float *y = r.b[2].f(), *state = r.b[4].f();
    const size_t values = size_t(heads * width >> 2) * 4;
    {
        const uint64_t cells = uint64_t(heads) * width, last_group = (heads - 1) / (heads / groups);
        holds(r, 0, uint64_t(T - 1) * apart + (std::max)(cells, values + (groups + last_group + 1) * deep), "mamba");
        holds(r, 2, T * cells, "mamba");
        holds(r, 3, 3 * uint64_t(heads), "mamba");
        holds(r, 4, cells * deep, "mamba");
        holds(r, 5, uint64_t(T - 1) * stride + start + heads, "mamba");
    }
    each_columns(r, heads, width, uint64_t(T) * heads * width * deep * 2, [&](uint32_t head, uint32_t from, uint32_t to) {
        const uint32_t g = head / (heads / groups);
        const float offset = fixed[head], rate = fixed[heads + head], pass = fixed[2 * size_t(heads) + head];
        for (uint32_t t = 0; t < T; ++t) {
            const float* word = a + t * apart;
            const float *take = word + values + size_t(g) * deep, *say = take + size_t(groups) * deep;
            const float dt = soft(in[t * stride + start + head] + offset), keep = std::exp(dt * rate);
            for (uint32_t col = from; col < to; ++col) {
                const size_t cell = size_t(head) * width + col;
                float* s = state + cell * deep;
                const float v = word[cell], by = v * dt;
                for (uint32_t i = 0; i < deep; ++i) s[i] = s[i] * keep + take[i] * by;
                y[(size_t(t) * heads + head) * width + col] = dot16(s, say, deep) + v * pass;
            }
        }
    });
}

// DELTA ("delta", "delta_narrow", "delta_oct"): Qwen4's recurrence. The three shaders read and write the same buffers with
// the same numbers; they differ in how a card's lanes share a column (so in the order of the sums, and in how many columns
// a workgroup takes), not in what is computed. This one function is all three.
// b0 a: per word: the unit queries [group][deep], then the keys [group][deep], u[5] >> 2 << 2 apart; and the value of
//   (head, column) of word t at t * u[5] + u[6] + head * width + column, where u[5] is NOT rounded.
// b1 b: per word: alpha, then beta, of each head. b2 y: [word][head][column]. b3 fixed: offset, then rate, of each head.
// b4 state: [head][column][deep], read and written.
// b5 kept: [word][head][column][deep] for the words below u[7]: the state after that word, so that the words behind it can
//   be taken back. Not written when u[7] is 0 (the binding is then not a real buffer).
// u: words, heads, groups, width, deep, apart, where a word's values start, kept words. f: scale.
// Heads take the queries and keys in turn: g = head % groups.
// Of a word, for a column's state s, key k, query q:
//   s *= exp(soft(alpha + offset) * rate);  step = sigmoid(beta) * (value - s . k);
//   y = (s . q + step * (k . q)) * scale    (which is (s + step * k) . q, added as the shader adds it);  s += step * k.
// The three dot products are dot16 over the column.
inline void delta(const Run& r) {
    const uint32_t T = r.u(0), heads = r.u(1), groups = r.u(2), width = r.u(3), deep = (r.u(4) >> 2) * 4, kept_words = r.u(7);
    const size_t apart = size_t(r.u(5) >> 2) * 4, stride = r.u(5), values = r.u(6);
    if (!T || !heads || !groups || !width) return;
    const float scale = r.f(0);
    const float *a = r.b[0].f(), *b = r.b[1].f(), *fixed = r.b[3].f();
    float *y = r.b[2].f(), *state = r.b[4].f(), *kept = r.b[5].f();
    const size_t whole = size_t(heads) * width * deep;
    {
        const uint64_t cells = uint64_t(heads) * width, used = (std::min)(heads, groups);
        holds(r, 0, (std::max)(uint64_t(T - 1) * apart + (groups + used) * deep, uint64_t(T - 1) * stride + values + cells), "delta");
        holds(r, 1, uint64_t(T) * 2 * heads, "delta");
        holds(r, 2, T * cells, "delta");
        holds(r, 3, 2 * uint64_t(heads), "delta");
        holds(r, 4, whole, "delta");
        holds(r, 5, uint64_t((std::min)(kept_words, T)) * whole, "delta");
    }
    each_columns(r, heads, width, uint64_t(T) * heads * width * deep * 3, [&](uint32_t head, uint32_t from, uint32_t to) {
        const uint32_t g = head % groups;
        const float offset = fixed[head], rate = fixed[heads + head];
        for (uint32_t t = 0; t < T; ++t) {
            const float *q = a + t * apart + size_t(g) * deep, *k = q + size_t(groups) * deep;
            const float* rates = b + size_t(t) * 2 * heads;
            const float keep = std::exp(soft(rates[head] + offset) * rate), take = 1.0f / (1.0f + std::exp(-rates[heads + head]));
            const float across = dot16(k, q, deep);
            for (uint32_t col = from; col < to; ++col) {
                const size_t cell = size_t(head) * width + col;
                float* s = state + cell * deep;
                for (uint32_t i = 0; i < deep; ++i) s[i] *= keep;
                const float known = dot16(s, k, deep), said = dot16(s, q, deep);
                const float step = take * (a[t * stride + values + cell] - known);
                for (uint32_t i = 0; i < deep; ++i) s[i] += step * k[i];
                y[(size_t(t) * heads + head) * width + col] = (said + step * across) * scale;
                if (t < kept_words) std::memcpy(kept + t * whole + cell * deep, s, size_t(deep) * 4);
            }
        }
    });
}

}  // namespace recurrence

inline void add_recurrence(Table& table) {
    table["conv"] = recurrence::conv;
    table["convkeys"] = recurrence::convkeys;
    table["mamba"] = recurrence::mamba;
    table["delta"] = recurrence::delta;
    table["delta_narrow"] = recurrence::delta;
    table["delta_oct"] = recurrence::delta;
}

}  // namespace any::cpu
