// The processor's programs for everything between the matrix products: the functions of ops.comp's NORM, WRITENORM,
// MIX2, COPY, GATHER, ADDGATED, MERGE, TABLEGATE, TABLEADD and ADDRUNS, under the names model.hpp asks for them.
//
// None of these reads a matrix of the model: the weights of a norm and the taps of the word tables are vectors, which the
// engine decodes itself and uploads as floats (Model::vec), so every binding here is a buffer of numbers.
//
// Order of sums. Where the shader adds in lanes and subgroups (the sums of a norm, the dot product of TABLEGATE), sum16 below
// is used instead: sixteen running sums folded by halves. Where the shader itself adds one after another in a loop (the
// experts of MERGE, the streams of GATHER, the taps of TABLEADD, the runs of ADDRUNS), the same loop is used.
//
// Before a program computes, it checks on the calling thread that everything it will read and write lies inside its buffers
// (need) and throws std::runtime_error with its name if not: a card reads and writes past a buffer without a word. Where what
// a program writes lies over what it reads in another place than its own (which the engine never asks for, and which a card
// leaves undefined), the rows go one after another from the first, so that the answer does not depend on the threads.
#pragma once
#include "cpu_run.hpp"
#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <stdexcept>
#include <string>

namespace any::cpu {

namespace general {

// GLSL's max, min and clamp as its specification writes them. What is no number stays no number through all three, so a
// broken state is not turned into a number here.
inline float gl_max(float x, float y) { return x < y ? y : x; }
inline float gl_min(float x, float y) { return y < x ? y : x; }
inline float gl_clamp(float v, float low, float high) { return gl_min(gl_max(v, low), high); }
inline float inversesqrt(float v) { return 1.0f / std::sqrt(v); }
// 1 / (1 + exp(-v)) with the shaders' clamp at 80.
inline float sigmoid80(float v) { return 1.0f / (1.0f + std::exp(-gl_clamp(v, -80.0f, 80.0f))); }

// The fixed order of a long sum: number i goes to running sum i % 16, and the sixteen are folded by halves.
inline float fold16(const float* s) {
    return (((s[0] + s[8]) + (s[4] + s[12])) + ((s[2] + s[10]) + (s[6] + s[14]))) +
           (((s[1] + s[9]) + (s[5] + s[13])) + ((s[3] + s[11]) + (s[7] + s[15])));
}
// The sum of x[0 .. n) and the sum of their squares.
inline void sum16(const float* x, size_t n, float& sum, float& squares) {
    float s[16] = {}, q[16] = {};
    size_t i = 0;
    for (; i + 16 <= n; i += 16) for (size_t k = 0; k < 16; ++k) { const float v = x[i + k]; s[k] += v; q[k] += v * v; }
    for (size_t k = 0; i < n; ++i, ++k) { const float v = x[i]; s[k] += v; q[k] += v * v; }
    sum = fold16(s);
    squares = fold16(q);
}
// The sum of a[i] * b[i] over [0, n).
inline float dot16(const float* a, const float* b, size_t n) {
    float s[16] = {};
    size_t i = 0;
    for (; i + 16 <= n; i += 16) for (size_t k = 0; k < 16; ++k) s[k] += a[i + k] * b[i + k];
    for (size_t k = 0; i < n; ++i, ++k) s[k] += a[i] * b[i];
    return fold16(s);
}

// short.glsl's shorter() for one number: a 32nd of the value in half precision, rounded to one of its values before it is
// packed, the largest for what is larger. What is no number or infinite arrives as no number (0x7e00), found by its bits.
inline uint16_t shorter(float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, 4);
    if ((bits & 0x7f800000u) == 0x7f800000u) return 0x7e00u;
    const float c = gl_clamp(v / 32.0f, -65504.0f, 65504.0f);
    std::memcpy(&bits, &c, 4);
    bits = (bits + 0x1000u) & 0xffffe000u;
    float rounded;
    std::memcpy(&rounded, &bits, 4);
    return to_half(rounded);
}

// f(i) for every i below n: over the team when the job is worth waking it (about 50,000 multiply-adds), else here.
// The choice depends on the job alone, never on the number of threads. work 0: one after another from the first.
template <class F> void rows(const Run& r, size_t n, uint64_t work, const F& f) {
    if (n <= 1 || work < 50000) { for (size_t i = 0; i < n; ++i) f(i); return; }
    r.each(n, f);
}
// f(from, to) over [0, n) in runs of a fixed length, for programs that take one number at a time. together: the runs may go
// side by side.
template <class F> void runs(const Run& r, size_t n, bool together, const F& f) {
    const size_t run = 8192;
    rows(r, (n + run - 1) / run, together ? n : 0, [&](size_t j) { f(j * run, (std::min)(n, (j + 1) * run)); });
}

// a * b, and the largest number where that does not fit: sizes for need() from numbers that may be anything.
inline uint64_t times(uint64_t a, uint64_t b) { return b && a > ~uint64_t(0) / b ? ~uint64_t(0) : a * b; }
inline uint64_t plus(uint64_t a, uint64_t b) { return a > ~uint64_t(0) - b ? ~uint64_t(0) : a + b; }
// Throws unless binding `at` is a buffer of numbers that holds `bytes` from its start.
inline void need_bytes(const Run& r, const char* name, int at, uint64_t bytes) {
    const auto what = [&] { return "the processor's " + std::string(name) + ": binding " + std::to_string(at); };
    if (r.w[size_t(at)]) throw std::runtime_error(what() + " stands for a matrix of the model, which this program cannot read");
    if (bytes > r.b[size_t(at)].bytes)
        throw std::runtime_error(what() + " holds " + std::to_string(r.b[size_t(at)].bytes) + " bytes and " + (bytes == ~uint64_t(0) ? std::string("more than can be counted") : std::to_string(bytes)) + " are asked for");
}
// The same for `floats` numbers of four bytes.
inline void need(const Run& r, const char* name, int at, uint64_t floats) { need_bytes(r, name, at, times(floats, 4)); }

// A stretch of memory a program reads or writes, and whether two have nothing in common.
struct Piece {
    const void* p = nullptr;
    uint64_t bytes = 0;
};
inline Piece piece(const float* p, uint64_t floats) { return {p, times(floats, 4)}; }
inline bool apart(const Piece& a, const Piece& b) {
    if (!a.bytes || !b.bytes) return true;
    const uintptr_t x = reinterpret_cast<uintptr_t>(a.p), y = reinterpret_cast<uintptr_t>(b.p);
    return x < y ? a.bytes <= y - x : b.bytes <= x - y;
}
// Whether everything written is apart from everything read and from everything else written: then rows may go side by side.
inline bool apart(std::initializer_list<Piece> written, std::initializer_list<Piece> read) {
    for (const Piece* a = written.begin(); a != written.end(); ++a) {
        for (const Piece& b : read) if (!apart(*a, b)) return false;
        for (const Piece* b = a + 1; b != written.end(); ++b) if (!apart(*a, *b)) return false;
    }
    return true;
}

}  // namespace general

// ops.comp's curve(): 1 SiLU, 2 GELU in its tanh form, 3 squared ReLU, 4 sigmoid, 5 ReLU, anything else the number itself.
inline float curve(uint32_t act, float v) {
    using general::gl_clamp;
    using general::gl_max;
    switch (act) {
    case 1: return v / (1.0f + std::exp(-gl_clamp(v, -80.0f, 80.0f)));
    case 2: return 0.5f * v * (1.0f + std::tanh(gl_clamp(0.7978845608f * v * (1.0f + 0.044715f * v * v), -20.0f, 20.0f)));
    case 3: { const float r = gl_max(v, 0.0f); return r * r; }
    case 4: return 1.0f / (1.0f + std::exp(-gl_clamp(v, -80.0f, 80.0f)));
    case 5: return gl_max(v, 0.0f);
    default: return v;
    }
}

namespace general {

// NORM: y = (x - mean?) / rms * scale * weight?, a row a task; with a gate, times curve(gate) too.
// u: n, x0, y0, weight?, centred?, weight0, rows, rows after which the weights repeat (0: all rows use the first).
// f: eps, scale, the gate's curve (a real number), and as bits where the halves go.
// Bindings: 0 x, 1 weight, 2 y, 3 gate. The gate is read from row * n, without an offset.
// Halves: with f[3] not 0, the numbers of row r are also left in half precision, a 32nd of their value (shorter), in the y
// buffer from 16-bit word 4 * (f[3] - 1) + r * n on, WITHOUT y0. Only the whole fours of a row are left: the last n % 4
// numbers of a row have no halves, as in the shader.
inline void norm_rows(const Run& r, bool gated) {
    const size_t n = r.u(0), count = r.u(6), x0 = r.u(1), y0 = r.u(2), w0 = r.u(5), repeat = r.u(7), whole = n & ~size_t(3);
    const bool weighed = r.u(3) != 0, centred = r.u(4) != 0;
    const float eps = r.f(0), by = r.f(1);
    const uint32_t act = gated ? uint32_t(r.f(2)) : 0u, short_ = r.fu(3);
    const float *x = r.b[0].f(), *weight = r.b[1].f(), *gate = r.b[3].f();
    float* y = r.b[2].f();
    uint16_t* yh = r.b[2].h();
    const char* name = gated ? "normgate" : "norm";
    if (!count) return;
    const uint64_t all = times(count, n);
    // The halves: 16-bit words from first to last, the last four of the last row's whole fours.
    const bool halves = short_ && whole;
    const uint64_t first = times(short_ ? short_ - 1 : 0, 4), last = halves ? plus(times(plus(short_ - 1, (all - n + whole - 4) / 4), 4), 4) : 0;
    need(r, name, 0, plus(x0, all));
    if (weighed) need(r, name, 1, plus(w0, times(repeat ? (std::min)(repeat, count) : 1, n)));
    need(r, name, 2, plus(y0, all));
    if (halves) need_bytes(r, name, 2, times(last, 2));
    if (gated) need(r, name, 3, all);
    // Rows side by side: only if what is written lies over nothing that is read but a row's own numbers (x may be y), and, with
    // halves, if four divides a row. With halves and a row that four does not divide, the last four of a row and the first
    // of the next share their place (the shader's (row * n + i) / 4 rounds down): the rows then go one after another, so
    // that the later row's are left whatever the number of threads. The engine asks for halves only where eight divides n
    // and puts them behind the numbers (room_behind in model.hpp).
    const Piece read = piece(x + x0, all), made = piece(y + y0, all), weights = piece(weight + w0, weighed ? times(repeat ? (std::min)(repeat, count) : 1, n) : 0);
    const Piece gates = piece(gate, gated ? all : 0), left = {yh + first, halves ? (last - first) * 2 : 0};
    const bool together = (x + x0 == y + y0 || apart(read, made)) && apart({made, left}, {weights, gates}) && apart(left, read) && !(halves && (n & 3));
    const uint64_t work = together ? all * 2 : 0;
    rows(r, count, work, [&](size_t row) {
        const float* in = x + x0 + row * n;
        float sum, squares;
        sum16(in, n, sum, squares);
        sum /= float(n);
        squares /= float(n);
        const float mean = centred ? sum : 0.0f, scale = inversesqrt(squares - mean * mean + eps);
        const float* w = weighed ? weight + w0 + (repeat ? row % repeat : 0) * n : nullptr;
        const float* g = gated ? gate + row * n : nullptr;
        float* out = y + y0 + row * n;
        const auto one = [&](size_t i) {
            float v = (in[i] - mean) * scale * by * (weighed ? w[i] : 1.0f);
            if (gated) v *= curve(act, g[i]);
            return v;
        };
        for (size_t i = 0; i < whole; i += 4) {
            const float v[4] = {one(i), one(i + 1), one(i + 2), one(i + 3)};   // all four read before any is written: x may be y
            for (size_t k = 0; k < 4; ++k) out[i + k] = v[k];
            if (short_) {
                uint16_t* h = yh + (size_t(short_ - 1) + (row * n + i) / 4) * 4;
                for (size_t k = 0; k < 4; ++k) h[k] = shorter(v[k]);
            }
        }
        for (size_t i = whole; i < n; ++i) out[i] = one(i);
    });
}
inline void norm(const Run& r) { norm_rows(r, false); }
inline void normgate(const Run& r) { norm_rows(r, true); }

// WRITENORM: ADDGATED for every stream of every token, and the NORM of the streams on the way. A row is a stream of a token.
// u: width, tokens T, streams, where the halves go (a whole number here, counted as in NORM). f: eps, a, b, and not 0 if the
// part left its shared expert apart.
// Bindings: 0 x [token][stream][width], changed in place; 1 the norm's weights [stream][width]; 2 y, the same shape as x;
// 3 gate [token][stream]; 5 made: the part's answer [token][width], and when f[3] is not 0 behind it the shared expert's
// [token][width] and then, from number 2 * T * width on, a number a token that says how open its gate is.
//   x += a * sigmoid(gate * b) * (made + sigmoid(that number) * the shared expert's);  y = x / rms(x) * weight.
// The shader takes its row from the workgroup and is dispatched over T * streams of them: that product is the number of rows.
// It has no mean and no scale. The shader takes a width that four divides, up to 4096: of another it would leave numbers
// out without a word, and the engine asks for no other (`tight` in model.hpp), so another is refused here.
// Halves as in NORM: row r from 16-bit word 4 * (u[3] - 1) + r * width on.
inline void writenorm(const Run& r) {
    const size_t n = size_t(r.u(0) >> 2) * 4, T = r.u(1), streams = r.u(2), short_ = r.u(3);
    const float eps = r.f(0), a = r.f(1), b = r.f(2);
    const bool apart = r.f(3) != 0;
    float *x = r.b[0].f(), *y = r.b[2].f();
    uint16_t* yh = r.b[2].h();
    const float *weight = r.b[1].f(), *gate = r.b[3].f(), *made = r.b[5].f();
    if (r.u(0) & 3 || r.u(0) > 4096) throw std::runtime_error("the processor's writenorm: a width of " + std::to_string(r.u(0)) + ", which the program does not take");
    const uint64_t count = times(T, streams), all = times(count, n);
    if (!count) return;
    const uint64_t into = apart ? plus(times(2 * uint64_t(T), n), T) : times(T, n), first = short_ ? times(short_ - 1, 4) : 0;
    need(r, "writenorm", 0, all);
    need(r, "writenorm", 1, times(streams, n));
    need(r, "writenorm", 2, all);
    if (short_) need_bytes(r, "writenorm", 2, times(plus(first, all), 2));
    need(r, "writenorm", 3, count);
    need(r, "writenorm", 5, into);
    // The engine puts the halves behind the numbers of y, and x, y and what is read are buffers of their own.
    const bool together = general::apart({piece(x, all), piece(y, all), Piece{yh + first, short_ ? all * 2 : 0}},
                                         {piece(weight, times(streams, n)), piece(gate, count), piece(made, into)});
    rows(r, T * streams, together ? all * 4 : 0, [&](size_t row) {
        const size_t t = row / streams;
        const float open = a / (1.0f + std::exp(-gl_clamp(gate[row] * b, -80.0f, 80.0f)));
        const float shared = apart ? open / (1.0f + std::exp(-gl_clamp(made[2 * T * n + t], -80.0f, 80.0f))) : 0.0f;
        float* state = x + row * n;
        const float *own = made + t * n, *more = apart ? made + (T + t) * n : nullptr, *w = weight + row % streams * n;
        for (size_t i = 0; i < n; ++i) {
            float v = state[i] + open * own[i];
            if (apart) v += shared * more[i];
            state[i] = v;
        }
        float sum, squares;
        sum16(state, n, sum, squares);
        const float scale = inversesqrt(squares / float(n) + eps);
        float* out = y + row * n;
        for (size_t i = 0; i < n; ++i) out[i] = state[i] * scale * w[i];
        if (short_) {
            uint16_t* h = yh + (short_ - 1) * 4 + row * n;
            for (size_t i = 0; i < n; ++i) h[i] = shorter(out[i]);
        }
    });
}

// MIX2: y[y0 + i] = curve(a[a0 + i]) * scale, then with kind 1 + b * f[1], with any other kind but 0 * b.
// u: count, a0, b0, y0, kind << 8 | curve, b repeats after (0: it does not). f: scale, what b is multiplied by when it is added.
// Bindings: 0 a, 1 b, 2 y. y may be a itself.
inline void mix(const Run& r) {
    const size_t count = r.u(0), a0 = r.u(1), b0 = r.u(2), y0 = r.u(3), repeat = r.u(5);
    const uint32_t kind = r.u(4) >> 8, act = r.u(4) & 255;
    const float scale = r.f(0), other = r.f(1);
    const float *a = r.b[0].f() + a0, *b = r.b[1].f() + b0;
    float* y = r.b[2].f() + y0;
    if (!count) return;
    const uint64_t others = kind == 0 ? 0 : repeat ? (std::min)(repeat, count) : count;
    need(r, "mix", 0, plus(a0, count));
    if (kind != 0) need(r, "mix", 1, plus(b0, others));
    need(r, "mix", 2, plus(y0, count));
    // y may be a, and b where b does not repeat (the engine asks for both): a number is then read before it is written and
    // by nobody else. Laid over what is read in any other way, the numbers go one after another from the first.
    const Piece out = piece(y, count);
    const bool together = (a == y || apart(piece(a, count), out)) && ((b == y && !repeat) || apart(piece(b, others), out));
    runs(r, count, together, [&](size_t from, size_t to) {
        for (size_t i = from; i < to; ++i) {
            float v = curve(act, a[i]) * scale;
            if (kind != 0) {
                const float o = b[repeat ? i % repeat : i];
                v = kind == 1 ? v + o * other : v * o;
            }
            y[i] = v;
        }
    });
}

// COPY: strided rows, y[y0 + row * y step + i] = a[a0 + row * a step + i]. u: rows, n, a0, a step, y0, y step.
// Bindings: 0 a, 1 y.
// The shader has a row for every workgroup in y and does not look at u[0]; every caller dispatches u[0] of them, which is
// the number taken here. Rows are copied one after another from the first.
inline void copy(const Run& r) {
    const size_t count = r.u(0), n = r.u(1), a0 = r.u(2), as = r.u(3), y0 = r.u(4), ys = r.u(5);
    const float* a = r.b[0].f();
    float* y = r.b[1].f();
    if (!count || !n) return;
    need(r, "copy", 0, plus(plus(a0, times(count - 1, as)), n));
    need(r, "copy", 1, plus(plus(y0, times(count - 1, ys)), n));
    for (size_t row = 0; row < count; ++row) std::memmove(y + y0 + row * ys, a + a0 + row * as, n * 4);
}

// GATHER: what a part reads of several streams, y[token] = the mean over the streams of x * sigmoid(gate).
// u: tokens, width, streams. Bindings: 0 x and 1 gate, both [token][stream][width]; 2 y [token][width].
// The streams are added one after another from the first, as in the shader.
inline void gather(const Run& r) {
    const size_t T = r.u(0), n = r.u(1), C = r.u(2);
    const float *x = r.b[0].f(), *gate = r.b[1].f();
    float* y = r.b[2].f();
    if (!T || !n) return;
    const uint64_t all = times(times(T, C), n);
    need(r, "gather", 0, all);
    need(r, "gather", 1, all);
    need(r, "gather", 2, times(T, n));
    const bool together = apart({piece(y, times(T, n))}, {piece(x, all), piece(gate, all)});
    rows(r, T, together ? times(all, 8) : 0, [&](size_t t) {
        for (size_t i = 0; i < n; ++i) {
            float s = 0;
            for (size_t c = 0; c < C; ++c) { const size_t at = (t * C + c) * n + i; s += x[at] / (1.0f + std::exp(-gl_clamp(gate[at], -80.0f, 80.0f))); }
            y[t * n + i] = s / float(C);
        }
    });
}

// ADDGATED: y[token][stream] += a * sigmoid(s[token][stream] * b) * h[token]. u: tokens, width, streams. f: a, b.
// Bindings: 0 y [token][stream][width], 1 s [token][stream], 2 h [token][width].
// The shader takes the stream from the workgroup in z and is dispatched over u[2] of them: one where u[2] is 1.
inline void addgated(const Run& r) {
    const size_t T = r.u(0), n = r.u(1), streams = r.u(2);
    const float a = r.f(0), b = r.f(1);
    float* y = r.b[0].f();
    const float *s = r.b[1].f(), *h = r.b[2].f();
    const uint64_t count = times(T, streams), all = times(count, n);
    if (!all) return;
    need(r, "addgated", 0, all);
    need(r, "addgated", 1, count);
    need(r, "addgated", 2, times(T, n));
    const bool together = apart({piece(y, all)}, {piece(s, count), piece(h, times(T, n))});
    rows(r, T * streams, together ? all : 0, [&](size_t row) {
        const float open = a / (1.0f + std::exp(-gl_clamp(s[row] * b, -80.0f, 80.0f)));
        const float* in = h + row / streams * n;
        float* out = y + row * n;
        for (size_t i = 0; i < n; ++i) out[i] += open * in[i];
    });
}

// MERGE: y[token] = the sum over its experts of share * x. u: tokens, used, n.
// Bindings: 0 x [token][expert][n], 1 share [token][expert], 2 y [token][n]. The experts are added one after another from
// the first, as in the shader.
inline void merge(const Run& r) {
    const size_t T = r.u(0), K = r.u(1), n = r.u(2);
    const float *x = r.b[0].f(), *share = r.b[1].f();
    float* y = r.b[2].f();
    if (!T || !n) return;
    const uint64_t all = times(times(T, K), n);
    need(r, "merge", 0, all);
    need(r, "merge", 1, times(T, K));
    need(r, "merge", 2, times(T, n));
    const bool together = apart({piece(y, times(T, n))}, {piece(x, all), piece(share, times(T, K))});
    rows(r, T, together ? all : 0, [&](size_t t) {
        for (size_t i = 0; i < n; ++i) {
            float s = 0;
            for (size_t k = 0; k < K; ++k) s += share[t * K + k] * x[(t * K + k) * n + i];
            y[t * n + i] = s;
        }
    });
}

// TABLEGATE: the word table's value for every stream, by how well its key fits that stream. u: rows, width, streams.
// Bindings: 0 key and 1 query [row][width], 2 value [row / streams][width], 3 y [row][width].
//   fit = key . query / sqrt(width);  y = value * sigmoid(sign(fit) * sqrt(max(|fit|, 1e-6)))
inline void tablegate(const Run& r) {
    const size_t count = r.u(0), n = r.u(1), C = r.u(2);
    const float *key = r.b[0].f(), *query = r.b[1].f(), *value = r.b[2].f();
    float* y = r.b[3].f();
    if (!count) return;
    if (!C) throw std::runtime_error("the processor's tablegate: no streams");
    const uint64_t all = times(count, n), values = times((count - 1) / C + 1, n);
    need(r, "tablegate", 0, all);
    need(r, "tablegate", 1, all);
    need(r, "tablegate", 2, values);
    need(r, "tablegate", 3, all);
    const bool together = apart({piece(y, all)}, {piece(key, all), piece(query, all), piece(value, values)});
    rows(r, count, together ? times(all, 2) : 0, [&](size_t row) {
        const float total = dot16(key + row * n, query + row * n, n) * inversesqrt(float(n));
        const float sign = total > 0 ? 1.0f : total < 0 ? -1.0f : 0.0f;   // of what is no number: 0, and the product below is no number all the same
        const float bent = sign * std::sqrt(gl_max(std::fabs(total), 1e-6f)), gate = sigmoid80(bent);
        const float* in = value + row / C * n;
        float* out = y + row * n;
        for (size_t i = 0; i < n; ++i) out[i] = in[i] * gate;
    });
}

// TABLEADD: x += g + SiLU of each number mixed over some earlier words. u: width, taps, words apart.
// Bindings: 0 z, which starts with the (taps - 1) * apart rows before the first token; 1 tap [number][taps]; 2 x and 3 g
// [token][width]. The taps are added one after another from the first, as in the shader.
// The shader has no number for the tokens: it takes one for every workgroup in y, so r.gy is their count here.
inline void tableadd(const Run& r) {
    const size_t n = r.u(0), taps = r.u(1), apart = r.u(2), T = r.gy;
    const float *z = r.b[0].f(), *tap = r.b[1].f(), *g = r.b[3].f();
    float* x = r.b[2].f();
    if (!T || !n) return;
    const uint64_t all = times(T, n), seen = taps ? times(plus(T, times(taps - 1, apart)), n) : 0;
    need(r, "tableadd", 0, seen);
    need(r, "tableadd", 1, times(n, taps));
    need(r, "tableadd", 2, all);
    need(r, "tableadd", 3, all);
    const bool together = general::apart({piece(x, all)}, {piece(z, seen), piece(tap, times(n, taps)), piece(g, all)});
    rows(r, T, together ? times(all, taps + 4) : 0, [&](size_t t) {
        for (size_t c = 0; c < n; ++c) {
            float s = 0;
            for (size_t k = 0; k < taps; ++k) s += z[(t + k * apart) * n + c] * tap[c * taps + k];
            x[t * n + c] += g[t * n + c] + s / (1.0f + std::exp(-gl_clamp(s, -80.0f, 80.0f)));
        }
    });
}

// ADDRUNS: o[i] = the sum of a[i * runs + r] over the runs, each a group of four numbers; with a gate, times its sigmoid.
// u: outputs (groups of four), runs. Bindings: 0 a, 1 gate (four numbers an output), 2 o.
// The runs are added one after another from the first, as in the shader.
inline void add_runs(const Run& r, bool gated) {
    const size_t count = r.u(0), many = r.u(1);
    const float *a = r.b[0].f(), *gate = r.b[1].f();
    float* o = r.b[2].f();
    const char* name = gated ? "addgate" : "addruns";
    if (!count) return;
    const uint64_t all = times(count, 4), read = times(all, many);
    need(r, name, 0, read);
    if (gated) need(r, name, 1, all);
    need(r, name, 2, all);
    const bool together = apart({piece(o, all)}, {piece(a, read), piece(gate, gated ? all : 0)});
    runs(r, count, together, [&](size_t from, size_t to) {
        for (size_t i = from; i < to; ++i) {
            float total[4] = {0, 0, 0, 0};
            for (size_t run = 0; run < many; ++run) for (size_t k = 0; k < 4; ++k) total[k] += a[(i * many + run) * 4 + k];
            if (gated) for (size_t k = 0; k < 4; ++k) total[k] = curve(4u, gate[i * 4 + k]) * total[k];
            for (size_t k = 0; k < 4; ++k) o[i * 4 + k] = total[k];
        }
    });
}
inline void addruns(const Run& r) { add_runs(r, false); }
inline void addgate(const Run& r) { add_runs(r, true); }

}  // namespace general

inline void add_general(Table& table) {
    table["norm"] = general::norm;
    table["normgate"] = general::normgate;
    table["writenorm"] = general::writenorm;
    table["mix"] = general::mix;
    table["copy"] = general::copy;
    table["gather"] = general::gather;
    table["addgated"] = general::addgated;
    table["merge"] = general::merge;
    table["tablegate"] = general::tablegate;
    table["tableadd"] = general::tableadd;
    table["addruns"] = general::addruns;
    table["addgate"] = general::addgate;
}

}  // namespace any::cpu
