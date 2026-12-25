// The processor's programs for the choice of the experts, the shortened inputs and the best few scores:
// pick, pick32, pick64, place, halve, bytes of ops.comp and near_blocks, near_bar, near_take of nearest.comp.
// None of their bindings stands for a matrix of the model.
#pragma once
#include "cpu_run.hpp"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace any::cpu {
namespace experts_ops {

inline float as_float(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
inline uint32_t as_bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
// GLSL's max(x, y): y where x < y.
inline float higher(float x, float y) { return x < y ? y : x; }
// Infinite or no number, found by its bits as the shaders find it.
inline bool broken(float f) { return (as_bits(f) & 0x7f800000u) == 0x7f800000u; }

// A program stops here, before it starts its tasks, when its numbers would take it out of a buffer. `need` and `has` count
// the same thing (floats, words or bytes).
inline void fits(uint64_t need, uint64_t has, const char* program, const char* what) {
    if (need > has) throw std::runtime_error(std::string(program) + ": " + what + " would leave its buffer");
}

// The sum of n numbers in the fixed order of the processor's programs: number i goes to running sum i % 16, and the sixteen
// are folded by halves, ((s0+s8)+(s4+s12))+((s2+s10)+(s6+s14)) and the same of the odd ones, the even ones first.
inline float sum16(const float* v, size_t n) {
    float s[16] = {};
    size_t i = 0;
    for (; i + 16 <= n; i += 16) for (size_t k = 0; k < 16; ++k) s[k] += v[i + k];
    for (size_t k = 0; i < n; ++i, ++k) s[k] += v[i];
    const float even = ((s[0] + s[8]) + (s[4] + s[12])) + ((s[2] + s[10]) + (s[6] + s[14]));
    const float odd = ((s[1] + s[9]) + (s[5] + s[13])) + ((s[3] + s[11]) + (s[7] + s[15]));
    return even + odd;
}

// PICK: the experts of each token. u: tokens, experts, used, sigmoid?, bias?, normalise?. f: scale.
// 0: scores [token][expert]. 1: a bias for each expert. 2: ids [token][used]. 3: shares [token][used].
// A score becomes a sigmoid, or exp(score - highest) divided by the sum of them all (sum16). The experts are taken highest
// first by share + bias, of equal ones the lower index; the share written is without the bias, times the scale, and with
// normalise divided by max(sum of the shares taken, 1e-12), that sum added in the order taken.
// The shader reads 512 experts and no more. A round that finds nothing above -1e30 writes expert 0 with share 0, as it does.
// The card adds the sum of them all by lanes and subgroups, so a softmax share may differ from the card's in its last bit;
// two experts whose shares are that close may then be taken in the other order (seen for 4 of some millions of nearly level
// scores against a lane-by-lane copy of the shader, and for none when that copy summed with sum16).
inline void pick(const Run& r) {
    const uint32_t T = r.u(0), E = r.u(1), K = r.u(2);
    const bool sigmoid = r.u(3) != 0, biased = r.u(4) != 0, one = r.u(5) != 0;
    const float scale = r.f(0);
    const uint32_t n = E < 512 ? E : 512;
    const float* g = r.b[0].f();
    const float* bias = r.b[1].f();
    uint32_t* ids = r.b[2].u();
    float* share = r.b[3].f();
    if (T) fits(uint64_t(T - 1) * E + n, r.b[0].floats(), "pick", "the scores (binding 0)");
    if (T && biased) fits(n, r.b[1].floats(), "pick", "the bias (binding 1)");
    fits(uint64_t(T) * K, r.b[2].floats(), "pick", "the ids (binding 2)");
    fits(uint64_t(T) * K, r.b[3].floats(), "pick", "the shares (binding 3)");
    const auto token = [&](size_t t) {
        thread_local std::vector<float> v, left, take;
        v.resize(n); left.resize(n); take.resize(K);
        const float* row = g + t * E;
        float top = -1e30f;
        for (uint32_t i = 0; i < n; ++i) top = higher(top, row[i]);
        for (uint32_t i = 0; i < n; ++i) v[i] = sigmoid ? 1.0f / (1.0f + std::exp(-row[i])) : std::exp(row[i] - top);
        const float total = sigmoid ? 1.0f : sum16(v.data(), n);
        for (uint32_t i = 0; i < n; ++i) { v[i] /= total; left[i] = v[i] + (biased ? bias[i] : 0.0f); }
        float kept = 0;
        for (uint32_t k = 0; k < K; ++k) {
            float best = -1e30f, value = 0;
            uint32_t which = 0;
            bool found = false;
            for (uint32_t i = 0; i < n; ++i) if (left[i] > best) { best = left[i]; which = i; value = v[i]; found = true; }
            ids[t * K + k] = which;
            take[k] = value;
            kept += value;
            if (found) left[which] = -1e30f;
        }
        const float by = one ? higher(kept, 1e-12f) : 1.0f;
        for (uint32_t k = 0; k < K; ++k) share[t * K + k] = take[k] * scale / by;
    };
    if (uint64_t(T) * n * (K ? K : 1) < 50000) for (size_t t = 0; t < T; ++t) token(t);
    else r.each(T, token);
}

// PICKAT (pick32, pick64; the two differ in their lanes only): PICK for up to 256 experts of which at most 8 are used.
// The same u, f and buffers; no bias is read. The experts are taken highest first by score, of equal ones the lower index.
// A share is a sigmoid of the score or exp(score - highest), times the scale, and with normalise divided by
// max(sum of the shares taken, 1e-12). It is not PICK's answer bit for bit: PICK orders by share, where two scores may
// round to one, and divides a softmax by the sum of all before it divides by the sum of those taken.
// The shader reads 256 places, an expert that is not there counting -1e30: with more used than experts such places are
// taken with their index, as here. The sum of the shares taken is added here in the order taken (the card: by lanes).
inline void pickat(const Run& r) {
    const uint32_t T = r.u(0), E = r.u(1), K = r.u(2);
    const bool sigmoid = r.u(3) != 0, one = r.u(5) != 0;
    const float scale = r.f(0);
    const float* g = r.b[0].f();
    uint32_t* ids = r.b[2].u();
    float* share = r.b[3].f();
    const uint32_t used = K < 256 ? K : 256;
    if (T) fits(uint64_t(T - 1) * E + (E < 256 ? E : 256), r.b[0].floats(), "pick32/64", "the scores (binding 0)");
    if (T) fits(uint64_t(T - 1) * K + used, r.b[2].floats(), "pick32/64", "the ids (binding 2)");
    if (T) fits(uint64_t(T - 1) * K + used, r.b[3].floats(), "pick32/64", "the shares (binding 3)");
    const auto token = [&](size_t t) {
        float v[256], w[256];
        float top = -1e30f, kept = 0;
        for (uint32_t i = 0; i < 256; ++i) { v[i] = i < E ? g[t * E + i] : -1e30f; top = higher(top, v[i]); }
        for (uint32_t k = 0; k < used; ++k) {
            uint32_t which = 0;
            bool found = false;
            for (uint32_t i = 0; i < 256; ++i) {
                bool taken = false;
                for (uint32_t j = 0; j < k && !taken; ++j) taken = ids[t * K + j] == i;
                if (!taken && (!found || v[i] > v[which])) { which = i; found = true; }
            }
            ids[t * K + k] = which;
            w[k] = sigmoid ? 1.0f / (1.0f + std::exp(-v[which])) : std::exp(v[which] - top);
            kept += w[k];
        }
        const float by = one ? higher(kept, 1e-12f) : 1.0f;
        for (uint32_t k = 0; k < used; ++k) share[t * K + k] = w[k] * scale / by;
    };
    if (uint64_t(T) * 256 * (used ? used : 1) < 50000) for (size_t t = 0; t < T; ++t) token(t);
    else r.each(T, token);
}

// PLACE: where each chosen expert lies. u: chosen. 0: ids. 1: a table entry for each expert, its slot on the card, or with the
// top bit its slot in system memory. 2 and 3: for each place the slot on the card and the slot in system memory, all ones in
// the one where the expert is not.
inline void place(const Run& r) {
    const uint32_t n = r.u(0);
    const uint32_t* ids = r.b[0].u();
    const uint32_t* entry = r.b[1].u();
    uint32_t* first = r.b[2].u();
    uint32_t* second = r.b[3].u();
    fits(n, r.b[0].floats(), "place", "the ids (binding 0)");
    fits(n, r.b[2].floats(), "place", "the slots on the card (binding 2)");
    fits(n, r.b[3].floats(), "place", "the slots in system memory (binding 3)");
    const size_t entries = r.b[1].floats();
    for (uint32_t i = 0; i < n; ++i) {
        // An id is an expert of the file, as pick wrote it: never all ones, which only this program writes.
        if (ids[i] >= entries) throw std::runtime_error("place: an id is not an expert of its table (binding 1)");
        const uint32_t e = entry[ids[i]];
        first[i] = e < 0x80000000u ? e : 0xffffffffu;
        second[i] = e < 0x80000000u ? 0xffffffffu : e & 0x7fffffffu;
    }
}

// HALVE: rows of inputs, scaled and in half precision. u: rows, n, a0, a step. f: scale.
// 0: floats, read as pairs: row r begins at pair (a0 + r * step) / 2. 1: n / 2 words a row, a pair a word, the first
// number in the low half. A number is rounded to a value of half precision in its bits before it is packed
// ((bits + 0x1000) & 0xffffe000: ties away from zero), as short.glsl says why.
inline void halve(const Run& r) {
    const uint32_t rows = r.u(0), n = r.u(1) / 2, a0 = r.u(2), step = r.u(3);
    const float scale = r.f(0);
    const float* a = r.b[0].f();
    uint32_t* y = r.b[1].u();
    // The rows are taken to lie one behind another (a step that is not negative as a whole number): the last one reaches furthest.
    if (rows && n) fits(2 * uint64_t((a0 + (rows - 1) * step) / 2) + 2 * uint64_t(n), r.b[0].floats(), "halve", "the inputs (binding 0)");
    fits(uint64_t(rows) * n, r.b[1].floats(), "halve", "the halves (binding 1)");
    const auto near_half = [](float v) { return uint32_t(to_half(as_float((as_bits(v) + 0x1000u) & 0xffffe000u))); };
    const auto row = [&](size_t at) {
        const float* from = a + 2 * size_t((a0 + uint32_t(at) * step) / 2);
        uint32_t* to = y + at * n;
        for (uint32_t i = 0; i < n; ++i) to[i] = near_half(from[2 * i] * scale) | near_half(from[2 * i + 1] * scale) << 16;
    };
    if (uint64_t(rows) * n < 25000) for (size_t at = 0; at < rows; ++at) row(at);
    else r.each(rows, row);
}

// BYTES: rows of inputs as signed bytes, 16 to a scale. u: rows, n, a0, a step, and where the inputs lie in half precision
// (0: they do not).
// 0: floats, row r from float 4 * ((a0 + r * step) / 4). With u[4]: halves, a 32nd of the value each, 32 of them from
// byte 16 * (u[4] - 1 + (that float / 8)) on for the first 32 of a row, the next 32 behind them.
// 1: for each 32 numbers 48 bytes: 16 bytes, 16 bytes, then four words: the first half's scale (its largest size / 127),
// the sum of the first 16 numbers, the sum of the second 16, the second half's scale. A byte is the number over its
// half's largest size, times 127 and rounded. A sum is the shader's: the four numbers of each place in four added first
// to last, then those four sums first to last.
inline void bytes(const Run& r) {
    const uint32_t rows = r.u(0), n = r.u(1) / 32, a0 = r.u(2), step = r.u(3), halves = r.u(4);
    const float* a = r.b[0].f();
    const uint16_t* ah = r.b[0].h();
    int8_t* y8 = r.b[1].i8();
    uint32_t* y = r.b[1].u();
    if (rows && n) {   // the last 32 of the last row reach furthest, as in halve
        const uint64_t last = uint64_t((a0 + (rows - 1) * step) / 4) + uint64_t(n - 1) * 8;
        if (halves) fits((uint64_t(halves) - 1 + (last >> 1) + 4) * 16, r.b[0].bytes, "bytes", "the inputs in half precision (binding 0)");
        else fits((last + 8) * 4, r.b[0].floats(), "bytes", "the inputs (binding 0)");
    }
    fits(uint64_t(rows) * n * 48, r.b[1].bytes, "bytes", "the bytes (binding 1)");
    const auto row = [&](size_t at_row) {
        for (uint32_t i = 0; i < n; ++i) {
            const size_t at = size_t((a0 + uint32_t(at_row) * step) / 4) + size_t(i) * 8, to = (at_row * n + i) * 3;
            float v[32];
            if (halves) for (uint32_t k = 0; k < 32; ++k) v[k] = 32.0f * from_half(ah[(size_t(halves) - 1 + (at >> 1)) * 8 + k]);
            else for (uint32_t k = 0; k < 32; ++k) v[k] = a[at * 4 + k];
            float top[2], all[2];
            for (uint32_t j = 0; j < 2; ++j) {
                const float* h = v + 16 * j;
                // The largest size as the shader folds it: over the four fours place by place, then over the places.
                float m[4];
                for (uint32_t c = 0; c < 4; ++c) m[c] = higher(higher(std::fabs(h[c]), std::fabs(h[4 + c])), higher(std::fabs(h[8 + c]), std::fabs(h[12 + c])));
                top[j] = higher(higher(m[0], m[1]), higher(m[2], m[3]));
                const float back = top[j] > 0 ? 1.0f / top[j] : 0.0f;
                for (uint32_t k = 0; k < 16; ++k) {
                    float c = h[k] * back;
                    c = c < -1.0f ? -1.0f : c > 1.0f ? 1.0f : c;
                    // UNSURE: packSnorm4x8 is round(clamp(c, -1, 1) * 127) and GLSL leaves the direction of round() at a half
                    // to the card. Here a half goes to the even number (the rounding mode a program starts with).
                    // Only a product that lands on k + 0.5 exactly can differ, by one step of its half's scale; the two
                    // bytes of largest size (127, -127) and zero never do. Not settled without a card: compare the bytes of
                    // one input on both when a split run is built.
                    // What is no number becomes byte 0; a card may write another byte for it.
                    y8[(to + j) * 16 + k] = c == c ? int8_t(std::nearbyint(c * 127.0f)) : int8_t(0);
                }
                float low[4];
                for (uint32_t c = 0; c < 4; ++c) low[c] = ((h[c] + h[4 + c]) + h[8 + c]) + h[12 + c];
                all[j] = ((low[0] + low[1]) + low[2]) + low[3];
            }
            uint32_t* tail = y + (to + 2) * 4;
            tail[0] = as_bits(top[0] / 127.0f);
            tail[1] = as_bits(all[0]);
            tail[2] = as_bits(all[1]);
            tail[3] = as_bits(top[1] / 127.0f);
        }
    };
    if (uint64_t(rows) * n * 32 < 50000) for (size_t at = 0; at < rows; ++at) row(at);
    else r.each(rows, row);
}

// NEAR_BLOCKS: the highest score of every 256. u: scores a row (a multiple of 4), blocks a row.
// 0: scores. 1: [row][block]. A block that holds a score which is infinite or no number is +infinity; a block past the
// scores is -infinity.
// The rows are the dispatch's second count (r.gy): the shader has its row from gl_WorkGroupID.y and no number for the rows.
// The blocks are u[1], which is the dispatch's first count.
inline void near_blocks(const Run& r) {
    const size_t n = size_t(r.u(0) / 4) * 4, blocks = r.u(1), rows = r.gy;
    const float* s = r.b[0].f();
    float* high = r.b[1].f();
    if (blocks) fits(uint64_t(rows) * n, r.b[0].floats(), "near_blocks", "the scores (binding 0)");
    fits(uint64_t(rows) * blocks, r.b[1].floats(), "near_blocks", "the blocks' highest (binding 1)");
    const auto block = [&](size_t at) {
        const size_t row = at / blocks, b = at % blocks, end = (b + 1) * 256 < n ? (b + 1) * 256 : n;
        const float* v = s + row * n;
        float m = as_float(0xff800000u);
        for (size_t i = b * 256; i < end; ++i) m = broken(v[i]) ? as_float(0x7f800000u) : higher(m, v[i]);
        high[row * blocks + b] = m;
    };
    if (rows * n < 50000) for (size_t at = 0; at < rows * blocks; ++at) block(at);
    else r.each(rows * blocks, block);
}

// NEAR_BAR: a height that at least `most` of a row's blocks reach. u: scores a row, blocks a row, most, uints a row of the answer.
// 0: the blocks' highest. 1: the answer, of each row: 0 (how many, which near_take counts), the highest, the bar, 0.
// The heights below the highest are counted in 32 steps of 1, a block at (highest - its height) / 1 cut to a whole number;
// the first step, from above, with which `most` are reached is counted again in 32 steps of a 32nd (the last step if none
// is). The bar is the lower end of that step, less 1e-3. The shader reads 2048 blocks of a row and no more.
// The rows are the dispatch's first count (r.gx): the shader has its row from gl_WorkGroupID.x and no number for the rows.
inline void near_bar(const Run& r) {
    const uint32_t N = r.u(1), most = r.u(2), room = r.u(3), rows = r.gx;
    const uint32_t read = N < 2048 ? N : 2048;
    const float* high = r.b[0].f();
    uint32_t* answer = r.b[1].u();
    if (rows) fits(uint64_t(rows - 1) * N + read, r.b[0].floats(), "near_bar", "the blocks' highest (binding 0)");
    if (rows) fits(uint64_t(rows - 1) * room + 4, r.b[1].floats(), "near_bar", "the answer (binding 1)");
    for (uint32_t row = 0; row < rows; ++row) {
        const float* v = high + size_t(row) * N;
        float top = as_float(0xff800000u);
        for (uint32_t i = 0; i < read; ++i) top = higher(top, v[i]);
        float from = top, width = 1.0f, bar = top;
        uint32_t before = 0;
        for (uint32_t round = 0; round < 2; ++round) {
            uint32_t count[32] = {};
            for (uint32_t i = 0; i < read; ++i) {
                const float d = (from - v[i]) / width;
                if (d >= 0.0f && d < 32.0f) ++count[uint32_t(d)];
            }
            uint32_t sum = round == 1 ? before : 0, first = 31, less = 0;
            for (uint32_t i = 0; i < 32; ++i) { sum += count[i]; if (sum >= most) { first = i; break; } }
            for (uint32_t i = 0; i < first; ++i) less += count[i];
            if (round == 0) before = less;
            bar = from - float(first + 1) * width;
            from -= float(first) * width;
            width /= 32.0f;
        }
        uint32_t* to = answer + size_t(row) * room;
        to[0] = 0;
        to[1] = as_bits(top);
        to[2] = as_bits(bar - 1e-3f);
        to[3] = 0;
    }
}

// NEAR_TAKE: every score at or above the bar. u as near_bar. 0: scores. 1: the blocks' highest. 2: the answer near_bar began:
// how many reach the bar (all of them, also those there is no room for), the highest, the bar, 0, then (id, score) while
// two more words fit a row's `uints`. A block whose highest is below the bar is not read.
// The card writes them in no order; here they are in the order of their ids. nearest.hpp sorts them.
// The rows are the dispatch's second count (r.gy), as in near_blocks.
inline void near_take(const Run& r) {
    const size_t n = size_t(r.u(0) / 4) * 4, blocks = r.u(1), room = r.u(3), rows = r.gy;
    const float* s = r.b[0].f();
    const float* high = r.b[1].f();
    uint32_t* answer = r.b[2].u();
    if (blocks) fits(uint64_t(rows) * n, r.b[0].floats(), "near_take", "the scores (binding 0)");
    fits(uint64_t(rows) * blocks, r.b[1].floats(), "near_take", "the blocks' highest (binding 1)");
    if (rows) fits(uint64_t(rows - 1) * room + (room > 4 ? room : 4), r.b[2].floats(), "near_take", "the answer (binding 2)");
    const auto take = [&](size_t row) {
        uint32_t* to = answer + row * room;
        const float* v = s + row * n;
        const float bar = as_float(to[2]);
        uint32_t count = to[0];
        for (size_t b = 0; b < blocks; ++b) {
            if (high[row * blocks + b] < bar) continue;
            const size_t end = (b + 1) * 256 < n ? (b + 1) * 256 : n;
            for (size_t i = b * 256; i < end; ++i) if (v[i] >= bar) {
                const size_t at = 4 + 2 * size_t(count++);
                if (at + 1 < room) { to[at] = uint32_t(i); to[at + 1] = as_bits(v[i]); }
            }
        }
        to[0] = count;
    };
    if (rows * n < 50000) for (size_t row = 0; row < rows; ++row) take(row);
    else r.each(rows, take);
}

}  // namespace experts_ops

inline void add_experts(Table& table) {
    table["pick"] = experts_ops::pick;
    table["pick32"] = experts_ops::pickat;
    table["pick64"] = experts_ops::pickat;
    table["place"] = experts_ops::place;
    table["halve"] = experts_ops::halve;
    table["bytes"] = experts_ops::bytes;
    // The device looks these three up by their whole names: it does not cut a name that begins with "near_".
    table["near_blocks"] = experts_ops::near_blocks;
    table["near_bar"] = experts_ops::near_bar;
    table["near_take"] = experts_ops::near_take;
}

}  // namespace any::cpu
