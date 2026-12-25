// The processor's programs for Qwen4's choice of blocks of cells (QWEN4.md, "Which words it sees"): the shaders BLOCKKEYS,
// BLOCKSCORE, CHOOSE, CHOOSE LIST and CELLS of ops.comp, with their buffer layouts and numbers.
#pragma once
#include "cpu_run.hpp"
#include "gguf.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace any::cpu {
namespace cells_ {

// A dot product in the order every program of the processor uses: sixteen running sums, number i to sum i % 16, folded by
// halves, ((s0+s8)+(s4+s12))+((s2+s10)+(s6+s14)) and the same for the odd ones, the even before the odd.
inline float dot16(const float* a, const float* b, size_t n) {
    float s[16] = {};
    size_t i = 0;
    for (; i + 16 <= n; i += 16)
        for (size_t k = 0; k < 16; ++k) s[k] += a[i + k] * b[i + k];
    for (size_t k = 0; i < n; ++i, ++k) s[k] += a[i] * b[i];
    for (size_t half = 8; half; half /= 2)
        for (size_t k = 0; k < half; ++k) s[k] += s[k + half];
    return s[0];
}

// A program stops here, on the thread that was asked for it, when its numbers would take it out of a buffer.
inline void inside(bool ok, const char* program, const char* what) {
    if (!ok) throw std::runtime_error(std::string(program) + ": " + what + " would leave its buffer");
}

// A score as the shaders compare it: its bits without the sign. Scores are not negative, so their bits sort as they do.
inline uint32_t key(const uint32_t* score, uint32_t j) { return score[j] & 0x7fffffffu; }

// What a token takes of its finished blocks, as CHOOSE writes it: the lowest score taken (bits), the block that is cut, how
// many of its cells, finished blocks.
struct Pick { uint32_t lowest, cut, some, full; };

// How many cells of block j are taken (CHOOSE's and CELLS' taken()): all of a block that scores above the lowest, or that
// scores the lowest and lies before the cut one; `some` of the cut one; none of the others.
inline uint32_t taken(const uint32_t* score, uint32_t j, const Pick& k, uint32_t b) {
    const uint32_t mine = key(score, j);
    return mine > k.lowest || (mine == k.lowest && j < k.cut) ? b : j == k.cut ? k.some : 0;
}

// The cells a token takes, in rising order: of each finished block what taken() says, then the cells of the unfinished block.
// The shader lists the unfinished block with one lane a cell and has 64 lanes, so at most 64 of them are written.
// room: the numbers the list's buffer holds. The readers (score1l, chunk1l, blend1l) take the list's length from model.hpp,
// top_ + words a block - 1, which is what a choosing token takes.
inline void list(const uint32_t* score, const Pick& k, uint32_t full, uint32_t b, uint32_t unfinished, uint32_t* cell, size_t room, const char* program) {
    size_t at = (std::min)(unfinished, 64u);
    for (uint32_t j = 0; j < full; ++j) at += taken(score, j, k, b);
    inside(at <= room, program, "the list of cells");
    at = 0;
    for (uint32_t j = 0; j < full; ++j)
        for (uint32_t c = 0, some = taken(score, j, k, b); c < some; ++c) cell[at++] = j * b + c;
    for (uint32_t c = 0; c < (std::min)(unfinished, 64u); ++c) cell[at++] = full * b + c;
}

// CHOOSE for one token with n stored cells, of which `limit` are taken. False if it takes all of them (pick = 0, no list).
//
// The shader searches the bits of the (whole + 1)th best score nine ways a pass, ten passes. Its range starts at 2^31 and a
// pass leaves ceil(range / 9), which is 1 after ten passes whatever the scores, and it keeps
//     blocks that reach `lowest` > whole >= blocks that reach `high` = above
// throughout. So it ends at lowest = the (whole + 1)th largest key exactly and above = the blocks with a larger key: nothing
// depends on the search's precision. Then it cuts the (whole - above + 1)th block, by place, among those that score `lowest`.
// With rest = 0 the cut block gives no cell; with whole = 0 the cut block is the first of the best.
inline bool choose_one(const uint32_t* score, uint32_t n, uint32_t b, uint32_t limit, Pick& out) {
    const uint32_t full = n / b;
    if (n <= limit) { out = {0, 0, 0, 0}; return false; }
    const uint32_t take = limit - (n - full * b), whole = take / b, rest = take - whole * b;
    static thread_local std::vector<uint32_t> keys;
    uint32_t lowest = 0, above = 0;
    if (whole < full) {
        keys.resize(full);
        for (uint32_t j = 0; j < full; ++j) keys[j] = key(score, j);
        std::nth_element(keys.begin(), keys.begin() + whole, keys.end(), std::greater<uint32_t>());
        lowest = keys[whole];
        for (uint32_t j = 0; j < whole; ++j) above += keys[j] > lowest;   // those above lie before it after nth_element
    } else {
        // Fewer blocks than asked: no value is reached by more than `whole` blocks, and the shader's search ends at 0 with
        // above = the blocks whose key is not 0.
        for (uint32_t j = 0; j < full; ++j) above += key(score, j) != 0;
    }
    const uint32_t wanted = whole - above + 1;
    // UNSURE: with fewer blocks than asked (whole >= full) fewer than `wanted` blocks score `lowest`, and the shader then writes a
    // shared number that no lane set. Here the cut block is then `full`, one past the last: every finished block is taken whole.
    // model.hpp cannot ask for it: n > limit and limit >= n % b give full > whole.
    uint32_t cut = full;
    for (uint32_t j = 0, ties = 0; j < full; ++j)
        if (key(score, j) == lowest && ++ties == wanted) { cut = j; break; }
    out = {lowest, cut, rest, full};
    return true;
}

// BLOCKKEYS: the key of each block of words, the mean of its words' keys, normalised and rotated by its first word's place.
// u: blocks, width, words a block, first block, rotated width, layout (0: neighbours turn together; else the two halves of
// the rotated numbers). f: eps. 0: the words' keys, from the first block's first word, `width` each. 1: the norm's weights.
// 2: the blocks' keys, `width` each, block `first block + j` at its own row. 3: (cos, sin) for position * (rotated / 2) + k.
// The sums run one number after another, as each lane of the shader has them.
inline void blockkeys(const Run& r) {
    const uint32_t blocks = r.u(0), d = r.u(1), b = r.u(2), first = r.u(3), turned = r.u(4), half = turned / 2;
    const bool pairs = r.u(5) == 0;
    const float eps = r.f(0);
    const float *x = r.b[0].f(), *wave = r.b[3].f();
    float* y = r.b[2].f();
    const float* weight = r.b[1].f();
    if (!blocks || !d) return;
    const uint32_t most = (std::min)(turned, d);   // the numbers that turn
    inside(uint64_t(blocks) * b * d <= r.b[0].floats(), "blockkeys", "the words' keys");
    inside(d <= (r.w[1] ? size_t(r.w[1]->n0) : r.b[1].floats()), "blockkeys", "the norm's weights");
    inside((uint64_t(first) + blocks) * d <= r.b[2].floats(), "blockkeys", "the blocks' keys");
    if (most) {
        // The partner of a number that turns must be one of the block's numbers, and the last wave read must be there.
        inside(pairs ? ((most - 1) ^ 1u) < d : half && turned <= d, "blockkeys", "the rotated width");
        const uint64_t last = (uint64_t(first) + blocks - 1) * b * half + (pairs ? (most - 1) >> 1 : half - 1);
        inside(2 * (last + 1) <= r.b[3].floats(), "blockkeys", "the rotation");
    }
    static thread_local std::vector<float> decoded;
    if (const Weights* w = r.w[1]) {   // the weights as the file holds them
        decoded.resize(w->n0);
        decode_row(Q(w->format), w->row(0), decoded.data(), w->n0);
        weight = decoded.data();
    }
    const auto one = [&](size_t j) {
        static thread_local std::vector<float> mean;
        mean.resize(d);
        for (uint32_t i = 0; i < d; ++i) {
            float s = 0;
            for (uint32_t w = 0; w < b; ++w) s += x[(j * b + w) * d + i];
            mean[i] = s / float(b);
        }
        float squares = 0;
        for (uint32_t i = 0; i < d; ++i) squares += mean[i] * mean[i];
        const float scale = 1.0f / std::sqrt(squares / float(d) + eps);
        const size_t block = size_t(first) + j;
        for (uint32_t i = 0; i < d; ++i) {
            float v = mean[i] * scale * weight[i];
            if (i < turned) {
                const uint32_t k = pairs ? i >> 1 : i % half, other = pairs ? i ^ 1 : (i + half) % turned;
                const bool second = pairs ? (i & 1) != 0 : i >= half;
                const float o = mean[other] * scale * weight[other];
                const float* a = wave + 2 * (block * b * half + k);
                v = second ? v * a[0] + o * a[1] : v * a[0] - o * a[1];
            }
            y[block * d + i] = v;
        }
    };
    if (double(blocks) * d * b < 50000) for (size_t j = 0; j < blocks; ++j) one(j);
    else r.each(blocks, one);
}

// BLOCKSCORE: s[token][block] = the sum over the query heads of max(0, q . key), for the blocks the token has all words of.
// u: tokens, heads, width, first position, words a block, blocks a token (the length of a token's row of scores).
// 0: the queries, [head][token], `width` each. 1: the blocks' keys. 2: the scores. The scores of blocks a token does not
// have all words of are left as they were. The width is cut to a multiple of four, as the shader reads it in fours.
// The shader starts a key at a number that depends on the block, for the card's cache; a dot product here is dot16.
inline void blockscore(const Run& r) {
    const uint32_t T = r.u(0), heads = r.u(1), d = (r.u(2) >> 2) * 4, pos = r.u(3), b = r.u(4), line = r.u(5);
    const float *q = r.b[0].f(), *keys = r.b[1].f();
    float* s = r.b[2].f();
    const uint32_t run = 256;   // blocks a task
    const auto some = [&](uint32_t t, uint32_t from, uint32_t to) {
        for (uint32_t j = from; j < to; ++j) {
            float sum = 0;
            for (uint32_t h = 0; h < heads; ++h) sum += (std::max)(dot16(keys + size_t(j) * d, q + (size_t(h) * T + t) * d, d), 0.0f);
            s[size_t(t) * line + j] = sum;
        }
    };
    inside(b != 0, "blockscore", "a block of no words");
    const uint32_t most = (pos + T) / b, runs = (most + run - 1) / run;
    if (!T || !most) return;
    // A token's row of scores must hold its blocks, or two tokens (two tasks) would write the same score.
    inside(line >= most, "blockscore", "a token's row of scores");
    inside(uint64_t(heads) * T * d <= r.b[0].floats(), "blockscore", "the queries");
    inside(uint64_t(most) * d <= r.b[1].floats(), "blockscore", "the blocks' keys");
    inside(uint64_t(T - 1) * line + most <= r.b[2].floats(), "blockscore", "the scores");
    if (double(most) * T * heads * d < 50000) {
        for (uint32_t t = 0; t < T; ++t) some(t, 0, (pos + t + 1) / b);
        return;
    }
    r.each(size_t(T) * runs, [&](size_t i) {
        const uint32_t t = uint32_t(i / runs), full = (pos + t + 1) / b, from = uint32_t(i % runs) * run;
        if (from < full) some(t, from, (std::min)(full, from + run));
    });
}

// CHOOSE and CHOOSE LIST: what each token takes of its finished blocks. u: blocks a token (the length of a token's row of
// scores), first position, words a block, cells beyond which there is a choice. 0: the scores. 1: pick[token], four whole
// numbers (Pick). With `listed`, 2: the cells the token takes, as CELLS lists them; a token that takes every cell gets no list.
// The number of tokens is the number of workgroups along x: the shader has no number for it.
inline void choose_any(const Run& r, bool listed) {
    const uint32_t line = r.u(0), pos = r.u(1), b = r.u(2), limit = r.u(3), T = r.gx;
    const uint32_t* score = r.b[0].u();
    uint32_t* pick = r.b[1].u();
    const char* name = listed ? "chooselist" : "choose";
    inside(b != 0, name, "a block of no words");
    inside(uint64_t(T) * 4 <= r.b[1].floats(), name, "pick");
    // The last token has the most blocks, and it chooses if any does.
    if (T && uint64_t(pos) + T > limit) inside(uint64_t(T - 1) * line + (pos + T) / b <= r.b[0].floats(), name, "the scores");
    const auto one = [&](size_t t) {
        const uint32_t n = pos + uint32_t(t) + 1;
        const uint32_t* mine = score + t * line;
        Pick k;
        const bool chose = choose_one(mine, n, b, limit, k);
        pick[t * 4] = k.lowest; pick[t * 4 + 1] = k.cut; pick[t * 4 + 2] = k.some; pick[t * 4 + 3] = k.full;
        // The shader has one buffer for the list and writes every token's at its start: model.hpp asks for it with one token.
        if (listed && chose) list(mine, k, k.full, b, n - k.full * b, r.b[2].u(), r.b[2].floats(), name);
    };
    if (listed || T < 2 || double(T) * ((pos + T) / (std::max)(b, 1u)) < 50000) for (size_t t = 0; t < T; ++t) one(t);
    else r.each(T, one);
}
inline void choose(const Run& r) { choose_any(r, false); }
inline void chooselist(const Run& r) { choose_any(r, true); }

// CELLS: the cells a token takes, in rising order. u: finished blocks, words a block, cells of the unfinished block, where the
// token's scores start, the token within its window (its place in pick). 0: the scores. 1: pick (CHOOSE). 2: the cells.
inline void cells(const Run& r) {
    const uint32_t full = r.u(0), b = r.u(1);
    inside((uint64_t(r.u(4)) + 1) * 4 <= r.b[1].floats(), "cells", "pick");
    inside(uint64_t(r.u(3)) + full <= r.b[0].floats(), "cells", "the scores");
    const uint32_t* k = r.b[1].u() + size_t(r.u(4)) * 4;
    list(r.b[0].u() + r.u(3), Pick{k[0], k[1], k[2], k[3]}, full, b, r.u(2), r.b[2].u(), r.b[2].floats(), "cells");
}

}  // namespace cells_

inline void add_cells(Table& table) {
    table["blockkeys"] = cells_::blockkeys;
    table["blockscore"] = cells_::blockscore;
    table["choose"] = cells_::choose;
    table["chooselist"] = cells_::chooselist;
    table["cells"] = cells_::cells;
}

}  // namespace any::cpu
