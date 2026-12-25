// The drafter's own programs on the processor (draft.comp, draft.hpp): the pick among a short list of words, whether the chain
// of guesses goes on, and the table of the listed words' vectors in half precision.
#pragma once
#include "cpu_run.hpp"
#include <cmath>
#include <stdexcept>

namespace any::cpu {
namespace draft {

inline void need_room(bool ok, const char* program) { if (!ok) throw std::runtime_error(std::string(program) + ": outside its buffer"); }

// PICK. u: words, parts. b0: scores. b1: a part's (best score, its place as bits, sum of exp(score - best), 0).
// The shader's 128 lanes each take every 128th word of the part and are joined in order; the same here, so the sums round alike.
inline void pick(const Run& r) {
    const uint32_t n = r.u(0), parts = r.u(1), each = (n + parts - 1) / (parts ? parts : 1);
    need_room(parts && size_t(n) * 4 <= r.b[0].bytes && size_t(parts) * 16 <= r.b[1].bytes, "draft_pick");
    const float* v = r.b[0].f();
    r.each(parts, [&](size_t g) {
        const uint32_t from = uint32_t(g) * each, to = (std::min)(n, from + each);
        float best_[128], sum_[128];
        uint32_t at_[128];
        for (uint32_t me = 0; me < 128; ++me) {
            float best = -3.0e38f, sum = 0;
            uint32_t at = from + me;
            for (uint32_t i = from + me; i < to; i += 128) {
                const float x = v[i];
                if (x > best) { sum *= std::exp(best - x); best = x; at = i; }
                sum += std::exp(x - best);
            }
            best_[me] = best; sum_[me] = sum; at_[me] = at;
        }
        float best = best_[0], sum = sum_[0];
        uint32_t at = at_[0];
        for (uint32_t i = 1; i < 128; ++i) {   // of equal scores the lower place wins
            const float x = best_[i];
            if (x > best || (x == best && at_[i] < at)) { sum *= std::exp(best - x); best = x; at = at_[i]; sum += sum_[i]; }
            else sum += sum_[i] * std::exp(x - best);
        }
        float* out = r.b[1].f() + g * 4;
        out[0] = best; std::memcpy(out + 1, &at, 4); out[2] = sum; out[3] = 0;
    });
}

// PICKALL. u: parts, which guess. b0: the parts. b1: guess[which] = (place, probability as bits).
inline void pickall(const Run& r) {
    const uint32_t parts = r.u(0), which = r.u(1);
    need_room(parts && size_t(parts) * 16 <= r.b[0].bytes && (size_t(which) + 1) * 8 <= r.b[1].bytes, "draft_pickall");
    const float* part = r.b[0].f();
    float best = part[0], sum = part[2];
    uint32_t at; std::memcpy(&at, part + 1, 4);
    for (uint32_t i = 1; i < parts; ++i) {
        const float x = part[4 * i];
        if (x > best) { sum *= std::exp(best - x); best = x; std::memcpy(&at, part + 4 * i + 1, 4); sum += part[4 * i + 2]; }
        else sum += part[4 * i + 2] * std::exp(x - best);
    }
    const float chance = 1.0f / sum;
    uint32_t* guess = r.b[1].u() + 2 * size_t(which);
    guess[0] = at; std::memcpy(guess + 1, &chance, 4);
}

// GATE. u: k, guesses in all, first of the programs that follow, how many of them. f: the least product. b0: the guesses, b1: the
// full numbers of groups of those programs, b2: the numbers they will be launched with. The shader's 64 invocations a group bound
// both loops, so the count comes from the launch (gx groups).
inline void gate(const Run& r) {
    const uint32_t k = r.u(0), all = r.u(1), first = r.u(2), many = r.u(3), lanes = r.gx * 64;
    uint32_t* guess = r.b[0].u();
    need_room((size_t(k) + 1) * 8 <= r.b[0].bytes, "draft_gate");
    float product = 1;
    for (uint32_t j = 0; j <= k; ++j) { float chance; std::memcpy(&chance, guess + 2 * j + 1, 4); product *= chance; }
    const bool on = product >= r.f(0);
    for (uint32_t i = 0; i < lanes; ++i) {
        if (i < 3 * many) {
            need_room((size_t(3) * first + i + 1) * 4 <= r.b[1].bytes && (size_t(3) * first + i + 1) * 4 <= r.b[2].bytes, "draft_gate");
            r.b[2].u()[3 * first + i] = on ? r.b[1].u()[3 * first + i] : 0;
        }
        if (!on && k + 1 + i < all) {
            need_room((size_t(k) + 2 + i) * 8 <= r.b[0].bytes, "draft_gate");
            guess[2 * (k + 1 + i)] = 0; guess[2 * (k + 1 + i) + 1] = 0;
        }
    }
}

// FETCH. u: width, which guess. b0: the table, two halves a word; b1: the guesses; b2: the guessed word's row as floats.
inline void fetch(const Run& r) {
    const uint32_t half_ = r.u(0) >> 1, which = r.u(1);
    need_room((size_t(which) + 1) * 8 <= r.b[1].bytes && size_t(half_) * 8 <= r.b[2].bytes, "draft_fetch");
    const size_t row = size_t(r.b[1].u()[2 * size_t(which)]) * half_;
    need_room((row + half_) * 4 <= r.b[0].bytes, "draft_fetch");
    const uint32_t* table = r.b[0].u() + row;
    float* y = r.b[2].f();
    for (uint32_t i = 0; i < half_; ++i) { y[2 * i] = from_half(uint16_t(table[i])); y[2 * i + 1] = from_half(uint16_t(table[i] >> 16)); }
}

// PACK. u: pairs, where in the table. b0: floats; b1: the table.
inline void pack(const Run& r) {
    const uint32_t pairs = r.u(0), at = r.u(1);
    need_room(size_t(pairs) * 8 <= r.b[0].bytes && (size_t(at) + pairs) * 4 <= r.b[1].bytes, "draft_pack");
    const float* x = r.b[0].f();
    uint32_t* table = r.b[1].u() + at;
    for (uint32_t i = 0; i < pairs; ++i) table[i] = uint32_t(to_half(x[2 * i])) | uint32_t(to_half(x[2 * i + 1])) << 16;
}

}  // namespace draft

inline void add_draft(Table& table) {
    table["draft_pick"] = draft::pick;
    table["draft_pickall"] = draft::pickall;
    table["draft_gate"] = draft::gate;
    table["draft_fetch"] = draft::fetch;
    table["draft_pack"] = draft::pack;
}

}  // namespace any::cpu
