// The best few scores of a word, as nearest.comp leaves them, and what may be concluded from them.
#pragma once
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <vector>

namespace any {
struct Nearest {
    static constexpr uint32_t most = 64, uints = 512, a_block = 256;   // at least so many of the best; the room of a word's answer; scores a block
    static bool suits(uint32_t vocab) { return vocab % 4 == 0 && vocab >= 4 * most * a_block && vocab <= 2048 * a_block; }
    static uint32_t blocks(uint32_t vocab) { return (vocab + a_block - 1) / a_block; }

    struct One { uint32_t id; float score; };
    std::vector<One> some;      // highest first, of equal scores the lower id first
    float top = 0, bar = 0;     // the highest of all; every score that is not in `some` is lower than the bar
    bool complete = false;      // no: more reached the bar than there was room for, or a score is no number

    void take(const uint32_t* answer, float scale) {
        const uint32_t n = answer[0], room = (uints - 4) / 2;
        top = std::bit_cast<float>(answer[1]) * scale;
        bar = std::bit_cast<float>(answer[2]) * scale;
        complete = n && n <= room && std::isfinite(top) && scale > 0;
        some.clear();
        if (!complete) return;
        for (uint32_t i = 0; i < n; ++i) some.push_back({answer[4 + 2 * i], std::bit_cast<float>(answer[5 + 2 * i]) * scale});
        order();
    }
    void order() { std::sort(some.begin(), some.end(), [](const One& a, const One& b) { return a.score > b.score || (a.score == b.score && a.id < b.id); }); }
    // After scores were lowered, none raised: are the first k of `some` still the best k of all? Drops what fell below the bar.
    bool settles(size_t k) {
        if (!complete) return false;
        order();
        while (!some.empty() && some.back().score < bar) some.pop_back();
        return some.size() >= k;
    }
};
}  // namespace any
