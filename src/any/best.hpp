#pragma once
#include <algorithm>
#include <bit>
#include <cstdint>
#include <numeric>
#include <vector>

namespace any {
// Whether every score is a finite number, by its bits. The highest score alone does not tell: one that is no number loses every comparison.
inline bool all_numbers(const std::vector<float>& v) {
    uint32_t bad = 0;
    for (const float x : v) bad |= uint32_t((std::bit_cast<uint32_t>(x) & 0x7f800000u) == 0x7f800000u);
    return !bad;
}
// The ids of the k highest scores, highest first; of equal scores the lower id first. Written for a vocabulary of a quarter million
// and a k of a few dozen, once a word while the card waits: 32 scores at a time are passed over when none beats the k-th so far.
inline std::vector<uint32_t> best_of(const std::vector<float>& v, size_t k) {
    k = (std::min)(k, v.size());
    const auto before = [&](uint32_t a, uint32_t b) { return v[a] > v[b] || (v[a] == v[b] && a < b); };
    std::vector<uint32_t> best;
    if (!k) return best;
    if (k > 256) {
        best.resize(v.size());
        std::iota(best.begin(), best.end(), 0u);
        std::partial_sort(best.begin(), best.begin() + std::ptrdiff_t(k), best.end(), before);
        best.resize(k);
        return best;
    }
    best.resize(k);
    std::iota(best.begin(), best.end(), 0u);
    std::make_heap(best.begin(), best.end(), before);   // the last of them in front
    float least = v[best[0]];
    for (size_t i = k; i < v.size();) {
        const size_t end = (std::min)(v.size(), i + 32);
        if (end == i + 32) {
            uint32_t any_above = 0;
            for (size_t j = 0; j < 32; ++j) any_above |= uint32_t(v[i + j] > least);
            if (!any_above) { i = end; continue; }
        }
        for (; i < end; ++i) if (v[i] > least) {
            std::pop_heap(best.begin(), best.end(), before);
            best.back() = uint32_t(i);
            std::push_heap(best.begin(), best.end(), before);
            least = v[best[0]];
        }
    }
    std::sort_heap(best.begin(), best.end(), before);
    return best;
}
}  // namespace any
