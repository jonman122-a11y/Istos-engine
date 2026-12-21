#include "greedy.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <limits>
#include <vector>

namespace qe::cpu {
bool check_greedy() {
    constexpr float inf = std::numeric_limits<float>::infinity();
    constexpr float nan = std::numeric_limits<float>::quiet_NaN();
    constexpr float snan = std::bit_cast<float>(uint32_t{0x7f800001});
    const auto same = [](const float* data, int n, int expected) {
        return greedy_scalar(data, n) == expected && greedy_avx2(data, n) == expected;
    };
    const float small[]{-2, 4, 4, 1};
    if (!same(nullptr, 1, -1) || !same(small, 0, -1) || !same(small, -1, -1) ||
        !same(small, 1, 0) || !same(small, 4, 1))
        return false;

    alignas(32) std::array<float, 80> buffer{};
    uint32_t seed = 123456789;
    constexpr int lengths[]{7, 8, 15, 16, 17, 23, 31, 32, 33, 63, 64, 65};
    for (int offset = 0; offset < 8; ++offset) {
        auto* values = buffer.data() + offset;
        for (int n : lengths) {
            for (int i = 0; i < n; ++i) {
                seed = seed * 1664525u + 1013904223u;
                values[i] = static_cast<float>(static_cast<int>(seed >> 18) - 8192) / 16.0f;
            }
            if (!same(values, n, greedy_scalar(values, n))) return false;
            values[1] = values[n - 1] = std::numeric_limits<float>::max();
            if (!same(values, n, 1)) return false;
            for (int at : {0, n / 2, n - 1}) {
                const float old = values[at];
                for (float bad : {inf, -inf, nan, snan}) {
                    values[at] = bad;
                    if (!same(values, n, -1)) return false;
                }
                values[at] = old;
            }
        }
    }
    buffer.fill(std::numeric_limits<float>::lowest());
    if (!same(buffer.data(), 80, 0)) return false;
    buffer.fill(-1.0f);
    buffer[3] = -0.0f;
    buffer[72] = 0.0f;
    if (!same(buffer.data(), 80, 3)) return false;
    buffer[79] = std::numeric_limits<float>::denorm_min();
    if (!same(buffer.data(), 80, greedy_scalar(buffer.data(), 80))) return false;

    constexpr int vocab = 248320;
    std::vector<float> row(vocab, -3.25f);
    row[vocab - 1] = 5.0f;
    if (!same(row.data(), vocab, vocab - 1)) return false;
    row[vocab - 9] = 5.0f;
    if (!same(row.data(), vocab, vocab - 9) || !same(row.data() + 1, vocab - 2, vocab - 10))
        return false;
    row[vocab - 1] = -inf;
    return same(row.data(), vocab, -1);
}
} // namespace qe::cpu
