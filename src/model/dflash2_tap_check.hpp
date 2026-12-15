// Host summaries for the explicitly enabled synthetic DFlash2 target-feature check.
#pragma once

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace qe::model::dflash2_check {

constexpr int width = 2048;
constexpr int layers = 5;
using Features = std::array<std::array<float, width>, layers>;

inline bool position(const char* input, int64_t& pos) {
    pos = -1;
    if (input == nullptr) return true;
    const char* end = input + std::strlen(input);
    int64_t value;
    const auto result = std::from_chars(input, end, value);
    if (result.ec != std::errc() || result.ptr != end || value < 0) return false;
    pos = value;
    return true;
}

struct Summary {
    int finite = 0, nonzero = 0;
    double rms = 0.0, min_delta = -1.0;
    std::array<double, 4> sketch{};
};

inline std::array<Summary, layers> summarize(const Features& values) {
    std::array<Summary, layers> result{};
    for (int layer = 0; layer < layers; ++layer) {
        auto& stats = result[layer];
        double energy = 0.0;
        for (int channel = 0; channel < width; ++channel) {
            const double v = values[layer][channel];
            if (!std::isfinite(v)) continue;
            ++stats.finite;
            if (v != 0.0) ++stats.nonzero;
            energy += v * v;
            // Four repeatable sign projections across channels, sharing the same signs across layers and runs.
            uint32_t signs = static_cast<uint32_t>(channel) + 1;
            signs = (signs ^ (signs >> 16)) * 0x7feb352du;
            signs = (signs ^ (signs >> 15)) * 0x846ca68bu;
            signs ^= signs >> 16;
            for (int k = 0; k < 4; ++k) stats.sketch[k] += (signs & (1u << k)) ? v : -v;
        }
        stats.rms = std::sqrt(energy / width);
        if (energy > 0.0)
            for (double& entry : stats.sketch) entry /= std::sqrt(energy);
        for (int other = 0; other < layer; ++other) {
            double squared = 0.0;
            for (int channel = 0; channel < width; ++channel) {
                const double difference = static_cast<double>(values[layer][channel]) - values[other][channel];
                if (std::isfinite(difference)) squared += difference * difference;
            }
            const double scale = std::max(stats.rms, result[other].rms);
            const double distance = scale > 0.0 ? std::sqrt(squared / width) / scale : 0.0;
            if (other == 0 || distance < stats.min_delta) stats.min_delta = distance;
        }
    }
    return result;
}

}  // namespace qe::model::dflash2_check
