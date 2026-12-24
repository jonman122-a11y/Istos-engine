// Request-local router observations for a single model. No text, token IDs, or disk state.
// The owner of the model must also own the map. Never mix models, packs or user sessions.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <utility>
#include <vector>

namespace qe::placement {
using Histogram = std::vector<uint32_t>;

struct RouteForecast {
    // Controls let callers separate prompt effects and global popularity from association.
    std::vector<double> prompt, global, pooled, learned;
    double confidence = 0;
    size_t matches = 0;
};

class RouteMap {
    using Rates = std::vector<double>;
    struct Observation { Rates key, answer; };
    static constexpr size_t capacity = 32;
    size_t layers_, experts_, top_;
    Rates prior_;
    std::deque<Observation> bank_;

    bool rates(const Histogram& h, Rates& out) const {
        if (!layers_ || layers_ > 40 || !experts_ || experts_ > 256 ||
            !top_ || top_ > experts_ || h.size() != layers_ * experts_) return false;
        uint64_t positions = 0;
        for (size_t l = 0; l < layers_; ++l) {
            uint64_t sum = 0, peak = 0;
            for (size_t e = 0; e < experts_; ++e) {
                uint64_t c = h[l * experts_ + e];
                sum += c;
                peak = std::max(peak, c);
            }
            if (!l) positions = sum / top_;
            if (!positions || positions > 1000000000 || sum != positions * top_ || peak > positions)
                return false;
        }
        out.resize(h.size());
        for (size_t i = 0; i < h.size(); ++i) out[i] = h[i] / double(positions);
        return true;
    }

    static double similarity(const Rates& a, const Rates& b, const Rates& center) {
        double dot = 0, aa = 0, bb = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            const double x = a[i] - center[i], y = b[i] - center[i];
            dot += x*y;
            aa += x*x;
            bb += y*y;
        }
        return aa*bb > 1e-20 ? std::clamp(dot / std::sqrt(aa*bb), 0., 1.) : 0.;
    }

public:
    RouteMap(size_t layers, size_t experts, size_t top, const Histogram& calibration)
        : layers_(layers), experts_(experts), top_(top) {
        if (!rates(calibration, prior_)) prior_.clear();
    }
    bool valid() const { return !prior_.empty(); }
    size_t size() const { return bank_.size(); }
    void clear() { bank_.clear(); }

    // Call only after a committed, complete answer. Failed observations change nothing.
    bool observe(const Histogram& prompt, const Histogram& committed) {
        Observation item;
        if (!valid() || !rates(prompt, item.key) || !rates(committed, item.answer)) return false;
        bank_.push_back(std::move(item));
        if (bank_.size() > capacity) bank_.pop_front();
        return true;
    }

    // Read-only. No answer, task label, prompt length forecast or future routes required.
    bool predict(const Histogram& prompt, RouteForecast& out) const {
        Rates q;
        out = {};
        if (!valid() || !rates(prompt, q)) return false;
        const size_t n = prior_.size();
        Rates center(n), sum(n);
        for (const auto& pair : bank_)
            for (size_t i = 0; i < n; ++i) {
                center[i] += pair.key[i];
                sum[i] += pair.answer[i];
            }
        // Center on previous prompts to suppress template and generally busy experts.
        // All previous answers get one vote, so long answers cannot dominate by length.
        const double k = double(bank_.size());
        if (k) for (auto& v : center) v /= k;
        struct Match { double score; size_t index; };
        std::vector<Match> best;
        for (size_t j = 0; j < bank_.size(); ++j) {
            const double c = similarity(q, bank_[j].key, center);
            if (c > .05) best.push_back({c, j});
        }
        std::stable_sort(best.begin(), best.end(), [](Match a, Match b) { return a.score > b.score; });
        if (best.size() > 3) best.resize(3);
        out.matches = best.size();
        Rates near(n);
        double total = 0;
        for (const auto& match : best) {
            const double w = match.score * match.score;
            total += w;
            for (size_t i = 0; i < n; ++i) near[i] += w * bank_[match.index].answer[i];
        }
        // A weak match falls back toward global popularity. Strength is a heuristic,
        // not a calibrated probability. Never discard the prior or the current prompt.
        const double mix = best.empty() ? 0. : std::min(.65, best.front().score) * std::min(1., k / 4.);
        out.confidence = mix;
        out.prompt.resize(n);
        out.global.resize(n);
        out.pooled.resize(n);
        out.learned.resize(n);
        for (size_t i = 0; i < n; ++i) {
            out.prompt[i] = .75 * prior_[i] + .25 * q[i];
            out.global[i] = (3. * prior_[i] + sum[i]) / (3. + k);
            out.pooled[i] = .75 * out.global[i] + .25 * q[i];
            out.learned[i] = mix ? (1. - mix) * out.pooled[i] + mix * near[i] / total : out.pooled[i];
        }
        return true;
    }
};
} // namespace qe::placement
