// Per-replay prompt tuning. All decisions occur outside CUDA graphs, before the first row.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstddef>
#include <vector>
#include <limits>
#include <chrono>

namespace qe::model {

struct PromptDepthPolicy {
    using Clock = std::chrono::steady_clock;
    static constexpr size_t MiB = size_t{1} << 20;
    struct Option { int chunk; size_t loan; };
    struct Sample {
        int chunk = 0, count = 0;
        size_t loan = 0;
        double ms_per_token = 0;
    };
    // The only statistics retained are local timings and size buckets. The model, placement
    // and device are scoped to one replay. Never share them across processes.
    struct Trial {
        int64_t rows = 0, done = 0;
        int bucket = 0, chunk = 0;
        size_t loan = 0;
        Clock::time_point started{};
    } trial;
    std::array<std::array<Sample, 2>, 24> history{};

    static int bucket(int64_t pos, int64_t n) {
        const auto end = pos + n;
        const int depth = end <= 2051 ? 0 : end <= 8192 ? 1 : end <= 32768 ? 2 : 3;
        const int size = n <= 512 ? 0 : n <= 1024 ? 1 : n <= 2048 ? 2 :
                         n <= 4096 ? 3 : n <= 8192 ? 4 : 5;
        return depth * 6 + size;
    }
    // Each query has n_kv / block complete blocks and one tail, even at an exact boundary.
    static int64_t blocks(int64_t end, int64_t block) { return end / block + 1; }
    static bool all_selected(int64_t end, int64_t width) { return end <= width; }

    // Exact suffix accounting. The first chunk may never leave and a large chunk must
    // not sneak past the cap via the ordinary 512 MiB minimum loan check.
    static constexpr size_t impossible = (std::numeric_limits<size_t>::max)();
    // Keep the highest-ranked prefix that fits the actual allocation order.
    // Only shrink an explicitly elastic plan. The host store is not expanded.
    static size_t fit_experts(std::vector<uint8_t>& resident, const std::vector<int32_t>& rank,
                              const std::vector<size_t>& bytes, size_t granule, size_t budget) {
        if (!granule || bytes.size() != resident.size() || rank.size() != resident.size()) return impossible;
        std::vector<size_t> order;
        for (size_t i = 0; i < resident.size(); ++i) if (resident[i]) {
            if (bytes[i] == 0 || bytes[i] > impossible - 255 || rank[i] < 0) return impossible;
            order.push_back(i);
        }
        auto fits = [&] {
            size_t spare = 0, avail = budget;
            for (size_t i = 0; i < resident.size(); ++i) if (resident[i]) {
                const size_t aligned = (bytes[i] + 255) & ~size_t(255);
                if (aligned > spare) {
                    spare = std::max(granule, aligned);
                    if (spare > avail) return false;
                    avail -= spare;
                }
                spare -= aligned;
            }
            return true;
        };
        if (fits()) return order.size();
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return rank[a] < rank[b]; });
        size_t lo = 0, hi = order.size();
        while (hi - lo > 1) {
            const size_t mid = lo + (hi - lo) / 2;
            for (size_t j = 0; j < order.size(); ++j) resident[order[j]] = j < mid;
            if (fits()) lo = mid;
            else hi = mid;
        }
        for (size_t j = 0; j < order.size(); ++j) resident[order[j]] = j < lo;
        return lo;
    }
    static size_t required_loan(size_t need, size_t free, size_t keep, size_t limit,
                                const std::vector<size_t>& sizes) {
        if (need > impossible - keep) return impossible;
        if (free >= need + keep) return 0;
        const size_t deficit = need + keep - free;
        size_t sum = 0;
        for (size_t i = sizes.size(); i > 1; --i) {
            if (sizes[i-1] > limit - sum) break;
            sum += sizes[i-1];
            if (sum >= deficit) return sum;
        }
        return impossible;
    }
    static bool may_lend(size_t limit, size_t used, const std::vector<size_t>& sizes) {
        return sizes.size() > 1 && used <= limit && sizes.back() <= limit - used;
    }

    // A read that fits in the fewest passes without a loan is not split to compare: on IQ3_XXS one pass took
    // less time at all four lengths tried, 3.1% over 48 reads.
    // Candidate 0 minimizes chunk count, then bytes transferred. Challenger = cheapest
    // smaller size that saves a loan, or an adjacent size within one extra pass. The
    // first two reads compare both once, a second pair reduces warm-up bias. Keep
    // the incumbent within 5% and refresh a challenger once every 32 matching reads.
    int select(int64_t pos, int64_t n, const std::vector<Option>& choices, bool fixed) {
        if (choices.empty()) return 0;
        if (fixed) return choices.front().chunk;
        const auto passes = [n](int c) { return 1 + (n - 1) / c; };
        Option primary = choices.front();
        for (const auto& c : choices) {
            if (passes(c.chunk) == passes(primary.chunk) && c.loan < primary.loan) primary = c;
        }
        if (!primary.loan) return primary.chunk;
        Option other{};
        for (const auto& c : choices) {
            if (c.chunk >= primary.chunk || passes(c.chunk) > passes(primary.chunk) + 1) continue;
            if (!other.chunk || c.loan < other.loan) other = c;
        }
        if (!other.chunk || n <= 1024) return primary.chunk;
        auto& h = history[bucket(pos,n)];
        if (h[0].chunk != primary.chunk || h[0].loan != primary.loan ||
            h[1].chunk != other.chunk || h[1].loan != other.loan) {
            h[0] = Sample{primary.chunk, 0, primary.loan};
            h[1] = Sample{other.chunk, 0, other.loan};
        }
        if (h[0].count < 2 || h[1].count < 2)
            return h[0].count <= h[1].count ? primary.chunk : other.chunk;
        const bool wins = h[1].ms_per_token < 0.95 * h[0].ms_per_token;
        const bool refresh = (h[0].count + h[1].count) % 32 == 0;
        return wins != refresh ? other.chunk : primary.chunk;
    }
    void observe(double elapsed_ms) {
        if (!trial.chunk || trial.done != trial.rows || trial.rows <= 0 || !(elapsed_ms > 0)) return;
        for (auto& s : history[trial.bucket]) {
            if (s.chunk != trial.chunk || s.loan != trial.loan) continue;
            const double sample = elapsed_ms / trial.rows;
            s.ms_per_token += (sample - s.ms_per_token) / std::min(++s.count, 4);
        }
    }
};
}  // namespace qe::model
