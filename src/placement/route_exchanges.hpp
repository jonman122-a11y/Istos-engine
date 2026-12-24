// CPU planner only. A swap proposal is not permission to mutate a live cache.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
namespace qe::placement {
struct Exchange {
    size_t evict, promote;
    double net_bytes;
};

// Only same layer and same payload. Protect full layers, preserve physical slot geometry.
// Estimate one upload per promotion. The caller must separately price any host writes.
inline bool route_exchanges(size_t experts, const std::vector<uint8_t>& resident,
                            const std::vector<uint32_t>& bytes, const std::vector<double>& rate,
                            size_t limit, size_t horizon, std::vector<Exchange>& out) {
    out.clear();
    const size_t n = rate.size();
    if (!experts || experts > 256 || !n || n % experts || n / experts > 40 ||
        n != resident.size() || n != bytes.size() || !horizon || horizon > 4096) return false;
    for (size_t i = 0; i < n; ++i)
        if (resident[i] > 1 || !bytes[i] || !std::isfinite(rate[i]) ||
            rate[i] < 0. || rate[i] > 1. + 1e-12) return false;
    if (!limit || std::find(resident.begin(),resident.end(),0) == resident.end()) return true;
    std::vector<size_t> hot, cold;
    for (size_t start = 0; start < n; start += experts) {
        cold.clear();
        hot.clear();
        for (size_t i = start; i < start+experts; ++i)
            (resident[i] ? cold : hot).push_back(i);
        if (cold.empty() || hot.empty()) continue;
        auto order = [&](size_t a, size_t b, bool high) {
            if (bytes[a] != bytes[b]) return bytes[a] < bytes[b];
            if (rate[a] != rate[b]) return high ? rate[a] > rate[b] : rate[a] < rate[b];
            return a < b;
        };
        std::sort(cold.begin(),cold.end(),[&](size_t a, size_t b){ return order(a,b,false); });
        std::sort(hot.begin(),hot.end(),[&](size_t a, size_t b){ return order(a,b,true); });
        size_t c = 0, h = 0;
        while (c < cold.size() && h < hot.size()) {
            const auto x = cold[c], y = hot[h];
            if (bytes[x] < bytes[y]) { ++c; continue; }
            if (bytes[x] > bytes[y]) { ++h; continue; }
            const double delta = (rate[y] - rate[x]) * double(horizon) - 1.;
            if (delta > 1e-9) out.push_back({x,y,delta * bytes[y]});
            ++c;
            ++h;
        }
    }
    std::sort(out.begin(),out.end(),[](const Exchange& a, const Exchange& b) {
        if (a.net_bytes != b.net_bytes) return a.net_bytes > b.net_bytes;
        return a.promote < b.promote;
    });
    if (out.size() > limit) out.resize(limit);
    return true;
}
} // namespace qe::placement
