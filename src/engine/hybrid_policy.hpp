// Optional measured rates for the exact load. Keep explicit rank profiles and full placements intact.
#pragma once
#include "placement/hybrid_residency.hpp"
#include <cstdlib>
#include <cstdio>
#include <filesystem>
#include <fstream>

namespace qe::placement {
inline bool switch_enabled(const char* name) {
    const auto p = std::getenv(name);
    return p && std::atoi(p) != 0;
}

// An explicit profile is bound to one native file and capacity, not to all models sharing its shape.
// Price estimates compare the same held-apart calibration inputs across three placements.
inline bool read_calibration(const char* path, const std::string& model, const RankedInput& in,
                             const RankedPlan& ranked, CostProfile& c) {
    std::error_code ec;
    const auto len = std::filesystem::file_size(path, ec);
    if (ec || len > 1048576) return false;
    std::ifstream f(path);
    std::string tag, key;
    if (!std::getline(f, tag) || tag != "ISTOS-HYBRID-1" || !std::getline(f, key) || key != model) return false;
    uint64_t size = 0, slots = 0;
    int l = 0, e = 0;
    double partial = 0, slow = 0, fast = 0;
    if (!(f >> size >> slots >> l >> e >> partial >> slow >> fast) ||
        size != std::filesystem::file_size(model, ec) || ec || l != in.n_layers || e != in.n_expert ||
        slots != uint64_t(in.cache_slots) || !(partial > 0 && slow > 0 && fast > 0) ||
        std::max({partial, slow, fast}) > 1e8) return false;
    double mib = 0.;
    c.rate.assign(size_t(l)*e, 0);
    uint64_t samples = 0;
    for (int j = 0; j < l; ++j) {
        uint64_t n = 0;
        for (int k = 0; k < e; ++k) {
            uint64_t hits = 0;
            if (!(f >> hits) || hits > 1000000000) return false;
            c.rate[size_t(j)*e+k] = double(hits);
            n += hits;
        }
        if (!n || n % 8 || (samples && n != samples)) return false;
        samples = n;
        for (int k = 0; k < e; ++k) {
            const size_t i = size_t(j)*e+k;
            c.rate[i] /= double(n/8);
            if (c.rate[i] > 1) return false;
            if (!ranked.gpu[i]) mib += c.rate[i]*double(in.blob[j])/(1<<20);
        }
    }
    if (!(f >> std::ws).eof() || !(mib > 0)) return false;
    c.miss_us_mib.assign(l, std::max(0., partial-slow)/mib);
    c.fast_us.assign(l, std::max(0., slow-fast)/l);
    return true;
}

inline bool configure_hybrid(const RankedInput& in, const std::string& model, bool native,
                             RankedPlan& plan, bool& active, std::string& err) {
    const char* requested = std::getenv("QE_EXPERT_PLACEMENT");
    const std::string mode = requested && *requested ? requested : "auto";
    if (mode != "auto" && mode != "ranked" && mode != "hybrid" && mode != "hot" && mode != "whole") {
        err = "QE_EXPERT_PLACEMENT expects auto, ranked, hot, whole or hybrid";
        return false;
    }
    active = false;
    const bool fixed = mode == "ranked" || size_t(plan.n_gpu) == plan.gpu.size() ||
        switch_enabled("QE_SKIP_LOGICAL") || switch_enabled("QE_TRELLIS_LRU") ||
        switch_enabled("QE_RAM_ADAPT") || switch_enabled("QE_VAR_CONTEXT") ||
        switch_enabled("QE_LOOKAHEAD") || switch_enabled("STRATA_ROUTE_TAIL_SKIP") ||
        (mode == "auto" && !neutral_order(in));
    if (!fixed) {
        CostProfile c;
        const char* file = std::getenv("QE_HYBRID_PROFILE");
        if (file && *file) {
            if (!native || !read_calibration(file, model, in, plan, c)) {
                err = "hybrid: mismatched or malformed native calibration";
                return false;
            }
        } else {
            // No representative routes. Neutral prior per expert; break equal-benefit ties by
            // completing layers. Never claim these are measured times or fabricate a hotness order.
            c.rate.assign(plan.gpu.size(), 8./in.n_expert);
            c.miss_us_mib.assign(in.n_layers, 1.);
            c.fast_us.assign(in.n_layers, 0.);
        }
        const auto which = mode == "whole" ? Policy::Whole : mode == "hot" ? Policy::Hot : Policy::Hybrid;
        active = plan_partial(in, c, which, plan, err);
        if (!err.empty()) return false;
    }
    if (switch_enabled("QE_HYBRID_REPORT")) {
        const auto s = inventory(in, plan.gpu);
        std::fprintf(stderr, "hybrid_v1 mode=%s active=%d bytes=%llu layers=%d slots=%lld chunks=%llu\n",
            mode.c_str(), int(active), (unsigned long long)s.bytes, s.layers,
            (long long)plan.n_gpu, (unsigned long long)s.chunks);
    }
    return true;
}
} // namespace qe::placement
