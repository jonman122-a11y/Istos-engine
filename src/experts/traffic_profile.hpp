// Expert traffic profiles: how often each (layer, expert) is routed. Placement's main input.
//
// Reads Strata's STRP v1 file ("STRP", then uint32 version, n_layers, n_expert, slots, n_ranked, then n_ranked
// (uint16 layer, uint16 expert) pairs most frequent first, then an n_layers x n_expert int32 table). In the files
// written by Strata's engine and in our installed profile that table holds each pair's RANK (-1: unranked), not a
// frequency, so a v1 profile gives an ordering only. Our engine records real routing counts and keeps them as
// frequencies (in its own profile format, added with the placement work); until then a v1 ranking is turned into
// a prior with an explicit, documented decay so the planner's input is never mistaken for a measurement.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace qe {

struct TrafficProfile {
    int32_t n_layers = 0;
    int32_t n_expert = 0;
    // Expected routings per token for each (layer, expert), row-major [layer][expert]. Each layer sums to top_k
    // when the profile is complete.
    std::vector<double> rate;
    bool measured = false;  // true: from counts; false: a prior derived from a ranking
    std::string source;

    double at(int32_t layer, int32_t expert) const { return rate[static_cast<size_t>(layer) * n_expert + expert]; }
};

struct RankedPair {
    int32_t layer;
    int32_t expert;
};

// Parses an STRP v1 file. Returns false with `err` set on any malformed or inconsistent content.
bool read_strp_ranking(const std::string& path, int32_t& n_layers, int32_t& n_expert,
                       std::vector<RankedPair>& ranked, std::string& err);

// Turns a global ranking into a per-layer prior: within each layer, the expert ranked r-th gets weight
// (r + 1)^-alpha, normalised so every layer sums to top_k. alpha is a stated assumption (default 1.0), to be
// replaced by measured counts; measured = false.
TrafficProfile prior_from_ranking(int32_t n_layers, int32_t n_expert, const std::vector<RankedPair>& ranked,
                                  int32_t top_k, double alpha = 1.0);

// Builds a measured profile from routing counts [layer][expert] over `tokens` decoded tokens.
TrafficProfile profile_from_counts(int32_t n_layers, int32_t n_expert, const std::vector<uint64_t>& counts,
                                   uint64_t tokens);

}  // namespace qe
