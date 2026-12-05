#include "experts/traffic_profile.hpp"

#include <cmath>
#include <cstring>
#include <fstream>

namespace qe {

bool read_strp_ranking(const std::string& path, int32_t& n_layers, int32_t& n_expert,
                       std::vector<RankedPair>& ranked, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "cannot open " + path;
        return false;
    }
    char magic[4];
    uint32_t hdr[5];
    if (!f.read(magic, 4) || std::memcmp(magic, "STRP", 4) != 0) {
        err = path + ": not an STRP profile";
        return false;
    }
    if (!f.read(reinterpret_cast<char*>(hdr), sizeof hdr)) {
        err = path + ": short header";
        return false;
    }
    const uint32_t version = hdr[0], layers = hdr[1], experts = hdr[2], n_ranked = hdr[4];
    if (version != 1 || layers == 0 || experts == 0 || layers > 4096 || experts > 65535 ||
        n_ranked > static_cast<uint64_t>(layers) * experts) {
        err = path + ": unsupported or inconsistent header";
        return false;
    }
    ranked.clear();
    ranked.reserve(n_ranked);
    std::vector<uint8_t> seen(static_cast<size_t>(layers) * experts, 0);
    for (uint32_t i = 0; i < n_ranked; ++i) {
        uint16_t pair[2];
        if (!f.read(reinterpret_cast<char*>(pair), sizeof pair)) {
            err = path + ": short pair table";
            return false;
        }
        if (pair[0] >= layers || pair[1] >= experts) {
            err = path + ": pair out of range";
            return false;
        }
        auto& s = seen[static_cast<size_t>(pair[0]) * experts + pair[1]];
        if (s) {
            err = path + ": duplicate pair";
            return false;
        }
        s = 1;
        ranked.push_back({pair[0], pair[1]});
    }
    n_layers = static_cast<int32_t>(layers);
    n_expert = static_cast<int32_t>(experts);
    return true;
}

TrafficProfile prior_from_ranking(int32_t n_layers, int32_t n_expert, const std::vector<RankedPair>& ranked,
                                  int32_t top_k, double alpha) {
    TrafficProfile p;
    p.n_layers = n_layers;
    p.n_expert = n_expert;
    p.rate.assign(static_cast<size_t>(n_layers) * n_expert, 0.0);
    p.measured = false;
    p.source = "prior from ranking (alpha=" + std::to_string(alpha) + ")";
    std::vector<int32_t> next_rank(n_layers, 0);
    std::vector<uint8_t> placed(p.rate.size(), 0);
    for (const auto& r : ranked) {
        const size_t i = static_cast<size_t>(r.layer) * n_expert + r.expert;
        p.rate[i] = std::pow(static_cast<double>(++next_rank[r.layer]), -alpha);
        placed[i] = 1;
    }
    for (int32_t l = 0; l < n_layers; ++l) {  // unranked experts follow the ranked ones in index order
        for (int32_t e = 0; e < n_expert; ++e) {
            const size_t i = static_cast<size_t>(l) * n_expert + e;
            if (!placed[i]) p.rate[i] = std::pow(static_cast<double>(++next_rank[l]), -alpha);
        }
        double sum = 0;
        for (int32_t e = 0; e < n_expert; ++e) sum += p.rate[static_cast<size_t>(l) * n_expert + e];
        for (int32_t e = 0; e < n_expert; ++e) p.rate[static_cast<size_t>(l) * n_expert + e] *= top_k / sum;
    }
    return p;
}

TrafficProfile profile_from_counts(int32_t n_layers, int32_t n_expert, const std::vector<uint64_t>& counts,
                                   uint64_t tokens) {
    TrafficProfile p;
    p.n_layers = n_layers;
    p.n_expert = n_expert;
    p.rate.assign(static_cast<size_t>(n_layers) * n_expert, 0.0);
    p.measured = true;
    p.source = "counts over " + std::to_string(tokens) + " tokens";
    if (tokens == 0 || counts.size() != p.rate.size()) return p;
    for (size_t i = 0; i < counts.size(); ++i) p.rate[i] = static_cast<double>(counts[i]) / static_cast<double>(tokens);
    return p;
}

}  // namespace qe
