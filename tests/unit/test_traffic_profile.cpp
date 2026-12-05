#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>

#include "experts/traffic_profile.hpp"
#include "qe_test.hpp"

using namespace qe;

namespace {

std::string write_strp(const std::vector<std::pair<int, int>>& pairs, uint32_t layers, uint32_t experts,
                       uint32_t version = 1) {
    auto path = (std::filesystem::temp_directory_path() / ("qe_strp_" + std::to_string(pairs.size()) + "_" +
                                                           std::to_string(version) + ".bin")).string();
    std::ofstream f(path, std::ios::binary);
    f.write("STRP", 4);
    uint32_t hdr[5] = {version, layers, experts, static_cast<uint32_t>(pairs.size()), static_cast<uint32_t>(pairs.size())};
    f.write(reinterpret_cast<char*>(hdr), sizeof hdr);
    for (auto [l, e] : pairs) {
        uint16_t p[2] = {static_cast<uint16_t>(l), static_cast<uint16_t>(e)};
        f.write(reinterpret_cast<char*>(p), sizeof p);
    }
    std::vector<int32_t> table(static_cast<size_t>(layers) * experts, -1);
    f.write(reinterpret_cast<char*>(table.data()), static_cast<std::streamsize>(table.size() * 4));
    return path;
}

}  // namespace

TEST(strp_reads_ranking_and_builds_normalised_prior) {
    auto path = write_strp({{0, 2}, {1, 0}, {0, 0}}, 2, 3);
    int32_t L = 0, E = 0;
    std::vector<RankedPair> ranked;
    std::string err;
    CHECK(read_strp_ranking(path, L, E, ranked, err));
    CHECK(L == 2 && E == 3 && ranked.size() == 3);
    auto p = prior_from_ranking(L, E, ranked, 2);
    CHECK(!p.measured);
    for (int l = 0; l < L; ++l) CHECK_NEAR(p.at(l, 0) + p.at(l, 1) + p.at(l, 2), 2.0, 1e-9);
    CHECK(p.at(0, 2) > p.at(0, 0));  // ranked first within layer 0
    CHECK(p.at(0, 0) > p.at(0, 1));  // ranked second; expert 1 is unranked and comes last
    std::filesystem::remove(path);
}

TEST(strp_refuses_bad_files) {
    int32_t L, E;
    std::vector<RankedPair> ranked;
    std::string err;
    auto dup = write_strp({{0, 1}, {0, 1}}, 1, 2);
    CHECK(!read_strp_ranking(dup, L, E, ranked, err));
    auto v2 = write_strp({{0, 1}}, 1, 2, 2);
    CHECK(!read_strp_ranking(v2, L, E, ranked, err));
    auto range = write_strp({{3, 1}}, 1, 2);
    CHECK(!read_strp_ranking(range, L, E, ranked, err));
    CHECK(!read_strp_ranking("fixtures/definitely-missing-profile.bin", L, E, ranked, err));
    std::filesystem::remove(dup);
    std::filesystem::remove(v2);
    std::filesystem::remove(range);
}

TEST(counts_profile_is_measured) {
    auto p = profile_from_counts(1, 2, {30, 10}, 20);
    CHECK(p.measured);
    CHECK_NEAR(p.at(0, 0), 1.5, 1e-12);
    CHECK_NEAR(p.at(0, 1), 0.5, 1e-12);
}
