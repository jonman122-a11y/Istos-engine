#include "model/depth_policy.hpp"
#include "model/replay_settings.hpp"
#include "qe_test.hpp"
#include <cstring>

using P = qe::model::PromptDepthPolicy;
TEST(depth_fit_respects_rank_alignment_and_explicit_masks) {
    const std::vector<int32_t> ranks{3,0,1,2};
    const std::vector<size_t> widths{512,257,512,257};
    std::vector<uint8_t> all{1,1,1,1};
    CHECK(P::fit_experts(all,ranks,widths,1024,2048) == 4);
    CHECK(P::fit_experts(all,ranks,widths,1024,1024) == 2);
    CHECK(all == std::vector<uint8_t>({0,1,1,0}));
    CHECK(P::fit_experts(all,ranks,widths,1024,2048) == 2);
    CHECK(P::fit_experts(all,ranks,widths,1024,1023) == 0);
    CHECK(P::fit_experts(all,{},widths,1024,1024) == P::impossible);
}
TEST(depth_exact_suffix_and_reserve) {
    const std::vector<size_t> chunks{512, 512, 768};
    CHECK(P::required_loan(900, 1000, 100, 0, chunks) == 0);
    CHECK(P::required_loan(901, 1000, 100, 767, chunks) == P::impossible);
    CHECK(P::required_loan(901, 1000, 100, 768, chunks) == 768);
    CHECK(P::required_loan(1669, 1000, 100, 1280, chunks) == 1280);
    CHECK(P::required_loan(2181, 1000, 100, 4096, chunks) == P::impossible);
    CHECK(P::required_loan(P::impossible, 200, 1, 100, chunks) == P::impossible);
    CHECK(!P::may_lend(1024, 512, chunks));
    CHECK(!P::may_lend(9000, 0, {512}));
    CHECK(P::may_lend(1280, 512, chunks));
}
TEST(depth_learns_only_completed_matching_reads) {
    P p;
    const std::vector<P::Option> order{{3072, 512}, {2048, 0}, {1536, 0}};
    auto pick = [&](double ms, int rows = 3000) {
        const int c = p.select(0,3000,order,false);
        p.trial.rows = 3000;
        p.trial.done = rows;
        p.trial.bucket = P::bucket(0,3000);
        p.trial.chunk = c;
        p.trial.loan = c == 3072 ? 512 : 0;
        p.observe(ms);
        return c;
    };
    CHECK(p.select(0,3000,{},false) == 0);
    CHECK(pick(10,1) == 3072);
    CHECK(pick(110) == 3072);
    CHECK(pick(80) == 2048);
    CHECK(pick(120) == 3072);
    CHECK(pick(70) == 2048);
    CHECK(p.select(0,3000,order,false) == 2048);
    CHECK(p.select(0,3000,order,true) == 3072);
    CHECK(p.select(16000,3000,order,false) == 3072);
    CHECK(p.select(0,3000,{{3072,0},{2048,0}},false) == 3072);
    CHECK(p.select(0,12000,{{8192,512},{6144,0}},false) == 6144);
}
TEST(depth_no_split_without_a_loan) {
    P p;
    const std::vector<P::Option> free{{6144, 0}, {4096, 0}, {3072, 0}}, tight{{6144, 512}, {4096, 0}, {3072, 0}};
    auto read = [&](const std::vector<P::Option>& order) {
        const int c = p.select(0, 5120, order, false);
        p.trial = {5120, 5120, P::bucket(0, 5120), c, c == 6144 ? order.front().loan : 0, {}};
        p.observe(c == 6144 ? 100 : 50);   // even when the split looked faster
        return c;
    };
    for (int i = 0; i < 6; ++i) CHECK(read(free) == 6144);
    CHECK(read(tight) == 6144);   // with a loan at stake both are tried, as before
    CHECK(read(tight) == 4096);
}
TEST(depth_selector_counts_tail_and_identity) {
    CHECK(P::all_selected(2051,2051));
    CHECK(!P::all_selected(2052,2051));
    CHECK(P::blocks(2051,4) == 513);
    CHECK(P::blocks(2052,4) == 514);
    for (int n : {1,255,256,2047,2048,2050,2051,2052,32768,73728,524288}) {
        CHECK(P::bucket(0,n) >= 0 && P::bucket(0,n) < 24);
        for (int i = 0; i < n; i += 256) {
            const int end = std::min(n,i+256);
            CHECK(P::blocks(end,4) <= n/4+2);
            for (int j=i; j<end; ++j) CHECK(P::blocks(end,4) > (j+1)/4);
        }
    }
}
TEST(depth_controls_default_off) {
    using qe::model::ReplaySettings;
    auto a = ReplaySettings::from([](const char*) -> const char* {return nullptr;},false);
    CHECK(!a.depth_auto && !a.prompt_fixed);
    auto b = ReplaySettings::from([](const char* key) -> const char* {
        if (std::strcmp(key,"QE_DEPTH_AUTO") == 0) return "1";
        if (std::strcmp(key,"QE_PROMPT_CHUNK") == 0) return "1024";
        return nullptr;
    },false);
    CHECK(b.depth_auto && b.prompt_fixed);
}
