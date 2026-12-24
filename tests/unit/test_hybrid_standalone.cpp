// CPU-only boundary tests for the load policy, without any model, device, or runtime.
#include "engine/hybrid_policy.hpp"
#include <stdexcept>
#include <iostream>

using namespace qe::placement;
static void need(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

static RankedInput example() {
    RankedInput in;
    in.n_layers = 3;
    in.n_expert = 4;
    in.blob.assign(3, 256);
    in.slot_unit = 256;
    in.ram_budget_gib = 768./1073741824.;
    in.cache_slots = 6;
    for (int e = 0; e < 4; ++e)
        for (int l = 0; l < 3; ++l) in.ranked.push_back({l,e});
    return in;
}
// The optional command-line fixture supplies a tiny synthetic model and a profile via
// the standard environment. No actual model data or device is needed.
static int fixture(const char* model, const std::string& variant) {
    RankedInput in;
    in.n_layers = 40;
    in.n_expert = 256;
    in.slot_unit = 1024*1024;
    in.blob.assign(40, in.slot_unit);
    in.cache_slots = variant == "full" ? 10240 : 3200;
    in.ram_budget_gib = 1.;
    for (int e = 0; e < 256; ++e)
        for (int l = 0; l < 40; ++l) in.ranked.push_back({l,e});
    if (variant == "custom") std::swap(in.ranked[0], in.ranked[1]);
    auto plan = ranked_residency(in, {true,true,true});
    auto baseline = plan;
    bool active = false;
    std::string err;
    const bool ok = configure_hybrid(in, model, variant != "mixed", plan, active, err);
    if (!ok) {
        need(!err.empty() && !active && plan.gpu == baseline.gpu, "dirty failure");
        std::cout << "rejected\n";
        return 0;
    }
    const auto s = inventory(in,plan.gpu);
    need(s.bytes == uint64_t(in.cache_slots)*in.slot_unit, "unequal active bytes");
    need(s.chunks == inventory(in,baseline.gpu).chunks, "unequal carved chunks");
    need(!active || plan.n_ram == 1024, "host budget");
    need(active || plan.gpu == baseline.gpu, "dirty bypass");
    need(plan.logical_gpu == baseline.logical_gpu && plan.rank == baseline.rank, "override drift");
    int hot = 0;
    for (int l=0;l<40;++l)
        for (int e=248;e<256;++e) hot += plan.gpu[l*256+e];
    std::cout << (active ? "partial" : "bypass") << " " << s.layers << " " << hot << "\n";
    return 0;
}
int main(int argc, char** argv) try {
    if (argc == 3) return fixture(argv[1], argv[2]);
    need(argc == 1, "arguments");
    auto in = example();
    const auto ranked = ranked_residency(in, {true,true,true});
    need(neutral_order(in) && inventory(in, ranked.gpu).layers == 0, "neutral control");
    auto c = CostProfile{{.49,.48,.02,.01, .49,.48,.02,.01, .49,.48,.02,.01},
                         {4096,4096,4096}, {0,0,0}, {}};
    auto apply = [&](Policy p) {
        auto plan = ranked;
        std::string err;
        need(plan_partial(in, c, p, plan, err) && err.empty(), "no placement");
        auto info = inventory(in, plan.gpu);
        need(info.bytes <= uint64_t(in.cache_slots)*in.slot_unit, "capacity");
        need(plan.logical_gpu == ranked.logical_gpu && plan.rank == ranked.rank, "logical change");
        need(plan.n_ram <= 3, "RAM overflow");
        for (size_t i=0; i<plan.gpu.size(); ++i) need(!plan.gpu[i] || !plan.ram[i], "tier overlap");
        return plan;
    };
    const auto hot = apply(Policy::Hot);
    need(hot.gpu == ranked.gpu && apply(Policy::Hybrid).gpu == hot.gpu, "displace valuable hits");
    c.fast_us[1] = 2;
    const auto picked = apply(Policy::Hybrid);
    need(inventory(in, picked.gpu).layers == 1 && picked.gpu[7] && picked.n_gpu == 6, "completion benefit");
    need(inventory(in, apply(Policy::Whole).gpu).layers == 1, "whole control");
    c.pinned = {0,0,1};
    need(apply(Policy::Whole).gpu[11] && apply(Policy::Hot).gpu[11], "pin lost");
    c.pinned.clear();
    in.own = {{257,256,256,256},{256,256,256,256},{}};
    need(slot_bytes(in,0) == 512 && slot_bytes(in,1) == 256, "slot rounding");
    apply(Policy::Hybrid);
    for (int k=0; k<13; ++k) {
        in.cache_slots = k;
        auto b = ranked_residency(in, {});
        auto before = b;
        std::string err;
        const bool active = plan_partial(in,c,Policy::Hybrid,b,err);
        need(err.empty() && inventory(in,b.gpu).bytes <= size_t(k)*256, "small capacity");
        if (k==13-1) need(active, "rounded capacity");
        need(inventory(in,b.gpu).chunks <= inventory(in,before.gpu).chunks, "physical ceiling");
    }
    in.cache_slots = 13;
    auto full = ranked_residency(in, {});
    std::string err;
    const auto original = full.gpu;
    need(!plan_partial(in,{},Policy::Hybrid,full,err) && err.empty() && full.gpu == original, "full bypass");
    auto bad = ranked;
    c.rate[0] = std::numeric_limits<double>::quiet_NaN();
    need(!plan_partial(in,c,Policy::Hybrid,bad,err) && !err.empty() && bad.gpu == ranked.gpu, "invalid cost");
    in.cache_slots = std::numeric_limits<int64_t>::max();
    uint64_t bytes = 0;
    need(!fits_capacity(in,bytes), "overflow");
    in = example();
    std::swap(in.ranked[0], in.ranked[1]);
    need(!neutral_order(in), "custom profile");
    auto uneven = example();
    uneven.blob = {300ull<<20, 200ull<<20, 300ull<<20};
    std::vector<uint8_t> mask(12);
    mask[0]=mask[1]=mask[4]=mask[8]=1;
    need(inventory(uneven,mask).chunks == 3, "allocator fragmentation");
    std::cout << "hybrid CPU tests passed\n";
    return 0;
} catch (const std::exception& e) { std::cerr << e.what() << "\n"; return 1; }
