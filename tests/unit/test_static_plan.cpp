#include "placement/static_plan.hpp"
#include "qe_test.hpp"

using namespace qe;

namespace {
TrafficProfile toy() {
    // 1 layer, 4 experts: rates 0.5, 0.3, 0.15, 0.05 per token.
    return profile_from_counts(1, 4, {50, 30, 15, 5}, 100);
}
}  // namespace

TEST(plan_fills_vram_then_ram_by_density) {
    auto plan = plan_static(toy(), {100}, TierBudget{100, 200});
    CHECK(plan.tier[0] == Tier::Vram);
    CHECK(plan.tier[1] == Tier::Ram && plan.tier[2] == Tier::Ram);
    CHECK(plan.tier[3] == Tier::File);
    CHECK_NEAR(plan.vram_hit, 0.5, 1e-12);
    CHECK_NEAR(plan.ram_hit, 0.45, 1e-12);
    CHECK_NEAR(plan.file_hit, 0.05, 1e-12);
    CHECK_NEAR(plan.pcie_bytes_per_token, (0.3 + 0.15 + 0.05) * 100, 1e-9);
    CHECK_NEAR(plan.file_bytes_per_token, 0.05 * 100, 1e-9);
    CHECK(plan.vram_used == 100 && plan.ram_used == 200);
}

TEST(plan_transfer_time_and_degenerate_inputs) {
    auto plan = plan_static(toy(), {100}, TierBudget{400, 0});
    CHECK_NEAR(plan.vram_hit, 1.0, 1e-12);
    CHECK_NEAR(plan.transfer_seconds_per_token(Bandwidth{1e9, 1e9}), 0.0, 1e-15);
    auto bad = plan_static(toy(), {}, TierBudget{400, 0});  // wrong expert_bytes size: everything stays File
    CHECK(bad.tier[0] == Tier::File && bad.vram_used == 0);
}

TEST(plan_prefers_cheaper_bytes_at_equal_rate) {
    // 2 layers, 1 expert each, equal rate; layer 1's expert is half the size: it goes to VRAM first.
    auto p = profile_from_counts(2, 1, {10, 10}, 10);
    auto plan = plan_static(p, {200, 100}, TierBudget{150, 0});
    CHECK(plan.tier[1] == Tier::Vram && plan.tier[0] == Tier::File);
}
