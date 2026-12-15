#include "experts/ds41_route_bias.hpp"
#include "qe_test.hpp"

#include <cstdlib>
#include <vector>

namespace ds = qe::ds41;

namespace {
void set_env(const char* k, const char* v) {
#ifdef _WIN32
    _putenv_s(k, v);
#else
    if (*v) setenv(k, v, 1); else unsetenv(k);
#endif
}
}  // namespace

TEST(ds41_route_env_default_is_bias_028_and_zero_is_exact) {
    set_env("QE_DS41_ROUTE_BIAS", "");
    set_env("QE_DS41_ROUTE_SWAP_MARGIN", "");
    ds::RouteBias d = ds::RouteBias::from_env();
    CHECK(d.bonus == 0.28f && d.swap_margin == 0.f && d.active());
    set_env("QE_DS41_ROUTE_BIAS", "0");
    d = ds::RouteBias::from_env();
    CHECK(d.bonus == 0.f && !d.active());
    set_env("QE_DS41_ROUTE_BIAS", "0.05");
    CHECK(ds::RouteBias::from_env().bonus == 0.05f);
    set_env("QE_DS41_ROUTE_BIAS", "");
}

namespace {
// 8 experts, top 3. Gate values fall by 0.1 from expert 0; expert 7 ties expert 6.
const std::vector<float> kGate = {1.0f, 0.9f, 0.8f, 0.7f, 0.6f, 0.5f, 0.4f, 0.4f};
std::vector<int> run(const ds::RouteBias& rb, const std::vector<uint8_t>* res, ds::RouteRowResult* out = nullptr,
                     const float* corr = nullptr) {
    std::vector<int> ids(3, -1);
    const ds::RouteRowResult r = ds::route_row(kGate.data(), corr, 8, 3, rb, res ? res->data() : nullptr, ids.data());
    if (out) *out = r;
    return ids;
}
}  // namespace

TEST(ds41_route_default_is_the_exact_router) {
    const std::vector<uint8_t> res = {0, 0, 0, 1, 1, 1, 1, 1};
    ds::RouteRowResult r;
    CHECK((run({}, &res, &r) == std::vector<int>{0, 1, 2}));
    CHECK(!r.changed && !r.swapped);
    const std::vector<float> corr = {0, 0, 0, 0, 0, 0, 0.55f, 0.55f};   // 6 and 7 tie at 0.95: lower ID first
    CHECK((run({}, &res, nullptr, corr.data()) == std::vector<int>{0, 6, 7}));
}

TEST(ds41_route_bonus_lifts_resident_experts_only_within_reach) {
    const std::vector<uint8_t> res = {0, 0, 0, 1, 0, 0, 0, 0};   // expert 3 (0.1 behind the last pick) is in VRAM
    ds::RouteBias small; small.bonus = 0.05f;
    ds::RouteRowResult r;
    CHECK((run(small, &res, &r) == std::vector<int>{0, 1, 2}));
    CHECK(!r.changed);
    ds::RouteBias big; big.bonus = 0.15f;
    CHECK((run(big, &res, &r) == std::vector<int>{0, 1, 3}));   // 0.85 passes expert 2's 0.8
    CHECK(r.changed && !r.swapped);
    CHECK((run(big, nullptr, &r) == std::vector<int>{0, 1, 2}));   // no residency: exact
}

TEST(ds41_route_one_swap_replaces_only_a_missing_last_pick) {
    ds::RouteBias sw; sw.swap_margin = 0.15f;
    ds::RouteRowResult r;
    const std::vector<uint8_t> near = {0, 0, 0, 1, 1, 0, 0, 0};   // 3 trails the last pick by 0.1, 4 by 0.2
    CHECK((run(sw, &near, &r) == std::vector<int>{0, 1, 3}));
    CHECK(r.swapped && r.changed);
    const std::vector<uint8_t> far = {0, 0, 0, 0, 1, 0, 0, 0};    // 0.2 behind: beyond the margin
    CHECK((run(sw, &far, &r) == std::vector<int>{0, 1, 2}));
    CHECK(!r.swapped);
    const std::vector<uint8_t> last_in = {0, 0, 1, 1, 0, 0, 0, 0}; // the last pick is resident: nothing to gain
    CHECK((run(sw, &last_in, &r) == std::vector<int>{0, 1, 2}));
    CHECK(!r.swapped);
    const std::vector<uint8_t> none = {1, 1, 0, 0, 0, 0, 0, 0};    // no resident expert outside the picks
    CHECK((run(sw, &none, &r) == std::vector<int>{0, 1, 2}));
    CHECK(!r.swapped && !r.changed);
    const std::vector<uint8_t> ties = {0, 0, 0, 0, 0, 0, 1, 1};    // 6 and 7 tie, exactly the margin behind
    ds::RouteBias wide; wide.swap_margin = 0.4f;
    CHECK((run(wide, &ties, &r) == std::vector<int>{0, 1, 6}));   // the lower ID of the tied pair, one swap only
}

TEST(ds41_route_block_env_is_off_by_default_and_028_when_on) {
    set_env("QE_DS41_ROUTE_BLOCK", "");
    set_env("QE_DS41_ROUTE_BLOCK_BONUS", "");
    ds::RouteBias d = ds::RouteBias::from_env();
    CHECK(!d.block && d.block_bonus == 0.f);
    set_env("QE_DS41_ROUTE_BLOCK_BONUS", "0.5");
    CHECK(ds::RouteBias::from_env().block_bonus == 0.f);   // the in-block bonus needs blocks on
    set_env("QE_DS41_ROUTE_BLOCK", "1");
    CHECK(ds::RouteBias::from_env().block && ds::RouteBias::from_env().block_bonus == 0.5f);
    set_env("QE_DS41_ROUTE_BLOCK_BONUS", "");
    CHECK(ds::RouteBias::from_env().block_bonus == 0.28f);
    set_env("QE_DS41_ROUTE_BLOCK", "");
}

TEST(ds41_route_block_bonus_adds_to_experts_an_earlier_row_picked) {
    ds::RouteBias rb; rb.bonus = 0.05f; rb.block = true; rb.block_bonus = 0.15f;
    const std::vector<uint8_t> res(8, 0);
    const std::vector<uint8_t> picked = {0, 0, 0, 0, 1, 0, 0, 0};   // expert 4 (0.2 behind the last pick) chosen before
    std::vector<int> ids(3, -1);
    ds::RouteRowResult r = ds::route_row(kGate.data(), nullptr, 8, 3, rb, res.data(), ids.data(), picked.data());
    CHECK((ids == std::vector<int>{0, 1, 2}) && !r.changed);   // 0.6 + 0.15 stays below 0.8
    const std::vector<uint8_t> res4 = {0, 0, 0, 0, 1, 0, 0, 0};    // resident and picked: 0.6 + 0.05 + 0.3 = 0.95
    rb.block_bonus = 0.3f;
    r = ds::route_row(kGate.data(), nullptr, 8, 3, rb, res4.data(), ids.data(), picked.data());
    CHECK((ids == std::vector<int>{0, 4, 1}) && r.changed);
    rb.block_bonus = 0.25f;
    const std::vector<uint8_t> p3 = {0, 0, 0, 1, 0, 0, 0, 0};      // 0.7 + 0.25 = 0.95 passes 0.8 and 0.9
    r = ds::route_row(kGate.data(), nullptr, 8, 3, rb, res.data(), ids.data(), p3.data());
    CHECK((ids == std::vector<int>{0, 3, 1}) && r.changed);
    r = ds::route_row(kGate.data(), nullptr, 8, 3, rb, res.data(), ids.data(), nullptr);   // no earlier rows
    CHECK((ids == std::vector<int>{0, 1, 2}) && !r.changed);
    ds::RouteBias exact;                                             // inactive bias: the exact router, picked ignored
    r = ds::route_row(kGate.data(), nullptr, 8, 3, exact, res.data(), ids.data(), p3.data());
    CHECK((ids == std::vector<int>{0, 1, 2}));
}
