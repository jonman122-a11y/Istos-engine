// The shared working-set trim's decision (src/engine/ws_trim.*): below the level, not more often than the gap;
// the periodic trigger; both off.
#include "engine/ws_trim.hpp"
#include "qe_test.hpp"

TEST(ws_trim_below_the_level_respects_the_gap) {
    qe::ws_trim::Config c;   // 6 GiB, no periodic, 1 s gap
    CHECK(qe::ws_trim::due(c, 5.9, 1e9));
    CHECK(!qe::ws_trim::due(c, 6.1, 1e9));
    CHECK(!qe::ws_trim::due(c, 2.0, 0.5));
    c.min_gap_sec = 5.0;
    CHECK(!qe::ws_trim::due(c, 2.0, 4.0));
    CHECK(qe::ws_trim::due(c, 2.0, 5.0));
}

TEST(ws_trim_regulator_releases_only_the_shortfall) {
    qe::ws_trim::Config c;   // level 6, hysteresis 0.25
    CHECK(qe::ws_trim::release_goal_gib(c, 6.0) == 0.0);
    CHECK(qe::ws_trim::release_goal_gib(c, 9.0) == 0.0);
    CHECK(qe::ws_trim::release_goal_gib(c, 5.5) == 0.75);   // 0.5 short + 0.25
    CHECK(qe::ws_trim::release_goal_gib(c, 0.0) == 6.25);
    c.below_gib = 0.0;
    CHECK(qe::ws_trim::release_goal_gib(c, 0.1) == 0.0);    // off
}

TEST(ws_trim_periodic_and_off) {
    qe::ws_trim::Config c;
    c.below_gib = 0.0;
    CHECK(!qe::ws_trim::due(c, 0.1, 1e9));   // off: never, however low
    c.every_sec = 30.0;
    CHECK(!qe::ws_trim::due(c, 40.0, 29.0));
    CHECK(qe::ws_trim::due(c, 40.0, 30.0));
}

TEST(ws_trim_near_exhaustion_even_without_a_full_recovery) {
    qe::ws_trim::Config c;
    c.below_gib = 5.0;
    qe::ws_trim::Reserve r(c, 16.0);
    constexpr double half = 500.0 / 1024.0;
    r.observe(half, 0);
    r.observe(5.25, 1);
    CHECK(r.target_gib() == 5.0);
    r.observe(half, 2);
    CHECK(r.target_gib() == 6.0);
    for (int i = 3; i <= 12; ++i) r.observe(i % 2 ? 5.25 : half, i);
    CHECK(r.target_gib() == 7.0);
}

TEST(ws_trim_repeated_dips_raise_reserve_with_cooldown_and_cap) {
    qe::ws_trim::Config c;
    c.below_gib = 5.0;
    qe::ws_trim::Reserve r(c, 32.0);
    CHECK(r.target_gib() == 5.0);
    r.observe(5.49, 0.0);   // Just outside 500 MiB
    r.observe(7.0, 1.0);
    r.observe(5.4, 2.0);
    r.observe(5.4, 3.0);
    CHECK(r.target_gib() == 5.0);  // The same continuous episode
    r.observe(6.0, 4.0);
    r.observe(5.4, 5.0);
    CHECK(r.target_gib() == 6.0);
    r.observe(6.0, 6.0);
    r.observe(5.4, 7.0);
    r.observe(6.0, 8.0);
    r.observe(5.4, 9.0);
    CHECK(r.target_gib() == 6.0);  // Cooldown
    for (int t = 10; t < 34; ++t) r.observe(4.9, t);
    CHECK(r.target_gib() == 7.0);  // Sustained pressure, cap reached
}

TEST(ws_trim_reserve_requires_continuous_samples_and_recovers_gradually) {
    qe::ws_trim::Config c;
    c.below_gib = 5.0;
    qe::ws_trim::Reserve r(c, 32.0);
    r.observe(4.0, 0.0);
    r.observe(4.0, 60.0);  // Do not count the unsampled gap as pressure
    CHECK(r.target_gib() == 5.0);
    for (int t = 61; t <= 72; ++t) r.observe(4.0, t);
    CHECK(r.target_gib() == 7.0);
    for (int t = 73; t < 133; ++t) r.observe(8.0, t);
    CHECK(r.target_gib() == 7.0);
    r.observe(7.9, 133.0);  // Interrupt healthy interval
    for (int t = 134; t <= 194; ++t) r.observe(8.0, t);
    CHECK(r.target_gib() == 6.0);
    for (int t = 195; t < 254; ++t) r.observe(7.0, t);
    CHECK(r.target_gib() == 6.0);
    r.observe(7.0, 254.0);
    CHECK(r.target_gib() == 5.0);
}

TEST(ws_trim_reserve_small_host_and_explicit_modes) {
    qe::ws_trim::Config c;
    c.below_gib = 5.0;
    qe::ws_trim::Reserve smaller(c, 11.0);
    qe::ws_trim::Reserve small(c, 8.0);
    for (int t = 0; t < 30; ++t) {
        smaller.observe(1.0, t);
        small.observe(1.0, t);
    }
    CHECK(smaller.base_gib() == 5.0);
    CHECK(smaller.target_gib() == 5.5);
    CHECK(small.base_gib() == 4.0);
    CHECK(small.target_gib() == 4.0);

    c.adaptive = false;
    CHECK(qe::ws_trim::Reserve(c, 8.0).target_gib() == 5.0);
    c.adaptive = true;
    c.full = true;
    CHECK(qe::ws_trim::Reserve(c, 8.0).target_gib() == 5.0);
    c.full = false;
    c.every_sec = 30.0;
    CHECK(qe::ws_trim::Reserve(c, 8.0).target_gib() == 5.0);
    c.every_sec = 0.0;
    c.below_gib = 0.0;
    CHECK(qe::ws_trim::Reserve(c, 32.0).target_gib() == 0.0);
}
