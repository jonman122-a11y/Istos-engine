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
