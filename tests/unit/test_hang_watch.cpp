// The hang watchdog's decision (src/engine/hang_watch.*): stalled only when the engine thread's CPU time and the
// process's I/O both stay put, outside the request wait, for the whole limit.
#include "engine/hang_watch.hpp"
#include "qe_test.hpp"

using qe::hang::Sample;
using qe::hang::Stall;

namespace {
Sample at(uint64_t cpu, uint64_t io, bool idle = false) {
    Sample s;
    s.thread_cpu_100ns = cpu;
    s.io_bytes = io;
    s.idle = idle;
    return s;
}
}  // namespace

TEST(hang_watch_fires_after_the_limit_with_no_cpu_and_no_io) {
    Stall st(300.0);
    CHECK(!st.update(at(10, 100), 0.0));
    CHECK(!st.update(at(10, 100), 299.0));
    CHECK(st.update(at(10, 100), 300.0));
    CHECK_NEAR(st.stalled_for(300.0), 300.0, 1e-9);
}

TEST(hang_watch_any_cpu_or_io_movement_restarts_the_clock) {
    Stall st(300.0);
    st.update(at(10, 100), 0.0);
    CHECK(!st.update(at(11, 100), 250.0));   // the engine thread ran
    CHECK(!st.update(at(11, 100), 500.0));
    CHECK(!st.update(at(11, 101), 549.0));   // a file read
    CHECK(!st.update(at(11, 101), 848.0));
    CHECK(st.update(at(11, 101), 849.0));
}

TEST(hang_watch_waiting_for_a_request_never_counts) {
    Stall st(300.0);
    st.update(at(10, 100), 0.0);
    CHECK(!st.update(at(10, 100, true), 200.0));
    CHECK(!st.update(at(10, 100, true), 5000.0));   // idle for hours: fine
    CHECK(!st.update(at(10, 100), 5001.0));          // the request starts: its clock starts here
    CHECK(!st.update(at(10, 100), 5300.0));
    CHECK(st.update(at(10, 100), 5301.0));
}

TEST(hang_watch_output_alone_restarts_the_clock) {
    Stall st(30.0);
    Sample s = at(0, 0);
    CHECK(!st.update(s, 0));
    ++s.outputs;
    CHECK(!st.update(s, 29));
    CHECK(!st.update(s, 58));
    CHECK(st.update(s, 59));
}

TEST(hang_watch_limit_zero_never_fires) {
    Stall st(0.0);
    st.update(at(1, 1), 0.0);
    CHECK(!st.update(at(1, 1), 1e6));
}
