// The same host dispatch and window accounting used with CUDA, here with simulated operations.
#include "model/replay_graph.hpp"
#include "model/replay_settings.hpp"
#include "model/prompt_memory.hpp"
#include "qe_test.hpp"

namespace {
struct Slot {
    const int* exec = nullptr;
    int key = 0, seen = 0;
    bool failed = false;
};

struct Window {
    qe::model::GraphCounts counts;
    Slot slot;
    int bodies = 0;
    int64_t fast = 5, gpu = 7;
    bool graphs = true, fold = false;
    std::string err;
    bool begin_ok = true, record_ok = true, instantiate_ok = true, launch_ok = true, plain_ok = true;

    bool run(int layers = 40, int width = 3) {
        bool recording = false;
        return qe::model::resident_window(graphs, fold, fast, gpu, layers, width * 8, err, [&](auto enqueue) {
            return counts.run(slot, 0, enqueue, [&] {
                if (!begin_ok) return false;
                recording = true;
                const bool queued = enqueue();
                recording = false;
                if (queued && instantiate_ok) slot.exec = &bodies;
                return queued && instantiate_ok;
            }, [&] { return launch_ok; });
        }, [&] {
            CHECK(!graphs && !fold);
            ++bodies;
            fold = true;
            fast += layers;
            gpu += layers * width * 8;
            if (recording && !record_ok) { err = "record"; return false; }
            if (!recording && !plain_ok) { err = "plain"; return false; }
            return true;
        });
    }
};
}  // namespace

TEST(replay_window_counts_once_on_warmup_capture_and_replay) {
    for (int layers : {39, 40}) {
        for (int width = 2; width <= 8; ++width) {
            Window w;
            for (int n = 1; n <= 5; ++n) {
                w.fold = false;
                CHECK(w.run(layers, width));
                CHECK(w.graphs && w.fold && w.err.empty());
                CHECK(w.fast == 5 + n * layers);
                CHECK(w.gpu == 7 + n * layers * width * 8);
            }
            CHECK(w.bodies == 3 && w.counts.warmup == 2 && w.counts.captures == 1);
            CHECK(w.counts.launches == 3 && w.counts.failed == 0 && w.counts.plain == 0);
            w.counts = {};
            CHECK(w.run(layers, width));
            CHECK(w.bodies == 3 && w.counts.launches == 1 && w.counts.captures == 0);
        }
    }
}

// QE_WIN_FRONT: layer 0 in one graph, then layers 1..39 in another. Together they count as the one-graph window does.
TEST(replay_window_in_two_graphs_counts_each_layer_once) {
    Window front, rest;
    for (int n = 1; n <= 5; ++n) {
        front.fold = false;
        CHECK(front.run(1));
        CHECK(front.fold);
        rest.fast = front.fast;
        rest.gpu = front.gpu;
        rest.fold = false;   // the PLE's host half, between the two launches
        CHECK(rest.run(39));
        CHECK(rest.fold && rest.graphs && rest.fast == 5 + n * 40 && rest.gpu == 7 + n * 40 * 24);
        front.fast = rest.fast;
        front.gpu = rest.gpu;
    }
    CHECK(front.bodies == 3 && rest.bodies == 3 && front.counts.launches == 3 && rest.counts.launches == 3);
}

TEST(replay_window_fallback_retries_all_layers_once_and_clears_record_error) {
    for (int stage = 0; stage < 3; ++stage) {
        Window w;
        w.slot.seen = 2;
        w.begin_ok = stage != 0;
        w.record_ok = stage != 1;
        w.instantiate_ok = stage != 2;
        CHECK(w.run(39));
        CHECK(w.fast == 44 && w.gpu == 7 + 39 * 24 && w.graphs && w.fold && w.err.empty());
        CHECK(w.counts.launches == 0 && w.counts.failed == 1 && w.counts.plain == 1);
        CHECK(w.bodies == (stage == 0 ? 1 : 2));
        w.fold = false;
        CHECK(w.run(39));
        CHECK(w.counts.failed == 1 && w.counts.plain == 2 && w.fast == 83);
    }
}

TEST(replay_window_preserves_plain_error_and_never_retries_a_failed_launch) {
    Window w;
    w.slot.seen = 2;
    w.record_ok = w.plain_ok = false;
    CHECK(!w.run());
    CHECK(w.graphs && w.err == "plain" && w.fast == 5 && w.gpu == 7);
    Window other;
    other.slot.seen = 2;
    other.launch_ok = false;
    CHECK(!other.run());
    CHECK(other.graphs && other.bodies == 1 && other.fast == 5 && other.gpu == 7);
    CHECK(other.counts.launch_failed == 1 && other.counts.launches == 0 && other.counts.plain == 0);
}

TEST(replay_fast_off_disallows_both_outer_graphs) {
    qe::model::ReplaySettings s;
    CHECK(s.window_graphs_allowed());
    s.win_fast = false;
    CHECK(!s.window_graphs_allowed());
    s.win_fast = true;
    s.win_whole = false;
    CHECK(!s.window_graphs_allowed());
}

TEST(replay_older_loan_cannot_expose_live_bytes_as_free) {
    using qe::model::CacheLoans;
    const size_t active = CacheLoans::saved_used(512, 512, 448);
    CHECK(active == 448);
    // Lending the active chunk cleared the cursor. If its return fails, the
    // restored older chunk must have no usable suffix, even at equal size.
    CHECK(CacheLoans::saved_used(512, 0, 0) == 512);
    CHECK(CacheLoans::saved_used(768, 0, 0) == 768);
    CHECK(CacheLoans::saved_used(512, 512, 0) == 0);
}
