// Host policy for replay graph dispatch. Capture records work but does not execute it.
#pragma once

#include <cstdint>
#include <string>

namespace qe::model {

struct GraphCounts {
    long launches = 0, captures = 0, failed = 0, launch_failed = 0, warmup = 0, plain = 0;

    // A launch failure may follow a submission. Never retry it as plain work.
    template <class Slot, class Enqueue, class Capture, class Launch>
    bool run(Slot& slot, int key, Enqueue&& enqueue, Capture&& capture, Launch&& launch) {
        if (slot.exec == nullptr && !slot.failed) {
            if (slot.seen < 2) {
                ++slot.seen;
                ++warmup;
                return enqueue();
            }
            if (capture()) {
                ++captures;
                slot.key = key;
            } else {
                slot.failed = true;
                ++failed;
            }
        }
        if (slot.exec == nullptr || slot.key != key) {
            ++plain;
            return enqueue();
        }
        if (!launch()) {
            ++launch_failed;
            return false;
        }
        ++launches;
        return true;
    }
};

// One resident window contributes its layers exactly once whether it warms up, captures,
// replays or falls back. The layer calls in a recording attempt may update the same counters.
// Restore the input fold before retrying a failed recording, especially for layers 1..N-1.
template <class Run, class Body>
bool resident_window(bool& graphs, bool& fold, int64_t& fast, int64_t& gpu, int64_t layers, int64_t entries,
                     std::string& err, Run&& run, Body&& body) {
    const int64_t old_fast = fast, old_gpu = gpu;
    const bool input_fold = fold;
    bool attempted = false;
    const bool success = run([&] {
        if (attempted) err.clear();  // throw away the failed recording's diagnostic only on a retry
        attempted = true;
        fold = input_fold;
        struct Scope {
            bool& enabled;
            int64_t& fast;
            int64_t& gpu;
            bool previous;
            int64_t saved_fast, saved_gpu;
            ~Scope() { enabled = previous; fast = saved_fast; gpu = saved_gpu; }
        } restore{graphs, fast, gpu, graphs, old_fast, old_gpu};
        graphs = false;
        return body();
    });
    if (success) {
        fast += layers;
        gpu += layers * entries;
        fold = true;
    }
    return success;
}

}  // namespace qe::model
