// src/model/worker_pool.hpp - the replay's worker pool, moved unchanged out of layer_replay.cpp's Impl (Nyx review 01,
// change C: the replay split into modules). The CPU experts, the file reads and the router lookahead each own one.
#pragma once
#include <immintrin.h>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace qe::model {

// The CPU experts' workers: started once. run(n, f) calls f(0..n-1) on the workers and the caller and returns
// when all are done. A worker spins for about a millisecond before it sleeps: the gap between two layers' jobs
// is shorter than a wake-up through the scheduler.
struct WorkerPool {
    std::vector<std::thread> th;
    std::mutex mu;
    std::condition_variable cv;
    std::function<void(int)>* fn = nullptr;
    std::atomic<uint64_t> gen{0};
    // One word holds the batch and its claims: batch id << 40 | task count << 20 | next index. An index is
    // claimed by compare-and-swap on the whole word, so a worker still leaving the last batch can never take
    // (or double-take) an index of the next one. With separate counters that happened: `left` reached zero
    // early and a layer's down rows started before its gate/up rows were finished.
    std::atomic<uint64_t> state{0};
    uint64_t batch = 0;
    std::atomic<int> left{0}, sleepers{0};
    std::atomic<bool> quit{false};
    void drain() {
        for (;;) {
            uint64_t cur = state.load(std::memory_order_acquire);
            const uint64_t i = cur & 0xFFFFF, n = (cur >> 20) & 0xFFFFF;
            if (i >= n) return;
            if (!state.compare_exchange_weak(cur, cur + 1, std::memory_order_acq_rel)) continue;
            (*fn)((int) i);   // fn belongs to this batch: run() cannot return while `left` counts this task
            left.fetch_sub(1, std::memory_order_acq_rel);
        }
    }
    void start(int n) {
        for (int w = 0; w < n; ++w)
            th.emplace_back([this] {
                uint64_t seen = 0;
                for (;;) {
                    int spins = 0;
                    while (gen.load(std::memory_order_acquire) == seen && !quit.load(std::memory_order_relaxed)) {
                        if (++spins < 20000) { _mm_pause(); continue; }
                        std::unique_lock<std::mutex> lk(mu);
                        sleepers.fetch_add(1);
                        cv.wait(lk, [&] { return gen.load() != seen || quit.load(); });
                        sleepers.fetch_sub(1);
                    }
                    if (quit.load()) return;
                    seen = gen.load();
                    drain();
                }
            });
    }
    void run(int n, std::function<void(int)>& f) {
        if (n <= 0) return;
        if (n == 1 || th.empty()) {
            for (int i = 0; i < n; ++i) f(i);
            return;
        }
        fn = &f;
        left.store(n);
        ++batch;
        state.store((batch << 40) | ((uint64_t) n << 20), std::memory_order_release);
        gen.fetch_add(1, std::memory_order_release);
        if (sleepers.load() > 0) {
            std::lock_guard<std::mutex> lk(mu);
            cv.notify_all();
        }
        drain();
        while (left.load(std::memory_order_acquire) > 0) _mm_pause();
    }
    ~WorkerPool() {
        quit.store(true);
        {
            std::lock_guard<std::mutex> lk(mu);
            cv.notify_all();
        }
        for (auto& t : th) t.join();
    }
};

}  // namespace qe::model
