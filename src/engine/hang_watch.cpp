// src/engine/hang_watch.cpp - see hang_watch.hpp.
#include "engine/hang_watch.hpp"
#include "engine/journal.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

namespace qe::hang {

bool Stall::update(const Sample& s, double now) {
    // The kernel and the auxiliary readers update their counters separately. A late reader
    // increment must not restart the timer when the corrected count catches up or goes down.
    const uint64_t work_reads = s.read_ops > s.aux_reads ? s.read_ops - s.aux_reads : 0;
    const bool moved = !started_ || s.idle || last_.idle || s.thread_cpu_100ns != last_.thread_cpu_100ns ||
                       work_reads > max_work_reads_ || s.outputs != last_.outputs;
    if (work_reads > max_work_reads_) max_work_reads_ = work_reads;
    last_ = s;
    if (moved) {
        started_ = true;
        since_ = now;
        return false;
    }
    return limit_ > 0.0 && now - since_ >= limit_;
}

namespace {
std::atomic<const char*> g_phase{"starting"};
std::atomic<bool> g_idle{false};
std::atomic<bool> g_started{false};
std::atomic<uint64_t> g_outputs{0};
std::atomic<uint64_t> g_aux_reads{0};
}  // namespace

void note_output() { g_outputs.fetch_add(1, std::memory_order_relaxed); }
void note_aux_read() { g_aux_reads.fetch_add(1, std::memory_order_relaxed); }
void set_phase(const char* phase) { g_phase.store(phase); }
void set_idle(bool idle) { g_idle.store(idle); }

void start(const char* phase) {
    set_phase(phase);
#if defined(_WIN32)
    const char* v = std::getenv("QE_HANG_SECONDS");
    const double limit = v ? std::atof(v) : 300.0;
    if (limit <= 0.0 || g_started.exchange(true)) return;
    HANDLE self = nullptr;   // a real handle to the calling thread (GetCurrentThread is a pseudo-handle)
    if (!DuplicateHandle(GetCurrentProcess(), GetCurrentThread(), GetCurrentProcess(), &self,
                         THREAD_QUERY_LIMITED_INFORMATION, FALSE, 0)) {
        std::fprintf(stderr, "istos: hang watch not started (error %lu)\n", GetLastError());
        return;
    }
    std::thread([self, limit] {
        Stall stall(limit);
        const auto t0 = std::chrono::steady_clock::now();
        for (;;) {
            std::this_thread::sleep_for(std::chrono::seconds(1));
            Sample s;
            FILETIME c, e, k, u;
            if (GetThreadTimes(self, &c, &e, &k, &u)) {
                const auto ft = [](const FILETIME& f) { return ((uint64_t) f.dwHighDateTime << 32) | f.dwLowDateTime; };
                s.thread_cpu_100ns = ft(k) + ft(u);
            }
            IO_COUNTERS io{};
            // Diagnostic writes continue even during a stall. Count model reads and explicit output only.
            if (GetProcessIoCounters(GetCurrentProcess(), &io)) s.read_ops = io.ReadOperationCount;
            s.aux_reads = g_aux_reads.load(std::memory_order_relaxed);
            s.outputs = g_outputs.load(std::memory_order_relaxed);
            s.idle = g_idle.load();
            const double now = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (stall.update(s, now)) {
                // Bound the diagnostic grace period even if a pipe or disk has stopped responding.
                try {
                    std::thread([] {
                        Sleep(2000);
                        TerminateProcess(GetCurrentProcess(), (UINT) kExitCode);
                    }).detach();
                } catch (...) {
                    TerminateProcess(GetCurrentProcess(), (UINT) kExitCode);
                    return;
                }
                std::fprintf(stderr, "istos: no progress for %.0f s while %s (no CPU time on the engine thread, no "
                             "reads or engine output); exiting with code %d (QE_HANG_SECONDS=0 turns this watch off)\n",
                             stall.stalled_for(now), g_phase.load(), kExitCode);
                std::fflush(stderr);
                qe::journal::Event("hang", qe::journal::Level::Error).f("stalled_s", stall.stalled_for(now), 0).s("phase", g_phase.load())
                    .i("exit_code", kExitCode).emit();
                qe::journal::flush();
                TerminateProcess(GetCurrentProcess(), (UINT) kExitCode);   // the stuck thread cannot be joined
            }
        }
    }).detach();
#endif
}

}  // namespace qe::hang
