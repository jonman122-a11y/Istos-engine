// src/engine/hang_watch.hpp - the hang watchdog: a busy engine that makes no progress for too long exits on its own.
//
// Seen 2026-12-05: a serve under Nsight Systems' CUDA trace stopped before its first kernel launch and sat for 30
// minutes with no CPU time, no file reads and no output, holding the GPU and the exclusive research lease until it
// was killed by hand. A watched engine instead notices and exits, so its caller sees a failed run, not a stuck one.
//
// "Progress" is the CPU time of the thread that drives the engine (the serve or score thread), plus the process's
// read operations and explicit protocol or score output. Subtract the stdin and diagnostic readers.
// Count operations rather than bytes because Windows text mode can translate CRLF on input.
// Time spent waiting for a request does not count as a stall.
//
// QE_HANG_SECONDS: the limit, default 300; 0 turns the watch off. At the limit the engine prints one line,
// "istos: no progress for N s while <phase> ...", and exits with kExitCode. A long GPU-only stretch with a sleeping
// host thread would also look like this, so the default is far above any measured prompt or decode step (seconds).
#pragma once
#include <cstdint>

namespace qe::hang {

constexpr int kExitCode = 75;   // distinct from 1 (start failure) and 2 (bad arguments)

// One reading of the progress counters.
struct Sample {
    uint64_t thread_cpu_100ns = 0;   // the driving thread's user + kernel time
    uint64_t read_ops = 0;           // process reads including auxiliary readers
    uint64_t aux_reads = 0;          // stdin and diagnostic pipe reads
    uint64_t outputs = 0;            // completed protocol lines and scoring rows
    bool idle = false;               // waiting for a request: not a hang however long
};

// The decision, without the clock or the OS (unit-tested).
class Stall {
public:
    explicit Stall(double limit_seconds) : limit_(limit_seconds) {}
    // true when the counters have not moved, outside idle, for at least the limit.
    bool update(const Sample& s, double now_seconds);
    double stalled_for(double now_seconds) const { return started_ ? now_seconds - since_ : 0.0; }

private:
    double limit_;
    bool started_ = false;
    double since_ = 0.0;
    Sample last_{};
    uint64_t max_work_reads_ = 0;
};

// Phase names for the exit line; the pointer must stay valid (string literals).
void set_phase(const char* phase);
void note_output();
// Report successful reads by background consumers, even when the model thread is blocked.
void note_aux_read();
// The serve loop's request wait.
void set_idle(bool idle);
// Starts the watch thread for the calling thread (the one that drives the engine). Reads QE_HANG_SECONDS. No-op off
// Windows, when off, or when already started.
void start(const char* phase);

}  // namespace qe::hang
