// src/engine/ws_trim.hpp - the working-set trim, shared by every engine binary and on by default.
//
// Holds available RAM around QE_WS_TRIM_BELOW_GIB (default 6 GiB, 0 disables the regulator).
// Repeated approaches within 500 MiB of the base or sustained pressure below it raise the target
// in 1 GiB steps, up to 2 GiB above the base. Both base and boost are capped at half of physical RAM.
// The boost decays during sustained headroom. QE_WS_TRIM_ADAPTIVE=0 holds the configured level
// exactly. The regulator is best-effort. It neither limits process growth nor refuses work.
// - Every QE_WS_TRIM_TICK_MS (default 250) it reads available RAM. Below the level it releases only the shortfall
//   plus QE_WS_TRIM_HYST_GIB (default 0.25) from the process's large read-only file views (the model files'
//   mappings, found with VirtualQuery): VirtualUnlock on an unlocked range takes its resident pages out of the
//   working set. They are clean file pages, so they go to the standby list (available again at once, refaulted from
//   RAM if used soon) and nothing is written to the page file. A clock cursor walks the views in 64 MiB pieces.
// - Private memory is never trimmed by the regulator (that would page out to the page file); page-locked memory
//   (expert caches' host arenas, staging) is locked and stays regardless.
// - QE_WS_TRIM_MODE=full: the earlier behaviour (empty the whole working set, at most every QE_WS_TRIM_MIN_GAP_SEC),
//   for comparison. QE_WS_TRIM_SEC=S also empties it every S seconds (default 0, off).
// The active target is reported on stderr at startup and when it changes, and in journal "ws_trim" events.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

namespace qe::ws_trim {

struct Config {
    double below_gib = 6.0;     // the level to hold
    double hyst_gib = 0.25;     // release up to level + this
    double tick_ms = 250.0;
    bool full = false;          // QE_WS_TRIM_MODE=full
    bool adaptive = true;       // QE_WS_TRIM_ADAPTIVE=0 uses the fixed level
    double every_sec = 0.0, min_gap_sec = 1.0;   // full mode / periodic
};

/// Time is monotonic seconds. All capacity and availability values are physical RAM in GiB.
class Reserve {
public:
    Reserve(const Config& config, double total_gib);
    double base_gib() const { return base_gib_; }
    double target_gib() const { return target_gib_; }
    void observe(double avail_gib, double now_sec);
private:
    double base_gib_;
    double target_gib_;
    double max_gib_;
    double continuity_sec_;
    double last_sample_sec_ = -1.0;
    double pressure_sec_ = -1.0;
    double critical_sec_ = -1.0;
    double below_sec_ = -1.0;
    double headroom_sec_ = -1.0;
    double changed_sec_ = -1.0;
    bool near_ = false;
    bool critical_ = false;
};

/// The switches above.
Config from_env();
/// GiB to release now (0: none): the shortfall below the level plus the hysteresis.
double release_goal_gib(const Config& c, double avail_gib);
/// Full mode: whether to empty the working set now (seconds since the last time: large when never).
bool due(const Config& c, double avail_gib, double since_last_sec);
/// Starts the trim thread (once; does nothing when off). Prints one line to stderr.
void start();
/// Current reserve target in GiB, or 0 when inactive or before the first valid sample.
double current_target_gib();

// Ordinary synchronous Windows CPU workers may opt in with QE_WS_TRIM_EXPERTS=1.
// Construct after cap admission. Keep the model mapping valid until evaluation
// ends. The scope captures expert use from the synchronous CPU caller only.
class ExpertTier {
public:
    class Evaluation {
    public:
        ~Evaluation();
        Evaluation(const Evaluation&) = delete;
        Evaluation& operator=(const Evaluation&) = delete;
    private:
        friend class ExpertTier;
        explicit Evaluation(bool active) : active_(active) {}
        bool active_;
    };

    ExpertTier() noexcept;
    ~ExpertTier();
    [[nodiscard]] Evaluation evaluation(std::size_t positions) noexcept;
    void used(const void* table, std::size_t stride, std::size_t count, const int64_t* rows) noexcept;
private:
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace qe::ws_trim
