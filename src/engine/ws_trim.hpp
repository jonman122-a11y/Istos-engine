// src/engine/ws_trim.hpp - the working-set trim, shared by every engine binary and on by default.
//
// Holds the system's available RAM at about QE_WS_TRIM_BELOW_GIB (default 6; 0 turns it off): a regulator, not a
// dump (owner 2026-12-05: a flat line at the level, neither pushing out too much nor letting too much in; no hard
// floor, it never limits growth or refuses work).
// - Every QE_WS_TRIM_TICK_MS (default 250) it reads available RAM. Below the level it releases only the shortfall
//   plus QE_WS_TRIM_HYST_GIB (default 0.25) from the process's large read-only file views (the model files'
//   mappings, found with VirtualQuery): VirtualUnlock on an unlocked range takes its resident pages out of the
//   working set. They are clean file pages, so they go to the standby list (available again at once, refaulted from
//   RAM if used soon) and nothing is written to the page file. A clock cursor walks the views in 64 MiB pieces.
// - Private memory is never trimmed by the regulator (that would page out to the page file); page-locked memory
//   (expert caches' host arenas, staging) is locked and stays regardless.
// - QE_WS_TRIM_MODE=full: the earlier behaviour (empty the whole working set, at most every QE_WS_TRIM_MIN_GAP_SEC),
//   for comparison. QE_WS_TRIM_SEC=S also empties it every S seconds (default 0, off).
// Reported on stderr once at start and in a journal "ws_trim" event every 10 s while it releases.
#pragma once

namespace qe::ws_trim {

struct Config {
    double below_gib = 6.0;     // the level to hold
    double hyst_gib = 0.25;     // release up to level + this
    double tick_ms = 250.0;
    bool full = false;          // QE_WS_TRIM_MODE=full
    double every_sec = 0.0, min_gap_sec = 1.0;   // full mode / periodic
};

/// The switches above.
Config from_env();
/// GiB to release now (0: none): the shortfall below the level plus the hysteresis.
double release_goal_gib(const Config& c, double avail_gib);
/// Full mode: whether to empty the working set now (seconds since the last time: large when never).
bool due(const Config& c, double avail_gib, double since_last_sec);
/// Starts the trim thread (once; does nothing when off). Prints one line to stderr.
void start();

}  // namespace qe::ws_trim
