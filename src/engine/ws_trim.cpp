// src/engine/ws_trim.cpp - see ws_trim.hpp.
#include "engine/ws_trim.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#include "engine/journal.hpp"

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace qe::ws_trim {

Config from_env() {
    Config c;
    auto d = [](const char* k, double v) { const char* e = std::getenv(k); return e && *e ? std::atof(e) : v; };
    c.below_gib = d("QE_WS_TRIM_BELOW_GIB", c.below_gib);
    c.hyst_gib = std::max(0.0, d("QE_WS_TRIM_HYST_GIB", c.hyst_gib));
    c.tick_ms = std::clamp(d("QE_WS_TRIM_TICK_MS", c.tick_ms), 50.0, 10000.0);
    const char* m = std::getenv("QE_WS_TRIM_MODE");
    c.full = m && std::strcmp(m, "full") == 0;
    c.every_sec = d("QE_WS_TRIM_SEC", c.every_sec);
    c.min_gap_sec = d("QE_WS_TRIM_MIN_GAP_SEC", c.min_gap_sec);
    return c;
}

double release_goal_gib(const Config& c, double avail_gib) {
    if (c.below_gib <= 0.0 || avail_gib >= c.below_gib) return 0.0;
    return c.below_gib - avail_gib + c.hyst_gib;
}

bool due(const Config& c, double avail_gib, double since_last_sec) {
    const bool low = c.below_gib > 0.0 && avail_gib < c.below_gib && since_last_sec >= c.min_gap_sec;
    const bool periodic = c.every_sec > 0.0 && since_last_sec >= c.every_sec;
    return low || periodic;
}

#if defined(_WIN32)
namespace {

constexpr double kGiB = 1073741824.0;
constexpr uint64_t kPiece = 64ull << 20;          // release unit
constexpr uint64_t kMinView = 256ull << 20;       // views smaller than this are not model files

double avail_gib() {
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    GlobalMemoryStatusEx(&ms);
    return (double) ms.ullAvailPhys / kGiB;
}

struct View { uint8_t* base; uint64_t size; };

// The process's large read-only mapped file views (committed MEM_MAPPED regions, merged when contiguous).
std::vector<View> find_views() {
    std::vector<View> out;
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    uint8_t* p = (uint8_t*) si.lpMinimumApplicationAddress;
    uint8_t* const end = (uint8_t*) si.lpMaximumApplicationAddress;
    MEMORY_BASIC_INFORMATION mi;
    while (p < end && VirtualQuery(p, &mi, sizeof(mi)) == sizeof(mi)) {
        const bool ro = (mi.Protect & 0xff) == PAGE_READONLY;
        if (mi.State == MEM_COMMIT && mi.Type == MEM_MAPPED && ro) {
            if (!out.empty() && out.back().base + out.back().size == (uint8_t*) mi.BaseAddress)
                out.back().size += mi.RegionSize;
            else
                out.push_back({(uint8_t*) mi.BaseAddress, (uint64_t) mi.RegionSize});
        }
        p = (uint8_t*) mi.BaseAddress + mi.RegionSize;
    }
    out.erase(std::remove_if(out.begin(), out.end(), [](const View& v) { return v.size < kMinView; }), out.end());
    return out;
}

void regulate(const Config& c) {
    std::vector<View> views;
    size_t vi = 0;
    uint64_t off = 0;
    auto last_scan = std::chrono::steady_clock::now() - std::chrono::hours(1);
    auto last_report = std::chrono::steady_clock::now();
    double released = 0, min_avail = 1e9;
    long active_ticks = 0, pieces = 0;
    bool told = false;
    const double target = c.below_gib + c.hyst_gib;
    for (;;) {
        std::this_thread::sleep_for(std::chrono::microseconds((int64_t) (c.tick_ms * 1000)));
        const auto now = std::chrono::steady_clock::now();
        double a = avail_gib();
        min_avail = std::min(min_avail, a);
        if (release_goal_gib(c, a) > 0) {
            if (views.empty() || now - last_scan > std::chrono::seconds(30)) {
                views = find_views();
                last_scan = now;
                vi = 0;
                off = 0;
                if (!told) {
                    uint64_t total = 0;
                    for (const View& v : views) total += v.size;
                    std::fprintf(stderr, "istos: working-set trim: holding %.1f GiB available; %zu file views, %.1f GiB\n",
                                 c.below_gib, views.size(), (double) total / kGiB);
                    told = true;
                }
            }
            if (!views.empty()) {
                ++active_ticks;
                uint64_t total = 0;
                for (const View& v : views) total += v.size;
                // at most one sweep of the views per tick; stop as soon as available reaches level + hysteresis
                for (uint64_t walked = 0; walked < total && a < target; walked += kPiece) {
                    if (vi >= views.size()) { vi = 0; off = 0; }
                    const View& v = views[vi];
                    const uint64_t n = std::min(kPiece, v.size - off);
                    VirtualUnlock(v.base + off, (SIZE_T) n);   // "not locked" is the expected result: pages leave the working set
                    ++pieces;
                    off += n;
                    if (off >= v.size) { ++vi; off = 0; }
                    const double b = avail_gib();
                    released += std::max(0.0, b - a);
                    a = b;
                }
            }
        }
        if (now - last_report >= std::chrono::seconds(10)) {
            if (active_ticks)
                journal::Event("ws_trim").s("mode", "regulate").f("level_gib", c.below_gib, 2).f("released_gib", released, 2)
                    .i("active_ticks", active_ticks).i("pieces", pieces).f("min_avail_gib", min_avail, 2).emit();
            released = 0;
            min_avail = 1e9;
            active_ticks = pieces = 0;
            last_report = now;
        }
    }
}

void full_mode(const Config& c) {
    auto last = std::chrono::steady_clock::now() - std::chrono::hours(1);
    long trims = 0;
    for (;;) {
        std::this_thread::sleep_for(std::chrono::seconds(1));
        const double before = avail_gib();
        const auto now = std::chrono::steady_clock::now();
        if (!due(c, before, std::chrono::duration<double>(now - last).count())) continue;
        SetProcessWorkingSetSize(GetCurrentProcess(), (SIZE_T) -1, (SIZE_T) -1);
        last = now;
        const double after = avail_gib();
        if (++trims <= 3 || trims % 100 == 0) {
            std::fprintf(stderr, "istos: working-set trim %ld (full): available %.1f -> %.1f GiB\n", trims, before, after);
            journal::Event("ws_trim").s("mode", "full").i("n", trims).f("avail_before_gib", before, 2)
                .f("avail_after_gib", after, 2).emit();
        }
    }
}

}  // namespace
#endif

void start() {
#if defined(_WIN32)
    static std::once_flag once;
    std::call_once(once, [] {
        const Config c = from_env();
        if (c.below_gib <= 0.0 && c.every_sec <= 0.0) {
            std::fprintf(stderr, "istos: working-set trim off\n");
            return;
        }
        if (c.full || c.every_sec > 0.0) {
            std::fprintf(stderr, "istos: working-set trim (full) below %.1f GiB available, every %.0f s (0: off)\n",
                         c.below_gib, c.every_sec);
            std::thread([c] { full_mode(c); }).detach();
            return;
        }
        std::fprintf(stderr, "istos: working-set trim holds %.1f GiB available (release to +%.2f, every %.0f ms)\n",
                     c.below_gib, c.hyst_gib, c.tick_ms);
        std::thread([c] { regulate(c); }).detach();
    });
#endif
}

}  // namespace qe::ws_trim
