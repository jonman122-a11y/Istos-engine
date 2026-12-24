// src/engine/ws_trim.cpp - see ws_trim.hpp.
#include "engine/ws_trim.hpp"

#include "cpu/working_set.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <new>
#include <optional>
#include <thread>
#include <vector>

#include "engine/journal.hpp"

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#include "engine/resource_control.hpp"
#endif

namespace qe::ws_trim {

namespace {
constinit std::atomic<double> current_target{0.0};
constexpr double kNearGiB = 500.0 / 1024.0;
constexpr double kHeadroomGiB = 1.0;
constexpr double kRepeatSeconds = 60.0;
constexpr double kSustainedSeconds = 2.0;
constexpr double kRaiseGapSeconds = 10.0;
constexpr double kRecoverySeconds = 60.0;
}

Reserve::Reserve(const Config& c, double total_gib)
    : base_gib_(std::max(0.0, c.below_gib)),
      target_gib_(base_gib_),
      max_gib_(base_gib_),
      continuity_sec_(std::max(2.0, 3.0 * c.tick_ms / 1000.0)) {
    if (!c.adaptive || c.full || c.every_sec > 0.0 || base_gib_ == 0.0 || total_gib <= 0.0)
        return;
    const double max_reserve_gib = total_gib / 2.0;
    base_gib_ = std::min(base_gib_, max_reserve_gib);
    target_gib_ = base_gib_;
    max_gib_ = std::min(base_gib_ + 2.0, max_reserve_gib);
}

void Reserve::observe(double avail_gib, double now_sec) {
    if (max_gib_ <= base_gib_) return;
    if (last_sample_sec_ >= 0.0 && now_sec - last_sample_sec_ > continuity_sec_) {
        pressure_sec_ = critical_sec_ = below_sec_ = headroom_sec_ = -1.0;
        near_ = critical_ = false;
    }
    last_sample_sec_ = now_sec;

    // Count separate dips only after a recovery. A single deep episode can also
    // raise the reserve if the base remains unmet for consecutive samples.
    if (avail_gib >= base_gib_ + kHeadroomGiB) near_ = false;
    bool repeat = false;
    if (avail_gib <= base_gib_ + kNearGiB && !near_) {
        near_ = true;
        repeat = pressure_sec_ >= 0.0 && now_sec - pressure_sec_ <= kRepeatSeconds;
        pressure_sec_ = now_sec;
    }
    // Also count near-exhaustion even if the intervening bounce was only to
    // the normal trim level (+0.25 GiB), too small to re-arm the near band.
    if (avail_gib >= 1.0) critical_ = false;
    if (avail_gib <= kNearGiB && !critical_) {
        critical_ = true;
        repeat = repeat || (critical_sec_ >= 0.0 && now_sec - critical_sec_ <= kRepeatSeconds);
        critical_sec_ = now_sec;
    }
    if (avail_gib >= base_gib_) below_sec_ = -1.0;
    else if (below_sec_ < 0.0) below_sec_ = now_sec;
    const bool sustained = below_sec_ >= 0.0 && now_sec - below_sec_ >= kSustainedSeconds;
    const bool can_raise = changed_sec_ < 0.0 || now_sec - changed_sec_ >= kRaiseGapSeconds;
    if ((repeat || sustained) && can_raise && target_gib_ < max_gib_) {
        target_gib_ = std::min(max_gib_, target_gib_ + 1.0);
        changed_sec_ = now_sec;
        pressure_sec_ = critical_sec_ = headroom_sec_ = -1.0;
        return;
    }

    if (avail_gib < target_gib_ + kHeadroomGiB) headroom_sec_ = -1.0;
    else if (headroom_sec_ < 0.0) headroom_sec_ = now_sec;
    if (target_gib_ > base_gib_ && headroom_sec_ >= 0.0 &&
        now_sec - headroom_sec_ >= kRecoverySeconds) {
        target_gib_ = std::max(base_gib_, target_gib_ - 1.0);
        changed_sec_ = headroom_sec_ = now_sec;
    }
}

double current_target_gib() {
    return current_target.load(std::memory_order_relaxed);
}

Config from_env() {
    Config c;
    auto d = [](const char* k, double v) {
        const char* env = std::getenv(k);
        if (!env || !*env) return v;
        const double value = std::atof(env);
        return std::isfinite(value) ? value : v;
    };
    c.below_gib = d("QE_WS_TRIM_BELOW_GIB", c.below_gib);
    c.hyst_gib = std::max(0.0, d("QE_WS_TRIM_HYST_GIB", c.hyst_gib));
    c.tick_ms = std::clamp(d("QE_WS_TRIM_TICK_MS", c.tick_ms), 50.0, 10000.0);
    const char* m = std::getenv("QE_WS_TRIM_MODE");
    c.full = m && std::strcmp(m, "full") == 0;
    const char* adaptive = std::getenv("QE_WS_TRIM_ADAPTIVE");
    c.adaptive = !adaptive || std::strcmp(adaptive, "0") != 0;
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

struct PhysicalRAM { double available; double total; };

std::optional<PhysicalRAM> physical_ram() {
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (!GlobalMemoryStatusEx(&ms) || ms.ullTotalPhys == 0) return std::nullopt;
    return PhysicalRAM{(double) ms.ullAvailPhys / kGiB, (double) ms.ullTotalPhys / kGiB};
}

void report_target(resources::Channel& display, const Config& c, double base, double target,
                   const char* mode, const char* reason) {
    current_target.store(target, std::memory_order_relaxed);
    display.reserve(target);
    std::fprintf(stderr, "istos: RAM reserve now %.3f GiB (configured %.3f GiB)\n", target, std::max(0.0, c.below_gib));
    journal::Event("ws_trim").s("mode", mode).s("reason", reason).f("level_gib", target, 3)
        .f("base_gib", base, 3).f("configured_gib", std::max(0.0, c.below_gib), 3).emit();
}

struct View { uint8_t* base; uint64_t size; };

// The process's large read-only mapped file views (committed MEM_MAPPED regions, merged when contiguous).
bool readonly_mapping(const MEMORY_BASIC_INFORMATION& info) {
    return info.State == MEM_COMMIT && info.Type == MEM_MAPPED && info.Protect == PAGE_READONLY;
}

bool readonly_mapping(uintptr_t begin, size_t bytes) {
    MEMORY_BASIC_INFORMATION info{};
    if (VirtualQuery(reinterpret_cast<const void*>(begin), &info, sizeof(info)) != sizeof(info) ||
        !readonly_mapping(info))
        return false;
    const auto region = reinterpret_cast<uintptr_t>(info.BaseAddress);
    return begin >= region && begin - region <= info.RegionSize &&
        bytes <= info.RegionSize - (begin - region);
}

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
    resources::Channel display;
    std::vector<View> views;
    size_t vi = 0;
    uint64_t off = 0;
    auto last_scan = std::chrono::steady_clock::now() - std::chrono::hours(1);
    auto last_report = std::chrono::steady_clock::now();
    double released = 0, min_avail = 1e9;
    long active_ticks = 0, pieces = 0;
    bool told = false;
    bool releasing = false;
    const auto started = std::chrono::steady_clock::now();
    std::optional<Reserve> reserve;
    for (;;) {
        std::this_thread::sleep_for(std::chrono::microseconds((int64_t) (c.tick_ms * 1000)));
        const auto now = std::chrono::steady_clock::now();
        const auto memory = physical_ram();
        if (!memory) continue;
        double a = memory->available;
        if (!reserve) {
            reserve.emplace(c, memory->total);
            report_target(display, c, reserve->base_gib(), reserve->target_gib(), "regulate", "start");
        }
        const double previous = reserve->target_gib();
        reserve->observe(a, std::chrono::duration<double>(now - started).count());
        const double level = reserve->target_gib();
        if (level != previous)
            report_target(display, c, reserve->base_gib(), level, "regulate", level > previous ? "pressure" : "recovery");
        const double target = level + c.hyst_gib;
        min_avail = std::min(min_avail, a);
        releasing = a < (releasing ? target : level);
        if (releasing) {
            if (now - last_scan >= std::chrono::seconds(views.empty() ? 5 : 30)) {
                views = find_views();
                last_scan = now;
                vi = 0;
                off = 0;
                if (!told) {
                    uint64_t total = 0;
                    for (const View& v : views) total += v.size;
                    std::fprintf(stderr, "istos: working-set trim: holding %.1f GiB available; %zu file views, %.1f GiB\n",
                                 level, views.size(), (double) total / kGiB);
                    told = true;
                }
            }
            if (!views.empty()) {
                ++active_ticks;
                uint64_t total = 0;
                for (const View& v : views) total += v.size;
                // Bound repeated trims of the same mappings during sustained pressure.
                // Allow a larger batch when RAM is already below the base.
                const uint64_t limit = std::min<uint64_t>(total, (a < reserve->base_gib() ? 2048ull : 1024ull) << 20);
                for (uint64_t walked = 0; walked < limit && a < target;) {
                    if (vi >= views.size()) { vi = 0; off = 0; }
                    const View& v = views[vi];
                    const uint64_t n = std::min({kPiece, v.size - off, limit - walked});
                    VirtualUnlock(v.base + off, (SIZE_T) n);   // "not locked" is the expected result: pages leave the working set
                    ++pieces;
                    walked += n;
                    off += n;
                    if (off >= v.size) { ++vi; off = 0; }
                    const auto after = physical_ram();
                    if (!after) break;
                    released += std::max(0.0, after->available - a);
                    a = after->available;
                    min_avail = std::min(min_avail, a);
                }
            }
        }
        releasing = releasing && a < target;
        if (now - last_report >= std::chrono::seconds(10)) {
            if (active_ticks)
                journal::Event("ws_trim").s("mode", "regulate").f("level_gib", level, 3)
                    .f("base_gib", reserve->base_gib(), 3).f("released_gib", released, 2)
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
        const auto before = physical_ram();
        const auto now = std::chrono::steady_clock::now();
        const double elapsed = std::chrono::duration<double>(now - last).count();
        if (!due(c, before ? before->available : c.below_gib, elapsed)) continue;
        SetProcessWorkingSetSize(GetCurrentProcess(), (SIZE_T) -1, (SIZE_T) -1);
        last = now;
        if (++trims <= 3 || trims % 100 == 0) {
            const auto after = physical_ram();
            auto event = journal::Event("ws_trim").s("mode", "full").i("n", trims).f("level_gib", current_target_gib(), 3);
            if (before && after)
                std::fprintf(stderr, "istos: working-set trim %ld (full): available %.1f -> %.1f GiB\n",
                             trims, before->available, after->available);
            if (before) event.f("avail_before_gib", before->available, 2);
            if (after) event.f("avail_after_gib", after->available, 2);
            event.emit();
        }
    }
}

}  // namespace
#endif

namespace {
thread_local ExpertTier* active_expert_tier = nullptr;
}

struct ExpertTier::State {
#if defined(_WIN32)
    using Clock = std::chrono::steady_clock;
    static constexpr size_t kMaxTables = 256;
    static constexpr size_t kMaxExperts = 256;
    static constexpr size_t kAttemptLimit = 4 * cpu::ws::MiB;
    static constexpr auto kCheckGap = std::chrono::seconds(1);

    struct Table {
        uintptr_t base = 0;
        size_t stride = 0, count = 0;
        std::array<uint64_t, kMaxExperts> touched{};
    };

    size_t page = 0;
    double reserve_floor = 0.0, hyst = 0.0;
    uint64_t position = 0;
    std::array<Table, kMaxTables> tables{};
    size_t table_count = 0, next_table = 0;
    Clock::time_point last_check{};
    uint64_t expert_bytes = 0, unlock_errors = 0;
    bool paused = false;

    static std::optional<size_t> working_set() {
        PROCESS_MEMORY_COUNTERS counters{};
        if (!K32GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof(counters))) return std::nullopt;
        return counters.WorkingSetSize;
    }

    void unlock(uintptr_t begin, size_t bytes) {
        if (!VirtualUnlock(reinterpret_cast<void*>(begin), bytes) && GetLastError() != ERROR_NOT_LOCKED)
            ++unlock_errors;
    }

    // At most one contiguous cold run per interval. Releasing mapped pages
    // can be expensive, even when Windows reports ERROR_NOT_LOCKED.
    size_t trim_cold(Table& table) {
        if (!readonly_mapping(table.base, table.stride * table.count)) {
            table.touched.fill(0);
            return 0;
        }
        for (size_t i = 0; i < table.count; ++i) {
            const auto limit = std::min(table.count - i, kAttemptLimit / table.stride);
            const auto length = cpu::ws::cold_run(table.touched.data() + i, limit, position);
            if (!length) continue;
            const auto pages = cpu::ws::interior_pages(table.base + i * table.stride, length * table.stride, page);
            if (pages.bytes) {
                unlock(pages.begin, pages.bytes);
                std::fill_n(table.touched.data() + i, length, 0);
                return pages.bytes;
            }
        }
        return 0;
    }

    void trim() {
        const auto now = Clock::now();
        if (paused || !table_count || now - last_check < kCheckGap) return;
        last_check = now;
        const auto ram = physical_ram();
        const double floor = std::max(reserve_floor, current_target_gib()) + hyst;
        if (!ram || !cpu::ws::expert_pressure(ram->available, floor)) return;
        const auto ws = working_set();
        if (!ws || *ws < cpu::ws::expert_trigger_bytes) return;
        // Global sweeps remain solely with the normal low-memory regulator.
        for (size_t visited = 0; visited < std::min<size_t>(4, table_count); ++visited) {
            auto& table = tables[next_table];
            next_table = (next_table + 1) % table_count;
            const size_t bytes = trim_cold(table);
            if (!bytes) continue;
            expert_bytes += bytes;
            paused = unlock_errors || Clock::now() - now > std::chrono::milliseconds(2);
            journal::Event("ws_trim").s("mode", "expert")
                .u("tables", table_count).u("expert_bytes_attempted", expert_bytes)
                .u("paused", paused ? 1 : 0).u("unlock_errors", unlock_errors).emit();
            break;
        }
    }

    void used(const void* data, size_t stride, size_t count, const int64_t* rows) {
        if (!data || !rows || !count || count > kMaxExperts || stride < page || stride > kPiece) return;
        const auto base = reinterpret_cast<uintptr_t>(data);
        const auto bytes = stride * count;
        size_t i = 0;
        for (; i < table_count; ++i) {
            const auto& table = tables[i];
            if (table.base == base) {
                if (table.stride != stride || table.count != count) {
                    tables[i].touched.fill(0);
                    return;
                }
                break;
            }
        }
        if (i == table_count) {
            if (i >= tables.size() || !cpu::ws::interior_pages(base, bytes, page).bytes ||
                !readonly_mapping(base, bytes))
                return;
            tables[i].base = base;
            tables[i].stride = stride;
            tables[i].count = count;
            ++table_count;
        }
        auto& stamps = tables[i].touched;
        for (size_t expert = 0; expert < count; ++expert)
            if (rows[expert] > 0) stamps[expert] = position;
    }
#endif
};

ExpertTier::ExpertTier() noexcept {
#if defined(_WIN32)
    char opt_in[2]{};
    if (GetEnvironmentVariableA("QE_WS_TRIM_EXPERTS", opt_in, sizeof(opt_in)) != 1 || opt_in[0] != '1')
        return;
    const auto c = from_env();
    SIZE_T minimum = 0, maximum = 0;
    DWORD flags = 0;
    if (c.full || c.every_sec > 0.0 || c.below_gib <= 0.0 ||
        !GetProcessWorkingSetSizeEx(GetCurrentProcess(), &minimum, &maximum, &flags) ||
        !(flags & QUOTA_LIMITS_HARDWS_MAX_ENABLE) || (flags & QUOTA_LIMITS_HARDWS_MAX_DISABLE) ||
        maximum != cpu::ws::expert_cap_bytes) {
        std::fprintf(stderr, "istos: expert working-set trim requires the regulator and an 8 GiB hard cap\n");
        return;
    }
    SYSTEM_INFO info{};
    GetSystemInfo(&info);
    if (!info.dwPageSize) return;
    state_.reset(new (std::nothrow) State);
    if (!state_) return;
    state_->page = info.dwPageSize;
    state_->reserve_floor = c.below_gib;
    state_->hyst = c.hyst_gib;
    std::fprintf(stderr, "istos: expert working-set trim near reserve only (age 12, max 4 MiB/s)\n");
#endif
}

ExpertTier::~ExpertTier() = default;

ExpertTier::Evaluation ExpertTier::evaluation(size_t positions) noexcept {
#if defined(_WIN32)
    if (state_ && !state_->paused && !active_expert_tier && positions &&
        positions <= std::numeric_limits<uint64_t>::max() - state_->position) {
        try {
            state_->trim();
        } catch (const std::bad_alloc&) {
            // The ordinary regulator and hard cap still run when the optional pass lacks memory.
        }
        state_->position += positions;
        active_expert_tier = this;
        return Evaluation(true);
    }
#else
    (void) positions;
#endif
    return Evaluation(false);
}

ExpertTier::Evaluation::~Evaluation() {
    if (active_) active_expert_tier = nullptr;
}

void ExpertTier::used(const void* table, size_t stride, size_t count, const int64_t* rows) noexcept {
#if defined(_WIN32)
    if (active_expert_tier == this) state_->used(table, stride, count, rows);
#else
    (void) table;
    (void) stride;
    (void) count;
    (void) rows;
#endif
}

extern "C" int istos_ws_experts_tracking() noexcept {
    return active_expert_tier != nullptr;
}

extern "C" void istos_ws_experts_used(const void* table, size_t stride, size_t count, const int64_t* rows) noexcept {
    if (active_expert_tier) active_expert_tier->used(table, stride, count, rows);
}

void start() {
#if defined(_WIN32)
    static std::once_flag once;
    std::call_once(once, [] {
        const Config c = from_env();
        if (c.below_gib <= 0.0 && c.every_sec <= 0.0) {
            std::fprintf(stderr, "istos: working-set trim off\n");
            resources::Channel display;
            report_target(display, c, 0.0, 0.0, "off", "start");
            return;
        }
        if (c.full || c.every_sec > 0.0) {
            std::fprintf(stderr, "istos: working-set trim (full) below %.1f GiB available, every %.0f s (0: off)\n",
                         c.below_gib, c.every_sec);
            const double level = std::max(0.0, c.below_gib);
            resources::Channel display;
            report_target(display, c, level, level, "full", "start");
            std::thread([c] { full_mode(c); }).detach();
            return;
        }
        std::fprintf(stderr, "istos: working-set trim configured %.1f GiB available (release to +%.2f, every %.0f ms)\n",
                     c.below_gib, c.hyst_gib, c.tick_ms);
        std::thread([c] { regulate(c); }).detach();
    });
#endif
}

}  // namespace qe::ws_trim
