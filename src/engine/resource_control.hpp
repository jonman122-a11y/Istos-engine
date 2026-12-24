// Optional Desktop feedback. No paths, prompt data, hardware identifiers or persisted state.
// One mapping per worker, two independent writers. The launcher renews a short cooling lease.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <string_view>
#include <thread>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace qe::resources {

// Low bits are the level. The other 30 bits are seconds since Windows startup (modulo 2^30).
inline unsigned level(uint32_t word, uint64_t seconds) {
    const unsigned age = (static_cast<unsigned>(seconds) - (word >> 2)) & 0x3fffffffU;
    const unsigned n = word & 3U;
    return age <= 25 && n < 3 ? n : 0;
}

// Spend no more than 1/8 or 1/3 of recent compute time cooling. Accumulate small
// windows so a hot fast GPU isn't forced to sleep for a Windows clock tick per token.
inline unsigned budget(unsigned n, unsigned elapsed_ms, unsigned& credit) {
    if (!n) { credit = 0; return 0; }
    credit += std::min(elapsed_ms, 600U) * (n == 1 ? 3U : 8U); // units of 1/24 ms
    if (credit < 16U * 24U) return 0;
    const unsigned sleep_ms = std::min(120U, credit / 24U);
    credit %= 24U;
    return sleep_ms;
}

class Channel {
#ifdef _WIN32
    volatile LONG* words_ = nullptr;
    bool idle_reader_ = false;
#endif
public:
    explicit Channel(bool idle_reader = false) {
#ifdef _WIN32
        idle_reader_ = idle_reader;
        char name[64]{};
        const DWORD n = GetEnvironmentVariableA("ISTOS_DESKTOP_RESOURCE", name, sizeof(name));
        if (!n || n >= sizeof(name)) return;
        constexpr std::string_view prefix = "Local\\Istos.Resource.";
        const std::string_view key(name);
        if (key.size() != prefix.size() + 32 || key.substr(0, prefix.size()) != prefix ||
            key.substr(prefix.size()).find_first_not_of("0123456789abcdef") != std::string_view::npos) return;
        HANDLE h = OpenFileMappingA(FILE_MAP_WRITE, FALSE, name);
        if (!h) return;
        words_ = static_cast<volatile LONG*>(MapViewOfFile(h, FILE_MAP_WRITE, 0, 0, idle_reader ? 20 : 16));
        CloseHandle(h);
#else
        (void)idle_reader;
#endif
    }
    Channel(const Channel&) = delete;
    Channel& operator=(const Channel&) = delete;
    ~Channel() {
#ifdef _WIN32
        if (words_) UnmapViewOfFile(const_cast<LONG*>(words_));
#endif
    }
    void reserve(double gib) {
#ifdef _WIN32
        if (words_ && gib >= 0 && gib <= 1048576)
            InterlockedExchange(words_ + 1, static_cast<LONG>(gib * 1024 + 0.5));
#else
        (void)gib;
#endif
    }
    bool connected() {
#ifdef _WIN32
        if (words_) InterlockedExchange(words_ + 2, 1);
        return words_ != nullptr;
#else
        return false;
#endif
    }
    unsigned cooling() const {
#ifdef _WIN32
        if (words_) return level(static_cast<uint32_t>(words_[0]), GetTickCount64() / 1000);
#endif
        return 0;
    }
    // The additional word is provided only by the opt-in Desktop CPU mode.
    // A missing sensor or a stale reading never grants background work.
    bool idle_allowed() const {
#ifdef _WIN32
        if (words_ && idle_reader_) {
            const auto stamp = static_cast<uint32_t>(words_[4]);
            return stamp && static_cast<uint32_t>(GetTickCount64() / 1000 - stamp) <= 20 && !cooling();
        }
#endif
        return false;
    }
    void record_pause() {
#ifdef _WIN32
        if (words_) InterlockedIncrement(words_ + 3);
#endif
    }
};

class Pacer {
    using Clock = std::chrono::steady_clock;
    Channel channel_;
    const bool enabled_ = channel_.connected();
    Clock::time_point last_{};
    unsigned credit_ = 0;
public:
    void begin() {
        if (enabled_) { last_ = Clock::now(); credit_ = 0; }
    }
    void progress() {
        if (!enabled_) return;
        const auto now = Clock::now();
        const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - last_).count();
        const auto pause = budget(channel_.cooling(), static_cast<unsigned>(elapsed), credit_);
        if (pause) {
            channel_.record_pause();
            std::this_thread::sleep_for(std::chrono::milliseconds(pause));
            last_ = Clock::now();
        } else if (elapsed > 0) last_ = now;
    }
};

} // namespace qe::resources
