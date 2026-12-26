#pragma once

// How much of a card's own memory all programs together hold, from Windows' counters (the ones Task Manager shows). Vulkan's budget does
// not tell: with 19.8 GiB of an RTX 3090 taken by others it still offered 18.3 (MEASURED, 2026-12-26). 0: not known, or not Windows.
#include <cstdint>
#include <cstring>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <pdh.h>
#include <cwchar>

inline uint64_t card_in_use(const uint8_t (&luid)[8]) {
    const HMODULE pdh = LoadLibraryExW(L"pdh.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!pdh) return 0;
    const auto open = reinterpret_cast<decltype(&PdhOpenQueryW)>(GetProcAddress(pdh, "PdhOpenQueryW"));
    const auto add = reinterpret_cast<decltype(&PdhAddEnglishCounterW)>(GetProcAddress(pdh, "PdhAddEnglishCounterW"));
    const auto collect = reinterpret_cast<decltype(&PdhCollectQueryData)>(GetProcAddress(pdh, "PdhCollectQueryData"));
    const auto value = reinterpret_cast<decltype(&PdhGetFormattedCounterValue)>(GetProcAddress(pdh, "PdhGetFormattedCounterValue"));
    const auto close = reinterpret_cast<decltype(&PdhCloseQuery)>(GetProcAddress(pdh, "PdhCloseQuery"));
    uint64_t used = 0;
    PDH_HQUERY query = nullptr;
    if (open && add && collect && value && close && open(nullptr, 0, &query) == ERROR_SUCCESS) {
        uint32_t low = 0, high = 0;
        std::memcpy(&low, luid, 4);
        std::memcpy(&high, luid + 4, 4);
        wchar_t path[128];
        std::swprintf(path, 128, L"\\GPU Adapter Memory(luid_0x%08X_0x%08X_phys_0)\\Dedicated Usage", high, low);
        PDH_HCOUNTER counter = nullptr;
        if (add(query, path, 0, &counter) == ERROR_SUCCESS) {
            const auto read = [&]() -> uint64_t {
                PDH_FMT_COUNTERVALUE now{};
                if (collect(query) != ERROR_SUCCESS || value(counter, PDH_FMT_LARGE, nullptr, &now) != ERROR_SUCCESS || now.largeValue < 0) return 0;
                return uint64_t(now.largeValue);
            };
            used = read();
            // A program that has just ended may still be giving its memory back: as long as it shrinks, wait, at most two seconds.
            for (int i = 0; used && i < 20; ++i) {
                Sleep(100);
                const uint64_t next = read();
                if (!next) break;
                const bool falling = next + (uint64_t(16) << 20) < used;
                used = next;
                if (!falling) break;
            }
        }
        close(query);
    }
    FreeLibrary(pdh);
    return used;
}
#else
inline uint64_t card_in_use(const uint8_t (&)[8]) { return 0; }
#endif
