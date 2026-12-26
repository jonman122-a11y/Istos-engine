// Pieces of a mapped file asked for before they are touched. Pages touched one after another each wait for the drive; asked for
// in one call, the system reads them side by side. Only hints: what is not there yet is read when it is touched.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace any {

struct Piece { const uint8_t* at; size_t bytes; };

inline void fetch(const std::vector<Piece>& pieces) {
    if (pieces.empty()) return;
#ifdef _WIN32
    std::vector<WIN32_MEMORY_RANGE_ENTRY> ranges;
    for (const auto& p : pieces) ranges.push_back({const_cast<uint8_t*>(p.at), p.bytes});
    PrefetchVirtualMemory(GetCurrentProcess(), ranges.size(), ranges.data(), 0);
#else
    const uintptr_t page = uintptr_t(sysconf(_SC_PAGESIZE));
    for (const auto& p : pieces) {
        const uintptr_t from = uintptr_t(p.at) / page * page;
        madvise(reinterpret_cast<void*>(from), uintptr_t(p.at) + p.bytes - from, MADV_WILLNEED);
    }
#endif
}

// The whole pages of a piece that was copied to where it is used leave the working set; read again, they come from the file cache or the file.
inline void let_go(const Piece& p) {
#ifdef _WIN32
    const uintptr_t page = 4096;
#else
    const uintptr_t page = uintptr_t(sysconf(_SC_PAGESIZE));
#endif
    const uintptr_t from = (uintptr_t(p.at) + page - 1) / page * page, to = (uintptr_t(p.at) + p.bytes) / page * page;
    if (to <= from) return;
#ifdef _WIN32
    VirtualUnlock(reinterpret_cast<void*>(from), to - from);   // of pages that are not locked, this only does that
#else
    madvise(reinterpret_cast<void*>(from), to - from, MADV_DONTNEED);
#endif
}

}  // namespace any
