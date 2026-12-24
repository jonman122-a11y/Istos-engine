#pragma once
#include <cstddef>
#include <cstdint>
#include <limits>

namespace qe::cpu::ws {
constexpr size_t MiB = 1024u * 1024u;
constexpr size_t floor_bytes = 3072 * MiB;
#ifdef ISTOS_LIMITED_WS
constexpr size_t ceiling_bytes = 7168 * MiB;
#else
constexpr size_t ceiling_bytes = 8192 * MiB;
#endif
// Research policy for the verified 8 GiB hard cap. The smaller admission
// fallbacks still use only the ordinary free-memory regulator.
constexpr size_t expert_cap_bytes = 8192 * MiB;
constexpr size_t expert_trigger_bytes = 7936 * MiB;
// Only offer targeted relief on the approach to the active free-RAM
// reserve. Leave the lower band entirely to the ordinary regulator.
inline bool expert_pressure(double available_gib, double floor_gib) {
    return floor_gib > 0 && available_gib > floor_gib && available_gib <= floor_gib + 1.0;
}
constexpr uint64_t expert_idle_positions = 12;

inline bool cold_expert(uint64_t last, uint64_t position) {
    return last && last <= position && position - last >= expert_idle_positions;
}

inline size_t cold_run(const uint64_t* stamps, size_t limit, uint64_t position) {
    size_t length = 0;
    while (length < limit && cold_expert(stamps[length], position)) ++length;
    return length;
}

struct PageRange {
    uintptr_t begin = 0;
    size_t bytes = 0;
};

// Only discard whole pages contained in the range. Its boundary pages may
// include experts that just ran or another tensor in the mapped file.
inline PageRange interior_pages(uintptr_t base, size_t bytes, size_t page) {
    if (!page || !bytes || bytes > std::numeric_limits<uintptr_t>::max() - base) return {};
    const auto end = base + bytes;
    const auto remainder = base % page;
    const auto skip = remainder ? page - remainder : 0;
    if (skip >= bytes) return {};
    const auto first = base + skip;
    const auto last = end - end % page;
    return last > first ? PageRange{first, last - first} : PageRange{};
}

struct Limits {
    size_t minimum;
    size_t maximum;
    bool hard;
};
inline bool valid(const Limits& l) {
    return l.minimum > 0 && l.minimum <= l.maximum;
}
inline bool enforced(const Limits& l, size_t requested) {
    return valid(l) && l.hard && l.maximum >= floor_bytes && l.maximum <= requested;
}
// Do not raise a pre-existing hard cap or ask for a larger minimum.
// A failed write is never proof of enforcement. An uncertain readback stops admission.
template<class Read, class Write>
size_t admit(Read read, Write write) {
    Limits initial{};
    if (!read(initial) || !valid(initial)) return 0;
    if (initial.hard && initial.maximum <= ceiling_bytes)
        return enforced(initial, ceiling_bytes) ? initial.maximum : 0;
    constexpr size_t attempts[] = {ceiling_bytes, 6144 * MiB, 4096 * MiB, floor_bytes};
    for (auto maximum : attempts) {
        if (maximum < initial.minimum || !write(initial.minimum, maximum)) continue;
        Limits effective{};
        if (!read(effective) || !enforced(effective, maximum)) return 0;
        return effective.maximum;
    }
    return 0;
}
} // namespace qe::cpu::ws
