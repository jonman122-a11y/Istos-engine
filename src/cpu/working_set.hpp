#pragma once
#include <cstddef>

namespace qe::cpu::ws {
constexpr size_t MiB = 1024u * 1024u;
constexpr size_t floor_bytes = 3072 * MiB;
#ifdef ISTOS_LIMITED_WS
constexpr size_t ceiling_bytes = 7168 * MiB;
#else
constexpr size_t ceiling_bytes = 8192 * MiB;
#endif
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
