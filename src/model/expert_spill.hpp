#pragma once

#include "model/depth_policy.hpp"

namespace qe::model {

// Masks use layer/expert order, matching the device allocator's carving order.
// slot_bytes and host_bytes are raw sizes. The device allocator aligns slots
// to 256 bytes and HostStore aligns payloads to 64. The caller reserves physical
// RAM separately for HostStore's allocation chunks and other runtime memory.
inline bool fit_spill(std::vector<uint8_t>& gpu, std::vector<uint8_t>& ram,
                      const std::vector<int32_t>& rank, const std::vector<size_t>& slot_bytes,
                      const std::vector<size_t>& host_bytes, size_t granule,
                      size_t gpu_room, size_t host_room) {
    const size_t count = gpu.size();
    if (!count || !granule || count > (std::numeric_limits<int32_t>::max)() ||
        ram.size() != count || rank.size() != count || slot_bytes.size() != count ||
        host_bytes.size() != count) return false;

    // A partial profile repeats its unranked sentinel on file-tier entries.
    // No GPU or RAM candidate can share a rank.
    std::vector<size_t> by_rank(count, count);
    bool host_fits = true;
    size_t host_left = host_room;
    for (size_t i = 0; i < count; ++i) {
        if (gpu[i] > 1 || ram[i] > 1 || (gpu[i] && ram[i]) || rank[i] < 0 ||
            static_cast<size_t>(rank[i]) >= count || !slot_bytes[i] || !host_bytes[i] ||
            slot_bytes[i] > PromptDepthPolicy::impossible - 255 ||
            host_bytes[i] > PromptDepthPolicy::impossible - 63) return false;

        const auto r = static_cast<size_t>(rank[i]);
        const size_t previous = by_rank[r];
        if (previous == count) by_rank[r] = i;
        else if (gpu[i] || ram[i] || gpu[previous] || ram[previous]) return false;

        if (ram[i]) {
            const size_t bytes = (host_bytes[i] + 63) & ~size_t(63);
            if (bytes > host_left) host_fits = false;
            else host_left -= bytes;
        }
    }

    auto fitted_gpu = gpu;
    const size_t kept = PromptDepthPolicy::fit_experts(fitted_gpu, rank, slot_bytes, granule, gpu_room);
    if (!kept || kept == PromptDepthPolicy::impossible) return false;
    if (fitted_gpu == gpu && host_fits) return true;

    // Preserve the original candidate set. Demoted GPU and original RAM
    // candidates compete in rank order. Remaining candidates use model files.
    std::vector<uint8_t> fitted_ram(count, 0);
    host_left = host_room;
    for (const size_t i : by_rank) {
        if (i == count || fitted_gpu[i] || (!gpu[i] && !ram[i])) continue;
        const size_t bytes = (host_bytes[i] + 63) & ~size_t(63);
        if (bytes > host_left) continue;
        fitted_ram[i] = 1;
        host_left -= bytes;
    }
    gpu.swap(fitted_gpu);
    ram.swap(fitted_ram);
    return true;
}

}  // namespace qe::model
