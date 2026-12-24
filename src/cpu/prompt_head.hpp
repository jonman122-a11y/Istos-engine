#pragma once

#include <string_view>
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace qe::cpu {
// Keep the original graph for short or resumed requests. A long, uncached
// prefill consumes no logits until the final batch. Decode always needs them.
constexpr bool needs_head(bool last_only, int tokens, int end) {
    return !last_only || tokens < 96 || end >= tokens;
}
static_assert(needs_head(true, 95, 16) && needs_head(true, 96, 96));
static_assert(!needs_head(true, 96, 80) && needs_head(false, 128, 64));

inline bool last_head_enabled() {
#if defined(_WIN32) && !defined(ISTOS_VULKAN) && !defined(ISTOS_LAPTOP_SPLIT)
    char mode[8]{};
    return GetEnvironmentVariableA("ISTOS_CPU_PROMPT_HEAD", mode, sizeof(mode)) == 4 &&
           std::string_view(mode) == "last";
#else
    return false;
#endif
}
} // namespace qe::cpu
