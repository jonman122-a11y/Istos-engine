// src/engine/effective_settings.cpp - see effective_settings.hpp.
#include "engine/effective_settings.hpp"

#include <algorithm>
#include <cstdlib>

namespace qe::effective {

namespace {
// Switches this source no longer reads: folded into the only path, or retired.
// Setting one changes nothing, so a run that sets it (QE_SHARED_EARLY=0 to measure without it, say) is named.
struct Retired { const char* name; bool folded; };
constexpr Retired kRetired[] = {
    {"QE_TRELLIS_MULTI_THREADS", true},       {"QE_LOOKAHEAD_TRELLIS", true},
    {"QE_TRELLIS_SCALE_MAP", true},           {"QE_TRELLIS_TWOWORD", true},
    {"QE_PIN_PLAN", true},                    {"QE_SHARED_EARLY", true},
    {"QE_GDN_BATCH_COMMIT", true},            {"QE_DEV_SAMPLE", true},
    {"QE_TRELLIS_SLOT_SUM", false},           {"QE_PROMPT_SPEC_TRELLIS", false},
    {"QE_ADAPT_POLICY", false},               {"QE_ADAPT_MAX", false},
    {"QE_HOST_PICKS", false},                 {"QE_WS_TRIM_REWARM", false},
    {"QE_WS_REWARM_MARGIN_GIB", false},       {"QE_SUFFIX_DRAFT", false},
    {"QE_RESIDENCY_BY_SIZE", false},          {"QE_TRELLIS_COMPUTED", false},
    {"QE_TRELLIS_IDS_ONLY", false},           {"QE_SHARED_EARLY_TRELLIS", false},
    {"QE_PCIE_GU_FIRST", false},              {"QE_HOST_BACKING", false},
    {"QE_NATIVE_PLAN_ONE_COPY", false},       {"QE_PLE_EARLY", false},
    {"QE_FUSE_GDN_Q8", false},                {"QE_FUSE_READ_Q8", false},
};
}  // namespace

Settings resolve(const protocol::EngineArgs& a, const Env& env) {
    Settings s;
    if (a.kv != s.kv)
        s.notes.push_back("--kv " + a.kv + " is not used: this engine keeps its KV cache in int8 (QE_DEPTH_KV=f16: 16-bit floats)");
    ConversationCache& c = s.conv;
    // the backend's own parsing, unchanged (model_backend.cpp before this file)
    if (const char* v = env("QE_CONV_CHECKPOINTS")) c.checkpoints = (size_t) std::max(0, std::atoi(v));
    if (const char* v = env("QE_CONV_CHECKPOINT_MIN")) c.min_tokens = std::max(1, std::atoi(v));
    if (const char* v = env("QE_CONV_PARK_CELLS")) c.park_cells = std::max(0, std::atoi(v));
    if (const char* v = env("QE_CONV_ROOT_TOKEN")) c.root_token = std::atoi(v);
    if (const char* v = env("QE_CONV_CACHE_MIB")) c.cache_mib = std::max(0, std::atoi(v));
    // parked target snapshots exclude the DFlash2 sliding K/V ring; the live session may still continue
    if (!a.dflash2_dir.empty()) c.checkpoints = 0;
    const auto unused = [&](const char* flag, int64_t given, const char* env_name, int64_t now) {
        if (given >= 0)   // given at all, 0 included (-1: not given)
            s.notes.push_back(std::string(flag) + " " + std::to_string(given) + " is not used: this engine takes " +
                              env_name + " (now " + std::to_string(now) + ")");
    };
    unused("--conversation-cache-mib", a.conversation_cache_mib, "QE_CONV_CACHE_MIB", c.cache_mib);
    unused("--conversation-cache-slots", a.conversation_cache_slots, "QE_CONV_CHECKPOINTS", (int64_t) c.checkpoints);
    unused("--conversation-cache-min-tokens", a.conversation_cache_min_tokens, "QE_CONV_CHECKPOINT_MIN", c.min_tokens);
    for (const Retired& r : kRetired)
        if (const char* v = env(r.name))
            s.notes.push_back(std::string(r.name) + "=" + v + " has no effect: " +
                              (r.folded ? "the switch is folded into the only path" : "the switch is parked"));
    return s;
}

}  // namespace qe::effective
