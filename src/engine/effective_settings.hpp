// src/engine/effective_settings.hpp - what the model backend actually runs with, resolved once from the command line
// and the environment, so its own setup and its INFO report read the same values (Nyx review 01, finding 2: INFO
// echoed --kv fp16 while the replay keeps int8 K/V, and reported a zero conversation cache while the backend kept
// six checkpoints in 3072 MiB). Device-independent and unit-tested (tests/unit/test_effective_settings.cpp).
//
// Extraction only: the values and their parsing are the backend's as they were (atoi, the same clamps, DFlash 2
// turning checkpoints off). Command-line values the backend does not act on stay unused and are named in `notes`,
// as are retired switches that the environment still sets.
#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "engine/protocol.hpp"

namespace qe::effective {

using Env = std::function<const char*(const char*)>;   // std::getenv in the engine, a table in tests

// The conversation checkpoints (model_backend.cpp): saved states a later request can resume from.
struct ConversationCache {
    size_t checkpoints = 6;          // QE_CONV_CHECKPOINTS (0: off; 0 with --dflash2, whose ring is not saved)
    int64_t min_tokens = 512;        // QE_CONV_CHECKPOINT_MIN: the shortest prefix worth one (at least 1)
    int64_t park_cells = 32768;      // QE_CONV_PARK_CELLS
    int64_t root_token = 248045;     // QE_CONV_ROOT_TOKEN
    int64_t cache_mib = 3072;        // QE_CONV_CACHE_MIB: their pinned host memory in all
};

struct Settings {
    std::string kv = "int8";         // the replay always keeps int8 K/V (byte codes and per-row scales)
    ConversationCache conv;
    std::vector<std::string> notes;  // requested values this backend does not use, printed at start
};

Settings resolve(const protocol::EngineArgs& a, const Env& env);

}  // namespace qe::effective
