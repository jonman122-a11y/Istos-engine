// src/engine/model_area.hpp - model areas: one engine binary per model shape, chosen automatically.
//
// The kernels fix the model's dimensions at compile time (vendor/strata/include/strata/core/geometry.hpp,
// kCompiledGeometry), so each supported model is its own build of the same sources: the Flash-Next area
// (istos.exe, the default build) and the Qwen4-35B-A3B area (istos-qwen4.exe, built with
// QE_MODEL_QWEN4_35B; its own code sits behind that macro or under src/areas/qwen4/).  A serve started with any
// area's binary reads the model file's geometry first; when it belongs to another area, this process starts that
// area's binary beside it with the same command line and standard handles, waits, and exits with its code.
// Docs: docs/MODEL_AREAS.md.
#pragma once
#include <string>

namespace qe::area {

struct Area {
    const char* name;   // for messages and logs
    const char* exe;    // file name beside the running binary
};

/// The area this binary was built for.
const Area& compiled();

/// Reads the geometry of `native_gguf` (first shard) and decides where the model runs.
///   returns -1: this binary runs it (or the file cannot be read: the normal load reports that error);
///   returns >= 0: another area's binary ran it, with this exit code.
/// On a model no area supports, or a missing area binary, prints why and returns 1 (a start failure).
int hand_over_if_needed(const std::string& native_gguf);

}  // namespace qe::area
