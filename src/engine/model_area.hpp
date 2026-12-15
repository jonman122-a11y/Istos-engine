// src/engine/model_area.hpp - model areas: one engine binary per model shape, chosen automatically.
//
// The kernels fix the model's dimensions at compile time (vendor/strata/include/strata/core/geometry.hpp,
// kCompiledGeometry), so each supported model is its own build of the same sources: the Flash-Next area
// (istos.exe, the default build) and the Qwen4-35B-A3B area (istos-qwen4.exe, built with
// QE_MODEL_QWEN4_35B; its own code sits behind that macro).  A serve started with any
// area's binary reads the model file's geometry first; when it belongs to another area, this process starts that
// area's binary beside it with the same command line and standard handles, waits, and exits with its code.
// Docs: docs/MODEL_AREAS.md.
#pragma once
#include <functional>
#include <string>

namespace strata::core { struct ModelGeometry; }

namespace qe::area {

struct Area {
    const char* name;   // for messages and logs
    const char* exe;    // file name beside the running binary
};

/// The area this binary was built for.
const Area& compiled();

/// Where the model runs. The decision is its own field, never read from the exit code's sign: a child that dies with
/// a Windows status such as 0xC0000005 is negative as an int, and must not let this binary load the model itself
/// (Nyx review 01, finding 5).
struct Handover {
    enum class Kind { Local, Delegated, Failed };
    Kind kind = Kind::Local;
    int exit_code = 0;   // Delegated: the child's exit code, all 32 bits kept; Failed: 1 (a start failure)
};

/// The text areas, in this order everywhere: Flash-Next (istos.exe, the default build) and Qwen4-35B-A3B
/// (istos-qwen4.exe, QE_MODEL_QWEN4_35B; CMakeLists.txt names that output).
inline constexpr int kFlashNextArea = 0, kQwen4Area = 1;

/// This binary's area, as one of the indices above.
int compiled_index();

/// Where a model runs, decided from what its first GGUF shard declares. Pure (no files, no processes), so every area
/// is unit-tested against every shape (Nyx review 01, finding 5).
struct Choice {
    enum class Kind { Here, Sibling, None };
    Kind kind = Kind::Here;
    Area area{nullptr, nullptr};   // Sibling: the area whose binary runs the model
    std::string why;               // None: the first key that differs from the deciding area's shape
};

/// `arch`: general.architecture ("" when absent); deepseek41 runs in its own binary (istos-deepseek.exe) whatever the
/// geometry. `geometry`: the file's shape, or nullptr when it could not be read (the normal load then names the
/// problem, so the model stays Here). `compiled`: the deciding binary's area (kFlashNextArea or kQwen4Area).
Choice choose_area(const std::string& arch, const strata::core::ModelGeometry* geometry, int compiled);

/// The outcome of running another area's binary, from the Windows calls' results (pure, so it is unit-tested):
/// Delegated with the child's code only when it started, resumed, was waited for and reported a code; else Failed.
Handover child_outcome(bool started, bool resumed, bool waited, bool got_code, unsigned long code);

/// The steps of handing over to a started, still suspended child. run_sibling passes the Windows calls; tests pass
/// stubs, so the order and the refusals are checked without a process (Nyx review 03).
struct ChildOps {
    std::function<bool()> contain;                    // a kill-on-close job: created, limited and the child assigned
    std::function<bool()> resume;
    std::function<bool()> wait;                       // until the child exits
    std::function<bool(unsigned long&)> exit_code;
    std::function<void()> terminate;
};

/// Resumes the child only inside its kill-on-close job, so stopping this binary stops it too (docs/MODEL_AREAS.md):
/// when containment fails it is terminated before it ever runs, and the start fails. A child that cannot be resumed
/// or waited for is terminated too. Returns child_outcome's verdict.
Handover hand_over_to(const ChildOps& ops);

/// Reads the geometry of `native_gguf` (first shard) and decides where the model runs.
///   Local: this binary runs it (or the file cannot be read: the normal load reports that error);
///   Delegated: another area's binary ran it, and exit_code is its exit code;
///   Failed: a model no area supports, a missing area binary, or a child that could not be started or waited for
///   (printed; exit_code 1).
Handover hand_over_if_needed(const std::string& native_gguf);

}  // namespace qe::area
