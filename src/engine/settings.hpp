// src/engine/settings.hpp - the owner's engine settings file (istos-settings.json), applied when a serve starts.
//
// The engine's switches are environment variables (QE_*). The settings file holds the owner's choices for them, so a
// switch can be turned on or off without editing a launcher.
//
//   {"engine": {"QE_X": 1, ...},                        every binary
//    "models": {"Flash-Next": {...}, "Qwen4-35B-A3B": {...}}}
//
// Section keys under "models" are the area names (model_area.cpp).
// A model's own value wins over "engine". Values: string, number (as written) or true/false ("1"/"0"); null or a
// missing key means the built-in default. Only names starting with QE_ are accepted.
//
// An environment variable that is already set wins over the file: benchmarks and launchers that set a switch
// explicitly keep it. QE_SETTINGS=<path> reads another file; QE_SETTINGS=none (or 0, off) reads none, so a
// measurement can run on the built-in defaults plus only what it sets. Default path, beside every engine binary's
// folder: <exe folder>\..\settings\istos-settings.json. A missing default file is not an error; a file that does not
// parse is reported on stderr and ignored (the engine starts on its defaults).
//
// Applied after the model-area handover (a handed-over child applies its own model's section) and before the model
// loads. One stderr line says what was applied and what the environment kept.
#pragma once
#include <functional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace qe::settings {

struct Plan {
    std::vector<std::pair<std::string, std::string>> set;    // to apply: name, value
    std::vector<std::pair<std::string, std::string>> kept;   // in the file, but already set in the environment
    std::vector<std::string> refused;                        // names that are not QE_*, or values of another type
    std::string error;                                       // a parse error: nothing is applied
};

/// What the file text means for this area, given the current environment (`get` returns nullptr when unset).
Plan plan(std::string_view text, const std::string& area, const std::function<const char*(const char*)>& get);

/// Reads the settings file (see above) and applies it for `area`. Prints one stderr line. Returns the plan.
Plan apply(const std::string& area);

}  // namespace qe::settings
