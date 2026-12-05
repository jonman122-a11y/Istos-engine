// Tuning file (design section 6): measured settings for one hardware/model/engine combination.
// Flat JSON object of strings, numbers and booleans, so it stays readable and diffable. The key fields identify
// the combination; a mismatch on any of them means "re-probe", never "reuse".
#pragma once
#include <map>
#include <optional>
#include <string>
#include <variant>

namespace qe {

using TuningValue = std::variant<bool, double, std::string>;

struct TuningFile {
    std::map<std::string, TuningValue> values;

    // Identity of the combination this file was measured on.
    static constexpr const char* kKeyFields[] = {"gpu_uuid", "gpu_name", "driver", "cuda_runtime",
                                                 "model_sha256", "ram_total_bytes", "engine_version"};

    std::optional<double> number(const std::string& k) const;
    std::optional<std::string> text(const std::string& k) const;
    std::optional<bool> flag(const std::string& k) const;

    // True when every key field is present in both files and equal.
    bool same_combination(const TuningFile& other) const;

    std::string to_json() const;
    // Parses a flat JSON object; returns nullopt with err on anything else (nested values are refused).
    static std::optional<TuningFile> from_json(const std::string& text, std::string& err);
};

}  // namespace qe
