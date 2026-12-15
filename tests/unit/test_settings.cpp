// The owner's settings file (src/engine/settings.*): engine section, then the model's own section; the environment
// wins; only QE_* names; null means the built-in default; a parse error applies nothing.
#include <string>

#include "engine/settings.hpp"
#include "qe_test.hpp"

namespace {
const char* none(const char*) { return nullptr; }
std::string value(const qe::settings::Plan& p, const std::string& k) {
    for (const auto& [n, v] : p.set) if (n == k) return v;
    return "<unset>";
}
}  // namespace

TEST(settings_model_section_overrides_engine_section) {
    const auto p = qe::settings::plan(
        R"({"engine": {"QE_A": 1, "QE_B": true}, "models": {"DeepSeek-V4.1-Flash": {"QE_A": "2", "QE_C": false}, "Flash-Next": {"QE_D": 5}}})",
        "DeepSeek-V4.1-Flash", none);
    CHECK(p.error.empty());
    CHECK(p.set.size() == 3);
    CHECK(value(p, "QE_A") == "2");
    CHECK(value(p, "QE_B") == "1");
    CHECK(value(p, "QE_C") == "0");
    CHECK(value(p, "QE_D") == "<unset>");   // another model's section
}

TEST(settings_environment_wins_and_is_reported) {
    const auto p = qe::settings::plan(R"({"engine": {"QE_A": 1, "QE_B": 2}})", "Flash-Next",
                                      [](const char* k) -> const char* { return std::string(k) == "QE_A" ? "9" : nullptr; });
    CHECK(p.set.size() == 1 && value(p, "QE_B") == "2");
    CHECK(p.kept.size() == 1 && p.kept[0].first == "QE_A" && p.kept[0].second == "9");
}

TEST(settings_null_restores_default_and_bad_names_are_refused) {
    const auto p = qe::settings::plan(
        R"({"engine": {"QE_A": 1, "PATH": "x", "QE_lower": 1, "QE_ARR": [1]}, "models": {"Flash-Next": {"QE_A": null}}})",
        "Flash-Next", none);
    CHECK(p.set.empty());
    CHECK(p.refused.size() == 3);
}

TEST(settings_parse_error_applies_nothing) {
    const auto p = qe::settings::plan(R"({"engine": {"QE_A": 1,)", "Flash-Next", none);
    CHECK(!p.error.empty());
    CHECK(p.set.empty());
    const auto q = qe::settings::plan(R"([1, 2])", "Flash-Next", none);
    CHECK(!q.error.empty());
}
