// The model backend's effective settings (src/engine/effective_settings.*): one resolution for its setup and its INFO
// report (Nyx review 01, finding 2). The parsing is the backend's as it was; flags it ignores are named, not applied.
#include <map>
#include <string>

#include "engine/effective_settings.hpp"
#include "qe_test.hpp"

using qe::effective::resolve;
using qe::effective::Settings;
using qe::protocol::EngineArgs;

namespace {
qe::effective::Env table(std::map<std::string, std::string> vars) {
    return [vars](const char* name) -> const char* {
        const auto it = vars.find(name);
        return it == vars.end() ? nullptr : it->second.c_str();
    };
}
bool has_note(const Settings& s, const std::string& part) {
    for (const auto& n : s.notes)
        if (n.find(part) != std::string::npos) return true;
    return false;
}
}  // namespace

TEST(effective_defaults_and_kv) {
    EngineArgs a;   // kv defaults to Strata's fp16
    const Settings s = resolve(a, table({}));
    CHECK(s.kv == "int8");
    CHECK(s.conv.checkpoints == 6);
    CHECK(s.conv.min_tokens == 512);
    CHECK(s.conv.park_cells == 32768);
    CHECK(s.conv.root_token == 248045);
    CHECK(s.conv.cache_mib == 3072);
    CHECK(has_note(s, "--kv fp16 is not used"));
    a.kv = "int8";
    CHECK(resolve(a, table({})).notes.empty());
}

TEST(effective_environment_overrides) {
    EngineArgs a;
    a.kv = "int8";
    const Settings s = resolve(a, table({{"QE_CONV_CHECKPOINTS", "2"}, {"QE_CONV_CHECKPOINT_MIN", "100"},
                                         {"QE_CONV_PARK_CELLS", "10"}, {"QE_CONV_ROOT_TOKEN", "5"},
                                         {"QE_CONV_CACHE_MIB", "512"}}));
    CHECK(s.conv.checkpoints == 2);
    CHECK(s.conv.min_tokens == 100);
    CHECK(s.conv.park_cells == 10);
    CHECK(s.conv.root_token == 5);
    CHECK(s.conv.cache_mib == 512);
    CHECK(s.notes.empty());
}

TEST(effective_malformed_values_keep_the_old_parsing) {
    EngineArgs a;
    a.kv = "int8";
    const Settings s = resolve(a, table({{"QE_CONV_CHECKPOINTS", "abc"}, {"QE_CONV_CHECKPOINT_MIN", "0"},
                                         {"QE_CONV_PARK_CELLS", "-1"}, {"QE_CONV_CACHE_MIB", "-5"}}));
    CHECK(s.conv.checkpoints == 0);    // atoi("abc") = 0: off, as before
    CHECK(s.conv.min_tokens == 1);     // clamped to at least 1
    CHECK(s.conv.park_cells == 0);
    CHECK(s.conv.cache_mib == 0);
}

TEST(effective_dflash2_turns_checkpoints_off) {
    EngineArgs a;
    a.kv = "int8";
    a.dflash2_dir = "fixtures/draft";
    CHECK(resolve(a, table({{"QE_CONV_CHECKPOINTS", "4"}})).conv.checkpoints == 0);
}

TEST(effective_ignored_conversation_flags_are_named_not_applied) {
    EngineArgs a;
    a.kv = "int8";
    a.conversation_cache_mib = 1024;
    a.conversation_cache_slots = 3;
    a.conversation_cache_min_tokens = 64;
    const Settings s = resolve(a, table({}));
    CHECK(s.conv.cache_mib == 3072);   // unchanged: the flags stay dormant
    CHECK(s.conv.checkpoints == 6);
    CHECK(s.conv.min_tokens == 512);
    CHECK(has_note(s, "--conversation-cache-mib 1024 is not used"));
    CHECK(has_note(s, "QE_CONV_CACHE_MIB (now 3072)"));
    CHECK(has_note(s, "--conversation-cache-slots 3"));
    CHECK(has_note(s, "--conversation-cache-min-tokens 64"));
}

TEST(effective_an_explicit_zero_is_named_not_mistaken_for_omitted) {
    EngineArgs a;
    a.kv = "int8";
    CHECK(resolve(a, table({})).notes.empty());   // the flags not given (-1): nothing to name
    a.conversation_cache_slots = 0;                // given as 0: six checkpoints stay on, and startup says so
    const Settings s = resolve(a, table({}));
    CHECK(s.conv.checkpoints == 6);
    CHECK(has_note(s, "--conversation-cache-slots 0 is not used: this engine takes QE_CONV_CHECKPOINTS (now 6)"));
    CHECK(qe::protocol::parse_engine_args({"--conversation-cache-slots", "0"}).args.conversation_cache_slots == 0);
    CHECK(qe::protocol::parse_engine_args({}).args.conversation_cache_slots == -1);
}

TEST(effective_retired_switches_are_named_when_set) {
    EngineArgs a;
    a.kv = "int8";
    // the live Qwen4 config still sets three folded switches; an experiment might set one to 0 or a parked one to 1
    const Settings s = resolve(a, table({{"QE_SHARED_EARLY", "0"}, {"QE_DEV_SAMPLE", "1"}, {"QE_SUFFIX_DRAFT", "1"},
                                         {"QE_ADAPT_MAX", "40"}, {"QE_LOOKAHEAD", "1"}}));
    CHECK(has_note(s, "QE_SHARED_EARLY=0 has no effect: the switch is folded into the only path"));
    CHECK(has_note(s, "QE_DEV_SAMPLE=1 has no effect: the switch is folded"));
    CHECK(has_note(s, "QE_SUFFIX_DRAFT=1 has no effect: the switch is parked"));
    CHECK(has_note(s, "QE_ADAPT_MAX=40 has no effect: the switch is parked"));
    CHECK(!has_note(s, "QE_LOOKAHEAD"));   // a live switch is not named
    CHECK(s.notes.size() == 4);
}
