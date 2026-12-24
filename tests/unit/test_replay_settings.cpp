// The replay's switches resolved in one place (src/model/replay_settings.hpp; Nyx review 01, change C, step 5).
// - Every field is checked against the expression it replaces in layer_replay.cpp (as at ce3dcaa).
// - Each switch is tried unset, empty, and with the forms the old parses tell apart (first character against number).
// - Both model-area defaults of Zeus review 10's fusions are tried.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

#include "model/replay_settings.hpp"
#include "qe_test.hpp"

using qe::model::ReplaySettings;

namespace {

// one case's environment: names to values (a missing name is unset)
struct Env {
    std::map<std::string, std::string> v;
    const char* operator()(const char* k) const {
        const auto it = v.find(k);
        return it == v.end() ? nullptr : it->second.c_str();
    }
};

ReplaySettings make(const Env& e, bool zeus10) {
    return ReplaySettings::from([&](const char* k) { return e(k); }, zeus10);
}

const std::vector<const char*> kValues = {nullptr, "", "0", "1", "2", "00", "01", "10", "x", "-1", " 1", "true", "600"};

// the replaced expressions, as written where each switch was read
bool old_first_not_0(const char* v) { return !(v && v[0] == '0'); }
bool old_zeus10(const char* v, bool d) { return v ? v[0] != '0' : d; }
bool old_first_is_1(const char* v) { return v && v[0] == '1'; }
bool old_number_default_on(const char* v) { return v == nullptr || std::atoi(v) != 0; }
bool old_stream_high(const char* v) { return !(v == nullptr || std::atoi(v) == 0); }
int old_adapt_stage(const char* v) { return v ? std::max(1, std::min(512, std::atoi(v))) : 96; }
int old_prompt_spec(const char* v) { return v ? std::max(0, std::min(256, std::atoi(v))) : 64; }

enum Kind { FirstNot0, Zeus10, FirstIs1, NumberDefaultOn, StreamHigh };

struct Flag {
    const char* name;
    bool ReplaySettings::*field;
    Kind kind;
};

bool want(Kind k, const char* v, bool zeus10) {
    switch (k) {
        case FirstNot0: return old_first_not_0(v);
        case Zeus10: return old_zeus10(v, zeus10);
        case FirstIs1: return old_first_is_1(v);
        case NumberDefaultOn: return old_number_default_on(v);
        case StreamHigh: return old_stream_high(v);
    }
    return false;
}

}  // namespace

TEST(replay_settings_defaults_with_nothing_set) {
    for (bool zeus10 : {false, true}) {
        const ReplaySettings s = make(Env{}, zeus10);
        CHECK(!s.stream_high && !s.commit_full_skip && s.adapt_stage == 96);
        CHECK(s.sh_gcomb == zeus10 && s.gdn_convab == zeus10 && s.idx_pair == zeus10 && s.qsa_qfuse == zeus10);
        CHECK(s.t1_pend && s.t1_launch_cap && s.win_launch_cap && s.resident_fast && s.win_full && s.win_whole && s.win_front);
        CHECK(s.gdn_qfuse && s.t1_skipw && s.graph_last && s.win_fast && s.win_sh_pair && s.fast_tail);
        CHECK(s.win_one && s.ple_early && s.split_ahead && !s.host_core_first);
        CHECK(!s.sh_pair1 && s.trellis_fast && !s.row_override && !s.expert_f64 && s.verify_cache == 0 && s.loan_fail_test == 0);
        CHECK(s.replay_flip_or_null() == nullptr && s.replay_debug_or_null() == nullptr);
        CHECK(s.prompt_keep_free == ((size_t) 1024 << 20) && s.prompt_loan_cap == ((size_t) 4096 << 20));
        CHECK(s.prompt_alias && s.prompt_spec == 64 && s.prompt_gather_group && s.ple_ahead);
        CHECK(s.qsa_tiles == 1 && s.prompt_keep_tokens == 1024);
    }
    CHECK(make(Env{{{"QE_QSA_TILES", "0"}, {"QE_PROMPT_KEEP_TOKENS", "0"}}}, false).qsa_tiles == 0);
    CHECK(make(Env{{{"QE_QSA_TILES", "shadow"}}}, false).qsa_tiles == 2 && make(Env{{{"QE_QSA_TILES", ""}}}, false).qsa_tiles == 1);
    CHECK(make(Env{{{"QE_PROMPT_KEEP_TOKENS", "0"}}}, false).prompt_keep_tokens == 0);
    CHECK(make(Env{{{"QE_HOST_CORE", "first"}}}, false).host_core_first && !make(Env{{{"QE_HOST_CORE", "last"}}}, false).host_core_first);
}

TEST(replay_settings_each_switch_parses_as_the_expression_it_replaces) {
    const Flag flags[] = {
        {"QE_STREAM_HIGH", &ReplaySettings::stream_high, StreamHigh},
        {"QE_COMMIT_FULL_SKIP", &ReplaySettings::commit_full_skip, FirstIs1},
        {"QE_SH_GCOMB", &ReplaySettings::sh_gcomb, Zeus10},
        {"QE_GDN_CONVAB", &ReplaySettings::gdn_convab, Zeus10},
        {"QE_IDX_PAIR", &ReplaySettings::idx_pair, Zeus10},
        {"QE_QSA_QFUSE", &ReplaySettings::qsa_qfuse, Zeus10},
        {"QE_T1_PEND", &ReplaySettings::t1_pend, FirstNot0},
        {"QE_T1_LAUNCH_CAP", &ReplaySettings::t1_launch_cap, FirstNot0},
        {"QE_WIN_LAUNCH_CAP", &ReplaySettings::win_launch_cap, FirstNot0},
        {"QE_RESIDENT_FAST", &ReplaySettings::resident_fast, FirstNot0},
        {"QE_WIN_FULL", &ReplaySettings::win_full, FirstNot0},
        {"QE_WIN_FRONT", &ReplaySettings::win_front, FirstNot0},
        {"QE_WIN_WHOLE", &ReplaySettings::win_whole, FirstNot0},
        {"QE_WIN_ONE", &ReplaySettings::win_one, FirstNot0},
        {"QE_PLE_EARLY", &ReplaySettings::ple_early, FirstNot0},
        {"QE_SPLIT_AHEAD", &ReplaySettings::split_ahead, FirstNot0},
        {"QE_GDN_QFUSE", &ReplaySettings::gdn_qfuse, FirstNot0},
        {"QE_T1_SKIPW", &ReplaySettings::t1_skipw, FirstNot0},
        {"QE_GRAPH_LAST", &ReplaySettings::graph_last, FirstNot0},
        {"QE_WIN_FAST", &ReplaySettings::win_fast, FirstNot0},
        {"QE_WIN_SH_PAIR", &ReplaySettings::win_sh_pair, FirstNot0},
        {"QE_FAST_TAIL", &ReplaySettings::fast_tail, FirstNot0},
        {"QE_SH_PAIR1", &ReplaySettings::sh_pair1, FirstIs1},
        {"QE_TRELLIS_FAST", &ReplaySettings::trellis_fast, FirstNot0},
        {"QE_PROMPT_ALIAS", &ReplaySettings::prompt_alias, NumberDefaultOn},
        {"QE_PROMPT_GATHER_GROUP", &ReplaySettings::prompt_gather_group, NumberDefaultOn},
        {"QE_PLE_AHEAD", &ReplaySettings::ple_ahead, FirstNot0},
    };
    int bad = 0;
    for (bool zeus10 : {false, true})
        for (const Flag& f : flags)
            for (const char* v : kValues) {
                Env e;
                if (v != nullptr) e.v[f.name] = v;
                const ReplaySettings s = make(e, zeus10);
                if (s.*(f.field) != want(f.kind, v, zeus10)) {
                    std::printf("  %s=%s (Zeus 10 default %d): %d\n", f.name, v ? v : "(unset)", zeus10 ? 1 : 0, s.*(f.field) ? 1 : 0);
                    ++bad;
                }
            }
    CHECK(bad == 0);
}

TEST(replay_settings_numbers_parse_and_clamp_as_before) {
    int bad = 0;
    for (const char* v : kValues) {
        Env e;
        if (v != nullptr) {
            e.v["QE_ADAPT_STAGE"] = v;
            e.v["QE_PROMPT_SPEC"] = v;
            e.v["QE_VERIFY_CACHE"] = v;
            e.v["QE_PROMPT_KEEP_FREE_MIB"] = v;
            e.v["QE_PROMPT_LOAN_MIB"] = v;
            e.v["QE_LOAN_FAIL_TEST"] = v;
        }
        const ReplaySettings s = make(e, true);
        bad += s.adapt_stage != old_adapt_stage(v);
        bad += s.prompt_spec != old_prompt_spec(v);
        // the old prompt_begin tested "set and atoi != 0", then "atoi >= 2"
        bad += (s.verify_cache != 0) != (v != nullptr && std::atoi(v) != 0);
        bad += (s.verify_cache >= 2) != (v != nullptr && std::atoi(v) >= 2);
        bad += s.prompt_keep_free != qe::model::prompt_keep_free_from(v);
        bad += s.prompt_loan_cap != qe::model::prompt_loan_cap_from(v);
        bad += s.loan_fail_test != (v != nullptr ? std::atoi(v) : 0);
    }
    CHECK(bad == 0);
    CHECK(make(Env{{{"QE_ADAPT_STAGE", "600"}}}, true).adapt_stage == 512);
    CHECK(make(Env{{{"QE_ADAPT_STAGE", "0"}}}, true).adapt_stage == 1);
    CHECK(make(Env{{{"QE_PROMPT_SPEC", "600"}}}, true).prompt_spec == 256);
    CHECK(make(Env{{{"QE_PROMPT_SPEC", "-1"}}}, true).prompt_spec == 0);
}

TEST(replay_settings_row_diagnostics) {
    // row_override: QE_EXPERT_F64 or QE_REPLAY_FLIP set at all; expert_f64: QE_EXPERT_F64 a number other than 0
    for (const char* f64 : {(const char*) nullptr, "", "0", "1", "2", "x"})
        for (const char* flip : {(const char*) nullptr, "", "3:10:5:2"}) {
            Env e;
            if (f64 != nullptr) e.v["QE_EXPERT_F64"] = f64;
            if (flip != nullptr) e.v["QE_REPLAY_FLIP"] = flip;
            const ReplaySettings s = make(e, true);
            CHECK(s.row_override == (f64 != nullptr || flip != nullptr));
            CHECK(s.expert_f64 == (f64 != nullptr && std::atoi(f64) != 0));
            CHECK(flip == nullptr ? s.replay_flip_or_null() == nullptr
                                  : s.replay_flip_or_null() != nullptr && std::string(s.replay_flip_or_null()) == flip);
        }
    const ReplaySettings d = make(Env{{{"QE_REPLAY_DEBUG", "7:120"}}}, false);
    CHECK(d.replay_debug_or_null() != nullptr && std::string(d.replay_debug_or_null()) == "7:120");
    CHECK(!d.row_override);   // QE_REPLAY_DEBUG prints the plan; it does not move rows
}
