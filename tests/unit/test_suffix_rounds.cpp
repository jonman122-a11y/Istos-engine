// SuffixRounds (src/engine/suffix_rounds.*) against Strata's serve loop on scripted token streams.
//
// The matcher and the policy are Strata's own files (vendor/strata/src/spec; their own tests run as
// qe_strata_suffix_drafter_test and qe_strata_draft_policy_test). This checks the engine's use of them: a literal
// transcription of generate.cpp's serial verify loop (78c1fda0, lines 12565-12605, 12700-12760) on independent
// SuffixDrafter and DraftPolicy instances, driven round by round beside SuffixRounds over the same streams, must take
// the same window every round.
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <vector>

#include "engine/suffix_rounds.hpp"
#include "qe_test.hpp"

using qe::engine::SuffixRounds;

namespace {

void set_env(const char* k, const char* v) {
#ifdef _WIN32
    _putenv_s(k, v);
#else
    if (*v) setenv(k, v, 1); else unsetenv(k);
#endif
}

// generate.cpp, transcribed: the drafter and policy as Strata's serve loop holds them
struct StrataRef {
    int S;
    strata::spec::SuffixDrafter sfx;
    strata::spec::DraftPolicy policy;
    std::vector<int32_t> sbuf;
    StrataRef(int suffix_draft, int S_, size_t cap) : S(S_), sfx(std::max(1, suffix_draft), 64, cap), policy(S_), sbuf((size_t) S_, 0) {}
    // returns T, from_sfx, sfx_match; window drafts in win[1..T-1]
    int round(int T, const int32_t* drafts, bool use_mtp, bool& from_sfx, int& sfx_match, int32_t* win) {
        from_sfx = false;
        sfx_match = 0;
        const int k = sfx.propose(S - 1, sbuf.data());
        sfx_match = sfx.last_match();
        if (k > 0 && (!use_mtp || sbuf[0] == drafts[0])) {
            const strata::spec::DraftPolicy::Pick pk = policy.choose(T, k, sfx_match);
            if (pk.lookup) { T = pk.t; from_sfx = true; }
        }
        for (int i = 1; i < T; ++i) win[i] = from_sfx ? sbuf[(size_t) i - 1] : drafts[i - 1];
        return T;
    }
};

struct Stats { int rounds = 0, lookup = 0, mismatch = 0, accepted = 0; };

// Drive both over `text` (the true continuation after `prompt`). The "MTP" drafts the next truth tokens for its
// first `mtp_good` drafts and a wrong token after that; the verify keeps drafts while they equal the truth.
Stats drive(const std::vector<int32_t>& prompt, const std::vector<int32_t>& text, int mtp_good, int S, int mtp_spec) {
    Stats st;
    StrataRef ref(3, S, prompt.size() + text.size() + 4096);
    SuffixRounds sr(3, S, (int64_t) (prompt.size() + text.size() + 4096));
    ref.sfx.reset();
    ref.sfx.append(prompt.data(), prompt.size());
    sr.begin(prompt.data(), (int64_t) prompt.size());
    size_t pos = 0;                                   // text[pos] is the next token to produce
    // the first window (the prompt's last token) commits text[0]
    ref.sfx.append(text[0]);
    sr.commit(&text[0], 1);
    pos = 1;
    while (pos + 1 < text.size()) {
        int32_t drafts[8] = {};
        for (int i = 0; i < 7; ++i) {
            const size_t q = pos + (size_t) i;
            drafts[i] = q < text.size() ? (i < mtp_good ? text[q] : -7 - i) : -1;
        }
        const int T_mtp = mtp_spec;                   // no min-p cut in this script
        bool from_sfx = false;
        int match = 0;
        int32_t win_ref[8] = {}, win_sr[8] = {};
        const int T_ref = ref.round(T_mtp, drafts, true, from_sfx, match, win_ref);
        int32_t out[8] = {};
        const SuffixRounds::Round r = sr.choose(T_mtp, drafts, 7, true, out);
        for (int i = 1; i < r.t; ++i) win_sr[i] = r.lookup ? out[i - 1] : drafts[i - 1];
        bool same = r.t == T_ref && r.lookup == from_sfx && r.match == match;
        for (int i = 1; i < T_ref && same; ++i) same = win_ref[i] == win_sr[i];
        st.mismatch += !same;
        st.lookup += r.lookup;
        CHECK(r.t >= 1 && r.t <= S);
        // verify: window[i] for i >= 1 is kept while it equals the truth at pos + i - 1
        int a = 0;
        while (a < T_ref - 1 && pos + (size_t) a < text.size() && win_ref[a + 1] == text[pos + (size_t) a]) ++a;
        // commit a + 1 tokens (the kept drafts and the model's own next token)
        const int n = (int) std::min<size_t>((size_t) a + 1, text.size() - pos);
        ref.sfx.append(&text[pos], (size_t) n);
        sr.commit(&text[pos], n);
        const double ms = 10.0 + 2.0 * T_ref;         // a round costs more with more rows
        ref.policy.observe(from_sfx, T_ref, a, match, ms);
        sr.observe(r, a, ms);
        st.accepted += a;
        pos += (size_t) n;
        ++st.rounds;
    }
    return st;
}

std::vector<int32_t> seq(int from, int n) {
    std::vector<int32_t> v;
    for (int i = 0; i < n; ++i) v.push_back(from + i);
    return v;
}

}  // namespace

TEST(suffix_rounds_off_by_default) {
    set_env("QE_SUFFIX_DRAFT", "");
    CHECK(!SuffixRounds::enabled(3, 6, 4));
    set_env("QE_SUFFIX_DRAFT", "0");
    CHECK(!SuffixRounds::enabled(3, 6, 4));
    set_env("QE_SUFFIX_DRAFT", "1");
    CHECK(SuffixRounds::enabled(3, 6, 4));            // the live config: --spec 4, window 6, --suffix-draft 3
    CHECK(!SuffixRounds::enabled(0, 6, 4));           // --suffix-draft 0
    CHECK(!SuffixRounds::enabled(3, 4, 4));           // no room for a longer lookup window
    set_env("QE_SUFFIX_DRAFT", "");
}

TEST(suffix_rounds_periodic_proposal_runs_into_the_suffix) {
    // history 1 2 3 4 5 1 2 3: the trigram (1 2 3) ended at position 2, so the proposal is what followed it, read on
    // into the current suffix (Strata's periodic-text rule): 4 5 1 2 3
    SuffixRounds sr(3, 8, 64);
    const std::vector<int32_t> h = {1, 2, 3, 4, 5, 1, 2, 3};
    sr.begin(h.data(), (int64_t) h.size());
    strata::spec::SuffixDrafter d(3, 64, 64);
    d.append(h.data(), h.size());
    int32_t want[8] = {};
    const int k = d.propose(7, want);
    CHECK(k == 5 && want[0] == 4 && want[1] == 5 && want[2] == 1 && want[3] == 2 && want[4] == 3);
    CHECK(d.last_match() == 3);
}

TEST(suffix_rounds_follow_strata_on_a_repeated_block) {
    // a prompt holding a 40-token block; the answer quotes it twice with a small edit (code edits, refactors)
    std::vector<int32_t> block = seq(100, 40), prompt = seq(1, 20);
    prompt.insert(prompt.end(), block.begin(), block.end());
    std::vector<int32_t> text = seq(500, 5);
    text.insert(text.end(), block.begin(), block.end());
    text.push_back(999);
    text.insert(text.end(), block.begin(), block.begin() + 30);
    const Stats st = drive(prompt, text, 1, 6, 4);
    CHECK(st.mismatch == 0);
    CHECK(st.lookup > 0);                             // the quoted block is drafted by lookup
    CHECK(st.accepted > st.rounds);                   // more than one draft kept per round on average
}

TEST(suffix_rounds_follow_strata_without_repeats) {
    const Stats st = drive(seq(1, 50), seq(1000, 80), 2, 6, 4);
    CHECK(st.mismatch == 0);
    CHECK(st.lookup == 0);                            // nothing repeats: the MTP's windows only
}

TEST(suffix_rounds_follow_strata_when_the_mtp_disagrees) {
    // the block repeats, but the MTP's first draft is always wrong: lookup is never considered (generate.cpp requires
    // the lookup's first token to equal the MTP's first draft)
    std::vector<int32_t> block = seq(300, 30), prompt = block;
    std::vector<int32_t> text = block;
    const Stats st = drive(prompt, text, 0, 6, 4);
    CHECK(st.mismatch == 0);
    CHECK(st.lookup == 0);
}
