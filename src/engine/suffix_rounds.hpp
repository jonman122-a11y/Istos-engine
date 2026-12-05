// Prompt lookup (the suffix drafter) beside the MTP drafts: Strata's per-round choice between the MTP's window and a
// lookup window, on Strata's own SuffixDrafter and DraftPolicy (vendor/strata/src/spec, unmodified).
//
// Reference: Strata generate.cpp, the serial verify loop (speed-v2 78c1fda0, lines 12565-12605 and 12700-12760):
//   - the drafter holds the request's prompt, then every token the verify windows commit;
//   - each round after the first: propose up to S - 1 tokens (S = the verify-window cap, --spec + 2 with the suffix
//     drafter on); a proposal counts only if its first token equals the MTP's first draft (with the MTP on);
//     DraftPolicy::choose(T_mtp, k, match) then says whether a lookup window of t tokens replaces the MTP window;
//   - after the round (not the first, not at an end token): DraftPolicy::observe(lookup, T, accepted, match, round ms),
//     the round timed from before the forward pass to after the next drafts.
// The policy lives as long as the engine process (Strata: "learned over the whole process"); the drafter is reset
// per request. Drafting changes which tokens are verified, never the output: picks decide what is kept.
//
// Not wired into serving: the decode loop's use of this module (QE_SUFFIX_DRAFT=1 with --suffix-draft > 0) is parked
// in parked/QE_SUFFIX_DRAFT.patch (it changed greedy output and measured flat). The module and enabled() stay, with
// their unit tests (tests/unit/test_suffix_rounds.cpp), so the patch can re-wire it unchanged.
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "strata/spec/draft_policy.hpp"
#include "strata/spec/suffix_drafter.hpp"

namespace qe::engine {

class SuffixRounds {
public:
    /// min_match: --suffix-draft (Strata's default 3); window: the verify-window cap S; capacity: tokens the drafter
    /// can index (Strata: --max-context + 4096).
    SuffixRounds(int min_match, int window, int64_t capacity);

    /// QE_SUFFIX_DRAFT=1 and --suffix-draft > 0 and a lookup window can be longer than the MTP's.
    static bool enabled(int suffix_draft, int window, int mtp_spec);

    /// A new request: the drafter holds its prompt.
    void begin(const int32_t* ids, int64_t n);
    /// Committed tokens (the ones the request emits), in order.
    void commit(const int32_t* tokens, int n);

    struct Round {
        bool lookup = false;   // the window holds lookup drafts instead of the MTP's
        int t = 1;             // the window's size (1 + drafts)
        int match = 0;         // the lookup proposal's match length (0 = none)
    };
    /// Before a round that is not the request's first: the MTP's window t_mtp after its --spec-min-p cut, its drafts
    /// mtp_drafts[0..n_drafts-1] (mtp_drafts[0] is compared even when the cut left t_mtp = 1, as in Strata), mtp_on whether
    /// the MTP drafts at all. Writes the lookup drafts to out[0..t-2] when it takes the lookup window.
    Round choose(int t_mtp, const int32_t* mtp_drafts, int n_drafts, bool mtp_on, int32_t* out);
    /// After the round: its choice, the drafts accepted, the round's time.
    void observe(const Round& r, int accepted, double round_ms);

    int64_t windows = 0, drafts = 0, accepted = 0;   // lookup windows taken, their drafts, the drafts kept

private:
    int window_;
    strata::spec::SuffixDrafter sfx_;
    strata::spec::DraftPolicy policy_;
    std::vector<int32_t> buf_;
};

}  // namespace qe::engine
