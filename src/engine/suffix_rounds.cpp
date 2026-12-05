// See suffix_rounds.hpp.
#include "engine/suffix_rounds.hpp"

#include <algorithm>
#include <cstdlib>

namespace qe::engine {

SuffixRounds::SuffixRounds(int min_match, int window, int64_t capacity)
    : window_(std::clamp(window, 1, strata::spec::DraftPolicy::kMaxT)),
      sfx_(std::max(1, min_match), 64, (size_t) std::max<int64_t>(capacity, 16)),   // Strata: (max(1, N), 64, ctx+4096)
      policy_(window_),
      buf_((size_t) window_, 0) {}

bool SuffixRounds::enabled(int suffix_draft, int window, int mtp_spec) {
    const char* v = std::getenv("QE_SUFFIX_DRAFT");
    return v != nullptr && std::atoi(v) != 0 && suffix_draft > 0 && window > std::max(1, mtp_spec);
}

void SuffixRounds::begin(const int32_t* ids, int64_t n) {
    sfx_.reset();
    sfx_.append(ids, (size_t) n);
}

void SuffixRounds::commit(const int32_t* tokens, int n) {
    if (n > 0) sfx_.append(tokens, (size_t) n);
}

SuffixRounds::Round SuffixRounds::choose(int t_mtp, const int32_t* mtp_drafts, int n_drafts, bool mtp_on, int32_t* out) {
    Round r;
    r.t = t_mtp;
    const int k = sfx_.propose(window_ - 1, buf_.data());
    r.match = sfx_.last_match();
    // generate.cpp: a lookup proposal is considered only where the MTP's own first guess agrees
    if (k > 0 && (!mtp_on || (n_drafts >= 1 && buf_[0] == mtp_drafts[0]))) {
        const strata::spec::DraftPolicy::Pick pk = policy_.choose(t_mtp, k, r.match);
        if (pk.lookup) {
            r.lookup = true;
            r.t = pk.t;
            for (int i = 0; i + 1 < r.t; ++i) out[i] = buf_[(size_t) i];
        }
    }
    return r;
}

void SuffixRounds::observe(const Round& r, int accepted_n, double round_ms) {
    policy_.observe(r.lookup, r.t, accepted_n, r.match, round_ms);
    if (r.lookup) {
        ++windows;
        drafts += r.t - 1;
        accepted += accepted_n;
    }
}

}  // namespace qe::engine
