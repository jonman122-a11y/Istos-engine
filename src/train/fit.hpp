// M7 fit: the trainer's adapter fit (flash_compact_deep.fit_level_deep) in the engine. A rank-k SRLORA01 branch on
// the residual after `level` (y = x + (x A^T) B^T on the flattened 10240-wide rows), layers level+1..47 and the head
// frozen, objective ce(train row's answer span) + kl_weight x KL(base || model) on a preserve row's span, where base
// is the model's log-softmax with the starting adapter (B = 0: no branch). One Adam step per (train, preserve) pair,
// torch defaults. The schedule (which rows, in which order) comes from the caller, so a run can follow the trainer's
// numpy permutation exactly.
#pragma once
#include <memory>
#include <string>
#include <vector>

#include "train/common.hpp"
#include "train/ops_layer.hpp"

namespace qe::train {

struct FitRow {
    std::string id;
    std::vector<float> residual;   // [T, 4, 2560]: the engine's residual after `level`
    int T = 0, lo = 0, n = 0;      // scored rows lo..lo+n-1 (prefix - 1, answer_count)
    std::vector<int32_t> targets;  // [n]: tokens[1:][lo:lo+n]
};

struct FitStepLog {
    std::string train, preserve;
    float ce = 0, kl = 0, ms = 0;
};

class Fitter {
public:
    Fitter(const PackedStore& store, int level, int rank);
    ~Fitter();
    // Dense matrices of every layer decoded once (keep_decoded) or per pass.
    // expert_cache_bytes: budget of the decoded-expert cache (0: off); head_cache: keep the decoded output matrix
    // (about 2.5 GB). Neither changes a result, they skip repeated decodes.
    // pin_bytes: row residuals page-locked in place up to this many bytes (0: none), for faster uploads. A pinned
    // row's residual must stay alive and unmoved (no resize) until the Fitter is destroyed.
    bool init(const std::vector<float>& a0, bool keep_decoded, std::string& err, size_t expert_cache_bytes = 0,
              bool head_cache = false, size_t pin_bytes = 0);
    // The base log-probs of a preserve row (the model with the current adapter, normally before any step).
    bool base(const FitRow& row, std::string& err);
    // One optimizer step on a train row and a preserve row (whose base must exist); preserve null: ce only
    // (E5's timing step).
    bool step(const FitRow& train, const FitRow* preserve, double lr, float kl_weight, FitStepLog& log,
              std::string& err);
    bool adapter(std::vector<float>& a, std::vector<float>& b, std::string& err) const;
    int steps() const;

private:
    struct Impl;
    std::unique_ptr<Impl> m_;
};

}  // namespace qe::train
