// The GPU replay's switches (QE_*), resolved in one place when the replay is created (Nyx review 01, change C, step 5).
//
// Review 03 counted 83 distinct QE_ names passed to getenv in layer_replay.cpp. This first part takes the reads that
// sat outside GpuLayerReplay::create, with one exception: QE_READ_THREADS keeps its own resolver (read_settings.hpp)
// and is still read at the first file read (Impl::read_pool), since that is when its threads start (Nyx review 05).
// The reads moved here are:
// - the function-local statics in the decode, window, attention and prompt paths;
// - the reads at first use: the adaptive tier's staging, the prompt path's speculative slots, the stream priority;
// - the one read on every prompt (QE_VERIFY_CACHE).
// The replay reads them from here instead.
//
// Each field keeps its switch's own parse, as written where it was read:
// - "first character": QE_X=0 turns it off, any other value turns it on;
// - "number": std::atoi, so =00 is off and =x is off;
// - some fields have a missing value that means on, others off.
// The tests check every field against the expression it replaces (tests/unit/test_replay_settings.cpp).
//
// The values are read once, at create. Before the move they were read at first use. That is the same value: the
// environment does not change after the settings file is applied (engine/settings.hpp), which happens before the
// model loads. Nothing in the engine sets a QE_ variable later.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <functional>
#include <string>

#include "model/prompt_memory.hpp"

namespace qe::model {

struct ReplaySettings {
    // QE_STREAM_HIGH=1 (a number; default off): the replay's streams at the highest priority
    bool stream_high = false;
    // QE_COMMIT_FULL_SKIP=1 (first character '1'; default off)
    bool commit_full_skip = false;
    // QE_ADAPT_STAGE (default 96, 1 to 512): the adaptive tier's page-locked staging, in blobs
    int adapt_stage = 96;
    // Zeus review 10's fusions: on by default in the Qwen4 model area (kZeus10Default), opt-in elsewhere; =0 off
    bool sh_gcomb = false;     // QE_SH_GCOMB: the window's shared-expert gate in the combine
    bool gdn_convab = false;   // QE_GDN_CONVAB: GDN conv and a/b in one launch
    bool idx_pair = false;     // QE_IDX_PAIR: the indexer's k and q projections in one launch
    bool qsa_qfuse = false;    // QE_QSA_QFUSE: the QSA gate and its q8_1 image in one launch
    // on unless =0 (first character)
    bool t1_pend = true;          // QE_T1_PEND
    bool t1_launch_cap = true;    // QE_T1_LAUNCH_CAP
    bool win_launch_cap = true;   // QE_WIN_LAUNCH_CAP
    bool resident_fast = true;    // QE_RESIDENT_FAST
    bool win_full = true;         // QE_WIN_FULL
    bool win_whole = true;        // QE_WIN_WHOLE
    bool win_front = true;        // QE_WIN_FRONT: a full window's embedding and layer 0 in a graph of their own
    bool ple_early = true;        // QE_PLE_EARLY: a decode step's PLE rows are asked for as soon as its tokens are known
    bool win_one = true;          // QE_WIN_ONE: a step of one token as one graph (with QE_WIN_FRONT, two), as the longer ones are
    // QE_SPLIT_AHEAD: a decode step of a model split between card and processor is queued whole, where the processor computes
    // every expert the card lacks (--pcie-frac 0) and holds them all in RAM (step_gates.hpp)
    bool split_ahead = true;
    bool host_core_first = false;   // QE_HOST_CORE=first: the host thread on the first core even if the workers leave another one free
    bool gdn_qfuse = true;        // QE_GDN_QFUSE
    bool t1_skipw = true;         // QE_T1_SKIPW
    bool graph_last = true;       // QE_GRAPH_LAST
    bool win_fast = true;         // QE_WIN_FAST
    // Capturing multiple layers requires the resident path without a host-side router wait.
    bool window_graphs_allowed() const { return win_whole && win_fast; }
    bool win_sh_pair = true;      // QE_WIN_SH_PAIR
    bool fast_tail = true;        // QE_FAST_TAIL
    // QE_SH_PAIR1=1 (first character '1'; default off; measured neutral)
    bool sh_pair1 = false;
    // QE_TRELLIS_FAST (on unless =0): a trellis layer whose every expert is in VRAM is planned on the device and takes
    // the resident fast path (model/trellis_expert.hpp trellis_dev_run)
    bool trellis_fast = true;
    // diagnostics
    bool row_override = false;      // QE_EXPERT_F64 or QE_REPLAY_FLIP set at all: rows computed away from the plan
    bool expert_f64 = false;        // QE_EXPERT_F64 (a number other than 0): every routed expert in float64
    bool has_replay_flip = false;   // QE_REPLAY_FLIP=<layer>:<pos>:<expert>:<kind>
    std::string replay_flip;
    bool has_replay_debug = false;  // QE_REPLAY_DEBUG=<layer>:<pos>
    std::string replay_debug;
    int verify_cache = 0;           // QE_VERIFY_CACHE (a number): 1 checks the cache before each read, 2 also fails it
    // QE_LOAN_FAIL_TEST (a number; diagnostic): the first cache loan fails after its copies are queued, as if its table
    // update (1) or its synchronization (2) had failed, so the unwind (Impl::loan_unwind) can be run on purpose
    int loan_fail_test = 0;
    // the batched prompt read (model/prompt_memory.hpp)
    bool depth_auto = false, prompt_fixed = false;
    size_t prompt_keep_free = (size_t) 1024 << 20;   // QE_PROMPT_KEEP_FREE_MIB
    size_t prompt_loan_cap = (size_t) 4096 << 20;    // QE_PROMPT_LOAN_MIB
    bool prompt_alias = true;          // QE_PROMPT_ALIAS (a number; default on)
    int prompt_spec = 64;              // QE_PROMPT_SPEC (default 64, 0 to 256): speculative staging slots
    bool prompt_gather_group = true;   // QE_PROMPT_GATHER_GROUP (a number; default on)
    bool ple_ahead = true;             // QE_PLE_AHEAD (0 = off): a prompt chunk's per-token table rows are asked for one chunk ahead
    int qsa_tiles = 1;                 // QE_QSA_TILES: 1 scores a prompt's context blocks in tiles (qsa_tiles.hpp), 0 with strata's kernel,
                                       // shadow (2) with both: strata's scores are used and the tiles' are compared with them
    // QE_PROMPT_KEEP_TOKENS (a number; 0 never): the buffers of a read in chunks of up to this many tokens stay for the next read
    // (1,024: about 370 MiB on Qwen4-35B-A3B). Making and freeing them takes 10 to 20 ms on Windows, a short message's read 150 to 350.
    int prompt_keep_tokens = 1024;

    const char* replay_flip_or_null() const { return has_replay_flip ? replay_flip.c_str() : nullptr; }
    const char* replay_debug_or_null() const { return has_replay_debug ? replay_debug.c_str() : nullptr; }

    // get(name) is getenv in the engine and a table in the tests; zeus10_default is the model area's kZeus10Default
    static ReplaySettings from(const std::function<const char*(const char*)>& get, bool zeus10_default) {
        auto first_not_0 = [&](const char* n, bool missing) { const char* v = get(n); return v ? v[0] != '0' : missing; };
        auto first_is_1 = [&](const char* n) { const char* v = get(n); return v != nullptr && v[0] == '1'; };
        auto number_on = [&](const char* n, bool missing) { const char* v = get(n); return v ? std::atoi(v) != 0 : missing; };
        auto clamped = [&](const char* n, int lo, int hi, int missing) {
            const char* v = get(n);
            return v ? std::max(lo, std::min(hi, std::atoi(v))) : missing;
        };
        ReplaySettings s;
        s.stream_high = number_on("QE_STREAM_HIGH", false);
        s.commit_full_skip = first_is_1("QE_COMMIT_FULL_SKIP");
        s.adapt_stage = clamped("QE_ADAPT_STAGE", 1, 512, 96);
        s.sh_gcomb = first_not_0("QE_SH_GCOMB", zeus10_default);
        s.gdn_convab = first_not_0("QE_GDN_CONVAB", zeus10_default);
        s.idx_pair = first_not_0("QE_IDX_PAIR", zeus10_default);
        s.qsa_qfuse = first_not_0("QE_QSA_QFUSE", zeus10_default);
        s.t1_pend = first_not_0("QE_T1_PEND", true);
        s.t1_launch_cap = first_not_0("QE_T1_LAUNCH_CAP", true);
        s.win_launch_cap = first_not_0("QE_WIN_LAUNCH_CAP", true);
        s.resident_fast = first_not_0("QE_RESIDENT_FAST", true);
        s.win_full = first_not_0("QE_WIN_FULL", true);
        s.win_whole = first_not_0("QE_WIN_WHOLE", true);
        s.win_front = first_not_0("QE_WIN_FRONT", true);
        s.ple_early = first_not_0("QE_PLE_EARLY", true);
        s.win_one = first_not_0("QE_WIN_ONE", true);
        s.split_ahead = first_not_0("QE_SPLIT_AHEAD", true);
        if (const char* v = get("QE_HOST_CORE")) s.host_core_first = std::string(v) == "first";
        s.gdn_qfuse = first_not_0("QE_GDN_QFUSE", true);
        s.t1_skipw = first_not_0("QE_T1_SKIPW", true);
        s.graph_last = first_not_0("QE_GRAPH_LAST", true);
        s.win_fast = first_not_0("QE_WIN_FAST", true);
        s.win_sh_pair = first_not_0("QE_WIN_SH_PAIR", true);
        s.fast_tail = first_not_0("QE_FAST_TAIL", true);
        s.sh_pair1 = first_is_1("QE_SH_PAIR1");
        s.trellis_fast = first_not_0("QE_TRELLIS_FAST", true);
        const char* f64 = get("QE_EXPERT_F64");
        const char* flip = get("QE_REPLAY_FLIP");
        s.row_override = f64 != nullptr || flip != nullptr;
        s.expert_f64 = f64 != nullptr && std::atoi(f64) != 0;
        s.has_replay_flip = flip != nullptr;
        if (flip != nullptr) s.replay_flip = flip;
        if (const char* d = get("QE_REPLAY_DEBUG")) {
            s.has_replay_debug = true;
            s.replay_debug = d;
        }
        if (const char* v = get("QE_VERIFY_CACHE")) s.verify_cache = std::atoi(v);
        if (const char* v = get("QE_LOAN_FAIL_TEST")) s.loan_fail_test = std::atoi(v);
        s.prompt_keep_free = prompt_keep_free_from(get("QE_PROMPT_KEEP_FREE_MIB"));
        s.depth_auto = first_is_1("QE_DEPTH_AUTO");
        s.prompt_fixed = get("QE_PROMPT_CHUNK") != nullptr;
        s.prompt_loan_cap = prompt_loan_cap_from(get("QE_PROMPT_LOAN_MIB"));
        s.prompt_alias = number_on("QE_PROMPT_ALIAS", true);
        s.prompt_spec = clamped("QE_PROMPT_SPEC", 0, 256, 64);
        s.ple_ahead = first_not_0("QE_PLE_AHEAD", true);
        if (const char* v = get("QE_QSA_TILES"); v != nullptr && *v != 0) s.qsa_tiles = std::string(v) == "shadow" ? 2 : v[0] != '0';
        if (const char* v = get("QE_PROMPT_KEEP_TOKENS")) s.prompt_keep_tokens = std::atoi(v);
        s.prompt_gather_group = number_on("QE_PROMPT_GATHER_GROUP", true);
        return s;
    }
};

}  // namespace qe::model
