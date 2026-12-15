// The cache's share of a window's expert plan, made on the device from the router's ids (no host round trip).
#pragma once

#include <cstdint>

namespace qe::model {

// For the n = T * K routed entries in `ids` (the router's top-K per token, token-major): every distinct expert whose
// cache pointer tab[e] is set becomes a group, in order of first routing, with all its entries (ent_dst = the entry's
// index, ent_tok = index / K) - the same groups and order the host makes for the cache's experts. Writes grp_ptr,
// grp_start (groups + 1 values), ent_dst, ent_tok and the group count. One thread per entry up to 256 entries
// (QE_PLAN_PAR=0, or more entries: the original single thread); n is at most kMaxWindow * K.
void plan_cache_hits(const int32_t* ids, int n, int K, const unsigned long long* tab, unsigned long long* grp_ptr,
                     int32_t* grp_start, int32_t* ent_dst, int32_t* ent_tok, int32_t* n_groups, void* stream);

// Kernel replacements for a decode graph's memset and device-to-host copy nodes. Those nodes cost about 30 us each on
// this Windows driver (Nsight, 2026-12-05: one of each per layer, the largest GPU idle of a Qwen4 token), a kernel
// node a few. zero_f32: p[0..n) = +0.0f. readback_mapped: x (nx floats) and ids (nid) into page-locked, mapped host
// memory through its device addresses (dx, did); visible to the host once the stream has passed this point.
void zero_f32(float* p, int64_t n, void* stream);
void readback_mapped(float* dx, const float* x, int nx, int32_t* did, const int32_t* ids, int nid, void* stream);
// Up to kMaxDevCopies device-to-device copies of 4-byte words in one kernel (for a graph's copy nodes, see above).
struct DevCopy { void* dst; const void* src; int64_t words; };
constexpr int kMaxDevCopies = 4;
void copy_words(const DevCopy* copies, int n, void* stream);

// Device-side acceptance (Athena's engine kernel comparison #1). accept_window: from the window's tokens `win` and
// the head's picks (T rows, any device-readable memory), the accepted count a (drafts kept while they equal the picks,
// cut at an end token or at row limit - 1), the commit counts {n_keep, n_keep - 1, pos0 + t or -1 for t < MT}, the
// picks copied to picks_dev, and {a, picks[0..T)} into mapped host memory. ple_restore: the PLE history after row a
// from its per-row snapshots when a + 1 < T. mtp_inputs: the draft layer's tokens (the picks), step and position
// tables (rows 0..T-1 at p + t, draft 0 at p + a, the chain at p + a + j) and its row record {a, 0}.
constexpr int kAcceptMaxT = 16;
void accept_window(const int32_t* win, const int32_t* picks, int T, int eos0, int eos1, int limit, int64_t pos0, int MT,
                   int32_t* commit_buf, int32_t* picks_dev, int32_t* host_out, int32_t* a_dev, void* stream);
void ple_restore(void* dst, const void* snap, int64_t bytes, const int32_t* a_dev, int T, void* stream);
void mtp_inputs(const int32_t* picks, const int32_t* a_dev, int T, int64_t p, int MT, int NH, int steps, int32_t* tok,
                int32_t* step, int32_t* pos, int32_t* row, void* stream);

}  // namespace qe::model
