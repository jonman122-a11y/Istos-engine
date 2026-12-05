// The cache's share of a window's expert plan, made on the device from the router's ids (no host round trip).
#pragma once

#include <cstdint>

namespace qe::model {

// For the n = T * K routed entries in `ids` (the router's top-K per token, token-major): every distinct expert whose
// cache pointer tab[e] is set becomes a group, in order of first routing, with all its entries (ent_dst = the entry's
// index, ent_tok = index / K) - the same groups and order the host makes for the cache's experts. Writes grp_ptr,
// grp_start (groups + 1 values), ent_dst, ent_tok and the group count. One thread: n is at most kMaxWindow * K.
void plan_cache_hits(const int32_t* ids, int n, int K, const unsigned long long* tab, unsigned long long* grp_ptr,
                     int32_t* grp_start, int32_t* ent_dst, int32_t* ent_tok, int32_t* n_groups, void* stream);

}  // namespace qe::model
