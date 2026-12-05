// See device_plan.hpp.
#include "model/device_plan.hpp"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace qe::model {

namespace {

__global__ void plan_cache_hits_kernel(const int32_t* __restrict__ ids, int n, int K, const unsigned long long* __restrict__ tab,
                                       unsigned long long* grp_ptr, int32_t* grp_start, int32_t* ent_dst, int32_t* ent_tok,
                                       int32_t* n_groups) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    int groups = 0, ents = 0;
    for (int i = 0; i < n; ++i) {
        const int e = ids[i];
        const unsigned long long p = tab[e];
        if (p == 0ull) continue;
        bool first = true;
        for (int j = 0; j < i; ++j)
            if (ids[j] == e) { first = false; break; }
        if (!first) continue;
        grp_ptr[groups] = p;
        grp_start[groups] = ents;
        ++groups;
        for (int j = i; j < n; ++j)
            if (ids[j] == e) { ent_dst[ents] = j; ent_tok[ents] = j / K; ++ents; }
    }
    grp_start[groups] = ents;
    *n_groups = groups;
}

}  // namespace

void plan_cache_hits(const int32_t* ids, int n, int K, const unsigned long long* tab, unsigned long long* grp_ptr,
                     int32_t* grp_start, int32_t* ent_dst, int32_t* ent_tok, int32_t* n_groups, void* stream) {
    plan_cache_hits_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(ids, n, K, tab, grp_ptr, grp_start, ent_dst, ent_tok, n_groups);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("plan_cache_hits launch: ") + cudaGetErrorString(e));
}

}  // namespace qe::model
