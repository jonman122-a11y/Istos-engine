// See device_plan.hpp.
#include "model/device_plan.hpp"

#include <cuda_runtime.h>

#include <cuda/atomic>

#include <algorithm>
#include <cstdlib>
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

// Ares review 72: the same plan with one thread per entry (n <= PAR_MAX). The single thread above read every tab entry
// and every earlier id from global memory one after another: about 9 us at one token and 35 us for a four-token
// window per layer (Nsight, MEASURED). Same groups, same order, same entries: entry i opens a group when its expert
// is cached and no earlier entry has it; group g's entries are its expert's entries in ascending index, and groups and
// entries are laid out in order of the opening entries (a prefix sum over the entry counts).
constexpr int PAR_MAX = 256;
__global__ void __launch_bounds__(PAR_MAX) plan_cache_hits_par_kernel(const int32_t* __restrict__ ids, int n, int K,
                                                                       const unsigned long long* __restrict__ tab,
                                                                       unsigned long long* grp_ptr, int32_t* grp_start,
                                                                       int32_t* ent_dst, int32_t* ent_tok, int32_t* n_groups) {
    __shared__ int32_t s_id[PAR_MAX];
    __shared__ int32_t s_cnt[PAR_MAX];   // entries of the group entry i opens (0: opens none)
    __shared__ int32_t s_g[PAR_MAX];     // groups opened before entry i
    __shared__ int32_t s_e[PAR_MAX];     // entries of the groups opened before entry i
    const int i = threadIdx.x;
    const int e = i < n ? ids[i] : -1;
    s_id[i] = e;
    const unsigned long long p = i < n ? tab[e] : 0ull;
    __syncthreads();
    int cnt = 0;
    if (p != 0ull) {
        bool first = true;
        for (int j = 0; j < i; ++j)
            if (s_id[j] == e) { first = false; break; }
        if (first)
            for (int j = i; j < n; ++j) cnt += s_id[j] == e;
    }
    s_cnt[i] = cnt;
    __syncthreads();
    if (i == 0) {   // n <= 256 shared-memory adds
        int g = 0, en = 0;
        for (int j = 0; j < n; ++j) {
            s_g[j] = g;
            s_e[j] = en;
            if (s_cnt[j] > 0) { ++g; en += s_cnt[j]; }
        }
        grp_start[g] = en;
        *n_groups = g;
    }
    __syncthreads();
    if (cnt > 0) {
        const int g = s_g[i];
        int en = s_e[i];
        grp_ptr[g] = p;
        grp_start[g] = en;
        for (int j = i; j < n; ++j)
            if (s_id[j] == e) { ent_dst[en] = j; ent_tok[en] = j / K; ++en; }
    }
}

__global__ void zero_f32_kernel(float* __restrict__ p, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) p[i] = 0.0f;
}

__global__ void readback_mapped_kernel(float* __restrict__ dx, const float* __restrict__ x, int nx, int32_t* __restrict__ did,
                                       const int32_t* __restrict__ ids, int nid) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < nx + nid; i += gridDim.x * blockDim.x) {
        if (i < nx) dx[i] = x[i];
        else did[i - nx] = ids[i - nx];
    }
}

struct DevCopies { DevCopy c[kMaxDevCopies]; int n; };

// one copy per grid row (static selection: no dynamically indexed parameter array), 16-byte words when aligned
__global__ void copy_words_kernel(DevCopies cp) {
    const int k = (int) blockIdx.y;
    if (k >= cp.n) return;
    DevCopy c;
    switch (k) {
        case 0: c = cp.c[0]; break;
        case 1: c = cp.c[1]; break;
        case 2: c = cp.c[2]; break;
        case 3: c = cp.c[3]; break;
        default: c = cp.c[4]; break;
    }
    uint32_t* __restrict__ d = (uint32_t*) c.dst;
    const uint32_t* __restrict__ s = (const uint32_t*) c.src;
    const int64_t w = c.words, stride = (int64_t) gridDim.x * blockDim.x, t0 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    int64_t done = 0;
    if ((((uintptr_t) d | (uintptr_t) s) & 15) == 0) {
        const int64_t w4 = w >> 2;
        uint4* __restrict__ d4 = (uint4*) d;
        const uint4* __restrict__ s4 = (const uint4*) s;
        for (int64_t i = t0; i < w4; i += stride) d4[i] = s4[i];
        done = w4 << 2;
    }
    for (int64_t i = done + t0; i < w; i += stride) d[i] = s[i];
}

__global__ void rows_from_host_kernel(const float4* __restrict__ rows, const int32_t* __restrict__ here, float4* __restrict__ parts,
                                      int n4) {
    const int e = (int) blockIdx.y, c = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= n4 || here[e] == 0) return;
    parts[(int64_t) e * n4 + c] = rows[(int64_t) e * n4 + c];
}

// The flags are read and written by the processor too: 4-byte loads and stores at system scope.
using HostFlag = cuda::atomic_ref<int32_t, cuda::thread_scope_system>;

__device__ __forceinline__ unsigned long long nanoseconds() {   // counts on in steps of 32 ns to 1 us, by driver
    unsigned long long t;
    asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
    return t;
}

// How long the card waits for the processor: a second by its timer, or this many clock cycles where they are over sooner. Windows
// takes a card away that has not answered for two seconds. Cycles alone are about a second on a 3090 at work and several
// at a low clock. What the timer shows on later cards NVIDIA leaves open (PTX ISA, %globaltimer), so it does not decide alone either.
constexpr long long kPatienceCycles = 1'800'000'000;
constexpr unsigned long long kPatienceNs = 1'000'000'000;

// One grid row per token. `rows` is not declared constant: the host writes it while this kernel runs. The sum is the vendored
// combine's: the first product rounded, then one fused multiply-add per expert in order, then the shared expert's row.
template <bool GATED>
__global__ void combine_when_ready_kernel(const float* __restrict__ parts, const float* rows, int32_t* ready, int32_t* late,
                                          int32_t* waited, const int32_t* __restrict__ ids, const unsigned long long* __restrict__ tab,
                                          const float* __restrict__ weights, const float* __restrict__ shared,
                                          const float* __restrict__ shared_gate, float* __restrict__ out, int n_embd, int K) {
    const int64_t tk = blockIdx.y, first = tk * K;
    unsigned missing = 0;
    for (int e = 0; e < K; ++e)
        if (tab[ids[first + e]] == 0ull) missing |= 1u << e;
    if (missing != 0) {
        if (threadIdx.x == 0 && HostFlag(*ready).load(cuda::memory_order_acquire) == 0) {
            const long long t0 = clock64();
            const unsigned long long ns0 = nanoseconds();
            if (HostFlag(*late).load(cuda::memory_order_relaxed) == 0)   // (else a layer before waited in vain: the step is lost)
                while (HostFlag(*ready).load(cuda::memory_order_acquire) == 0) {
                    const long long cycles = clock64() - t0;   // (the timer is asked only in a long wait; most take microseconds)
                    if (cycles <= kPatienceCycles / 16 || (cycles <= kPatienceCycles && nanoseconds() - ns0 <= kPatienceNs)) continue;
                    // asked again after the clock: another program may have had the card in between
                    if (HostFlag(*ready).load(cuda::memory_order_acquire) != 0) continue;
                    HostFlag(*late).store(1, cuda::memory_order_release);
                    break;
                }
            if (blockIdx.x == 0) HostFlag(waited[tk]).store((int32_t) (nanoseconds() - ns0), cuda::memory_order_relaxed);
        }
        __syncthreads();
    }
    const int64_t col = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= n_embd) return;
    float sum = 0.0f;
    for (int e = 0; e < K; ++e) {
        const float v = ((missing >> e) & 1u ? rows : parts)[(first + e) * n_embd + col], w = weights[first + e];
        sum = e == 0 ? v * w : fmaf(v, w, sum);
    }
    const float sh = shared[tk * n_embd + col];
    if (GATED) {
        const float g = __fdividef(1.0f, 1.0f + __expf(-shared_gate[tk]));
        sum += __fmul_rn(sh, g);
    } else {
        sum += sh;
    }
    out[tk * n_embd + col] = sum;
}

}  // namespace

void rows_from_host(const float* rows, const int32_t* here, float* parts, int n_embd, int entries, void* stream) {
    if (n_embd <= 0 || (n_embd & 3) != 0 || entries <= 0 || (((uintptr_t) rows | (uintptr_t) parts) & 15) != 0)
        throw std::runtime_error("rows_from_host: rows of whole, aligned groups of four values");
    rows_from_host_kernel<<<dim3((unsigned) (n_embd / 4 + 127) / 128, (unsigned) entries), 128, 0, (cudaStream_t) stream>>>(
        (const float4*) rows, here, (float4*) parts, n_embd / 4);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("rows_from_host launch: ") + cudaGetErrorString(e));
}


void combine_when_ready(const float* parts, const float* rows, int32_t* ready, int32_t* late, int32_t* waited, const int32_t* ids,
                        const unsigned long long* tab, const float* weights, const float* shared, const float* shared_gate,
                        float* out, int n_embd, int K, int n_tok, void* stream) {
    if (n_embd <= 0 || K < 1 || K > 15 || n_tok < 1) throw std::runtime_error("combine_when_ready: a width, 1..15 experts, tokens");
    const dim3 grid((unsigned) (n_embd + 255) / 256, (unsigned) n_tok);
    const auto kernel = shared_gate != nullptr ? combine_when_ready_kernel<true> : combine_when_ready_kernel<false>;
    kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(parts, rows, ready, late, waited, ids, tab, weights, shared, shared_gate, out, n_embd, K);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("combine_when_ready launch: ") + cudaGetErrorString(e));
}

void copy_words(const DevCopy* copies, int n, void* stream) {
    if (n <= 0) return;
    if (n > kMaxDevCopies) throw std::runtime_error("copy_words: too many copies");
    DevCopies cp{};
    int64_t most = 0;
    for (int k = 0; k < n; ++k) {
        cp.c[k] = copies[k];
        if (copies[k].words > most) most = copies[k].words;
    }
    cp.n = n;
    const int64_t blocks = (most / 4 + 255) / 256;
    const dim3 grid((unsigned) (blocks < 1 ? 1 : blocks < 256 ? blocks : 256), (unsigned) n);
    copy_words_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(cp);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("copy_words launch: ") + cudaGetErrorString(e));
}

void zero_f32(float* p, int64_t n, void* stream) {
    if (n <= 0) return;
    const int64_t blocks = (n + 255) / 256;
    zero_f32_kernel<<<(unsigned) (blocks < 1024 ? blocks : 1024), 256, 0, (cudaStream_t) stream>>>(p, n);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("zero_f32 launch: ") + cudaGetErrorString(e));
}

void readback_mapped(float* dx, const float* x, int nx, int32_t* did, const int32_t* ids, int nid, void* stream) {
    const int n = nx + nid;
    if (n <= 0) return;
    const int blocks = (n + 255) / 256;
    readback_mapped_kernel<<<blocks < 64 ? blocks : 64, 256, 0, (cudaStream_t) stream>>>(dx, x, nx, did, ids, nid);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("readback_mapped launch: ") + cudaGetErrorString(e));
}

void plan_cache_hits(const int32_t* ids, int n, int K, const unsigned long long* tab, unsigned long long* grp_ptr,
                     int32_t* grp_start, int32_t* ent_dst, int32_t* ent_tok, int32_t* n_groups, void* stream) {
    static const bool par = [] { const char* v = std::getenv("QE_PLAN_PAR"); return !(v && *v && std::atoi(v) == 0); }();
    if (par && n <= PAR_MAX)
        plan_cache_hits_par_kernel<<<1, PAR_MAX, 0, (cudaStream_t) stream>>>(ids, n, K, tab, grp_ptr, grp_start, ent_dst, ent_tok, n_groups);
    else
        plan_cache_hits_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(ids, n, K, tab, grp_ptr, grp_start, ent_dst, ent_tok, n_groups);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("plan_cache_hits launch: ") + cudaGetErrorString(e));
}

// ---- Device-side acceptance (Athena's engine kernel comparison #1): the window's accept count, the commit counts,
// the PLE history restore and the draft layer's inputs made on the device, so a drafted window waits once.
namespace {
__global__ void accept_window_kernel(const int32_t* win, const int32_t* picks, int T, int eos0, int eos1, int limit,
                                     long long pos0, int MT, int32_t* commit_buf, int32_t* picks_dev, int32_t* host_out,
                                     int32_t* a_dev) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int32_t pk[kAcceptMaxT];
    for (int t = 0; t < T; ++t) pk[t] = picks[t];
    // the backend's rule: drafts are kept while they equal the picks; nothing past an end token or the request's limit
    int a = 0;
    while (a < T - 1 && win[a + 1] == pk[a]) ++a;
    for (int i = 0; i <= a; ++i)
        if (pk[i] == eos0 || pk[i] == eos1 || i + 1 >= limit) { a = i; break; }
    const int n_keep = a + 1;
    commit_buf[0] = n_keep;
    commit_buf[1] = n_keep - 1;
    for (int t = 0; t < MT; ++t) commit_buf[2 + t] = t < n_keep ? (int32_t) (pos0 + t) : -1;
    for (int t = 0; t < T; ++t) { picks_dev[t] = pk[t]; host_out[1 + t] = pk[t]; }
    *a_dev = a;
    host_out[0] = a;
    __threadfence_system();
}
__global__ void ple_restore_kernel(uint32_t* dst, const uint32_t* snap, long long words, const int32_t* a_dev, int T) {
    const int a = *a_dev;
    if (a + 1 >= T) return;   // every row kept: the history is already the last row's
    const uint32_t* src = snap + (long long) a * words;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < words; i += (long long) gridDim.x * blockDim.x)
        dst[i] = src[i];
}
__global__ void mtp_inputs_kernel(const int32_t* picks, const int32_t* a_dev, int T, long long p, int MT, int NH, int steps,
                                  int32_t* tok, int32_t* step, int32_t* pos, int32_t* row) {
    const int a = *a_dev;
    const int R = 2 * MT, per = 4 + NH;
    for (int i = threadIdx.x; i < R * per; i += blockDim.x) {
        const int r = i / per, k = i % per;
        long long cell = -1;
        if (r < T) cell = p + r;                                         // the round's rows (the window's cells)
        else if (r == 2 * MT - 1) cell = p + a;                          // draft 0's cell
        else if (r >= MT && r < MT + steps - 1) cell = p + a + (r - MT + 1);   // the chain's cells
        int32_t v = 0;
        if (cell >= 0) {
            if (k < 4) v = (int32_t) (k == 0 ? cell : k == 2 ? (cell + 1) / 4 : cell + 1);
            else v = (int32_t) cell;
        }
        if (k < 4) step[r * 4 + k] = v;
        else pos[r * NH + (k - 4)] = v;
    }
    if (threadIdx.x < T) tok[threadIdx.x] = picks[threadIdx.x];
    if (threadIdx.x == 0) { row[0] = a; row[1] = 0; }
}
}  // namespace

void accept_window(const int32_t* win, const int32_t* picks, int T, int eos0, int eos1, int limit, int64_t pos0, int MT,
                   int32_t* commit_buf, int32_t* picks_dev, int32_t* host_out, int32_t* a_dev, void* stream) {
    if (T < 1 || T > kAcceptMaxT || MT > kAcceptMaxT) throw std::runtime_error("accept_window: window size");
    accept_window_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(win, picks, T, eos0, eos1, limit, (long long) pos0, MT, commit_buf,
                                                              picks_dev, host_out, a_dev);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("accept_window launch: ") + cudaGetErrorString(e));
}

void ple_restore(void* dst, const void* snap, int64_t bytes, const int32_t* a_dev, int T, void* stream) {
    const long long words = (long long) (bytes / 4);
    const int blocks = (int) std::min<long long>((words + 255) / 256, 64);
    ple_restore_kernel<<<blocks < 1 ? 1 : blocks, 256, 0, (cudaStream_t) stream>>>((uint32_t*) dst, (const uint32_t*) snap, words, a_dev, T);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("ple_restore launch: ") + cudaGetErrorString(e));
}

void mtp_inputs(const int32_t* picks, const int32_t* a_dev, int T, int64_t p, int MT, int NH, int steps, int32_t* tok,
                int32_t* step, int32_t* pos, int32_t* row, void* stream) {
    mtp_inputs_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(picks, a_dev, T, (long long) p, MT, NH, steps, tok, step, pos, row);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("mtp_inputs launch: ") + cudaGetErrorString(e));
}

}  // namespace qe::model
