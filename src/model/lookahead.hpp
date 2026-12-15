// src/model/lookahead.hpp - the router lookahead, moved out of layer_replay.cpp's Impl with its state, threads and
// slots (Nyx review 01, change C: the replay split into modules). First step: the code is unchanged and its
// fields stay public, because the CPU expert path and the PCIe uploads still read the slots directly; the replay
// reaches it as `la`. What it needs from the replay is given once by attach() and add_layer() before it starts.
//
// QE_LOOKAHEAD=1 (default off): Strata's routing-aware prefetch of the file tier (RouterLookahead, CS-T). When a
// window's layer l has its router input on the host, a thread applies the routers of layers l+1..l+depth
// (QE_LOOKAHEAD_DEPTH, default 2; BF16 host copies) to that input, takes each token's top QE_LOOKAHEAD_K (10)
// experts, drops those in VRAM or in the host store, and reads the rest from the model file (expert_blob_read: the
// store's contiguous layout) into QE_LOOKAHEAD_SLOTS (128) slots on QE_LOOKAHEAD_IO (4) threads. The CPU rows then
// take a read-ahead expert as a stored one: same bytes, same kernel, so no bit changes; only the source differs
// (no soft faults on the mapping, MEASURED 344 us per in-place job against 146 stored, ENGINE_SPEED_PUSH.md).
// A prediction only fetches: it never changes which experts are computed. A slot still being read is waited for up
// to QE_LOOKAHEAD_WAIT_US (1500); a miss or a late read falls back to the mapping as before.
#pragma once
#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "model/flash_next.hpp"
#include "model/worker_pool.hpp"

// cudaEvent_t without the CUDA headers (driver_types.h: typedef struct CUevent_st* cudaEvent_t), so the
// slots can be unit-tested in the CPU-only test binary
struct CUevent_st;

namespace qe::model {

struct AheadSlot { std::atomic<int> state{0}, refs{0}, l{-1}, e{-1}, parts{0}, bad{0}; std::atomic<uint64_t> stamp{0}; };   // 0 free, 1 reading, 2 ready, 3 claimed

class Lookahead {
public:
    // what the lookahead reads of the replay: the model's expert readers, its layer range and shape, the host store's
    // per-expert pointers and the VRAM residency (adaptive swaps write it), set before the threads start
    const FlashNextModel* model = nullptr;
    int lo = 0, hi = 0;
    int64_t n_expert = 0, n_embd = 0;
    std::atomic<uint8_t*>* host_blob = nullptr;     // [layer - lo][n_expert]
    const std::vector<uint8_t>* gpu_set = nullptr;  // [layer][n_expert]
    std::vector<const LayerTensors*> lt;            // [layer - lo]
    std::vector<char> trellis;                      // [layer - lo]
    void attach(const FlashNextModel* m, int lo_, int hi_, int64_t ne, int64_t n, std::atomic<uint8_t*>* hb,
                const std::vector<uint8_t>* gs) {
        model = m; lo = lo_; hi = hi_; n_expert = ne; n_embd = n; host_blob = hb; gpu_set = gs;
    }
    void add_layer(const LayerTensors* t, bool tr) { lt.push_back(t); trellis.push_back(tr ? 1 : 0); }

    bool on = false;
    int depth = 2, top_k = 10, nslots = 0;
    long wait_us = 1500;
    std::vector<std::vector<uint16_t>> router;   // [layer - lo]: BF16 [n_expert][n_embd]; empty: not predicted (trellis)
    uint8_t* buf = nullptr;
    size_t slot_bytes = 0;
    std::unique_ptr<AheadSlot[]> slots;
    std::unique_ptr<std::atomic<int>[]> where;   // [(layer - lo) * n_expert + e]: its slot, or -1
    std::atomic<uint64_t> stamp_clock{0};
    std::mutex mu;
    std::condition_variable cv;
    std::thread th;
    bool quit = false, pending = false, busy = false;
    int cur_l = -1, cur_T = 0;
    std::vector<float> x_pending;
    WorkerPool io;
    std::atomic<long> n_sub{0}, n_skip{0}, n_pred{0}, n_read{0}, n_full{0}, n_hit{0}, n_wait{0}, n_late{0};
    std::atomic<long long> busy_us{0}, wait_us_sum{0};
    // QE_LOOKAHEAD_DEMAND=1 (with QE_LOOKAHEAD): an expert of this layer that is neither stored nor read ahead is read
    // now into a slot on QE_LOOKAHEAD_DEMAND_IO (4) threads while the pool computes the stored batch, then joins the
    // waited-for slots (same bytes, the stored kernel); a slot not claimable leaves it in place as before
    bool demand = false;
    std::vector<std::thread> dio;
    std::deque<int> dq;   // first in, first out: reads in the order the layer routes them
    std::mutex dmu;
    std::condition_variable dcv;
    bool dquit = false;
    std::atomic<long> n_demand{0}, n_early{0}, n_pchit{0};
    bool buf_pinned = false;            // page-locked: a slot can be a PCIe upload's source (asynchronous copy)
    CUevent_st* pc_ev = nullptr;         // recorded after a PCIe upload from a slot; the next resolve waits for it
    std::vector<int> pc_held;           // slots read by uploads not yet known to be done (released at the next resolve)
    // The slots the last window's PCIe uploads read from (pc_held) go back once those copies are done. wait() is the
    // caller's confirmation (the replay's event sync); when it fails nothing is released (Nyx review 05: one release,
    // only after the uploads are known complete).
    bool release_uploaded(const std::function<bool()>& wait) {
        if (pc_held.empty()) return true;
        if (!wait()) return false;
        for (int q : pc_held) slots[(size_t) q].refs.fetch_sub(1);
        pc_held.clear();
        return true;
    }
    // demand reads for the read threads, in routing order: q * 4 + part (part 3: the whole blob)
    void queue_demand(const std::vector<int>& qs) {
        if (qs.empty()) return;
        {
            std::lock_guard<std::mutex> lk(dmu);
            dq.insert(dq.end(), qs.begin(), qs.end());
        }
        dcv.notify_all();
    }
    std::vector<uint8_t> gs_snap;   // the predicted layers' VRAM residency, copied by submit (adaptive swaps write it)
    // right after the window's placement (decide): read every confirmed CPU expert of a served layer that is neither
    // stored nor in a slot, before the GPU work is prepared (Ares review 12); cpu_rows then finds it reading or ready
    void early(int l, const int32_t* hid, const int* kind, int n) {
        std::vector<int> q3;
        const size_t base = (size_t) (l - lo) * (size_t) n_expert;
        const bool tr = (trellis[(size_t) (l - lo)] != 0);   // a trellis layer's misses go over PCIe (kind 1)
        if (tr && !buf_pinned) return;
        for (int i = 0; i < n; ++i) {
            if (kind[i] != (tr ? 1 : -1)) continue;
            const int e = hid[i];
            if (host_blob[base + (size_t) e].load(std::memory_order_acquire) != nullptr) continue;
            if (where[base + (size_t) e].load() >= 0) continue;   // in a slot already (or claimed just now)
            const int q = claim(l, e);
            if (q < 0) break;
            slots[(size_t) q].bad.store(0);
            if (tr) {   // a trellis blob in one read (its pack's own reader)
                slots[(size_t) q].parts.store(1);
                q3.push_back(q * 4 + 3);
            } else {
                slots[(size_t) q].parts.store(3);
                for (int part = 0; part < 3; ++part) q3.push_back(q * 4 + part);
            }
            n_early.fetch_add(1, std::memory_order_relaxed);
        }
        if (q3.empty()) return;
        {
            std::lock_guard<std::mutex> lk(dmu);
            dq.insert(dq.end(), q3.begin(), q3.end());
        }
        dcv.notify_all();
    }
    // a slot for (L, e) in state 1 (reading), its key published; -1 when every slot is busy or held
    int claim(int L, int e) {
        const int NE = (int) n_expert;
        for (int tries = 0; tries < 4; ++tries) {
            int best = -1;
            uint64_t bs = UINT64_MAX;
            for (int q = 0; q < nslots; ++q) {
                const int st = slots[(size_t) q].state.load();
                if (st == 0) { best = q; break; }
                if (st == 2 && slots[(size_t) q].refs.load() == 0 && slots[(size_t) q].stamp.load() < bs) {
                    best = q;
                    bs = slots[(size_t) q].stamp.load();
                }
            }
            if (best < 0) return -1;
            AheadSlot& S = slots[(size_t) best];
            int expect = S.state.load();
            if (expect != 0 && expect != 2) continue;
            if (!S.state.compare_exchange_strong(expect, 3)) continue;
            if (expect == 2 && S.refs.load() != 0) { S.state.store(2); continue; }
            const int ol = S.l.load(), oe = S.e.load();
            if (ol >= 0) {   // only while it still names this slot: a second claim's live slot keeps its mapping (Zeus 01, Z5)
                int cur = best;
                where[(size_t) (ol - lo) * (size_t) NE + (size_t) oe].compare_exchange_strong(cur, -1);
            }
            S.l.store(L);
            S.e.store(e);
            S.stamp.store(stamp_clock.fetch_add(1) + 1);
            S.state.store(1);
            where[(size_t) (L - lo) * (size_t) NE + (size_t) e].store(best);
            return best;
        }
        return -1;
    }
    // A read that failed: its slot goes back, and the expert's mapping is cleared only while it still names this slot.
    // Two claimers can both see an absent expert before either publishes, so a newer slot may hold the mapping by now;
    // this is the eviction's ownership check in claim above (Zeus 01, Z5). Nyx review 05 showed the unconditional
    // clear losing a newer ready slot when the older read failed.
    void abandon(int q, int L, int e) {
        AheadSlot& S = slots[(size_t) q];
        if (L >= lo) {
            int cur = q;
            where[(size_t) (L - lo) * (size_t) n_expert + (size_t) e].compare_exchange_strong(cur, -1);
        }
        S.l.store(-1);
        S.e.store(-1);
        S.state.store(0);
    }
    void read_part(int q, int part) {
        AheadSlot& S = slots[(size_t) q];
        const int L = S.l.load(), e = S.e.load();
        std::string e2;
        uint8_t* dst = buf + (size_t) q * slot_bytes;
        const bool okr = L >= lo && (part == 3 ? model->expert_blob_read(*lt[(size_t) (L - lo)], e, dst, e2)
                                               : model->expert_blob_read_part(*lt[(size_t) (L - lo)], e, part, dst, e2));
        if (!okr) S.bad.store(1);
        if (S.parts.fetch_sub(1) != 1) return;
        if (S.bad.load() == 0) { S.state.store(2); return; }
        abandon(q, L, e);
    }
    void read_slot(int q) {
        AheadSlot& S = slots[(size_t) q];
        const int L = S.l.load(), e = S.e.load();
        std::string e2;
        if (L >= lo && model->expert_blob_read(*lt[(size_t) (L - lo)], e, buf + (size_t) q * slot_bytes, e2)) {
            S.state.store(2);
        } else {
            abandon(q, L, e);
        }
    }
    static float dot(const uint16_t* wq, const float* xv, int64_t n) {
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        int64_t i = 0;
        for (; i + 16 <= n; i += 16) {
            const __m256i a = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*) (wq + i)));
            const __m256i b = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*) (wq + i + 8)));
            acc0 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(a, 16)), _mm256_loadu_ps(xv + i), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(b, 16)), _mm256_loadu_ps(xv + i + 8), acc1);
        }
        acc0 = _mm256_add_ps(acc0, acc1);
        alignas(32) float t[8];
        _mm256_store_ps(t, acc0);
        float r = t[0] + t[1] + t[2] + t[3] + t[4] + t[5] + t[6] + t[7];
        for (; i < n; ++i) {
            uint32_t u = (uint32_t) wq[i] << 16;
            float fv;
            std::memcpy(&fv, &u, 4);
            r += fv * xv[i];
        }
        return r;
    }
    void submit(int l, const float* x, int T) {
        n_sub.fetch_add(1, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lk(mu);
        if (busy) { n_skip.fetch_add(1, std::memory_order_relaxed); return; }   // as Strata: never waits
        x_pending.assign(x, x + (size_t) T * (size_t) n_embd);   // (a pending one not yet taken is replaced by this newer layer)
        const size_t NE = (size_t) n_expert;
        gs_snap.assign((size_t) depth * NE, 1);
        for (int d = 1; d <= depth && l + d < hi; ++d)
            std::memcpy(gs_snap.data() + (size_t) (d - 1) * NE, gpu_set->data() + (size_t) (l + d) * NE, NE);
        cur_l = l;
        cur_T = T;
        pending = true;
        cv.notify_one();
    }
    // the CPU rows' side: a ready read-ahead blob (refs held), or the slot still being read (refs held), or neither
    const uint8_t* get(int l, int e, int& slot, bool& reading) {
        slot = -1;
        reading = false;
        const int sl = where[(size_t) (l - lo) * (size_t) n_expert + (size_t) e].load();
        if (sl < 0) return nullptr;
        AheadSlot& S = slots[(size_t) sl];
        S.refs.fetch_add(1);
        const int st = S.state.load();
        if ((st == 1 || st == 2) && S.l.load() == l && S.e.load() == e) {
            slot = sl;
            if (st == 2) return buf + (size_t) sl * slot_bytes;
            reading = true;
            return nullptr;
        }
        S.refs.fetch_sub(1);
        return nullptr;
    }
    void run() {
        const int NE = (int) n_expert;
        const int64_t N = n_embd;
        std::vector<float> xh, lg((size_t) NE);
        std::vector<int> idx((size_t) NE), rd;
        std::vector<uint8_t> mark((size_t) NE, 0);
        std::vector<std::pair<int, int>> want;
        std::vector<uint8_t> gs;
        for (;;) {
            int l, T;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return quit || pending; });
                if (quit) return;
                l = cur_l;
                T = cur_T;
                xh.swap(x_pending);
                gs.swap(gs_snap);
                pending = false;
                busy = true;
            }
            const auto t0 = std::chrono::steady_clock::now();
            want.clear();
            for (int d = 1; d <= depth; ++d) {
                const int L = l + d;
                if (L >= hi) break;
                const std::vector<uint16_t>& Rw = router[(size_t) (L - lo)];
                if (Rw.empty()) continue;
                for (int t = 0; t < T; ++t) {
                    for (int e = 0; e < NE; ++e) lg[(size_t) e] = dot(Rw.data() + (size_t) e * (size_t) N, xh.data() + (size_t) t * (size_t) N, N);
                    for (int e = 0; e < NE; ++e) idx[(size_t) e] = e;
                    const int k = std::min(top_k, NE);
                    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                                      [&](int a, int b) { return lg[(size_t) a] > lg[(size_t) b]; });
                    for (int i = 0; i < k; ++i) mark[(size_t) idx[(size_t) i]] = 1;
                }
                const size_t base = (size_t) (L - lo) * (size_t) NE;
                for (int e = 0; e < NE; ++e) {
                    if (!mark[(size_t) e]) continue;
                    mark[(size_t) e] = 0;
                    if (gs[(size_t) (d - 1) * (size_t) NE + (size_t) e]) continue;   // (the snapshot taken at submission)
                    if (host_blob[base + (size_t) e].load(std::memory_order_acquire) != nullptr) continue;
                    const int sl = where[base + (size_t) e].load();
                    if (sl >= 0) { slots[(size_t) sl].stamp.store(stamp_clock.fetch_add(1) + 1); continue; }
                    want.push_back({L, e});
                }
            }
            n_pred.fetch_add((long) want.size(), std::memory_order_relaxed);
            rd.clear();
            for (const auto& [L, e] : want) {
                if (where[(size_t) (L - lo) * (size_t) NE + (size_t) e].load() >= 0) continue;   // (claimed meanwhile)
                const int q = claim(L, e);
                if (q < 0) { n_full.fetch_add(1, std::memory_order_relaxed); break; }
                rd.push_back(q);
            }
            if (!rd.empty()) {
                std::function<void(int)> f = [&](int i) { read_slot(rd[(size_t) i]); };
                io.run((int) rd.size(), f);
                n_read.fetch_add((long) rd.size(), std::memory_order_relaxed);
            }
            busy_us.fetch_add(std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count(),
                                 std::memory_order_relaxed);
            std::lock_guard<std::mutex> lk(mu);
            busy = false;
        }
    }
};

}  // namespace qe::model
