// The host store of assembled expert blobs (an expert's three GGUF slices back to back, or a trellis expert's three
// segments): memory in 256 MiB chunks, page-locked where the allocator can, filled at an expert's first use and kept.
// The CPU's kernels read a blob in place and a PCIe upload starts from it. Past the cap an expert is assembled per use
// (the caller reads it from the file into its own buffer).
//
// Moved out of layer_replay.cpp's Impl unchanged (Nyx review 01, change C, step 3). What stays with the replay: the
// RAM-adaptive policy that moves the cap (Impl::ram_tick, which must drain the replay's streams before a chunk goes)
// and host_get (the model's file reads that fill an entry). Every entry is one (layer, expert); entries are published
// with release stores and read with acquire loads, so a reader without the lock sees a complete blob or none.
//
// Chunk memory comes from chunk_alloc (the engine's: cudaHostAlloc, falling back to malloc) and goes back through
// chunk_free with the kind it was given; the defaults are plain malloc/free, which keeps this header free of CUDA for
// the unit tests (tests/unit/test_host_store.cpp).
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

namespace qe::model {

class HostStore {
public:
    // a chunk of n bytes; locked says whether it is page-locked (it is freed with the same kind)
    std::function<void*(size_t, bool&)> chunk_alloc = [](size_t n, bool& locked) {
        locked = false;
        return std::malloc(n);
    };
    std::function<void(void*, bool)> chunk_free = [](void* p, bool) { std::free(p); };

    HostStore() = default;
    HostStore(const HostStore&) = delete;
    HostStore& operator=(const HostStore&) = delete;
    ~HostStore() { free_all(); }

    // the entry table [layer - lo][n_expert], every entry empty
    void init(int lo_, int hi_, int64_t n_expert) {
        lo = lo_;
        hi = hi_;
        ne = n_expert;
        const size_t slots = entries();
        blob.reset(new std::atomic<uint8_t*>[slots]);
        for (size_t i = 0; i < slots; ++i) blob[i].store(nullptr);
    }
    size_t entries() const { return (size_t) (hi - lo) * (size_t) ne; }
    // the entry of (layer, expert), and of a flattened index [layer - lo][n_expert]
    std::atomic<uint8_t*>& at(int l, int64_t e) { return blob[(size_t) (l - lo) * (size_t) ne + (size_t) e]; }
    std::atomic<uint8_t*>& at_index(size_t i) { return blob[i]; }
    std::atomic<uint8_t*>* table() { return blob.get(); }

    // room for one blob (mu held); nullptr past the cap. A recycled place of that size first.
    uint8_t* carve(size_t need) {
        auto f = free_list.find(need);
        if (f != free_list.end() && !f->second.empty()) {
            uint8_t* p = f->second.back();
            f->second.pop_back();
            return p;
        }
        if (bytes + need > cap) return nullptr;
        if (chunks.empty() || used + need > size) {
            const size_t sz = std::max<size_t>((size_t) 256 << 20, need);
            bool locked = false;
            void* c = chunk_alloc(sz, locked);
            if (c == nullptr) return nullptr;
            chunks.emplace_back(c, locked);
            chunk_bytes.push_back(0);
            chunk_size.push_back(sz);
            size = sz;
            used = 0;
        }
        uint8_t* p = (uint8_t*) chunks.back().first + used;
        used += need;
        bytes += need;
        chunk_bytes.back() += need;
        return p;
    }
    // a place that was not published (a failed read, or another copy won), back to the free list
    void give_back(size_t need, uint8_t* p) {
        std::lock_guard<std::mutex> lk(mu);
        free_list[need].push_back(p);
    }
    // Publish a complete, privately carved candidate, or return the existing blob and recycle the candidate.
    // The caller has finished writing the candidate and does not hold mu.
    uint8_t* publish(std::atomic<uint8_t*>& slot, size_t need, uint8_t* candidate) {
        uint8_t* winner = nullptr;
        if (slot.compare_exchange_strong(winner, candidate, std::memory_order_acq_rel,
                                         std::memory_order_acquire)) return candidate;
        give_back(need, candidate);
        return winner;
    }
    // A published entry leaves the store: the entry is emptied (release store), then its place goes back to the free
    // list. The caller makes sure no copy still reads the place: the replay's adaptive tier calls it after its copies'
    // event. (Was open-coded in layer_replay.cpp's apply_pending; Nyx review 05.)
    void retire(size_t index, size_t need, uint8_t* p) {
        blob[index].store(nullptr, std::memory_order_release);
        give_back(need, p);
    }
    // Releases up to n chunks, the least used first (heat_of(entry index) summed over a chunk's entries), never the
    // chunk being carved from. Their entries become empty and their recycled places leave the free lists; the cap drops
    // to the bytes left, so the store does not refill until the caller raises the cap again. The caller makes sure no
    // copy still reads from the store. Returns the bytes freed.
    size_t release_chunks(int n, const std::function<double(size_t)>& heat_of) {
        if (chunks.size() <= 1 || n <= 0) return 0;
        const size_t nc = chunks.size();
        std::vector<std::pair<uintptr_t, size_t>> starts(nc);
        for (size_t i = 0; i < nc; ++i) starts[i] = {(uintptr_t) chunks[i].first, i};
        std::sort(starts.begin(), starts.end());
        auto chunk_of = [&](uintptr_t a) -> long {
            auto it = std::upper_bound(starts.begin(), starts.end(), std::make_pair(a, (size_t) -1));
            if (it == starts.begin()) return -1;
            --it;
            return a < it->first + chunk_size[it->second] ? (long) it->second : -1;
        };
        std::vector<double> score(nc, 0.0);
        std::vector<std::vector<size_t>> slots(nc);
        const size_t nslot = entries();
        for (size_t i = 0; i < nslot; ++i) {
            uint8_t* pb = blob[i].load(std::memory_order_acquire);
            if (pb == nullptr) continue;
            const long c = chunk_of((uintptr_t) pb);
            if (c < 0) continue;
            slots[(size_t) c].push_back(i);
            score[(size_t) c] += heat_of(i);
        }
        std::vector<size_t> cand;
        for (size_t i = 0; i + 1 < nc; ++i) cand.push_back(i);   // never the chunk being carved from
        std::sort(cand.begin(), cand.end(), [&](size_t a, size_t b) { return score[a] < score[b]; });
        if ((int) cand.size() > n) cand.resize((size_t) n);
        std::sort(cand.rbegin(), cand.rend());   // erase from the back so the other indices hold
        size_t freed = 0;
        std::lock_guard<std::mutex> lk(mu);
        for (size_t c : cand) {
            const uintptr_t a0 = (uintptr_t) chunks[c].first, a1 = a0 + chunk_size[c];
            for (size_t sl : slots[c]) blob[sl].store(nullptr, std::memory_order_release);
            for (auto& kv : free_list)
                kv.second.erase(std::remove_if(kv.second.begin(), kv.second.end(),
                                               [&](uint8_t* q) { return (uintptr_t) q >= a0 && (uintptr_t) q < a1; }),
                                kv.second.end());
            chunk_free(chunks[c].first, chunks[c].second);
            bytes -= std::min(bytes, chunk_bytes[c]);
            freed += chunk_size[c];
            chunks.erase(chunks.begin() + (long) c);
            chunk_bytes.erase(chunk_bytes.begin() + (long) c);
            chunk_size.erase(chunk_size.begin() + (long) c);
            ++released;
        }
        cap = std::min(cap, bytes);   // no refill until RAM is plentiful again
        return freed;
    }
    // every chunk back to its allocator (the replay's teardown, in its own order; then the destructor does nothing)
    void free_all() {
        for (auto& c : chunks) chunk_free(c.first, c.second);
        chunks.clear();
        chunk_bytes.clear();
        chunk_size.clear();
    }
    size_t n_chunks() const { return chunks.size(); }

    std::mutex mu;                                                  // carve, the free lists, publishing a carved place
    std::unordered_map<size_t, std::vector<uint8_t*>> free_list;    // recycled places by size (mu held)
    size_t bytes = 0, cap = (size_t) 8 << 30, cap_max = 0;           // carved bytes; the cap and its ceiling
    long released = 0;                                              // chunks released so far

private:
    int lo = 0, hi = 0;
    int64_t ne = 0;
    std::unique_ptr<std::atomic<uint8_t*>[]> blob;   // [layer - lo][n_expert]
    std::vector<std::pair<void*, bool>> chunks;      // (memory, page-locked)
    std::vector<size_t> chunk_bytes, chunk_size;     // carved bytes and size of each chunk
    size_t used = 0, size = 0;                       // the last chunk's carved bytes and size
};

}  // namespace qe::model
