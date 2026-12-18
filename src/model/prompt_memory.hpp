// The batched prompt read's memory policy and the expert cache's loans to it:
// - which chunk sizes a read tries, and in what order;
// - how much VRAM its buffers must leave free;
// - how much of the expert cache it may borrow when free VRAM is short;
// - the records of what it borrowed.
//
// Moved out of layer_replay.cpp unchanged (Nyx review 01, change C, step 4). Review 03 names prompt memory among what
// the replay file still combines, and advises keeping stream ordering and buffer lifetime together. So the loan
// itself and its return stay with the replay (Impl::lend_chunk, Impl::restore_lent). They:
// - order the copies on the replay's stream;
// - free and reallocate the cache chunk;
// - update the device tables;
// - point the host store at the copy.
// This header decides and keeps accounts only, so it compiles without CUDA for the unit tests
// (tests/unit/test_prompt_memory.cpp).
//
// A loan, as Strata lends the tail of its cache to the prompt path:
// - The cache's last chunk is lent. Its experts leave the cache, and the prompt path stages them like any other
//   expert: same bytes, same kernels, so the read's output does not change.
// - The chunk is freed for the read's buffers.
// - After the read, the chunk comes back with the same experts at the same offsets, so the decode's placement is what
//   it was.
// - With the host copy (QE_LOAN_HOST_COPY, default on), the lent experts' bytes are first copied from VRAM into the
//   record's host buffer. The read stages them from there, since the host store points at the copy meanwhile. The
//   return uploads them from it, so nothing is read from the file.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <memory>
#include <utility>
#include <vector>

namespace qe::model {

// the batched read's chunk sizes in tokens, largest first
inline constexpr int kPromptChunkSizes[] = {8192, 6144, 4096, 3072, 2048, 1536, 1024, 768, 512, 256};

// The sizes a read of n tokens tries, in order, among those up to prompt_max:
// - first the smallest size that holds the whole read, then the rest from the largest down;
// - if no size holds the read, every size from the largest down.
// An empty order means no batched read: the read goes through windows.
inline std::vector<int> prompt_chunk_order(int64_t n, int prompt_max) {
    std::vector<int> order;
    for (int c : kPromptChunkSizes)   // the smallest that holds the whole read first, then smaller ones
        if (c <= prompt_max && c >= n) order.insert(order.begin(), c);
    for (int c : kPromptChunkSizes)
        if (c <= prompt_max && c < n) order.push_back(c);
    if (order.size() > 1 && order[0] >= n)   // the holding one first, then the rest in descending order
        std::sort(order.begin() + 1, order.end(), std::greater<int>());
    return order;
}

// QE_PROMPT_KEEP_FREE_MIB (default 1024): the VRAM a read's buffers must leave free, in bytes
inline size_t prompt_keep_free_from(const char* v) {
    return (size_t) (v ? std::max(0, std::atoi(v)) : 1024) << 20;
}

// QE_PROMPT_LOAN_MIB (default 4096): how much of the expert cache a read may borrow when free VRAM is short, in bytes.
// The loan is arithmetically neutral: with room in the host store, the replies equal those without a loan. With the
// store at its cap, what the read stores changes which swaps the adaptive tier can make later.
inline size_t prompt_loan_cap_from(const char* v) {
    return (size_t) (v ? std::max(0, std::atoi(v)) : 4096) << 20;
}

// What a read may borrow, in bytes.
// - Normally the cap.
// - QE_TRELLIS_LRU: nothing, since the slots move between experts.
// - QE_RAM_ADAPT: at most what is free above the light level, less 512 MiB (room_gib). A loan keeps a page-locked
//   host copy of the lent experts, up to 4 GiB, for the whole read, with no RAM check meanwhile. A document read fell
//   to the 3 GiB floor through it (MEASURED 2026-11-28).
// As before the move, the QE_RAM_ADAPT limit takes the place of QE_TRELLIS_LRU's zero when both are on. No serve
// config sets either; tests/unit/test_prompt_memory.cpp records the combination as it is.
inline size_t prompt_loan_limit(size_t cap, bool lru, bool ram_adapt, double room_gib) {
    size_t limit = lru ? 0 : cap;
    if (ram_adapt) limit = std::min(cap, room_gib > 0 ? (size_t) (room_gib * 1073741824.0) : (size_t) 0);
    return limit;
}

class CacheLoans {
public:
    // Only the active chunk has a known free suffix. After the first loan the cursor is invalid,
    // so older chunks must return sealed even if restoring the active chunk later fails.
    static size_t saved_used(size_t bytes, size_t active_size, size_t used) {
        return active_size == bytes ? used : bytes;
    }

    // one lent chunk
    struct Lent {
        size_t bytes = 0, used = 0;          // the chunk's size, and how much of it the cache had carved
        std::vector<std::pair<int, int>> ex; // its experts (layer, expert)
        std::vector<size_t> off, hoff;       // each one's offset in the chunk, and in the host copy
        std::vector<char> pointed;           // the host store pointed at the copy for this expert (it had no entry)
        std::unique_ptr<uint8_t[]> host;     // the host copy (none with QE_LOAN_HOST_COPY=0)
        bool registered = false;             // page-locked with cudaHostRegister (uploads from it are then asynchronous)
    };

    // The experts of layers lo to hi - 1 whose VRAM place, dev_of(l, e), lies in the chunk [base, base + bytes). For
    // each, in (layer, expert) order: its offset in the chunk, and its offset in the host copy, where every expert
    // takes copy_bytes(l, e) back to back. Fills ln.ex, ln.off and ln.hoff, and returns the host copy's total bytes.
    static size_t collect(Lent& ln, const uint8_t* base, size_t bytes, int lo, int hi, int n_expert,
                          const std::function<const void*(int, int)>& dev_of,
                          const std::function<size_t(int, int)>& copy_bytes) {
        for (int l = lo; l < hi; ++l)
            for (int e = 0; e < n_expert; ++e) {
                const uint8_t* p = (const uint8_t*) dev_of(l, e);
                if (p == nullptr || p < base || p >= base + bytes) continue;
                ln.ex.emplace_back(l, e);
                ln.off.push_back((size_t) (p - base));
            }
        size_t total = 0;
        for (size_t i = 0; i < ln.ex.size(); ++i) {
            ln.hoff.push_back(total);
            total += copy_bytes(ln.ex[i].first, ln.ex[i].second);
        }
        return total;
    }

    // Whether one more cache chunk fits under the limit. A chunk is at least 512 MiB (the replay's blob_alloc).
    bool may_borrow(size_t limit) const { return lent_bytes + ((size_t) 512 << 20) <= limit; }

    std::vector<Lent> lent;   // the chunks lent and not yet returned, the newest last (returned newest first)
    size_t lent_bytes = 0;    // their bytes
    // QE_LOAN_HOST_COPY=0 (default 1): lend a cache chunk WITHOUT the page-locked host copy of its experts.
    // - The copy (up to QE_PROMPT_LOAN_MIB, 4 GiB) is new page-locked RAM for the whole read, unchecked unless
    //   QE_RAM_ADAPT. With a 28 GiB store it can take the machine to the 3 GiB floor.
    // - Without the copy, the lent experts are read from the file during the read (the past-cap path, with the same
    //   bytes into the staging). Afterwards they are restored from the store or the file (restore_lent's existing
    //   path). So every staged and restored byte is the same.
    bool host_copy = true;
    long n_loans = 0;         // loans taken: the replay notes the first five, then every 50th
};

}  // namespace qe::model
