// Experts packed when they are first used, for a PC without the memory to hold all of them packed. A pool has room for so
// many bytes; when it is full, the experts used longest ago make place. The kernels read the same bytes as after pack(), so the
// answers are the same to the last bit; only the time differs. One thread asks, the team packs.
#pragma once
#include "cpu_pack.hpp"
#include "from_drive.hpp"
#include <algorithm>
#include <map>

namespace any::cpu {

class Pool {
public:
    ~Pool() { for (auto& [bytes, list] : spare_) for (uint8_t* p : list) drop(p); }
    size_t room = 0, held = 0;                                       // bytes: allowed, and in use or spare
    uint64_t now = 0, brought = 0, met = 0;                          // the clock; experts packed, and those found packed
    std::vector<Kept*> all;
    uint8_t* take(size_t bytes);
    static void drop(uint8_t* p) {
#ifdef _WIN32
        _aligned_free(p);
#else
        std::free(p);
#endif
    }

private:
    void make_place(size_t bytes);
    std::map<size_t, std::vector<uint8_t*>> spare_;                  // blocks to use again, by size: fresh memory costs a page fault each 4 KiB
};

struct Kept {
    Pool& pool;
    packing::Layout one;                                             // of one expert
    Q q;
    size_t block_bytes;
    uint32_t n1;
    std::vector<uint8_t*> at;                                        // an expert's block, or null
    std::vector<uint64_t> used;                                      // when it was last asked for
    Kept(Pool& pool_, const Weights& w, const packing::Layout& one_)
        : pool(pool_), one(one_), q(packing::format_of(w.format)->id), block_bytes(packing::format_of(w.format)->bytes), n1(w.n1), at(size_t(w.rows / w.n1)), used(at.size()) { pool.all.push_back(this); }
    ~Kept() {
        for (uint8_t* p : at) if (p) Pool::drop(p);
        pool.all.erase(std::find(pool.all.begin(), pool.all.end(), this));
    }
    Kept(const Kept&) = delete;
    bool fits(uint64_t slot_rows, uint32_t rows) const { return slot_rows == n1 && rows <= n1; }
    size_t bytes() const { return at.size() * one.all; }
    Strips strips(size_t expert) const {
        const uint8_t* p = at[expert];
        return Strips{p, p + one.second, reinterpret_cast<const uint16_t*>(p + one.third), packing::values(q), one.lines, one.strips};
    }
    // Of `count` experts, expert(0) first, packs the missing ones. Returns how many of them are there now: all, or, where the
    // pool is too small for them, at least one.
    template <class F> size_t bring(const Weights& w, Team& team, size_t count, F&& expert) {
        ++pool.now;
        count = (std::min)(count, (std::max)(size_t(1), pool.room / one.all));
        std::vector<size_t> missing;
        for (size_t i = 0; i < count; ++i) {
            const size_t e = expert(i);
            used[e] = pool.now;
            if (!at[e]) missing.push_back(e);
        }
        pool.met += count - missing.size();
        pool.brought += missing.size();
        if (missing.empty()) return count;
        for (const size_t e : missing) at[e] = pool.take(one.all);
        const size_t many = (std::max)(size_t(1), size_t(16384) / (size_t(one.lines) * 32)), pieces = (one.strips + many - 1) / many;   // strips a task
        std::vector<Weights> from(missing.size());
        std::vector<Piece> asked;
        for (size_t i = 0; i < missing.size(); ++i) {
            from[i].format = w.format; from[i].row_bytes = w.row_bytes; from[i].rows = w.n1; from[i].n0 = w.n0; from[i].n1 = w.n1;
            from[i].data = w.row(uint64_t(missing[i]) * w.n1);
            asked.push_back({from[i].data, w.row_bytes * w.n1});
        }
        fetch(asked);   // the drive reads them side by side
        team.each(missing.size() * pieces, [&](size_t task) {
            const size_t i = task / pieces, first = task % pieces * many;
            uint8_t* p = at[missing[i]];
            for (size_t s = first; s < (std::min)(size_t(one.strips), first + many); ++s)
                packing::pack_strip(from[i], q, block_bytes, one.lines, s, p, p + one.second, reinterpret_cast<uint16_t*>(p + one.third));
        });
        return count;
    }
};

inline uint8_t* Pool::take(size_t bytes) {
    auto& list = spare_[bytes];
    if (list.empty() && held + bytes > room) make_place(bytes);
    if (!list.empty()) { uint8_t* p = list.back(); list.pop_back(); return p; }
    uint8_t* p = static_cast<uint8_t*>(packing::aligned(bytes));
    held += bytes;
    return p;
}

// Gives up the experts used longest ago, a fiftieth of the room at once so that they are seldom sorted. Those of this moment stay.
inline void Pool::make_place(size_t bytes) {
    for (auto& [size, list] : spare_) if (size != bytes) { for (uint8_t* p : list) { drop(p); held -= size; } list.clear(); }
    if (held + bytes <= room) return;
    struct Old { uint64_t used; Kept* of; size_t expert; };
    std::vector<Old> old;
    for (Kept* k : all) for (size_t e = 0; e < k->at.size(); ++e) if (k->at[e] && k->used[e] < now) old.push_back({k->used[e], k, e});
    std::sort(old.begin(), old.end(), [](const Old& a, const Old& b) { return a.used < b.used; });
    size_t freed = 0;
    for (const Old& o : old) {
        if (freed >= (std::max)(bytes, room / 50)) break;
        uint8_t*& p = o.of->at[o.expert];
        freed += o.of->one.all;
        if (o.of->one.all == bytes) spare_[bytes].push_back(p);
        else { drop(p); held -= o.of->one.all; }
        p = nullptr;
    }
}

}  // namespace any::cpu
