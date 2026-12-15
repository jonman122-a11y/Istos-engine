// The host store of expert blobs (src/model/host_store.hpp), on the CPU: carving and the cap, recycled places, and the
// release of the least used chunks. Testable since the store left layer_replay.cpp's Impl (Nyx review 01, change C).
// The store only does arithmetic on chunk addresses, so the test's allocator hands out addresses it never maps.
#include <cstdint>
#include <vector>

#include "model/host_store.hpp"
#include "qe_test.hpp"

using qe::model::HostStore;

namespace {

constexpr size_t kMiB = (size_t) 1 << 20;

struct FakeMemory {
    std::vector<std::pair<uintptr_t, size_t>> given;   // (address, bytes)
    std::vector<uintptr_t> freed;
    void attach(HostStore& s) {
        s.chunk_alloc = [this](size_t n, bool& locked) -> void* {
            locked = true;
            const uintptr_t a = (uintptr_t) 0x1000000000ull * (uintptr_t) (given.size() + 1);
            given.emplace_back(a, n);
            return (void*) a;
        };
        s.chunk_free = [this](void* p, bool locked) {
            if (locked) freed.push_back((uintptr_t) p);
        };
    }
};

uint8_t* at(uintptr_t base, size_t off) { return (uint8_t*) (base + off); }

}  // namespace

TEST(host_store_carves_within_the_cap_and_recycles_places) {
    FakeMemory mem;
    {
        HostStore s;
        mem.attach(s);
        s.init(2, 4, 8);
        CHECK(s.entries() == 16);
        bool empty = true;
        for (size_t i = 0; i < s.entries(); ++i) empty = empty && s.at_index(i).load() == nullptr;
        CHECK(empty);
        s.cap = 1024 * kMiB;
        std::lock_guard<std::mutex> lk(s.mu);
        uint8_t* p0 = s.carve(100 * kMiB);
        uint8_t* p1 = s.carve(100 * kMiB);
        uint8_t* p2 = s.carve(100 * kMiB);   // past the first 256 MiB chunk: a new one
        uint8_t* p3 = s.carve(300 * kMiB);   // larger than a chunk: a chunk of its own size
        CHECK(mem.given.size() == 3 && mem.given[0].second == 256 * kMiB && mem.given[2].second == 300 * kMiB);
        CHECK(p0 == at(mem.given[0].first, 0) && p1 == at(mem.given[0].first, 100 * kMiB));
        CHECK(p2 == at(mem.given[1].first, 0) && p3 == at(mem.given[2].first, 0));
        CHECK(s.bytes == 600 * kMiB && s.n_chunks() == 3);
        CHECK(s.carve(500 * kMiB) == nullptr);   // past the cap
        CHECK(mem.given.size() == 3);
        s.free_list[100 * kMiB].push_back(p1);   // (give_back takes the lock; held here)
        CHECK(s.carve(100 * kMiB) == p1);        // the recycled place first, no new bytes
        CHECK(s.bytes == 600 * kMiB);
    }
    CHECK(mem.freed.size() == 3);   // the destructor returned every chunk once
}

TEST(host_store_releases_the_least_used_chunks_but_never_the_last) {
    FakeMemory mem;
    HostStore s;
    mem.attach(s);
    s.init(2, 4, 8);
    s.cap = 1024 * kMiB;
    uint8_t *p0, *p1, *p2, *p3;
    {
        std::lock_guard<std::mutex> lk(s.mu);
        p0 = s.carve(100 * kMiB);
        p1 = s.carve(100 * kMiB);
        p2 = s.carve(100 * kMiB);
        p3 = s.carve(300 * kMiB);
    }
    s.at(2, 0).store(p0);   // chunk 0
    s.at(2, 1).store(p1);   // chunk 0
    s.at(3, 5).store(p2);   // chunk 1
    s.at(3, 7).store(p3);   // chunk 2, the one being carved from
    s.give_back(64, at(mem.given[1].first, 200 * kMiB));   // a recycled place inside chunk 1
    s.give_back(64, at(mem.given[0].first, 220 * kMiB));   // and one inside chunk 0
    // heat: chunk 0's entries hot, chunk 1's cold (entry index = (layer - 2) * 8 + expert)
    auto heat = [](size_t i) { return i < 8 ? 10.0 : 1.0; };
    CHECK(s.release_chunks(1, heat) == 256 * kMiB);
    CHECK(mem.freed.size() == 1 && mem.freed[0] == mem.given[1].first);
    CHECK(s.at(3, 5).load() == nullptr && s.at(2, 0).load() == p0 && s.at(2, 1).load() == p1 && s.at(3, 7).load() == p3);
    CHECK(s.free_list[64].size() == 1 && s.free_list[64][0] == at(mem.given[0].first, 220 * kMiB));
    CHECK(s.bytes == 500 * kMiB && s.cap == 500 * kMiB && s.released == 1 && s.n_chunks() == 2);
    CHECK(s.release_chunks(5, heat) == 256 * kMiB);   // only chunk 0 may go: the last chunk stays
    CHECK(s.at(2, 0).load() == nullptr && s.at(2, 1).load() == nullptr && s.at(3, 7).load() == p3);
    CHECK(s.free_list[64].empty());
    CHECK(s.bytes == 300 * kMiB && s.cap == 300 * kMiB && s.released == 2 && s.n_chunks() == 1);
    CHECK(s.release_chunks(1, heat) == 0);   // one chunk left: nothing to release
    s.free_all();
    CHECK(mem.freed.size() == 3 && s.n_chunks() == 0);
}

TEST(host_store_retire_empties_the_entry_and_recycles_its_place) {
    FakeMemory mem;
    HostStore s;
    mem.attach(s);
    s.init(2, 4, 8);
    s.cap = 1024 * kMiB;
    uint8_t* p = nullptr;
    {
        std::lock_guard<std::mutex> lk(s.mu);
        p = s.carve(64 * kMiB);
    }
    s.at(3, 2).store(p);
    s.retire((size_t) (3 - 2) * 8 + 2, 64 * kMiB, p);   // entry index = (layer - 2) * 8 + expert
    CHECK(s.at(3, 2).load() == nullptr);
    CHECK(s.free_list[64 * kMiB].size() == 1 && s.free_list[64 * kMiB][0] == p);
    std::lock_guard<std::mutex> lk(s.mu);
    CHECK(s.carve(64 * kMiB) == p);   // the retired place is the next one of its size
}
