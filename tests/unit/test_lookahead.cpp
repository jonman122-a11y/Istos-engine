// The router lookahead's slots (src/model/lookahead.hpp), on the CPU with no model: claim, the readers' get, refs and
// the eviction order. Testable since the lookahead left layer_replay.cpp's Impl (Nyx review 01, change C).
#include <memory>
#include <vector>

#include "model/lookahead.hpp"
#include "qe_test.hpp"

using qe::model::AheadSlot;
using qe::model::Lookahead;

namespace {
// 2 layers (lo 2) x 8 experts, 3 slots of 64 bytes; no threads, no reads
struct Rig {
    Lookahead la;
    std::vector<uint8_t> buf;
    Rig() {
        la.lo = 2;
        la.hi = 4;
        la.n_expert = 8;
        la.nslots = 3;
        la.slot_bytes = 64;
        buf.resize((size_t) la.nslots * la.slot_bytes);
        la.buf = buf.data();
        la.slots = std::make_unique<AheadSlot[]>((size_t) la.nslots);
        la.where = std::make_unique<std::atomic<int>[]>((size_t) (la.hi - la.lo) * (size_t) la.n_expert);
        for (int i = 0; i < (la.hi - la.lo) * (int) la.n_expert; ++i) la.where[(size_t) i].store(-1);
    }
    int where(int l, int e) const { return la.where[(size_t) (l - la.lo) * (size_t) la.n_expert + (size_t) e].load(); }
    void ready(int q) { la.slots[(size_t) q].state.store(2); }   // as a finished read leaves it
};
}  // namespace

TEST(lookahead_claim_publishes_a_reading_slot) {
    Rig r;
    const int q = r.la.claim(3, 5);
    CHECK(q >= 0);
    CHECK(r.la.slots[(size_t) q].state.load() == 1);   // reading
    CHECK(r.la.slots[(size_t) q].l.load() == 3 && r.la.slots[(size_t) q].e.load() == 5);
    CHECK(r.where(3, 5) == q);
}

TEST(lookahead_get_while_reading_then_ready_holds_a_ref) {
    Rig r;
    const int q = r.la.claim(2, 1);
    int slot = -9;
    bool reading = false;
    CHECK(r.la.get(2, 1, slot, reading) == nullptr);   // still being read: the caller may wait for it
    CHECK(reading && slot == q && r.la.slots[(size_t) q].refs.load() == 1);
    r.ready(q);
    const uint8_t* b = r.la.get(2, 1, slot, reading);
    CHECK(b == r.buf.data() + (size_t) q * r.la.slot_bytes && !reading && slot == q);
    CHECK(r.la.slots[(size_t) q].refs.load() == 2);
    CHECK(r.la.get(2, 2, slot, reading) == nullptr && slot == -1 && !reading);   // never claimed
}

TEST(lookahead_full_slots_refuse_and_the_oldest_free_ready_slot_is_reused) {
    Rig r;
    const int a = r.la.claim(2, 0), b = r.la.claim(2, 1), c = r.la.claim(2, 2);
    CHECK(a >= 0 && b >= 0 && c >= 0 && a != b && b != c && a != c);
    CHECK(r.la.claim(2, 3) == -1);   // all three still reading
    r.ready(a);
    r.ready(b);
    int slot = -1;
    bool reading = false;
    CHECK(r.la.get(2, 0, slot, reading) != nullptr);   // a is held by a reader (refs 1): not evictable
    const int d = r.la.claim(3, 7);
    CHECK(d == b);   // the ready, unreferenced one goes; a stays
    CHECK(r.where(2, 1) == -1 && r.where(3, 7) == b && r.where(2, 0) == a);
    r.la.slots[(size_t) a].refs.fetch_sub(1);         // the reader lets go of a
    r.ready(d);
    // both ready and free now: the older stamp (a, claimed first) goes first
    CHECK(r.la.claim(3, 6) == a);
    CHECK(r.where(2, 0) == -1);
}

TEST(lookahead_a_failed_read_keeps_a_newer_claims_mapping) {
    // Nyx review 05: two claimers both saw the expert absent before either published. The newer slot's read finished
    // first, then the older read failed. The failure must not clear the mapping the newer slot owns now.
    Rig r;
    const int old = r.la.claim(2, 1), fresh = r.la.claim(2, 1);
    CHECK(old >= 0 && fresh >= 0 && old != fresh && r.where(2, 1) == fresh);
    r.ready(fresh);
    r.la.abandon(old, 2, 1);
    CHECK(r.where(2, 1) == fresh);   // still names the ready slot
    CHECK(r.la.slots[(size_t) old].state.load() == 0 && r.la.slots[(size_t) old].l.load() == -1);
    int slot = -1;
    bool reading = false;
    CHECK(r.la.get(2, 1, slot, reading) == r.buf.data() + (size_t) fresh * r.la.slot_bytes && slot == fresh);
    // a failed read that still owns its mapping clears it
    const int q = r.la.claim(3, 4);
    CHECK(q >= 0 && r.where(3, 4) == q);
    r.la.abandon(q, 3, 4);
    CHECK(r.where(3, 4) == -1 && r.la.slots[(size_t) q].state.load() == 0);
}

TEST(lookahead_upload_slots_go_back_only_after_the_wait) {
    Rig r;
    const int a = r.la.claim(2, 0), b = r.la.claim(2, 1);
    r.ready(a);
    r.ready(b);
    r.la.slots[(size_t) a].refs.fetch_add(1);
    r.la.slots[(size_t) b].refs.fetch_add(1);
    r.la.pc_held = {a, b};
    int waits = 0;
    CHECK(!r.la.release_uploaded([&] { ++waits; return false; }));   // not confirmed: nothing released
    CHECK(waits == 1 && r.la.pc_held.size() == 2 && r.la.slots[(size_t) a].refs.load() == 1);
    CHECK(r.la.release_uploaded([&] { ++waits; return true; }));
    CHECK(waits == 2 && r.la.pc_held.empty());
    CHECK(r.la.slots[(size_t) a].refs.load() == 0 && r.la.slots[(size_t) b].refs.load() == 0);
    CHECK(r.la.release_uploaded([&] { ++waits; return true; }) && waits == 2);   // nothing held: no wait at all
}

TEST(lookahead_demand_reads_queue_in_routing_order) {
    Rig r;
    r.la.queue_demand({5, 6});
    r.la.queue_demand({});
    r.la.queue_demand({7});
    CHECK(r.la.dq.size() == 3 && r.la.dq[0] == 5 && r.la.dq[1] == 6 && r.la.dq[2] == 7);
}
