// model/step_gates.hpp: the processor's side of a split step that is queued whole. A thread plays the card.
#include <atomic>
#include <cstdint>
#include <set>
#include <thread>

#include "model/step_gates.hpp"
#include "qe_test.hpp"

using qe::model::StepGates;
using qe::model::StepPause;

namespace {
constexpr int kLayers = 5;
struct Gates {
    alignas(64) uint8_t mem[StepGates::bytes(kLayers)] = {};
    StepGates g;
    Gates() { g.host = mem; g.card = mem; g.layers = kLayers; }
};
int32_t seen(int32_t* p) { return std::atomic_ref<int32_t>(*p).load(std::memory_order_acquire); }
void set(unsigned long long* p, unsigned long long v = 1) { std::atomic_ref<unsigned long long>(*p).store(v, std::memory_order_release); }
unsigned long long pack(int first) {   // the experts first, first + 1, ...
    unsigned long long w = 0;
    for (int e = 0; e < StepGates::kPicks; ++e) w |= (unsigned long long) (uint8_t) (first + e) << (8 * e);
    return w;
}
void tell(Gates& t, int l, int token, unsigned long long w) {
    std::atomic_ref<unsigned long long>(StepGates::experts(t.mem, l)[token]).store(w, std::memory_order_relaxed);
}
}  // namespace

TEST(step_gates_both_sides_poll_lines_of_their_own) {
    Gates t;
    std::set<ptrdiff_t> lines;
    const auto line = [&](void* p) { return ((uint8_t*) p - t.mem) / StepGates::kLine; };
    for (int l = 0; l < kLayers; ++l) {
        lines.insert({line(StepGates::experts(t.mem, l)), line(StepGates::inputs(t.mem, l)), line(StepGates::ready(t.mem, l))});
        CHECK(line(StepGates::experts(t.mem, l) + StepGates::kTokens - 1) == line(StepGates::experts(t.mem, l)));
        CHECK(line(StepGates::waited(t.mem, l) + StepGates::kTokens - 1) == line(StepGates::inputs(t.mem, l)));
        CHECK(line(StepGates::served(t.mem, l)) == line(StepGates::ready(t.mem, l)));
    }
    lines.insert(line(t.g.late(t.mem)));
    CHECK(lines.size() == (size_t) (3 * kLayers + 1));
    CHECK((size_t) (*lines.rbegin() + 1) * StepGates::kLine == StepGates::bytes(kLayers));
}

TEST(step_gates_know_which_experts_every_token_chose) {
    Gates t;
    t.g.reset();
    CHECK(!t.g.routed(2, 3));
    tell(t, 2, 0, pack(0));
    tell(t, 2, 2, pack(248));
    CHECK(t.g.routed(2, 1) && !t.g.routed(2, 3));   // the second token is still missing
    tell(t, 2, 1, pack(100) & 0xffffffffull);   // the first half of its experts, then the other half
    CHECK(!t.g.routed(2, 3));
    tell(t, 2, 1, pack(100) & ~0xffffffffull);
    CHECK(!t.g.routed(2, 3));
    tell(t, 2, 1, pack(100));
    CHECK(t.g.routed(2, 3) && !t.g.routed(1, 1));
    int32_t ids[3 * StepGates::kPicks];
    t.g.chosen(2, 3, ids);
    for (int e = 0; e < StepGates::kPicks; ++e) CHECK(ids[e] == e && ids[8 + e] == 100 + e && ids[16 + e] == 248 + e);
}

TEST(step_gates_hand_rows_over_layer_by_layer) {
    Gates t;
    int input[kLayers] = {}, rows[kLayers] = {}, got[kLayers] = {};
    for (int step = 1; step <= 200; ++step) {
        t.g.reset();
        std::thread card([&] {
            for (int l = 0; l < kLayers; ++l) {
                tell(t, l, 0, pack(step % 100 + l));
                input[l] = step * 10 + l;
                set(StepGates::inputs(t.mem, l));
                while (seen(StepGates::ready(t.mem, l)) == 0) std::this_thread::yield();
                got[l] = rows[l];
            }
        });
        bool all = true;
        for (int l = 0; l < kLayers; ++l) {
            int32_t ids[StepGates::kPicks];
            all = StepGates::wait([&] { return t.g.routed(l, 1); }, [] { return true; }) && all;
            t.g.chosen(l, 1, ids);
            all = StepGates::wait([&] { return t.g.sent(l); }, [] { return true; }) && ids[0] == step % 100 + l && all;
            rows[l] = 2 * input[l];
            t.g.open(l);
        }
        card.join();
        CHECK(all && !t.g.gave_up());
        for (int l = 0; l < kLayers; ++l) CHECK(got[l] == 2 * (step * 10 + l));
    }
}

TEST(step_gates_both_sides_must_find_the_same_experts_missing) {
    Gates t;
    t.g.reset();
    CHECK(t.g.differ() == -1);   // nothing missing anywhere
    const unsigned long long some = 1ull << 63 | 1ull << 8 | 1;   // the first and last entry of a step and one of its second token
    set(StepGates::inputs(t.mem, 1), some);
    t.g.open(0);
    t.g.open(1, some);
    CHECK(t.g.sent(1) && !t.g.sent(0) && t.g.differ() == -1);
    t.g.open(1, some & ~(1ull << 8));   // the card waited for a row that nobody wrote, beside two that came
    CHECK(t.g.differ() == 1);
    t.g.open(1, some);
    t.g.open(3, 4);   // the processor computed one that the card has
    CHECK(t.g.differ() == 3);
    t.g.reset();
    CHECK(t.g.differ() == -1 && !t.g.sent(1));
}

TEST(step_gates_take_a_byte_an_expert_and_eight_a_token) {
    CHECK(StepGates::fits(256, 8) && !StepGates::fits(512, 8) && !StepGates::fits(256, 10));
}

TEST(step_pause_is_twice_as_long_each_time) {
    StepPause p;
    CHECK(p.over() && p.over());
    for (int steps : {5000, 10000, 20000}) {
        p.begin();
        int n = 0;
        while (!p.over()) ++n;
        CHECK(n == steps && p.over());
    }
    for (int i = 0; i < 40; ++i) p.begin();
    CHECK(p.left == 1 << 20);
}

TEST(step_gates_waiting_ends_when_the_card_stops) {
    Gates t;
    t.g.reset();
    int asked = 0;
    const auto there = [&] { return t.g.sent(3); };
    CHECK(!StepGates::wait(there, [&] { return ++asked < 4; }));
    CHECK(asked == 4);
    // a flag that comes with the last question still counts
    CHECK(StepGates::wait(there, [&] { set(StepGates::inputs(t.mem, 3)); return false; }));
}

TEST(step_gates_giving_up_opens_every_layer) {
    Gates t;
    t.g.reset();
    t.g.give_up();
    CHECK(t.g.gave_up());
    for (int l = 0; l < kLayers; ++l) CHECK(seen(StepGates::ready(t.mem, l)) == 1);
    StepGates::waited(t.mem, 1)[2] = 700;
    CHECK(t.g.waited_ns(1) == 700 && t.g.waited_ns(0) == 0);
    t.g.reset();
    CHECK(!t.g.gave_up() && t.g.waited_ns(1) == 0);
    for (int l = 0; l < kLayers; ++l) CHECK(seen(StepGates::ready(t.mem, l)) == 0 && !t.g.sent(l) && !t.g.routed(l, 1));
}
