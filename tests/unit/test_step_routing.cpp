// model/step_routing.hpp: where the card and the host leave a window's routing, and how a caller reads it.
#include <cstdint>
#include <cstring>
#include <set>
#include <vector>

#include "model/step_routing.hpp"
#include "qe_test.hpp"

using qe::model::RoutingRecord;
using qe::model::StepRouting;

namespace {
constexpr int kLayers = 3, kMost = 4, kPicks = 2;
struct Record {
    RoutingRecord r;
    std::vector<uint8_t> memory;
    Record() {
        r.shape(kLayers, kMost, kPicks);
        memory.assign(r.bytes(), 0xee);
        r.place(memory.data(), memory.data());
    }
    void card(int layer, int token, int first, int tokens = 1) {   // as the router's kernel leaves a call's choice
        for (int i = 0; i < tokens * kPicks; ++i) {
            r.card_ids(layer, token)[i] = first + i;
            r.card_weights(layer, token)[i] = (float) (first + i) / 256.0f;
        }
    }
};
}  // namespace

TEST(step_routing_reads_what_the_card_wrote_for_every_window_size) {
    Record m;
    for (int T : {4, 1, 3}) {
        m.r.begin(T);
        for (int l = 0; l < kLayers; ++l) m.card(l, 0, 10 * T + 100 * l, T);
        const StepRouting s = m.r.last;
        CHECK(s.layers == kLayers && s.tokens == T && s.picks == kPicks);
        for (int l = 0; l < kLayers; ++l)
            for (int t = 0; t < T; ++t)
                for (int k = 0; k < kPicks; ++k) {
                    const int want = 10 * T + 100 * l + t * kPicks + k;
                    CHECK(s.ids[s.at(l, t, k)] == want && s.weights[s.at(l, t, k)] == (float) want / 256.0f);
                }
    }
}

TEST(step_routing_token_by_token_is_the_window_at_once) {
    Record a, b;
    a.r.begin(3);
    b.r.begin(3);
    for (int l = 0; l < kLayers; ++l) {
        a.card(l, 0, 50 * l, 3);
        for (int t = 0; t < 3; ++t) b.card(l, t, 50 * l + t * kPicks);
    }
    CHECK(a.memory == b.memory);
}

TEST(step_routing_a_layer_nobody_decides_about_is_the_cards) {
    Record m;
    const int first[kMost * kPicks] = {0, 1, -1, -2, 3, 0, 0, 0};
    m.r.begin(3);
    m.r.decided(1, first);
    for (int l = 0; l < kLayers; ++l)
        for (int i = 0; i < 3 * kPicks; ++i) CHECK(m.r.last.kind[m.r.last.at(l) + (size_t) i] == (l == 1 ? first[i] : 0));
    m.r.begin(1);   // the next window starts afresh
    for (int l = 0; l < kLayers; ++l)
        for (int i = 0; i < kPicks; ++i) CHECK(m.r.last.kind[m.r.last.at(l) + (size_t) i] == 0);
}

TEST(step_routing_a_window_that_fails_leaves_none) {
    Record m;
    const auto window = [&](bool through) {
        RoutingRecord::Window of{m.r};
        m.r.begin(2);
        m.card(0, 0, 7, 2);
        return of.through = through;
    };
    CHECK(window(true) && m.r.last.tokens == 2 && m.r.last.ids[0] == 7);
    CHECK(!window(false) && m.r.last.layers == 0 && m.r.last.tokens == 0 && m.r.last.ids == nullptr && m.r.last.weights == nullptr && m.r.last.kind == nullptr);
    CHECK(window(true) && m.r.last.tokens == 2);   // the next one is whole again
}

TEST(step_routing_stays_inside_its_memory) {
    Record m;
    m.r.begin(kMost);
    CHECK((uint8_t*) (m.r.card_ids(kLayers - 1, kMost - 1) + kPicks) == (uint8_t*) m.r.card_weights(0, 0));
    CHECK((uint8_t*) (m.r.card_weights(kLayers - 1, kMost - 1) + kPicks) == m.memory.data() + m.memory.size());
}
