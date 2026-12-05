#include "engine/checkpoint_policy.hpp"
#include "qe_test.hpp"

#include <limits>

namespace {

struct Checkpoint {
    std::string tag;
    struct { const int* host; size_t bytes; } snap;
    uint64_t used;
    bool root;
};
const int buffer = 0;
using qe::engine::GenerationCheckpoints;
using qe::engine::forget_adapter_checkpoints;
using qe::engine::make_checkpoint_room;

TEST(unloading_an_adapter_forgets_all_of_its_checkpoints_and_cells) {
    std::vector<Checkpoint> saved{{"", {&buffer, 1}, 1, true}, {"a", {&buffer, 2}, 2, true},
                                  {"b", {&buffer, 3}, 3, false}, {"a", {&buffer, 4}, 4, false}};
    std::vector<int32_t> live{1}, cells{2, 3};
    std::string live_tag = "b", cell_tag = "a";
    forget_adapter_checkpoints("a", saved, live, live_tag, cells, cell_tag);
    CHECK(saved.size() == 2);
    CHECK(saved.at(0).tag.empty());
    CHECK(saved.at(1).tag == "b");
    CHECK(live.size() == 1 && live_tag == "b");
    CHECK(cells.empty() && cell_tag.empty());
    // Unloading the other adapter while the base owns the physical cells leaves those cells available.
    cells = {4};
    forget_adapter_checkpoints("b", saved, live, live_tag, cells, cell_tag);
    CHECK(saved.size() == 1 && saved.front().tag.empty());
    CHECK(live.empty() && live_tag.empty());
    CHECK(cells.size() == 1 && cell_tag.empty());
}

TEST(oversize_checkpoint_preserves_every_victim_and_its_buffer) {
    std::vector<Checkpoint> saved{{"root", {&buffer, 6}, 2, true}, {"turn", {&buffer, 4}, 1, false}};
    Checkpoint incoming{};
    CHECK(!make_checkpoint_room(saved, incoming, 2, 10, 7, 4));
    CHECK(!make_checkpoint_room(saved, incoming, 2, 10, 11, 0));
    CHECK(!make_checkpoint_room(saved, incoming, 2, 10, 1, std::numeric_limits<size_t>::max()));
    CHECK(!make_checkpoint_room(saved, incoming, 0, 10, 2, 2));
    CHECK(saved.size() == 2 && incoming.snap.host == nullptr);
    CHECK(saved.at(0).tag == "root" && saved.at(0).snap.bytes == 6 && saved.at(0).used == 2);
    CHECK(saved.at(1).tag == "turn" && saved.at(1).snap.bytes == 4 && saved.at(1).used == 1);
}

TEST(checkpoint_room_obeys_byte_and_slot_boundaries_and_protects_roots) {
    std::vector<Checkpoint> saved{{"root", {&buffer, 6}, 1, true}, {"new", {&buffer, 2}, 3, false},
                                  {"old", {&buffer, 2}, 2, false}};
    Checkpoint incoming{};
    CHECK(make_checkpoint_room(saved, incoming, 3, 10, 1, 1));
    CHECK(saved.size() == 2 && saved.at(0).tag == "root" && saved.at(1).tag == "new");
    CHECK(incoming.snap.host == &buffer && incoming.snap.bytes == 2);
    Checkpoint exact{};
    CHECK(make_checkpoint_room(saved, exact, 3, 10, 1, 1));
    CHECK(saved.size() == 2 && exact.snap.host == nullptr);
    CHECK(make_checkpoint_room(saved, exact, 3, 10, 8, 2));
    CHECK(saved.empty() && exact.snap.bytes == 2);

    // A reusable buffer can be larger than the new payload. Its full capacity still fits with the survivors.
    saved = {{"root", {&buffer, 3}, 1, true}, {"turn", {&buffer, 7}, 2, false}};
    Checkpoint small{};
    CHECK(make_checkpoint_room(saved, small, 2, 10, 1, 1));
    CHECK(saved.size() == 1 && small.snap.bytes == 7 && saved.front().snap.bytes + small.snap.bytes == 10);
}

TEST(one_shot_gen_may_restore_but_cannot_park_or_continue_on_any_return) {
    std::vector<int32_t> live{1, 2};
    auto generate = [&](bool image, int ckpt, size_t slots, bool cancel) {
        GenerationCheckpoints policy(live, image, ckpt, slots);
        CHECK(policy.use_cache == (!image && slots != 0));
        CHECK(policy.may_save() == (!image && slots != 0 && ckpt != 0));
        live.push_back(3);
        if (cancel) return;
        live.push_back(4);
    };
    generate(false, 0, 6, true);
    CHECK(live.empty());
    generate(false, 0, 6, false);
    CHECK(live.empty());
    generate(false, 1, 6, false);
    CHECK(live.size() == 2);
    generate(false, 1, 0, true);
    CHECK(live.size() == 3);
    generate(true, 1, 6, true);
    CHECK(live.empty());
}

}  // namespace
