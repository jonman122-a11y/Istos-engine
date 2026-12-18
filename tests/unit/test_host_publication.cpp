#include <cstring>

#include "model/host_store.hpp"
#include "qe_test.hpp"

using qe::model::HostStore;

namespace {

uint8_t* carve(HostStore& store, size_t bytes) {
    std::lock_guard<std::mutex> lock(store.mu);
    return store.carve(bytes);
}

void check_competing_publications(size_t incoming_size, size_t outgoing_size, bool staged) {
    HostStore store;
    store.init(0, 1, 2);
    store.cap = (staged ? 0 : incoming_size) + 2 * outgoing_size;
    auto& outgoing_slot = store.at(0, 0);
    auto& incoming_slot = store.at(0, 1);
    uint8_t* incoming = nullptr;
    if (!staged) {
        incoming = carve(store, incoming_size);
        CHECK(incoming != nullptr);
        if (!incoming) return;
        std::memset(incoming, 1, incoming_size);
        CHECK(store.publish(incoming_slot, incoming_size, incoming) == incoming);
    }

    uint8_t* pending = carve(store, outgoing_size);
    uint8_t* prompt = carve(store, outgoing_size);
    CHECK(pending != nullptr && prompt != nullptr && pending != prompt);
    if (!pending || !prompt) return;
    std::memset(prompt, 2, outgoing_size);
    CHECK(store.publish(outgoing_slot, outgoing_size, prompt) == prompt);
    CHECK(carve(store, outgoing_size) == nullptr);

    // Simulate completion of the pending copy after the prompt's read has published the same expert.
    std::memset(pending, 2, outgoing_size);
    CHECK(store.publish(outgoing_slot, outgoing_size, pending) == prompt);
    CHECK(outgoing_slot.load(std::memory_order_acquire) == prompt);
    CHECK(prompt[outgoing_size - 1] == 2);
    CHECK(incoming_slot.load(std::memory_order_acquire) == incoming);
    if (!staged) store.retire(1, incoming_size, incoming);

    CHECK(incoming_slot.load(std::memory_order_acquire) == nullptr);
    CHECK(carve(store, incoming_size) == incoming);
    CHECK(carve(store, outgoing_size) == pending);
    CHECK(carve(store, outgoing_size) == nullptr);
    CHECK(outgoing_slot.load(std::memory_order_acquire) == prompt);
    CHECK(store.bytes == store.cap);
}

}  // namespace

TEST(host_publication_recovers_the_loser_at_its_original_size) {
    check_competing_publications(64, 128, false);
    check_competing_publications(128, 64, false);
    check_competing_publications(64, 128, true);
    check_competing_publications(128, 64, true);
}
