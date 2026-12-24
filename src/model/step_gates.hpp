// QE_SPLIT_AHEAD: a decode step of a model that is split between the card and the processor, queued whole.
//
// Layer by layer, such a step stops 40 times: the card works up to a layer's routing, the host waits for it, reads which
// experts are missing, computes them and only then launches the rest of the layer. Each stop costs launches, waiting for the
// driver and (on Windows) interrupts, even when no expert is missing. Queued whole, the card runs all layers by itself. Per
// layer the router's launch leaves the chosen experts in memory both can see (native_router.hpp, RouterTell), and the inputs
// of the tokens that need an expert the card lacks; where the rows are added up, the card waits for `ready`, which the
// processor sets when the missing ones are written (device_plan.hpp, combine_when_ready). The arithmetic is that of the step
// layer by layer. Which experts are missing each side finds out by itself, the card from its table and the processor from its
// list; both note it, and a step in which they differ is a failure (`differ`).
//
// Three cache lines a layer, because the processor polls some while the card polls others. They are reset before a step, when
// nothing on the card can still read them.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include <immintrin.h>

namespace qe::model {

struct StepGates {
    static constexpr int kLine = 64, kTokens = 8, kPicks = 8;   // bytes; tokens a step at most; experts a token
    static_assert(kTokens * kPicks <= 64);   // an entry, token * kPicks + rank, is a bit of a word
    static constexpr bool fits(int64_t experts, int64_t picks) { return experts <= 256 && picks == kPicks; }   // a byte an expert
    uint8_t* host = nullptr;   // page-locked and mapped; null: no gates
    uint8_t* card = nullptr;   // the same memory through the card's addresses
    int layers = 0;

    static constexpr size_t bytes(int layers) { return (size_t) (3 * layers + 1) * kLine; }
    // [kTokens] a token's experts, a byte each; 0 (expert 0 eight times, which no router chooses): not there yet
    static unsigned long long* experts(uint8_t* base, int l) { return (unsigned long long*) (base + (size_t) (3 * l) * kLine); }
    // the entries whose expert the card lacks; once this is not 0, the inputs of their tokens are there
    static unsigned long long* inputs(uint8_t* base, int l) { return (unsigned long long*) (base + (size_t) (3 * l + 1) * kLine); }
    static int32_t* waited(uint8_t* base, int l) { return (int32_t*) (inputs(base, l) + 1); }   // [kTokens] nanoseconds the card waited
    static int32_t* ready(uint8_t* base, int l) { return (int32_t*) (base + (size_t) (3 * l + 2) * kLine); }
    static unsigned long long* served(uint8_t* base, int l) { return (unsigned long long*) ready(base, l) + 1; }   // the entries the processor computed
    int32_t* late(uint8_t* base) const { return (int32_t*) (base + (size_t) (3 * layers) * kLine); }

    void reset() {
        std::memset(host, 0, bytes(layers));
        std::atomic_thread_fence(std::memory_order_release);   // before the launch that reads them
    }
    // The processor's side of layer l. `routed`: the experts of all T tokens are there, and `chosen` reads them; `sent`: so are
    // the inputs, where the card lacks an expert. CUDA stores a token's eight bytes whole; PCI Express by itself promises only
    // four at a time. Four different experts are never all 0, so each half shows by itself that it has arrived.
    bool routed(int l, int T) const {
        for (int t = 0; t < T; ++t) {
            const unsigned long long w = word(experts(host, l) + t);
            if ((w & 0xffffffffull) == 0 || w >> 32 == 0) return false;
        }
        return true;
    }
    void chosen(int l, int T, int32_t* ids) const {
        for (int t = 0; t < T; ++t) {
            const unsigned long long w = word(experts(host, l) + t);
            for (int e = 0; e < kPicks; ++e) ids[t * kPicks + e] = (int32_t) (w >> (8 * e) & 255);
        }
    }
    bool sent(int l) const { return word(inputs(host, l)) != 0; }
    void open(int l, unsigned long long computed = 0) const {   // computed: the entries whose rows the processor has written
        *served(host, l) = computed;
        put(ready(host, l), 1);
    }
    // Waits for `there()`. `running` is asked about once a millisecond; when it says no, the wait ends (the card stopped).
    template <class There, class Running>
    static bool wait(There&& there, Running&& running) {
        for (uint32_t spins = 1; !there(); ++spins) {
            _mm_pause();
            if ((spins & 0xffffu) == 0 && !running() && !there()) return false;
        }
        return true;
    }
    // After a step that went through: the first layer in which the two sides did not find the same entries missing, or -1.
    // Otherwise the card may add up a row that an older step left there, and nothing else would show it.
    int differ() const {
        for (int l = 0; l < layers; ++l)
            if (word(inputs(host, l)) != *served(host, l)) return l;
        return -1;
    }
    // After the step: how long the card waited in layer l.
    int32_t waited_ns(int l) const { return *std::max_element(waited(host, l), waited(host, l) + kTokens); }
    // After an error: no kernel waits any longer. The step's result is worthless.
    void give_up() const {
        put(late(host), 1);
        for (int l = 0; l < layers; ++l) open(l);
    }
    bool gave_up() const { return get(late(host)) != 0; }

private:
    static unsigned long long word(unsigned long long* p) { return std::atomic_ref<unsigned long long>(*p).load(std::memory_order_acquire); }
    static int32_t get(int32_t* p) { return std::atomic_ref<int32_t>(*p).load(std::memory_order_acquire); }
    static void put(int32_t* p, int32_t v) { std::atomic_ref<int32_t>(*p).store(v, std::memory_order_release); }
};

// After the processor was held up, steps go layer by layer for a while. They take up to 6% longer that way (MEASURED), and another
// hold-up would cost another reply. Every further time the pause is twice as long, up to about a million steps.
struct StepPause {
    int left = 0, next = 5000;   // steps; about a minute of writing
    void begin() {
        left = next;
        next = std::min(2 * next, 1 << 20);
    }
    bool over() {   // asked once a step
        if (left == 0) return true;
        --left;
        return false;
    }
};

}  // namespace qe::model
