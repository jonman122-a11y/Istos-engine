// Where a window's tokens went: each layer's experts for each token, the weight each expert's output was added with, and who
// computed it (GpuLayerReplay::keep_routing).
//
// The card writes experts and weights into page-locked memory right behind each layer's router, with one small kernel that is
// part of the recorded graphs. Nothing waits for them inside the step: they are complete when the window's own wait is over.
// Who computes what is noted by the host where it decides that; a layer that the card plans by itself never asks the host, and
// is computed on the card whole. The scores are the same bits with and without all this.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace qe::model {

struct StepRouting {
    int layers = 0, tokens = 0, picks = 0;   // picks: experts a token
    const int32_t* ids = nullptr;            // [layer][token][rank], in the router's order
    const float* weights = nullptr;          // as applied, normalised; an expert that was left out keeps its weight here
    const int8_t* kind = nullptr;            // 0 card, 1 card over PCI Express, -1 processor, -2 left out, 3 processor in float64
    size_t at(int layer, int token = 0, int rank = 0) const {
        return ((size_t) layer * (size_t) tokens + (size_t) token) * (size_t) picks + (size_t) rank;
    }
};

// Its memory. The arrays are packed for the window's own number of tokens; a recorded graph belongs to one number of tokens, so
// the places it writes to never move.
struct RoutingRecord {
    bool on = false;
    int layers = 0, most = 0, picks = 0;   // most: tokens a window at most
    uint8_t* host = nullptr;               // the experts, then the weights; null: not there yet
    uint8_t* card = nullptr;               // the same memory through the card's addresses
    StepRouting last;                      // the window that runs, or ran last

    size_t cells() const { return (size_t) layers * (size_t) most * (size_t) picks; }
    size_t bytes() const { return cells() * (sizeof(int32_t) + sizeof(float)); }
    void shape(int n_layers, int most_tokens, int n_picks) {
        layers = n_layers;
        most = most_tokens;
        picks = n_picks;
        kind_.assign(cells(), 0);
    }
    void place(void* host_memory, void* card_address) {
        host = (uint8_t*) host_memory;
        card = (uint8_t*) card_address;
    }
    // Before a window's first launch: every layer is the card's until the host decides otherwise.
    void begin(int tokens) {
        last = {layers, tokens, picks, (const int32_t*) host, (const float*) (host + cells() * sizeof(int32_t)), kind_.data()};
        std::fill(kind_.begin(), kind_.end(), (int8_t) 0);
    }
    // Around a window. One that fails leaves no routing: its layers would be its own up to the failure and an older window's after it.
    struct Window {
        RoutingRecord& of;
        bool through = false;
        ~Window() { if (!through) of.last = {}; }
    };
    int32_t* card_ids(int layer, int token) const { return (int32_t*) card + last.at(layer, token); }
    float* card_weights(int layer, int token) const { return (float*) (card + cells() * sizeof(int32_t)) + last.at(layer, token); }
    void decided(int layer, const int* kind) {   // [token][rank]
        for (size_t i = 0, n = (size_t) last.tokens * (size_t) picks; i < n; ++i) kind_[last.at(layer) + i] = (int8_t) kind[i];
    }

private:
    std::vector<int8_t> kind_;
};

}  // namespace qe::model
