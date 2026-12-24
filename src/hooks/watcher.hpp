// Sees a text on its way through a model's layers and may change it. Nothing is read back for a layer it does not ask for.
#pragma once
#include <cstdint>

namespace qe::hooks {

struct Watcher {
    uint32_t first_layer = 0;   // Reading starts here, from what before() returns.
    virtual ~Watcher() = default;
    virtual const float* before(uint32_t pos) = 0;
    virtual bool sees_state(uint32_t layer) = 0;
    virtual bool sees_experts(uint32_t layer) = 0;
    // rows: tokens x the state's width. True: the rows were changed.
    virtual bool state(uint32_t layer, float* rows, uint32_t tokens, uint32_t pos) = 0;
    // rows: tokens x picks x an expert's width, each before it is multiplied by its share.
    virtual bool experts(uint32_t layer, const uint32_t* ids, const float* share, float* rows, uint32_t tokens, uint32_t pos) = 0;
};

}  // namespace qe::hooks
