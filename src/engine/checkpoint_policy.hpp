#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace qe::engine {

// GEN ckpt=0 may resume, but the state it produces cannot be continued, even after STOP.
struct GenerationCheckpoints {
    std::vector<int32_t>& session;
    bool keep_session;
    bool use_cache;

    GenerationCheckpoints(std::vector<int32_t>& tokens, bool image, int ckpt, size_t slots)
        : session(tokens), keep_session(!image && ckpt != 0), use_cache(!image && slots != 0) {}
    GenerationCheckpoints(const GenerationCheckpoints&) = delete;
    GenerationCheckpoints& operator=(const GenerationCheckpoints&) = delete;
    ~GenerationCheckpoints() { if (!keep_session) session.clear(); }
    bool may_save() const { return use_cache && keep_session; }
};

// A later LOAD may reuse this id for different weights or a different scale.
template<class Checkpoint>
void forget_adapter_checkpoints(const std::string& id, std::vector<Checkpoint>& checkpoints,
                                std::vector<int32_t>& session, std::string& session_tag,
                                std::vector<int32_t>& cells, std::string& cells_tag) {
    std::erase_if(checkpoints, [&](const Checkpoint& c) { return c.tag == id; });
    if (session_tag == id) { session.clear(); session_tag.clear(); }
    if (cells_tag == id) { cells.clear(); cells_tag.clear(); }
}

// Evict non-roots first, then by LRU. Reuse the first victim's pinned buffer for the incoming snapshot.
// Test its exact serialized size before touching any victim, including when the byte sum would overflow.
template<class Checkpoint>
bool make_checkpoint_room(std::vector<Checkpoint>& checkpoints, Checkpoint& incoming, size_t slots,
                          size_t budget, size_t state_bytes, size_t cell_bytes) {
    if (slots == 0 || state_bytes > budget || cell_bytes > budget - state_bytes) return false;
    const size_t retained_limit = budget - state_bytes - cell_bytes;
    size_t retained_bytes = 0;
    for (const auto& c : checkpoints) retained_bytes += c.snap.bytes;
    while (!checkpoints.empty() && (checkpoints.size() >= slots || retained_bytes > retained_limit)) {
        const auto victim = std::min_element(checkpoints.begin(), checkpoints.end(), [](const auto& a, const auto& b) {
            return std::make_pair(a.root, a.used) < std::make_pair(b.root, b.used);
        });
        retained_bytes -= victim->snap.bytes;
        if (!incoming.snap.host) incoming.snap = std::move(victim->snap);
        checkpoints.erase(victim);
    }
    return true;
}

}  // namespace qe::engine
