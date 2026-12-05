#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace qe::model {

// The five arrays consumed by native_expert_grouped. Its resident-hit plan has separate storage.
struct NativeGroupPlan {
    unsigned long long* ptr;
    int32_t *start, *dst, *tok, *groups;

    static size_t bytes(size_t g, size_t n) {
        return g * sizeof(unsigned long long) + (g + 1 + 2 * n + 1) * sizeof(int32_t);
    }
    static NativeGroupPlan at(void* buffer, size_t g, size_t n) {
        auto* ptr = static_cast<unsigned long long*>(buffer);
        auto* start = reinterpret_cast<int32_t*>(ptr + g);
        auto* dst = start + g + 1;
        auto* tok = dst + n;
        return {ptr, start, dst, tok, tok + n};
    }
    void write(const std::vector<unsigned long long>& group_ptr, const std::vector<int32_t>& group_start,
               const std::vector<int32_t>& entry_dst, const std::vector<int32_t>& entry_tok) const {
        std::memcpy(ptr, group_ptr.data(), group_ptr.size() * sizeof(*ptr));
        std::memcpy(start, group_start.data(), group_start.size() * sizeof(*start));
        std::memcpy(dst, entry_dst.data(), entry_dst.size() * sizeof(*dst));
        std::memcpy(tok, entry_tok.data(), entry_tok.size() * sizeof(*tok));
        *groups = static_cast<int32_t>(group_ptr.size());
    }
};

}  // namespace qe::model
