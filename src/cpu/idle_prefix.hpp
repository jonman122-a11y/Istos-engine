// Single-owner idle preparation. Only the serve thread touches the live KV.
#pragma once
#include "prefix_checkpoint.hpp"

namespace qe::cpu {
// The public header alone can consume almost all of the usual 64 MiB.
// Count it, the committed snapshot and the new candidate against one ceiling.
constexpr size_t idle_cache_bytes = 256u * 1024u * 1024u;
constexpr bool admit_extended_prefix(uint64_t available, uint64_t reserve, uint64_t commit_free,
                                     uint64_t process_commit, size_t bytes) {
    constexpr uint64_t margin = 256ull << 20;
    constexpr uint64_t commit_limit = 4096ull << 20;
    return bytes > 0 && bytes <= idle_cache_bytes && available >= reserve &&
        available - reserve >= margin + bytes && commit_free >= margin + bytes &&
        process_commit <= commit_limit - margin - bytes;
}

class IdlePrefix {
    std::array<int32_t, max_prefix_context> tokens_{};
    int used_ = 0, ready_ = 0, target_ = 0;
    bool started_ = false;

public:
    ~IdlePrefix() { clear(); }

    void clear() {
        auto* dst = static_cast<volatile int32_t*>(tokens_.data());
        for (int i = 0; i < used_; ++i) dst[i] = 0;
        used_ = ready_ = target_ = 0;
        started_ = false;
    }

    void seed(std::span<const int32_t> prompt) {
        clear();
        if (prompt.size() > tokens_.size()) return;
        std::copy(prompt.begin(), prompt.end(), tokens_.begin());
        used_ = static_cast<int>(prompt.size());
    }
    void append(int32_t token) {
        if (used_ && used_ < max_prefix_context) tokens_[used_++] = token;
    }
    std::span<const int32_t> tokens() const { return {tokens_.data(), static_cast<size_t>(used_)}; }
    int ready() const { return ready_; }
    bool started() const { return started_; }
    bool pending() const { return ready_ < target_; }
    void arm(int batch, int context) {
        // No generation during preparation. Keep a foreground logits position.
        if (batch == 16 && context > 1)
            target_ = std::min(used_, context - 1) / batch * batch;
    }
    bool begin(int restored) {
        if (started_ || restored < 0 || restored % 16 || restored >= target_) {
            clear();
            return false;
        }
        started_ = true;
        ready_ = restored;
        target_ = std::min(target_, restored + 128);
        return true;
    }
    void advanced() { ready_ += 16; }
    int match(std::span<const int32_t> request, int64_t last_position) const {
        // A different template, edited reply or retokenization is a cache miss.
        if (!ready_ || last_position != ready_ - 1) return 0;
        return exact_prefix(tokens().first(ready_), request) ? ready_ : 0;
    }
};
} // namespace qe::cpu
