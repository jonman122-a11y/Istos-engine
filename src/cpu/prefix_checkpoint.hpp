#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <span>
#include <utility>

namespace qe::cpu {
constexpr int max_prefix_context = 2048;
constexpr size_t prefix_cache_bytes = 64u * 1024u * 1024u;

constexpr int prefix_boundary(int prompt_tokens, int batch) {
    return prompt_tokens > 0 && batch > 0 ? (prompt_tokens - 1) / batch * batch : 0;
}

inline bool exact_prefix(std::span<const int32_t> prefix, std::span<const int32_t> prompt) {
    return !prefix.empty() && prefix.size() < prompt.size() &&
        std::equal(prefix.begin(), prefix.end(), prompt.begin());
}

class PrefixCheckpoint {
    std::array<int32_t, max_prefix_context> ids_{};
    std::unique_ptr<uint8_t[]> state_;
    size_t bytes_ = 0;
    size_t count_ = 0;

    static void erase(void* data, size_t size) {
        auto* bytes = static_cast<volatile unsigned char*>(data);
        for (size_t i = 0; i < size; ++i) bytes[i] = 0;
    }

public:
    ~PrefixCheckpoint() { clear(); }

    void clear() {
        erase(state_.get(), bytes_);
        erase(ids_.data(), count_ * sizeof(ids_[0]));
        state_.reset();
        bytes_ = count_ = 0;
    }

    void swap(PrefixCheckpoint& other) {
        ids_.swap(other.ids_);
        state_.swap(other.state_);
        std::swap(bytes_, other.bytes_);
        std::swap(count_, other.count_);
    }

    int count() const { return static_cast<int>(count_); }
    size_t bytes() const { return bytes_; }
    int match(std::span<const int32_t> prompt) const {
        return exact_prefix(std::span(ids_.data(), count_), prompt) ? count() : 0;
    }

    template<class Writer>
    bool capture(std::span<const int32_t> ids, size_t size, size_t remaining_bytes, Writer write) {
        if (state_ || ids.empty() || ids.size() > ids_.size() || size == 0 || size > remaining_bytes)
            return false;
        state_.reset(new (std::nothrow) uint8_t[size]);
        if (!state_) return false;
        bytes_ = size;
        try {
            if (write(state_.get(), bytes_) == bytes_) {
                std::copy(ids.begin(), ids.end(), ids_.begin());
                count_ = ids.size();
                return true;
            }
        } catch (const std::bad_alloc&) {
            // Optional checkpoints must not prevent prompt processing under pressure.
        }
        clear();
        return false;
    }

    template<class Reader>
    bool restore(Reader read) const {
        try {
            return state_ && read(state_.get(), bytes_) == bytes_;
        } catch (const std::bad_alloc&) {
            return false;
        }
    }
};
class PrefixHistory {
public:
    PrefixCheckpoint foreground, previous, public_template;

    size_t remaining_bytes(size_t limit = prefix_cache_bytes) const {
        const size_t held = foreground.bytes() + previous.bytes() + public_template.bytes();
        return limit > held ? limit - held : 0;
    }

    void clear_private() {
        foreground.clear();
        previous.clear();
    }

    void publish(PrefixCheckpoint& candidate, bool keep_previous) {
        if (!candidate.count()) return;
        if (keep_previous && foreground.count()) {
            previous.clear();
            previous.swap(foreground);
        }
        foreground.swap(candidate);
    }

    template<class Restore>
    int restore_best(std::span<const int32_t> prompt, Restore restore) {
        const std::array slots{&foreground, &previous, &public_template};
        std::array lengths{foreground.match(prompt), previous.match(prompt), public_template.match(prompt)};
        for (;;) {
            auto longest = std::max_element(lengths.begin(), lengths.end());
            if (!*longest) return 0;
            if (restore(*slots[longest - lengths.begin()], *longest)) return *longest;
            *longest = 0;
        }
    }
};

constexpr bool prefix_snapshot_has_room(uint64_t available, uint64_t reserve, size_t bytes) {
    return bytes > 0 && bytes <= available && available - bytes >= reserve;
}
} // namespace qe::cpu
