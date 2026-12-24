#pragma once

#include <algorithm>
#include <cstdint>

namespace qe::model {

constexpr int64_t kMtpAttentionWindow = 32768;

struct MtpCacheLayout {
    int64_t logical_cells;
    int64_t physical_cells;
    int64_t page_size;

    bool ring_active() const { return physical_cells < logical_cells; }
    int64_t logical_pages() const { return logical_cells / page_size; }
    int64_t physical_page(int64_t logical_page) const { return logical_page % (physical_cells / page_size); }
};

// Inputs are positive and the page-rounded logical capacity must fit a signed 32-bit step record.
inline MtpCacheLayout mtp_cache_layout(int64_t max_cells, int max_t, int64_t page_size, bool ring) {
    const auto round_pages = [page_size](int64_t cells) { return (cells + page_size - 1) / page_size * page_size; };
    const int64_t logical = round_pages(max_cells);
    // A rejected chain can leave up to max_t - 1 writes ahead of the committed cursor. Keep enough spare slots
    // that speculative writes cannot evict any cell a retry or the next verified window could read.
    const int64_t bounded = round_pages(kMtpAttentionWindow + max_t - 1);
    return {logical, ring ? std::min(logical, bounded) : logical, page_size};
}

}  // namespace qe::model
