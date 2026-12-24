#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace qe::model {

struct CheckpointSpan {
    std::size_t first = 0;
    std::size_t count = 0;

    CheckpointSpan bytes(std::size_t row_bytes) const { return {first * row_bytes, count * row_bytes}; }
};

struct CheckpointLayout {
    std::vector<CheckpointSpan> kv_rows;
    CheckpointSpan pooled_rows;
};

struct CheckpointKvRows {
    std::size_t k, v, k_scale, v_scale;
};

// Identity page table. The KV writers store [page][head][cell within page][column].
// Whole pages are contiguous. At each unaligned end, include only the selected cells of each head.
inline CheckpointLayout checkpoint_layout(std::size_t from, std::size_t to, std::size_t page_size,
                                          std::size_t heads, std::size_t index_block) {
    CheckpointLayout layout;
    if (from >= to) return layout;
    layout.pooled_rows = {from / index_block, (to - 1) / index_block - from / index_block + 1};
    auto append = [&](std::size_t first, std::size_t count) {
        auto& runs = layout.kv_rows;
        if (!runs.empty() && runs.back().first + runs.back().count == first)
            runs.back().count += count;
        else
            runs.push_back({first, count});
    };
    auto partial = [&](std::size_t cell, std::size_t count) {
        const std::size_t page = cell / page_size, slot = cell % page_size;
        for (std::size_t h = 0; h < heads; ++h)
            append((page * heads + h) * page_size + slot, count);
    };
    if (from % page_size != 0) {
        const std::size_t n = std::min(to - from, page_size - from % page_size);
        partial(from, n);
        from += n;
    }
    const std::size_t full_cells = (to - from) / page_size * page_size;
    if (full_cells != 0) {
        append(from * heads, full_cells * heads);
        from += full_cells;
    }
    if (from < to) partial(from, to - from);
    return layout;
}

// LayerState supplies each tensor's device pointer and byte capacity. Keep this order for the state dump.
template<class Layer, class Emit>
void visit_checkpoint_layer(const CheckpointLayout& layout, const Layer& layer, CheckpointKvRows kv,
                            std::size_t index_dim, Emit emit) {
    if (!layer.k_q.p || layout.kv_rows.empty()) return;
    auto add_kv = [&](void* base, std::size_t row_bytes) {
        if (row_bytes == 0) return;  // Packed Q4 includes its scales in the code row.
        for (const auto& rows : layout.kv_rows) emit(base, rows.bytes(row_bytes));
    };
    add_kv(layer.k_q.p, kv.k);
    add_kv(layer.v_q.p, kv.v);
    add_kv(layer.k_scale.p, kv.k_scale);
    add_kv(layer.v_scale.p, kv.v_scale);
    const auto pooled = layout.pooled_rows.bytes(index_dim * sizeof(float));
    if (layer.idx_pooled.p && pooled.first <= layer.idx_pooled.bytes &&
        pooled.count <= layer.idx_pooled.bytes - pooled.first)
        emit(layer.idx_pooled.p, pooled);
}

template<class Layer, class Emit>
void visit_checkpoint_layer(const CheckpointLayout& layout, const Layer& layer, std::size_t head_dim,
                            std::size_t index_dim, Emit emit) {
    const std::size_t scale_row = head_dim / 64 * sizeof(std::uint16_t);
    visit_checkpoint_layer(layout, layer, CheckpointKvRows{head_dim, head_dim, scale_row, scale_row}, index_dim, emit);
}

}  // namespace qe::model
