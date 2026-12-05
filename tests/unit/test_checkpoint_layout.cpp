#include "model/checkpoint_layout.hpp"
#include "qe_test.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

using qe::model::checkpoint_layout;

TEST(checkpoint_kv_spans_cover_each_requested_head_row_once) {
    constexpr std::size_t cells = 19;   // includes a partial final page in the logical context
    for (std::size_t page_size : {1u, 4u}) {
        for (std::size_t heads : {1u, 2u, 3u}) {
            const std::size_t pages = (cells + page_size - 1) / page_size;
            for (std::size_t from = 0; from <= cells; ++from) {
                for (std::size_t to = from; to <= cells; ++to) {
                    const auto plan = checkpoint_layout(from, to, page_size, heads, 8);
                    std::vector<int> coverage(pages * heads * page_size, 0);
                    for (const auto& span : plan.kv_rows) {
                        const bool valid = span.count > 0 && span.first < coverage.size() &&
                                           span.count <= coverage.size() - span.first;
                        CHECK(valid);
                        if (!valid) return;
                        for (std::size_t r = span.first; r < span.first + span.count; ++r) ++coverage[r];
                    }
                    // Walk the physical page/head/slot order and ask which logical cell lives here.
                    std::size_t row = 0;
                    for (std::size_t page = 0; page < pages; ++page)
                        for (std::size_t head = 0; head < heads; ++head)
                            for (std::size_t slot = 0; slot < page_size; ++slot) {
                                const std::size_t cell = page * page_size + slot;
                                CHECK(coverage[row++] == (cell >= from && cell < to ? 1 : 0));
                            }
                }
            }
        }
    }
    const auto aligned = checkpoint_layout(4, 400, 4, 2, 8);
    CHECK(aligned.kv_rows.size() == 1);
    if (!aligned.kv_rows.empty()) CHECK(aligned.kv_rows[0].first == 8 && aligned.kv_rows[0].count == 792);
}

TEST(checkpoint_layer_serializes_all_five_fields_and_preserves_neighbors_on_restore) {
    constexpr std::size_t cells = 32, heads = 2, page = 4, block = 8, from = 11, to = 21;
    // A 128-column Q8 head has two FP16 scales. The test indexer has four float columns.
    constexpr std::array<std::size_t, 5> row_bytes = {128, 128, 4, 4, 16};
    using Fields = std::array<std::vector<uint8_t>, 5>;
    Fields source, restored, expected;
    std::vector<uint8_t> expected_wire, wire;
    for (std::size_t f = 0; f < source.size(); ++f) {
        const bool pooled = f == 4;
        const std::size_t rows = pooled ? cells / block : cells * heads;
        source[f].resize(rows * row_bytes[f]);
        restored[f].assign(source[f].size(), 255);
        expected[f] = restored[f];
        for (std::size_t i = 0; i < source[f].size(); ++i) {
            const std::size_t row = i / row_bytes[f];
            source[f][i] = (uint8_t) (48 * f + (i + row) % 47);   // disjoint values for every field
            const std::size_t cell = row / (heads * page) * page + row % page;
            const bool selected = pooled ? (row * block < to && from < (row + 1) * block) : (from <= cell && cell < to);
            if (selected) {
                expected_wire.push_back(source[f][i]);
                expected[f][i] = source[f][i];
            }
        }
    }
    const auto plan = checkpoint_layout(from, to, page, heads, block);
    auto visit = [&](Fields& fields, auto copy) {
        struct Buffer { void* p; std::size_t bytes; };
        struct Layer { Buffer k_q, v_q, k_scale, v_scale, idx_pooled; };
        auto buffer = [&](std::size_t f) { return Buffer{fields[f].data(), fields[f].size()}; };
        const Layer layer{buffer(0), buffer(1), buffer(2), buffer(3), buffer(4)};
        qe::model::visit_checkpoint_layer(plan, layer, 128, 4, [&](void* base, qe::model::CheckpointSpan span) {
            auto field = std::find_if(fields.begin(), fields.end(), [&](const auto& v) { return v.data() == base; });
            const bool valid = field != fields.end() && span.first < field->size() && span.count <= field->size() - span.first;
            CHECK(valid);
            if (valid) copy(field->data() + span.first, span.count);
        });
    };
    visit(source, [&](uint8_t* p, std::size_t n) { wire.insert(wire.end(), p, p + n); });
    CHECK(wire == expected_wire);
    std::size_t offset = 0;
    visit(restored, [&](uint8_t* p, std::size_t n) {
        const bool fits = n <= wire.size() - offset;
        CHECK(fits);
        if (fits) {
            std::copy_n(wire.data() + offset, n, p);
            offset += n;
        }
    });
    CHECK(offset == wire.size());
    CHECK(restored == expected);
}

TEST(checkpoint_pooled_bytes_count_touched_index_blocks_at_the_actual_offset) {
    constexpr std::size_t cells = 20, block_size = 8, row_bytes = 64;
    for (std::size_t from = 0; from <= cells; ++from) {
        for (std::size_t to = from; to <= cells; ++to) {
            const auto pooled = checkpoint_layout(from, to, 4, 2, block_size).pooled_rows.bytes(row_bytes);
            std::size_t count = 0;
            for (std::size_t start = 0; start < cells; start += block_size) {
                if (from < to && start < to && from < start + block_size) {
                    if (count == 0) CHECK(pooled.first == start / block_size * row_bytes);
                    ++count;
                }
            }
            CHECK(pooled.count == count * row_bytes);
        }
    }
}
