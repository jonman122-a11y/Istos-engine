#include "model/checkpoint_layout.hpp"
#include "qe_test.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

using qe::model::CheckpointSpan;

TEST(depth_kv_snapshots_restore_only_named_cells_and_preserve_packed_scales) {
    constexpr std::size_t cells = 32, page = 8, heads = 2, block = 4;
    constexpr std::size_t from = 6, to = 19;   // Partial start and end pages with a full page between them.
    constexpr std::size_t index_dims = 4;
    constexpr std::size_t index_row = index_dims * sizeof(float);
    constexpr std::size_t packed_row = (256 / 32) * (sizeof(uint16_t) + 16);
    const auto layout = qe::model::checkpoint_layout(from, to, page, heads, block);
    struct Dev { void* p; std::size_t bytes; };
    struct Layer { Dev k_q, v_q, k_scale, v_scale, idx_pooled; };

    struct Format { std::array<std::size_t, 5> widths; std::size_t per_cell; };   // k8v4, q4, f16
    for (const auto& [widths, per_cell] : {Format{{256, packed_row, 8, 0, index_row}, 816},
                                           Format{{packed_row, packed_row, 0, 0, index_row}, 576},
                                           Format{{512, 512, 0, 0, index_row}, 2048}}) {
        using Fields = std::array<std::vector<uint8_t>, 5>;
        Fields data, target, expected;
        std::vector<uint8_t> wire, expected_wire;
        for (std::size_t f = 0; f < data.size(); ++f) {
            const bool pooled = f == 4;
            const std::size_t rows = pooled ? cells / block : cells * heads;
            data[f].resize(rows * widths[f]);
            target[f].assign(data[f].size(), 255);
            expected[f] = target[f];
            for (std::size_t i = 0; i < data[f].size(); ++i) {
                const std::size_t row = i / widths[f];
                const std::size_t cell = row / (heads * page) * page + row % page;
                data[f][i] = uint8_t((i + row * 13 + f * 23) % 251);
                const bool selected = pooled ? (row * block < to && from < (row + 1) * block)
                                             : (from <= cell && cell < to);
                if (selected) {
                    expected_wire.push_back(data[f][i]);
                    expected[f][i] = data[f][i];
                }
            }
        }

        const qe::model::CheckpointKvRows kv{widths[0], widths[1], widths[2], widths[3]};
        auto visit = [&](Fields& fields, auto copy) {
            auto buffer = [&](std::size_t f) {
                return Dev{fields[f].empty() ? nullptr : fields[f].data(), fields[f].size()};
            };
            const Layer layer{buffer(0), buffer(1), buffer(2), buffer(3), buffer(4)};
            qe::model::visit_checkpoint_layer(layout, layer, kv, index_dims, [&](void* base, CheckpointSpan span) {
                const auto field = std::find_if(fields.begin(), fields.end(), [&](const auto& bytes) {
                    return base && bytes.data() == base;
                });
                const bool valid = field != fields.end() && span.first < field->size() &&
                                   span.count <= field->size() - span.first;
                CHECK(valid);
                if (valid) copy(field->data() + span.first, span.count);
            });
        };
        visit(data, [&](const uint8_t* p, std::size_t n) { wire.insert(wire.end(), p, p + n); });
        CHECK(wire == expected_wire);
        CHECK(wire.size() == (to - from) * per_cell + 4 * index_row);
        std::size_t read = 0;
        visit(target, [&](uint8_t* p, std::size_t n) {
            const bool valid = n <= wire.size() - read;
            CHECK(valid);
            if (valid) {
                std::copy_n(wire.data() + read, n, p);
                read += n;
            }
        });
        CHECK(read == wire.size());
        CHECK(target == expected);
    }
}
