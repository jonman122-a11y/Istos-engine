#include "model/expert_spill.hpp"
#include "qe_test.hpp"

using qe::model::fit_spill;

TEST(expert_spill_keeps_fitting_masks_and_accepts_partial_profile) {
    std::vector<uint8_t> gpu{0, 1, 0, 0, 0};
    std::vector<uint8_t> ram{0, 0, 1, 0, 0};
    CHECK(fit_spill(gpu, ram, {2, 0, 1, 2, 2}, {257, 257, 257, 257, 257},
                    {64, 64, 65, 64, 64}, 1024, 1024, 128));
    CHECK(gpu == std::vector<uint8_t>({0, 1, 0, 0, 0}));
    CHECK(ram == std::vector<uint8_t>({0, 0, 1, 0, 0}));
}

TEST(expert_spill_moves_demotions_to_ram_by_rank_then_uses_files) {
    std::vector<uint8_t> gpu{1, 0, 1, 1, 0, 0};
    std::vector<uint8_t> ram{0, 1, 0, 0, 1, 0};
    const std::vector<int32_t> rank{2, 3, 0, 1, 4, 5};
    const std::vector<size_t> slots{257, 257, 257, 257, 257, 257};
    const std::vector<size_t> host{65, 97, 64, 64, 64, 1};
    CHECK(fit_spill(gpu, ram, rank, slots, host, 1024, 1024, 255));
    CHECK(gpu == std::vector<uint8_t>({0, 0, 1, 1, 0, 0}));
    // Rank 2 uses 128 bytes. Rank 3 needs 128 and cannot fit the 127 left.
    // Rank 4 can use 64. The already file-backed rank 5 stays file-backed.
    CHECK(ram == std::vector<uint8_t>({1, 0, 0, 0, 1, 0}));
}

TEST(expert_spill_checks_real_device_chunks_in_layer_order) {
    std::vector<uint8_t> gpu{1, 1, 1, 1};
    std::vector<uint8_t> ram{0, 0, 0, 0};
    const std::vector<int32_t> rank{0, 2, 1, 3};
    const std::vector<size_t> slots{600, 1, 600, 1};
    const std::vector<size_t> host{64, 64, 64, 64};
    CHECK(fit_spill(gpu, ram, rank, slots, host, 1024, 2047, 64));
    CHECK(gpu == std::vector<uint8_t>({1, 0, 0, 0}));
    CHECK(ram == std::vector<uint8_t>({0, 0, 1, 0}));
}

TEST(expert_spill_handles_host_pressure_without_changing_gpu) {
    std::vector<uint8_t> gpu{0, 1, 0, 0};
    std::vector<uint8_t> ram{1, 0, 1, 1};
    const std::vector<int32_t> rank{3, 0, 2, 1};
    const std::vector<size_t> slots{257, 257, 257, 257};
    const std::vector<size_t> host{1, 64, 65, 64};
    CHECK(fit_spill(gpu, ram, rank, slots, host, 1024, 1024, 191));
    CHECK(gpu == std::vector<uint8_t>({0, 1, 0, 0}));
    CHECK(ram == std::vector<uint8_t>({1, 0, 0, 1}));
    CHECK(fit_spill(gpu, ram, rank, slots, host, 1024, 1024, 0));
    CHECK(gpu == std::vector<uint8_t>({0, 1, 0, 0}));
    CHECK(ram == std::vector<uint8_t>({0, 0, 0, 0}));
}

TEST(expert_spill_rejects_invalid_and_zero_fit_without_mutation) {
    std::vector<uint8_t> gpu{1, 1, 0};
    std::vector<uint8_t> ram{0, 0, 1};
    const std::vector<int32_t> rank{0, 1, 2};
    const std::vector<size_t> bytes{513, 513, 65};
    CHECK(!fit_spill(gpu, ram, rank, bytes, bytes, 1024, 1023, 0));
    CHECK(!fit_spill(gpu, ram, rank, bytes, bytes, 0, 1024, 0));
    CHECK(!fit_spill(gpu, ram, {0, 1}, bytes, bytes, 1024, 1024, 0));
    CHECK(!fit_spill(gpu, ram, {0, 1, 1}, bytes, bytes, 1024, 1024, 0));
    CHECK(!fit_spill(gpu, ram, {0, -1, 2}, bytes, bytes, 1024, 1024, 0));
    CHECK(!fit_spill(gpu, ram, {0, 3, 2}, bytes, bytes, 1024, 1024, 0));
    CHECK(!fit_spill(gpu, ram, rank, {513, 0, 65}, bytes, 1024, 1024, 0));
    CHECK(!fit_spill(gpu, ram, rank, bytes, {0, 1, 65}, 1024, 1024, 0));
    CHECK(!fit_spill(gpu, ram, rank, {513, 513, qe::model::PromptDepthPolicy::impossible},
                     bytes, 1024, 1024, 0));
    CHECK(!fit_spill(gpu, ram, rank, bytes, {513, 513, qe::model::PromptDepthPolicy::impossible},
                     1024, 1024, 0));
    CHECK(gpu == std::vector<uint8_t>({1, 1, 0}));
    CHECK(ram == std::vector<uint8_t>({0, 0, 1}));

    std::vector<uint8_t> overlapping{1, 0, 1};
    std::vector<uint8_t> non_binary{0, 0, 2};
    CHECK(!fit_spill(gpu, overlapping, rank, bytes, bytes, 1024, 1024, 0));
    CHECK(!fit_spill(gpu, non_binary, rank, bytes, bytes, 1024, 1024, 0));
    CHECK(overlapping == std::vector<uint8_t>({1, 0, 1}));
    CHECK(non_binary == std::vector<uint8_t>({0, 0, 2}));
    CHECK(gpu == std::vector<uint8_t>({1, 1, 0}));
}
