#include "experts/formats.hpp"
#include "qe_test.hpp"

using namespace qe;

TEST(format_geometry_matches_served_experts) {
    // Expert projections of SC117 layer 47: gate/up [640 x 2560] IQ4_XS, down [2560 x 640] IQ4_NL.
    CHECK(matrix_bytes(23, 640, 2560).value_or(-1) == 640LL * 2560 / 256 * 136);
    CHECK(matrix_bytes(20, 2560, 640).value_or(-1) == 2560LL * 640 / 32 * 18);
    // Strata Q2_0: 64 values in 18 bytes; a 640-wide down row is 10 blocks.
    CHECK(row_bytes(42, 640).value_or(-1) == 180);
    // bits per weight as quoted in the quantization report
    CHECK_NEAR(bits_per_weight(*format_info(22)), 2.5625, 1e-12);
    CHECK_NEAR(bits_per_weight(*format_info(18)), 3.0625, 1e-12);
    CHECK_NEAR(bits_per_weight(*format_info(21)), 3.4375, 1e-12);
    CHECK_NEAR(bits_per_weight(*format_info(42)), 2.25, 1e-12);
}

TEST(format_refuses_unknown_or_misaligned) {
    CHECK(!format_info(999).has_value());
    CHECK(!row_bytes(22, 640).has_value());  // IQ2_S needs 256-value blocks: 640 is not a multiple
    CHECK(!matrix_bytes(8, 0, 32).has_value());
}
