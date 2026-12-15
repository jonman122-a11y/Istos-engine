#include "experts/formats.hpp"

#include <array>

namespace qe {
namespace {

// Block geometry from ggml (GGML_QUANT_SIZES) and Strata's block_q2_0 (64 values, 18 bytes).
constexpr std::array<FormatInfo, 16> kFormats{{
    {TypeId::F32, "F32", 1, 4, true},
    {TypeId::F16, "F16", 1, 2, true},
    {TypeId::BF16, "BF16", 1, 2, true},
    {TypeId::Q8_0, "Q8_0", 32, 34, true},
    {TypeId::Q4_K, "Q4_K", 256, 144, true},
    {TypeId::Q5_K, "Q5_K", 256, 176, true},
    {TypeId::Q6_K, "Q6_K", 256, 210, true},
    {TypeId::IQ3_XXS, "IQ3_XXS", 256, 98, true},
    {TypeId::IQ4_NL, "IQ4_NL", 32, 18, true},
    {TypeId::IQ3_S, "IQ3_S", 256, 110, true},
    {TypeId::IQ2_S, "IQ2_S", 256, 82, true},
    {TypeId::IQ4_XS, "IQ4_XS", 256, 136, true},
    {TypeId::Q2_0, "Q2_0", 64, 18, true},
    {TypeId::IQ2_XXS, "IQ2_XXS", 256, 66, true},
    {TypeId::IQ2_XS, "IQ2_XS", 256, 74, true},
    {TypeId::IQ1_M, "IQ1_M", 256, 56, true},
}};

}  // namespace

std::optional<FormatInfo> format_info(int32_t type_id) {
    for (const auto& f : kFormats) {
        if (static_cast<int32_t>(f.id) == type_id) return f;
    }
    return std::nullopt;
}

std::optional<int64_t> row_bytes(int32_t type_id, int64_t width) {
    auto f = format_info(type_id);
    if (!f || width <= 0 || width % f->block != 0) return std::nullopt;
    return width / f->block * f->block_bytes;
}

std::optional<int64_t> matrix_bytes(int32_t type_id, int64_t rows, int64_t width) {
    auto r = row_bytes(type_id, width);
    if (!r || rows <= 0) return std::nullopt;
    return *r * rows;
}

double bits_per_weight(const FormatInfo& f) {
    return 8.0 * f.block_bytes / f.block;
}

}  // namespace qe
