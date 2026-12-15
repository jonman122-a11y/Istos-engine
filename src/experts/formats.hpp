// Weight-format registry: geometry for placement accounting and the extension point for new expert formats.
// Kernels (GPU fused decode+product, CPU pool product) attach to these ids later; the trellis (QTIP-style)
// expert format becomes one more entry, GPU-only (its decode is ALU-bound on CPUs).
#pragma once
#include <cstdint>
#include <optional>
#include <string_view>

namespace qe {

// ggml / GGUF type ids, plus Strata's Q2_0 (42). Values must match the GGUF files.
enum class TypeId : int32_t {
    F32 = 0, F16 = 1, Q8_0 = 8, Q4_K = 12, Q5_K = 13, Q6_K = 14,
    IQ2_XXS = 16, IQ2_XS = 17, IQ3_XXS = 18, IQ4_NL = 20, IQ3_S = 21, IQ2_S = 22, IQ4_XS = 23, IQ1_M = 29,
    BF16 = 30, Q2_0 = 42,
};

struct FormatInfo {
    TypeId id;
    std::string_view name;
    int32_t block;        // values per block
    int32_t block_bytes;  // bytes per block
    bool cpu_capable;     // a CPU-pool product exists or is planned for this format
};

// nullopt for an unknown id: callers must refuse rather than guess sizes.
std::optional<FormatInfo> format_info(int32_t type_id);

// Bytes of one row of `width` values; nullopt when the type is unknown or width is not a block multiple.
std::optional<int64_t> row_bytes(int32_t type_id, int64_t width);

// Bytes of a [rows x width] matrix (one expert's projection).
std::optional<int64_t> matrix_bytes(int32_t type_id, int64_t rows, int64_t width);

// Bits per weight including scales.
double bits_per_weight(const FormatInfo& f);

}  // namespace qe
