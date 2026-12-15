// Qwen4 block drafter. The target verifies every token this model proposes.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
namespace strata::core {
class NativeEmbed;
class NativeHead;
} // namespace strata::core
namespace qe::model {
class DFlash2 {
  public:
    static std::unique_ptr<DFlash2> create(const std::string& dir, const strata::core::NativeEmbed* embed,
                                           const strata::core::NativeHead* head, int max_rows, void* stream,
                                           std::string& err);
    ~DFlash2();
    // Ordered attention-input taps from target layers 20, 24, 28, 32 and 36.
    // Each device pointer begins at position begin and holds [rows, 2048] floats.
    bool extend(const float* const taps[5], int rows, int64_t begin, std::string& err);
    // The anchor is the real target token at position(), following the committed context.
    bool draft(int32_t anchor, int max_steps, int32_t* output, int& count, std::string& err);
    void reset();
    int64_t position() const;
    int tuning_flags() const;

  private:
    // Standalone synthetic-fixture reader, absent from generation and serving paths.
    friend bool copy_dflash2_fixture(const DFlash2&, float*, float*, float*, std::string&);
    friend bool copy_dflash2_fixture_context(const DFlash2&, int, float*, bool&, std::string&);
    DFlash2();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace qe::model
