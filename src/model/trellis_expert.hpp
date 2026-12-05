// Routed experts in the packed trellis format on the GPU: one grouped launch sequence for all the (expert, token)
// entries of a window. The weights are decoded on the fly from the expert's blob (model/trellis_pack.hpp); nothing
// is dequantised to memory.
//
// Arithmetic of one entry (the reference is trellis_expert_reference, model/trellis_pack.hpp):
//   x16 = fp16(x);  g = gate x16,  u = up x16  (float32 sums of lut[index] * x, times the row's scale);
//   h16 = fp16(silu(g) * u);  y = down h16.
// The decode kernel uses one warp per (run of entries sharing an expert, 16-row block) over all column
// blocks: a tile is decoded once for all the run's tokens, and every output row has one writer (bit-repeatable).
#pragma once

#include <cstddef>
#include <cstdint>

namespace qe::model {

struct TrellisLuts {
    const void* gate = nullptr;   // device, fp16 [4096]
    const void* up = nullptr;
    const void* down = nullptr;
};

// Device scratch for up to max_entries entries: gate and up sums, and the hidden rows.
size_t trellis_scratch_bytes(int max_entries, int64_t n_ff);

// x16[r][c] = fp16(x[r][c]) for rows x n values (round to nearest even).
void trellis_round_fp16(const float* x, void* x16, int64_t count, void* stream);
/// QE_TRELLIS_PLAN_MAPPED: a small kernel copies a plan the host wrote into mapped page-locked memory (src: its device
/// alias) to device memory, so the plan does not wait in the copy queue behind bulk expert uploads (NInfer, Ares 31).
/// bytes is rounded up to whole 8-byte words; both buffers must hold them.
void trellis_copy_mapped(const void* src, void* dst, size_t bytes, void* stream);

// n_ent entries: entry i is the expert whose blob is at ent_blob[i] (device pointers, on the device) applied to row
// ent_tok[i] of x16 ([..][n_embd] fp16), ADDED to row ent_dst[i] of out ([..][n_embd] float32; the caller zeroes the
// rows). ent_* are device arrays. Runs: entries [run_start[q], run_start[q + 1]) for q < n_runs share one blob
// and are decoded together (run_start: device, n_runs + 1 values; nullptr: every entry its own run). The results do
// not depend on the runs. k_gu / k_d: bits per weight of gate/up and of down. Throws std::runtime_error.
void trellis_expert_grouped(const unsigned long long* ent_blob, const int32_t* ent_tok, const int32_t* ent_dst, int n_ent,
                            const int32_t* run_start, int n_runs, const void* x16, const TrellisLuts& luts, int64_t n_embd,
                            int64_t n_ff, int k_gu, int k_d, void* scratch, float* out, void* stream);

// One product launch of a mixed-width plan: entries with blob SEGMENT pointers seg_ptr[i] (the projection's segment of
// the entry's expert blob, device pointers on the device), runs [run_start[q], run_start[q + 1]) sharing a segment,
// input row x_row[i] of x16 ([..][x_stride] fp16), ADDED to row out_row[i] of out ([..][out_stride] float32). k: the
// segment's bits per weight (1..4); lut: device fp16 [4096]. All arrays device-side. The arithmetic is
// trellis_expert_grouped's: a uniform pack launched through this gives the same bits.
void trellis_mv(int k, const unsigned long long* seg_ptr, const int32_t* run_start, int n_runs, const int32_t* x_row,
                const void* x16, int64_t x_stride, const int32_t* out_row, float* out, int64_t out_stride, const void* lut,
                int rows, int cols, void* stream);
// QE_TRELLIS_MULTI: up to kTrellisMvMulti trellis_mv calls in ONE launch. Each thread block belongs to one call
// (its block range) and runs that call's per-warp code unchanged, so every output is the same bits as the separate
// launches; the calls must write disjoint outputs (a window's gate/up/down calls do: each entry has its own row).
// A decode window's per-width calls are small (a few experts each), so one launch fills the GPU where they did not.
constexpr int kTrellisMvMulti = 8;
struct TrellisMvCall {
    int k = 0;
    const unsigned long long* seg_ptr = nullptr;
    const int32_t* run_start = nullptr;
    int n_runs = 0;
    const int32_t* x_row = nullptr;
    const void* x16 = nullptr;
    int64_t x_stride = 0;
    const int32_t* out_row = nullptr;
    float* out = nullptr;
    int64_t out_stride = 0;
    const void* lut = nullptr;
    int rows = 0, cols = 0;
    int computed = 0;   // this call's table is the 3INST code (the caller verified it): computed, not looked up (trellis-check only)
};
void trellis_mv_multi(const TrellisMvCall* calls, int n, void* stream);
// Ares review 24 decode variants (the same codes, the same values, the same FP32 order: the same bits):
//   two-word (always; was QE_TRELLIS_TWOWORD=1, parked/QE_TRELLIS_TWOWORD.patch restores the staged multi kernel)
//                         each lane takes its eight 12-bit codes from two tile words fetched by warp shuffles (no
//                         shared staging, no warp syncs per tile)
//   TrellisMvCall::computed (two-word kernels; set only by trellis-check, the engine's QE_TRELLIS_COMPUTED switch is
//                         parked in parked/QE_TRELLIS_COMPUTED.patch) computes each value instead of reading the table;
//                         a launch whose calls are all computed skips the table load
// the 3INST code table as the GPU computes it (4096 fp16 bit patterns into host_out): a stored table equal to it byte
// for byte may take the computed path. False on a CUDA error.
bool trellis_code3inst_table(uint16_t* host_out, void* stream);
// h16[i] = fp16(silu(g[i]) * u[i]) for n values
void trellis_swiglu(const float* g, const float* u, void* h16, int64_t n, void* stream);

}  // namespace qe::model
