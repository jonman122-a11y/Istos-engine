// The packed trellis expert format (QTRL1 / QTRL1E), read side.
//
// One stacked file per (layer, projection) holds all 512 experts of one matrix shape:
//   bytes 0-7 "QTRL1E\0\0"; uint32 json_bytes; a JSON header (space-padded); then at the header's offsets:
//   lut   fp16 [4096]                 the code table, shared by the file's experts
//   scale fp16 [experts][rows]        one scale per row
//   words uint32 [experts][tiles][8k] tiles of 16 x 16 weights, tile = row_block * (cols / 16) + col_block; each
//                                     tile is one tail-biting circular bitstream of 256 k bits (LSB-first)
// The code index of position p = r * 16 + c inside a tile is the 12-bit window of stream bits
// [(p - m + 1) k, (p + 1) k), m = 12 / k, taken circularly; the weight is lut[index] * scale[row]. Every weight
// decodes on its own.
//
// Codec "int8-row" (header "codec": "int8-row", k: 8; agreed with Athena 2026-12-12, trellis_format.py INT8_ROW):
// the same container, regions and tile order, but each weight is its own int8 symbol: byte p of a tile is the
// two's-complement weight at position p (the k = 8 stream, LSB-first), and the weight is int8 * scale[row], with
// scale = fp16(rowmax / 127) (0 for a row that is all zero or underflows). Its lut region is present and zero. A file
// with no codec is the trellis code (k 1-4); k = 8 needs the codec, and the codec needs k = 8. An int8 file reports
// k() == 8 like an FP8 file: FP8 comes only as a whole pack (fp8(), refused in a mixed pack), so within a trellis
// or mixed layer k == 8 means int8-row.
//
// In the engine a trellis expert is GPU-only (its decode is ALU-bound on a CPU). Its blob, the unit the cache, the
// host store and a PCIe upload move, is three segments back to back, each 16-byte aligned:
//   [gate: scale fp16 [n_ff] | words] [up: the same] [down: scale fp16 [n_embd] | words]
// The code tables are per file, not per expert, and are kept beside the blobs.
//
// Mixed packs ("qtrl1-mixed"): a bit width per expert and
// projection, 1 to 4. manifest.json {"format": "qtrl1-mixed", "files": {"L<L>-<p>-k<k>": {"name", "layer", "proj",
// "k", "experts"}}}; each file is an ordinary stacked file holding its experts in ascending order (the header's
// extra.experts). One file per k per (layer, projection), together covering every expert once. An expert's blob
// then has its own segment sizes (each projection at the expert's k); the engine's slots are sized by the layer's
// largest blob and every copy uses the expert's own size (TrellisLayer::blob_bytes(e)).
//
// FP8 packs ("qfp8e", Istos Engine tools/fp8pack/convert.py, whose docstring is the spec): the official FP8 experts in
// their own bytes, read through the same classes so every tier, staging and serve path applies unchanged. One file per
// (layer, projection), <dir>/L<layer>-<proj>.qfp8e, magic "QFP8E\0\0\0"; an expert's segment is
//   [scale float32 [rows/128][cols/128] | (down) edit s float32 [cols] | weight FP8 E4M3 [rows][cols]]
// and is stored exactly as the engine moves it (copy_segment is one memcpy). The abliteration edit W - r r^T W is
// applied as y = W h - r (s . h): r (n_embd floats) is the pack's direction.f32, s the down segment's edit vector.
// Such a file reports k() == kFp8K; it has no code table.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace qe::model {

// Expert format ids of the registry (experts/formats.hpp): 1000 + k bits per weight.
constexpr int32_t kTrellisTypeBase = 1000;
// kTrellisTypeBase + 8 is the format id of an FP8 layer and of an int8-row one alike (an int8-row file reports k 8
// too); the id is a label only (no kernel is chosen by it: a trellis layer skips the registry's kernels), and the
// layer's pack tells the two apart (TrellisLayer::fp8(), the replay's LayerState::fp8).
constexpr int kFp8K = 8;   // the "bit width" an FP8 file reports
constexpr int kInt8K = 8;  // the bit width an int8-row file reports
inline bool is_trellis_type(int32_t t) {
    return (t >= kTrellisTypeBase + 1 && t <= kTrellisTypeBase + 4) || t == kTrellisTypeBase + kFp8K;
}
inline int trellis_k(int32_t t) { return t - kTrellisTypeBase; }

// One stacked file, mapped read-only.
class TrellisFile {
public:
    ~TrellisFile();
    static std::unique_ptr<TrellisFile> open(const std::string& path, std::string& err);

    int experts() const { return experts_; }
    int rows() const { return rows_; }
    int cols() const { return cols_; }
    int k() const { return k_; }
    int64_t tiles() const { return tiles_; }
    const uint16_t* lut() const { return lut_; }                                    // fp16 bits [4096]
    const uint16_t* scale(int e) const { return scale_ + (size_t) e * (size_t) rows_; }   // fp16 bits [rows]
    const uint32_t* words(int e) const { return words_ + (size_t) e * (size_t) tiles_ * (size_t) (8 * k_); }
    // one expert's segment of a blob: scale then words (an FP8 file: its header's segment size)
    size_t segment_bytes() const { return fp8_ ? fp8_seg_ : segment_bytes(rows_, cols_, k_); }
    // codec int8-row (see the top of this file): k() == 8, weight = int8 symbol * scale[row]
    bool int8() const { return int8_; }
    // an FP8 file (format qfp8e): the segment's region offsets (edit: -1 for gate and up)
    bool fp8() const { return fp8_; }
    int64_t fp8_edit_offset() const { return fp8_edit_; }
    int64_t fp8_weight_offset() const { return fp8_weight_; }
    static size_t segment_bytes(int rows, int cols, int k) {
        return (((size_t) rows * 2 + 15) & ~(size_t) 15) + (size_t) (rows / 16) * (size_t) (cols / 16) * (size_t) (32 * k);
    }
    static size_t words_offset(int rows) { return ((size_t) rows * 2 + 15) & ~(size_t) 15; }
    void copy_segment(int e, uint8_t* dst) const;
    // the same bytes read with ReadFile (a handle per calling thread): no page faults on the mapping
    bool read_segment(int e, uint8_t* dst) const;
    // a mixed pack's k-file: the global expert ids of its rows (header extra.experts); empty in a uniform file
    const std::vector<int32_t>& expert_ids() const { return ids_; }

private:
    TrellisFile() = default;
    static std::unique_ptr<TrellisFile> open_fp8(std::unique_ptr<TrellisFile> f, std::string& err);
    std::vector<int32_t> ids_;
    int experts_ = 0, rows_ = 0, cols_ = 0, k_ = 0;
    bool int8_ = false;
    bool fp8_ = false;
    size_t fp8_seg_ = 0;
    int64_t fp8_edit_ = -1, fp8_weight_ = 0;
    const uint8_t* fp8_data_ = nullptr;
    int64_t tiles_ = 0;
    const uint16_t *lut_ = nullptr, *scale_ = nullptr;
    const uint32_t* words_ = nullptr;
    void *file_ = nullptr, *mapping_ = nullptr;
    const uint8_t* base_ = nullptr;
    uint64_t bytes_ = 0;
    uint64_t uid_ = 0;   // unique per opened file: read_segment's per-thread handles are keyed by it, not the path
    std::string path_;
};

// One projection of a layer: one stacked file (a uniform k), or a mixed pack's k-files (one per k present).
struct TrellisProj {
    std::vector<std::unique_ptr<TrellisFile>> files;
    std::vector<uint8_t> file_of;   // [n_expert]: index into files
    std::vector<int32_t> row_of;    // [n_expert]: the expert's row in its file
    int rows = 0, cols = 0;
    const TrellisFile& file(int e) const { return *files[file_of[(size_t) e]]; }
    int k(int e) const { return file(e).k(); }
    const uint16_t* lut(int e) const { return file(e).lut(); }
    const uint16_t* scale(int e) const { return file(e).scale(row_of[(size_t) e]); }
    const uint32_t* words(int e) const { return file(e).words(row_of[(size_t) e]); }
    size_t segment_bytes(int e) const { return file(e).segment_bytes(); }
    bool fp8() const { return files.size() == 1 && files[0]->fp8(); }
    size_t max_segment_bytes() const;
    int max_k() const;
    bool uniform() const { return files.size() == 1; }
    // the file holding bit width k, or nullptr
    const TrellisFile* file_k(int k) const;
    void copy_segment(int e, uint8_t* dst) const { file(e).copy_segment(row_of[(size_t) e], dst); }
    bool read_segment(int e, uint8_t* dst) const { return file(e).read_segment(row_of[(size_t) e], dst); }
};

// A layer's three projections.
struct TrellisLayer {
    TrellisProj gate, up, down;
    // one expert's segment sizes and blob (its own bit widths)
    size_t gate_bytes(int e) const { return gate.segment_bytes(e); }
    size_t up_bytes(int e) const { return up.segment_bytes(e); }
    size_t down_bytes(int e) const { return down.segment_bytes(e); }
    size_t blob_bytes(int e) const { return gate_bytes(e) + up_bytes(e) + down_bytes(e); }
    // the layer's largest segments and blob (slot sizes)
    size_t gate_bytes() const { return gate.max_segment_bytes(); }
    size_t up_bytes() const { return up.max_segment_bytes(); }
    size_t down_bytes() const { return down.max_segment_bytes(); }
    size_t blob_bytes() const;
    bool mixed() const { return !gate.uniform() || !up.uniform() || !down.uniform(); }
    // an FP8 pack's layer, and its edit direction r (n_embd floats; empty otherwise)
    bool fp8() const { return gate.fp8() && up.fp8() && down.fp8(); }
    std::vector<float> edit_dir;
    void copy_blob(int e, uint8_t* dst) const;
    bool read_blob(int e, uint8_t* dst) const;   // with ReadFile; false: use copy_blob
    // <dir>/L<layer>-{gate,up,down}.qtrl1e, or, when <dir>/manifest.json is a qtrl1-mixed manifest listing the
    // layer, its k-files, or, when it is a qfp8e manifest, <dir>/L<layer>-{gate,up,down}.qfp8e and direction.f32; nullptr (with a reason) when a file is missing or the shapes do not fit the model
    // ([n_ff x n_embd] gate and up, [n_embd x n_ff] down, n_expert experts covered exactly once per projection).
    static std::unique_ptr<TrellisLayer> open(const std::string& dir, int layer, int64_t n_embd, int64_t n_ff,
                                              int64_t n_expert, std::string& err);
};

// ---- reference arithmetic (CPU; tests and the parity check; not a serving path)
float fp16_to_float(uint16_t h);
uint16_t float_to_fp16(float f);   // round to nearest even
// The code index of position p (0..255) of a tile of 8k words.
uint32_t trellis_index(const uint32_t* tile_words, int p, int k);
// W[r][c] of a segment (scale then words, as copy_segment writes it).
float trellis_weight(const uint8_t* segment, const uint16_t* lut, int rows, int cols, int k, int r, int c);
// y[rows] = W x, x [cols]; products and sums in double.
void trellis_matvec(const uint8_t* segment, const uint16_t* lut, int rows, int cols, int k, const float* x, double* y);
// One expert on a blob, with the engine's activation rounding (model/trellis_expert.cu): x and the hidden vector
// are rounded to fp16; h[r] = silu(gate_r . x) * (up_r . x); y = down h. y: n_embd doubles.
void trellis_expert_reference(const uint8_t* blob, const uint16_t* lut_gate, const uint16_t* lut_up,
                              const uint16_t* lut_down, int64_t n_embd, int64_t n_ff, int k_gu, int k_d, const float* x,
                              double* y);
// the same with gate, up and down at their own bit widths (a mixed pack's blob: segments sized by each k)
// One FP8 expert on a blob (an FP8 pack's segments), with the engine's arithmetic (model/fp8_expert.cu): a weight is
// fp16(e4m3 * block scale); x and the hidden vector are rounded to fp16; sums in double; then y -= r (s . h16).
void fp8_expert_reference(const uint8_t* blob, size_t gate_bytes, size_t up_bytes, int64_t edit_off, int64_t wo_gu,
                          int64_t wo_d, const float* dir, int64_t n_embd, int64_t n_ff, const float* x, double* y);
void trellis_expert_reference3(const uint8_t* blob, const uint16_t* lut_gate, const uint16_t* lut_up,
                               const uint16_t* lut_down, int64_t n_embd, int64_t n_ff, int k_g, int k_u, int k_d,
                               const float* x, double* y);

}  // namespace qe::model
