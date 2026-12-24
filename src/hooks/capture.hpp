// Capture files in Strata's STRCAP01 format (ENGINE_PROTOCOL_SPEC.md 5.1), so serve/training.py and the harnesses read
// Istos Engine's captures unchanged. The header text is byte-for-byte what Strata's capture_header() writes
// (include/strata/program/train_serve.hpp in the speed-v2 tree; MIT, Copyright (c) 2026 Niko1221 and the Strata
// contributors): "STRCAP01", uint32 LE JSON length, the compact JSON header space-padded so records start at a multiple
// of 64 bytes, then one little-endian record per position.
#pragma once
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace qe::hooks {

struct CaptureSite {
    std::string site;    // res | mid | router_ids | router_weights (mid is Istos's own: the residual between a layer's
                         // mixer and its experts)
    int layer = 0;
    std::string dtype;   // f32 | i32
    std::vector<int64_t> shape;
    size_t offset = 0;
    size_t bytes = 0;
};

struct CaptureLayout {
    int64_t n_layers = 48, hc = 4, n_embd = 2560, k = 10;
    int64_t from = 0, to = 0;            // positions [from, to)
    std::vector<int> layers;             // ascending
    bool res = true, mid = false, router = false;
    std::vector<int32_t> token_ids;      // ids[from..to-1]
    std::string extra;                   // more JSON members, no braces (Strata: adapter, score_from, cvec_keys)
};

// Sites and record size in Strata's order: every layer's res (ascending), every layer's mid, then every layer's router ids
// and weights.
std::vector<CaptureSite> capture_sites(const CaptureLayout& c, size_t& record_bytes);
// The file head: magic, length, padded JSON.
std::string capture_header(const CaptureLayout& c);

// Writes <path>.part and renames it on finish(); refuses an existing path; removes the part file otherwise.
class CaptureWriter {
public:
    CaptureWriter() = default;
    CaptureWriter(const CaptureWriter&) = delete;
    CaptureWriter& operator=(const CaptureWriter&) = delete;
    ~CaptureWriter() { abandon(); }
    bool open(const std::string& path, const CaptureLayout& layout, std::string& err);
    // One position's record: `res[i]` is layer layers[i]'s [hc, n_embd] residual (with mid, those follow in the same order);
    // router arrays only with router.
    bool write_record(const std::vector<const float*>& res, const std::vector<const int32_t*>& ids = {},
                      const std::vector<const float*>& weights = {});
    bool finish(std::string& err);
    void abandon();
    int64_t records() const { return records_; }

private:
    std::FILE* f_ = nullptr;
    std::string path_, part_;
    CaptureLayout layout_;
    int64_t records_ = 0;
};

// The router site of a running capture: the experts and weights of the captured layers, position by position.
struct RouterRows {
    std::vector<int> layers;                    // as CaptureLayout::layers
    size_t k = 0;                               // experts a token
    std::vector<std::vector<int32_t>> ids;      // for each of them [position][k]
    std::vector<std::vector<float>> weights;

    void start(const std::vector<int>& which, int64_t experts_a_token);
    // A window's first `kept` tokens. Both arrays hold every layer of the model: [layer][tokens][k].
    void add(const int32_t* window_ids, const float* window_weights, int tokens, int kept);
    size_t positions() const { return ids.empty() || k == 0 ? 0 : ids[0].size() / k; }
    // One position's arrays for write_record.
    std::vector<const int32_t*> ids_at(size_t position) const;
    std::vector<const float*> weights_at(size_t position) const;
};

// Reads a capture's header and gives residual rows and the router's choices.
class CaptureReader {
public:
    bool open(const std::string& path, std::string& err);
    const CaptureLayout& layout() const { return layout_; }
    int64_t records() const { return records_; }
    // Every position's record and nothing after the last one: the file is exactly its header and positions x record bytes.
    bool complete() const { return records_ == layout_.to - layout_.from && trailing_ == 0; }
    uint64_t trailing_bytes() const { return trailing_; }
    bool has_res(int layer) const;
    // positions x hc x n_embd floats of one layer's residuals, all records: after the layer, or between mixer and experts.
    bool read_res(int layer, std::vector<float>& out, std::string& err, bool mid = false) const;
    // positions x k of one layer's router: the experts in the router's order and the weights they were applied with.
    bool read_router(int layer, std::vector<int32_t>& ids, std::vector<float>& weights, std::string& err) const;
    // The JSON members after the standard ones (adapter, score_from, ...), as written.
    const std::string& extra() const { return layout_.extra; }

private:
    bool read_site(const char* site, int layer, void* out, size_t bytes, std::string& err) const;   // every record's piece
    const CaptureSite* find(const char* site, int layer) const;
    std::string path_;
    CaptureLayout layout_;
    std::vector<CaptureSite> sites_;
    size_t record_bytes_ = 0;
    uint64_t data_offset_ = 0;
    int64_t records_ = 0;
    uint64_t trailing_ = 0;
};

}  // namespace qe::hooks
