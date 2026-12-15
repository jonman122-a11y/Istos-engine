// src/areas/image/st_file.hpp - safetensors headers for image model inspection and draft loading.
//
// A safetensors file contains an 8-byte little-endian
// header length, a JSON header naming every tensor's dtype, shape and byte range, then the data. This reads and
// checks the header only; no tensor data is touched.
#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace qe::image {

struct StTensor {
    std::string name;
    std::string dtype;            // as written: BF16, F16, F32, F8_E4M3, U8, I64, ...
    std::vector<int64_t> shape;
    uint64_t begin = 0, end = 0;  // byte range relative to the data section
    int64_t numel() const;
    uint64_t bytes() const { return end - begin; }
};

struct StFile {
    std::string path;
    uint64_t header_bytes = 0;    // JSON length
    uint64_t data_offset = 0;     // 8 + header_bytes
    uint64_t file_bytes = 0;
    std::vector<StTensor> tensors;            // header order
    std::map<std::string, std::string> meta;  // __metadata__ (string values)
    std::map<std::string, size_t> index;      // name -> tensors[]

    const StTensor* find(const std::string& name) const;
};

/// Bytes per element of a safetensors dtype, 0 when unknown.
int dtype_bytes(const std::string& dtype);

/// Parses and checks a header held in memory. `header_len` is the stored header length (the JSON may be padded with
/// spaces past its end) and `file_bytes` the whole file's size, for range checks.
/// Every tensor must have a known dtype, a byte range inside the data section that matches dtype x shape, and no
/// two ranges may overlap. Returns false with `err` set on the first problem.
bool parse_header(const std::string& json_text, uint64_t header_len, uint64_t file_bytes, StFile& out, std::string& err);

/// Reads the header of the file at `path` (at most 256 MiB of JSON) and checks it as parse_header does.
bool read_safetensors(const std::string& path, StFile& out, std::string& err);

}  // namespace qe::image
