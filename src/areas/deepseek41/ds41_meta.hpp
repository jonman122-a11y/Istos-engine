// src/areas/deepseek41/ds41_meta.hpp - full metadata arrays from a GGUF header.
//
// The vendored reader (strata::GgufFile) keeps a 64-item sample of every array, which is enough for the Qwen
// areas. DeepSeek needs whole arrays: the engram token map (one entry per token), and the tokenizer's tokens,
// types and merges. This reads only the keys asked for, from the file's header, without mapping the file.
#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace qe::ds41 {

struct FullArray {
    uint32_t elem = 0;                 // GGUF value type of the elements
    std::vector<int64_t> ints;         // integer elements (sign-extended for signed types)
    std::vector<double> floats;        // float elements
    std::vector<std::string> strings;  // string elements
};

/// Reads the arrays named in `keys` from the metadata of the GGUF at `path`. Keys not present are absent from
/// the result. Returns "" or the problem.
std::string read_full_arrays(const std::string& path, const std::vector<std::string>& keys,
                             std::map<std::string, FullArray>& out);

}  // namespace qe::ds41
