// istos-vision: a small GGUF v2/v3 reader for the mmproj file (metadata, tensor table, raw tensor bytes).
// Only what the encoder needs: scalar, string and array metadata; F32 and BF16 tensors.
#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <variant>
#include <vector>

namespace istos::vision {

enum : uint32_t { kGgmlF32 = 0, kGgmlF16 = 1, kGgmlBF16 = 30 };

struct GgufValue {
    // numbers are kept as double/int64 (every GGUF scalar fits one of them); arrays as lists of values
    std::variant<int64_t, double, bool, std::string, std::vector<GgufValue>> v;
};

struct GgufTensor {
    std::string name;
    std::vector<uint64_t> dims;   // ggml order: dims[0] is the row length
    uint32_t type = 0;
    uint64_t offset = 0;          // from the data section start
    uint64_t count() const;
    uint64_t bytes() const;       // F32, F16, BF16 only (0 for anything else)
};

class GgufFile {
public:
    bool open(const std::string& path, std::string& err);
    const GgufValue* find(const std::string& key) const;
    const GgufTensor* tensor(const std::string& name) const;
    // typed metadata getters; false when missing or of another kind
    bool get_int(const std::string& key, int64_t& out) const;
    bool get_float(const std::string& key, double& out) const;
    bool get_bool(const std::string& key, bool& out) const;
    bool get_string(const std::string& key, std::string& out) const;
    bool get_float_array(const std::string& key, std::vector<double>& out) const;
    bool get_bool_array(const std::string& key, std::vector<bool>& out) const;
    // read a tensor's raw bytes (little endian, as stored)
    bool read(const GgufTensor& t, std::vector<uint8_t>& out, std::string& err) const;
    const std::string& path() const { return path_; }

private:
    std::string path_;
    uint64_t data_start_ = 0;
    std::map<std::string, GgufValue> meta_;
    std::map<std::string, GgufTensor> tensors_;
};

}  // namespace istos::vision
