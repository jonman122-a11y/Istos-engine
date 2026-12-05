// The .qnano container (tools/nano/export_t3.py): b"QENANO1\n", u64 little-endian header length, a JSON header
// {"meta": {...}, "tensors": {name: {"offset", "shape", "dtype": "f32"}}}, then 256-byte-aligned f32 data.
#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "util/json.hpp"

namespace qe::nano {

struct QTensor {
    std::vector<int64_t> shape;
    std::vector<float> data;
    int64_t numel() const {
        int64_t n = 1;
        for (int64_t s : shape) n *= s;
        return n;
    }
};

struct QFile {
    json::Value meta;
    std::map<std::string, QTensor> tensors;
    const QTensor* find(const std::string& name) const {
        auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }
    int64_t meta_int(const char* key, int64_t fallback) const {
        const json::Value* v = meta.get(key);
        auto i = v ? v->as_int() : std::nullopt;
        return i ? *i : fallback;
    }
    double meta_double(const char* key, double fallback) const {
        const json::Value* v = meta.get(key);
        auto d = v ? v->as_double() : std::nullopt;
        return d ? *d : fallback;
    }
};

// Reads the whole file; false with `err` on any format error.
bool read_qnano(const std::string& path, QFile& out, std::string& err);

}  // namespace qe::nano
