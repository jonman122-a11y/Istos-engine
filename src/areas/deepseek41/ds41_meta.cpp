// src/areas/deepseek41/ds41_meta.cpp - see ds41_meta.hpp. GGUF v3 header layout: magic, version, tensor count,
// key-value count, then the key-value pairs (key string, value type, value).
#include "areas/deepseek41/ds41_meta.hpp"

#include <cstdio>
#include <cstring>
#include <set>

namespace qe::ds41 {
namespace {

enum : uint32_t { U8 = 0, I8, U16, I16, U32, I32, F32, BOOL, STRING, ARRAY, U64, I64, F64 };

class In {
public:
    explicit In(std::FILE* f) : f_(f) {}
    bool ok() const { return ok_; }
    void bytes(void* p, size_t n) {
        if (ok_ && std::fread(p, 1, n, f_) != n) ok_ = false;
    }
    template <class T> T get() {
        T v{};
        bytes(&v, sizeof v);
        return v;
    }
    std::string str() {
        const uint64_t n = get<uint64_t>();
        if (!ok_ || n > (1u << 26)) { ok_ = false; return {}; }
        std::string s((size_t) n, '\0');
        bytes(s.data(), (size_t) n);
        return s;
    }
    void skip(uint64_t n) {
        if (ok_ && _fseeki64(f_, (long long) n, SEEK_CUR) != 0) ok_ = false;
    }

private:
    std::FILE* f_;
    bool ok_ = true;
};

size_t scalar_size(uint32_t t) {
    switch (t) {
    case U8: case I8: case BOOL: return 1;
    case U16: case I16: return 2;
    case U32: case I32: case F32: return 4;
    case U64: case I64: case F64: return 8;
    default: return 0;
    }
}

int64_t read_int(In& in, uint32_t t) {
    switch (t) {
    case U8: return in.get<uint8_t>();
    case I8: return in.get<int8_t>();
    case BOOL: return in.get<uint8_t>();
    case U16: return in.get<uint16_t>();
    case I16: return in.get<int16_t>();
    case U32: return in.get<uint32_t>();
    case I32: return in.get<int32_t>();
    case U64: return (int64_t) in.get<uint64_t>();
    case I64: return in.get<int64_t>();
    default: return 0;
    }
}

// skips one value of type t (arrays of arrays included)
void skip_value(In& in, uint32_t t, int depth = 0) {
    if (t == STRING) { in.skip(in.get<uint64_t>()); return; }
    if (t == ARRAY) {
        if (depth > 2) { in.skip(~0ull); return; }
        const uint32_t e = in.get<uint32_t>();
        const uint64_t n = in.get<uint64_t>();
        if (const size_t s = scalar_size(e)) { in.skip(n * s); return; }
        for (uint64_t i = 0; i < n && in.ok(); ++i) skip_value(in, e, depth + 1);
        return;
    }
    in.skip(scalar_size(t));
}

}  // namespace

std::string read_full_arrays(const std::string& path, const std::vector<std::string>& keys,
                             std::map<std::string, FullArray>& out) {
    std::FILE* f = nullptr;
    if (fopen_s(&f, path.c_str(), "rb") != 0 || !f) return "cannot open " + path;
    In in(f);
    char magic[4];
    in.bytes(magic, 4);
    const uint32_t version = in.get<uint32_t>();
    in.get<uint64_t>();   // tensor count
    const uint64_t n_kv = in.get<uint64_t>();
    std::string err;
    if (!in.ok() || std::memcmp(magic, "GGUF", 4) != 0 || version < 2) err = path + " is not a GGUF v2/v3 file";
    const std::set<std::string> want(keys.begin(), keys.end());
    for (uint64_t i = 0; i < n_kv && err.empty() && in.ok(); ++i) {
        const std::string key = in.str();
        const uint32_t t = in.get<uint32_t>();
        if (!want.count(key) || t != ARRAY) { skip_value(in, t); continue; }
        FullArray a;
        a.elem = in.get<uint32_t>();
        const uint64_t n = in.get<uint64_t>();
        if (n > (1ull << 28)) { err = key + ": implausible array length"; break; }
        for (uint64_t j = 0; j < n && in.ok(); ++j) {
            if (a.elem == STRING) a.strings.push_back(in.str());
            else if (a.elem == F32) a.floats.push_back(in.get<float>());
            else if (a.elem == F64) a.floats.push_back(in.get<double>());
            else if (scalar_size(a.elem)) a.ints.push_back(read_int(in, a.elem));
            else { err = key + ": nested arrays are not supported"; break; }
        }
        out[key] = std::move(a);
    }
    if (err.empty() && !in.ok()) err = path + ": unexpected end of the metadata";
    std::fclose(f);
    return err;
}

}  // namespace qe::ds41
