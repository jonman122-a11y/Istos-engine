#include "gguf_reader.hpp"

#include <cstdio>
#include <cstring>

namespace istos::vision {

namespace {

struct File {
    FILE* f = nullptr;
    ~File() { if (f) std::fclose(f); }
};

bool seek64(FILE* f, uint64_t at) {
#ifdef _WIN32
    return _fseeki64(f, (long long) at, SEEK_SET) == 0;
#else
    return fseeko(f, (off_t) at, SEEK_SET) == 0;
#endif
}

uint64_t tell64(FILE* f) {
#ifdef _WIN32
    return (uint64_t) _ftelli64(f);
#else
    return (uint64_t) ftello(f);
#endif
}

template <class T> bool rd(FILE* f, T& v) { return std::fread(&v, sizeof v, 1, f) == 1; }

bool rd_str(FILE* f, std::string& s) {
    uint64_t n = 0;
    if (!rd(f, n) || n > (1ull << 30)) return false;
    s.resize((size_t) n);
    return n == 0 || std::fread(s.data(), 1, (size_t) n, f) == (size_t) n;
}

enum : uint32_t { kU8 = 0, kI8, kU16, kI16, kU32, kI32, kF32, kBool, kString, kArray, kU64, kI64, kF64 };

bool rd_value(FILE* f, uint32_t type, GgufValue& out, int depth = 0) {
    switch (type) {
        case kU8:  { uint8_t v;  if (!rd(f, v)) return false; out.v = (int64_t) v; return true; }
        case kI8:  { int8_t v;   if (!rd(f, v)) return false; out.v = (int64_t) v; return true; }
        case kU16: { uint16_t v; if (!rd(f, v)) return false; out.v = (int64_t) v; return true; }
        case kI16: { int16_t v;  if (!rd(f, v)) return false; out.v = (int64_t) v; return true; }
        case kU32: { uint32_t v; if (!rd(f, v)) return false; out.v = (int64_t) v; return true; }
        case kI32: { int32_t v;  if (!rd(f, v)) return false; out.v = (int64_t) v; return true; }
        case kU64: { uint64_t v; if (!rd(f, v)) return false; out.v = (int64_t) v; return true; }
        case kI64: { int64_t v;  if (!rd(f, v)) return false; out.v = v; return true; }
        case kF32: { float v;    if (!rd(f, v)) return false; out.v = (double) v; return true; }
        case kF64: { double v;   if (!rd(f, v)) return false; out.v = v; return true; }
        case kBool: { uint8_t v; if (!rd(f, v)) return false; out.v = v != 0; return true; }
        case kString: { std::string s; if (!rd_str(f, s)) return false; out.v = std::move(s); return true; }
        case kArray: {
            if (depth > 2) return false;
            uint32_t et = 0;
            uint64_t n = 0;
            if (!rd(f, et) || !rd(f, n) || n > (1ull << 28)) return false;
            std::vector<GgufValue> items((size_t) n);
            for (auto& it : items)
                if (!rd_value(f, et, it, depth + 1)) return false;
            out.v = std::move(items);
            return true;
        }
        default: return false;
    }
}

}  // namespace

uint64_t GgufTensor::count() const {
    uint64_t n = 1;
    for (uint64_t d : dims) n *= d;
    return n;
}

uint64_t GgufTensor::bytes() const {
    switch (type) {
        case kGgmlF32: return count() * 4;
        case kGgmlF16:
        case kGgmlBF16: return count() * 2;
        default: return 0;
    }
}

bool GgufFile::open(const std::string& path, std::string& err) {
    path_ = path;
    File h;
    h.f = std::fopen(path.c_str(), "rb");
    if (!h.f) { err = "cannot open " + path; return false; }
    char magic[4];
    uint32_t version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (std::fread(magic, 1, 4, h.f) != 4 || std::memcmp(magic, "GGUF", 4) != 0) { err = path + ": not a GGUF file"; return false; }
    if (!rd(h.f, version) || (version != 2 && version != 3)) { err = path + ": unsupported GGUF version"; return false; }
    if (!rd(h.f, n_tensors) || !rd(h.f, n_kv)) { err = path + ": truncated header"; return false; }
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t type = 0;
        GgufValue v;
        if (!rd_str(h.f, key) || !rd(h.f, type) || !rd_value(h.f, type, v)) { err = path + ": bad metadata"; return false; }
        meta_[key] = std::move(v);
    }
    for (uint64_t i = 0; i < n_tensors; ++i) {
        GgufTensor t;
        uint32_t nd = 0;
        if (!rd_str(h.f, t.name) || !rd(h.f, nd) || nd > 8) { err = path + ": bad tensor table"; return false; }
        t.dims.resize(nd);
        for (auto& d : t.dims)
            if (!rd(h.f, d)) { err = path + ": bad tensor table"; return false; }
        if (!rd(h.f, t.type) || !rd(h.f, t.offset)) { err = path + ": bad tensor table"; return false; }
        tensors_[t.name] = std::move(t);
    }
    int64_t align = 32;
    get_int("general.alignment", align);
    if (align <= 0) align = 32;
    const uint64_t at = tell64(h.f);
    data_start_ = (at + (uint64_t) align - 1) / (uint64_t) align * (uint64_t) align;
    return true;
}

const GgufValue* GgufFile::find(const std::string& key) const {
    auto it = meta_.find(key);
    return it == meta_.end() ? nullptr : &it->second;
}

const GgufTensor* GgufFile::tensor(const std::string& name) const {
    auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}

bool GgufFile::get_int(const std::string& key, int64_t& out) const {
    const GgufValue* v = find(key);
    if (!v) return false;
    if (auto p = std::get_if<int64_t>(&v->v)) { out = *p; return true; }
    return false;
}

bool GgufFile::get_float(const std::string& key, double& out) const {
    const GgufValue* v = find(key);
    if (!v) return false;
    if (auto p = std::get_if<double>(&v->v)) { out = *p; return true; }
    if (auto p = std::get_if<int64_t>(&v->v)) { out = (double) *p; return true; }
    return false;
}

bool GgufFile::get_bool(const std::string& key, bool& out) const {
    const GgufValue* v = find(key);
    if (!v) return false;
    if (auto p = std::get_if<bool>(&v->v)) { out = *p; return true; }
    return false;
}

bool GgufFile::get_string(const std::string& key, std::string& out) const {
    const GgufValue* v = find(key);
    if (!v) return false;
    if (auto p = std::get_if<std::string>(&v->v)) { out = *p; return true; }
    return false;
}

bool GgufFile::get_float_array(const std::string& key, std::vector<double>& out) const {
    const GgufValue* v = find(key);
    if (!v) return false;
    auto p = std::get_if<std::vector<GgufValue>>(&v->v);
    if (!p) return false;
    out.clear();
    for (const auto& e : *p) {
        if (auto d = std::get_if<double>(&e.v)) out.push_back(*d);
        else if (auto i = std::get_if<int64_t>(&e.v)) out.push_back((double) *i);
        else return false;
    }
    return true;
}

bool GgufFile::get_bool_array(const std::string& key, std::vector<bool>& out) const {
    const GgufValue* v = find(key);
    if (!v) return false;
    auto p = std::get_if<std::vector<GgufValue>>(&v->v);
    if (!p) return false;
    out.clear();
    for (const auto& e : *p) {
        auto b = std::get_if<bool>(&e.v);
        if (!b) return false;
        out.push_back(*b);
    }
    return true;
}

bool GgufFile::read(const GgufTensor& t, std::vector<uint8_t>& out, std::string& err) const {
    const uint64_t n = t.bytes();
    if (n == 0) { err = t.name + ": unsupported tensor type " + std::to_string(t.type); return false; }
    File h;
    h.f = std::fopen(path_.c_str(), "rb");
    if (!h.f || !seek64(h.f, data_start_ + t.offset)) { err = "cannot read " + path_; return false; }
    out.resize((size_t) n);
    if (std::fread(out.data(), 1, (size_t) n, h.f) != (size_t) n) { err = t.name + ": file ends early"; return false; }
    return true;
}

}  // namespace istos::vision
