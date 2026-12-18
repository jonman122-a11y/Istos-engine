// src/areas/image/st_file.cpp - see st_file.hpp.
#include "areas/image/st_file.hpp"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <limits>

#include "util/json.hpp"

namespace qe::image {

int64_t StTensor::numel() const {
    // An empty tensor has no elements even if its other dimensions are large.
    if (std::find(shape.begin(), shape.end(), 0) != shape.end()) return 0;
    int64_t n = 1;
    for (int64_t dim : shape) {
        if (dim < 0 || n > std::numeric_limits<int64_t>::max() / dim) return -1;
        n *= dim;
    }
    return n;
}

const StTensor* StFile::find(const std::string& name) const {
    auto it = index.find(name);
    return it == index.end() ? nullptr : &tensors[it->second];
}

int dtype_bytes(const std::string& t) {
    if (t == "F64" || t == "I64" || t == "U64") return 8;
    if (t == "F32" || t == "I32" || t == "U32") return 4;
    if (t == "F16" || t == "BF16" || t == "I16" || t == "U16") return 2;
    if (t == "F8_E4M3" || t == "F8_E5M2" || t == "I8" || t == "U8" || t == "BOOL") return 1;
    return 0;
}

bool parse_header(const std::string& text, uint64_t header_len, uint64_t file_bytes, StFile& out, std::string& err) {
    out.tensors.clear();
    out.meta.clear();
    out.index.clear();
    if (header_len < text.size()) { err = "header text longer than its stored length"; return false; }
    if (file_bytes < 8 || header_len > file_bytes - 8) { err = "file shorter than its header"; return false; }
    out.header_bytes = header_len;
    out.data_offset = 8 + header_len;
    out.file_bytes = file_bytes;
    const uint64_t data_bytes = file_bytes - out.data_offset;
    auto root = qe::json::parse(text, err);
    if (!root) { err = "header JSON: " + err; return false; }
    if (root->kind != qe::json::Value::Kind::Object) { err = "header is not a JSON object"; return false; }
    for (const auto& [name, v] : root->members) {
        if (name == "__metadata__") {
            for (const auto& [k, mv] : v.members)
                if (const std::string* s = mv.as_string()) out.meta[k] = *s;
            continue;
        }
        StTensor t;
        t.name = name;
        const std::string* dt = v.get("dtype") ? v.get("dtype")->as_string() : nullptr;
        const qe::json::Value* sh = v.get("shape");
        const qe::json::Value* off = v.get("data_offsets");
        if (!dt || !sh || !off || sh->kind != qe::json::Value::Kind::Array ||
            off->kind != qe::json::Value::Kind::Array || off->items.size() != 2) {
            err = name + ": needs dtype, shape and two data_offsets";
            return false;
        }
        t.dtype = *dt;
        const int eb = dtype_bytes(t.dtype);
        if (eb == 0) { err = name + ": unknown dtype " + t.dtype; return false; }
        for (const auto& d : sh->items) {
            auto n = d.as_int();
            if (!n || *n < 0) { err = name + ": bad shape"; return false; }
            t.shape.push_back(*n);
        }
        auto b = off->items[0].as_int(), e = off->items[1].as_int();
        if (!b || !e || *b < 0 || *e < *b) { err = name + ": bad data_offsets"; return false; }
        t.begin = (uint64_t) *b;
        t.end = (uint64_t) *e;
        if (t.end > data_bytes) { err = name + ": data runs past the end of the file"; return false; }
        const int64_t elements = t.numel();
        const uint64_t element_bytes = static_cast<uint64_t>(eb);
        if (elements < 0 || static_cast<uint64_t>(elements) > std::numeric_limits<uint64_t>::max() / element_bytes) {
            err = name + ": tensor size overflows";
            return false;
        }
        if (t.bytes() != static_cast<uint64_t>(elements) * element_bytes) {
            err = name + ": " + std::to_string(t.bytes()) + " bytes do not match " + t.dtype + " x shape";
            return false;
        }
        if (out.index.count(name)) { err = name + ": named twice"; return false; }
        out.index[name] = out.tensors.size();
        out.tensors.push_back(std::move(t));
    }
    std::vector<const StTensor*> by_start;
    for (const auto& t : out.tensors) if (t.bytes()) by_start.push_back(&t);
    std::sort(by_start.begin(), by_start.end(), [](auto a, auto b) { return a->begin < b->begin; });
    for (size_t i = 1; i < by_start.size(); ++i)
        if (by_start[i]->begin < by_start[i - 1]->end) {
            err = by_start[i]->name + " overlaps " + by_start[i - 1]->name;
            return false;
        }
    return true;
}

bool read_safetensors(const std::string& path, StFile& out, std::string& err) {
    out.path = path;
    std::error_code ec;
    const uint64_t size = std::filesystem::file_size(std::filesystem::u8path(path), ec);
    if (ec) { err = path + ": " + ec.message(); return false; }
    std::FILE* f = nullptr;
#if defined(_WIN32)
    f = _wfopen(std::filesystem::u8path(path).wstring().c_str(), L"rb");
#else
    f = std::fopen(path.c_str(), "rb");
#endif
    if (!f) { err = path + ": cannot open"; return false; }
    unsigned char len[8];
    if (std::fread(len, 1, 8, f) != 8) { std::fclose(f); err = path + ": shorter than 8 bytes"; return false; }
    uint64_t n = 0;
    for (int i = 7; i >= 0; --i) n = (n << 8) | len[i];
    if (n == 0 || n > (256ull << 20) || n + 8 > size) {
        std::fclose(f);
        err = path + ": not a safetensors file (header length " + std::to_string(n) + ")";
        return false;
    }
    std::string text((size_t) n, '\0');
    const bool ok = std::fread(text.data(), 1, (size_t) n, f) == n;
    std::fclose(f);
    if (!ok) { err = path + ": header truncated"; return false; }
    while (!text.empty() && text.back() == ' ') text.pop_back();   // the format pads the header with spaces
    if (!parse_header(text, n, size, out, err)) { err = path + ": " + err; return false; }
    return true;
}

}  // namespace qe::image
