#include "model/trellis_pack.hpp"

#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cstring>

#include "util/json.hpp"

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#ifndef PSAPI_VERSION
#define PSAPI_VERSION 2
#endif
#include <psapi.h>
#endif
#include <array>
#include <atomic>

namespace qe::model {

namespace {
const char kMagic[8] = {'Q', 'T', 'R', 'L', '1', 'E', 0, 0};
const char kMagicFp8[8] = {'Q', 'F', 'P', '8', 'E', 0, 0, 0};
}

TrellisFile::~TrellisFile() {
#if defined(_WIN32)
    if (base_) UnmapViewOfFile(base_);
    if (mapping_) CloseHandle((HANDLE) mapping_);
    if (file_ && file_ != INVALID_HANDLE_VALUE) CloseHandle((HANDLE) file_);
#endif
}

std::unique_ptr<TrellisFile> TrellisFile::open(const std::string& path, std::string& err) {
    std::unique_ptr<TrellisFile> f(new TrellisFile);
#if defined(_WIN32)
    HANDLE h = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL, nullptr);
    LARGE_INTEGER sz{};
    if (h == INVALID_HANDLE_VALUE || !GetFileSizeEx(h, &sz)) {
        if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
        err = "trellis: cannot open " + path;
        return nullptr;
    }
    f->file_ = h;
    f->path_ = path;
    static std::atomic<uint64_t> next_uid{0};
    f->uid_ = ++next_uid;
    f->bytes_ = (uint64_t) sz.QuadPart;
    HANDLE mh = CreateFileMappingA(h, nullptr, PAGE_READONLY, 0, 0, nullptr);
    void* view = mh != nullptr ? MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0) : nullptr;
    if (view == nullptr) {
        if (mh != nullptr) CloseHandle(mh);
        err = "trellis: cannot map " + path;
        return nullptr;
    }
    f->mapping_ = mh;
    f->base_ = (const uint8_t*) view;
#else
    err = "trellis: file mapping is implemented for Windows only";
    return nullptr;
#endif
    if (f->bytes_ >= 16 && std::memcmp(f->base_, kMagicFp8, 8) == 0) return open_fp8(std::move(f), err);
    if (f->bytes_ < 16 || std::memcmp(f->base_, kMagic, 8) != 0) { err = "trellis: " + path + " is not a QTRL1E stacked-experts file"; return nullptr; }
    uint32_t jn = 0;
    std::memcpy(&jn, f->base_ + 8, 4);
    if ((uint64_t) jn + 12 > f->bytes_) { err = "trellis: " + path + ": header longer than the file"; return nullptr; }
    std::string je;
    const auto head = json::parse(std::string((const char*) f->base_ + 12, jn), je);
    if (!head) { err = "trellis: " + path + ": header: " + je; return nullptr; }
    auto num = [&](const char* key, int64_t& out) {
        const auto* v = head->get(key);
        const auto i = v ? v->as_int() : std::optional<int64_t>();
        if (!i) { err = std::string("trellis: ") + path + ": header has no integer " + key; return false; }
        out = *i;
        return true;
    };
    int64_t experts = 0, rows = 0, cols = 0, k = 0, l_state = 0, tile = 0, tiles = 0, lut_off = 0, scale_off = 0, words_off = 0,
            file_bytes = 0, version = 0;
    if (!num("version", version) || !num("experts", experts) || !num("rows", rows) || !num("cols", cols) || !num("k", k) ||
        !num("l_state", l_state) || !num("tile", tile) || !num("tiles", tiles) || !num("lut_offset", lut_off) ||
        !num("scale_offset", scale_off) || !num("words_offset", words_off) || !num("file_bytes", file_bytes))
        return nullptr;
    const auto* fmt = head->get("format");
    if (!fmt || !fmt->as_string() || *fmt->as_string() != "qtrl1-experts" || version != 1) { err = "trellis: " + path + ": not format qtrl1-experts version 1"; return nullptr; }
    // the codec: none is the trellis code (k 1-4); "int8-row" is one int8 symbol per weight (k 8)
    bool int8 = false;
    if (const auto* cd = head->get("codec")) {
        if (!cd->as_string() || *cd->as_string() != "int8-row") { err = "trellis: " + path + ": unknown codec"; return nullptr; }
        int8 = true;
    }
    if (int8 ? k != kInt8K : k == kInt8K) {
        err = "trellis: " + path + (int8 ? ": codec int8-row needs k = 8" : ": k = 8 needs codec int8-row");
        return nullptr;
    }
    // sizes bounded before the int casts below, and offsets non-negative before the unsigned comparisons
    // (Zeus review 01, K2)
    if (l_state != 12 || tile != 16 || (!int8 && (k < 1 || k > 4)) || rows <= 0 || cols <= 0 || rows % 16 || cols % 16 || experts <= 0 ||
        rows > (1 << 20) || cols > (1 << 20) || experts > (1 << 20) || tiles != (rows / 16) * (cols / 16)) {
        err = "trellis: " + path + ": unsupported geometry";
        return nullptr;
    }
    if ((uint64_t) file_bytes != f->bytes_) { err = "trellis: " + path + ": the file size does not match its header"; return nullptr; }
    const uint64_t words_bytes = (uint64_t) experts * (uint64_t) tiles * (uint64_t) (32 * k);
    if (lut_off < 12 + (int64_t) jn || scale_off < 0 || words_off < 0 || (uint64_t) lut_off + 8192 > (uint64_t) scale_off ||
        (uint64_t) scale_off + (uint64_t) experts * (uint64_t) rows * 2 > (uint64_t) words_off ||
        (uint64_t) words_off + words_bytes > f->bytes_ || (lut_off & 1) || (scale_off & 1) || (words_off & 3)) {
        err = "trellis: " + path + ": region offsets do not fit the file";
        return nullptr;
    }
    if (const auto* ex = head->get("extra")) {   // a mixed pack's k-file: its experts' global ids
        if (const auto* ids = ex->get("experts"); ids != nullptr && ids->kind == json::Value::Kind::Array) {
            for (const auto& v : ids->items) {
                const auto i = v.as_int();
                if (!i) { err = "trellis: " + path + ": extra.experts holds a non-integer"; return nullptr; }
                if (*i < 0 || *i > INT32_MAX) { err = "trellis: " + path + ": extra.experts holds an id out of range"; return nullptr; }
                f->ids_.push_back((int32_t) *i);
            }
            if ((int64_t) f->ids_.size() != experts) { err = "trellis: " + path + ": extra.experts does not match experts"; return nullptr; }
        }
    }
    f->experts_ = (int) experts;
    f->rows_ = (int) rows;
    f->cols_ = (int) cols;
    f->k_ = (int) k;
    f->int8_ = int8;
    f->tiles_ = tiles;
    f->lut_ = (const uint16_t*) (f->base_ + lut_off);
    f->scale_ = (const uint16_t*) (f->base_ + scale_off);
    f->words_ = (const uint32_t*) (f->base_ + words_off);
    return f;
}

std::unique_ptr<TrellisFile> TrellisFile::open_fp8(std::unique_ptr<TrellisFile> f, std::string& err) {
    const std::string& path = f->path_;
    uint32_t jn = 0;
    std::memcpy(&jn, f->base_ + 8, 4);
    if ((uint64_t) jn + 12 > f->bytes_) { err = "fp8 pack: " + path + ": header longer than the file"; return nullptr; }
    std::string je;
    const auto head = json::parse(std::string((const char*) f->base_ + 12, jn), je);
    if (!head) { err = "fp8 pack: " + path + ": header: " + je; return nullptr; }
    auto num = [&](const char* key, int64_t& out) {
        const auto* v = head->get(key);
        const auto i = v ? v->as_int() : std::optional<int64_t>();
        if (!i) { err = std::string("fp8 pack: ") + path + ": header has no integer " + key; return false; }
        out = *i;
        return true;
    };
    int64_t experts = 0, rows = 0, cols = 0, block = 0, seg = 0, data = 0, scale_off = 0, scale_n = 0, wo = 0, eo = -1;
    if (!num("experts", experts) || !num("rows", rows) || !num("cols", cols) || !num("block", block) ||
        !num("segment_bytes", seg) || !num("data_offset", data) || !num("scale_offset", scale_off) ||
        !num("scale_count", scale_n) || !num("weight_offset", wo))
        return nullptr;
    const auto* fmt = head->get("format");
    if (!fmt || !fmt->as_string() || *fmt->as_string() != "qfp8e") { err = "fp8 pack: " + path + ": not format qfp8e"; return nullptr; }
    if (const auto* v = head->get("edit_offset"); v != nullptr && v->as_int()) eo = *v->as_int();
    // bounded before the products and the int casts below (Zeus review 04 F4, as K2 for QTRL1)
    if (rows > (1 << 20) || cols > (1 << 20) || experts > (1 << 20) || seg < 0 || seg > ((int64_t) 1 << 34) || data < 0 ||
        wo < 0) {
        err = "trellis: " + path + ": FP8 header values out of range";
        return nullptr;
    }
    if (block != 128 || rows <= 0 || cols <= 0 || rows % 128 || cols % 128 || experts <= 0 || scale_off != 0 ||
        scale_n != (rows / 128) * (cols / 128) || seg % 16 || wo % 16 || wo < 4 * scale_n ||
        (eo >= 0 && (eo % 16 || eo < 4 * scale_n || eo + 4 * cols > wo)) || wo + rows * cols != seg) {
        err = "fp8 pack: " + path + ": unsupported geometry";
        return nullptr;
    }
    if (data < 12 + (int64_t) jn || (uint64_t) data + (uint64_t) experts * (uint64_t) seg != f->bytes_) {
        err = "fp8 pack: " + path + ": the file size does not match its header";
        return nullptr;
    }
    f->fp8_ = true;
    f->experts_ = (int) experts;
    f->rows_ = (int) rows;
    f->cols_ = (int) cols;
    f->k_ = kFp8K;
    f->fp8_seg_ = (size_t) seg;
    f->fp8_edit_ = eo;
    f->fp8_weight_ = wo;
    f->fp8_data_ = f->base_ + data;
    return f;
}

void TrellisFile::copy_segment(int e, uint8_t* dst) const {
    if (fp8_) { std::memcpy(dst, fp8_data_ + (size_t) e * fp8_seg_, fp8_seg_); return; }
    const size_t wo = words_offset(rows_);
    std::memset(dst, 0, wo);
    std::memcpy(dst, scale(e), (size_t) rows_ * 2);
    std::memcpy(dst + wo, words(e), (size_t) tiles_ * (size_t) (32 * k_));
}

bool TrellisFile::read_segment(int e, uint8_t* dst) const {
#if defined(_WIN32)
    // a handle per thread and file: synchronous reads on one shared handle are serialised by the I/O manager
    // Closed when the thread exits, and keyed by the opened file rather than its path, so a pack replaced on disk and
    // opened again in the same process is not read through the old handle (Zeus review 02, R2)
    struct Handles {
        std::vector<std::pair<uint64_t, HANDLE>> v;
        ~Handles() { for (auto& ph : v) CloseHandle(ph.second); }
    };
    thread_local Handles hs;
    auto& handles = hs.v;
    HANDLE fh = INVALID_HANDLE_VALUE;
    for (const auto& ph : handles)
        if (ph.first == uid_) { fh = ph.second; break; }
    if (fh == INVALID_HANDLE_VALUE) {
        fh = CreateFileA(path_.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                         FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (fh == INVALID_HANDLE_VALUE) return false;
        handles.emplace_back(uid_, fh);
    }
    auto rd = [&](const void* src, uint8_t* out, uint64_t len) -> bool {
        uint64_t done = 0;
        while (done < len) {
            OVERLAPPED ov{};
            const uint64_t off = (uint64_t) ((const uint8_t*) src - base_) + done;
            ov.Offset = (DWORD) (off & 0xffffffffu);
            ov.OffsetHigh = (DWORD) (off >> 32);
            DWORD got = 0;
            const DWORD want = (DWORD) std::min<uint64_t>(len - done, (uint64_t) 1 << 30);
            if (!ReadFile(fh, out + done, want, &got, &ov) || got == 0) return false;
            done += got;
        }
        return true;
    };
    if (fp8_) return rd(fp8_data_ + (size_t) e * fp8_seg_, dst, fp8_seg_);
    const size_t wo = words_offset(rows_);
    std::memset(dst, 0, wo);
    // the segment's row scales (1-5 KB) come from the file's mapping, as copy_segment takes them, and only the packed
    // words are read: three reads an expert instead of six. The same bytes at the same offsets (Ares review 17; was
    // QE_TRELLIS_SCALE_MAP=1, fixed on: parked/QE_TRELLIS_SCALE_MAP.patch restores the switch).
    std::memcpy(dst, scale(e), (size_t) rows_ * 2);
    return rd(words(e), dst + wo, (uint64_t) tiles_ * (uint64_t) (32 * k_));
#else
    (void) e; (void) dst;
    return false;
#endif
}

size_t TrellisProj::max_segment_bytes() const {
    size_t m = 0;
    for (const auto& f : files) m = std::max(m, f->segment_bytes());
    return m;
}

int TrellisProj::max_k() const {
    int m = 0;
    for (const auto& f : files) m = std::max(m, f->k());
    return m;
}

const TrellisFile* TrellisProj::file_k(int k) const {
    for (const auto& f : files)
        if (f->k() == k) return f.get();
    return nullptr;
}

size_t TrellisLayer::blob_bytes() const {
    // the largest blob of the layer (not the sum of the largest segments: gate, up and down widths are per expert)
    size_t m = 0;
    for (size_t e = 0; e < gate.file_of.size(); ++e) m = std::max(m, blob_bytes((int) e));
    return m;
}

bool TrellisLayer::read_blob(int e, uint8_t* dst) const {
    // (QE_TRELLIS_RESIDENT_READ, a sampled working-set check that copied from the mapping instead, was retired
    // 2026-12-04: docs/handoffs/engine/ENGINE_SWITCH_RETIREMENTS.md)
    return gate.read_segment(e, dst) && up.read_segment(e, dst + gate_bytes(e)) &&
           down.read_segment(e, dst + gate_bytes(e) + up_bytes(e));
}

void TrellisLayer::copy_blob(int e, uint8_t* dst) const {
    gate.copy_segment(e, dst);
    up.copy_segment(e, dst + gate_bytes(e));
    down.copy_segment(e, dst + gate_bytes(e) + up_bytes(e));
}

namespace {

// a projection from one uniform file
bool proj_uniform(TrellisProj& p, const std::string& path, int64_t rows, int64_t cols, int64_t n_expert, std::string& err) {
    auto f = TrellisFile::open(path, err);
    if (!f) return false;
    if (f->rows() != rows || f->cols() != cols || f->experts() != n_expert) {
        err = "trellis: " + path + ": the shape is not this model's experts";
        return false;
    }
    p.rows = (int) rows;
    p.cols = (int) cols;
    p.file_of.assign((size_t) n_expert, 0);
    p.row_of.resize((size_t) n_expert);
    for (int64_t e = 0; e < n_expert; ++e) p.row_of[(size_t) e] = (int32_t) e;
    p.files.push_back(std::move(f));
    return true;
}

// a projection from a mixed pack's k-files: every expert exactly once
bool proj_mixed(TrellisProj& p, const std::vector<std::string>& paths, int64_t rows, int64_t cols, int64_t n_expert,
                const std::string& what, std::string& err) {
    p.rows = (int) rows;
    p.cols = (int) cols;
    p.file_of.assign((size_t) n_expert, 255);
    p.row_of.assign((size_t) n_expert, -1);
    for (const auto& path : paths) {
        auto f = TrellisFile::open(path, err);
        if (!f) return false;
        if (f->rows() != rows || f->cols() != cols || f->expert_ids().empty()) {
            err = "trellis: " + path + ": not a k-file of this model's shape (rows, cols, extra.experts)";
            return false;
        }
        if (f->fp8()) {   // within a mixed pack, k = 8 means int8-row (trellis_pack.hpp)
            err = "trellis: " + path + ": an FP8 file belongs to a whole FP8 pack, not a mixed one";
            return false;
        }
        if (p.file_k(f->k()) != nullptr) { err = "trellis: " + what + ": two files with k = " + std::to_string(f->k()); return false; }
        const uint8_t fi = (uint8_t) p.files.size();
        const auto& ids = f->expert_ids();
        for (size_t r = 0; r < ids.size(); ++r) {
            const int32_t e = ids[r];
            if (e < 0 || e >= n_expert || p.row_of[(size_t) e] >= 0 || (r > 0 && ids[r - 1] >= e)) {
                err = "trellis: " + path + ": expert ids out of range, repeated or not ascending";
                return false;
            }
            p.file_of[(size_t) e] = fi;
            p.row_of[(size_t) e] = (int32_t) r;
        }
        p.files.push_back(std::move(f));
    }
    for (int64_t e = 0; e < n_expert; ++e)
        if (p.row_of[(size_t) e] < 0) { err = "trellis: " + what + ": expert " + std::to_string(e) + " is in no file"; return false; }
    return true;
}

}  // namespace

std::unique_ptr<TrellisLayer> TrellisLayer::open(const std::string& dir, int layer, int64_t n_embd, int64_t n_ff,
                                                 int64_t n_expert, std::string& err) {
    auto t = std::make_unique<TrellisLayer>();
    // a qtrl1-mixed manifest listing this layer
    std::vector<std::string> kfiles[3];
    bool fp8 = false;
    {
        std::FILE* mf = std::fopen((dir + "/manifest.json").c_str(), "rb");
        if (mf != nullptr) {
            std::string text;
            char buf[65536];
            size_t got;
            while ((got = std::fread(buf, 1, sizeof buf, mf)) > 0) text.append(buf, got);
            std::fclose(mf);
            std::string je;
            const auto m = json::parse(text, je);
            const auto* fmt = m ? m->get("format") : nullptr;
            if (fmt && fmt->as_string() && *fmt->as_string() == "qfp8e") {
                fp8 = true;
                const auto* d = m->get("direction");
                const std::string dname = d && d->as_string() ? *d->as_string() : "direction.f32";
                std::FILE* df = std::fopen((dir + "/" + dname).c_str(), "rb");
                if (df == nullptr) { err = "fp8 pack: " + dir + "/" + dname + " is missing"; return nullptr; }
                t->edit_dir.assign((size_t) n_embd, 0.0f);
                const size_t got_d = std::fread(t->edit_dir.data(), 4, (size_t) n_embd, df);
                const bool more = std::fgetc(df) != EOF;
                std::fclose(df);
                if (got_d != (size_t) n_embd || more) { err = "fp8 pack: " + dname + " is not " + std::to_string(n_embd) + " floats"; return nullptr; }
                bool listed = false;
                if (const auto* ls = m->get("layers"); ls != nullptr && ls->kind == json::Value::Kind::Array)
                    for (const auto& v : ls->items) listed = listed || (v.as_int() && *v.as_int() == layer);
                if (!listed) { err = "fp8 pack: " + dir + "/manifest.json does not list layer " + std::to_string(layer); return nullptr; }
            } else if (fmt && fmt->as_string() && *fmt->as_string() == "qtrl1-mixed") {
                const auto* files = m->get("files");
                if (!files || files->kind != json::Value::Kind::Object) { err = "trellis: " + dir + "/manifest.json: no files"; return nullptr; }
                static const char* names[3] = {"gate", "up", "down"};
                for (const auto& kv : files->members) {
                    const auto* l = kv.second.get("layer");
                    const auto* pr = kv.second.get("proj");
                    const auto* nm = kv.second.get("name");
                    if (!l || !pr || !nm || !l->as_int() || !pr->as_string() || !nm->as_string()) {
                        err = "trellis: " + dir + "/manifest.json: entry " + kv.first + " lacks layer, proj or name";
                        return nullptr;
                    }
                    if (*l->as_int() != layer) continue;
                    for (int q = 0; q < 3; ++q)
                        if (*pr->as_string() == names[q]) kfiles[q].push_back(dir + "/" + *nm->as_string());
                }
            }
        }
    }
    const std::string what = "layer " + std::to_string(layer);
    const std::string stem = dir + "/L" + std::to_string(layer) + "-";
    TrellisProj* ps[3] = {&t->gate, &t->up, &t->down};
    static const char* pn[3] = {"gate", "up", "down"};
    const int64_t rows[3] = {n_ff, n_ff, n_embd}, cols[3] = {n_embd, n_embd, n_ff};
    const bool mixed = !kfiles[0].empty() || !kfiles[1].empty() || !kfiles[2].empty();
    for (int q = 0; q < 3; ++q) {
        const bool ok = mixed ? (!kfiles[q].empty() && proj_mixed(*ps[q], kfiles[q], rows[q], cols[q], n_expert, what + " " + pn[q], err))
                              : proj_uniform(*ps[q], stem + pn[q] + (fp8 ? ".qfp8e" : ".qtrl1e"), rows[q], cols[q], n_expert, err);
        if (!ok) {
            if (err.empty()) err = "trellis: " + what + ": the manifest lists no " + pn[q] + " files";
            return nullptr;
        }
        if (fp8 != ps[q]->fp8()) { err = "trellis: " + what + " " + pn[q] + ": the file's format is not the manifest's"; return nullptr; }
    }
    if (fp8 && (t->gate.files[0]->fp8_edit_offset() >= 0 || t->up.files[0]->fp8_edit_offset() >= 0 ||
                t->down.files[0]->fp8_edit_offset() < 0)) {
        err = "fp8 pack: " + what + ": the edit vector belongs to down only";
        return nullptr;
    }
    return t;
}

// ---------------------------------------------------------------------------------------------- reference arithmetic
float fp16_to_float(uint16_t h) {
    const uint32_t sign = (uint32_t) (h >> 15), exp = (h >> 10) & 0x1F, man = h & 0x3FF;
    double v;
    if (exp == 0) v = std::ldexp((double) man, -24);
    else if (exp == 31) v = man ? std::nan("") : INFINITY;
    else v = std::ldexp((double) (man | 0x400), (int) exp - 25);
    return (float) (sign ? -v : v);
}

uint16_t float_to_fp16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t exp = (int32_t) ((x >> 23) & 0xFF) - 127;
    uint32_t man = x & 0x7FFFFFu;
    if (exp == 128) return (uint16_t) (sign | 0x7C00u | (man ? 0x200u : 0u));          // inf / nan
    if (exp > 15) return (uint16_t) (sign | 0x7C00u);                                   // overflow
    if (exp >= -14) {                                                                    // normal
        uint32_t h = (uint32_t) ((exp + 15) << 10) | (man >> 13);
        const uint32_t rem = man & 0x1FFFu;
        if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;                         // nearest even (may carry up)
        return (uint16_t) (sign | h);
    }
    if (exp < -25) return (uint16_t) sign;                                              // underflow to zero
    man |= 0x800000u;                                                                    // subnormal
    const int shift = -exp - 1;                                                          // 14 .. 24
    uint32_t h = man >> shift;
    const uint32_t rem = man & ((1u << shift) - 1u), half = 1u << (shift - 1);
    if (rem > half || (rem == half && (h & 1u))) ++h;
    return (uint16_t) (sign | h);
}

uint32_t trellis_index(const uint32_t* t, int p, int k) {
    const int m = 12 / k, nbits = 256 * k;
    int start = (p - m + 1) * k;
    if (start < 0) start += nbits;
    uint32_t idx = 0;
    for (int b = 0; b < 12; ++b) {
        const int pos = (start + b) % nbits;
        idx |= ((t[pos >> 5] >> (pos & 31)) & 1u) << b;
    }
    return idx;
}

float trellis_weight(const uint8_t* seg, const uint16_t* lut, int rows, int cols, int k, int r, int c) {
    const uint16_t* scale = (const uint16_t*) seg;
    const uint32_t* words = (const uint32_t*) (seg + TrellisFile::words_offset(rows));
    const size_t tile = (size_t) (r / 16) * (size_t) (cols / 16) + (size_t) (c / 16);
    if (k == kInt8K) {   // int8-row: byte p of the tile is the weight's symbol (the k = 8 stream, LSB-first)
        const int8_t q = reinterpret_cast<const int8_t*>(words + tile * 64)[(r % 16) * 16 + (c % 16)];
        return (float) q * fp16_to_float(scale[r]);   // the reference's float32 product, as for the code table
    }
    const uint32_t idx = trellis_index(words + tile * (size_t) (8 * k), (r % 16) * 16 + (c % 16), k);
    return fp16_to_float(lut[idx]) * fp16_to_float(scale[r]);   // the reference's float32 product
}

void trellis_matvec(const uint8_t* seg, const uint16_t* lut, int rows, int cols, int k, const float* x, double* y) {
    for (int r = 0; r < rows; ++r) {
        double s = 0.0;
        for (int c = 0; c < cols; ++c) s += (double) trellis_weight(seg, lut, rows, cols, k, r, c) * (double) x[c];
        y[r] = s;
    }
}

void trellis_expert_reference(const uint8_t* blob, const uint16_t* lut_gate, const uint16_t* lut_up,
                              const uint16_t* lut_down, int64_t n_embd, int64_t n_ff, int k_gu, int k_d, const float* x,
                              double* y) {
    trellis_expert_reference3(blob, lut_gate, lut_up, lut_down, n_embd, n_ff, k_gu, k_gu, k_d, x, y);
}

void trellis_expert_reference3(const uint8_t* blob, const uint16_t* lut_gate, const uint16_t* lut_up,
                               const uint16_t* lut_down, int64_t n_embd, int64_t n_ff, int k_g, int k_u, int k_d,
                               const float* x, double* y) {
    const int N = (int) n_embd, F = (int) n_ff;
    std::vector<float> x16((size_t) N), h((size_t) F);
    for (int i = 0; i < N; ++i) x16[(size_t) i] = fp16_to_float(float_to_fp16(x[i]));
    std::vector<double> g((size_t) F), u((size_t) F);
    const size_t gseg = TrellisFile::segment_bytes(F, N, k_g), useg = TrellisFile::segment_bytes(F, N, k_u);
    trellis_matvec(blob, lut_gate, F, N, k_g, x16.data(), g.data());
    trellis_matvec(blob + gseg, lut_up, F, N, k_u, x16.data(), u.data());
    for (int r = 0; r < F; ++r) {
        const double gv = g[(size_t) r];
        h[(size_t) r] = fp16_to_float(float_to_fp16((float) (gv / (1.0 + std::exp(-gv)) * u[(size_t) r])));
    }
    trellis_matvec(blob + gseg + useg, lut_down, N, F, k_d, h.data(), y);
}


namespace {

float e4m3_to_float(uint8_t b) {
    const int sg = b >> 7, e = (b >> 3) & 15, m = b & 7;
    const float x = e == 0 ? (float) m / 8.0f * std::ldexp(1.0f, -6) : (1.0f + (float) m / 8.0f) * std::ldexp(1.0f, e - 7);
    return sg ? -x : x;
}

// y[rows] = W x for one FP8 segment: W[r][c] = fp16(e4m3(weight) * scale[r/128][c/128]); sums in double
void fp8_matvec(const uint8_t* seg, int64_t wo, int rows, int cols, const float* x, double* y) {
    const float* sc = reinterpret_cast<const float*>(seg);
    const uint8_t* w = seg + wo;
    const int cb = cols / 128;
    for (int r = 0; r < rows; ++r) {
        double s = 0.0;
        for (int c = 0; c < cols; ++c) {
            const float v = fp16_to_float(float_to_fp16(e4m3_to_float(w[(size_t) r * cols + c]) * sc[(r / 128) * cb + c / 128]));
            s += (double) v * (double) x[c];
        }
        y[r] = s;
    }
}

}  // namespace

void fp8_expert_reference(const uint8_t* blob, size_t gate_bytes, size_t up_bytes, int64_t edit_off, int64_t wo_gu,
                          int64_t wo_d, const float* dir, int64_t n_embd, int64_t n_ff, const float* x, double* y) {
    const int N = (int) n_embd, F = (int) n_ff;
    std::vector<float> x16((size_t) N), h((size_t) F);
    for (int i = 0; i < N; ++i) x16[(size_t) i] = fp16_to_float(float_to_fp16(x[i]));
    std::vector<double> g((size_t) F), u((size_t) F);
    fp8_matvec(blob, wo_gu, F, N, x16.data(), g.data());
    fp8_matvec(blob + gate_bytes, wo_gu, F, N, x16.data(), u.data());
    for (int r = 0; r < F; ++r) {
        const double gv = g[(size_t) r];
        h[(size_t) r] = fp16_to_float(float_to_fp16((float) (gv / (1.0 + std::exp(-gv)) * u[(size_t) r])));
    }
    const uint8_t* dseg = blob + gate_bytes + up_bytes;
    fp8_matvec(dseg, wo_d, N, F, h.data(), y);
    const float* sv = reinterpret_cast<const float*>(dseg + edit_off);
    double dot = 0.0;
    for (int c = 0; c < F; ++c) dot += (double) sv[c] * (double) h[(size_t) c];
    for (int r = 0; r < N; ++r) y[r] -= (double) dir[r] * dot;
}

}  // namespace qe::model
