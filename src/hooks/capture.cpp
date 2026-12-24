#include "hooks/capture.hpp"

#include <cstring>
#include <filesystem>
#include <fstream>

#include "util/json.hpp"

namespace qe::hooks {
namespace {
constexpr char kMagic[9] = "STRCAP01";
constexpr size_t kAlign = 64;
}  // namespace

std::vector<CaptureSite> capture_sites(const CaptureLayout& c, size_t& record_bytes) {
    std::vector<CaptureSite> out;
    size_t off = 0;
    for (const char* name : {c.res ? "res" : nullptr, c.mid ? "mid" : nullptr})
        for (size_t i = 0; name != nullptr && i < c.layers.size(); ++i) {
            const size_t b = (size_t) c.hc * (size_t) c.n_embd * 4;
            out.push_back({name, c.layers[i], "f32", {c.hc, c.n_embd}, off, b});
            off += b;
        }
    if (c.router)
        for (int l : c.layers) {
            out.push_back({"router_ids", l, "i32", {c.k}, off, (size_t) c.k * 4});
            off += (size_t) c.k * 4;
            out.push_back({"router_weights", l, "f32", {c.k}, off, (size_t) c.k * 4});
            off += (size_t) c.k * 4;
        }
    record_bytes = off;
    return out;
}

std::string capture_header(const CaptureLayout& c) {
    size_t rb = 0;
    const auto sites = capture_sites(c, rb);
    std::string j = "{\"format\":\"strata-capture\",\"version\":1";
    j += ",\"n_layers\":" + std::to_string(c.n_layers) + ",\"hc\":" + std::to_string(c.hc) + ",\"n_embd\":" +
         std::to_string(c.n_embd) + ",\"k\":" + std::to_string(c.k);
    j += ",\"from\":" + std::to_string(c.from) + ",\"to\":" + std::to_string(c.to) + ",\"positions\":" +
         std::to_string(c.to - c.from);
    j += ",\"token_ids\":[";
    for (int64_t p = 0; p < c.to - c.from; ++p) {
        if (p > 0) j += ",";
        j += std::to_string(p < (int64_t) c.token_ids.size() ? c.token_ids[(size_t) p] : -1);
    }
    j += "],\"record_bytes\":" + std::to_string(rb) + ",\"sites\":[";
    for (size_t i = 0; i < sites.size(); ++i) {
        const CaptureSite& s = sites[i];
        if (i) j += ",";
        j += "{\"site\":\"" + s.site + "\",\"layer\":" + std::to_string(s.layer) + ",\"dtype\":\"" + s.dtype +
             "\",\"shape\":[";
        for (size_t d = 0; d < s.shape.size(); ++d) j += (d ? "," : "") + std::to_string(s.shape[d]);
        j += "],\"offset\":" + std::to_string(s.offset) + "}";
    }
    j += "]";
    if (!c.extra.empty()) j += "," + c.extra;
    j += "}";
    const size_t total = 8 + 4 + j.size();
    j.append((kAlign - total % kAlign) % kAlign, ' ');
    const uint32_t n = (uint32_t) j.size();
    std::string out(kMagic, 8);
    for (int b = 0; b < 4; ++b) out.push_back((char) ((n >> (8 * b)) & 0xff));
    return out + j;
}

bool CaptureWriter::open(const std::string& path, const CaptureLayout& layout, std::string& err) {
    abandon();
    if (std::filesystem::exists(path)) {
        err = "capture: " + path + " exists (a capture never replaces a file)";
        return false;
    }
    layout_ = layout;
    path_ = path;
    part_ = path + ".part";
    f_ = std::fopen(part_.c_str(), "wb");
    if (f_ == nullptr) { err = "capture: cannot write " + part_; part_.clear(); return false; }
    const std::string h = capture_header(layout);
    if (std::fwrite(h.data(), 1, h.size(), f_) != h.size()) { err = "capture: writing the header failed"; abandon(); return false; }
    records_ = 0;
    return true;
}

bool CaptureWriter::write_record(const std::vector<const float*>& res, const std::vector<const int32_t*>& ids,
                                 const std::vector<const float*>& weights) {
    if (f_ == nullptr) return false;
    const size_t n = (size_t) layout_.hc * (size_t) layout_.n_embd;
    if (res.size() != layout_.layers.size() * (size_t) (layout_.res + layout_.mid)) return false;
    for (const float* r : res)
        if (std::fwrite(r, sizeof(float), n, f_) != n) return false;
    if (layout_.router) {
        if (ids.size() != layout_.layers.size() || weights.size() != layout_.layers.size()) return false;
        for (size_t i = 0; i < ids.size(); ++i) {
            if (std::fwrite(ids[i], 4, (size_t) layout_.k, f_) != (size_t) layout_.k) return false;
            if (std::fwrite(weights[i], 4, (size_t) layout_.k, f_) != (size_t) layout_.k) return false;
        }
    }
    ++records_;
    return true;
}

bool CaptureWriter::finish(std::string& err) {
    if (f_ == nullptr) { err = "capture: no file"; return false; }
    const bool closed = std::fclose(f_) == 0;
    f_ = nullptr;
    std::error_code ec;
    if (closed) std::filesystem::rename(part_, path_, ec);
    if (!closed || ec) {
        err = "capture: finishing " + path_ + " failed";
        std::remove(part_.c_str());
        part_.clear();
        return false;
    }
    part_.clear();
    return true;
}

void CaptureWriter::abandon() {
    if (f_ != nullptr) { std::fclose(f_); f_ = nullptr; }
    if (!part_.empty()) { std::remove(part_.c_str()); part_.clear(); }
}

void RouterRows::start(const std::vector<int>& which, int64_t experts_a_token) {
    layers = which;
    k = (size_t) experts_a_token;
    ids.assign(layers.size(), {});
    weights.assign(layers.size(), {});
}

void RouterRows::add(const int32_t* window_ids, const float* window_weights, int tokens, int kept) {
    for (size_t j = 0; j < layers.size(); ++j) {
        const size_t from = (size_t) layers[j] * (size_t) tokens * k, n = (size_t) kept * k;
        ids[j].insert(ids[j].end(), window_ids + from, window_ids + from + n);
        weights[j].insert(weights[j].end(), window_weights + from, window_weights + from + n);
    }
}

std::vector<const int32_t*> RouterRows::ids_at(size_t position) const {
    std::vector<const int32_t*> out;
    for (const auto& v : ids) out.push_back(v.data() + position * k);
    return out;
}

std::vector<const float*> RouterRows::weights_at(size_t position) const {
    std::vector<const float*> out;
    for (const auto& v : weights) out.push_back(v.data() + position * k);
    return out;
}

bool CaptureReader::open(const std::string& path, std::string& err) {
    path_ = path;
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "capture: cannot open " + path; return false; }
    char head[12];
    if (!f.read(head, 12) || std::memcmp(head, kMagic, 8) != 0) { err = "capture: not a strata capture file"; return false; }
    uint32_t n = 0;
    for (int b = 0; b < 4; ++b) n |= (uint32_t) (unsigned char) head[8 + b] << (8 * b);
    if (n > (64u << 20)) { err = "capture: implausible header length"; return false; }
    std::string text(n, '\0');
    if (!f.read(text.data(), n)) { err = "capture: short header"; return false; }
    auto v = json::parse(text, err);
    if (!v) { err = "capture: header: " + err; return false; }
    auto num = [&](const char* k, int64_t& out) {
        const json::Value* m = v->get(k);
        auto x = m ? m->as_int() : std::nullopt;
        if (!x) return false;
        out = *x;
        return true;
    };
    CaptureLayout& L = layout_;
    int64_t rb = 0;
    if (!num("n_layers", L.n_layers) || !num("hc", L.hc) || !num("n_embd", L.n_embd) || !num("k", L.k) ||
        !num("from", L.from) || !num("to", L.to) || !num("record_bytes", rb)) {
        err = "capture: header lacks a required number";
        return false;
    }
    const json::Value* ids = v->get("token_ids");
    if (ids == nullptr || ids->kind != json::Value::Kind::Array) { err = "capture: no token_ids"; return false; }
    L.token_ids.clear();
    for (const auto& x : ids->items) L.token_ids.push_back((int32_t) x.as_int().value_or(-1));
    const json::Value* sites = v->get("sites");
    if (sites == nullptr || sites->kind != json::Value::Kind::Array) { err = "capture: no sites"; return false; }
    sites_.clear();
    L.layers.clear();
    L.res = L.mid = L.router = false;
    for (const auto& s : sites->items) {
        CaptureSite cs;
        const std::string* name = s.get("site") ? s.get("site")->as_string() : nullptr;
        const std::string* dt = s.get("dtype") ? s.get("dtype")->as_string() : nullptr;
        auto layer = s.get("layer") ? s.get("layer")->as_int() : std::nullopt;
        auto off = s.get("offset") ? s.get("offset")->as_int() : std::nullopt;
        if (!name || !dt || !layer || !off) { err = "capture: a malformed site"; return false; }
        cs.site = *name;
        cs.dtype = *dt;
        cs.layer = (int) *layer;
        cs.offset = (size_t) *off;
        if (const json::Value* sh = s.get("shape"))
            for (const auto& d : sh->items) cs.shape.push_back(d.as_int().value_or(0));
        int64_t elems = 1;
        for (auto d : cs.shape) elems *= d;
        cs.bytes = (size_t) elems * 4;
        if (cs.site == "res") { L.res = true; L.layers.push_back(cs.layer); }
        if (cs.site == "mid") {   // (every site has the same layers: they are counted at the first one)
            L.mid = true;
            if (!L.res) L.layers.push_back(cs.layer);
        }
        if (cs.site == "router_ids") {
            L.router = true;
            if (!L.res && !L.mid) L.layers.push_back(cs.layer);
        }
        if (cs.offset + cs.bytes > (size_t) rb) { err = "capture: a site lies outside the record"; return false; }
        sites_.push_back(std::move(cs));
    }
    // the members after "sites" are the extra ones (Strata appends them verbatim); keep them as text
    L.extra.clear();
    bool after = false;
    for (const auto& [k, m] : v->members) {
        if (after) {
            if (!L.extra.empty()) L.extra += ",";
            L.extra += "\"" + json::escape(k) + "\":";
            if (m.kind == json::Value::Kind::String) L.extra += "\"" + json::escape(m.text) + "\"";
            else if (m.kind == json::Value::Kind::Number) L.extra += m.text;
            else if (m.kind == json::Value::Kind::Bool) L.extra += m.b ? "true" : "false";
            else L.extra += "null";
        }
        if (k == "sites") after = true;
    }
    record_bytes_ = (size_t) rb;
    data_offset_ = 12 + (uint64_t) n;
    const uint64_t size = (uint64_t) std::filesystem::file_size(path);
    if (size < data_offset_) { err = "capture: the file ends inside its header"; return false; }
    records_ = rb > 0 ? (int64_t) ((size - data_offset_) / (uint64_t) rb) : 0;
    trailing_ = rb > 0 ? (size - data_offset_) % (uint64_t) rb : size - data_offset_;   // a cut record, or data that does not belong here
    return true;
}

const CaptureSite* CaptureReader::find(const char* site, int layer) const {
    for (const auto& s : sites_)
        if (s.site == site && s.layer == layer) return &s;
    return nullptr;
}

bool CaptureReader::has_res(int layer) const { return find("res", layer) != nullptr; }

bool CaptureReader::read_site(const char* site, int layer, void* out, size_t bytes, std::string& err) const {
    const CaptureSite* s = find(site, layer);
    std::ifstream f(path_, std::ios::binary);
    if (!f) { err = "capture: cannot reopen " + path_; return false; }
    for (int64_t r = 0; r < records_; ++r) {
        f.seekg((std::streamoff) (data_offset_ + (uint64_t) r * record_bytes_ + s->offset));
        if (!f.read(static_cast<char*>(out) + (size_t) r * bytes, (std::streamsize) bytes)) {
            err = "capture: short record";
            return false;
        }
    }
    return true;
}

bool CaptureReader::read_res(int layer, std::vector<float>& out, std::string& err, bool mid) const {
    const char* name = mid ? "mid" : "res";
    const CaptureSite* site = find(name, layer);
    if (site == nullptr) { err = "capture: no residual for layer " + std::to_string(layer); return false; }
    out.assign((size_t) records_ * (site->bytes / 4), 0.0f);
    return read_site(name, layer, out.data(), site->bytes, err);
}

bool CaptureReader::read_router(int layer, std::vector<int32_t>& ids, std::vector<float>& weights, std::string& err) const {
    const CaptureSite *i = find("router_ids", layer), *w = find("router_weights", layer);
    if (i == nullptr || w == nullptr) { err = "capture: no router for layer " + std::to_string(layer); return false; }
    ids.assign((size_t) records_ * (i->bytes / 4), 0);
    weights.assign((size_t) records_ * (w->bytes / 4), 0.0f);
    return read_site("router_ids", layer, ids.data(), i->bytes, err) && read_site("router_weights", layer, weights.data(), w->bytes, err);
}

}  // namespace qe::hooks
