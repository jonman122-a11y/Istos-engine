#include "nano/qnano.hpp"

#include <cstdio>
#include <cstring>
#include <memory>

namespace qe::nano {

bool read_qnano(const std::string& path, QFile& out, std::string& err) {
    std::unique_ptr<FILE, int (*)(FILE*)> f(std::fopen(path.c_str(), "rb"), &std::fclose);
    if (!f) { err = "cannot open " + path; return false; }
    char magic[8];
    uint64_t hlen = 0;
    if (std::fread(magic, 1, 8, f.get()) != 8 || std::memcmp(magic, "QENANO1\n", 8) != 0) { err = path + ": not a .qnano file"; return false; }
    if (std::fread(&hlen, 8, 1, f.get()) != 1 || hlen == 0 || hlen > (64u << 20)) { err = path + ": bad header length"; return false; }
    std::string text(hlen, '\0');
    if (std::fread(text.data(), 1, hlen, f.get()) != hlen) { err = path + ": short header"; return false; }
    const long base = std::ftell(f.get());
    auto root = json::parse(text, err);
    if (!root) { err = path + ": header: " + err; return false; }
    const json::Value* meta = root->get("meta");
    const json::Value* ts = root->get("tensors");
    if (meta == nullptr || ts == nullptr || ts->kind != json::Value::Kind::Object) { err = path + ": header lacks meta/tensors"; return false; }
    out.meta = *meta;
    out.tensors.clear();
    for (const auto& [name, v] : ts->members) {
        const json::Value* off = v.get("offset");
        const json::Value* shape = v.get("shape");
        const json::Value* dtype = v.get("dtype");
        if (off == nullptr || shape == nullptr || dtype == nullptr || dtype->as_string() == nullptr || *dtype->as_string() != "f32" ||
            !off->as_int() || shape->kind != json::Value::Kind::Array) {
            err = path + ": tensor " + name + ": bad entry";
            return false;
        }
        QTensor t;
        for (const auto& s : shape->items) {
            auto n = s.as_int();
            if (!n || *n < 0) { err = path + ": tensor " + name + ": bad shape"; return false; }
            t.shape.push_back(*n);
        }
        t.data.resize((size_t) t.numel());
        if (std::fseek(f.get(), base + (long) *off->as_int(), SEEK_SET) != 0 ||
            std::fread(t.data.data(), 4, t.data.size(), f.get()) != t.data.size()) {
            err = path + ": tensor " + name + ": short data";
            return false;
        }
        out.tensors.emplace(name, std::move(t));
    }
    return true;
}

}  // namespace qe::nano
