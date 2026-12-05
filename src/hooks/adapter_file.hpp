// SRLORA01 residual-adapter files (ENGINE_PROTOCOL_SPEC.md 5.2): "SRLORA01", int32 n, int32 rank, int32 layer,
// float32 alpha, then A [rank][n] f32 and B [n][rank] f32, little-endian, nothing after. Checks as Strata's loader
// makes them, with the layer range of its branch-layer build (1..n_layers-1).
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace qe::hooks {

struct AdapterFile {
    int32_t n = 0, rank = 0, layer = 0;
    float alpha = 0.0f;
    std::vector<float> a, b;
    uint64_t key = 0;   // FNV-1a 64 over the file bytes (an identity for listings; never 0)
};

inline bool read_adapter_file(const std::string& path, int64_t expect_n, int64_t n_layers, AdapterFile& out, std::string& err) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { err = "cannot open the adapter file"; return false; }
    const std::streamoff size = f.tellg();
    if (size < 24 || size > (std::streamoff) (64 << 20)) { err = "the adapter file is not 24 bytes .. 64 MiB"; return false; }
    std::vector<char> buf((size_t) size);
    f.seekg(0);
    if (!f.read(buf.data(), size)) { err = "cannot read the adapter file"; return false; }
    if (std::memcmp(buf.data(), "SRLORA01", 8) != 0) { err = "not an SRLORA01 file"; return false; }
    std::memcpy(&out.n, buf.data() + 8, 4);
    std::memcpy(&out.rank, buf.data() + 12, 4);
    std::memcpy(&out.layer, buf.data() + 16, 4);
    std::memcpy(&out.alpha, buf.data() + 20, 4);
    if (out.n != expect_n) { err = "the adapter's width is not hc * n_embd"; return false; }
    if (out.rank < 1 || out.rank > 64) { err = "the adapter's rank must be 1..64"; return false; }
    if (out.layer < 1 || out.layer > n_layers - 1) { err = "the adapter's layer must be 1.." + std::to_string(n_layers - 1); return false; }
    if (!std::isfinite(out.alpha)) { err = "the adapter's alpha is not finite"; return false; }
    const size_t vals = (size_t) out.rank * (size_t) out.n;
    if ((size_t) size != 24 + 8 * vals) { err = "the adapter file's size does not match its header"; return false; }
    out.a.resize(vals);
    out.b.resize(vals);
    std::memcpy(out.a.data(), buf.data() + 24, vals * 4);
    std::memcpy(out.b.data(), buf.data() + 24 + vals * 4, vals * 4);
    for (float v : out.a) if (!std::isfinite(v)) { err = "the adapter holds a non-finite value"; return false; }
    for (float v : out.b) if (!std::isfinite(v)) { err = "the adapter holds a non-finite value"; return false; }
    uint64_t h = 1469598103934665603ull;
    for (char c : buf) { h ^= (unsigned char) c; h *= 1099511628211ull; }
    out.key = h ? h : 1;
    return true;
}

}  // namespace qe::hooks
