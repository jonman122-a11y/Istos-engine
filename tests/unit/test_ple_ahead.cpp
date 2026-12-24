// The per-token table (PLE): a batch whose reads were started ahead gives the same values as a plain request.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "qe_test.hpp"
#include "strata/kernels/ngram.hpp"

namespace sk = strata::kernels;

namespace {
constexpr uint64_t ROWS = 5000, ROW = sk::PLE_ROW_BYTES, HEAD = sk::PLE_HEAD_DIM;

// A GGUF that holds nothing but an IQ4_NL table of ROWS rows with pseudo-random bytes.
std::string write_table(const char* name) {
    const std::string path = (std::filesystem::temp_directory_path() / name).string();
    std::FILE* f = std::fopen(path.c_str(), "wb");
    size_t at = 0;
    auto put = [&](const void* p, size_t n) { std::fwrite(p, 1, n, f); at += n; };
    auto u32 = [&](uint32_t v) { put(&v, 4); };
    auto u64 = [&](uint64_t v) { put(&v, 8); };
    const std::string tensor = "per_layer_token_embd.weight";
    put("GGUF", 4); u32(3); u64(1); u64(0);
    u64(tensor.size()); put(tensor.data(), tensor.size());
    u32(2); u64(HEAD); u64(ROWS); u32(20); u64(0);   // 20 = IQ4_NL
    const char zero[32] = {};
    put(zero, (32 - at % 32) % 32);
    uint32_t x = 12345;
    std::vector<uint8_t> data(ROWS * ROW);
    for (auto& b : data) { x = x * 1664525u + 1013904223u; b = (uint8_t) (x >> 24); }
    put(data.data(), data.size());
    std::fclose(f);
    return path;
}

std::vector<uint32_t> request(size_t tokens, uint32_t seed) {
    std::vector<uint32_t> rows(tokens * sk::PLE_N_HEADS);
    for (auto& r : rows) { seed = seed * 1664525u + 1013904223u; r = (seed >> 8) % (uint32_t) ROWS; }
    return rows;
}

std::vector<float> read(sk::PleTable& t, const std::vector<uint32_t>& rows, bool& ok) {
    std::vector<float> out(rows.size() * HEAD, -1.0f);
    std::string err;
    ok = t.gather_batch(rows.data(), rows.size() / sk::PLE_N_HEADS, out.data(), err);
    return out;
}

bool equal(const std::vector<float>& a, const std::vector<float>& b) {   // bytes: random scales may be NaN
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
}
}  // namespace

TEST(ple_rows_read_ahead_are_the_rows_of_a_plain_request) {
    const std::string path = write_table("qe_ple_ahead.gguf");
    for (const sk::PleIo mode : {sk::PleIo::Direct, sk::PleIo::Mmap}) {
        sk::PleIoOptions io;
        io.mode = mode;
        io.cache_rows = 64;   // small, so that most rows come from the file every time
        sk::PleTable plain, ahead;
        std::string err;
        CHECK(plain.open(path, err, io));
        CHECK(ahead.open(path, err, io));
        const auto a = request(700, 1), b = request(300, 2), c = request(1, 3);
        bool ok = false, ok2 = false;
        const auto want_a = read(plain, a, ok), want_b = read(plain, b, ok2), want_c = read(plain, c, ok2);
        CHECK(ok && ok2);

        ahead.issue_batch(a.data(), 700);
        CHECK(equal(read(ahead, a, ok), want_a) && ok);
        CHECK(equal(read(ahead, a, ok), want_a) && ok);           // asked for again: nothing waits any more

        ahead.issue_batch(a.data(), 700);
        ahead.issue_batch(b.data(), 300);                          // ignored: one batch at a time
        CHECK(equal(read(ahead, b, ok), want_b) && ok);           // not the rows that wait
        CHECK(equal(read(ahead, c, ok), want_c) && ok);

        ahead.issue_batch(b.data(), 300);
        CHECK(equal(read(ahead, request(0, 0), ok), {}) && ok);   // an empty request takes the waiting batch away too
        CHECK(equal(read(ahead, b, ok), want_b) && ok);
        std::vector<float> into(7, 5.0f);                          // a vector takes the waiting rows as they are
        ahead.issue_batch(a.data(), 700);
        CHECK(ahead.gather_batch(a.data(), 700, into, err) && equal(into, want_a));
        CHECK(ahead.gather_batch(b.data(), 300, into, err) && equal(into, want_b));   // and rows nobody asked for before
        ahead.issue_batch(a.data(), 700);
        CHECK(ahead.gather_batch(c.data(), 1, into, err) && equal(into, want_c));
        ahead.issue_batch(a.data(), 700);                          // closed with a batch on its way
    }
    std::remove(path.c_str());
}
