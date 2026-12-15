// The packed trellis expert format: the reader and the reference decode, on a small file written here and (when
// present) on a finished layer of the requantisation run. CPU only.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

#include "experts/trellis_cpu.hpp"
#include "model/trellis_pack.hpp"
#include "qe_test.hpp"

using namespace qe::model;

namespace {

std::string fixture_dir(const char* variable) {
    const char* value = std::getenv(variable);
    if (value && *value) return value;
    std::printf("  SKIP: set %s to the optional test pack directory\n", variable);
    return {};
}

// A stacked file as trellis_format.create_experts lays it out.
// codec: nullptr (the trellis code) or a codec name for the header; with one the table is zero, as
// trellis_format.create_experts writes an int8-row file
std::string write_stacked(const char* name, int experts, int rows, int cols, int k, std::vector<uint16_t>& lut,
                          std::vector<uint16_t>& scale, std::vector<uint32_t>& words, uint32_t seed,
                          const char* codec = nullptr) {
    const int tiles = (rows / 16) * (cols / 16);
    std::mt19937 rng(seed);
    lut.resize(4096);
    for (auto& v : lut) v = codec ? (uint16_t) 0 : float_to_fp16(std::normal_distribution<float>(0.f, 1.f)(rng));
    scale.resize((size_t) experts * rows);
    for (auto& v : scale) v = float_to_fp16(0.01f + 0.05f * (float) (rng() % 100) / 100.f);
    words.resize((size_t) experts * tiles * 8 * k);
    for (auto& v : words) v = rng();
    auto align = [](size_t n) { return (n + 63) / 64 * 64; };
    auto header = [&](size_t lo, size_t so, size_t wo, size_t fb) {
        char b[640];
        std::snprintf(b, sizeof b,
                      "{\"format\": \"qtrl1-experts\", \"version\": 1, \"experts\": %d, \"rows\": %d, \"cols\": %d, \"k\": %d, "
                      "\"l_state\": 12, \"tile\": 16, \"tiles\": %d, \"extra\": {}, \"lut_offset\": %zu, \"scale_offset\": %zu, "
                      "\"words_offset\": %zu, \"file_bytes\": %zu%s%s%s}", experts, rows, cols, k, tiles, lo, so, wo, fb,
                      codec ? ", \"codec\": \"" : "", codec ? codec : "", codec ? "\"" : "");
        return std::string(b);
    };
    const size_t lo = align(12 + header(0, 0, 0, 0).size() + 64), so = align(lo + 8192), wo = align(so + scale.size() * 2),
                 fb = wo + words.size() * 4;
    std::string text = header(lo, so, wo, fb);
    text.resize(lo - 12, ' ');
    const std::string path = (std::filesystem::temp_directory_path() / name).string();
    std::FILE* f = std::fopen(path.c_str(), "wb");
    const char magic[8] = {'Q', 'T', 'R', 'L', '1', 'E', 0, 0};
    const uint32_t jn = (uint32_t) text.size();
    std::fwrite(magic, 1, 8, f);
    std::fwrite(&jn, 4, 1, f);
    std::fwrite(text.data(), 1, text.size(), f);
    std::fwrite(lut.data(), 2, lut.size(), f);
    std::vector<uint8_t> pad(so - lo - 8192, 0);
    std::fwrite(pad.data(), 1, pad.size(), f);
    std::fwrite(scale.data(), 2, scale.size(), f);
    pad.assign(wo - so - scale.size() * 2, 0);
    std::fwrite(pad.data(), 1, pad.size(), f);
    std::fwrite(words.data(), 4, words.size(), f);
    std::fclose(f);
    return path;
}

// trellis_format.code_indices, written out symbol by symbol: the 12-bit window ending at symbol p, oldest symbol low.
uint32_t index_by_symbols(const uint32_t* t, int p, int k) {
    const int m = 12 / k;
    uint32_t idx = 0;
    for (int j = 0; j < m; ++j) {
        const int sym_pos = ((p - m + 1 + j) % 256 + 256) % 256;
        uint32_t sym = 0;
        for (int b = 0; b < k; ++b) {
            const int bit = sym_pos * k + b;
            sym |= ((t[bit / 32] >> (bit % 32)) & 1u) << b;
        }
        idx |= sym << (j * k);
    }
    return idx;
}

}  // namespace

TEST(fp16_conversions_round_to_nearest_even) {
    CHECK(fp16_to_float(0x3C00) == 1.0f && fp16_to_float(0xC000) == -2.0f && fp16_to_float(0x0001) == std::ldexp(1.0f, -24));
    CHECK(float_to_fp16(1.0f) == 0x3C00 && float_to_fp16(-2.0f) == 0xC000 && float_to_fp16(0.0f) == 0);
    CHECK(float_to_fp16(1.0f + std::ldexp(1.0f, -11)) == 0x3C00);          // a tie: to the even mantissa
    CHECK(float_to_fp16(1.0f + 3 * std::ldexp(1.0f, -11)) == 0x3C02);      // a tie the other way
    CHECK(float_to_fp16(70000.0f) == 0x7C00 && float_to_fp16(std::ldexp(1.0f, -24)) == 0x0001);
    std::mt19937 rng(7);
    for (int i = 0; i < 2000; ++i) {   // every fp16 value survives the round trip
        const uint16_t h = (uint16_t) rng();
        if (((h >> 10) & 0x1F) == 31) continue;
        CHECK(float_to_fp16(fp16_to_float(h)) == h);
    }
}

TEST(trellis_reader_and_decode_follow_the_format) {
    for (int k : {2, 3, 4}) {
        std::vector<uint16_t> lut, scale;
        std::vector<uint32_t> words;
        const int E = 3, rows = 32, cols = 48, tiles = 6;
        const std::string path = write_stacked("qe_trellis_test.qtrl1e", E, rows, cols, k, lut, scale, words, 100u + (uint32_t) k);
        std::string err;
        {
            auto f = TrellisFile::open(path, err);
            CHECK(f != nullptr);
            if (!f) { std::printf("  %s\n", err.c_str()); return; }
            CHECK(f->experts() == E && f->rows() == rows && f->cols() == cols && f->k() == k && f->tiles() == tiles);
            CHECK(std::memcmp(f->lut(), lut.data(), 8192) == 0);
            CHECK(std::memcmp(f->scale(2), scale.data() + 2 * rows, (size_t) rows * 2) == 0);
            CHECK(std::memcmp(f->words(1), words.data() + (size_t) tiles * 8 * k, (size_t) tiles * 32 * k) == 0);
            CHECK(f->segment_bytes() == (size_t) rows * 2 + (size_t) tiles * 32 * k);
            std::vector<uint8_t> seg(f->segment_bytes());
            f->copy_segment(1, seg.data());
            // every position of every tile: the window index, and the weight
            bool same_index = true, same_weight = true;
            for (int t = 0; t < tiles; ++t)
                for (int p = 0; p < 256; ++p) {
                    const uint32_t* tw = f->words(1) + (size_t) t * 8 * k;
                    same_index = same_index && trellis_index(tw, p, k) == index_by_symbols(tw, p, k);
                    const int r = (t / (cols / 16)) * 16 + p / 16, c = (t % (cols / 16)) * 16 + p % 16;
                    const float want = fp16_to_float(lut[index_by_symbols(tw, p, k)]) * fp16_to_float(scale[(size_t) rows + r]);
                    same_weight = same_weight && trellis_weight(seg.data(), f->lut(), rows, cols, k, r, c) == want;
                }
            CHECK(same_index);
            CHECK(same_weight);
        }
        std::filesystem::remove(path);
    }
    std::string err;
    CHECK(TrellisFile::open("no-such-file.qtrl1e", err) == nullptr);
}

// Codec int8-row (k 8): the reader and the reference decode, byte p of a tile being the int8 weight at position p.
TEST(trellis_int8_row_reader_and_decode) {
    std::vector<uint16_t> lut, scale;
    std::vector<uint32_t> words;
    const int E = 3, rows = 32, cols = 48, tiles = 6;
    const std::string path = write_stacked("qe_trellis_int8.qtrl1e", E, rows, cols, 8, lut, scale, words, 808u, "int8-row");
    std::string err;
    {
        auto f = TrellisFile::open(path, err);
        CHECK(f != nullptr);
        if (!f) { std::printf("  %s\n", err.c_str()); return; }
        CHECK(f->k() == kInt8K && f->int8() && !f->fp8() && f->experts() == E && f->tiles() == tiles);
        CHECK(f->segment_bytes() == (size_t) rows * 2 + (size_t) tiles * 256);
        std::vector<uint8_t> seg(f->segment_bytes());
        f->copy_segment(2, seg.data());
        const auto* sym = reinterpret_cast<const int8_t*>(words.data() + (size_t) 2 * tiles * 64);
        bool same = true;
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < cols; ++c) {
                const int t = (r / 16) * (cols / 16) + c / 16, p = (r % 16) * 16 + c % 16;
                const float want = (float) sym[(size_t) t * 256 + (size_t) p] * fp16_to_float(scale[(size_t) 2 * rows + (size_t) r]);
                same = same && trellis_weight(seg.data(), f->lut(), rows, cols, kInt8K, r, c) == want;
            }
        CHECK(same);
    }
    std::filesystem::remove(path);
}

// k 8 needs the codec, the codec needs k 8, and an unknown codec is refused.
TEST(trellis_int8_row_codec_rules) {
    std::vector<uint16_t> lut, scale;
    std::vector<uint32_t> words;
    struct Case { int k; const char* codec; const char* why; };
    const Case cases[] = {{8, nullptr, "k = 8 needs codec int8-row"}, {3, "int8-row", "codec int8-row needs k = 8"},
                          {8, "int8-col", "unknown codec"}};
    for (const Case& c : cases) {
        const std::string path = write_stacked("qe_trellis_codec.qtrl1e", 2, 16, 32, c.k, lut, scale, words, 9u, c.codec);
        std::string err;
        CHECK(TrellisFile::open(path, err) == nullptr);
        CHECK(err.find(c.why) != std::string::npos);
        if (err.find(c.why) == std::string::npos) std::printf("  k %d: %s\n", c.k, err.c_str());
        std::filesystem::remove(path);
    }
}

// The CPU routine at k 8 against a double-precision product of the reference weights.
TEST(trellis_cpu_routine_int8_row) {
    std::vector<uint16_t> lut, scale;
    std::vector<uint32_t> words;
    const int E = 2, rows = 48, cols = 64, T = 5;
    const std::string path = write_stacked("qe_trellis_int8_cpu.qtrl1e", E, rows, cols, 8, lut, scale, words, 4242u, "int8-row");
    std::string err;
    {
        auto f = TrellisFile::open(path, err);
        CHECK(f != nullptr);
        if (!f) { std::printf("  %s\n", err.c_str()); return; }
        std::vector<uint8_t> seg(f->segment_bytes());
        f->copy_segment(1, seg.data());
        const qe::experts::TrellisProj p{reinterpret_cast<const uint16_t*>(seg.data()),
                                         reinterpret_cast<const uint32_t*>(seg.data() + TrellisFile::words_offset(rows)), rows, cols, kInt8K};
        std::vector<float> x((size_t) T * cols), y((size_t) T * rows, 0.f);
        uint32_t s = 99u;
        for (float& v : x) { s = s * 1664525u + 1013904223u; v = ((float) (s >> 8) / 16777216.0f - 0.5f) * 4.0f; }
        qe::experts::trellis_proj_rows(p, nullptr, x.data(), T, cols, y.data(), rows, 0, rows);
        double num = 0, den = 0;
        for (int tk = 0; tk < T; ++tk)
            for (int r = 0; r < rows; ++r) {
                double ref = 0;
                for (int c = 0; c < cols; ++c)
                    ref += (double) trellis_weight(seg.data(), f->lut(), rows, cols, kInt8K, r, c) * x[(size_t) tk * cols + (size_t) c];
                const double e = y[(size_t) tk * rows + (size_t) r] - ref;
                num += e * e;
                den += ref * ref;
            }
        const double rel = std::sqrt(num / std::max(den, 1e-30));
        std::printf("  int8-row CPU routine, %d tokens: relative L2 %.2e\n", T, rel);
        CHECK(rel < 1e-5);
    }
    std::filesystem::remove(path);
}

TEST(trellis_layer_of_the_requantisation_run) {
    const std::string dir = fixture_dir("ISTOS_TEST_TRELLIS_DIR");
    if (dir.empty()) return;
    if (!std::filesystem::exists(dir + "/L2-gate.qtrl1e")) { std::printf("  SKIP: no finished trellis layer\n"); return; }
    std::string err;
    auto t = TrellisLayer::open(dir, 2, 2560, 640, 512, err);
    CHECK(t != nullptr);
    if (!t) { std::printf("  %s\n", err.c_str()); return; }
    CHECK(t->blob_bytes() == t->gate_bytes() * 2 + t->down_bytes());
    std::vector<uint8_t> blob(t->blob_bytes());
    t->copy_blob(310, blob.data());
    // the code table has unit mean square, so a row's weights have about its scale as their root mean square
    double worst = 0;
    for (int r : {0, 17, 639}) {
        double ss = 0;
        for (int c = 0; c < 2560; ++c) {
            const float w = trellis_weight(blob.data(), t->gate.lut(0), 640, 2560, t->gate.k(0), r, c);
            ss += (double) w * w;
        }
        const double s = fp16_to_float(t->gate.scale(310)[r]);
        worst = std::max(worst, std::fabs(std::sqrt(ss / 2560.0) / s - 1.0));
    }
    std::printf("  layer 2 expert 310: k %d / %d, blob %zu bytes, row rms / scale off by at most %.3f\n", t->gate.k(0), t->down.k(0),
                t->blob_bytes(), worst);
    CHECK(worst < 0.25);
    CHECK(TrellisLayer::open(dir, 2, 2560, 640, 511, err) == nullptr);
}

// The CPU routine (experts/trellis_cpu.hpp) against the reference expert on real blobs: x and h rounded to fp16 as
// on the GPU; gate/up/down by trellis_proj_rows for 9 tokens at once (two groups of up to 8), in row pieces.
TEST(trellis_cpu_routine_matches_the_reference_expert) {
    const std::string dir = fixture_dir("ISTOS_TEST_TRELLIS_DIR");
    if (dir.empty()) return;
    if (!std::filesystem::exists(dir + "/L12-gate.qtrl1e")) { std::printf("  SKIP: no trellis layers\n"); return; }
    const int N = 2560, FF = 640, T = 9;
    for (int layer : {2, 12}) {
        std::string err;
        auto t = TrellisLayer::open(dir, layer, N, FF, 512, err);
        CHECK(t != nullptr);
        if (!t) return;
        std::vector<uint8_t> blob(t->blob_bytes());
        t->copy_blob(77, blob.data());
        std::vector<float> lut(3 * 4096);
        const uint16_t* tabs[3] = {t->gate.lut(0), t->up.lut(0), t->down.lut(0)};
        for (int q = 0; q < 3; ++q)
            for (int i = 0; i < 4096; ++i) lut[(size_t) q * 4096 + (size_t) i] = fp16_to_float(tabs[q][i]);
        std::vector<float> x((size_t) T * N);
        uint32_t s = 12345u + (uint32_t) layer;
        for (float& v : x) { s = s * 1664525u + 1013904223u; v = ((float) (s >> 8) / 16777216.0f - 0.5f) * 4.0f; }
        std::vector<float> x16 = x;
        qe::experts::trellis_round_fp16_cpu(x16.data(), (int64_t) x16.size());
        const size_t gsc = ((size_t) FF * 2 + 15) & ~(size_t) 15, dsc = ((size_t) N * 2 + 15) & ~(size_t) 15;
        const size_t gseg = t->gate_bytes(), useg = t->up_bytes();
        const qe::experts::TrellisProj pg{reinterpret_cast<const uint16_t*>(blob.data()), reinterpret_cast<const uint32_t*>(blob.data() + gsc), FF, N, t->gate.k(0)};
        const qe::experts::TrellisProj pu{reinterpret_cast<const uint16_t*>(blob.data() + gseg), reinterpret_cast<const uint32_t*>(blob.data() + gseg + gsc), FF, N, t->gate.k(0)};
        const uint8_t* d = blob.data() + gseg + useg;
        const qe::experts::TrellisProj pd{reinterpret_cast<const uint16_t*>(d), reinterpret_cast<const uint32_t*>(d + dsc), N, FF, t->down.k(0)};
        std::vector<float> g((size_t) T * FF), u((size_t) T * FF), y((size_t) T * N);
        for (int r0 = 0; r0 < FF; r0 += 64) {
            qe::experts::trellis_proj_rows(pg, lut.data(), x16.data(), T, N, g.data(), FF, r0, r0 + 64);
            qe::experts::trellis_proj_rows(pu, lut.data() + 4096, x16.data(), T, N, u.data(), FF, r0, r0 + 64);
        }
        for (size_t i = 0; i < g.size(); ++i) g[i] = g[i] / (1.0f + std::exp(-g[i])) * u[i];
        qe::experts::trellis_round_fp16_cpu(g.data(), (int64_t) g.size());
        for (int r0 = 0; r0 < N; r0 += 256) qe::experts::trellis_proj_rows(pd, lut.data() + 8192, g.data(), T, FF, y.data(), N, r0, r0 + 256);
        double worst = 0;
        std::vector<double> ref(N);
        for (int tk = 0; tk < T; ++tk) {
            trellis_expert_reference(blob.data(), tabs[0], tabs[1], tabs[2], N, FF, t->gate.k(0), t->down.k(0), x.data() + (size_t) tk * N, ref.data());
            double num = 0, den = 0;
            for (int i = 0; i < N; ++i) { const double e = y[(size_t) tk * N + i] - ref[(size_t) i]; num += e * e; den += ref[(size_t) i] * ref[(size_t) i]; }
            worst = std::max(worst, std::sqrt(num / std::max(den, 1e-30)));
        }
        std::printf("  layer %d (k %d/%d), %s routine, %d tokens: worst relative L2 %.2e\n", layer, t->gate.k(0), t->down.k(0),
                    qe::experts::trellis_cpu_avx512() ? "AVX-512" : "portable", T, worst);
        CHECK(worst < 1e-4);
    }
}

// A qtrl1-mixed pack (Athena's loader test pack): every expert at its own bit widths, from its own k-file, with its
// file's table; the CPU routine at those widths (1 included) against the three-width reference expert.
TEST(trellis_mixed_pack_reader_and_cpu_routine) {
    const std::string dir = fixture_dir("ISTOS_TEST_MIXED_DIR");
    if (dir.empty()) return;
    if (!std::filesystem::exists(dir + "/manifest.json")) { std::printf("  SKIP: no qtrl1-mixed test pack\n"); return; }
    const int N = 2560, FF = 640, T = 3;
    std::string err;
    auto t = TrellisLayer::open(dir, 10, N, FF, 512, err);
    CHECK(t != nullptr);
    if (!t) { std::printf("  %s\n", err.c_str()); return; }
    CHECK(t->mixed());
    // Athena's layout: expert 0 gate k1 / up k4 / down k3, expert 2 gate k3 / up k1 / down k4, the rest k2
    CHECK(t->gate.k(0) == 1 && t->up.k(0) == 4 && t->down.k(0) == 3);
    CHECK(t->gate.k(2) == 3 && t->up.k(2) == 1 && t->down.k(2) == 4);
    CHECK(t->gate.k(5) == 2 && t->up.k(5) == 2 && t->down.k(5) == 2);
    CHECK(t->blob_bytes(0) == TrellisFile::segment_bytes(FF, N, 1) + TrellisFile::segment_bytes(FF, N, 4) + TrellisFile::segment_bytes(N, FF, 3));
    CHECK(t->blob_bytes() >= t->blob_bytes(0) && t->blob_bytes() >= t->blob_bytes(2) && t->blob_bytes() >= t->blob_bytes(5));
    // the slot is the largest complete expert, which a mixed layer keeps below the sum of its largest segments
    std::printf("  layer 10 slot: largest expert %zu bytes, sum of the largest segments %zu\n", t->blob_bytes(),
                t->gate_bytes() + t->up_bytes() + t->down_bytes());
    CHECK(t->blob_bytes() <= t->gate_bytes() + t->up_bytes() + t->down_bytes());
    auto u = TrellisLayer::open(dir, 2, N, FF, 512, err);   // a uniform projection inside the mixed manifest
    CHECK(u != nullptr && !u->mixed() && u->gate.k(0) == 2 && u->down.k(0) == 4);
    std::vector<float> x((size_t) T * N);
    uint32_t s = 777u;
    for (float& v : x) { s = s * 1664525u + 1013904223u; v = ((float) (s >> 8) / 16777216.0f - 0.5f) * 4.0f; }
    std::vector<float> x16 = x;
    qe::experts::trellis_round_fp16_cpu(x16.data(), (int64_t) x16.size());
    const size_t gsc = ((size_t) FF * 2 + 15) & ~(size_t) 15, dsc = ((size_t) N * 2 + 15) & ~(size_t) 15;
    double worst = 0;
    for (int e : {0, 2, 5}) {
        std::vector<uint8_t> blob(t->blob_bytes(e));
        t->copy_blob(e, blob.data());
        auto lutf = [](const uint16_t* l) { std::vector<float> v(4096); for (int i = 0; i < 4096; ++i) v[(size_t) i] = fp16_to_float(l[i]); return v; };
        const std::vector<float> lg = lutf(t->gate.lut(e)), lu = lutf(t->up.lut(e)), ld = lutf(t->down.lut(e));
        const size_t gs = t->gate_bytes(e), us = t->up_bytes(e);
        const qe::experts::TrellisProj pg{reinterpret_cast<const uint16_t*>(blob.data()), reinterpret_cast<const uint32_t*>(blob.data() + gsc), FF, N, t->gate.k(e)};
        const qe::experts::TrellisProj pu{reinterpret_cast<const uint16_t*>(blob.data() + gs), reinterpret_cast<const uint32_t*>(blob.data() + gs + gsc), FF, N, t->up.k(e)};
        const uint8_t* d = blob.data() + gs + us;
        const qe::experts::TrellisProj pd{reinterpret_cast<const uint16_t*>(d), reinterpret_cast<const uint32_t*>(d + dsc), N, FF, t->down.k(e)};
        std::vector<float> g((size_t) T * FF), uu((size_t) T * FF), y((size_t) T * N);
        qe::experts::trellis_proj_rows(pg, lg.data(), x16.data(), T, N, g.data(), FF, 0, FF);
        qe::experts::trellis_proj_rows(pu, lu.data(), x16.data(), T, N, uu.data(), FF, 0, FF);
        for (size_t i = 0; i < g.size(); ++i) g[i] = g[i] / (1.0f + std::exp(-g[i])) * uu[i];
        qe::experts::trellis_round_fp16_cpu(g.data(), (int64_t) g.size());
        qe::experts::trellis_proj_rows(pd, ld.data(), g.data(), T, FF, y.data(), N, 0, N);
        std::vector<double> ref(N);
        for (int tk = 0; tk < T; ++tk) {
            trellis_expert_reference3(blob.data(), t->gate.lut(e), t->up.lut(e), t->down.lut(e), N, FF, t->gate.k(e), t->up.k(e), t->down.k(e),
                                      x.data() + (size_t) tk * N, ref.data());
            double num = 0, den = 0;
            for (int i = 0; i < N; ++i) { const double df = y[(size_t) tk * N + i] - ref[(size_t) i]; num += df * df; den += ref[(size_t) i] * ref[(size_t) i]; }
            worst = std::max(worst, std::sqrt(num / std::max(den, 1e-30)));
        }
    }
    std::printf("  layer 10 mixed (experts 0, 2, 5; k 1-4): CPU routine against the reference, worst relative L2 %.2e\n", worst);
    CHECK(worst < 1e-4);
}

TEST(fp8_pack_reader_edit_and_reference) {
    const std::string dir = fixture_dir("ISTOS_TEST_FP8_DIR");
    if (dir.empty()) return;
    if (!std::filesystem::exists(dir + "/manifest.json") || !std::filesystem::exists(dir + "/L10-down.qfp8e")) {
        std::printf("  SKIP: no FP8 pack\n");
        return;
    }
    const int N = 2560, FF = 640;
    std::string err;
    auto t = TrellisLayer::open(dir, 10, N, FF, 512, err);
    CHECK(t != nullptr);
    if (!t) { std::printf("  %s\n", err.c_str()); return; }
    CHECK(t->fp8() && !t->mixed() && t->gate.k(0) == kFp8K && t->down.k(511) == kFp8K);
    CHECK(is_trellis_type(kTrellisTypeBase + kFp8K));
    double rn = 0;
    for (float v : t->edit_dir) rn += (double) v * v;
    CHECK((int) t->edit_dir.size() == N && std::fabs(rn - 1.0) < 1e-5);
    const auto& gf = *t->gate.files[0];
    const auto& df = *t->down.files[0];
    CHECK(gf.fp8_edit_offset() < 0 && df.fp8_edit_offset() >= 0);
    CHECK(t->blob_bytes(7) == gf.segment_bytes() + t->up.files[0]->segment_bytes() + df.segment_bytes());
    auto e4m3 = [](uint8_t b) {
        const int e = (b >> 3) & 15, m = b & 7;
        const double x = e == 0 ? m / 8.0 * std::ldexp(1.0, -6) : (1 + m / 8.0) * std::ldexp(1.0, e - 7);
        return (b & 0x80) ? -x : x;
    };
    double worst_s = 0, worst_y = 0;
    for (int e : {0, 123, 511}) {
        std::vector<uint8_t> blob(t->blob_bytes(e)), blob2(t->blob_bytes(e));
        t->copy_blob(e, blob.data());
        CHECK(t->read_blob(e, blob2.data()) && blob == blob2);
        const size_t gs = t->gate_bytes(e), us = t->up_bytes(e);
        // the dequantised matrices (double) and, for down, the edit vector s = W^T r recomputed from them
        auto deq = [&](const uint8_t* seg, int64_t wo, int rows, int cols) {
            std::vector<double> W((size_t) rows * cols);
            const float* sc = reinterpret_cast<const float*>(seg);
            for (int r = 0; r < rows; ++r)
                for (int c = 0; c < cols; ++c)
                    W[(size_t) r * cols + c] = e4m3(seg[wo + (size_t) r * cols + c]) * sc[(r / 128) * (cols / 128) + c / 128];
            return W;
        };
        const std::vector<double> G = deq(blob.data(), gf.fp8_weight_offset(), FF, N), U = deq(blob.data() + gs, gf.fp8_weight_offset(), FF, N);
        const uint8_t* dseg = blob.data() + gs + us;
        std::vector<double> D = deq(dseg, df.fp8_weight_offset(), N, FF);
        const float* sv = reinterpret_cast<const float*>(dseg + df.fp8_edit_offset());
        for (int c = 0; c < FF; ++c) {
            double s = 0, mag = 0;
            for (int r = 0; r < N; ++r) { s += D[(size_t) r * FF + c] * t->edit_dir[(size_t) r]; mag += std::fabs(D[(size_t) r * FF + c]); }
            worst_s = std::max(worst_s, std::fabs(s - sv[c]) / std::max(mag / N, 1e-12));
        }
        // the teacher's form: the edited matrix W' = W - r (r^T W), every weight rounded to fp16, against the reference
        for (int r = 0; r < N; ++r)
            for (int c = 0; c < FF; ++c) D[(size_t) r * FF + c] -= (double) t->edit_dir[(size_t) r] * sv[c];
        auto r16 = [](double v) { return (double) fp16_to_float(float_to_fp16((float) v)); };
        std::vector<float> x(N);
        uint32_t st = 99u + (uint32_t) e;
        for (float& v : x) { st = st * 1664525u + 1013904223u; v = ((float) (st >> 8) / 16777216.0f - 0.5f) * 4.0f; }
        std::vector<double> h(FF), yt(N), ref(N);
        for (int f = 0; f < FF; ++f) {
            double g = 0, u = 0;
            for (int c = 0; c < N; ++c) {
                const double xv = r16(x[(size_t) c]);
                g += r16(G[(size_t) f * N + c]) * xv;
                u += r16(U[(size_t) f * N + c]) * xv;
            }
            h[(size_t) f] = r16(g / (1 + std::exp(-g)) * u);
        }
        for (int r = 0; r < N; ++r) {
            double y = 0;
            for (int f = 0; f < FF; ++f) y += r16(D[(size_t) r * FF + f]) * h[(size_t) f];
            yt[(size_t) r] = y;
        }
        fp8_expert_reference(blob.data(), gs, us, df.fp8_edit_offset(), gf.fp8_weight_offset(), df.fp8_weight_offset(),
                             t->edit_dir.data(), N, FF, x.data(), ref.data());
        double num = 0, den = 0;
        for (int r = 0; r < N; ++r) { num += (yt[(size_t) r] - ref[(size_t) r]) * (yt[(size_t) r] - ref[(size_t) r]); den += yt[(size_t) r] * yt[(size_t) r]; }
        worst_y = std::max(worst_y, std::sqrt(num / std::max(den, 1e-30)));
    }
    std::printf("  FP8 pack layer 10: stored s against W^T r %.2e (relative to mean |W|), reference expert against the teacher's "
                "edited-fp16 form %.2e\n", worst_s, worst_y);
    CHECK(worst_s < 1e-5);
    CHECK(worst_y < 2e-3);
}
