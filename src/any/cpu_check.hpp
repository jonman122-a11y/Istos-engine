// A check of the processor's speed stage that needs neither a card nor a model: check_kernels().
//
//   kernels   every set this processor can run (cpu_avx2.cpp, cpu_avx512.cpp) against the plain one (cpu_scalar.cpp), bit for
//             bit, and the plain one against a few answers worked out by hand (the order of the fold, the fused step) and
//             against itself (a word among others as the word alone). Matrices in codes are made here in every shape the
//             form allows, not only those a format packs into; a part of the rounds holds infinities and NaNs.
//   packing   every format: rows of random bytes in the file's layout, packed (cpu_pack.hpp) and compared with decode_row.
//             Codes and floats bit for bit, strips by value (value * d * scale in double precision is the decoded weight).
//   products  the programs of cpu_ops_products.hpp on a packed matrix against the same programs on the same matrix not
//             packed: the same answers written, each within 1e-4 of its size plus the answers' root mean square.
//
// The data is std::mt19937 from fixed seeds, taken as whole numbers only, so it is the same with every library. The
// products run with the set kernels() chose; the two others are reached with ISTOS_CPU_KERNELS in a run of its own.
#pragma once
#include "cpu_kernels.hpp"
#include "cpu_ops_products.hpp"
#include "cpu_pack.hpp"
#include "cpu_run.hpp"
#include "gguf.hpp"
#include <array>
#include <cmath>
#include <cstdio>
#include <exception>
#include <initializer_list>
#include <random>
#include <string>
#include <utility>
#include <vector>
#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#endif

namespace any::cpu {
namespace checking {

// What the processor has and the system keeps: the rule of choose() in cpu_scalar.cpp, which does not show its own.
struct Able { bool avx2 = false, avx512 = false; };
inline Able able() {
    Able has;
    uint32_t r[4] = {0, 0, 0, 0};
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    const auto cpuid = [&](uint32_t leaf) { int v[4]; __cpuidex(v, int(leaf), 0); for (int i = 0; i < 4; ++i) r[i] = uint32_t(v[i]); };
    const auto xcr0 = [] { return uint64_t(_xgetbv(0)); };
#elif defined(__x86_64__) || defined(__i386__)
    const auto cpuid = [&](uint32_t leaf) { __cpuid_count(leaf, 0, r[0], r[1], r[2], r[3]); };
    const auto xcr0 = [] { uint32_t lo, hi; __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0)); return uint64_t(hi) << 32 | lo; };
#else
    return has;
#endif
#if defined(_MSC_VER) ? (defined(_M_X64) || defined(_M_IX86)) : (defined(__x86_64__) || defined(__i386__))
    cpuid(0);
    if (r[0] < 7) return has;
    cpuid(1);
    const uint32_t c1 = r[2];
    if (!(c1 >> 27 & 1) || !(c1 >> 28 & 1)) return has;   // OSXSAVE and AVX
    const uint64_t kept = xcr0();
    cpuid(7);
    const uint32_t b7 = r[1];
    has.avx2 = (kept & 0x6) == 0x6 && (c1 >> 12 & 1) && (c1 >> 29 & 1) && (b7 >> 5 & 1);
    has.avx512 = has.avx2 && (kept & 0xe6) == 0xe6 && (b7 >> 16 & 1) && (b7 >> 17 & 1) && (b7 >> 30 & 1) && (b7 >> 31 & 1);
#endif
    return has;
}

inline int line(const std::string& what, bool ok, const std::string& note = "") {
    std::printf("  %-34s %s%s%s\n", what.c_str(), ok ? "ok" : "WRONG", note.empty() ? "" : "  ", note.c_str());
    return ok ? 0 : 1;
}
inline bool same(const float* a, const float* b, size_t n) { return !n || !std::memcmp(a, b, n * 4); }

// Below 1 in size.
inline float unit(std::mt19937& g) { return float(int32_t(g())) * 4.656612873077393e-10f; }
// A float of any kind but infinite and not a number: both zeros, denormals, very small and large among the ordinary.
inline float number(std::mt19937& g) {
    const uint32_t kind = g() % 32;
    if (kind == 0) return 0.0f;
    if (kind == 1) return -0.0f;
    if (kind == 2) { const uint32_t bits = (g() & 0x807fffffu) | 1u; float f; std::memcpy(&f, &bits, 4); return f; }
    if (kind == 3) return unit(g) * 1e-30f;
    if (kind == 4) return unit(g) * 1e7f;
    return unit(g);
}
inline std::vector<float> numbers(std::mt19937& g, size_t n, float times = 1.0f) {
    std::vector<float> v(n);
    for (float& f : v) f = times == 1.0f ? number(g) : unit(g) * times;
    return v;
}

// Bytes that begin on a 64-byte line, as the kernels are promised.
struct Lined {
    std::vector<uint8_t> all;
    uint8_t* p;
    explicit Lined(size_t bytes) : all(bytes + 64), p(all.data() + (64 - reinterpret_cast<uintptr_t>(all.data()) % 64) % 64) {}
};

// One time in `rare` an infinity or a NaN of any sign and payload, else number().
inline float wild(std::mt19937& g, uint32_t rare) {
    if (g() % rare) return number(g);
    const uint32_t kind = g() % 3, bits = kind == 0 ? 0x7f800000u : kind == 1 ? 0xff800000u : (g() | 0x7f800000u) | 1u;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// A matrix in codes of any shape the form allows, laid out as pack() lays one out: every part on a 64-byte line and
// followed by 64 bytes of zeros, the rows filled with zeros to a stride that is longer than they need where n0 is 256.
// Codes, scales and offsets take every value their bytes can hold; `rare` not 0 puts infinities and NaNs among d and dm.
struct Made {
    Lined q, table, sa, sb, d, dm;
    Codes m{};
    Made(std::mt19937& g, uint32_t rows, uint32_t n0, uint32_t bits, bool with_table, bool offsets, uint32_t each, uint32_t rare)
        : q(rows * ((size_t(n0) * bits / 8 + 63) / 64 * 64 + (n0 == 256 ? 64 : 0)) + 64), table(128), sa(size_t(rows) * (n0 / 16) + 64), sb(size_t(rows) * (n0 / 16) + 64),
          d(size_t(rows) * (n0 / 16 / each) * 4 + 64), dm(size_t(rows) * (n0 / 16 / each) * 4 + 64) {
        const uint32_t groups = n0 / 16, blocks = groups / each;
        const size_t used = size_t(n0) * bits / 8, stride = (used + 63) / 64 * 64 + (n0 == 256 ? 64 : 0);
        const auto any_byte = [&] { const uint32_t v = g(); return uint8_t(v % 29 == 0 ? 0x80 : v % 29 == 1 ? 0x7f : v % 29 == 2 ? 0 : v >> 8); };
        for (uint32_t r = 0; r < rows; ++r) for (size_t i = 0; i < used; ++i) q.p[r * stride + i] = any_byte();
        for (size_t i = 0; i < 16; ++i) table.p[i] = any_byte();
        for (size_t i = 0; i < size_t(rows) * groups; ++i) { sa.p[i] = any_byte(); sb.p[i] = any_byte(); }
        for (size_t i = 0; i < size_t(rows) * blocks; ++i) {
            const float one = rare ? wild(g, rare) : number(g), other = rare ? wild(g, rare) : number(g);
            std::memcpy(d.p + 4 * i, &one, 4);
            std::memcpy(dm.p + 4 * i, &other, 4);
        }
        m = Codes{q.p, with_table ? reinterpret_cast<const int8_t*>(table.p) : nullptr, reinterpret_cast<const int8_t*>(sa.p),
                  offsets ? reinterpret_cast<const int8_t*>(sb.p) : nullptr, reinterpret_cast<const float*>(d.p),
                  offsets ? reinterpret_cast<const float*>(dm.p) : nullptr, n0, groups, blocks, each, bits, stride};
    }
};

// ------------------------------------------------------------------------------------------------ kernels
inline int check_plain() {
    const Kernels& k = scalar_kernels;
    int wrong = 0;
    // 1e8, -1e8 and 1 in three of the sixteen sums: the answer is 1 or 0 by the order they are folded in.
    const auto three = [&](int big, int minus, int one) {
        float a[16] = {}, b[16];
        for (float& f : b) f = 1.0f;
        a[big] = 1e8f; a[minus] = -1e8f; a[one] = 1.0f;
        return k.dot(a, b, 16);
    };
    wrong += line("kernels scalar fold", three(0, 8, 4) == 1.0f && three(0, 4, 8) == 0.0f && three(0, 4, 2) == 1.0f && three(0, 2, 4) == 0.0f
                                             && three(0, 2, 1) == 1.0f && three(0, 1, 2) == 0.0f);
    // -1 and then (1 + 2^-12) squared into one sum: fused, the 2^-24 of the square is kept.
    float a[17] = {}, b[17] = {};
    a[0] = -1.0f; b[0] = 1.0f; a[16] = b[16] = 1.0f + 0.000244140625f;
    wrong += line("kernels scalar fused step", k.dot(a, b, 17) == 0.00048828125f + 5.9604644775390625e-8f && k.dot(a, b, 0) == 0.0f);
    return wrong;
}

// The plain rows() against itself: a word among eight and a row among several are the word and the row alone.
inline int check_alone(std::mt19937& g) {
    const Kernels& k = scalar_kernels;
    size_t cases = 0, differ = 0;
    for (const uint32_t bits : {4u, 8u})
        for (int offsets = 0; offsets < 2; ++offsets) {
            const uint32_t rows = 5, n0 = 256, groups = n0 / 16;
            const Made made(g, rows, n0, bits, bits == 4 && offsets, offsets != 0, offsets ? 16 : 2, 0);
            std::vector<float> x[8], sx[8];
            const float *xs[8], *sxs[8];
            for (int t = 0; t < 8; ++t) {
                x[t] = numbers(g, n0);
                sx[t].resize(groups);
                k.group_sums(x[t].data(), groups, sx[t].data());
                xs[t] = x[t].data();
                sxs[t] = offsets ? sx[t].data() : nullptr;
            }
            std::vector<float> all(size_t(rows) * 8);
            k.rows(made.m, xs, sxs, 8, all.data(), 0, rows);
            for (uint32_t r = 0; r < rows; ++r)
                for (int t = 0; t < 8; ++t) {
                    float one = 0;
                    k.rows(made.m, xs + t, sxs + t, 1, &one, r, r + 1);
                    ++cases;
                    if (!same(&one, &all[size_t(r) * 8 + t], 1)) ++differ;
                }
        }
    return line("kernels scalar rows a word alone", !differ, std::to_string(cases - differ) + " of " + std::to_string(cases) + " as among eight");
}

inline int check_sets(std::mt19937& g) {
    enum { Dot, Sums, Rows, Floats, Groups, Unpack, Kinds };
    static const char* const names[Kinds] = {"dot", "sums", "rows", "floats", "group_sums", "unpack"};
    const Able has = able();
    std::vector<const Kernels*> sets;
    if (has.avx2) sets.push_back(&avx2_kernels);
    if (has.avx512) sets.push_back(&avx512_kernels);
    std::vector<std::array<uint32_t, Kinds>> wrong(sets.size()), cases(sets.size());
    const Kernels& plain = scalar_kernels;
    const auto each = [&](int kind, const auto& got_same) {
        for (size_t s = 0; s < sets.size(); ++s) { ++cases[s][kind]; if (!got_same(*sets[s])) ++wrong[s][kind]; }
    };

    // dot: every length to 300 and 2048; one round in three has products that all round to a zero of either sign.
    for (size_t n = 0; n <= 301; ++n) {
        const size_t len = n == 301 ? 2048 : n;
        for (int round = 0; round < 3; ++round) {
            const std::vector<float> a = numbers(g, len, round == 2 ? 1e-30f : 1.0f), b = numbers(g, len, round == 2 ? 1e-30f : 1.0f);
            const float ref = plain.dot(a.data(), b.data(), len);
            each(Dot, [&](const Kernels& k) { const float got = k.dot(a.data(), b.data(), len); return same(&ref, &got, 1); });
        }
    }
    for (uint32_t groups = 1; groups <= 40; ++groups) {
        std::vector<float> x = numbers(g, size_t(groups) * 16), ref(groups);
        if (groups % 5 == 0) for (size_t i = 0; i < 16; ++i) x[i] = -0.0f;
        plain.group_sums(x.data(), groups, ref.data());
        each(Groups, [&](const Kernels& k) { std::vector<float> got(groups); k.group_sums(x.data(), groups, got.data()); return same(ref.data(), got.data(), groups); });
    }
    // rows and floats: 11 rows, so that rows taken four and two at a time leave some over. Every shape of a matrix in codes:
    // 4 bits with a table and without, or a signed byte; with offsets and without; blocks of 2 groups and of 16. Each once
    // with finite numbers only, once with infinities and NaNs among the blocks' floats and in the inputs of words 1 and 5.
    for (const uint32_t n0 : {256u, 2048u})
        for (const uint32_t shape : {0u, 1u, 2u})   // 4 bits, 4 bits and a table, a signed byte
            for (int offsets = 0; offsets < 2; ++offsets)
                for (const uint32_t per : {2u, 16u})
                    for (const uint32_t rare : {0u, 6u}) {
                        const uint32_t rows = 11, groups = n0 / 16;
                        const Made made(g, rows, n0, shape == 2 ? 8 : 4, shape == 1, offsets != 0, per, rare);
                        const Codes& m = made.m;
                        std::vector<float> x[8], sx[8];
                        const float *xs[8], *sxs[8];
                        for (int t = 0; t < 8; ++t) {
                            x[t] = numbers(g, n0);
                            if (rare && (t == 1 || t == 5)) for (float& f : x[t]) f = wild(g, 64);
                            sx[t].resize(groups);
                            plain.group_sums(x[t].data(), groups, sx[t].data());
                            xs[t] = x[t].data();
                            sxs[t] = offsets ? sx[t].data() : nullptr;
                        }
                        for (const uint32_t words : {1u, 2u, 3u, 8u})
                            for (const auto& [from, to] : {std::pair<uint32_t, uint32_t>{1, 11}, {0, 3}, {10, 11}}) {
                                const size_t n = size_t(to - from) * words;
                                std::vector<float> ref(n);
                                plain.rows(m, xs, sxs, words, ref.data(), from, to);
                                each(Rows, [&](const Kernels& k) { std::vector<float> got(n); k.rows(m, xs, sxs, words, got.data(), from, to); return same(ref.data(), got.data(), n); });
                            }
                        for (uint32_t r = 0; r < rows; ++r) {
                            std::vector<float> ref(n0);
                            plain.floats(m, r, ref.data());
                            each(Floats, [&](const Kernels& k) { std::vector<float> got(n0); k.floats(m, r, got.data()); return same(ref.data(), got.data(), n0); });
                        }
                    }
    // unpack: random bytes, each set of kernels against group_codes, which reads a group as the format is written down.
    for (const Q format : {Q::IQ3_S, Q::IQ3_XXS, Q::IQ2_S, Q::IQ2_XS, Q::IQ2_XXS, Q::IQ1_M}) {
        const size_t bytes = packing::format_of(int(format))->bytes;
        std::vector<uint8_t> row(40 * bytes);
        for (uint8_t& b : row) b = uint8_t(g());
        std::vector<uint8_t> ref(40 * 8 * 64, 0);
        for (uint32_t group = 0; group < 320; ++group) {
            uint8_t code[32], scale = 0;
            packing::group_codes(format, row.data() + group / 8 * bytes, group % 8, code, scale);
            for (uint32_t j = 0; j < 16; ++j) ref[group * 64 + j] = uint8_t(code[j] | code[j + 16] << 4);
            if (scale != uint8_t(packing::block_scales(format, row.data() + group / 8 * bytes) >> group % 8 * 8)) ref[0] ^= 1;   // fails below
        }
        each(Unpack, [&](const Kernels& k) { std::vector<uint8_t> got(ref.size(), 0); k.unpack(packing::grids(), packing::form_of(format), row.data(), 40, bytes, got.data()); return got == ref; });
    }
    // sums: the four tables of the formats, random codes and scale codes, block scales of any finite half.
    for (const uint32_t lines : {8u, 64u})
        for (const Q format : {Q::IQ3_S, Q::IQ3_XXS, Q::IQ2_XS, Q::IQ1_M}) {
            const uint32_t strips = 5;
            Lined codes(size_t(strips) * lines * 64);
            std::vector<uint8_t> scales(size_t(strips) * lines * 4);
            std::vector<uint16_t> d(size_t(strips) * (lines / 8) * 4);
            for (size_t i = 0; i < size_t(strips) * lines * 64; ++i) codes.p[i] = uint8_t(g());
            for (uint8_t& s : scales) s = uint8_t(g());
            for (uint16_t& h : d) h = uint16_t(g() & 0xbfffu);
            const Strips m{codes.p, scales.data(), d.data(), packing::values(format), lines, strips};
            const std::vector<float> x = numbers(g, size_t(lines) * 32);
            for (const auto& [from, to] : {std::pair<uint32_t, uint32_t>{0, 5}, {1, 4}, {4, 5}}) {
                std::vector<float> ref(strips * 4, 0.0f);
                plain.sums(m, x.data(), ref.data(), from, to);
                each(Sums, [&](const Kernels& k) { std::vector<float> got(strips * 4, 0.0f); k.sums(m, x.data(), got.data(), from, to); return same(ref.data(), got.data(), strips * 4); });
            }
        }

    int failed = 0;
    for (size_t s = 0; s < sets.size(); ++s)
        for (int kind = 0; kind < Kinds; ++kind)
            failed += line(std::string("kernels ") + sets[s]->name + " " + names[kind], !wrong[s][kind],
                           std::to_string(cases[s][kind] - wrong[s][kind]) + " of " + std::to_string(cases[s][kind]) + " as scalar");
    if (!has.avx2) std::printf("  kernels avx2                       not on this processor\n");
    if (!has.avx512) std::printf("  kernels avx512                     not on this processor\n");
    return failed;
}

// ------------------------------------------------------------------------------------------------ packing
// Rows of random bytes as the file would hold them. The blocks' scales are made finite halves: of any size below 2
// (denormal ones among them), or, with `tame`, between 1/8 and 2 so that sums of the weights keep their digits.
inline std::vector<uint8_t> file_rows(const Format& f, uint64_t rows, uint32_t n0, std::mt19937& g, bool tame) {
    const size_t blocks = size_t(rows) * (n0 / f.block);
    std::vector<uint8_t> all(blocks * f.bytes + 1);   // from byte 1: no row lies where a float or a half would
    for (uint8_t& b : all) b = uint8_t(g());
    if (packing::is_floats(f.id)) {
        if (f.id == Q::F32 && tame) for (size_t i = 0; i < blocks; ++i) { const float v = unit(g); std::memcpy(all.data() + 1 + 4 * i, &v, 4); }
        return all;
    }
    std::vector<uint32_t> places = {0};
    switch (f.id) {
    case Q::Q4_1: case Q::Q5_1: case Q::Q4_K: case Q::Q5_K: places = {0, 2}; break;
    case Q::Q2_K: places = {80, 82}; break;
    case Q::Q3_K: places = {108}; break;
    case Q::Q6_K: places = {208}; break;
    case Q::IQ1_M: places = {}; break;
    default: break;
    }
    for (size_t i = 0; i < blocks; ++i) {
        uint8_t* p = all.data() + 1 + i * f.bytes;
        if (f.id == Q::IQ1_M) p[55] &= 0xbf;   // the top of the scale's exponent, which lies in the fourth word's high bits
        for (const uint32_t at_byte : places) {
            uint16_t h = at<uint16_t>(p + at_byte);
            h = tame ? uint16_t((h & 0x83ffu) | (12 + g() % 4) << 10) : uint16_t(h & 0xbfffu);
            std::memcpy(p + at_byte, &h, 2);
        }
    }
    return all;
}

// One matrix of the format: packed, and every weight compared with decode_row. "" where all is as promised.
inline std::string packing_fault(const Format& f, uint32_t n0, uint32_t n1, uint32_t file_experts, std::vector<uint32_t> only, Team& team, std::mt19937& g, size_t& weights) {
    const std::vector<uint8_t> file = file_rows(f, uint64_t(file_experts) * n1, n0, g, false);
    Weights w;
    w.format = int(f.id);
    w.data = file.data() + 1;
    w.row_bytes = size_t(n0 / f.block) * f.bytes;
    w.n0 = n0;
    w.n1 = n1;
    w.rows = uint64_t(only.empty() ? file_experts : uint32_t(only.size())) * n1;
    w.only = std::move(only);
    const std::shared_ptr<const Packed> p = pack(w, team);
    if (f.id == Q::IQ1_S) return p || packed_size(w) ? "IQ1_S was packed" : "";
    if (!p) return "not packed";
    if (p->size != packed_size(w) || p->rows != w.rows || p->n0 != n0) return "sizes";
    std::vector<float> ref(n0), got(n0);
    const Able has = able();
    for (uint64_t r = 0; r < w.rows; ++r) {
        decode_row(f.id, w.row(r), ref.data(), n0);
        weights += n0;
        if (p->kind == Packed::Kind::floats) {
            if (!packing::is_floats(f.id)) return "kind";
            if (!same(ref.data(), p->floats + r * n0, n0)) return "row " + std::to_string(r) + " differs in bits";
        } else if (p->kind == Packed::Kind::codes) {
            const Codes& m = p->codes;
            const size_t used = size_t(n0) * m.bits / 8;
            if (!packing::is_codes(f.id) || m.n0 != n0 || m.groups != n0 / 16 || m.blocks != n0 / f.block || m.each != f.block / 16
                || m.bits != (packing::four_bits(f.id) ? 4u : 8u) || m.stride % 64 || m.stride < used || reinterpret_cast<uintptr_t>(m.q) % 64 || !m.sa || !m.d)
                return "layout";
            if (m.values != packing::code_values(f.id) || (m.values && m.bits != 4)) return "table";
            if (!m.sb != !packing::has_offsets(f.id) || !m.dm != !m.sb) return "offsets";
            for (size_t i = used; i < m.stride; ++i) if (m.q[r * m.stride + i]) return "row " + std::to_string(r) + " is not filled with zeros";
            for (const Kernels* k : {&scalar_kernels, has.avx2 ? &avx2_kernels : nullptr, has.avx512 ? &avx512_kernels : nullptr}) {
                if (!k) continue;
                k->floats(m, uint32_t(r), got.data());
                if (!same(ref.data(), got.data(), n0)) return "row " + std::to_string(r) + " differs in bits (" + k->name + ")";
            }
        } else {
            const Strips& m = p->strips;
            if (!packing::is_strips(f.id) || m.lines != n0 / 32 || uint64_t(m.strips) * 4 != w.rows || reinterpret_cast<uintptr_t>(m.codes) % 64) return "layout";
            const size_t s = size_t(r / 4), k = size_t(r % 4);
            for (uint32_t i = 0; i < n0; ++i) {
                const size_t at_line = s * m.lines + i / 32;
                const uint32_t j = i % 32, both = m.codes[at_line * 64 + 16 * k + (j & 15)], scales = m.scales[at_line * 4 + k];
                const double value = m.values->value[j < 16 ? both & 15 : both >> 4], scale = m.values->scale[j < 16 ? scales & 15 : scales >> 4];
                const double d = half(m.d[(s * (m.lines / 8) + i / 256) * 4 + k]);
                if (!(value * d * scale == double(ref[i]))) return "row " + std::to_string(r) + " weight " + std::to_string(i) + " differs";
            }
        }
    }
    return "";
}

inline int check_packing(std::mt19937& g, Team& team) {
    int failed = 0;
    for (const Format& f : formats()) {
        size_t weights = 0;
        std::string fault;
        const bool whole = packing::is_floats(f.id);
        // Chosen experts of the file out of order and one twice; rows shorter than their stride; for floats any length.
        fault = packing_fault(f, 512, 4, 3, {2, 0, 2}, team, g, weights);
        if (fault.empty()) fault = packing_fault(f, f.block == 32 ? 96 : whole ? 100 : 256, whole ? 7 : 4, 2, {}, team, g, weights);
        if (fault.empty()) fault = packing_fault(f, 2048, 8, 1, {}, team, g, weights);
        const char* promise = f.id == Q::IQ1_S ? "no packed form, decoded at use" : packing::is_strips(f.id) ? "strips, by value" : whole ? "floats, bit for bit" : "codes, bit for bit";
        failed += line(std::string("packing ") + f.name, fault.empty(), fault.empty() ? std::string(promise) + ", " + std::to_string(weights) + " weights" : fault);
    }
    // A row that is not whole blocks of the format, or not a multiple of 32, has no form in codes.
    size_t refused = 0, asked = 0;
    for (const Format& f : formats()) {
        if (!packing::is_codes(f.id)) continue;
        for (const uint32_t n0 : {16u, 48u, 128u, 272u}) {
            if (n0 % f.block == 0 && n0 % 32 == 0) continue;
            const std::vector<uint8_t> file((n0 / f.block + 1) * f.bytes * 2, uint8_t(0));
            Weights w;
            w.format = int(f.id);
            w.data = file.data();
            w.row_bytes = size_t(n0 / f.block + 1) * f.bytes;
            w.n0 = n0;
            w.n1 = 2;
            w.rows = 2;
            ++asked;
            if (!pack(w, team) && !packed_size(w)) ++refused;
        }
    }
    failed += line("packing rows of no whole blocks", refused == asked, std::to_string(refused) + " of " + std::to_string(asked) + " left to decode_row");
    return failed;
}

// ------------------------------------------------------------------------------------------------ products
struct Product {
    const char* name;
    Op op;
    uint32_t T, share = 1, cycle = 0, gy = 1;
    std::vector<uint32_t> ids;
};

// The program on the matrix packed and not packed: the same answers written, and each within 1e-4.
inline int product_agrees(const std::string& matrix, const Product& c, Weights& w, const std::shared_ptr<const Packed>& packed, uint32_t rowWords,
                          bool experts, Team& team, std::mt19937& g) {
    const uint32_t n0 = w.n0, n1 = w.n1, x0 = 3, y0 = 5, xStep = n0 / 4 + 1, yStep = n1 + 3;
    std::vector<float> x(4 * (size_t(x0) + size_t((c.T - 1) / c.share) * xStep) + n0);
    for (float& f : x) f = unit(g);
    const uint32_t mark = 0x7fc0abcdu;
    std::vector<uint32_t> ids = c.ids;
    ids.resize((std::max)(ids.size(), size_t(c.T)), 0u);
    uint32_t numbers[16] = {n0, n1, c.T, x0, y0, xStep, yStep, rowWords, experts ? n1 * rowWords : 0u, c.share, c.cycle, 0, 0, 0, 0, 0};
    std::vector<uint32_t> y[2];
    bool was_packed = false;
    for (int way = 0; way < 2; ++way) {
        y[way].assign(size_t(y0) + size_t(c.T - 1) * yStep + n1, mark);
        w.packed = way ? packed : nullptr;
        Run r;
        r.b[1] = Span{reinterpret_cast<uint8_t*>(x.data()), x.size() * 4};
        r.b[2] = Span{reinterpret_cast<uint8_t*>(y[way].data()), y[way].size() * 4};
        r.b[3] = Span{reinterpret_cast<uint8_t*>(ids.data()), ids.size() * 4};
        r.w[0] = &w;
        r.p = numbers;
        r.gy = c.gy;
        r.team = &team;
        if (way) was_packed = products::packed_of(w, products::Sizes(r)) != nullptr;
        c.op(r);
    }
    w.packed = nullptr;
    const auto real = [](uint32_t bits) { float f; std::memcpy(&f, &bits, 4); return double(f); };
    size_t written = 0, elsewhere = 0;
    double squares = 0;
    for (size_t i = 0; i < y[0].size(); ++i) {
        if ((y[0][i] == mark) != (y[1][i] == mark)) ++elsewhere;
        else if (y[0][i] != mark) { ++written; squares += real(y[0][i]) * real(y[0][i]); }
    }
    const double rms = written ? std::sqrt(squares / double(written)) : 0;
    double worst = 0;
    for (size_t i = 0; i < y[0].size(); ++i) {
        if (y[0][i] == mark || y[1][i] == mark) continue;
        const double a = real(y[0][i]), b = real(y[1][i]), gap = std::fabs(a - b) / (std::fabs(a) + rms);
        worst = !(gap <= worst) ? gap : worst;   // not a number is the worst there is
    }
    char note[96];
    std::snprintf(note, sizeof note, "%zu answers, largest gap %.1e%s", written, worst, was_packed ? "" : ", the packed matrix was not used");
    return line("products " + matrix + " " + c.name + " T=" + std::to_string(c.T), was_packed && written && !elsewhere && worst <= 1e-4 && rms > 0 && std::isfinite(rms), note);
}

// The loops between the products, against the plain kernels: lengths of all kinds, with numbers from tiny to infinite.
inline int check_loops(std::mt19937& g) {
    const Able has = able();
    int failed = 0;
    for (const Kernels* k : {has.avx2 ? &avx2_kernels : nullptr, has.avx512 ? &avx512_kernels : nullptr}) if (k) {
        uint32_t wrong = 0, cases = 0;
        for (const size_t n : {4, 16, 32, 100, 128, 2048}) for (const float size : {1.0f, 1e-4f, 1e-7f, 1e6f, 1e-20f}) for (int more = 0; more < 2; ++more) {
            std::vector<float> s = numbers(g, n, size), a = numbers(g, n), b = numbers(g, n), t = s, x(n), y(n);
            std::vector<uint16_t> h(n), i(n);
            const float p = scalar_kernels.blend(s.data(), a.data(), 0.7f, more ? b.data() : nullptr, -0.3f, n), q = k->blend(t.data(), a.data(), 0.7f, more ? b.data() : nullptr, -0.3f, n);
            bool ok = same(&p, &q, 1) && same(s.data(), t.data(), n);
            s = numbers(g, n, size);
            if (more) s[n / 2] = INFINITY, s[n / 3] = -INFINITY, s[1] = 65504.0f * 40;
            scalar_kernels.scaled(s.data(), 1.3f, a.data(), x.data(), more ? h.data() : nullptr, n);
            k->scaled(s.data(), 1.3f, a.data(), y.data(), more ? i.data() : nullptr, n);
            ok = ok && same(x.data(), y.data(), n) && h == i;
            s = t = numbers(g, n, size);
            float c[2], d[2];
            scalar_kernels.decay(s.data(), 0.9f, a.data(), b.data(), n, c, c + 1);
            k->decay(t.data(), 0.9f, a.data(), b.data(), n, d, d + 1);
            ok = ok && same(c, d, 2) && same(s.data(), t.data(), n);
            scalar_kernels.add(s.data(), 0.4f, b.data(), n);
            k->add(t.data(), 0.4f, b.data(), n);
            ok = ok && same(s.data(), t.data(), n);
            ++cases;
            wrong += !ok;
        }
        failed += line(std::string("loops ") + k->name, !wrong, std::to_string(cases) + " cases");
    }
    return failed;
}

inline int check_products(std::mt19937& g, Team& team) {
    int failed = 0;
    const auto matrix = [&](Q q, uint32_t n0, uint32_t n1, uint32_t file_experts, std::vector<uint32_t> only, std::vector<uint8_t>& file) {
        const Format& f = *packing::format_of(int(q));
        file = file_rows(f, uint64_t(file_experts) * n1, n0, g, true);
        Weights w;
        w.format = int(q);
        w.data = file.data() + 1;
        w.row_bytes = size_t(n0 / f.block) * f.bytes;
        w.n0 = n0;
        w.n1 = n1;
        w.rows = uint64_t(only.empty() ? file_experts : uint32_t(only.size())) * n1;
        w.only = std::move(only);
        return w;
    };
    std::vector<uint8_t> file;
    {   // one matrix: a word alone, a window of words, a window and a rest, and 16 words or more (rows made floats)
        Weights w = matrix(Q::Q4_K, 512, 96, 1, {}, file);
        const auto packed = pack(w, team);
        for (const Product& c : {Product{"step", products::step, 1}, Product{"step", products::step, 5}, Product{"step", products::step, 20},
                                 Product{"many", products::many, 11}})
            failed += product_agrees("Q4_K", c, w, packed, 72, false, team, g);
    }
    // every format in codes: a window of words read at once (Kernels::rows), and 16 words or more (Kernels::floats and dot)
    for (const Format& f : formats()) {
        if (!packing::is_codes(f.id) || f.id == Q::Q4_K) continue;
        Weights w = matrix(f.id, 512, 48, 1, {}, file);
        const auto packed = pack(w, team);
        for (const Product& c : {Product{"step", products::step, 5}, Product{"step", products::step, 20}})
            failed += product_agrees(f.name, c, w, packed, uint32_t((w.row_bytes + 3) / 4), false, team, g);
    }
    {   // codes with chosen experts: the slots' rows, and the group sums of each word, are those of the word's own slot
        Weights w = matrix(Q::Q5_K, 512, 64, 6, {5, 0, 3, 3}, file);
        const auto packed = pack(w, team);
        const std::vector<uint32_t> ids = {0, 3, 1, 0xffffffffu, 2, 2, 0, 1};
        for (const Product& c : {Product{"step", products::step, 8, 2, 0, 1, ids}, Product{"group", products::group, 8, 2, 0, 3, ids}})
            failed += product_agrees("Q5_K", c, w, packed, uint32_t((w.row_bytes + 3) / 4), true, team, g);
    }
    {   // chosen experts, two of them reading each word's row; a word whose expert lies elsewhere is not written
        Weights w = matrix(Q::IQ3_XXS, 512, 64, 6, {5, 0, 3, 3}, file);
        const auto packed = pack(w, team);
        const std::vector<uint32_t> ids = {0, 3, 1, 0xffffffffu, 2, 2, 0, 1};
        for (const Product& c : {Product{"step", products::step, 8, 2, 0, 1, ids}, Product{"step cycle", products::step, 8, 2, 4, 1, {}},
                                 Product{"group", products::group, 8, 2, 0, 3, ids}})
            failed += product_agrees("IQ3_XXS", c, w, packed, 50, true, team, g);
    }
    {
        Weights w = matrix(Q::F32, 100, 40, 1, {}, file);
        const auto packed = pack(w, team);
        failed += product_agrees("F32", Product{"tile", products::tile, 7}, w, packed, 100, false, team, g);
    }
    return failed;
}

}  // namespace checking

// Prints a line a check and returns how many were wrong. Needs no card and no model; a few tenths of a second.
inline int check_kernels() {
    using namespace checking;
    int failed = 0;
    const auto part = [&](const char* name, const auto& run) {
        try { failed += run(); }
        catch (const std::exception& e) { failed += line(name, false, std::string("stopped: ") + e.what()); }
    };
    std::mt19937 g(20261224u);
    Team team(4);
    part("kernels", [&] { return check_plain() + check_alone(g) + check_sets(g) + check_loops(g); });
    part("packing", [&] { return check_packing(g, team); });
    part("products", [&] {
        std::printf("  products run with kernels()        %s\n", kernels().name);
        return check_products(g, team);
    });
    std::printf("  %d wrong\n", failed);
    return failed;
}

}  // namespace any::cpu
