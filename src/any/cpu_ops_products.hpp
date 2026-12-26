// The products y = W x on the processor: "step", "many" and "group" (mul.comp) and "tile" (mulmany.comp, TILE).
//
// What the four are given, as Model::mul sends it:
//   binding 0  the matrix. It is not in the buffer: w[0] says where the file holds it. Row r of the buffer starts at word
//              r * rowWords; an expert slot e starts at word e * expertWords, and expertWords is n1 * rowWords, so row j of
//              slot e is buffer row e * (expertWords / rowWords) + j.
//   binding 1  the inputs, floats. Word t reads n0 of them from float 4 * (x0 + t / share * xStep): x0 and xStep count four floats.
//   binding 2  the answers, floats. Word t writes n1 of them from float y0 + t * yStep. Nothing else is written.
//   binding 3  a slot for every word (uint), where the program reads one.
//   numbers    u0 n0, u1 n1, u2 T, u3 x0, u4 y0, u5 xStep, u6 yStep, u7 rowWords, then among the real ones as whole numbers
//              fu0 expertWords, fu1 share, fu2 cycle.
// "Word" is a row of answers: with experts it is one chosen expert of a word, and `share` of them read one row of input.
//
// The four differ only in which slot a word takes and which words are left out. A row's product is made in one of five
// ways, by what the matrix was packed into at load (cpu_pack.hpp, cpu_kernels.hpp) and by how many words read its slot:
//   strips           Kernels::sums, four rows a strip, one word a call. The same from the file's rows where the experts do not fit packed.
//   codes, 1 to 15   Kernels::rows, up to 8 words a call: the matrix is read once for a window of 2 to 8 words.
//   codes, 16 or more  Kernels::floats of a row once, then Kernels::dot with every word's input.
//   floats           Kernels::dot of the row with each input.
//   not packed       decode_row and dot16(), as before the kernels.
// Which results have the same bits:
//   - Within one way an answer depends on its row and its input alone: the same bits from each of the four programs, for a
//     word alone or among others, in whatever tasks the rows are spread and on any number of threads. So a word in "step"
//     alone and the same word in a window of up to 15 are equal bit for bit (both Kernels::rows), and strips and floats
//     give one answer whatever the number of words.
//   - Codes read by 16 words or more differ in the last bits from the same words read by fewer: there a weight is rounded
//     to a float before it meets the input, as in the card's many-word programs.
//   - A matrix that is not packed differs in the last bits from a packed one (dot16 rounds the product and the sum apart,
//     the kernels fuse them), and the three kernel sets give each other's bits exactly.
// The number of words is counted for a slot: the words of the job that read the same rows.
//
// Who writes what these read, and who reads what they write (Model in model.hpp), all in floats of 32 bits unless said:
//   inputs   rows of n0 floats one after another from float 0, xStep = n0 / 4 apart: left by norm, gather, mix, copy,
//            normgate, another product, or the host (the word tables' rows). Compressed attention reads a head's row
//            from a wider one (xStep = the wider row / 4) and chosen experts read their word's row (t / share).
//            Halves that norm leaves behind the floats for a card's few-word programs are not read here.
//   ids      uint a word, by pick (the expert's number) or place (its slot in this place, 0xffffffff for elsewhere).
//   answers  rows of n1 floats, yStep apart from y0, read by the same programs, by merge (experts' rows: word, then
//            chosen expert) and by the host (the scores: rows of the vocabulary).
// A read or a write that would leave its buffer or the matrix throws, with the program's name, before anything is written.
#pragma once
#include "cpu_kernels.hpp"
#include "cpu_kept.hpp"
#include "cpu_run.hpp"
#include "gguf.hpp"
#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>

namespace any::cpu {

// The sum of a[i] * b[i] in a fixed order: element i goes to running sum i % 16, and the sixteen are folded by halves,
// 16 to 8 (k with k + 8), 8 to 4 (k with k + 4), 4 to 2, 2 to 1:
//   (((s0+s8)+(s4+s12)) + ((s2+s10)+(s6+s14))) + (((s1+s9)+(s5+s13)) + ((s3+s11)+(s7+s15)))
// The product and the sum are two steps (no fused multiply-add). Used for a matrix that was not packed.
inline float dot16(const float* a, const float* b, size_t n) {
    float s[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    size_t i = 0;
    for (; i + 16 <= n; i += 16)
        for (size_t k = 0; k < 16; ++k) s[k] += a[i + k] * b[i + k];
    for (size_t k = 0; i < n; ++i, ++k) s[k] += a[i] * b[i];
    for (size_t k = 0; k < 8; ++k) s[k] += s[k + 8];
    for (size_t k = 0; k < 4; ++k) s[k] += s[k + 4];
    return (s[0] + s[2]) + (s[1] + s[3]);
}

namespace products {

// The numbers of a product, as the shaders' Push names them.
struct Sizes {
    uint32_t n0, n1, T, x0, y0, xStep, yStep, rowWords, expertWords, share, cycle;
    explicit Sizes(const Run& r)
        : n0(r.u(0)), n1(r.u(1)), T(r.u(2)), x0(r.u(3)), y0(r.u(4)), xStep(r.u(5)), yStep(r.u(6)), rowWords(r.u(7)),
          expertWords(r.fu(0)), share(r.fu(1)), cycle(r.fu(2)) {}
};

// A word and the slot whose rows it reads.
using Chosen = std::pair<uint32_t, uint32_t>;   // slot, word

// What the ways of multiplying share: the words sorted by slot, where each slot's words begin, and where a word reads and writes.
struct Job {
    const Run& r;
    const Sizes& p;
    const std::vector<Chosen>& chosen;
    const std::vector<size_t>& runs;   // where each slot's words begin in chosen, and the end
    uint64_t slot_rows;
    uint32_t share;
    const float* x;
    float* y;
    size_t slots() const { return runs.size() - 1; }
    const float* in(uint32_t t) const { return x + 4 * (size_t(p.x0) + size_t(t / share) * p.xStep); }
    float* out(uint32_t t) const { return y + size_t(p.y0) + size_t(t) * p.yStep; }
};

// f(unit, from, to) for every unit below `units` and the rows from..to of its slot, all rows below n1 once. A task is about
// `aim` multiply-adds, one_row being those of a row of a unit: some rows of one unit (at least `least` and a multiple of
// `whole`), or, where a unit is less than a task, several units. How the rows fall into tasks changes no answer.
template <class F> inline void spread(const Job& j, size_t units, double one_row, double aim, uint32_t least, uint32_t whole, F&& f) {
    const uint32_t n1 = j.p.n1;
    double want = (std::max)(double(least), aim / (std::max)(one_row, 1.0));
    uint32_t rows = want >= double(n1) ? n1 : uint32_t(want);
    rows = (std::max)(whole, rows - rows % whole);
    size_t pieces = 1, per = 1;
    if (rows >= n1) { rows = n1; per = size_t((std::max)(1.0, (std::min)(double(units), aim / (std::max)(one_row * n1, 1.0)))); }
    else pieces = (size_t(n1) + rows - 1) / rows;
    const size_t groups = (units + per - 1) / per;
    const auto task = [&](size_t i) {
        const uint32_t from = uint32_t(i % pieces) * rows, to = (std::min)(n1, from + rows);
        const size_t g = i / pieces;
        for (size_t u = g * per; u < (std::min)(units, (g + 1) * per); ++u) f(u, from, to);
    };
    if (groups * pieces == 1) task(0);
    else j.r.each(groups * pieces, task);
}

// The packed matrix where it is the one the job describes, else null and the file's rows are decoded.
inline const Packed* packed_of(const Weights& w, const Sizes& p) {
    const Packed* k = w.packed.get();
    if (!k || k->n0 != p.n0 || k->rows != w.rows || k->rows > 0xffffffffull) return nullptr;
    switch (k->kind) {
    case Packed::Kind::strips: {
        const Strips& m = k->strips;
        return m.codes && m.scales && m.d && m.values && uint64_t(m.lines) * 32 == p.n0 && m.lines % 8 == 0 && uint64_t(m.strips) * 4 == k->rows ? k : nullptr;
    }
    case Packed::Kind::codes: {
        const Codes& m = k->codes;
        return m.q && m.sa && m.d && !m.sb == !m.dm && m.n0 == p.n0 && uint64_t(m.groups) * 16 == p.n0 && m.each && uint64_t(m.blocks) * m.each == m.groups
                   && (m.bits == 4 || m.bits == 8) && (!m.values || m.bits == 4) && m.stride >= size_t(p.n0) * m.bits / 8 ? k : nullptr;
    }
    case Packed::Kind::floats: return k->floats ? k : nullptr;
    }
    return nullptr;
}

// Strips: a task is a word and some strips of its slot, about a million weights (an expert of the target model), or
// several words where a matrix is smaller. A strip's four answers are written straight to their place. A slot that does
// not begin or end on a strip (none does in a model: pack() refuses such experts) takes its rows from a strip made apart.
inline void strip_products(const Job& j, const Strips& all, const Kept* kept = nullptr) {
    const Kernels& k = kernels();
    const auto from_strip = [&](const Strips& m, uint32_t s) {
        Strips part = m;
        part.codes += size_t(s) * m.lines * 64;
        part.scales += size_t(s) * m.lines * 4;
        part.d += size_t(s) * (m.lines / 8) * 4;
        part.strips = m.strips - s;
        return part;
    };
    spread(j, j.chosen.size(), double(j.p.n0), 1048576.0, 4, 4, [&](size_t i, uint32_t from, uint32_t to) {
        const Chosen c = j.chosen[i];
        const Strips m = kept ? kept->strips(size_t(c.first)) : all;
        const uint64_t base = kept ? 0 : c.first * j.slot_rows;
        const float* in = j.in(c.second);
        float* out = j.out(c.second);
        for (uint64_t a = base + from, b = base + to; a < b;) {
            const Strips part = from_strip(m, uint32_t(a / 4));
            if (a % 4 == 0 && a + 4 <= b) {
                const uint32_t n = uint32_t((b - a) / 4);
                k.sums(part, in, out + (a - base), 0, n);
                a += 4 * uint64_t(n);
            } else {
                float four[4];
                k.sums(part, in, four, 0, 1);
                for (uint64_t e = a % 4; e < 4 && a < b; ++e, ++a) out[a - base] = four[e];
            }
        }
    });
}

// Strips made from the file's rows as they are needed, a few at a time in the first cache, each for all the words of its slot: no
// second copy of the experts lies in memory. The kernel is that of packed strips, so the answers are the same bits.
inline void file_products(const Job& j, const Kept& kept) {
    const Kernels& k = kernels();
    const Grids& tables = packing::grids();
    const Weights& w = *j.r.w[0];
    const uint32_t lines = kept.one.lines, most = (std::max)(1u, 256u / lines);   // strips at a time: 17 KiB
    spread(j, j.slots(), double(j.p.n0) * double(j.chosen.size()) / double(j.slots()), 262144.0, 4, 4, [&](size_t run, uint32_t from, uint32_t to) {
        struct alignas(64) Line { uint8_t byte[64]; };
        thread_local std::vector<Line> codes;
        thread_local std::vector<uint8_t> scales;
        thread_local std::vector<uint16_t> d;
        if (codes.size() < size_t(most) * lines) { codes.resize(size_t(most) * lines); scales.resize(size_t(most) * lines * 4); d.resize(size_t(most) * lines / 2); }
        const uint64_t base = j.chosen[j.runs[run]].first * j.slot_rows;
        for (uint32_t a = from; a < to;) {
            const uint32_t n = (std::min)(most, (to - a + 3) / 4);
            for (uint32_t s = 0; s < n; ++s)
                packing::strip_of(w, tables, k, kept.q, kept.block_bytes, lines, base + a + 4 * s, codes[size_t(s) * lines].byte, scales.data() + size_t(s) * lines * 4, d.data() + size_t(s) * lines / 2);
            const Strips made{codes[0].byte, scales.data(), d.data(), packing::values(kept.q), lines, n};
            for (size_t i = j.runs[run]; i < j.runs[run + 1]; ++i) k.sums(made, j.in(j.chosen[i].second), j.out(j.chosen[i].second) + a, 0, n);
            a += 4 * n;
        }
    });
}

// Codes: a task is a stretch of rows of one slot, read once for up to 8 words. A slot with 16 words or more has each row
// made floats once, a stretch of rows at a time, and every word's input then meets the stretch while it is in the cache.
inline void code_products(const Job& j, const Codes& m) {
    const Kernels& k = kernels();
    const size_t n = j.chosen.size();
    // The sums of each input over its groups of 16, which the offsets are multiplied with: once a job.
    std::vector<float> sums;
    if (m.sb) {
        sums.resize(n * m.groups);
        for (size_t run = 0; run < j.slots(); ++run) {
            if (j.runs[run + 1] - j.runs[run] >= 16) continue;
            for (size_t i = j.runs[run]; i < j.runs[run + 1]; ++i) k.group_sums(j.in(j.chosen[i].second), m.groups, sums.data() + i * m.groups);
        }
    }
    const size_t wide = (size_t(m.n0) + 63) & ~size_t(63);   // floats kept for a row made floats
    const double words = double(n) / double(j.slots());
    spread(j, j.slots(), double(m.n0) * words, 131072.0, 16, 1, [&](size_t run, uint32_t from, uint32_t to) {
        const size_t first = j.runs[run], count = j.runs[run + 1] - first;
        const uint32_t base = uint32_t(j.chosen[first].first * j.slot_rows), rows = to - from;
        thread_local std::vector<float> kept;
        if (count >= 16) {
            if (kept.size() < rows * wide) kept.resize(rows * wide);
            for (uint32_t e = 0; e < rows; ++e) k.floats(m, base + from + e, kept.data() + e * wide);
            for (size_t i = first; i < first + count; ++i) {
                const float* in = j.in(j.chosen[i].second);
                float* out = j.out(j.chosen[i].second) + from;
                for (uint32_t e = 0; e < rows; ++e) out[e] = k.dot(kept.data() + e * wide, in, m.n0);
            }
            return;
        }
        for (size_t at = 0; at < count; at += 8) {
            const uint32_t window = uint32_t((std::min)(size_t(8), count - at));
            const float *in[8], *sx[8];
            for (uint32_t t = 0; t < window; ++t) {
                in[t] = j.in(j.chosen[first + at + t].second);
                sx[t] = m.sb ? sums.data() + (first + at + t) * m.groups : nullptr;
            }
            if (window == 1) { k.rows(m, in, sx, 1, j.out(j.chosen[first + at].second) + from, base + from, base + to); continue; }
            if (kept.size() < size_t(rows) * window) kept.resize(size_t(rows) * window);
            k.rows(m, in, sx, window, kept.data(), base + from, base + to);
            for (uint32_t t = 0; t < window; ++t) {
                float* out = j.out(j.chosen[first + at + t].second) + from;
                for (uint32_t e = 0; e < rows; ++e) out[e] = kept[size_t(e) * window + t];
            }
        }
    });
}

// Floats: a task is a stretch of rows of one slot, and every word's input meets the stretch while it is in the cache.
inline void float_products(const Job& j, const float* m) {
    const Kernels& k = kernels();
    const size_t n0 = j.p.n0;
    spread(j, j.slots(), double(n0) * double(j.chosen.size()) / double(j.slots()), 131072.0, 16, 1, [&](size_t run, uint32_t from, uint32_t to) {
        const float* rows = m + (j.chosen[j.runs[run]].first * j.slot_rows + from) * n0;
        for (size_t i = j.runs[run]; i < j.runs[run + 1]; ++i) {
            const float* in = j.in(j.chosen[i].second);
            float* out = j.out(j.chosen[i].second) + from;
            for (uint32_t e = 0; e < to - from; ++e) out[e] = k.dot(rows + size_t(e) * n0, in, n0);
        }
    });
}

// y[y0 + t * yStep + j] = row j of the word's slot . the word's input, for every word of `chosen` and every j below n1.
// chosen is sorted by slot here, so that a row is read once for the words of its slot. A word stands in chosen once.
inline void multiply(const Run& r, const Sizes& p, std::vector<Chosen>& chosen, const char* name) {
    const auto fail = [&](const char* what) { throw std::runtime_error(std::string("the processor's program ") + name + " " + what); };
    const Weights* w = r.w[0];
    // A matrix that was packed for a card and uploaded (the drafter's, draft.hpp) has no place in the file known here.
    if (!w) fail("needs the matrix of the file behind binding 0");
    if (w->n0 != p.n0) fail("was given a row length that is not the matrix's");
    if (!w->only.empty() && !w->n1) fail("was given chosen experts of no rows");
    if (chosen.empty() || !p.n1 || !p.n0) return;
    // The shader's base is slot * expertWords words, and a row is rowWords of them.
    if (p.expertWords && (!p.rowWords || p.expertWords % p.rowWords)) fail("was given experts that are not whole rows");
    const uint64_t slot_rows = p.rowWords ? p.expertWords / p.rowWords : 0;
    const uint32_t share = (std::max)(p.share, 1u);   // the shader divides by it: Model::mul never sends 0
    // Everything a word reads and writes lies inside the matrix and the buffers, or nothing is computed.
    uint64_t x_from = UINT64_MAX, x_to = 0, y_from = UINT64_MAX, y_to = 0;   // floats
    for (const Chosen& c : chosen) {
        if (c.first * slot_rows + p.n1 > w->rows) fail("was sent to an expert outside the matrix");
        const uint64_t x = 4 * (uint64_t(p.x0) + uint64_t(c.second / share) * p.xStep), y = uint64_t(p.y0) + uint64_t(c.second) * p.yStep;
        x_from = (std::min)(x_from, x); x_to = (std::max)(x_to, x + p.n0);
        y_from = (std::min)(y_from, y); y_to = (std::max)(y_to, y + p.n1);
    }
    if (x_to > r.b[1].floats()) fail("would read past its inputs (binding 1)");
    if (y_to > r.b[2].floats()) fail("would write past its answers (binding 2)");
    // Words whose answers lie in each other, or in the inputs, would be written in the order the threads happen to take them.
    if (chosen.size() > 1 && p.yStep < p.n1) fail("was given answers that lie in each other");
    const float* const x_at = r.b[1].f();
    const float* const y_at = r.b[2].f();
    if (x_at + x_from < y_at + y_to && y_at + y_from < x_at + x_to) fail("was given answers that lie in its inputs");
    std::stable_sort(chosen.begin(), chosen.end(), [](const Chosen& a, const Chosen& b) { return a.first < b.first; });
    std::vector<size_t> runs;   // where each slot's words begin in chosen, and the end
    for (size_t i = 0; i < chosen.size(); ++i) if (!i || chosen[i].first != chosen[i - 1].first) runs.push_back(i);
    const size_t slots = runs.size();
    runs.push_back(chosen.size());

    const float* x = r.b[1].f();
    float* y = r.b[2].f();
    if (const Packed* packed = packed_of(*w, p)) {
        const Job job{r, p, chosen, runs, slot_rows, share, x, y};
        if (packed->kind == Packed::Kind::strips) strip_products(job, packed->strips);
        else if (packed->kind == Packed::Kind::codes) code_products(job, packed->codes);
        else float_products(job, packed->floats);
        return;
    }
    if (w->kept && !w->kept->pool.room && slot_rows == w->n1 && p.n1 == w->n1) { file_products(Job{r, p, chosen, runs, slot_rows, share, x, y}, *w->kept); return; }
    if (w->kept && w->kept->fits(slot_rows, p.n1)) {
        // As many experts at a time as may stay: a long read can choose more of them than there is room for.
        for (size_t run = 0; run < slots;) {
            const size_t end = run + w->kept->bring(*w, *r.team, slots - run, [&](size_t i) { return size_t(chosen[runs[run + i]].first); });
            std::vector<Chosen> some(chosen.begin() + ptrdiff_t(runs[run]), chosen.begin() + ptrdiff_t(runs[end]));
            strip_products(Job{r, p, some, runs, slot_rows, share, x, y}, Strips{}, w->kept.get());
            run = end;
        }
        return;
    }
    // Not packed: the file's rows are decoded at every use.
    const Q format = Q(w->format);
    // A task is some rows of one slot, each decoded once and multiplied with the inputs of all the slot's words. How many rows
    // a task takes changes no answer: an answer is one dot16().
    const auto rows_of = [&](size_t run, uint32_t from, uint32_t to) {
        thread_local std::vector<float> row;
        if (row.size() < w->n0) row.resize(w->n0);
        const uint64_t base = chosen[runs[run]].first * slot_rows;
        for (uint32_t j = from; j < to; ++j) {
            decode_row(format, w->row(base + j), row.data(), w->n0);
            for (size_t i = runs[run]; i < runs[run + 1]; ++i) {
                const uint32_t t = chosen[i].second;
                y[size_t(p.y0) + size_t(t) * p.yStep + j] = dot16(row.data(), x + 4 * (size_t(p.x0) + size_t(t / share) * p.xStep), p.n0);
            }
        }
    };
    const double work = double(p.n0) * p.n1 * double(chosen.size());
    if (work < 50000) {
        for (size_t run = 0; run < slots; ++run) rows_of(run, 0, p.n1);
        return;
    }
    // About 32,768 multiply-adds a task, so that a matrix of short rows does not wake a thread for each.
    const double one_row = double(p.n0) * double(chosen.size()) / double(slots);
    const uint32_t rows = uint32_t((std::max)(1.0, (std::min)(double(p.n1), 32768.0 / one_row)));
    const size_t pieces = (size_t(p.n1) + rows - 1) / rows;
    r.each(slots * pieces, [&](size_t i) {
        const uint32_t from = uint32_t(i % pieces) * rows;
        rows_of(i / pieces, from, (std::min)(p.n1, from + rows));
    });
}

// ids for words below T, where a program reads them: binding 3 is a few zeros when the product has none.
inline const uint32_t* slots_of(const Run& r, uint32_t T, bool read, const char* name) {
    if (read && uint64_t(T) * 4 > r.b[3].bytes) throw std::runtime_error(std::string("the processor's program ") + name + " would read past its ids (binding 3)");
    return r.b[3].u();
}

// "step" (mul.comp, STEP): a dispatch row is a word. Without experts (expertWords 0) every word reads the one matrix. With them
// word t reads slot t % cycle where cycle is not 0, else slot ids[t]; ids[t] = 0xffffffff then says the expert lies elsewhere
// (the other place of a split model) and the word is not written.
inline void step(const Run& r) {
    const Sizes p(r);
    const uint32_t* ids = slots_of(r, p.T, p.expertWords && !p.cycle, "step");
    std::vector<Chosen> chosen;
    chosen.reserve(p.T);
    for (uint32_t t = 0; t < p.T; ++t) {
        if (!p.expertWords) { chosen.push_back({0u, t}); continue; }
        if (!p.cycle && ids[t] == 0xffffffffu) continue;
        chosen.push_back({p.cycle ? t % p.cycle : ids[t], t});
    }
    multiply(r, p, chosen, "step");
}

// "many" (mul.comp without STEP or GROUP): a dispatch row is eight words that share each decoded weight row. Model::mul sends
// it no experts. Were it sent some, the eight would all read the slot of their first word (t0 = t rounded down to 8:
// t0 % cycle or ids[t0]), as the shader's do, and 0xffffffff would not be a mark: that is kept here.
inline void many(const Run& r) {
    const Sizes p(r);
    const uint32_t* ids = slots_of(r, p.T, p.expertWords && !p.cycle, "many");
    std::vector<Chosen> chosen;
    chosen.reserve(p.T);
    for (uint32_t t = 0; t < p.T; ++t) {
        const uint32_t t0 = t & ~7u;
        chosen.push_back({!p.expertWords ? 0u : p.cycle ? t0 % p.cycle : ids[t0], t});
    }
    multiply(r, p, chosen, "many");
}

// "group" (mul.comp, GROUP): a dispatch row is an expert slot, which gathers the words t below T with ids[t] equal to it.
// The number of slots has no push constant: it is the dispatch's second count (Model::mul passes the experts of this place
// there), so gy is read here. A word whose id is not below it, 0xffffffff among them, is not written. cycle is not read.
// The shader gathers at most MOST_CHOSEN (2048) words a slot; Model never reads more words in one go, and no limit is set here.
inline void group(const Run& r) {
    const Sizes p(r);
    const uint32_t* ids = slots_of(r, p.T, true, "group");
    std::vector<Chosen> chosen;
    chosen.reserve(p.T);
    for (uint32_t t = 0; t < p.T; ++t) if (ids[t] < r.gy) chosen.push_back({ids[t], t});
    multiply(r, p, chosen, "group");
}

// "tile" (tile_F32: mulmany.comp, TILE): full-precision weights and many words, 32 rows by 32 words a workgroup. It reads
// neither ids, expertWords, share nor cycle: word t reads the input at x0 + t * xStep and every word the one matrix.
inline void tile(const Run& r) {
    Sizes p(r);
    p.expertWords = 0; p.share = 1; p.cycle = 0;
    std::vector<Chosen> chosen;
    chosen.reserve(p.T);
    for (uint32_t t = 0; t < p.T; ++t) chosen.push_back({0u, t});
    multiply(r, p, chosen, "tile");
}

}  // namespace products

inline void add_products(Table& table) {
    table["step"] = products::step;
    table["many"] = products::many;
    table["group"] = products::group;
    table["tile"] = products::tile;
}

}  // namespace any::cpu
