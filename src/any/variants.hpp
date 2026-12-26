// istos-any --model FILE --time N,N --variants DIR,DIR: other compiled programs against the built-in ones, with one load of the model.
// A DIR holds .spv files named like the programs they stand in for (tools/any/variant.py makes them). Tests only: nothing that
// serves calls this.
#pragma once
#include "model.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <fstream>

namespace any::variants {
using U = uint32_t;

struct Variant { std::string name; Model::Programs programs; };

inline Variant load(const std::string& dir) {
    namespace fs = std::filesystem;
    need(fs::is_directory(dir), dir + " is not a folder of programs");
    Variant v;
    v.name = fs::path(dir).filename().string();
    if (v.name.empty()) v.name = fs::path(dir).parent_path().filename().string();
    std::string replaced;
    U found = 0;
    for (const auto& entry : fs::directory_iterator(dir)) {
        if (entry.path().extension() != ".spv") continue;
        const std::string name = entry.path().stem().string();
        const auto built = programs::all().find(name);
        need(built != programs::all().end(), dir + ": there is no program named " + name);
        std::ifstream file(entry.path(), std::ios::binary);
        std::vector<uint32_t> code(size_t(fs::file_size(entry.path())) / 4);
        need(file.good() && !code.empty() && bool(file.read(reinterpret_cast<char*>(code.data()), std::streamsize(code.size() * 4))), "cannot read " + entry.path().string());
        ++found;
        if (code == *built->second) continue;   // the same as the built-in one
        replaced += (replaced.empty() ? "\"" : ",\"") + name + "\"";
        v.programs.emplace(name, std::move(code));
    }
    need(found, dir + " holds no .spv file");
    std::printf("{\"variant\":\"%s\",\"replaces\":[%s],\"same_as_built_in\":%u}\n", v.name.c_str(), replaced.c_str(), found - U(v.programs.size()));
    return v;
}

// The scores after every word of a short text, read in one go and then in windows of 1 to 6 words.
inline std::vector<float> answers(Model& m, const std::vector<U>& text) {
    std::vector<float> all;
    m.go_back(-1);
    m.score(text.data(), U(text.size()), [&](U, U rows, const float* v) { all.insert(all.end(), v, v + size_t(rows) * m.vocab); });
    m.go_back(-1);
    for (U at = 0, wide = 1; at < text.size(); wide = wide % 6 + 1) {
        const U some = (std::min)(wide, U(text.size()) - at);
        const auto& v = m.read_each(text.data() + at, some, at);
        all.insert(all.end(), v.begin(), v.end());
        at += some;
    }
    return all;
}

inline int run(Model& m, const std::vector<int64_t>& lengths, const std::vector<U>& words, const std::string& dirs, U rounds, bool profile) {
    static std::deque<Variant> loaded;   // the card's programs point into these: they stay as long as the program runs
    for (size_t a = 0, b; a < dirs.size(); a = b + 1) {
        b = (std::min)(dirs.find(',', a), dirs.size());
        if (b > a) loaded.push_back(load(dirs.substr(a, b - a)));
    }
    need(!loaded.empty(), "--variants names no folder");
    for (const int64_t n : lengths) need(n >= 1 && n + 5 <= int64_t(m.context), "a length does not fit the context with the 6 words timed after it");
    std::printf("{\"chosen_at_load_for_all\":\"%s\"}\n", m.choices().c_str());
    m.noise();
    const std::vector<U> text(words.begin(), words.begin() + std::ptrdiff_t((std::min)(size_t(40), (std::min)(words.size(), size_t(m.context)))));
    const U widths[] = {1, 2, 3, 4, 6};   // one word as in writing, then small windows as a guess is checked
    std::vector<float> first;
    std::vector<std::map<std::pair<int64_t, U>, std::vector<double>>> cards(loaded.size() + 1);   // the built-in ones are the first
    const auto once = [&](size_t which, U round) {   // round 0: a warm up, not printed
        const Variant* v = which ? &loaded[which - 1] : nullptr;
        const char* name = v ? v->name.c_str() : "built-in";
        m.stand_in(v ? &v->programs : nullptr);
        const auto now = answers(m, text);
        if (first.empty()) first = now;
        need(now.size() == first.size(), "the answers have another size");
        double gap = 0;
        U differ = 0, rows = U(now.size() / m.vocab);
        for (U r = 0; r < rows; ++r) {
            const float *x = now.data() + size_t(r) * m.vocab, *y = first.data() + size_t(r) * m.vocab;
            for (U i = 0; i < m.vocab; ++i) { const double d = std::abs(double(x[i]) - y[i]); gap = d <= gap ? gap : d; }   // a NaN stays
            differ += std::max_element(x, x + m.vocab) - x != std::max_element(y, y + m.vocab) - y;
        }
        if (round) std::printf("{\"variant\":\"%s\",\"round\":%u,\"largest_score_gap\":%.3g,\"first_choice_differs\":%u,\"of\":%u}\n", name, round, gap, differ, rows);
        m.go_back(-1);
        m.send_few(Model::quick_head);   // the quick head serves only steps that send the best few scores
        for (const int64_t n : lengths) {
            size_t next = 0;
            for (const U wide : widths) {
                U at = U(n) - 1;
                const auto window = [&] {
                    if (at + wide > m.context) at = U(n) - 1;
                    if (next + wide > words.size()) next = 0;
                    m.read_each(words.data() + next, wide, at);
                    at += wide;
                    next += wide;
                };
                for (int i = 0; i < 4; ++i) window();
                std::vector<double> card;
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < 40; ++i) {
                    const double before = m.card_ms;
                    const auto from = std::chrono::steady_clock::now();
                    window();
                    // where the card gives no times, the time the window took
                    card.push_back(m.card_ms > before ? m.card_ms - before : std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - from).count());
                }
                const double wall = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 40;
                std::nth_element(card.begin(), card.begin() + 20, card.end());
                if (!round) continue;
                cards[which][{n, wide}].push_back(card[20]);
                std::printf("{\"variant\":\"%s\",\"round\":%u,\"words\":%lld,\"window\":%u,\"ms\":%.3f,\"card_ms\":%.3f,\"waits\":%u",
                            name, round, static_cast<long long>(n), wide, wall, card[20], m.waits());
                if (profile) {
                    m.profile = true;
                    m.spent.clear();
                    for (int i = 0; i < 10; ++i) window();
                    m.profile = false;
                    const char* between = "";
                    std::printf(",\"programs_ms\":{");
                    for (const auto& [program, s] : m.spent) { std::printf("%s\"%s\":[%.3f,%u]", between, program.c_str(), s.first / 10, s.second / 10); between = ","; }
                    std::printf("}");
                }
                std::printf("}\n");
            }
        }
        m.send_few(false);
        std::fflush(stdout);
    };
    m.profile = false;
    once(0, 0);
    for (U round = 1; round <= rounds; ++round) for (size_t which = 0; which <= loaded.size(); ++which) once(which, round);
    once(0, rounds + 1);
    m.stand_in(nullptr);
    std::printf("\nCard time, ms (median of 40), round by round. Built-in runs first and last: its spread is the card's drift.\n");
    for (const auto& [at, mine] : cards[0]) {
        const auto [low, high] = std::minmax_element(mine.begin(), mine.end());
        const auto mean = [](const std::vector<double>& v) { double s = 0; for (const double x : v) s += x; return s / double(v.size()); };
        std::printf("%lld words, window %u: built-in", static_cast<long long>(at.first), at.second);
        for (const double x : mine) std::printf(" %.3f", x);
        std::printf(" (drift %.3f)", *high - *low);
        for (size_t which = 1; which <= loaded.size(); ++which) {
            std::printf(" | %s", loaded[which - 1].name.c_str());
            for (const double x : cards[which].at(at)) std::printf(" %.3f", x);
            std::printf(" (%+.3f)", mean(cards[which].at(at)) - mean(mine));
        }
        std::printf("\n");
    }
    return 0;
}
}   // namespace any::variants
