// istos-any-draft-test: draft.hpp on a real card, against plain decoding and (with test_draft.py) the numpy calculation.
//
//   istos-any-draft-test MODEL DRAFT OUT [--gpu N] [--new N] [--context N] [--ids 1,2,3] [--only-real]
//   istos-any-draft-test MODEL DRAFT OUT --time WORDS [--time WORDS ...] [--gpu N]
//
// --time does nothing but measure: what the drafter's guesses cost over a short list. WORDS is a file of 32-bit
// ids, or "all". Only the drafter goes to the card.
//
// Writes words with and without drafts, greedy and with a temperature, and fails if any word differs. Then again with the
// drafts replaced by the words known to be right, a third of them spoiled, so that windows are accepted to every depth
// (--only-real leaves that out). After each, the drafter's cells are compared with those of a fresh read of the same words. OUT.states and OUT.bin: the model's states of the ids and the drafter's guesses at each.
#include "draft.hpp"
#include "engine/protocol.hpp"

#include <chrono>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <random>

using any::U;

namespace {

double each_ms(int times, const std::function<void()>& one) {   // the middle of `times`, after a few that are not counted
    for (int i = 0; i < 5; ++i) one();
    std::vector<double> ms;
    for (int i = 0; i < times; ++i) {
        const auto t = std::chrono::steady_clock::now();
        one();
        ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count());
    }
    std::nth_element(ms.begin(), ms.begin() + times / 2, ms.end());
    return ms[size_t(times / 2)];
}

void time_lists(const std::string& model, const std::string& file, const std::vector<std::string>& lists, int gpu) {
    const any::File weights(model), drafts(file);
    Device dev(gpu);
    for (const auto& name : lists) {
        std::vector<U> list;
        if (name == "all") { list.resize(size_t(weights.get("token_embd.weight").rows())); std::iota(list.begin(), list.end(), 0u); }
        else {
            std::ifstream in(name, std::ios::binary);
            for (uint32_t id; in.read(reinterpret_cast<char*>(&id), 4);) list.push_back(id);
            any::need(!list.empty(), "no words in " + name);
        }
        any::Drafter f(dev, drafts, weights, 32768, list);
        const size_t wide = size_t(weights.number(weights.word("general.architecture") + ".embedding_length", 0) *
                                   weights.number(weights.word("general.architecture") + ".hyper_connection.count", 0));
        const std::vector<float> state(wide * 8, 0.25f);
        const std::vector<U> next(8, 100);
        for (const U pos : {600u, 8000u}) {
            std::printf("%zu words, %u cells: guesses 1 to 5:", f.words.size(), pos);
            for (U most = 1; most <= 5; ++most) std::printf(" %.2f", each_ms(40, [&] { f.guess(state.data(), 100, pos, most, 0); }));
            std::printf(" ms; cells of 1 and 5 kept words: %.2f and %.2f ms\n", each_ms(40, [&] { f.follow(state.data(), next.data(), 1, pos); }),
                        each_ms(40, [&] { f.follow(state.data(), next.data(), 5, pos); }));
            std::fflush(stdout);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        any::need(argc >= 4, "MODEL DRAFT OUT are needed");
        const std::string model = argv[1], file = argv[2], out = argv[3];
        int gpu = 0;
        U fresh = 48, context = 2048;
        bool spoil = true;
        std::string tables;
        std::vector<std::string> timed;
        std::vector<U> ids{256, 257, 40, 41, 42, 258, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52};
        for (int i = 4; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--only-real") { spoil = false; continue; }
            any::need(i + 1 < argc, a + " needs a value");
            const std::string v = argv[++i];
            if (a == "--gpu") gpu = std::stoi(v);
            else if (a == "--new") fresh = U(std::stoul(v));
            else if (a == "--context") context = U(std::stoul(v));
            else if (a == "--kept-most") any::Keeping::most = std::stoul(v);     // few: kept stretches are dropped and made anew
            else if (a == "--tables") tables = v;
            else if (a == "--time") timed.push_back(v);
            else if (a == "--ids") {
                std::vector<int64_t> found;
                std::string why;
                any::need(qe::protocol::parse_id_list(v, found, why), why);
                ids.assign(found.begin(), found.end());
            } else any::need(false, "unknown option " + a);
        }
        if (!timed.empty()) { time_lists(model, file, timed, gpu); return 0; }
        any::Model m(model, gpu, context, size_t(1024) << 20, false, false, tables);
        const any::File weights(model), drafts(file);
        any::Drafter f(m.card(), drafts, weights, m.context);
        f.with_scores = true;
        f.wide_words = m.wide_words();
        f.wide_heads = m.wide_heads();
        any::Window back(m, any::Drafter::most_rows);
        std::fprintf(stderr, "%s on %s; the drafter takes %zu MiB, %zu words in its list\n", m.arch.c_str(), m.device.c_str(), f.on_card() >> 20, f.words.size());

        // The prompt: the model's way for the model, its states and the drafter's cells.
        std::vector<float> states;
        const size_t wide = size_t(m.width) * m.streams;
        U row = 0;
        const auto read_prompt = [&] {     // the model's scores after the prompt, and the drafter's cells of all but the last word
            m.go_back(-1);
            return any::read_followed(m, f, ids, 0, ids.size(), row);
        };
        const U n = U(ids.size());

        {   // The guesses at every position of the prompt, for the comparison with numpy.
            m.go_back(-1);
            m.read(ids.data(), U(ids.size()), 0);
            states.resize(size_t(ids.size()) * wide);
            any::need(ids.size() <= m.chunk, "the ids of this check must be read in one piece");
            m.card().read(m.states(), states.data(), states.size() * 4);
            std::FILE* s = std::fopen((out + ".states").c_str(), "wb");
            std::FILE* g = std::fopen((out + ".bin").c_str(), "wb");
            any::need(s && g, "cannot write " + out);
            const U head[3] = {1, n, U(wide)};
            std::fwrite(head, 4, 3, s);
            std::fwrite(states.data(), 4, states.size(), s);
            for (U i = 0; i + 1 < n; ++i) {
                const auto found = f.guess(states.data() + i * wide, ids[i + 1], i, 3, 0);
                for (U k = 0; k < 3; ++k) { const U w = k < found.size() ? found[k].word : ~0u; std::fwrite(&w, 4, 1, g); }
                for (U k = 0; k < 3; ++k) { const float p = k < found.size() ? found[k].p : 0; std::fwrite(&p, 4, 1, g); }
                std::fwrite(f.scores.data(), 4, f.scores.size(), g);
            }
            std::fclose(s);
            std::fclose(g);
        }

        bool good = true;
        for (const bool sampled : {false, true}) {
            const auto picker = [&](std::mt19937_64& dice) {
                return [&dice, &m, sampled](U row, const std::vector<U>&) {
                    const std::vector<float> v(m.scores(row), m.scores(row) + m.vocab);
                    if (!sampled) return U(std::max_element(v.begin(), v.end()) - v.begin());
                    const float best = *std::max_element(v.begin(), v.end());
                    std::vector<double> p(v.size());
                    for (size_t i = 0; i < v.size(); ++i) p[i] = std::exp(double(v[i] - best) / 1.3);
                    std::discrete_distribution<U> one(p.begin(), p.end());
                    return one(dice);
                };
            };
            // Without drafts: one word at a time.
            std::vector<U> plain;
            {
                std::mt19937_64 dice(7);
                auto pick = picker(dice);
                read_prompt();
                std::vector<U> past = ids;
                while (plain.size() < fresh) {
                    const U id = pick(0, past);
                    plain.push_back(id);
                    if (plain.size() == fresh) break;
                    m.read(&id, 1, U(past.size()));
                    past.push_back(id);
                }
            }
            // 0: the drafter. 1: known words with mistakes. 2: guesses copied from the text, a match of one word, so that the
            // drafter's chain is skipped in most passes and its cells are all it makes.
            for (const int way : {0, 1, 2}) {
                const bool known = way == 1;
                if (known && !spoil) continue;
                std::mt19937_64 dice(7), wrong(8);
                read_prompt();
                std::vector<U> past = ids, words;
                any::Drafting how;
                how.sure = 0;
                how.most = 5;
                if (way == 2) how.copy = 7, how.match = 1;
                if (known) how.change = [&](std::vector<U>& window, size_t at) {
                    // window[0] is word `at`; the drafts are what plain decoding wrote after it, some of them spoiled.
                    window.resize(1);
                    for (size_t j = at + 1 - n; j < plain.size() && window.size() < 6; ++j)
                        window.push_back(wrong() % 3 ? plain[j] : (plain[j] + 1) % m.vocab);
                };
                const auto done = any::write(back, f, past, row, fresh, how, picker(dice), [&](U id) { words.push_back(id); return true; });
                const bool same = words == plain;
                good = good && same;
                std::printf("%s, %s: %zu words in %zu passes, %zu drafts, %zu kept, words %s\n", sampled ? "sampled" : "greedy",
                            known ? "known words with mistakes" : way ? "copied guesses" : "the drafter", done.words, done.passes, done.offered, done.kept, same ? "the same" : "DIFFERENT");
                // The cells the walk left must be those of the words it wrote: a guess that attends them, against the same after
                // the words are read afresh, one at a time. A cell made of the wrong state or word shows here, never in the words.
                // A card does not add up a long read the way it adds up single words, so reading all at once is measured too.
                const std::vector<float> probe(wide, 0.25f);
                const U at = U(past.size());
                std::vector<U> all = past;
                all.push_back(words.back());
                const auto guessed = [&] { f.guess(probe.data(), 0, at, 1, 0); return f.scores; };
                const auto fresh_cells = [&](U by) {
                    m.go_back(-1);
                    for (U i = 0; i < at; i += by) {
                        const U some = (std::min)(by, at - i);
                        any::need(some <= m.chunk, "the check's words must be read in one piece");
                        m.read(past.data() + i, some, i);
                        f.follow(m.states(), 0, all.data() + i + 1, some, i);
                    }
                    return guessed();
                };
                const auto walked = guessed(), single = fresh_cells(1), whole = fresh_cells(at);
                const auto apart = [&](const std::vector<float>& v) {
                    float most = 0, largest = 0;
                    for (size_t i = 0; i < v.size(); ++i) {
                        most = (std::max)(most, std::abs(v[i] - single[i]));
                        largest = (std::max)(largest, std::abs(single[i]));
                    }
                    return most / largest;
                };
                const float left = apart(walked), floor = apart(whole);
                std::printf("  the drafter's cells after it, against a fresh read word by word: scores apart by %.1e of the largest "
                            "(a fresh read all at once: %.1e)\n", left, floor);
                good = good && left <= (std::max)(1e-3f, 2 * floor);
                if (!same) {
                    size_t at = 0;
                    while (at < words.size() && at < plain.size() && words[at] == plain[at]) ++at;
                    std::printf("  first difference at word %zu\n", at);
                }
            }
        }
        return good ? 0 : 1;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 2;
    }
}
