// istos-any: run a GGUF model of a supported family on any Vulkan GPU, without llama.cpp or CUDA.
//
//   istos-any --model FILE --serve                     speak the engine protocol that Istos serve uses
//   istos-any --model FILE --check 1,2,3 --steps 8     read ids, print the best next tokens, then write greedily
//   istos-any --model FILE --score FILE                a line of ids per text: how likely each token was
//   istos-any --model FILE --count-experts FILE --to OUT  a line of ids per text: how often each expert of each layer is chosen
//   istos-any --model FILE --watch REQUEST --to PREFIX what every layer and expert does to a text, see hooks/watch.hpp
//   istos-any --model FILE --cut NEW --layers N [--unpack f16|f32]   the first layers as a file of their own
//   istos-any --speed                                  time every matrix program on this card
//   istos-any --families                               the model families it can run
//   istos-any --cpu-test                               check the processor's kernels against their plain reference, without a card or a model
//   istos-any --self-test                              check every program on this card, without a model
//   options: --max-context N  --gpu N  --keep-mib N  --park-mib N (--serve: system memory for texts that others took the place of; 0 = none; not given: a quarter of what is free, 3072 at most)  --stop IDS  --profile (time by program)  --slow (only programs that every card has)  --few 0|1 (tests: how a few words are multiplied)
//            --experts-by OUT.experts (when the model does not fit, keep the experts chosen most often on the card)
//            --experts-kib N (tests: at most so much of experts on the card)
//            --whole-inputs (windows of a few words read their inputs in full precision: slower)
//            --no-int-inputs (large 4 to 6-bit matrices of a few words read half-precision inputs, not 8-bit ones: slower, other words)
//            --whole-head (the output head is multiplied whole, not guessed from a 2-bit copy first: slower, the same words)
//            --quick-head-check (tests: with --score and --by, both heads, compared)
//            --baseline (the preset that changes no words: whole inputs, and nothing timed at load, so that two loads give the same bits)
//            --stand-in DIR (tests: the programs in DIR, made by tools/any/variant.py, stand in for the built-in ones in this run)
//            --all-scores (with --time: every score leaves the card, not only the best)
//            --cpu (no card: the processor computes; ISTOS_CPU_THREADS=N sets its threads, one a core otherwise)
//            --all-cells (a read of many words scores every cell of the context and drops those not chosen, as before: slower on long texts)
//            --window-together (tests, not measured yet: the words of a window attend in one launch of each program, not a launch each)
//            --no-kept (tests: a step's commands are all written anew, none taken from the stretches kept of earlier steps)
//            --kept-most N (tests: so many kept stretches before all are dropped, 4096)
//            --kv8 (store the context in 8 bits: half the memory)  --chunk N (words read in one go, up to 2048)
//            --tables FILE (a second file whose tensors count as the model's: Qwen4's word table)
//            --pictures FILE (with --watch: the encoder's rows for the pictures of every watched text, see PICTURES.md)
//            --draft FILE (Qwen4's drafter: --serve writes with drafts, --check writes both ways and times them; the same words)
//            --drafts N (most drafts in a window, 3)  --sure P (a draft joins while the product of the probabilities is at least P;
//            else learnt while writing, from 0.5 up)
//            --draft-away 1|0 (the drafter's experts and word table in system memory, or on the card; else on the card if all of the
//            model is there and room is left)
//            --copy N (where the last words stood before, what followed them is guessed, at most N words, in the drafter's place; 7; 0: none)
//            --match K (how many words must have stood before, 8)
//   istos-any --model FILE --score FILE --by N [--held 1]     read N words at a time; with --held each time with wrong words behind a
//                                                             part that holds, and take those back. --held 1 also with --time
//   istos-any --model FILE --time N,N,N                time a written word when the context holds N words, filled with noise;
//                                                      the words written are those of --ids FILE, else random ones
//   istos-any --model FILE --time N,N --variants DIR,DIR [--rounds 2] [--profile]   compiled programs (tools/any/variant.py)
//                                                      against the built-in ones, with one load: the same words, speed and scores
#include "engine/protocol.hpp"
#include "engine/ws_trim.hpp"
#include "hooks/image_rows.hpp"
#include "best.hpp"
#include "cut.hpp"
#include "variants.hpp"
#include "draft.hpp"
#include "parked.hpp"
#include "devices.hpp"
#include "selftest.hpp"
#include "hooks/watch.hpp"

#include <atomic>
#include <condition_variable>
#include <deque>
#include <fstream>
#include <future>
#include <iostream>
#include <mutex>
#include <numeric>
#include <random>
#include <thread>

using any::U;
using Clock = std::chrono::steady_clock;
static double ms(Clock::time_point from) { return std::chrono::duration<double, std::milli>(Clock::now() - from).count(); }

namespace {
struct Lines {   // Standard input, read ahead so that STOP is seen while a reply is being written.
    std::mutex lock;
    std::condition_variable ready;
    std::deque<std::string> held;
    bool ended = false;
    void pump() {
        std::string line;
        while (std::getline(std::cin, line)) {
            { std::lock_guard<std::mutex> hold(lock); held.push_back(line); }
            ready.notify_one();
        }
        { std::lock_guard<std::mutex> hold(lock); ended = true; }
        ready.notify_one();
    }
    bool next(std::string& line) {
        std::unique_lock<std::mutex> hold(lock);
        ready.wait(hold, [&] { return ended || !held.empty(); });
        if (held.empty()) return false;
        line = std::move(held.front());
        held.pop_front();
        return true;
    }
    bool quiet(std::chrono::seconds spell) {   // nothing has come, and the input has not ended
        std::unique_lock<std::mutex> hold(lock);
        return !ready.wait_for(hold, spell, [&] { return ended || !held.empty(); });
    }
    bool stopped() {   // STOP belongs to the running request, so it is taken out of line.
        std::lock_guard<std::mutex> hold(lock);
        if (ended && held.empty()) return true;
        for (auto i = held.begin(); i != held.end(); ++i)
            if (i->rfind("STOP", 0) == 0) { held.erase(i); return true; }
        return false;
    }
};

// One of a few scores, highest first, as the request wants it drawn.
template <class Score>
size_t draw(size_t keep, Score score, const qe::protocol::GenRequest& g, std::mt19937_64& dice) {
    if (!g.sampled()) return 0;
    std::vector<double> p(keep);
    for (size_t i = 0; i < keep; ++i) p[i] = std::exp(double(score(i) - score(0)) / g.temperature);
    const double all = std::accumulate(p.begin(), p.end(), 0.0);
    double sum = 0;
    size_t n = 0;
    while (n < keep && (n == 0 || (sum / all < g.top_p && p[n] >= g.min_p))) sum += p[n++];
    double at = std::uniform_real_distribution<double>(0, sum)(dice);
    for (size_t i = 0; i < n; ++i) if ((at -= p[i]) <= 0) return i;
    return n - 1;
}

// Chooses the words of one reply: from the best few scores that the card sent where those settle it, else from all of them.
struct Chooser {
    const qe::protocol::GenRequest& g;
    const std::vector<float>& bias;     // A ban is minus infinity.
    std::mt19937_64 dice;
    size_t keep;                        // how many of the best a word is drawn from
    bool broken = false;                // a score was no number: nothing of this state is to be used again

    Chooser(any::Model& m, const qe::protocol::GenRequest& request, const std::vector<float>& changes, uint64_t seed)
        : g(request), bias(changes), dice(seed), keep(!g.sampled() ? 1 : g.top_k > 0 ? size_t(g.top_k) : 4096) {
        // The few settle a word only if nothing below them can be raised above them.
        m.send_few(keep <= any::Nearest::most && g.penalty_repeat >= 1 && g.penalty_freq >= 0 && g.penalty_present >= 0 &&
                   std::all_of(bias.begin(), bias.end(), [](float b) { return b <= 0; }));
    }
    U operator()(any::Model& m, U row, const std::vector<U>& past) {
        std::map<U, int> seen;
        if (g.penalty_repeat != 1 || g.penalty_freq != 0 || g.penalty_present != 0) {
            const size_t back = g.penalty_last_n < 0 ? past.size() : (std::min)(past.size(), size_t(g.penalty_last_n));
            for (size_t i = past.size() - back; i < past.size(); ++i) ++seen[past[i]];
        }
        const auto punished = [&](float v, int n) { return (v > 0 ? v / g.penalty_repeat : v * g.penalty_repeat) - (float(n) * g.penalty_freq + g.penalty_present); };
        auto& few = m.nearest(row);
        if (few.complete) {
            if (!seen.empty() || !bias.empty()) for (auto& one : few.some) {
                if (const auto s = seen.find(one.id); s != seen.end()) one.score = punished(one.score, s->second);
                if (one.id < bias.size()) one.score += bias[one.id];
            }
            if (few.settles(keep)) return few.some[draw(keep, [&](size_t i) { return few.some[i].score; }, g, dice)].id;
        }
        const float* all = m.scores(row);
        std::vector<float> v(all, all + m.vocab);
        if (!any::all_numbers(v)) { broken = true; return 0; }
        for (const auto& [id, n] : seen) v[id] = punished(v[id], n);
        for (size_t i = 0; i < bias.size(); ++i) v[i] += bias[i];
        const std::vector<U> order = any::best_of(v, keep);
        return order[draw(order.size(), [&](size_t i) { return v[order[i]]; }, g, dice)];
    }
};

// The drafter and what the walk needs with it, when --draft is given.
struct Drafted {
    any::File weights, drafts;     // the drafter reads from them for as long as it lives
    any::Drafter drafter;
    any::Window window;
    any::Drafting how;
    // away: 1 keeps the drafter's bulk in system memory, 0 on the card, -1 on the card if the model left room for it.
    Drafted(any::Model& m, const std::string& model, const std::string& draft, U most, float sure, int away)
        : weights(model), drafts(draft),
          drafter(m.card(), drafts, weights, m.context, {}, away < 0 ? m.off_card || m.spare() < any::Drafter::bulk(drafts, weights) : away != 0), window(m, (std::min)(most, U(7)) + 1) {
        how.most = most;
        how.sure = sure;
        drafter.wide_words = m.wide_words();
        drafter.wide_heads = m.wide_heads();
    }
};

// --check with --draft: the same greedy words written without and with drafts, both timed. Each is written once before, shortly,
// so that neither pays for building programs.
void check_drafts(any::Model& m, Drafted& d, const std::vector<U>& ids, int steps) {
    using Best = std::array<std::pair<U, float>, 8>;     // the best words and their scores, when a word was chosen
    std::vector<Best> plainly, drafting;
    const auto best_of = [&](U row) {
        Best found;
        found.fill({0, -1e30f});
        const auto& few = m.nearest(row);
        if (few.complete && few.some.size() >= found.size()) {
            for (size_t k = 0; k < found.size(); ++k) found[k] = {few.some[k].id, few.some[k].score};
            return found;
        }
        const float* v = m.scores(row);
        for (size_t k = 0; k < m.vocab; ++k) if (v[k] > found.back().second) {
            size_t at = found.size() - 1;
            for (; at && v[k] > found[at - 1].second; --at) found[at] = found[at - 1];
            found[at] = {U(k), v[k]};
        }
        return found;
    };
    const qe::protocol::GenRequest request;     // the best word each time
    const std::vector<float> bias;
    Chooser chooser(m, request, bias, 0);
    const auto greedy = [&](U row, const std::vector<U>& past) { return chooser(m, row, past); };
    const auto plain = [&](int most, std::vector<U>& words) {
        m.go_back(-1);
        std::vector<U> past = ids;
        m.read(past.data(), U(past.size()), 0);
        const auto t = Clock::now();
        for (int i = 0; i < most; ++i) {
            plainly.push_back(best_of(0));
            const U id = greedy(0, past);
            words.push_back(id);
            if (i + 1 == most) break;
            m.read(&id, 1, U(past.size()));
            past.push_back(id);
        }
        return ms(t);
    };
    any::Written done;
    const auto drafted = [&](int most, std::vector<U>& words) {
        m.go_back(-1);
        std::vector<U> past = ids;
        U row = 0;
        any::read_followed(m, d.drafter, past, 0, past.size(), row);
        const auto t = Clock::now();
        const auto pick = [&](U at, const std::vector<U>& p) {
            drafting.push_back(best_of(at));
            return greedy(at, p);
        };
        done = any::write(d.window, d.drafter, past, row, size_t(most), d.how, pick, [&](U id) { words.push_back(id); return true; });
        return ms(t);
    };
    std::vector<U> warm, one, other;
    plain((std::min)(steps, 8), warm);
    plainly.clear();
    const double without = plain(steps, one);
    std::vector<U> again;
    const auto kept_plainly = plainly;     // plain writing against itself: the same words, or the comparison says nothing
    plain(steps, again);
    size_t same_plain = 0;
    while (same_plain < one.size() && one[same_plain] == again[same_plain]) ++same_plain;
    plainly = kept_plainly;
    drafted((std::min)(steps, 8), warm);
    drafting.clear();
    const double with = drafted(steps, other);
    size_t same = 0;
    while (same < one.size() && same < other.size() && one[same] == other[same]) ++same;
    std::printf("{\"words\":%zu,\"plain_ms\":%.1f,\"draft_ms\":%.1f,\"same\":%zu,\"passes\":%zu,\"offered\":%zu,\"kept\":%zu,"
                "\"drafter_ms\":%.1f,\"read_ms\":%.1f,\"back_ms\":%.1f",
                one.size(), without, with, same, done.passes, done.offered, done.kept, done.drafter_ms, done.read_ms, done.back_ms);
    if (same < one.size() && same < drafting.size()) {   // behind: how far the drafted run's word was in the plain run's scores (-1: not in its 8 best)
        float behind = -1;
        for (const auto& [id, score] : plainly[same]) if (id == other[same]) behind = plainly[same][0].second - score;
        std::printf(",\"lead_plain\":%.4f,\"behind_in_plain\":%.4f,\"lead_drafted\":%.4f", double(plainly[same][0].second - plainly[same][1].second),
                    double(behind), double(drafting[same][0].second - drafting[same][1].second));
        for (const auto& [name, best] : {std::pair{"plain_two", &plainly[same]}, std::pair{"drafted_two", &drafting[same]}})
            std::printf(",\"%s\":[%u,%.4f,%u,%.4f]", name, (*best)[0].first, double((*best)[0].second), (*best)[1].first, double((*best)[1].second));
    }
    const auto list = [](const char* name, const auto& of, const char* form) {
        std::printf(",\"%s\":[", name);
        for (size_t i = 0; i < of.size(); ++i) std::printf(i ? "," : ""), std::printf(form, of[i]);
        std::printf("]");
    };
    list("windows", done.windows, "%zu");
    list("window_ms", done.window_ms, "%.1f");
    std::printf(",\"copies\":%zu,\"copy_offered\":%zu,\"copy_kept\":%zu", done.copies, done.copy_offered, done.copy_kept);
    list("tried", done.tried, "%zu");
    list("right", done.right, "%zu");
    std::printf(",\"same_plain\":%zu", same_plain);
    std::printf(",\"wrote\":[");
    for (size_t i = 0; i < one.size(); ++i) std::printf("%s%u", i ? "," : "", one[i]);
    std::printf("]}\n");
    m.send_few(false);
}

// --paths: whether the ways of reading agree. N greedy words are written one at a time; then the same words are read again: one at
// a time, all in one read, in windows of 2, 3, 4 and 6 with read_each(), and in windows of 4 with only 2 words kept (keep_words). For each way: the largest difference of any score from the first time, how often another word would have been
// chosen, the first such word, how far ahead the chosen word was there, and how much its log probability moved.
void paths(any::Model& m, const std::vector<U>& ids, int steps) {
    const auto best = [](const float* v, size_t n) { return U(std::max_element(v, v + n) - v); };
    std::vector<U> words = ids;
    std::vector<std::vector<float>> first;
    m.go_back(-1);
    const auto* v = &m.read(words.data(), U(words.size()), 0);
    for (int i = 0; i < steps; ++i) {
        first.push_back(*v);
        words.push_back(best(v->data(), v->size()));
        if (i + 1 < steps) v = &m.read(&words.back(), 1, U(words.size() - 1));
    }
    const bool cuttable = m.set_cuttable(6);
    const auto again = [&](const char* name, U window, U kept) {
        m.go_back(-1);
        m.read(ids.data(), U(ids.size()), 0);
        size_t differ = 0, where = 0, worst_at = 0, off_at = 0;
        float worst = 0, lead = 0, was = 0, became = 0, top = 0, best_moved = 0;
        U word = 0;
        size_t rank = 0;
        double spent = 0;
        size_t reads = 0;
        double moved = 0, most_moved = 0;    // of the chosen word's log probability: how much it counts
        size_t seen = 0;
        const auto chance = [](const float* v, size_t n, U k) {
            const float top = *std::max_element(v, v + n);
            double sum = 0;
            for (size_t j = 0; j < n; ++j) sum += std::exp(double(v[j] - top));
            return double(v[k] - top) - std::log(sum);
        };
        const auto see = [&](size_t i, const float* got) {
            const auto& want = first[i];
            const U chosen = best(want.data(), want.size());
            const double d = std::abs(chance(want.data(), want.size(), chosen) - chance(got, want.size(), chosen));
            moved += d; most_moved = (std::max)(most_moved, d); ++seen;
            float here = 0;
            size_t which = 0;
            for (size_t k = 0; k < want.size(); ++k) if (std::abs(want[k] - got[k]) > here) here = std::abs(want[k] - got[k]), which = k;
            if (here > worst) {
                worst = here; worst_at = i; word = U(which); was = want[which]; became = got[which]; top = want[chosen]; rank = 1;
                for (size_t k = 0; k < want.size(); ++k) rank += want[k] > want[which];
            }
            best_moved = (std::max)(best_moved, std::abs(want[chosen] - got[chosen]));
            if (here > 0.1f && !off_at) off_at = i + 1;
            const U a = best(want.data(), want.size()), b = best(got, want.size());
            if (a == b) return;
            if (!differ++) { where = i; lead = want[a] - want[b]; }
        };
        if (window > 16) {     // the whole text in one read, as --score reads it
            m.go_back(-1);
            const size_t from = ids.size() - 1;
            m.score(words.data(), U(from + size_t(steps) - 1), [&](U at, U rows, const float* got) {
                for (U t = 0; t < rows; ++t) if (at + t >= from) see(at + t - from, got + size_t(t) * first[0].size());
            });
        }
        for (size_t at = ids.size(), end = ids.size() + size_t(steps) - 1; window <= 16 && at < end;) {
            if (!window) { see(at - ids.size() + 1, m.read(&words[at], 1, U(at)).data()); ++at; continue; }
            const U T = U((std::min)(size_t(window), end - at)), K = (std::min)(kept, T);
            const auto t = Clock::now();
            const auto& all = m.read_each(&words[at], T, U(at));
            spent += ms(t);
            ++reads;
            for (U t = 0; t < K; ++t) see(at - ids.size() + t + 1, all.data() + size_t(t) * (all.size() / T));
            if (K < T) m.keep_words(K - 1);
            at += K;
        }
        std::printf("{\"way\":\"%s\",\"worst_score\":%.3g,\"other_choice\":%zu,\"first\":%zu,\"lead_there\":%.3g,\"read_ms\":%.2f,\"worst_at\":%zu,\"over_0.1_from\":%zu,\"prompt\":%zu,\"logp_moved\":%.3g,\"logp_moved_most\":%.3g,"
                    "\"best_score_moved_most\":%.3g,\"worst_word\":%u,\"its_rank\":%zu,\"its_score\":%.3f,\"became\":%.3f,\"best_score_there\":%.3f}\n", name,
                    worst, differ, where, lead, reads ? spent / double(reads) : 0.0, worst_at, off_at, ids.size(), seen ? moved / double(seen) : 0.0, most_moved,
                    best_moved, word, rank, was, became, top);
    };
    again("one at a time", 0, 0);
    again("the whole text at once", 1000000, 0);
    again("windows of 2", 2, 2);
    again("windows of 3", 3, 3);
    again("windows of 4", 4, 4);
    again("windows of 6", 6, 6);
    if (cuttable) again("windows of 4, 2 kept", 4, 2);
}

int check(any::Model& m, const std::string& text, int steps) {
    std::vector<int64_t> ids;
    std::string why;
    any::need(qe::protocol::parse_id_list(text, ids, why), why);
    std::vector<U> past(ids.begin(), ids.end());
    const auto account = [&](const char* what) {
        double all = 0;
        for (const auto& [name, s] : m.spent) all += s.first;
        for (const auto& [name, s] : m.spent) if (s.first > all / 200) std::fprintf(stderr, "  %s %-16s %9.1f ms %5.1f%%  %u times\n", what, name.c_str(), s.first, 100 * s.first / all, s.second);
        m.spent.clear();
    };
    auto t = Clock::now();
    const auto* v = &m.read(past.data(), U(past.size()), 0);
    const double read = ms(t);
    account("read ");
    double sum = 0;
    const float best = *std::max_element(v->begin(), v->end());
    for (float x : *v) sum += std::exp(double(x - best));
    std::vector<U> order(v->size());
    std::iota(order.begin(), order.end(), 0u);
    std::partial_sort(order.begin(), order.begin() + 10, order.end(), [&](U a, U b) { return (*v)[a] > (*v)[b]; });
    std::printf("{\"device\":\"%s\",\"read_ms\":%.1f,\"top\":[", m.device.c_str(), read);
    for (int i = 0; i < 10; ++i) std::printf("%s[%u,%.4f]", i ? "," : "", order[size_t(i)], double((*v)[order[size_t(i)]] - best) - std::log(sum));
    std::printf("],\"wrote\":[");
    std::vector<float> ahead;     // of the second best word, for every word written
    t = Clock::now();
    for (int i = 0; i < steps; ++i) {
        const U id = U(std::max_element(v->begin(), v->end()) - v->begin());
        float second = -1e30f;
        for (size_t k = 0; k < v->size(); ++k) if (k != id) second = (std::max)(second, (*v)[k]);
        ahead.push_back((*v)[id] - second);
        std::printf("%s%u", i ? "," : "", id);
        past.push_back(id);
        if (i + 1 < steps) v = &m.read(&past.back(), 1, U(past.size() - 1));
    }
    const double wrote = ms(t);
    std::printf("],\"lead\":[");
    for (size_t i = 0; i < ahead.size(); ++i) std::printf("%s%.4f", i ? "," : "", double(ahead[i]));
    std::printf("],\"write_ms\":%.1f,\"card_mib\":%zu,\"host_mib\":%zu}\n", wrote, m.on_card >> 20, m.off_card >> 20);
    account("write");
    return 0;
}

// One word at a time at given lengths, the context filled with noise: how long a word takes, and on which programs.
// The words timed are those of a file of ids, or random ones: a word table is read at rows that the last words choose,
// and one word repeated finds them all in memory.
// The words a timing writes: those of a file of ids, or random ones (the same every time when seeded).
std::vector<U> timed_words(const any::Model& m, const std::string& path, U seed) {
    std::vector<U> words;
    if (path.empty()) {
        std::mt19937 dice(seed);
        words.resize(1 << 16);
        for (auto& w : words) w = U(dice() % m.vocab);
    } else {
        std::ifstream file(path);
        any::need(file.good(), "cannot read " + path);
        for (std::string all((std::istreambuf_iterator<char>(file)), {}); !all.empty();) {
            const size_t a = all.find_first_of("0123456789"), b = all.find_first_not_of("0123456789", a);
            if (a == std::string::npos) break;
            words.push_back(U(std::stoul(all.substr(a, b - a))));
            all.erase(0, b);
        }
        any::need(words.size() >= any::Model::window, path + " holds too few ids");
    }
    return words;
}

int timing(any::Model& m, const std::string& text, const std::string& path) {
    const std::vector<U> words = timed_words(m, path, std::random_device{}());
    size_t next = 0;
    std::vector<int64_t> lengths;
    std::string why;
    any::need(qe::protocol::parse_id_list(text, lengths, why), why);
    m.noise();
    const U id = 1;
    for (const int64_t n : lengths) {
        any::need(n >= 1 && n + 5 <= int64_t(m.context), "a length does not fit the context with the 6 words timed after it");
        for (const U wide : {1u, 2u, 3u, 4u, 6u}) {   // one word as in writing, then small windows as a guess is checked
            U at = U(n) - 1;
            const auto window = [&] {
                if (at + wide > m.context) at = U(n) - 1;
                if (next + wide > words.size()) next = 0;
                m.read_each(words.data() + next, wide, at);
                at += wide;
                next += wide;
            };
            for (int i = 0; i < 4; ++i) window();
            m.record_ms = m.card_ms = 0;
            auto t = Clock::now();
            for (int i = 0; i < 40; ++i) window();
            const double whole = ms(t) / 40, record = m.record_ms / 40, card = m.card_ms / 40;
            const U waits = m.waits();
            m.profile = true;
            m.spent.clear();
            for (int i = 0; i < 10; ++i) window();
            m.profile = false;
            std::printf("{\"words\":%lld,\"window\":%u,\"ms\":%.3f,\"card_ms\":%.3f,\"record_ms\":%.3f,\"waits\":%u,\"programs_ms\":{", static_cast<long long>(n), wide, whole, card, record, waits);
            const char* between = "";
            for (const auto& [name, s] : m.spent) { std::printf("%s\"%s\":[%.3f,%u]", between, name.c_str(), s.first / 10, s.second / 10); between = ","; }
            std::printf("}}\n");
        }
        std::fflush(stdout);
    }
    return 0;
}

// Every token of a text given the ones before it.
// by: read so many ids at a time as in writing, and score every word that way. 0: read in groups as large as fit.
// How often each expert of each layer is chosen, text by text: OUT.bin holds u32 [texts][layers][experts], OUT.json the sizes.
int count_experts(any::Model& m, const std::string& path, const std::string& to) {
    any::need(m.all_experts() != 0, "this model has no experts");
    std::ifstream file(path);
    any::need(file.good(), "cannot read " + path);
    std::ofstream out(to + ".bin", std::ios::binary);
    std::string line, why;
    std::vector<uint32_t> counts;
    std::vector<uint64_t> total;
    std::vector<size_t> words;
    m.tally = &counts;
    while (std::getline(file, line)) {
        std::vector<int64_t> ids;
        if (line.empty() || !qe::protocol::parse_id_list(line, ids, why)) continue;
        const std::vector<U> text(ids.begin(), ids.end());
        m.go_back(-1);
        counts.assign(size_t(m.layers) * m.all_experts(), 0);
        m.read(text.data(), U(text.size()), 0);
        out.write(reinterpret_cast<const char*>(counts.data()), std::streamsize(counts.size() * 4));
        total.resize(counts.size());
        for (size_t i = 0; i < counts.size(); ++i) total[i] += counts[i];
        words.push_back(text.size());
    }
    m.tally = nullptr;
    // The texts' counts summed, as --experts-by reads them.
    std::ofstream sum(to + ".experts");
    sum << "istos-experts 1 " << m.routers() << " " << m.layers << " " << m.all_experts() << "\n";
    for (size_t i = 0; i < total.size(); ++i) sum << total[i] << ((i + 1) % m.all_experts() ? " " : "\n");
    any::need(sum.good(), "cannot write " + to);
    std::ofstream info(to + ".json");
    info << "{\"layers\":" << m.layers << ",\"experts\":" << m.all_experts() << ",\"used\":" << m.used_experts() << ",\"words\":[";
    for (size_t i = 0; i < words.size(); ++i) info << (i ? "," : "") << words[i];
    info << "]}\n";
    any::need(out.good() && info.good(), "cannot write " + to);
    std::printf("{\"texts\":%zu}\n", words.size());
    return 0;
}

// held: only the first 1, 2, ... words of a window are right, in turn, as with guesses; the others are taken back. Same scores.
int score(any::Model& m, const std::string& path, U by, bool held) {
    any::need(by <= any::Model::window, "--by is at most " + std::to_string(any::Model::window));
    if (held) any::need(by > 1 && m.set_cuttable(by), "--held needs --by of 2 or more and a model whose words can be taken back");
    std::fflush(stderr);
    if (any::Model::quick_check && by) m.send_few(true);   // only then does a step take the quick head; the scores below are the whole head's
    std::ifstream file(path);
    any::need(file.good(), "cannot read " + path);
    std::string line, why;
    for (int seq = 0; std::getline(file, line);) {
        std::vector<int64_t> ids;
        if (line.empty()) continue;
        // A line that is no list of tokens was passed over in silence, and the texts after it were numbered one too low. A token is
        // looked up in the scores of the word before it, so it is held to the vocabulary before that and not only when it is read.
        any::need(qe::protocol::parse_id_list(line, ids, why), "a line of " + path + " is not a list of tokens: " + why);
        for (const int64_t id : ids) any::need(id >= 0 && id < int64_t(m.vocab), "token outside the vocabulary in " + path);
        const std::vector<U> text(ids.begin(), ids.end());
        std::printf("SEQ %d %zu\n", seq++, text.size());
        m.go_back(-1);
        const auto each = [&](U first, U rows, const float* v) {
            for (U r = 0; r < rows && first + r + 1 < text.size(); ++r, v += m.vocab) {
                const float best = *std::max_element(v, v + m.vocab), mine = v[text[first + r + 1]];
                double sum = 0;
                U rank = 1;
                for (U i = 0; i < m.vocab; ++i) { sum += std::exp(double(v[i] - best)); rank += v[i] > mine; }
                std::printf("SC %u %u %.6f %u\n", first + r + 1, text[first + r + 1], double(mine - best) - std::log(sum), rank);
            }
        };
        if (!by) { m.score(text.data(), U(text.size()), each); continue; }
        for (U at = 0, round = 0; at < text.size(); ++round) {
            const U some = (std::min)(by, U(text.size()) - at), mine = held ? 1 + round % some : some;
            std::vector<U> guess(text.begin() + std::ptrdiff_t(at), text.begin() + std::ptrdiff_t(at + some));
            for (U i = mine; i < some; ++i) guess[i] = (guess[i] + 1) % m.vocab;
            const auto& got = m.read_each(guess.data(), some, at);
            each(at, mine, got.empty() ? m.scores(0) : got.data());
            if (held) m.keep_words(mine - 1);
            at += mine;
        }
    }
    return 0;
}

void say(const std::string& line) { std::fputs(line.c_str(), stdout); std::fflush(stdout); }

// What a cell holds beyond its token: nothing for a word, for a picture's cell its row and its position (FNV-1a).
uint64_t mark(const qe::hooks::ImagePlan& pictures, size_t cell, size_t width) {
    if (cell >= pictures.row_of.size() || pictures.row_of[cell] < 0) return 0;
    uint64_t hash = 1469598103934665603ull;
    const auto take = [&](const void* data, size_t bytes) {
        for (size_t i = 0; i < bytes; ++i) hash = (hash ^ static_cast<const unsigned char*>(data)[i]) * 1099511628211ull;
    };
    take(pictures.rows.data() + pictures.row_of[cell], width * sizeof(float));
    take(pictures.thw.data() + cell * 3, 3 * sizeof(int32_t));
    return hash | 1;
}

// The pictures of one text, handed to the model. False, with why, when they cannot be.
bool show(any::Model& m, const std::vector<int64_t>& ids, const std::string& path, int64_t pad, qe::hooks::ImagePlan& pictures, std::string& why) {
    try {   // a file that asks for more than there is must cost its own request, not the engine
        if (!qe::hooks::plan_image_prompt(ids, path, m.width, m.context, pad, pictures, why)) return false;
        if (m.see(&pictures)) return true;
        why = "this model does not read pictures";
    } catch (const std::exception& e) { why = std::string("the picture cannot be read: ") + e.what(); }
    return false;
}

int serve(any::Model& m, const std::set<U>& stops, int64_t pad, Drafted* draft, std::optional<size_t> park) {   // park: see Parked
    namespace qp = qe::protocol;
    qp::InfoFields info;
    info.context = m.context;
    info.kv = m.small ? "int8" : "fp16";
    info.mode = "general";
    info.engine = "istos-any";
    info.logit_bias = true;
    info.arena_mib = int64_t(m.on_card >> 20);
    say(qp::info_line(info));
    say(qp::ready_line(m.context));
    Lines lines;
    std::thread([&] { lines.pump(); }).detach();
    std::vector<U> held;   // The tokens whose state is on the card.
    std::vector<uint64_t> marks;   // And, under a picture, what each of those cells held.
    qe::hooks::ImagePlan pictures;   // The request's: the model reads it until the next one.
    struct Quiet { any::Model& m; ~Quiet() { m.drop_ahead(); } } quiet{m};   // goes before the pictures do, however this ends
    std::vector<any::Parked::State> kept;   // Recurrent models: states to return to, oldest first.
    const auto forget = [&](size_t after) {   // States of text that is gone.
        for (size_t i = kept.size(); i-- > 0;) if (kept[i].at > after) { m.let_go(kept[i].slot); kept.erase(kept.begin() + std::ptrdiff_t(i)); }
    };
    const auto keep = [&](size_t at) {
        for (const auto& k : kept) if (k.at == at) return;
        int slot = -1;
        while (kept.size() > 6) { m.let_go(kept[1].slot); kept.erase(kept.begin() + 1); }   // a text taken back brings its own
        if (kept.size() == 6) {   // The first is the opening that conversations share, so the next one goes.
            slot = kept[1].slot;
            kept.erase(kept.begin() + 1);
        }
        kept.push_back({at, m.keep(slot)});
    };
    any::Parked parked(m, draft ? &draft->drafter : nullptr, park);
    bool live = true;   // the recurrent state is that after all of `held`
    size_t had = 0;   // words of the last request: what follows them in `held` is its reply
    std::string line;
    // The pages of what the card holds go in the first quiet spell, on a thread of their own. Taking them out takes a second
    // for a large model: during the load it made the load that much longer, and right after it the first request.
    std::future<void> given;
    for (;;) {
        if (!given.valid() && lines.quiet(std::chrono::seconds(10))) given = std::async(std::launch::async, [&m, draft] {
            m.give_back_pages();
            if (draft) draft->drafter.give_back_pages();
        });
        while (parked.holds() && lines.quiet(std::chrono::seconds(5))) parked.make_room();   // another program may need the memory while nothing is asked here
        if (!lines.next(line)) break;
        auto c = qp::parse_command(line);
        if (c.kind == qp::CommandKind::Quit) break;
        if (c.kind == qp::CommandKind::Stop) continue;
        if (c.kind == qp::CommandKind::Reset) { held.clear(); marks.clear(); forget(0); parked.clear(); m.go_back(-1); say("RESET ok\n"); continue; }
        if (!c.error.empty()) { say(qp::err_line(c.error)); continue; }
        if (c.kind != qp::CommandKind::Gen) { say(qp::err_line("this engine only writes text")); continue; }
        const auto& g = c.gen;
        std::string why = qp::validate_gen(g, m.context, m.vocab, true);
        std::vector<float> bias;
        if (why.empty() && g.adapter) why = "this engine has no adapters";
        if (why.empty() && g.logit_bias) qp::parse_logit_bias(*g.logit_bias, m.vocab, bias, why);
        m.see(nullptr);   // waits for what a stopped read may still be making ready from the pictures
        pictures = {};
        if (why.empty() && g.image) show(m, g.ids, g.embeddings_path, pad, pictures, why);
        if (draft) draft->drafter.see(why.empty() && g.image ? &pictures : nullptr);
        if (!why.empty()) { say(qp::err_line(why)); continue; }
        qp::DoneFields done;
        done.prompt_tokens = int64_t(g.ids.size());
        try {
            const std::vector<U> ask(g.ids.begin(), g.ids.end());
            std::vector<uint64_t> asked(ask.size());
            for (size_t i = 0; i < ask.size(); ++i) asked[i] = mark(pictures, i, m.width);
            if (parked.on()) {   // Another text takes this one's place: it is put away, and the new one taken back if it was here before.
                parked.make_room();
                const size_t with = any::Parked::shared(held, marks, ask, asked);
                const auto back = parked.find(ask, asked, with == held.size() ? with : parked.start(kept, held.size(), with));
                bool away = (std::min)(had, held.size()) >= with + any::Parked::least;   // more than its reply would be lost
                const auto t = Clock::now();
                const size_t was = held.size();
                const bool came = back != parked.none();
                if (away) {
                    any::Parked::Text old;
                    if (m.recurrent()) {
                        for (const auto& k : kept) if (k.at > with && k.at < held.size()) old.states.push_back(k);
                        std::erase_if(kept, [&](const auto& k) { return k.at > with; });
                        while (old.states.size() > 2) { m.let_go(old.states.front().slot); old.states.erase(old.states.begin()); }
                        old.states.push_back({held.size(), m.keep(-1)});
                    }
                    old.words = held;
                    old.marks = marks;
                    away = parked.put(std::move(old), back);
                }
                if (came) {
                    auto old = parked.take(back);
                    const size_t both = any::Parked::shared(held, marks, old.words, old.marks);
                    forget(both);     // the states of what the two begin with hold for either
                    if (m.recurrent()) for (const auto& s : old.states) { if (std::none_of(kept.begin(), kept.end(), [&](const auto& k) { return k.at == s.at; })) kept.push_back(s); else m.let_go(s.slot); }
                    held = std::move(old.words);
                    marks = std::move(old.marks);
                    live = false;
                }
                if (away || came) std::fprintf(stderr, "istos-any: %s in %.0f ms; %zu texts are put away\n",
                                                (std::string(away ? std::to_string(was) + " words put away" : "") + (away && came ? ", " : "") + (!came ? "" : std::to_string(held.size()) + " taken back")).c_str(), ms(t), parked.count());
            }
            had = ask.size();
            size_t same = 0;
            while (same < held.size() && same + 1 < ask.size() && held[same] == ask[same] && marks[same] == asked[same]) ++same;
            if (held.size() - same > m.slack()) same = 0;
            const size_t parted = same;   // Where this text leaves the last one: likely the end of a shared opening.
            if (m.recurrent() && (same < held.size() || !live)) {
                int slot = -1;
                size_t best = 0;
                for (const auto& k : kept) if (k.at <= same && k.at > best) { best = k.at; slot = k.slot; }
                m.go_back(slot);
                forget(same);
                same = best;
                live = true;
            }
            held.resize(same);
            marks.resize(same);
            done.reused = int64_t(same);
            if (same) say(qp::resume_line(int64_t(same)));
            const auto t = Clock::now();
            bool cut = false;
            Chooser choose(m, g, bias, g.seed ? g.seed : std::random_device{}());
            U row = 0;     // with drafts: where the state of the last word read is
            // The end of the first message, which holds the instructions: the next conversation opens with the same ones, and has only
            // to read what follows if the state is kept here now.
            size_t opening = 0;
            while (opening < ask.size() && !stops.count(ask[opening])) ++opening;
            opening = opening + 1 < ask.size() && opening >= 128 ? opening + 1 : 0;
            const auto until = [&](size_t at) {
                size_t stop = ask.size();
                if (m.recurrent()) {   // Stop where a later text is likely to part: here, shortly before the end, and at the end.
                    const size_t early = ask.size() > 1024 ? ask.size() - 512 : 0;
                    stop = at + 1 < ask.size() ? ask.size() - 1 : ask.size();
                    if (at < early) stop = early;
                    if (at < parted && parted < stop) stop = parted;
                    if (at < opening && opening < stop) stop = opening;
                }
                return stop;
            };
            const auto piece = [&](size_t at) { return U(at < ask.size() ? (std::min)(size_t((std::min)(m.chunk * 4, (std::max)(m.chunk, 4096u))), until(at) - at) : 0); };
            for (size_t at = same; at < ask.size() && !cut;) {
                const size_t stop = until(at);
                const U n = piece(at), more = piece(at + n);
                if (draft) any::read_followed(m, draft->drafter, ask, at, n, row, more);
                else m.read(ask.data() + at, n, U(at), more);
                at += n;
                held.insert(held.end(), ask.begin() + std::ptrdiff_t(at - n), ask.begin() + std::ptrdiff_t(at));
                marks.insert(marks.end(), asked.begin() + std::ptrdiff_t(at - n), asked.begin() + std::ptrdiff_t(at));
                if (m.recurrent() && at == stop && at < ask.size() && at > 64) keep(at);
                const double took = ms(t);
                say(qp::pp_line(int64_t(at), int64_t(ask.size()), took, double(at - same) * 1000 / (std::max)(took, 1e-3)));
                cut = lines.stopped();
            }
            done.prompt_ms = ms(t);
            any::Model::Parts::say(ask.size() - same);
            if (m.profile) {
                std::vector<std::pair<double, std::string>> by;
                for (const auto& [name, s] : m.spent) by.push_back({s.first, name + " " + std::to_string(s.second)});
                std::sort(by.rbegin(), by.rend());
                for (const auto& [took, name] : by) if (took > 5) std::fprintf(stderr, "  read %9.1f ms  %s\n", took, name.c_str());
                m.spent.clear();
            }
            const auto w = Clock::now();
            done.finish = cut ? qp::Finish::Cancel : qp::Finish::Length;
            const int64_t most = (std::min)(g.max_new, int64_t(m.context) - int64_t(ask.size()));
            const bool alone = draft && g.spec_min_p && *g.spec_min_p >= 1;   // spec_min_p=1: this reply without drafts, to compare
            if (draft && !alone && !cut && most > 0) {   // The same words, several of them read at once.
                const auto pick = [&](U at, const std::vector<U>& past) { return choose(m, at, past); };
                const auto said = [&](U id) {
                    if (choose.broken) return false;
                    ++done.generated;
                    say(qp::token_line(id));
                    if (stops.count(id)) { done.finish = qp::Finish::Stop; return false; }
                    if (lines.stopped()) { done.finish = qp::Finish::Cancel; return false; }
                    return true;
                };
                const auto written = any::write(draft->window, draft->drafter, held, row, size_t(most), draft->how, pick, said);
                done.drafts_offered = int64_t(written.offered);
                done.drafts_accepted = int64_t(written.kept);
                marks.resize(held.size(), 0);     // what was written holds no pictures
                if (choose.broken) { done.finish = qp::Finish::Nonfinite; held.clear(); marks.clear(); forget(0); m.go_back(-1); }
            }
            for (int64_t i = 0; i < most && !cut && (!draft || alone); ++i) {
                const U id = choose(m, 0, held);
                if (choose.broken) {
                    done.finish = qp::Finish::Nonfinite;
                    held.clear(); marks.clear(); forget(0); m.go_back(-1);
                    break;
                }
                ++done.generated;
                say(qp::token_line(id));
                if (stops.count(id)) { done.finish = qp::Finish::Stop; break; }
                if (lines.stopped()) { done.finish = qp::Finish::Cancel; break; }
                if (i + 1 == most) break;
                m.read(&id, 1, U(held.size()));
                held.push_back(id);
                marks.push_back(0);
            }
            done.decode_ms = ms(w);
            if (alone) { held.clear(); marks.clear(); forget(0); m.go_back(-1); }   // the drafter has no cells for these words
            say(qp::done_line(done));
        } catch (const std::exception& error) {   // A lost device cannot be used again.
            say(qp::err_line(error.what()));
            return 1;
        }
    }
    return 0;
}
}  // namespace

// Which ways of multiplying loading found faster, and by how much: a load on a busy card may choose others, and then all is slower.
std::string ways(const any::Model& m) {
    char said[400] = "", head[120] = "", waited[80] = "";
    if (m.strip_ms[0] > 0) std::snprintf(head, sizeof head, "; four heads in groups %.2f ms, by lanes %.2f", m.strip_ms[0], m.strip_ms[1]);
    if (m.few_pauses) std::snprintf(waited, sizeof waited, ", after %d pauses for the usual way", m.few_pauses);
    if (m.few_ms[0] > 0) std::snprintf(said, sizeof said, "; a word took %.2f ms, with its rows over many lanes %.2f (%s%s%s)%s; the other way only when over a tenth faster",
                                       m.few_ms[0], m.few_ms[1], m.wide_words() ? "taken" : "not taken",
                                       !m.wide_words() ? "" : m.wide_heads() ? ", the head by lanes" : ", the head in groups", waited, head);
    return said;
}

int main(int argc, char** argv) {
    std::map<std::string, std::string> o;
    std::set<U> stops;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--serve" || a == "--slow" || a == "--kv8" || a == "--self-test" || a == "--speed" || a == "--profile" || a == "--families" || a == "--whole-inputs" || a == "--no-int-inputs" || a == "--whole-head" || a == "--quick-head-check" || a == "--all-scores" || a == "--baseline" || a == "--no-kept" || a == "--all-cells" || a == "--window-together" || a == "--cpu" || a == "--cpu-test" || a == "--devices") o[a] = "1";
        else if (i + 1 < argc && (a == "--model" || a == "--check" || a == "--score" || a == "--steps" || a == "--max-context" || a == "--gpu" || a == "--few" || a == "--keep-mib" || a == "--park-mib" || a == "--stop" ||
                                 a == "--watch" || a == "--to" || a == "--kept-most" || a == "--cut" || a == "--layers" || a == "--unpack" || a == "--tables" || a == "--stand-in" || a == "--chunk" || a == "--by" || a == "--held" || a == "--time" || a == "--variants" || a == "--rounds" || a == "--ids" || a == "--pictures" || a == "--draft" || a == "--drafts" || a == "--sure" || a == "--draft-away" || a == "--copy" || a == "--match" || a == "--experts-by" || a == "--experts-kib" || a == "--count-experts")) o[a] = argv[++i];
            else if (a == "--paths") o[a] = "1";
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
#ifdef _MSC_VER   // opened at its first use (CMakeLists.txt), which without the file would end the program without a word
    if (!o.count("--cpu") && !o.count("--cpu-test") && !o.count("--families") && !LoadLibraryA("vulkan-1.dll")) {
        if (o.count("--devices")) return 0;   // none
        std::fprintf(stderr, "this PC has no Vulkan driver (vulkan-1.dll); --cpu runs without a graphics card\n");
        return 1;
    }
#endif
    try {
        const auto number = [&](const char* k, int other) { return o.count(k) ? std::stoi(o[k]) : other; };
        if (o.count("--families")) { for (const auto& f : any::families()) std::printf("%s\n", f.first.c_str()); return 0; }
        if (o.count("--devices")) return any::list_devices();
        if (o.count("--cpu-test")) return any::cpu::check_kernels() ? 1 : 0;
        if (o.count("--self-test")) return any::self_test(number("--gpu", 0));
        if (o.count("--speed")) return any::speed_test(number("--gpu", 0));
        any::need(o.count("--model") != 0, "--model FILE is needed");
        if (o.count("--cut")) { any::cut(o["--model"], o["--cut"], U(number("--layers", 0)), o.count("--unpack") ? o["--unpack"] : ""); return 0; }
        if (o.count("--stop")) {
            std::vector<int64_t> ids;
            std::string why;
            any::need(qe::protocol::parse_id_list(o["--stop"], ids, why), why);
            stops.insert(ids.begin(), ids.end());
        }
        const auto t = Clock::now();
        any::Model::force_few = int(number("--few", -1));
        if (o.count("--experts-by")) any::Model::place_by = o["--experts-by"];
        if (o.count("--experts-kib")) any::Model::experts_cap = size_t(number("--experts-kib", 0)) << 10;
        any::Model::baseline = o.count("--baseline") != 0;
        any::Keeping::on = !o.count("--no-kept") && !o.count("--cpu");   // the processor keeps no stretches
        any::Model::listed_reads = !o.count("--all-cells");
        any::Model::window_together = o.count("--window-together") != 0;
        if (o.count("--kept-most")) any::Keeping::most = size_t((std::max)(1, number("--kept-most", 4096)));
        any::Model::quick_check = o.count("--quick-head-check") != 0;
        any::Model::quick_head = !o.count("--whole-head");
        any::Model::half_inputs = !o.count("--whole-inputs") && !any::Model::baseline;
        any::Model::int_inputs = any::Model::half_inputs && !o.count("--no-int-inputs");   // whole inputs are not rounded to bytes either
        const size_t keep = size_t(number("--keep-mib", 1024)) + (!o.count("--draft") ? 0 : number("--draft-away", -1) == 0 ? 1024 : any::Drafter::least_room(U(number("--max-context", 8192))) >> 20);     // the drafter's room
        if (o.count("--draft")) any::Model::cut_ahead = U((std::max)(number("--drafts", 3), number("--copy", number("--drafts", 3) > 0 ? 7 : 0))) + 1;     // the largest window
        any::variants::Variant standing;   // --stand-in: its programs must outlive the model
        any::Model m(o["--model"], o.count("--cpu") ? -1 : number("--gpu", 0), U(number("--max-context", 8192)), keep << 20, o.count("--slow") != 0, o.count("--kv8") != 0,
                     o.count("--tables") ? o["--tables"] : "", U((std::max)(0, number("--chunk", 0))));
        m.profile = o.count("--profile") != 0;
        // The token that stands for a picture's cells.
        const auto pad = int64_t(any::File(o["--model"]).number(m.arch + ".ple.image_token_id", qe::protocol::kImagePadToken));
        std::fprintf(stderr, "%s on %s: %u layers, context %u, %zu MiB on the card, %zu MiB in system memory, loaded in %.1f s (weights %.1f, trials of matrices %.1f, programs and trials of words %.1f)%s\n",
                     m.arch.c_str(), m.device.c_str(), m.layers, m.context, m.on_card >> 20, m.off_card >> 20, ms(t) / 1000, m.load_s[0], m.load_s[1], m.load_s[2], ways(m).c_str());
        if (o.count("--watch")) {
            any::need(o.count("--to") != 0, "--to PREFIX is needed");
            struct Seen : qe::hooks::Watched {
                any::Model& m;
                std::string path;
                int64_t pad = 0;
                qe::hooks::ImagePlan pictures;
                explicit Seen(any::Model& model) : m(model) {
                    arch = m.arch; layers = m.layers; added = m.width; width = m.width * m.streams; vocab = m.vocab; picks = m.used_experts();
                }
                void read(const U* ids, U count, qe::hooks::Watcher& w, const std::function<void(U, U, const float*)>& seen) override {
                    m.watcher = &w;
                    m.go_back(-1);
                    std::string why;
                    if (!path.empty()) any::need(show(m, std::vector<int64_t>(ids, ids + count), path, pad, pictures, why), why);
                    m.score(ids, count, seen);
                }
            } seen(m);
            if (o.count("--pictures")) seen.path = o["--pictures"], seen.pad = pad;
            qe::hooks::Watch(seen, o["--watch"]).run(o["--to"]);
            return 0;
        }
        if (o.count("--time") && number("--held", 0) != 0) any::need(m.set_cuttable(6), "this model's words cannot be taken back");
        if (o.count("--count-experts")) return count_experts(m, o["--count-experts"], o["--to"]);
        if (o.count("--stand-in")) {   // a study: other programs for the whole run (a read with --check and --profile); answers may be nonsense
            standing = any::variants::load(o["--stand-in"]);
            m.stand_in(&standing.programs);
        }
        if (o.count("--variants")) {
            std::vector<int64_t> lengths;
            std::string why;
            any::need(o.count("--time") && qe::protocol::parse_id_list(o["--time"], lengths, why), "--variants compares at the lengths of --time N,N");
            return any::variants::run(m, lengths, timed_words(m, o.count("--ids") ? o["--ids"] : "", 1), o["--variants"], U((std::max)(2, number("--rounds", 2))), o.count("--profile") != 0);
        }
        if (o.count("--time")) m.send_few(!o.count("--all-scores"));     // as replies are written
        if (o.count("--time")) return timing(m, o["--time"], o.count("--ids") ? o["--ids"] : "");
        if (o.count("--score")) { const int done = score(m, o["--score"], U(number("--by", 0)), number("--held", 0) != 0); m.say_quick(); return done; }
        std::unique_ptr<Drafted> draft;
        any::need(o.count("--draft") || !(o.count("--copy") || o.count("--match")), "--copy and --match need --draft");
        if (o.count("--draft")) {
            any::need(number("--drafts", 3) <= 7, "--drafts is at most 7: windows of up to 8 words give the same bits as single words, longer ones do not");
            const U drafts = U((std::max)(0, number("--drafts", 3))), copy = U((std::max)(0, number("--copy", drafts ? 7 : 0)));
            any::need(copy <= 7, "--copy is at most 7, as --drafts");
            draft = std::make_unique<Drafted>(m, o["--model"], o["--draft"], (std::max)(drafts, copy), o.count("--sure") ? std::stof(o["--sure"]) : 0.5f, number("--draft-away", -1));
            draft->how.most = drafts;
            draft->how.copy = copy;
            draft->how.match = U((std::max)(1, number("--match", 8)));
            if (!o.count("--sure")) draft->how.pace = std::make_shared<any::Pace>();
            std::fprintf(stderr, "drafter: %zu MiB on the card, %zu MiB in system memory, %zu MiB for taking words back, %zu words, at most %u drafts, sure %.2f, at most %u copied words after a match of %u\n", draft->drafter.on_card() >> 20, draft->drafter.off_card() >> 20, m.cut_bytes >> 20,
                         draft->drafter.words.size(), draft->how.most, double(draft->how.sure), draft->how.copy, draft->how.match);
        }
        if (o.count("--serve")) {
            // Holds 6 GiB of the PC's memory free (QE_WS_TRIM_BELOW_GIB) by letting go of the files' pages: the word table's gather with use.
            // What give_back_pages() returns after a load it returns whatever is free. Not with --cpu, which computes from those pages.
            if (!o.count("--cpu")) qe::ws_trim::start();
            return serve(m, stops, pad, draft.get(), o.count("--park-mib") ? std::optional(size_t((std::max)(0, number("--park-mib", 0))) << 20) : std::nullopt);
        }
        if (!draft && !o.count("--paths")) return check(m, o.count("--check") ? o["--check"] : "1", number("--steps", 1));
        std::vector<int64_t> found;
        std::string why;
        any::need(qe::protocol::parse_id_list(o.count("--check") ? o["--check"] : "1", found, why), why);
        if (o.count("--paths")) paths(m, {found.begin(), found.end()}, number("--steps", 1));
        else check_drafts(m, *draft, {found.begin(), found.end()}, number("--steps", 1));
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "istos-any: %s\n", error.what());
        return 1;
    }
}
