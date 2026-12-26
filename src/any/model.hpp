// A transformer built from what its GGUF file says: sizes, norms, rotation, windows, experts. No model is compiled in.
#pragma once
#include "nearest.hpp"
#include "hooks/image_rows.hpp"
#include "hooks/watcher.hpp"
#include "kept.hpp"
#include "half.hpp"
#include "../vulkan_direct/vk_device.hpp"
#include "gguf.hpp"
#include "programs.hpp"
#include "cpu_ops.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <fstream>
#include <numeric>
#include <functional>
#include <future>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <random>
#include <thread>
#include <set>

namespace any {
using U = uint32_t;
inline U bits(float f) { U u; std::memcpy(&u, &f, 4); return u; }
inline float as_float(U u) { float f; std::memcpy(&f, &u, 4); return f; }
inline U up(U n, U by) { return (n + by - 1) / by; }
// The program that chooses `used` of `experts`, where the order of the scores is that of the shares (no bias; softmax made one, or sigmoid).
inline const char* pick_name(const Device& dev, U experts, U used) {
    if (experts > 256 || used > 8) return "pick";
    return dev.subgroup_size == 32 ? "pick32" : dev.subgroup_size == 64 ? "pick64" : "pick";
}
struct Span { int buffer; size_t at, bytes; };   // of a buffer
constexpr U MOST_WORDS = 2048;   // read in one go: what a grouped product can gather (MOST_CHOSEN in weights.glsl)

struct Family {
    bool halves = true;        // rotation: the two halves of a head turn together. Otherwise neighbours do
    bool gemma = false;        // scaled embedding, norms after each part
    bool parallel = false;     // attention and feed-forward read the same input
    bool centred = false;      // layer norm, not RMS norm
    U act = 1;                 // MIX2 curve of the gated feed-forward
    U period = 0;              // of `period` layers the last sees everything, the others a window
    bool still = false;        // the layers that see everything do not rotate
    bool single = false;       // a layer is one part: attention, recurrence or feed-forward
    bool hyper = false;        // a word's state is several streams, read and written around both parts (hyper-connections)
    U said = 1;                // MIX2 curve of the gate on what a recurrence says
};
inline const std::map<std::string, Family>& families() {
    static const std::map<std::string, Family> all = [] {
        std::map<std::string, Family> f;
        f["qwen2"] = f["qwen3"] = f["qwen3moe"] = {};
        f["llama"] = f["internlm2"] = f["mistral3"] = f["deepseek2"] = [] { Family v; v.halves = false; return v; }();
        f["gemma3"] = [] { Family v; v.gemma = true; v.act = 2; v.period = 6; return v; }();
        f["command-r"] = [] { Family v; v.halves = false; v.parallel = true; v.centred = true; return v; }();
        f["cohere2"] = [] { Family v; v.halves = false; v.parallel = true; v.centred = true; v.period = 4; v.still = true; return v; }();
        f["qwen35"] = {};
        f["nemotron_h"] = f["nemotron_h_moe"] = [] { Family v; v.single = true; v.act = 3; return v; }();
        f["qwen4exp"] = [] { Family v; v.hyper = true; v.said = 4; return v; }();
        return f;
    }();
    return all;
}

// What a program does with each buffer it binds, read from its SPIR-V: 1 reads, 2 writes. A buffer declared readonly or writeonly
// says so on its variable or on the members of its block (NonWritable 24, NonReadable 25).
inline std::array<uint8_t, 6> uses(const std::vector<uint32_t>& code) {
    std::map<uint32_t, uint32_t> binding, pointer, block, marked;
    for (size_t i = 5; i < code.size(); i += code[i] >> 16) {
        const uint32_t op = code[i] & 0xffff;
        if (op == 71 && code[i + 2] == 33) binding[code[i + 1]] = code[i + 3];                       // OpDecorate Binding
        else if (op == 71 || op == 72) {
            const uint32_t what = code[i + (op == 71 ? 2 : 3)];
            if (what == 24 || what == 25) marked[code[i + 1]] |= what == 24 ? 1 : 2;
        }
        else if (op == 32) block[code[i + 1]] = code[i + 3];                                          // OpTypePointer
        else if (op == 59) pointer[code[i + 2]] = code[i + 1];                                        // OpVariable
    }
    std::array<uint8_t, 6> found{};
    for (const auto& [variable, slot] : binding) {
        const uint32_t m = marked[variable] | marked[block[pointer[variable]]];
        if (slot < found.size()) found[slot] |= uint8_t((m & 2 ? 0 : 1) | (m & 1 ? 0 : 2));   // a buffer may be bound under several names
    }
    return found;
}

struct Mat { int buf = -1; U n0 = 0, n1 = 0, row = 0, step = 0; const Format* f = nullptr; explicit operator bool() const { return buf >= 0; } };
struct Twin { int buf = -1; U second = 0; explicit operator bool() const { return buf >= 0; } };   // two matrices of a kind in one buffer
struct Vec { int buf = -1; explicit operator bool() const { return buf >= 0; } };

// GGUF keeps some hashes in 64 bits, more than File's numbers (doubles) hold, so they are read from the file again.
inline std::vector<uint64_t> whole_numbers(const File& file, const std::string& key) {
    const auto v = file.meta.find(key);
    need(v != file.meta.end() && v->second.first, "the file does not give " + key);
    const auto& list = v->second;
    need(list.inner == 10 || list.inner == 4 || list.inner == 5, key + " is not a list of whole numbers");
    std::vector<uint64_t> found(size_t(list.count));
    for (size_t i = 0; i < found.size(); ++i) found[i] = list.inner == 10 ? at<uint64_t>(list.first + 8 * i) : at<uint32_t>(list.first + 4 * i);
    return found;
}

struct Hyper { Vec norm; Mat down, up, inject; };   // one hyper-connection: what a part reads from the streams and writes back

struct Layer {
    Hyper into_attn, into_ffn;
    Mat sweigh;                    // what the shared expert says is multiplied by a sigmoid of this
    Mat pick_k, pick_q;            // attention over chosen cells: keys of the blocks, queries that score them
    Vec pick_knorm, pick_qnorm;
    U ratio = 0;                   // words a block
    int blocks = -1, open = -1;    // keys of the finished blocks, and of the words of the unfinished one
    Vec norm, norm_b, qnorm, knorm, after_attn, ffn_norm, after_ffn, qb, kb, vb, ob, pick_bias, qa_norm, kv_norm;
    Mat q, k, v, o, gate, down, upm, router, xgate, xdown, xup, sgate, sdown, sup, qa, qbm, kva, kbm, vbm;
    Twin twin, xtwin, stwin;   // gate and up of the feed-forwards
    // With experts placed by use, a layer may have some on the card (xgate, xup, xdown, in the order of `lies`) and the rest in system
    // memory (these). lies: for each expert its slot on the card, or with the top bit its slot among the others. -1: all in one place.
    Mat fgate, fup, fdown;
    Twin ftwin;
    std::vector<uint32_t> lies;
    int table = -1;
    U kept = 0;
    Mat mixed, zgate, alpha, beta;   // recurrent layers
    Vec taps, taps_b, fixed, rnorm;
    int state = -1, before = -1;     // what the recurrence carries, and the last inputs of its convolution
    int snap = -1, tail = -1, seen = -1;   // to take words of a window back: the state after each, and the window's inputs and block keys
    bool recurrent = false, feeds = true, gated = false;
    U turned = 0;
    int kc = -1, vc = -1;
    U heads = 0, kv_heads = 0, dk = 0, dv = 0, window = 0, ring = 0, rows = 0;
    int rate = -1;
    bool turns = true;
};

class Model {
public:
    // The cosines and sines by cell when cells have places (PICTURES.md): plain holds them by position, sections says how many of
    // the pairs turn by time, height and width.
    static std::vector<float> placed(const std::vector<float>& plain, size_t cells, const std::array<U, 3>& sections, const qe::hooks::ImagePlan& pictures) {
        const size_t half = plain.size() / cells / 2;
        std::vector<float> wave(plain.size());
        for (size_t cell = 0; cell < cells; ++cell) for (size_t i = 0; i < half; ++i) {
            const size_t part = i < 3 * size_t(sections[i % 3]) ? i % 3 : 0, at = size_t(pictures.thw[cell * 3 + part]);
            std::copy_n(&plain[(at * half + i) * 2], 2, &wave[(cell * half + i) * 2]);
        }
        return wave;
    }
    // A read that was told of more words may leave the next piece being made ready, from the pictures' rows too. This waits for that and
    // drops it. To be called before the plan given to see() changes or goes away.
    void drop_ahead() {
        if (!coming_.valid()) return;
        coming_.wait();
        coming_ = {};
        coming_at_ = SIZE_MAX;
    }
    // From now on a picture's cells hold its rows in place of a word's embedding, and every cell turns by its place in time, height
    // and width (PICTURES.md). nullptr: text only. The plan must stay as it is until the next call. False: not a model for pictures.
    bool see(const qe::hooks::ImagePlan* pictures) {
        if (pictures && turns_.empty()) return false;
        if (pictures) {
            need(pictures->thw.size() >= size_t(context) * 3, "the pictures' places do not reach the end of the context");
            for (size_t i = 0; i < size_t(context) * 3; ++i) need(pictures->thw[i] >= 0 && U(pictures->thw[i]) < context, "a picture's place lies outside the context");
        }
        if (pictures || plan_) for (const auto& [buffer, plain] : turns_) {
            if (!pictures) { dev_.upload(buffer, plain.data(), plain.size() * 4); continue; }
            const auto wave = placed(plain, context, sections_, *pictures);
            dev_.upload(buffer, wave.data(), wave.size() * 4);
        }
        drop_ahead();   // made for the pictures before
        plan_ = pictures;
        return true;
    }
    qe::hooks::Watcher* watcher = nullptr;
    U used_experts() const { return used_; }
    U all_experts() const { return experts_; }
    // Counts the experts chosen, layers x experts, when asked for: each layer is waited for then. To place them by use.
    std::vector<uint32_t>* tally = nullptr;
    // A file of such counts, made by --count-experts: when the model does not fit, the experts chosen most often for their size stay
    // on the card. Set before loading. experts_cap: at most so many bytes of experts on the card, for tests.
    static inline std::string place_by;
    static inline size_t experts_cap = SIZE_MAX;
    // The head in two passes (guess.comp): a guess from a copy of 2 bits a weight, then only the rows that can be among the best few.
    // quick_check: the whole head is multiplied too, compared, and used.
    static inline bool quick_head = true, quick_check = false;
    // What a file of counts was made on: the routers of all layers choose the experts, so their bytes name the model.
    std::string routers() const {
        uint64_t h = 0xcbf29ce484222325u;
        for (U il = 0; il < layers; ++il) if (const auto* t = file_.find("blk." + std::to_string(il) + ".ffn_gate_inp.weight")) {
            const size_t bytes = size_t(t->rows()) * t->row_bytes();
            for (size_t i = 0; i < bytes; i += 8) {
                uint64_t w = 0;
                std::memcpy(&w, t->data + i, (std::min)(size_t(8), bytes - i));
                h = (h ^ w) * 0x100000001b3u;
            }
        }
        char text[17];
        std::snprintf(text, sizeof(text), "%016llx", static_cast<unsigned long long>(h));
        return text;
    }
    U streams = 1;   // the state of a word is this many rows of width
    std::string arch;
    U width = 0, layers = 0, vocab = 0, context = 0, chunk = 512;
    size_t on_card = 0, off_card = 0;
    size_t spare() const { return budget_ > on_card ? budget_ - on_card : 0; }     // left of what the model may take
    const bool small;   // the context is stored in 8 bits, not 16
    std::string device;

    // keep: bytes to leave free on the card. slow: only programs that every GPU has.
    // tables: a second file whose tensors count as if they were in the first. What the card does not need is only mapped.
    // words: how many are read in one go, 0 for the usual number.
    Model(const std::string& path, int gpu, U want_context, size_t keep, bool slow, bool small_context = false, const std::string& tables = "", U words = 0)
        : small(small_context), file_(path), dev_(gpu, gpu < 0 ? std::make_unique<cpu::CpuDevice>() : nullptr), asked_(words) {
        if (dev_.soft) { slow = true; Keeping::on = false; }   // the processor has the programs that every card has, and keeps no stretches
        if (!tables.empty()) {
            more_ = std::make_unique<File>(tables);
            file_.tensors.insert(more_->tensors.begin(), more_->tensors.end());
        }
        device = dev_.name;
        need(dev_.arithmetic, "this GPU lacks subgroup arithmetic");
        coop_ = dev_.coop16 && dev_.subgroup_size == 32 && dev_.max_lanes >= 256 && dev_.shared_bytes >= 47104 && !slow;
        lanes_ = !slow && (dev_.subgroup_size == 32 || dev_.subgroup_size == 64);
        split_sums_ = lanes_ && dev_.shuffle && !std::getenv("ISTOS_WHOLE_SUMS");
        dev_.reuse_descriptors(true, 16384);
        arch = file_.word("general.architecture");
        const auto f = families().find(arch);
        need(f != families().end(), "model family " + arch + " is not supported yet");
        fam_ = f->second;
        load(want_context, keep);
    }

    // Read tokens at positions pos.. and return the scores after the last one. more: so many tokens behind them come in the next call,
    // so what that needs from memory and drive is made ready now, and the scores (which nobody asked for) stay away.
    const std::vector<float>& read(const U* ids, U count, U pos, U more = 0) {
        need(count && pos + count <= context, "the text does not fit the context");
        for (U at = 0; at < count; at += chunk) {
            const U T = (std::min)(chunk, count - at);
            following_ = watcher || dev_.soft ? 0 : (std::min)(chunk, count + (std::min)(more, context - pos - count) - at - T);
            if (following_) std::copy_n(ids + at + T, following_, words_.begin() + pos + at + T);
            step(ids + at, T, pos + at, at + T == count && (!more || watcher || quick(T)));
            if (progress) progress(at + T, count);
        }
        return logits_;
    }
    // The scores after each of a few tokens, count rows of them: a guess is checked against the row before it.
    static constexpr U window = 16;
    const std::vector<float>& read_each(const U* ids, U count, U pos) {
        need(count && count <= window && pos + count <= context, "the window does not fit");
        if (count == 1) return read(ids, 1, pos);
        if (all_ < 0) all_ = store(size_t((std::max)(coop_ || vocab < 100000 ? 64u : 1u, window)) * vocab * 4, true);
        step(ids, count, pos, true, count);
        return logits_;
    }
    // To choose the next word from few scores: from here on read() and read_each() leave the scores on the card and bring only the best of
    // each word, for nearest(row). What they return is empty then. scores(row) still brings all, until the next words are read.
    // A card or a vocabulary that this does not suit goes on as before, and nearest() is never complete.
    void send_few(bool yes) {
        yes = yes && lanes_ && Nearest::suits(vocab);
        if (yes == few_scores_) return;
        few_scores_ = yes;
        forget_ready();
        if (yes && near_ < 0) { near_high_ = store(size_t(window) * Nearest::blocks(vocab) * 4, true); near_ = store(size_t(window) * Nearest::uints * 4, true); }
    }
    Nearest& nearest(U row) { need(row < best_.size(), "no such row"); return best_[row]; }
    const float* scores(U row) {
        need(row < best_.size(), "no such row");
        if (few_scores_ && logits_.empty()) {
            logits_.resize(best_.size() * vocab);
            dev_.begin();
            if (two_pass(best_.size())) whole_head(best_.size() > 1 ? all_ : r_, U(best_.size()));   // the quick head left out most
            dev_.finish_read(best_.size() > 1 ? all_ : r_, logits_.data(), logits_.size() * 4);
            if (logit_scale_ != 1) for (auto& v : logits_) v *= logit_scale_;
        }
        return logits_.data() + size_t(row) * vocab;
    }
    // Write the commands of read_each(count words at pos) down before the words are known, so that they need not be waited for later.
    // For the time in which a drafter works: what was kept of the last guesses says pos.
    void prepare(U count, U pos) {
        if (!count || count > window || pos + count > context || (count > 1 && all_ < 0) || !quick(count)) return;
        if (!take_ready(count, pos, count)) {
            auto& ahead = Ahead::stats();
            ahead.unused += ready_.which >= 0;
            const double before = record_ms;
            record(0, count, pos, count);
            ++ahead.ahead;
            ahead.ahead_ms += record_ms - before;
        }
    }
    // As prepare(), for a step that may come instead of that one, at most Device::more_recordings of them since expect_anew(), while the
    // card works. What a step does follows from its size and its place alone, so any number can lie ready. True: it was written now.
    bool expect(U count, U pos) {
        if (dev_.soft || !count || count > window || pos + count > context || (count > 1 && all_ < 0) || !quick(count) || is_ready(count, pos, count)) return false;
        if (first_more + int(next_more_) == flying_) ++next_more_;   // the card works on that one
        if (next_more_ >= others_.size()) return false;
        for (const auto& m : others_) if (m.which >= 0 && m.T == count && m.pos == pos && m.said == count) return false;
        const Ready likeliest = ready_;
        const double before = record_ms;
        record(first_more + int(next_more_), count, pos, count);
        others_[next_more_++] = std::exchange(ready_, likeliest);
        ++Ahead::stats().ahead;
        Ahead::stats().ahead_ms += record_ms - before;
        return true;
    }
    void expect_anew() { others_ = {}; next_more_ = 0; }
    bool card_done() const { return dev_.landed(); }
    std::function<void()> meanwhile;   // called once in a step of a few words, while the card works on it and the processor has nothing to do
    // The scores after every token, handed over a few rows at a time: seen(first row, rows, values).
    void score(const U* ids, U count, const std::function<void(U, U, const float*)>& seen) {
        need(count <= context, "the text does not fit the context");
        // A dispatch has at most 65,535 groups a side, which a large vocabulary passes when it is cut finely.
        const U most = coop_ || vocab < 100000 ? 64 : 1;
        if (all_ < 0) all_ = store(size_t((std::max)(most, window)) * vocab * 4, true);
        std::vector<float> v;
        for (U at = 0; at < count; at += chunk) {
            const U T = (std::min)(chunk, count - at);
            step(ids + at, T, at, false);
            for (U t = 0; t < T; t += most) {   // x_ still holds what the last layer left.
                const U rows = (std::min)(most, T - t);
                v.resize(size_t(rows) * vocab);
                dev_.begin();
                if (fam_.hyper) read_streams(out_hc_, rows, t * width * streams);
                else norm(x_, out_norm_, n_, width, rows, true, t * width, 0);
                mul(out_, fam_.hyper ? in_ : n_, all_, rows);
                if (out_b_) mix(rows * vocab, all_, out_b_.buf, all_, 1, 0, 1, 1, vocab);
                dev_.finish_read(all_, v.data(), v.size() * 4);
                if (logit_scale_ != 1) for (auto& s : v) s *= logit_scale_;
                seen(at + t, rows, v.data());
            }
        }
    }
    std::function<void(U, U)> progress;
    // For a drafter: the card, and where the last layer left the states of the words read last, row by row (streams x width).
    // They stay until the next read is launched.
    Device& card() { return dev_; }
    int states() const { return x_; }
    // Time on the card by program, when asked for. Every program is then timed on its own, so the total is a little higher.
    bool profile = false;
    // Where the wall time of a read of many words goes, ms. Printed after each request of --serve when ISTOS_READ is set.
    struct Parts {
        double embed = 0, table = 0, upload = 0, network = 0, rest = 0, drafter = 0;
        static Parts& all() { static Parts p; return p; }
        static void lap(double Parts::* into) {
            static auto last = std::chrono::steady_clock::now();
            const auto now = std::chrono::steady_clock::now();
            if (into) all().*into += std::chrono::duration<double, std::milli>(now - last).count();
            last = now;
        }
        static void say(size_t words) {
            const Parts& p = all();
            if (std::getenv("ISTOS_READ")) std::fprintf(stderr, "{\"read\":%zu,\"embed_ms\":%.1f,\"table_ms\":%.1f,\"upload_ms\":%.1f,\"network_ms\":%.1f,\"rest_ms\":%.1f,\"drafter_ms\":%.1f}\n",
                                                        words, p.embed, p.table, p.upload, p.network, p.rest, p.drafter);
            all() = {};
        }
    };
    U waits() const { return ranks_; }   // of the step recorded last
    double record_ms = 0;   // time spent writing commands down, all in all
    // The dense 4 to 6-bit matrices of a few words are multiplied with their inputs as signed bytes, by the card's integer dot product,
    // where the card does that fast, and so are the experts of IQ1 to IQ3. Faster, most for windows; changes words. Off with --no-int-inputs, --whole-inputs and --baseline.
    static inline bool int_inputs = true;
    // A read of many words takes only the cells each word chose, not every cell (attend_listed). Off with --all-cells and --baseline.
    static inline bool listed_reads = true;
    // A window's words attend in one launch of each program, not a launch a word. Not measured yet, so only with --window-together.
    static inline bool window_together = false;
    // How often a step found its commands written down already, by its number of words, and what writing them then cost while the card
    // had nothing to do; where the time of writing goes; and how many kept stretches went into steps. Printed at the end when
    // ISTOS_AHEAD is set.
    struct Ahead {
        std::array<size_t, 9> found{}, written{};
        std::array<double, 9> written_ms{};
        size_t chain_found = 0, chain_written = 0;   // the drafter's: written while the card worked on the window before, or while it waited
        double chain_ms = 0, chain_ahead_ms = 0;
        size_t ends_back = 0;     // replies that ended with words still to be taken back
        size_t ahead = 0, unused = 0, steps = 0, jobs = 0, dropped = 0;
        size_t replays = 0, keeps = 0, replayed_jobs = 0;   // kept stretches put into steps, made, and the jobs the first saved (the model's)
        double ahead_ms = 0, plan_ms = 0, down_ms = 0, close_ms = 0;   // of writing a step: deciding its programs, giving them to the card's list, closing it
        static void say() {
            const auto& a = stats();
            std::fprintf(stderr, "{\"ahead\":%zu,\"ahead_ms\":%.1f,\"unused\":%zu,\"steps\":%zu,\"jobs\":%zu,\"plan_ms\":%.1f,\"down_ms\":%.1f,\"close_ms\":%.1f,\"replays\":%zu,\"keeps\":%zu,\"replayed_jobs\":%zu,\"dropped\":%zu,\"by_words\":[",
                         a.ahead, a.ahead_ms, a.unused, a.steps, a.jobs, a.plan_ms, a.down_ms, a.close_ms, a.replays, a.keeps, a.replayed_jobs, a.dropped);
            for (size_t t = 1; t < 9; ++t)
                std::fprintf(stderr, "%s{\"words\":%zu,\"found\":%zu,\"written\":%zu,\"written_ms\":%.1f}", t > 1 ? "," : "", t, a.found[t], a.written[t], a.written_ms[t]);
            std::fprintf(stderr, "],\"chain_found\":%zu,\"chain_written\":%zu,\"chain_ms\":%.1f,\"chain_ahead_ms\":%.1f,\"ends_back\":%zu}\n", a.chain_found, a.chain_written, a.chain_ms, a.chain_ahead_ms, a.ends_back);
        }
        static Ahead& stats() {
            static Ahead all;
            static const bool told = std::getenv("ISTOS_AHEAD") && !std::atexit(say);
            (void) told;
            return all;
        }
    };
    static inline bool half_inputs = true;   // a few words' products read their inputs in half precision, which is faster (see QWEN4.md)
    int few_pauses = 0;   // how often loading waited for a few words' usual way before it was kept or given up
    std::array<double, 2> few_ms{}, strip_ms{};     // what loading measured: a word without and with its rows over many lanes; four heads in groups and by lanes
    bool wide_words() const { return few_; }
    bool wide_heads() const { return strip_; }
    static inline int force_few = -1;   // 0 or 1: how a few words are multiplied, for tests. Otherwise the faster way is timed.
    // The preset that changes no words (--baseline): nothing is timed at load, so two loads on one card take the same programs and
    // give the same bits, and inputs stay in full precision. What speeds a word up but changes it is compared with this.
    static inline bool baseline = false;
    // For comparing programs in one load (variants.hpp): these stand in for the built-in ones of the same name; nullptr: none. The
    // code must outlive the model. What was timed at load is not chosen again: choices() says what holds for all of them.
    using Programs = std::map<std::string, std::vector<uint32_t>>;
    void stand_in(const Programs* set) { stand_ = set; forget_ready(); }
    std::string choices() const {
        return "few=" + std::to_string(few_) + " strip=" + std::to_string(strip_) + " shape=" + std::to_string(shape_) + " alone=" + std::to_string(alone_) +
               " matrix_units=" + std::to_string(coop_);
    }
    double card_ms = 0;     // and what the card needed for them
    std::map<std::string, std::pair<double, U>> spent;
    std::array<double, 3> load_s{};   // of the load: the weights, how matrices are multiplied, the programs and how a few words are
    // How far back the state can be cut: windowed layers keep only their newest rows.
    U slack() const { return slack_; }
    // Recurrent layers cannot be cut back at all, only returned to a state that was kept.
    bool recurrent() const { return !carried_.empty(); }
    int keep(int slot) {
        if (slot < 0 && !spare_.empty()) { slot = spare_.back(); spare_.pop_back(); }
        if (slot < 0) {
            slot = int(kept_.size());
            kept_.emplace_back();
            for (const auto& [b, bytes] : carried_) { kept_.back().push_back(dev_.alloc(bytes, true)); off_card += bytes; }
        }
        for (size_t i = 0; i < carried_.size(); ++i) dev_.duplicate(carried_[i].first, kept_[size_t(slot)][i]);
        return slot;
    }
    void give_back_states() {   // the memory of those let go
        for (const int slot : spare_) {
            for (size_t i = 0; i < kept_[size_t(slot)].size(); ++i) { dev_.give_back(kept_[size_t(slot)][i]); off_card -= carried_[i].second; }
            kept_[size_t(slot)].clear();
        }
        spare_.clear();
    }
    size_t state_bytes() const { size_t all = 0; for (const auto& c : carried_) all += c.second; return all; }
    // Where the first `count` positions of a text lie: all that attention keeps of them. With a state, that is the whole text.
    std::vector<Span> cells(U count) const {
        std::vector<Span> all;
        for (const auto& l : net_) {
            if (l.kc < 0) continue;
            for (const auto& [buf, d] : {std::pair<int, U>{l.kc, l.dk}, std::pair<int, U>{l.vc, l.dv}}) {
                const size_t each = small ? d + d / 8 : 2 * d;
                for (U h = 0; h < l.kv_heads; ++h) all.push_back({buf, size_t(h) * l.rows * each, size_t((std::min)(count, l.rows)) * each});
            }
            if (l.blocks >= 0) all.push_back({l.blocks, 0, size_t(up(count, l.ratio)) * pick_dim_ * 4});
        }
        return all;
    }
    void these_words(const std::vector<U>& words) { forget_ready(); saved_ = 0; std::copy(words.begin(), words.end(), words_.begin()); }   // what the cells were read from
    void let_go(int slot) { spare_.push_back(slot); }   // its memory is used again
    // Words of a window can be taken back, so that a guess that did not hold costs no reading. Say once, before reading, how large the
    // windows are that may be cut (0 or 1: none). false: this model cannot, or the card has no memory left for it.
    bool set_cuttable(U words) {
        forget_ready();
        cut_ = saved_ = 0;
        if (words < 2) return true;
        for (const auto& l : net_) if (l.recurrent && !l.zgate) return false;
        if (words > held_ && !cut_room(words)) return false;
        cut_ = words;
        return true;
    }
    // The room for it. A model that will be asked for windows takes it as it loads (cut_ahead), before its experts: they fill a small
    // card to the brim, and without this room every word taken back is paid with a second read of the good ones.
    static inline U cut_ahead = 0;
    size_t cut_bytes = 0;     // what that takes
    bool cut_room(U words) {
        const size_t state = size_t(rheads_) * rwide_ * deep_ * 4, back = taps_ ? taps_ - 1 : 0;
        const auto seen = [&](const Layer& l) { return size_t(l.ratio - 1 + words) * pick_dim_ * 4; };
        size_t bytes = 0;
        for (const auto& l : net_) bytes += (l.recurrent ? state * (words - 1) + (back + words) * channels_ * 4 : 0) + (l.open >= 0 ? seen(l) : 0);
        if (on_card + bytes > budget_) return false;
        for (auto& l : net_) {   // a smaller set made before is left as it is
            if (l.recurrent) { l.snap = store(state * (words - 1), false); l.tail = store((back + words) * channels_ * 4, false); }
            if (l.open >= 0) l.seen = store(seen(l), false);
        }
        held_ = words;
        cut_bytes = bytes;
        return true;
    }
    // Right after read_each() of T words: as if only the words 0 to a of them had been read. Attention's cells are written by place,
    // so what is read next covers them. What was written down ahead is dropped: prepare() comes after this, not before.
    void keep_words(U a) {
        if (a + 1 == saved_) return;
        took_back(a);
        copy_back(a);
    }
    void copy_back(U a) {
        dev_.begin();
        taken_back(a, [&](U rows, U n, int from, U a0, U as, int to, U y0, U ys) { copy(rows, n, from, a0, as, to, y0, ys, false); });
        dev_.finish();
        settle();
    }
    // The same for a caller that makes the copies of taken_back() part of what it gives the card next, before the next step.
    void took_back(U a) {
        need(a + 1 < saved_, "there is no window here to take words back from");
        ready_.which = -1;
        saved_ = a + 1;
    }
    // each(rows, numbers, from, first, apart, to, first, apart): the copies that leave the words 0 to a of the last window. None needs another.
    template <class Each> void taken_back(U a, Each&& copy) const {
        const U n = a + 1;
        for (const auto& l : net_) {
            if (l.recurrent) {
                const U state = rheads_ * rwide_ * deep_, back = taps_ - 1, C = channels_;
                copy(1, state, l.snap, a * state, 0, l.state, 0, 0);
                copy(back, C, l.tail, n * C, C, l.before, 0, C);
            }
            if (l.open >= 0) {
                const U b = l.ratio, d = pick_dim_, pos = at_, first = pos / b, end = pos + n, rest = end % b;
                if (rest) copy(rest, d, l.seen, (end / b - first) * b * d, d, l.open, 0, d);
            }
        }
        if (ple_.at >= 0) {
            const U all = width * streams, hist = (ple_.taps - 1) * ple_.apart;
            if (hist) copy(hist, all, ple_.z, n * all, all, ple_.hist, 0, all);
        }
    }
    void go_back(int slot) {   // -1: to the start of a text
        forget_ready();
        saved_ = 0;
        if (slot < 0) { if (recurrent()) { std::vector<int> all; for (const auto& c : carried_) all.push_back(c.first); dev_.clear_request(all); } return; }
        for (size_t i = 0; i < carried_.size(); ++i) dev_.duplicate(kept_[size_t(slot)][i], carried_[i].first);
    }

private:
    File file_;
    std::future<void> ahead_;   // the embedding on its way into memory; after file_, so that it ends before the file goes
    const qe::hooks::ImagePlan* plan_ = nullptr;
    std::array<U, 3> sections_{};   // how many of the rotated pairs turn by time, height and width
    std::vector<std::pair<int, std::vector<float>>> turns_;   // the rotations by cell as text has them, if the model takes pictures
    std::unique_ptr<File> more_;
    Device dev_;
    U asked_ = 0;
    Family fam_;
    bool coop_ = false, lanes_ = false;
    bool split_sums_ = false;   // a lane's sums are split between neighbours (the programs with a t in front)
    int shape_ = 0;        // of the matrix unit program: coop_, wide_, half_ or halfwide_
    int xh_ = -1;          // inputs in half precision, for the last two
    U most_in_ = 0, widest_ = 0;                        // the widest input of a matrix; the numbers a word has in g_, u_ and h_
    std::map<int, int> bytes_of_;                        // int inputs: an input as signed bytes, in a buffer of its own
    std::map<int, std::array<U, 4>> bytes_hold_;         // which part of the input it holds, until that input is written again
    U long_ = 0;             // the same for a long read's streams in n_: from which uvec2, and one more. 0: they are not there
    std::map<size_t, U> short_;   // buffers whose contents also lie behind them in half precision, and from which uvec4: only as long as nothing else is written there
    std::array<U, 5> halved_{};   // which inputs it holds, until something is waited for
    bool strip_ = false;   // one input goes faster by lanes than in shared groups
    bool few_ = false;     // this card is so wide that a few inputs go fastest with a row spread over many lanes
    U few_experts_ = 64;   // up to so many products with experts
    static constexpr U brief = 8;   // words of a window that is read as single words are
    bool alone_ = false;   // this card reads several inputs no faster than one by one
    std::vector<Layer> net_;
    std::unordered_map<std::string, int> prog_;
    std::unordered_map<const std::vector<uint32_t>*, int> built_;
    const Programs* stand_ = nullptr;   // other code for some programs, when variants are compared
    std::vector<float> logits_, host_;
    bool few_scores_ = false;   // send_few()
    int near_ = -1, near_high_ = -1;
    int copy_ = -1, rest_ = -1, lengths_ = -1, bar_ = -1, short_list_ = -1;   // guess.comp
    size_t checked_ = 0, missed_ = 0, missed_top_ = 0, incomplete_ = 0;   // --quick-head-check
    double kept_sum_ = 0, kept_most_ = 0;
    std::vector<U> near_words_;
    std::vector<Nearest> best_;
    const Tensor* embed_ = nullptr;
    Mat out_;
    Vec out_norm_, out_norm_b_, out_b_;
    float eps_ = 1e-5f, embed_scale_ = 1, logit_scale_ = 1, att_scale_ = 0, expert_scale_ = 1;
    U experts_ = 0, used_ = 0, sigmoid_ = 0, renorm_ = 1, slack_ = 0xffffffffu;
    bool gate_done_ = false;       // the attention just recorded gated what it wrote
    U cut_ = 0, held_ = 0, saved_ = 0, at_ = 0;   // taking words back: the windows asked for, what there is room for, and the last one
    size_t budget_ = 0, for_experts_ = 0;
    std::vector<uint8_t> away_;   // by layer and expert: to lie in system memory
    int card_ids_ = -1, host_ids_ = -1;
    std::vector<std::pair<int, size_t>> carried_;
    std::vector<std::vector<int>> kept_;
    std::vector<int> spare_;
    U taps_ = 0, deep_ = 0, rheads_ = 0, rgroups_ = 0, rwide_ = 0, channels_ = 0;
    int c_ = -1, ab_ = -1;
    int grids_ = -1, none_ = -1, x_ = -1, n_ = -1, q_ = -1, k_ = -1, v_ = -1, qh_ = -1, s_ = -1, a_ = -1, g_ = -1, u_ = -1, h_ = -1, r_ = -1, ids_ = -1, share_ = -1, y_ = -1, y_big_ = -1, all_ = -1;
    size_t s_floats_ = 0;
    // Hyper-connections: the output's own read, what a part reads and how it writes back, and the shared expert's share.
    Hyper out_hc_;
    const Hyper* normed_ = nullptr;   // whose norm of the streams is in n_ already, for so many words
    U normed_rows_ = 0;
    bool leave_apart_ = false, apart_ = false;   // may the shared expert's answer be left apart, and was it
    int in_ = -1, inj_ = -1, sg_ = -1;
    // Word tables added to the state before one layer. A row per head is chosen by a hash of the last words.
    struct Tables {
        int at = -1, hist = -1, e = -1, z = -1;   // the layer, the last rows of z, the rows of the table and z with its history
        const Tensor* table = nullptr;
        Mat key, value;
        Vec nkey, nquery, nconv, conv;
        U taps = 0, apart = 0, grams = 0, per = 0, eos = 0;
        std::vector<uint64_t> mult, offset, size;
    } ple_;
    std::vector<U> words_;   // the word at every position, as the KV cache holds what was read there
    // Attention over chosen cells.
    U top_ = 0, pick_heads_ = 0, pick_dim_ = 0;
    int ik_ = -1, iw_ = -1, iq_ = -1, iqn_ = -1, bs_ = -1, pick_ = -1;
    static constexpr U most_runs = 64;   // one token's blend is split into runs of cells whose sums are added after
    int lists_ = -1;
    std::array<int, 8> list_{}, runs_{}, s_each_{};   // one for every word of a small window
    size_t s_each_floats_ = 0;
    std::map<std::pair<size_t, U>, int> a_parts_;
    // A few words are one submission, and the commands for the word after them are recorded while the card works.
    bool straight_ = false, spilled_ = false;
    double word_ = 0, all_work_ = 0;   // the work of one word, once it is known
    struct Ready { int which = -1; U T = 0, pos = 0, said = 0; size_t state = 0, rows = 0; } ready_;
    std::array<Ready, Device::more_recordings> others_;   // further steps written down, see expect(); each has its own recording
    size_t next_more_ = 0;
    int flying_ = -1;   // the recording the card works on
    // The rows of the step after this one of a long read, made while the card works. coming_at_: its first position, once they are there.
    std::vector<float> coming_words_, coming_rows_;
    size_t coming_at_ = SIZE_MAX;
    U following_ = 0, coming_count_ = 0;   // words in that step, 0: none; and of the one that is ready
    std::future<void> coming_;
    static constexpr int first_more = int(Device::recordings - Device::more_recordings);
    bool is_ready(U T, U pos, U rows) const { return ready_.which >= 0 && ready_.T == T && ready_.pos == pos && ready_.said == rows; }
    bool take_ready(U T, U pos, U rows) {   // one of the further steps in the place of the one that was thought likeliest
        if (is_ready(T, pos, rows)) return true;
        for (auto& m : others_) if (m.which >= 0 && m.T == T && m.pos == pos && m.said == rows) {
            Ahead::stats().unused += ready_.which >= 0;
            ready_ = std::exchange(m, {});
            return true;
        }
        return false;
    }
    void forget_ready() { ready_.which = -1; others_ = {}; }
    std::chrono::steady_clock::time_point lap_ = std::chrono::steady_clock::now();
    void lap(double& to) { const auto now = std::chrono::steady_clock::now(); to = std::chrono::duration<double>(now - lap_).count(); lap_ = now; }
    double longest_ = 0;             // of the programs timed with `profile`, ms
    double slice_ = 1e9, work_ = 0;   // Work in one submission. It grows to what the card does in 0.15 s.

    std::string key(const char* name) const { return arch + "." + name; }

    int program(const std::string& name) {
        if (stand_) {
            const auto other = stand_->find(name);
            if (other != stand_->end()) return made(other->second);
        }
        const auto p = prog_.find(name);
        if (p != prog_.end()) return p->second;
        return prog_[name] = made(*programs::all().at(name));
    }
    int made(const std::vector<uint32_t>& code) {   // the card's program for this code, built when first asked for
        const auto found = built_.find(&code);
        if (found != built_.end()) return found->second;
        const int id = dev_.pipeline(code);
        uses_.resize((std::max)(uses_.size(), size_t(id) + 1));
        uses_[size_t(id)] = uses(code);
        return built_[&code] = id;
    }

    // -------------------------------------------------------------------------------------------- loading
    int store(size_t bytes, bool may_spill, bool expert = false, int where = -1) {   // where: 0 the card, 1 system memory, -1 as there is room
        const bool fits = on_card + bytes <= budget_ && (where < 0 ? !expert || bytes <= for_experts_ : where == 0);
        if (expert && fits && where < 0) for_experts_ -= bytes;
        need(fits || may_spill, "the context and working memory do not fit on the card");
        (fits ? on_card : off_card) += bytes;
        return dev_.alloc(bytes, !fits);
    }
    static bool of_experts(const std::string& name) { return name.find("_exps.") != std::string::npos; }
    // What the experts may take of the card. When not everything fits they go to system memory first: a word reads a few of them,
    // and all of the other weights.
    size_t left_for_experts() const {
        size_t others = 0;
        for (const auto& [name, t] : file_.tensors) {
            if (!t.format || of_experts(name) || name == "per_layer_token_embd.weight" || (name == "token_embd.weight" && file_.find("output.weight"))) continue;
            if (name.rfind("blk.", 0) == 0 && U(std::atoi(name.c_str() + 4)) >= layers) continue;
            others += size_t(t.rows()) * (t.shape.size() > 1 ? size_t(row_words(*t.format, U(t.row()))) : size_t(t.row())) * 4;
        }
        return budget_ > on_card + others ? budget_ - on_card - others : 0;
    }
    // Which experts stay on the card: by times chosen for each byte, each expert whole, while they fit. Empty when all fit.
    std::vector<uint8_t> away() {
        if (place_by.empty() || !experts_) return {};
        std::ifstream file(place_by);
        need(file.good(), "cannot read " + place_by);
        std::string word, made;
        U version = 0, L = 0, E = 0;
        need(bool(file >> word >> version >> made >> L >> E) && word == "istos-experts" && version == 1, place_by + " is not a file of expert counts");
        need(L == layers && E == experts_ && made == routers(), place_by + " was counted on another model");
        std::vector<uint64_t> count(size_t(L) * E);
        for (auto& c : count) need(bool(file >> c), place_by + " ends early");
        std::vector<size_t> bytes(L);
        size_t all = 0;
        for (U il = 0; il < L; ++il) {
            for (const char* part : {"gate", "up", "down"}) {
                const auto* t = file_.find("blk." + std::to_string(il) + ".ffn_" + part + "_exps.weight");
                if (t && t->shape.size() == 3) bytes[il] += size_t(t->shape[1]) * row_words(*t->format, U(t->row())) * 4;
            }
            all += bytes[il] * E;
        }
        const size_t spare = size_t(L) * 8 * dev_.alignment() + size_t(chunk) * used_ * 8;   // for the parts' edges and the ids
        if (all <= for_experts_) return {};
        size_t left = for_experts_ > spare ? for_experts_ - spare : 0;
        std::vector<U> order(count.size());
        std::iota(order.begin(), order.end(), 0u);
        std::stable_sort(order.begin(), order.end(), [&](U a, U b) { return double(count[a]) * double(bytes[b / E]) > double(count[b]) * double(bytes[a / E]); });
        std::vector<uint8_t> out(count.size(), 1);
        for (const U i : order) if (bytes[i / E] && bytes[i / E] <= left) { left -= bytes[i / E]; out[i] = 0; }
        return out;
    }
    // The head in 2 bits a weight, as guess.comp reads it, and how far each row is from its copy: 640 bytes a row of 2,048, 151 MiB for
    // 248,320. Each group of 32 weights has a scale, fitted by turns with the codes.
    // Made on threads of its own while the weights go to the card: begin_copy() early in the load, copy_head() when all else has its room.
    struct Copied { std::vector<uint32_t> copy; std::vector<float> rest; };
    std::future<Copied> copying_;
    void begin_copy(const Tensor& t) {
        constexpr U groups = 64, words = 3 * groups - groups / 2;
        if (dev_.soft || baseline || !int_inputs || !dev_.intDot || !dev_.intDotPackedSignedAccelerated || dev_.subgroup_size < 32
            || dev_.max_lanes < 512 || t.format->id != Q::Q6_K || t.row() != 32 * groups || t.rows() != vocab || !Nearest::suits(vocab)) return;   // the head it was built for (Qwen4's)
        size_t all = 0;
        for (const auto& [name, one] : file_.tensors) if (one.format && name != "per_layer_token_embd.weight") all += size_t(one.rows() * one.row_bytes());
        if (all > budget_) return;   // some weights will lie in system memory: no room for a copy
        copying_ = std::async(std::launch::async, [this, &t] {
            Copied made;
            auto& [copy, rest] = made;
            copy.resize(size_t(vocab) * words);
            rest.resize(vocab);
            const auto rows = [&](U from, U to) {
                std::vector<float> w(t.row());
                for (U row = from; row < to; ++row) {
                    decode_row(t.format->id, t.data + size_t(row) * t.row_bytes(), w.data(), U(w.size()));
                    uint32_t* out = copy.data() + size_t(row) * words;
                    double off = 0;
                    for (U g = 0; g < groups; ++g) {
                        const float* v = w.data() + 32 * size_t(g);
                        int code[32];
                        float scale = 0;
                        for (U i = 0; i < 32; ++i) scale += std::fabs(v[i]);
                        scale /= 32 * 0.8f;
                        const auto choose = [&] { for (U i = 0; i < 32; ++i) code[i] = int(v[i] >= -scale) + int(v[i] >= 0) + int(v[i] >= scale); };
                        for (int turn = 0; turn < 6; ++turn) {
                            choose();
                            float up = 0, down = 0;
                            for (U i = 0; i < 32; ++i) { const float c = float(code[i]) - 1.5f; up += v[i] * c; down += c * c; }
                            scale = up / down;
                        }
                        const uint16_t kept = to_half(scale);
                        scale = half(kept);
                        choose();
                        for (U i = 0; i < 32; ++i) {
                            const U k = i % 16;
                            out[2 * g + i / 16] |= U(code[i]) << (8 * (k % 4) + 2 * (k / 4));
                            const double e = v[i] - (code[i] - 1.5) * scale;
                            off += e * e;
                        }
                        out[2 * groups + g / 2] |= U(kept) << 16 * (g % 2);
                    }
                    rest[row] = float(std::sqrt(off));
                }
            };
            std::vector<std::thread> others;
            const U some = (std::max)(1u, std::thread::hardware_concurrency()), each = (vocab + some - 1) / some;
            for (U from = 0; from < vocab; from += each) others.emplace_back(rows, from, (std::min)(vocab, from + each));
            for (auto& one : others) one.join();
            return made;
        });
    }
    void copy_head() {
        if (!copying_.valid()) return;
        const auto [copy, rest] = copying_.get();
        const size_t bytes = copy.size() * 4;
        if (off_card || on_card + bytes + (size_t(vocab) + 80) * 8 > budget_) return;
        copy_ = store(bytes, false);
        dev_.upload(copy_, copy.data(), bytes);
        rest_ = store(size_t(vocab) * 4, false);
        dev_.upload(rest_, rest.data(), size_t(vocab) * 4);
        lengths_ = room(16);
        bar_ = room(16 * 4);
        short_list_ = room(size_t(vocab) + 1);
    }
    int room(size_t floats) { return store((std::max)(size_t(16), floats) * 4, false); }
    std::array<int, 8> rooms(size_t floats) {
        std::array<int, 8> all;
        for (auto& each : all) each = room(floats);
        return all;
    }
    int floats(const std::vector<float>& v) {
        const int b = store(v.size() * 4, true);   // when the weights took all that was free, even these go to system memory
        dev_.upload(b, v.data(), v.size() * 4);
        return b;
    }
    Vec vec(const std::string& name) {
        const auto* t = file_.find(name);
        if (!t) return {};
        std::vector<float> v(size_t(t->row() * t->rows()));
        for (uint64_t r = 0; r < t->rows(); ++r) decode_row(t->format->id, t->data + r * t->row_bytes(), v.data() + r * t->row(), t->row());
        return {floats(v)};
    }
    Mat shape(const std::string& name, const Tensor*& t) {
        t = file_.find(name);
        if (!t) return {};
        need(t->row() % 32 == 0, name + " has rows that are not a multiple of 32");
        Mat m;
        m.f = t->format;
        m.n0 = U(t->row());
        m.n1 = U(t->shape.size() > 1 ? t->shape[1] : 1);
        m.row = row_words(*m.f, m.n0);
        m.step = m.row * m.n1;
        most_in_ = (std::max)(most_in_, m.n0);
        return m;
    }
    // Two matrices of a gated feed-forward. Of one kind and size they share a buffer, so that one program can read both.
    // only: these experts' rows, in this order. where: as in store().
    Twin mats(const std::string& first, const std::string& second, Mat& a, Mat& b, const std::vector<U>* only = nullptr, int where = -1) {
        const Tensor *ta = nullptr, *tb = nullptr;
        a = shape(first, ta);
        b = shape(second, tb);
        const size_t bytes = ta ? size_t(only ? only->size() * a.n1 : ta->rows()) * a.row * 4 : 0, apart = (bytes + dev_.alignment() - 1) / dev_.alignment() * dev_.alignment();
        if (!ta || !tb || a.f != b.f || a.n0 != b.n0 || a.n1 != b.n1 || ta->rows() != tb->rows() || apart + bytes > (size_t(1) << 31)) {
            a = mat(first, only, where);
            b = mat(second, only, where);
            return {};
        }
        const int whole = store(apart + bytes, true, of_experts(first), where);
        a.buf = dev_.part(whole, 0, bytes);
        b.buf = dev_.part(whole, apart, bytes);
        fill(a, *ta, only);
        fill(b, *tb, only);
        return {whole, U(apart / 4)};
    }
    Mat mat(const std::string& name, const std::vector<U>* only = nullptr, int where = -1) {
        const Tensor* t = nullptr;
        Mat m = shape(name, t);
        if (!t) return {};
        m.buf = store(size_t(only ? only->size() * m.n1 : t->rows()) * m.row * 4, true, of_experts(name), where);
        fill(m, *t, only);
        return m;
    }
    void fill(const Mat& m, const Tensor& tensor, const std::vector<U>* only = nullptr) {
        const auto* t = &tensor;
        const uint64_t rows = only ? uint64_t(only->size()) * m.n1 : t->rows();
        if (dev_.soft) {   // the processor reads the matrix where the file holds it: nothing is repacked for a card
            dev_.soft->weights(m.buf, int(m.f->id), t->data, size_t(t->row_bytes()), rows, m.n0, m.n1, only ? only->data() : nullptr, only ? only->size() : 0);
            return;
        }
        dev_.load(m.buf, size_t(m.row) * 4, size_t(rows), [f = m.f, n0 = m.n0, n1 = m.n1, words = size_t(m.row), t, some = only ? *only : std::vector<U>()](void* to, size_t first, size_t count) {
            for (size_t r = first; r < first + count; ++r) {
                const uint64_t from = some.empty() ? r : uint64_t(some[r / n1]) * n1 + r % n1;
                align_row(*f, t->data + from * t->row_bytes(), static_cast<U*>(to) + (r - first) * words, n0);
            }
        });
    }

    // Published Qwen4 files keep some matrices of a layer in one tensor, one below the other. Each gets its own name here and stays
    // where it is in the file.
    void take_apart() {
        const auto halve = [&](const std::string& whole, const std::string& upper, const std::string& lower, uint64_t below) {
            const auto found = file_.tensors.find(whole);
            if (found == file_.tensors.end()) return;
            const Tensor both = found->second;
            need(both.shape.size() == 2 && below && below < both.rows(), "cannot take " + whole + " apart");
            Tensor a = both, b = both;
            a.name = upper; b.name = lower;
            a.shape[1] = both.rows() - below; b.shape[1] = below;
            b.data += a.rows() * both.row_bytes();
            file_.tensors.erase(found);
            need(file_.tensors.emplace(upper, a).second && file_.tensors.emplace(lower, b).second, whole + " is in the file twice");
        };
        const auto lanes = uint64_t(file_.number(key("hyper_connection.count"), 0));
        std::vector<std::string> names;   // what is in the file, not the layers it claims: a damaged one may claim billions
        for (const auto& [name, t] : file_.tensors) names.push_back(name);
        for (const auto& name : names) {
            const auto dot = name.find('.', 4);
            if (name.compare(0, 4, "blk.") || dot == std::string::npos) continue;
            const std::string at = name.substr(0, dot + 1), part = name.substr(dot + 1);
            if (part == "hc_attn_down_inject.weight") halve(name, at + "hc_attn_down.weight", at + "hc_attn_inject.weight", lanes);
            else if (part == "hc_ffn_down_inject.weight") halve(name, at + "hc_ffn_down.weight", at + "hc_ffn_inject.weight", lanes);
            else if (part == "ssm_beta_alpha.weight") halve(name, at + "ssm_beta.weight", at + "ssm_alpha.weight", file_.get(name).rows() / 2);
            else if (part == "attn_qkv_gate.weight") halve(name, at + "attn_qkv.weight", at + "attn_gate.weight", file_.get(at + "ssm_out.weight").row());   // as wide as what the gate multiplies
        }
    }
    void load(U want, size_t keep) {
        width = U(file_.number(key("embedding_length"), 0));
        layers = U(file_.number(key("block_count"), 0));
        need(width && layers, "the file does not give its sizes");
        // A layer that only drafts stands last and is counted with the others.
        while (layers > 1 && file_.has(key("nextn_predict_layers")) && file_.tensors.count("blk." + std::to_string(layers - 1) + ".nextn.eh_proj.weight")) --layers;
        take_apart();
        const U trained = U(file_.number(key("context_length"), 4096));
        context = (std::min)(want, trained) & ~7u;
        need(dev_.free_bytes > keep, "the card has no free memory");
        budget_ = size_t(dev_.free_bytes) - keep;
        embed_ = &file_.get("token_embd.weight");
        // A row is decoded block by block, so the width must also be whole blocks of the table's format.
        need(embed_->row() == width && embed_->format && width % embed_->format->block == 0, "token_embd.weight does not have the width the file states");
        vocab = U(embed_->rows());
        if (const auto* head = file_.find("output.weight"); quick_head) begin_copy(head ? *head : *embed_);
        const size_t whole = size_t(embed_->rows() * embed_->row_bytes());   // a few hundred MB: asked for at once, not a row at a time
        if (whole <= size_t(1) << 30) ahead_ = std::async(std::launch::async, [this, whole] { ask({embed_->data}, whole); });
        eps_ = float(file_.number(key("attention.layer_norm_rms_epsilon"), file_.number(key("attention.layer_norm_epsilon"), 1e-5)));
        embed_scale_ = fam_.gemma ? std::sqrt(float(width)) : 1.0f;
        logit_scale_ = float(file_.number(key("logit_scale"), 1));
        experts_ = U(file_.number(key("expert_count"), 0));
        used_ = U(file_.number(key("expert_used_count"), 0));
        sigmoid_ = U(file_.number(key("expert_gating_func"), fam_.single ? 2 : 1)) == 2;
        if (fam_.hyper) streams = U(file_.number(key("hyper_connection.count"), 0));
        need(streams && streams <= 16, "unusual number of streams");
        top_ = U(file_.number(key("attention.indexer.top_k"), 0));
        pick_heads_ = U(file_.number(key("attention.indexer.head_count"), 0));
        pick_dim_ = U(file_.number(key("attention.indexer.key_length"), 0));
        renorm_ = arch == "deepseek2" || fam_.single ? U(file_.number(key("expert_weights_norm"), 0)) : 1;
        expert_scale_ = float(file_.number(key("expert_weights_scale"), 1));
        if (expert_scale_ == 0) expert_scale_ = 1;
        need(experts_ <= 512 && used_ <= 16, "too many experts");
        const auto scaling = file_.word(key("rope.scaling.type"), "none");
        need(scaling == "none" || scaling == "linear" || scaling.empty(), "position scaling " + scaling + " is not supported yet");

        const std::vector<float> zero(16, 0.0f);
        none_ = floats(zero);
        const auto books = grid_bytes();
        grids_ = store(books.size() * 4, false);   // every program gets them at binding 4; the decoders of IQ1 to IQ3 read them
        dev_.upload(grids_, books.data(), books.size() * 4);
        std::map<std::pair<double, U>, int> rates;
        for (U d = 0; d < 3; ++d) sections_[d] = U(file_.layer(key("rope.dimension_sections"), d, 0));
        if (const auto* factors = file_.find("rope_freqs.weight")) need(factors->format && factors->format->id == Q::F32, "rope_freqs.weight is not of 32 bits");
        const auto rate = [&](double base, double scale, U turned) {
            const auto id = std::make_pair(base * 1024 + scale, turned);
            if (rates.count(id)) return rates[id];
            std::vector<double> r(turned / 2);
            const auto* factors = file_.find("rope_freqs.weight");
            for (U i = 0; i < turned / 2; ++i) {
                r[i] = scale * std::pow(base, -2.0 * i / turned);
                if (factors && i < factors->row()) r[i] /= at<float>(factors->data + 4 * i);
            }
            std::vector<float> wave(size_t(context) * turned);
            for (U pos = 0; pos < context; ++pos) for (U i = 0; i < turned / 2; ++i) {
                wave[(size_t(pos) * (turned / 2) + i) * 2] = float(std::cos(pos * r[i]));
                wave[(size_t(pos) * (turned / 2) + i) * 2 + 1] = float(std::sin(pos * r[i]));
            }
            rates[id] = floats(wave);
            if (sections_[1] && sections_[2]) turns_.push_back({rates[id], std::move(wave)});
            return rates[id];
        };

        // What must be on the card comes first: the context, then working memory. Weights take what is left.
        const U window = U(file_.number(key("attention.sliding_window"), 0));
        const double base = file_.number(key("rope.freq_base"), 10000), local = file_.number(key("rope.freq_base_swa"), 10000);
        const double scale = scaling == "linear" ? 1.0 / file_.number(key("rope.scaling.factor"), 1) : 1.0;
        const bool compressed = file_.find("blk.0.attn_kv_a_mqa.weight") != nullptr;
        // Every expert's weights are decoded once a chunk, so a small one costs time: 2,048 words of Qwen4 IQ3_XXS took
        // 2.36 s read 256 at a time, 1.64 s by 1,024 and 1.51 s by 2,048 (MEASURED, RTX 3090, 2026-12-23); 64,000 words 21.7 s by 1,024
        // and 20.6 by 2,048, for 1 GiB more of the card (2026-12-25).
        if (experts_) chunk = MOST_WORDS;
        if (asked_) chunk = (std::min)(asked_, MOST_WORDS);
        U widest = width, most_heads = 1, widest_att = 0, smallest = 0, largest = 0;   // blocks of chosen cells
        net_.resize(layers);
        for (U il = 0; il < layers; ++il) {
            auto& l = net_[il];
            const auto part = [&](const char* p) { return "blk." + std::to_string(il) + "." + p; };
            l.recurrent = file_.find(part("attn_qkv.weight")) || file_.find(part("ssm_in.weight"));
            l.feeds = !fam_.single || (!l.recurrent && !file_.find(part("attn_q.weight")));
            widest = (std::max)(widest, U(file_.layer(key("feed_forward_length"), il, 0)));
            if (l.recurrent) {
                taps_ = U(file_.number(key("ssm.conv_kernel"), 0)); deep_ = U(file_.number(key("ssm.state_size"), 0));
                rheads_ = U(file_.number(key("ssm.time_step_rank"), 0)); rgroups_ = U(file_.number(key("ssm.group_count"), 0));
                const U inner = U(file_.number(key("ssm.inner_size"), 0));
                need(taps_ > 1 && deep_ == 128 && rheads_ && rgroups_ && inner % rheads_ == 0 && rheads_ % rgroups_ == 0, "unusual recurrent layer");
                rwide_ = inner / rheads_;
                channels_ = inner + 2 * rgroups_ * deep_;
                const size_t state = size_t(rheads_) * rwide_ * deep_ * 4, before = size_t(taps_ - 1) * channels_ * 4;
                l.state = store(state, false); l.before = store(before, false);
                carried_.push_back({l.state, state}); carried_.push_back({l.before, before});
                continue;
            }
            if (fam_.single && l.feeds) continue;
            l.heads = U(file_.layer(key("attention.head_count"), il, 1));
            l.kv_heads = U(file_.layer(key("attention.head_count_kv"), il, l.heads));
            need(l.heads && l.kv_heads && l.heads <= 1024 && l.heads % l.kv_heads == 0, "unusual number of attention heads");
            l.dk = U(file_.number(key("attention.key_length"), width / l.heads));
            l.dv = U(file_.number(key("attention.value_length"), width / l.heads));
            const U turned = U(file_.number(key("rope.dimension_count"), l.dk));
            l.turned = fam_.single ? 0 : compressed ? turned : (std::min)(turned, l.dk);
            const bool narrow = fam_.period && window && il % fam_.period != fam_.period - 1;
            l.window = narrow ? window : 0;
            l.turns = !(fam_.still && !narrow);
            l.rate = rate(narrow && fam_.gemma ? local : base, narrow && fam_.gemma ? 1.0 : scale, (std::max)(l.turned, 2u));
            l.rows = context;
            if (narrow && window + chunk + 1536 < context) {
                l.ring = l.rows = window + chunk + 1536;
                slack_ = 1536;
            }
            need(l.dk % 8 == 0 && l.dv % 8 == 0 && l.dk <= 1024, "unusual attention width");
            const auto held = [&](U d) { return size_t(l.rows) * l.kv_heads * (small ? d + d / 8 : 2 * d); };
            need(!small || (l.dk % 32 == 0 && l.dv % 32 == 0), "unusual attention width for a context in 8 bits");
            l.kc = store(held(l.dk), false);
            l.vc = store(held(l.dv), false);
            most_heads = (std::max)(most_heads, l.heads);
            widest_att = (std::max)(widest_att, l.heads * (std::max)(l.dk, l.dv));
            l.gated = file_.find(part("attn_q.weight")) && file_.get(part("attn_q.weight")).rows() == 2ull * l.heads * l.dk;
            if (l.gated) widest = (std::max)(widest, 2 * l.heads * l.dk);
            l.ratio = U(file_.layer(key("attention.compress_ratios"), il, 0));
            need(!l.ratio || !fam_.hyper || file_.find(part("indexer.k_proj.weight")), "incomplete choice of cells");
            // Up to top_ + ratio - 1 words every cell is taken, so a shorter context needs none of this.
            if (l.ratio && file_.find(part("indexer.k_proj.weight")) && context > top_ + l.ratio - 1) {
                need(top_ && pick_heads_ && pick_heads_ <= 16 && pick_dim_ % 32 == 0 && pick_dim_ <= 512 && l.turned <= pick_dim_ && l.ratio <= 64, "unusual choice of cells");
                l.blocks = store(size_t(up(context, l.ratio)) * pick_dim_ * 4, false);
                const size_t open = size_t((std::max)(l.ratio - 1, 1u)) * pick_dim_ * 4;
                l.open = store(open, false);
                carried_.push_back({l.open, open});
                smallest = smallest ? (std::min)(smallest, l.ratio) : l.ratio;
                largest = (std::max)(largest, l.ratio);
            }
        }
        const U expert = U(file_.number(key("expert_feed_forward_length"), 0));
        widest = (std::max)({widest, expert * (std::max)(used_, U(file_.number(key("expert_shared_count"), 0))), width * used_,
                             U(file_.number(key("expert_shared_feed_forward_length"), 0)), channels_ + 2 * rwide_ * rheads_});
        if (compressed) widest_att = (std::max)(widest_att, most_heads * U(file_.number(key("attention.key_length_mla"), 0)));
        widest_att = (std::max)({widest_att, width * streams, pick_heads_ * pick_dim_});
        widest_ = widest = (std::max)(widest, widest_att);
        if (experts_ && !asked_) {   // The working memory grows with the chunk: a model that would then spill off the card reads fewer at once.
            size_t each = 4 * (2 * width * streams + width + 6 * widest_att + 3 * widest), needs = on_card + (size_t(48) << 22);
            if (coop_) each += 4 * (widest + (fam_.hyper ? width * streams : 0)) / 2;   // xh_, and the halves behind n_
            for (const auto& [name, t] : file_.tensors) if (name != "per_layer_token_embd.weight" && t.format) needs += size_t(t.rows() * t.row_bytes());
            // The most only where a drafter and the lists of a long text still find room beside it.
            if (needs + chunk * each + (size_t(3) << 30) > budget_) chunk = 1024;
            if (needs + chunk * each > budget_) chunk = 256;
        }
        const size_t T = chunk;
        x_ = room(T * width * streams); n_ = room(T * width * streams + (coop_ && fam_.hyper ? T * width * streams / 2 : 0)); y_ = room(T * width);
        if (fam_.hyper) { in_ = room(T * width); inj_ = room(T * streams); sg_ = room(T); }
        if (largest) {
            ik_ = room(T * pick_dim_); iw_ = room((T + largest) * pick_dim_); iq_ = room(T * pick_heads_ * pick_dim_); iqn_ = room(T * pick_heads_ * pick_dim_);
            bs_ = room(T * up(context, smallest)); pick_ = room(T * 4); list_ = rooms(top_ + largest);
            lists_ = room(T * size_t(top_ + largest));   // the cells of every word of a read
        }
        q_ = room(T * widest_att); y_big_ = room(T * widest_att); k_ = room(T * widest_att); v_ = room(T * widest_att); qh_ = room(T * widest_att); a_ = room(T * widest_att);
        g_ = room(T * widest); u_ = room(T * widest); h_ = room(T * widest);
        r_ = room((std::max)(size_t(vocab), T * (std::max)(experts_, 1u)));
        if (coop_) xh_ = room(T * widest / 2);
        ids_ = room(T * (std::max)(used_, 1u)); share_ = room(T * (std::max)(used_, 1u));
        s_floats_ = (std::max)(size_t(48) << 20, T * context);
        if (channels_) { c_ = room((T + taps_) * (channels_ + rwide_ * rheads_ + 2 * rheads_)); ab_ = room(T * 2 * rheads_); }
        s_ = room(s_floats_);
        size_t said = 0;
        for (const auto& l : net_) said = (std::max)(said, size_t(l.heads) * l.dv);
        if (fam_.hyper) word_rooms();
        runs_ = rooms(said * (std::min)(most_runs, up(context, 64)));
        s_each_floats_ = s_floats_ / s_each_.size() & ~size_t(63);
        for (size_t t = 0; t < s_each_.size(); ++t) s_each_[t] = dev_.part(s_, t * s_each_floats_ * 4, s_each_floats_ * 4);

        if (cut_ahead > 1) cut_room((std::min)(cut_ahead, Model::window));
        for_experts_ = (std::min)(left_for_experts(), experts_cap);
        away_ = away();
        if (!away_.empty()) { card_ids_ = room(T * used_); host_ids_ = room(T * used_); }
        for (U il = 0; il < layers; ++il) {
            auto& l = net_[il];
            const auto name = [&](const char* part) { return "blk." + std::to_string(il) + "." + part; };
            if (fam_.hyper) {
                hyper_parts(l.into_attn, name("hc_attn_"), true);
                hyper_parts(l.into_ffn, name("hc_ffn_"), true);
            } else {
                l.norm = vec(name("attn_norm.weight")); l.norm_b = vec(name("attn_norm.bias"));
                need(bool(l.norm) && !l.norm_b, "layer " + std::to_string(il) + " is not an attention layer this engine knows");
                l.ffn_norm = vec(name("ffn_norm.weight"));
                // The same name means a norm after attention in some families and the one before the feed-forward in others.
                (fam_.gemma ? l.after_attn : l.ffn_norm ? l.after_attn : l.ffn_norm) = vec(name("post_attention_norm.weight"));
                need(fam_.gemma || !l.after_attn, "unexpected norm after attention");
                l.after_ffn = vec(name("post_ffw_norm.weight"));
            }
            if (l.recurrent) recurrent_parts(l, name);
            if (l.recurrent || (fam_.single && l.feeds)) { if (l.feeds) feed_parts(l, name); continue; }
            l.qnorm = vec(name("attn_q_norm.weight")); l.knorm = vec(name("attn_k_norm.weight"));
            if (l.qnorm) need(file_.get(name("attn_q_norm.weight")).rows() == 1, "a norm per head is not supported yet");
            l.o = mat(name("attn_output.weight")); l.ob = vec(name("attn_output.bias"));
            if (compressed) {
                l.kva = mat(name("attn_kv_a_mqa.weight")); l.kv_norm = vec(name("attn_kv_a_norm.weight"));
                l.qa = mat(name("attn_q_a.weight")); l.qa_norm = vec(name("attn_q_a_norm.weight")); l.qbm = mat(name("attn_q_b.weight"));
                if (!l.qa) l.q = mat(name("attn_q.weight"));
                l.kbm = mat(name("attn_k_b.weight")); l.vbm = mat(name("attn_v_b.weight"));
                need(l.kva && l.kv_norm && l.kbm && l.vbm && (l.q || (l.qa && l.qbm)), "incomplete compressed attention");
            } else {
                l.q = mat(name("attn_q.weight")); l.k = mat(name("attn_k.weight")); l.v = mat(name("attn_v.weight"));
                l.qb = vec(name("attn_q.bias")); l.kb = vec(name("attn_k.bias")); l.vb = vec(name("attn_v.bias"));
                need(l.q && l.k && l.v, "layer " + std::to_string(il) + " is not an attention layer this engine knows");
            }
            need(bool(l.o), "layer without an attention output");
            const auto is = [&](const Mat& m, size_t n0, size_t n1) { return !m || (m.n0 == n0 && m.n1 == n1); };
            const bool sized = compressed ? is(l.o, l.o.n0, width) && l.o.n0 == size_t(l.heads) * l.vbm.n1 && l.kva.n0 == width && l.kva.n1 <= widest_att
                    && size_t(l.heads) * l.kbm.n1 <= widest_att && l.o.n0 <= widest_ && (l.q ? l.q.n0 == width && l.q.n1 <= widest_att : l.qa.n0 == width && l.qa.n1 <= widest_ && l.qbm.n0 == l.qa.n1 && l.qbm.n1 <= widest_att)
                : is(l.q, width, size_t(l.heads) * l.dk * (l.gated ? 2 : 1)) && is(l.k, width, size_t(l.kv_heads) * l.dk) && is(l.v, width, size_t(l.kv_heads) * l.dv) && is(l.o, size_t(l.heads) * l.dv, width);
            need(sized, "the attention of layer " + std::to_string(il) + " does not have the sizes the file states");
            if (l.blocks >= 0) {
                l.pick_k = mat(name("indexer.k_proj.weight")); l.pick_q = mat(name("indexer.q_proj.weight"));
                l.pick_knorm = vec(name("indexer.k_norm.weight")); l.pick_qnorm = vec(name("indexer.q_norm.weight"));
                need(l.pick_k && l.pick_q && l.pick_knorm && l.pick_qnorm && l.pick_k.n1 == pick_dim_ && l.pick_q.n1 == pick_heads_ * pick_dim_,
                     "incomplete choice of cells");
            }
            if (l.feeds) feed_parts(l, name);
        }
        const Layer* first = nullptr;
        for (const auto& l : net_) if (l.heads && !first) first = &l;
        need(first || fam_.hyper, "no attention layer");   // The first layers of a hybrid can all be recurrent.
        const float per_head = !first ? 1 : arch == "gemma3" && layers == 62 ? float(width) / first->heads
            : compressed ? float(file_.number(key("attention.key_length_mla"), 1)) : float(first->dk);
        att_scale_ = 1.0f / std::sqrt(per_head);
        out_norm_ = vec("output_norm.weight"); out_norm_b_ = vec("output_norm.bias");
        if (fam_.hyper) hyper_parts(out_hc_, "output_hc_", false);
        out_ = mat(file_.find("output.weight") ? "output.weight" : "token_embd.weight");
        out_b_ = vec("output.bias");
        need(fam_.hyper || out_norm_, "the file has no output norm");
        need(out_.n1 == vocab, "the output does not match the vocabulary");
        need(file_.number(key("expert_group_count"), 1) <= 1, "expert groups are not supported yet");
        logits_.resize(vocab);
        if (fam_.hyper) word_tables();
        words_.assign(context, 0);
        dev_.loaded();
        copy_head();
        lap(load_s[0]);
        go_back(-1);
        spilled_ = off_card > 0;
        weigh();
        lap(load_s[1]);
        warm();
        lap(load_s[2]);
    }
    void hyper_parts(Hyper& h, const std::string& part, bool writes) {
        h.norm = vec(part + "norm.weight");
        h.down = mat(part + "down.weight"); h.up = mat(part + "up.weight");
        if (writes) h.inject = mat(part + "inject.weight");
        need(h.norm && h.down && h.up && h.down.n0 == width * streams && h.up.n1 == width * streams && h.up.n0 == h.down.n1 &&
             (!writes || (h.inject && h.inject.n0 == width * streams && h.inject.n1 == streams)), "incomplete hyper-connection " + part);
    }
    // Before the weights, like all working memory: weights that do not fit the card can go to system memory, this cannot.
    void word_rooms() {
        const U at = U(file_.number(key("ple.layers"), layers));
        if (at >= layers) return;
        auto& p = ple_;
        p.at = int(at);
        p.grams = U(file_.number(key("ple.ngram_size"), 0)); p.per = U(file_.number(key("ple.heads_per_ngram"), 0));
        p.taps = U(file_.number(key("ple.conv_kernel"), 0)); p.apart = p.grams; p.eos = U(file_.number(key("ple.eos_token_id"), 0));
        need(p.grams >= 2 && p.grams <= 8 && p.per && p.per <= 64 && p.taps >= 1 && p.taps <= 16, "unusual word tables");
        p.mult = whole_numbers(file_, key("ple.layer_multipliers"));
        p.offset = whole_numbers(file_, key("ple.head_offsets"));
        p.size = whole_numbers(file_, key("ple.head_vocab_sizes"));
        const U heads = (p.grams - 1) * p.per;
        need(p.mult.size() >= p.grams && p.offset.size() >= heads && p.size.size() >= heads, "incomplete word tables");
        p.table = file_.find("per_layer_token_embd.weight");
        need(p.table, "the file has no word table (per_layer_token_embd.weight): name the file that has it with --tables");
        for (U h = 0; h < heads; ++h) need(p.size[h] && p.size[h] <= p.table->rows() && p.offset[h] <= p.table->rows() - p.size[h], "the word table is too short");
        const U wide = heads * U(p.table->row()), all = width * streams;
        const size_t held = size_t((p.taps - 1) * p.apart) * all * 4;
        p.hist = store((std::max)(held, size_t(16)), false);
        carried_.push_back({p.hist, (std::max)(held, size_t(16))});
        p.e = room(size_t(chunk) * wide);
        p.z = room(size_t(chunk + (p.taps - 1) * p.apart) * all);
    }
    void word_tables() {
        auto& p = ple_;
        if (p.at < 0) return;
        const auto name = [&](const char* part) { return "blk." + std::to_string(p.at) + "." + part; };
        const U wide = (p.grams - 1) * p.per * U(p.table->row()), all = width * streams;
        p.key = mat(name("ple_key.weight")); p.value = mat(name("ple_value.weight"));
        p.nkey = vec(name("ple_norm_key.weight")); p.nquery = vec(name("ple_norm_query.weight")); p.nconv = vec(name("ple_norm_conv.weight"));
        p.conv = vec(name("ple_conv1d.weight"));
        need(p.key && p.value && p.nkey && p.nquery && p.nconv && p.conv && p.key.n0 == wide && p.value.n0 == wide && p.key.n1 == all && p.value.n1 == width,
             "incomplete word tables");
    }
public:
    // The weights are on the card, so the file's pages can leave the working set. The embedding and the word table are read for
    // every word and stay. Takes a second for a large model.
    void give_back_pages() const {
        if (dev_.soft) return;   // the pages are the weights the processor reads
        for (const auto& [name, t] : file_.tensors) if (t.format && &t != embed_ && &t != ple_.table) give_back(t);
    }
    // For timing long contexts without reading them: every stored key, value and block key becomes noise. Answers are nonsense after.
    void noise() {
        std::mt19937 dice(1);
        std::vector<uint32_t> words;
        const auto fill = [&](int buf, size_t n, auto&& word) {
            words.resize(n);
            for (size_t i = 0; i < n; ++i) words[i] = word(i);
            dev_.upload(buf, words.data(), n * 4);
        };
        const auto two = [&](uint32_t) { const uint32_t r = dice(); return (r & 0x83ff83ff) | 0x20002000; };   // halves of about 0.01
        for (const auto& l : net_) {
            if (l.kc >= 0) for (const auto& [buf, d] : {std::pair<int, U>{l.kc, l.dk}, std::pair<int, U>{l.vc, l.dv}}) {
                const size_t row = small ? d / 32 + d / 4 : d / 2, n = size_t(l.rows) * l.kv_heads * row;
                fill(buf, n, [&](size_t i) { return !small ? two(0) : i % row < d / 32 ? bits(0.01f) : dice(); });
            }
            if (l.blocks >= 0) fill(l.blocks, size_t(up(context, l.ratio)) * pick_dim_, [&](size_t) { return bits(float(int(dice() % 2001) - 1000) * 1e-3f); });
        }
    }

private:
    // Cards build a program when it is first used, which would make the first request slow.
    void warm() {
        if (dev_.soft) {   // no programs to build: one word, for which the weights are packed. Whole reads took 95 s of a load of 108 (2026-12-26).
            const U word = 0;
            step(&word, 1, 0, true);
            go_back(-1);
            return;
        }
        gauge();
        const std::vector<U> some(chunk, 0);
        step(some.data(), (std::min)(chunk, context), 0, true);
        step(some.data(), 1, 0, true);
        // The programs that choose cells run only past a length, so one group of words and one word are read just past it too.
        U beyond = 0;
        for (const auto& l : net_) if (l.blocks >= 0) beyond = (std::max)(beyond, top_ + l.ratio);
        if (beyond) {
            const U some_of = (std::min)(chunk, beyond);
            step(some.data(), some_of, beyond - some_of, true);
            step(some.data(), 1, beyond - 1, true);
        }
        if (context > 64) program("addruns");   // only a word with more cells than a run holds needs it
        weigh_few();
        go_back(-1);
    }
    // A slow card is lost in a read of many words: the graphics part of a Ryzen 7 9800X3D (AMD) with pieces of 1,024 and 2,048 words, not
    // with 256 (MEASURED 2026-12-26, Qwen4 IQ3_XXS). Probably Windows, which takes a card away that is busy for two seconds. So the longest
    // program of a small read is timed, and a card that would need a quarter of a second for it in a full piece reads fewer words at once. A read of 32 words is the same on every card, whatever its piece.
    void gauge() {
        constexpr U few = 32;
        if (asked_ || !dev_.timestamps || context < few) return;
        const std::vector<U> some(few, 0);
        step(some.data(), few, 0, true);   // builds the programs, and finds the card asleep
        const bool was = std::exchange(profile, true);
        longest_ = 0;
        step(some.data(), few, 0, true);
        profile = was;
        spent.clear();
        const U most = chunk;
        while (chunk > few && longest_ * chunk / few > 250) chunk /= 2;
        if (chunk != most) std::fprintf(stderr, "a slow card: %.0f ms for the longest program of %u words, so a text is read %u words at a time\n", longest_, few, chunk);
    }
    // What is chosen at load has a usual way, the one that is right on an RTX 3090, and the other way is taken only when it is clearly
    // faster: by more than a tenth in the least time of rounds taken in turns. The ways give other last digits, so a choice that
    // changed from load to load changed the words of a whole session, and it did when the two were a tie or when another program
    // was busy during the load (MEASURED 2026-12-24: one load of eight chose the head by lanes and wrote other replies). Near the
    // line, a few rounds more are taken, not a guess. So the words depend on the build and the card, not on the load.
    static constexpr double clearly = 1.10, near_low = 1.05, near_high = 1.15;
    static bool other_is_clearly_faster(double usual, double other) { return other * clearly < usual; }
    static bool near_the_line(double usual, double other) { return other * near_low < usual && !(other * near_high < usual); }
    // Is a word faster with its rows spread over many lanes? It gains most on small matrices, and many other steps change with it, so
    // whole words are timed: the experts' matrix alone was so nearly a tie that the choice changed from load to load. A card that was idle
    // or is busy with something else needs a while until its times mean anything, so it is asked until neither best time falls any more.
    void weigh_few() {
        if (baseline) {   // by what the card can do, not by its clock
            few_ = lanes_ && dev_.storage16 && dev_.max_lanes >= 256 && force_few != 0;
            return;
        }
        if (!lanes_ || !dev_.timestamps || !dev_.storage16 || dev_.max_lanes < 256) return;
        int pauses = 0;
        const auto better = [&](bool& way, bool usual, const auto& timed) {
            std::array<double, 2> best{1e9, 1e9};
            const auto round = [&] {
                bool fell = false;
                for (int with = 0; with < 2; ++with) {
                    way = with != 0;
                    forget_ready();   // written down the other way
                    const double took = timed();
                    fell = fell || took < 0.99 * best[with];
                    best[with] = (std::min)(best[with], took);
                }
                return fell;
            };
            for (int again = 0, level = 0; again < 60 && (again < 6 || level < 5); ++again) level = round() ? 0 : level + 1;
            for (int more = 0; more < 12 && near_the_line(best[usual], best[!usual]); ++more) round();
            // The usual way is not given up on one stretch of time: one load's took 16 ms in every round, where it takes 5.3 to 5.7
            // in all others, while the other way ran as always (MEASURED 2026-12-25). So it gets pauses and further rounds first.
            for (pauses = 0; pauses < 10 && other_is_clearly_faster(best[usual], best[!usual]); ++pauses) {
                std::this_thread::sleep_for(std::chrono::milliseconds(200));
                round();
            }
            way = other_is_clearly_faster(best[usual], best[!usual]) ? !usual : usual;
            forget_ready();
            return best;
        };
        few_ms = better(few_, true, [&] {
            const U word = 0;
            const double before = card_ms;
            const auto t0 = std::chrono::steady_clock::now();
            step(&word, 1, 0, true);
            return card_ms > before ? card_ms - before : std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        });
        few_pauses = pauses;
        if (force_few >= 0) few_ = force_few != 0;
        const bool bytes = std::exchange(int_inputs, false);   // the head in bytes has one way only: strip_ is still timed for the rest
        if (few_ && out_.n1 <= vocab) strip_ms = better(strip_, false, [&] {   // which leaves only large matrices to the ways of before
            dev_.begin();
            dev_.mark();
            for (int i = 0; i < 4; ++i) mul(out_, n_, r_, 1);
            dev_.mark();
            dev_.finish();
            return dev_.times_ms.empty() ? 0.0 : dev_.times_ms[0];
        });
        int_inputs = bytes;
        work_ = 0;
        card_ms = record_ms = 0;
    }
    // Sharing decoded weights between inputs saves work, but it reads more inputs at a time than a small cache holds. Which of the
    // two matters more depends on the card, so both ways are timed on a matrix of this model.
    void weigh() {
        // The same matrix of every layer in turn, as in a real step: one that is read again and again lies in the card's cache. Of
        // the experts if there are any, because most products have their size.
        std::vector<const Mat*> all;
        for (const auto& l : net_) if (l.xup) all.push_back(&l.xup);
        if (all.empty()) for (const auto& l : net_) if (l.upm) all.push_back(&l.upm);
        if (baseline) {   // the ways an RTX 3090 takes for Qwen4, wherever the card has them
            strip_ = lanes_;
            shape_ = coop_ ? 2 : 0;
            alone_ = false;
            return;
        }
        if (all.empty() || !dev_.timestamps) return;
        const Mat& m = *all[0];
        const auto timed = [&](U T, U times) {   // Several in one go: a single short program tells more about the card's clock.
            dev_.begin();
            dev_.mark();
            for (U i = 0; i < times; ++i) mul(*all[i % all.size()], n_, h_, T);
            dev_.mark();
            dev_.finish();
            return dev_.times_ms.empty() ? 0.0 : dev_.times_ms[0];
        };
        const auto better = [&](bool& way, U T) {   // Is it clearly faster with it than without? Without is the usual way.
            double best[2] = {1e9, 1e9};
            const auto round = [&] {
                for (int with = 0; with < 2; ++with) {
                    way = with != 0;
                    best[with] = (std::min)(best[with], timed(T, 20));
                }
            };
            for (int again = 0; again < 4; ++again) round();
            for (int more = 0; more < 12 && near_the_line(best[0], best[1]); ++more) round();
            for (int pause = 0; pause < 10 && other_is_clearly_faster(best[0], best[1]); ++pause) {   // as in weigh_few
                std::this_thread::sleep_for(std::chrono::milliseconds(200));
                round();
            }
            way = other_is_clearly_faster(best[0], best[1]);
        };
        // A card that has rested runs slowly at first, and would make the first way look bad.
        for (double ms = 0; ms < 40;) ms += (std::max)(timed(1, 20), 0.1);
        if (lanes_) better(strip_, 1);
        // With experts, the matrix timed below is an expert's, which these shapes never multiply, and the choice differed
        // from load to load. half_ is taken: the fastest for Qwen4's dense matrices as the model runs them (MEASURED, RTX 3090).
        if (coop_ && experts_) shape_ = 2;
        else if (coop_) {
            std::array<double, 4> best{1e9, 1e9, 1e9, 1e9};   // half_ (2) is the usual shape, as with experts
            const auto wide_shapes = [](const auto& d) { return d.max_lanes >= 512 && d.shared_bytes >= 47104; };
            const auto round = [&] {
                for (int s = 0; s < 4; ++s) {
                    if (s % 2 && !wide_shapes(dev_)) continue;
                    shape_ = s;
                    halved_ = {}; bytes_hold_.clear();
                    dev_.begin();
                    dev_.mark();
                    mul(m, n_, h_, chunk);
                    dev_.mark();
                    dev_.finish();
                    if (!dev_.times_ms.empty()) best[s] = (std::min)(best[s], dev_.times_ms[0]);
                }
            };
            const auto least = [&] { return int(std::min_element(best.begin(), best.end()) - best.begin()); };
            for (int again = 0; again < 4; ++again) round();
            for (int more = 0; more < 12 && near_the_line(best[2], best[least()]); ++more) round();
            shape_ = other_is_clearly_faster(best[2], best[least()]) ? least() : 2;
            halved_ = {}; bytes_hold_.clear();
        }
        if (!coop_) better(alone_, 16);
        work_ = 0;
    }
    // A feed-forward against the working memory: from the model's width to a width of its own, for so many experts at once, and back.
    bool feeds_fit(const Mat& gate, const Mat& upm, const Mat& down, size_t at_once) const {
        return upm.n0 == width && upm.n1 * at_once <= widest_ && (!gate || (gate.n0 == width && gate.n1 == upm.n1)) && down.n0 == upm.n1 && down.n1 == width;
    }
    template <class Name> void feed_parts(Layer& l, const Name& name) {
        l.router = mat(name("ffn_gate_inp.weight"));
        if (l.router) {
            l.pick_bias = vec(name("exp_probs_b.bias"));
            expert_parts(l, name);
            l.stwin = mats(name("ffn_gate_shexp.weight"), name("ffn_up_shexp.weight"), l.sgate, l.sup); l.sdown = mat(name("ffn_down_shexp.weight"));
            l.sweigh = mat(name("ffn_gate_inp_shexp.weight"));
            need(bool(l.sup) == bool(l.sdown), "incomplete shared expert");
            need(!l.sweigh || (l.sup && l.sweigh.n1 == 1), "a gate of the shared expert of a kind this engine does not know");
            need(used_ && used_ <= experts_ && l.router.n1 == experts_, "the number of experts does not match their router");
            for (const char* part : {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"})
                if (const auto* t = file_.find(name(part))) need(t->shape.size() == 3 && t->shape[2] == experts_, name(part) + " does not hold the experts the file speaks of");
            need(l.xup && l.xdown && (l.xgate || fam_.single) && !file_.find(name("ffn_latent_down.weight")), "experts of a kind this engine does not know");
            need(l.router.n0 == width && feeds_fit(l.xgate, l.xup, l.xdown, used_) && (!l.sup || feeds_fit(l.sgate, l.sup, l.sdown, 1)), "the experts do not have the sizes the file states");
        } else {
            l.twin = mats(name("ffn_gate.weight"), name("ffn_up.weight"), l.gate, l.upm); l.down = mat(name("ffn_down.weight"));
            need(l.upm && l.down && (l.gate || fam_.single) && !file_.find(name("ffn_up.bias")), "feed-forward of a kind this engine does not know");
            need(feeds_fit(l.gate, l.upm, l.down, 1), "the feed-forward does not have the sizes the file states");
        }
    }
    template <class Name> void expert_parts(Layer& l, const Name& name) {
        const auto gate = name("ffn_gate_exps.weight"), upm = name("ffn_up_exps.weight"), down = name("ffn_down_exps.weight");
        std::vector<U> here, there;
        const size_t il = size_t(&l - net_.data());
        if (!away_.empty() && file_.find(down)) for (U e = 0; e < experts_; ++e) (away_[il * experts_ + e] ? there : here).push_back(e);
        if (here.empty() || there.empty()) {
            const int where = away_.empty() ? -1 : there.empty() ? 0 : 1;
            l.xtwin = mats(gate, upm, l.xgate, l.xup, nullptr, where); l.xdown = mat(down, nullptr, where);
            return;
        }
        l.kept = U(here.size());
        l.xtwin = mats(gate, upm, l.xgate, l.xup, &here, 0); l.xdown = mat(down, &here, 0);
        l.ftwin = mats(gate, upm, l.fgate, l.fup, &there, 1); l.fdown = mat(down, &there, 1);
        l.lies.resize(experts_);
        for (U i = 0; i < here.size(); ++i) l.lies[here[i]] = i;
        for (U i = 0; i < there.size(); ++i) l.lies[there[i]] = 0x80000000u | i;
        l.table = store(size_t(experts_) * 4, false);
        dev_.upload(l.table, l.lies.data(), l.lies.size() * 4);
    }
    template <class Name> void recurrent_parts(Layer& l, const Name& name) {
        const bool delta = file_.find(name("attn_qkv.weight")) != nullptr;
        l.mixed = mat(name(delta ? "attn_qkv.weight" : "ssm_in.weight"));
        l.o = mat(name("ssm_out.weight"));
        l.taps = vec(name("ssm_conv1d.weight")); l.taps_b = vec(name("ssm_conv1d.bias"));
        l.rnorm = vec(name("ssm_norm.weight"));
        std::vector<float> fixed;
        for (const char* part : {"ssm_dt.bias", "ssm_a", "ssm_d"}) {
            const auto* t = file_.find(name(part));
            if (!t && delta && part[4] == 'd') continue;
            need(t && t->format->id == Q::F32 && t->row() * t->rows() == rheads_, "incomplete recurrent layer");
            for (U i = 0; i < rheads_; ++i) fixed.push_back(at<float>(t->data + 4 * i));
        }
        l.fixed = {floats(fixed)};
        if (delta) { l.zgate = mat(name("attn_gate.weight")); l.alpha = mat(name("ssm_alpha.weight")); l.beta = mat(name("ssm_beta.weight")); }
        need(l.mixed && l.o && l.taps && l.rnorm && (!delta || (l.zgate && l.alpha && l.beta)), "incomplete recurrent layer");
    }

    // -------------------------------------------------------------------------------------------- dispatches
    using Push = std::array<U, 16>;
    static Push ops(std::array<U, 8> u, std::array<float, 8> f = {}) {
        Push p{};
        for (int i = 0; i < 8; ++i) { p[i] = u[i]; p[8 + i] = bits(f[i]); }
        return p;
    }
    std::vector<std::string> marked_;
    void mark(const std::string& name) {
        if (!profile || marked_.size() > 4000) return;
        dev_.mark();
        marked_.push_back(name);
    }
    void start() { dev_.begin(); marked_.clear(); if (profile) dev_.mark(); }
    void settle() {
        for (size_t i = 0; i < marked_.size() && i < dev_.times_ms.size(); ++i) { auto& s = spent[marked_[i]]; s.first += dev_.times_ms[i]; ++s.second; longest_ = (std::max)(longest_, dev_.times_ms[i]); }
        marked_.clear();
    }
    // A recorded word is gathered first and then put down rank by rank: a rank holds the programs that need only what earlier ranks
    // made. They run side by side, and one wait separates two ranks. What a program needs is read from its code.
    struct Job { int id; std::array<int, 6> b; Push p; U gx, gy, gz, rank; };
    std::vector<std::array<uint8_t, 6>> uses_;   // by program: what it does with each buffer it binds, 1 reads, 2 writes
    std::vector<Job> jobs_;
    size_t settled_ = 0;            // jobs with a rank
    U ranks_ = 0;                   // of the step recorded last
    int late_ = -1;                 // from this rank on a step needs the word tables' rows. -1: it has none
    struct Used { size_t from, to; U wrote, read; };   // the first rank after the jobs that write these bytes, and that read them
    std::vector<std::vector<Used>> used_bytes_;       // by whole buffer
    void send(const std::string& any_input, const std::array<int, 6>& b, const Push& p, U gx, U gy, U gz, bool wait) {
        const bool brief = p[14] && programs::all().count("h" + any_input);   // a program of its own for inputs in half precision
        std::string name = brief ? "h" + any_input : any_input;
        // Several sums a lane: neighbours split them. The lanes of a row must be as many as the sums, 16 at most: more than 8 groups of 32.
        if (split_sums_ && p[0] / 32 > 8 && programs::all().count("t" + name)) name = "t" + name;
        const int id = program(name);
        if (long_) for (int i = 0; i < 6; ++i) if ((uses_[size_t(id)][i] & 2) && dev_.range(b[i])[0] == dev_.range(n_)[0]) long_ = 0;
        for (int i = 0; i < 6 && !short_.empty(); ++i) if (uses_[size_t(id)][i] & 2) short_.erase(dev_.range(b[i])[0]);
        for (int i = 0; i < 6 && !bytes_hold_.empty(); ++i) if (uses_[size_t(id)][i] & 2)
            std::erase_if(bytes_hold_, [&](const auto& held) { return dev_.range(held.first)[0] == dev_.range(b[i])[0]; });
        if (!straight_) {
            dev_.run(id, b, p, gx, gy, gz, wait || profile);
            mark(name);
        }
        else jobs_.push_back({id, b, p, gx, gy, gz, 0});
        if (wait || profile) { halved_ = {}; rank(); }
    }
    void rank() {   // for the jobs since the last call, which are known not to need each other
        // Parts of one buffer that share no bytes do not wait for each other: the words of a window have a part each.
        const auto each = [&](const auto& what) {
            for (size_t j = settled_; j < jobs_.size(); ++j) for (int i = 0; i < 6; ++i)
                if (const U use = uses_[size_t(jobs_[j].id)][i]) {
                    const auto [buf, from, to] = dev_.range(jobs_[j].b[i]);
                    if (buf >= used_bytes_.size()) used_bytes_.resize(buf + 1);
                    what(used_bytes_[buf], from, to, use);
                }
        };
        U at = 0;
        each([&](const std::vector<Used>& all, size_t from, size_t to, U use) {
            for (const auto& u : all) if (u.from < to && from < u.to) at = (std::max)(at, use & 2 ? (std::max)(u.wrote, u.read) : u.wrote);
        });
        each([&](std::vector<Used>& all, size_t from, size_t to, U use) {
            auto u = std::find_if(all.begin(), all.end(), [&](const Used& x) { return x.from == from && x.to == to; });
            if (u == all.end()) u = all.insert(all.end(), {from, to, 0, 0});
            if (use & 1) u->read = (std::max)(u->read, at + 1);
            if (use & 2) u->wrote = at + 1;
        });
        for (; settled_ < jobs_.size(); ++settled_) jobs_[settled_].rank = at;
        ranks_ = (std::max)(ranks_, at + 1);
    }
    void put_down() {
        rank();
        std::stable_sort(jobs_.begin(), jobs_.end(), [](const Job& a, const Job& b) { return a.rank < b.rank; });
        bool whole = late_ < 0;
        // Stretches of jobs that the last step of this size had too come from what is kept with the card: see kept.hpp.
        size_t cut = jobs_.size();   // where the second part of the step begins, if it has one
        if (!whole) for (cut = 0; cut < jobs_.size() && int(jobs_[cut].rank) < late_; ++cut) {}
        stretches_.begin(dev_, (std::min)(size_t(ready_.T), size_t(8)), !profile && !watcher);
        const auto one = [&](const Job& job, bool wait) { dev_.run(job.id, job.b, job.p, job.gx, job.gy, job.gz, wait); };
        stretches_.put(dev_, jobs_, 0, cut, one);
        if (cut < jobs_.size()) {
            dev_.part();
            ready_.rows = dev_.take_input(ple_.e, size_t(ready_.T) * (ple_.grams - 1) * ple_.per * ple_.table->row() * 4);
            dev_.inputs_taken();
            stretches_.put(dev_, jobs_, cut, jobs_.size(), one);
        }
        stretches_.end();
        forget();
    }
    Stretches<Job> stretches_;
    void drop_kept() {   // when they are too many. Only while nothing flies; a step that waits to be launched uses them, so it goes too
        dev_.forget_kept();
        forget_ready();
        ++Ahead::stats().dropped;
    }
public:
    const Stretches<Job>& stretches() const { return stretches_; }
private:
    void forget() {
        jobs_.clear();
        settled_ = 0;
        for (auto& all : used_bytes_) all.clear();
    }
    size_t floats_in(int b) const { const auto r = dev_.range(b); return (r[2] - r[1]) / 4; }
    void go(const std::string& name, std::array<int, 4> b, const Push& p, U gx, U gy = 1, U gz = 1, bool wait = true) {
        // The file gives the lengths of its norms and biases; the programs take them from the model's sizes. A file whose vectors are
        // shorter than its sizes say is refused here, where both are known (ops.comp: NORM and MIX).
        if (name == "norm" && b[0] >= 0 && b[2] >= 0) {
            const size_t n = p[0], rows = p[6];
            need(size_t(p[1]) + rows * n <= floats_in(b[0]) && size_t(p[2]) + rows * n <= floats_in(b[2]), "a norm past the end of its rows");
            if (p[3] && b[1] >= 0) need(size_t(p[5]) + ((p[7] ? size_t(p[7]) - 1 : 0) + 1) * n <= floats_in(b[1]), "a norm in the file is shorter than the model's sizes say");
        }
        else if (name == "mix" && b[0] >= 0 && b[2] >= 0) {
            const size_t n = p[0];
            need(size_t(p[1]) + n <= floats_in(b[0]) && size_t(p[3]) + n <= floats_in(b[2]), "a sum past the end of its rows");
            if (p[4] >> 8 && b[1] >= 0) need(size_t(p[2]) + (p[5] ? (std::min)(size_t(p[5]), n) : n) <= floats_in(b[1]), "a vector in the file is shorter than the model's sizes say");
        }
        send(name, {b[0], b[1] < 0 ? none_ : b[1], b[2] < 0 ? none_ : b[2], b[3] < 0 ? none_ : b[3], grids_, none_}, p, gx, gy, gz, wait);
    }
    void go6(const std::string& name, std::array<int, 6> b, const Push& p, U gx, U gy, bool wait = true) {
        for (auto& each : b) if (each < 0) each = none_;
        send(name, b, p, gx, gy, 1, wait);
    }
    // split: ids are those of one place (all ones for an expert of the other, which is left out), of so many experts there.
    struct At { U x0 = 0, y0 = 0, xstep = 0, ystep = 0, share = 1, cycle = 0; int ids = -1; U experts = 0; bool split = false; };
    bool squares() const {   // on a card like the RTX 3090, where they were measured
        static const bool off = std::getenv("ISTOS_ROUTER_TILES") != nullptr;   // the way before, to compare
        return !off && shape_ == 2;
    }
    void mul(const Mat& m, int x, int y, U T, bool wait = true, At a = {}) {
        const U xs = a.xstep ? a.xstep : m.n0, ys = a.ystep ? a.ystep : m.n1;
        const bool each = a.ids >= 0 || a.cycle;
        const Push p{m.n0, m.n1, T, a.x0 / 4, a.y0, xs / 4, ys, m.row, each ? m.step : 0, a.share, a.cycle};
        // The matrices checked at load are those of attention and feed-forward. Every product is held to its buffers here as well, so
        // that a matrix nobody listed (the recurrent layers', the word tables') cannot read or write past one either.
        need(!T || (size_t(a.x0) + size_t((T - 1) / (std::max)(a.share, 1u)) * xs + m.n0 <= floats_in(x)
                    && size_t(a.y0) + size_t(T - 1) * ys + m.n1 <= floats_in(y)),
             std::string("a matrix of the file (") + m.f->name + ", " + std::to_string(m.n0) + " by " + std::to_string(m.n1) + ") does not fit the sizes the file states");
        const std::string q = m.f->name;
        work_ += double(m.n0) * m.n1 * T;
        const U groups = 128 / (std::max)(dev_.subgroup_size, 1u);
        const U experts = a.experts ? a.experts : experts_;
        // Words that may be taken back (drafts) go as single words do, or the words written would depend on the drafts.
        const bool singly = T < 4 || keeps(T) || alone_;
        // Large matrices take one word by lanes where that is faster. A window then keeps each row within a subgroup too: the same sums, the
        // same bits. Where it is not, one word goes the way of a window.
        const bool large = m.n1 > 4096 && size_t(m.row) * m.n1 > 2'000'000;
        // Counted in words, not rows, up to 8 words: 20 heads make 80 rows of 4 words, and one word must add up as several do.
        // An expert's `down` has one row of input to a row of output, but its rows are still a word's experts.
        const bool narrow = T < few_experts_ || T <= brief * (a.ids >= 0 ? (std::max)(used_, a.share) : (std::max)(a.share, a.cycle));
        // Int inputs. A large matrix, the head among them, takes it for one word too, so that one word and several say the same.
        const bool coded = m.f->id == Q::Q4_K || m.f->id == Q::Q5_K || m.f->id == Q::Q6_K || m.f->id == Q::IQ4_XS;
        // It takes 4 rows a group where the input is wide, and a card starts at most 65,535 groups a side: 262,208 words (Gemma 3 from 4B) are too many.
        const bool byte_way = int_inputs && coded && !each && a.ids < 0 && dev_.intDot && dev_.intDotPackedSignedAccelerated
                              && few_groups(m.n0 / 32, m.n1, 4, false, 128) <= 65535;
        // The same limit for the other ways that take 4 rows a group: such a head goes by lanes, or 8 rows at a time where a card has none.
        const bool vast = m.n1 > 4 * 65535, strip = strip_ || (vast && lanes_), eight = vast && !lanes_;
        if (few_ && !a.split && (each ? narrow : T < 16) && !(large && T == 1 && strip && !byte_way) && (!eight || byte_way)) {
            // The shapes that were fastest on an RTX 3090. More rows a lane read an input less often, but leave a small matrix too
            // few lanes, though from 3 words on 8 rows paid for small matrices too. Weights of 16 or 32 bits are too much to read
            // for more than one row.
            const bool heavy = m.f->bytes * 8 >= 16 * m.f->block, two = T > 1 && !each;
            const U rows = heavy ? 1 : !two ? size_t(m.n0) * m.n1 >= 4'000'000 ? 4 : 2 : size_t(m.n0) * m.n1 >= 2'000'000 || T > 2 ? 8 : 4;
            // Halves of the answers only where one word and several come through here: the other ways leave none, and the next product must
            // read the same for both.
            Push u = shorts(few_push(p), x, a.x0, xs, m.n0, each || large ? -1 : y, a.y0, ys, m.n1, T);
            if (two && large && strip) u[10] = 1;
            if (byte_way) {   // 4 rows and 128 lanes: a lane holds little, and four words share a read of the weights
                // Passes of three where they are no more than passes of four (3, 5, 6 and 9 words): a fourth word that is not there costs as
                // much as one that is.
                const U tt = T > 2 ? up(T, 3) <= up(T, 4) ? 3 : 4 : two ? 2 : 1;
                u[10] = 0;
                const U down = few_groups(m.n0 / 32, m.n1, 4, false, 128);
                if (T == 1) go("int_" + q, {m.buf, x, y, -1}, u, 1, down, 1, wait);
                else {
                    u = made_bytes(x, u, a.x0, xs, m.n0, (T - 1) / (std::max)(a.share, 1u) + 1);
                    go("intx" + std::to_string(tt) + "_" + q, {m.buf, bytes_of_[x], y, -1}, u, up(T, tt), down, 1, wait);
                }
            }
            else go("few" + std::to_string(rows) + (two ? "x2_" : "_") + q, {m.buf, x, y, a.ids}, u, two ? up(T, 2) : T, few_groups(m.n0 / 32, m.n1, rows, two && large && strip), 1, wait);
            leaves(y, u);
        }
        // Experts' rows of a window of up to 8 words go as one word's do, below: the grouped programs round in another way.
        else if (a.ids >= 0 && T >= 32 && T > brief * used_ && coop_) {   // T rows of answers, from a.share rows of them to a word of input
            const Push u = shorten(x, p, a.x0, xs, m.n0, T / a.share);
            go("halfgroup_" + q, {m.buf, x == n_ && long_ ? n_ : xh_, y, a.ids}, u, up(m.n1, 64), experts, 1, wait);
        }
        else if (a.ids >= 0 && T >= 32 && T > brief * used_ && !alone_) go((lanes_ ? "sidegroup_" : "group_") + q, {m.buf, x, y, a.ids}, p, up(m.n1, lanes_ ? 2 * groups : 4), experts, 1, wait);
        else if ((each || singly) && strip) go("lane_" + q, {m.buf, x, y, a.ids}, shorts(p, x, a.x0, xs, m.n0), up(m.n1, 4 * groups), T, 1, wait);
        else if (each || singly || eight) go("step_" + q, {m.buf, x, y, a.ids}, p, up(m.n1, 8), T, 1, wait);
        else if (coop_ && T >= 16) {
            static constexpr const char* shapes[] = {"coop_", "wide_", "half_", "halfwide_"};
            const Push u = shape_ >= 2 ? shorten(x, p, a.x0, xs, m.n0, T) : p;
            go(shapes[shape_] + q, {m.buf, shape_ < 2 || (x == n_ && long_) ? x : xh_, y, -1}, u, up(m.n1, shape_ % 2 ? 128 : 64), up(T, 64), 1, wait);
        }
        else if (m.f->id == Q::F32 && T >= 64 && squares()) go("square_F32", {m.buf, x, y, -1}, p, up(m.n1, 32), up(T, 64), 1, wait);
        else if (m.f->id == Q::F32 && T >= 32) go("tile_F32", {m.buf, x, y, -1}, p, up(m.n1, 32), up(T, 32), 1, wait);
        else if (lanes_) go("side_" + q, {m.buf, x, y, -1}, p, up(m.n1, 2 * groups), up(T, 8), 1, wait);
        else go("many_" + q, {m.buf, x, y, -1}, p, up(m.n1, 4), up(T, 8), 1, wait);
    }
    // The inputs as signed bytes for the integer dot product (int inputs), made once by a program of their own for all who read them.
    Push made_bytes(int x, Push p, U x0, U xs, U n0, U rows) {
        int& to = bytes_of_[x];
        // 16 rows of 48 bytes to 32 numbers, with room to spare, for the widest matrix of the file: one buffer may be read by several
        // (GLM's h_ by an attention output of 5,120 numbers and by a feed-forward of 10,240).
        need(size_t(rows) * (n0 / 32) * 48 <= 32 * size_t(most_in_), "more inputs than their bytes have room for");
        if (!to) to = store(32 * size_t(most_in_), true);
        const std::array<U, 4> these{x0, xs, n0, rows};
        const auto at = bytes_hold_.find(x);
        if (at == bytes_hold_.end() || at->second != these) {
            // Outside recorded ranks a product started without a wait may still read the bytes of another part of this input.
            if (!straight_ && at != bytes_hold_.end()) dev_.wait();
            go("bytes", {x, to, -1, -1}, ops({rows, n0, x0, xs, p[14]}), up(n0 / 32, 64), rows);
            bytes_hold_[x] = these;
        }
        p[3] = 0;
        p[5] = n0 / 4;
        p[14] = 0;
        return p;
    }
    // The inputs in half precision: products of the same inputs, which run side by side, shorten them once.
    Push shorten(int x, Push p, U x0, U xs, U n0, U rows) {
        if (x == n_ && long_) {
            need(x0 % 4 == 0 && xs % 4 == 0, "a long read's streams at an odd place");
            p[3] = long_ - 1 + x0 / 4;
            p[5] = xs / 4;
            return p;
        }
        const std::array<U, 5> these{U(x) + 1, x0, xs, n0, rows};
        if (halved_ != these) {
            go("halve", {x, xh_, -1, -1}, ops({rows, n0, x0, xs}, {1 / 32.0f}), up(n0, 512), rows);
            halved_ = these;
        }
        p[3] = 0;
        p[5] = n0 / 4;
        return p;
    }
    // For a few words the inputs of products are read in half precision, which whoever made them left behind the full numbers. So do n_, in_
    // and h_, that products read next, and nothing else.
    static constexpr U halved_up_to = 16;   // words. Not rows: a word may be many (heads, experts), and one word must go the way that several do
    U together_ = halved_up_to;            // words of the step under way
    Push shorts(Push p, int x, U x0, U xs, U n0, int y = -1, U y0 = 0, U ys = 0, U n1 = 0, U rows = 0) const {
        const auto at = short_.find(dev_.range(x)[0]);
        if (at != short_.end() && dev_.range(x)[1] == 0 && x0 % 8 == 0 && xs % 8 == 0 && n0 % 32 == 0) p[14] = at->second + 1;
        if (const U to = room_behind(y, y0, ys, n1, rows)) p[15] = 2 * to + 1;
        return p;
    }
    U room_behind(int y, U y0, U ys, U n1, U rows) const {   // in floats, 0: no halves there
        if (!few_ || !half_inputs || y < 0 || (y != n_ && y != in_ && y != h_ && y != u_) || y0 || ys != n1 || n1 % 8 || together_ >= halved_up_to) return 0;
        const auto [whole, from, to] = dev_.range(y);
        const size_t n = size_t(rows) * n1;
        return from == 0 && n * 6 <= to ? U(n) : 0;
    }
    U streams_behind(U rows) const {   // the same for the streams of a long read, whose products take their inputs in half precision alone
        const size_t n = size_t(rows) * width;
        return coop_ && shape_ >= 2 && together_ >= halved_up_to && width % 32 == 0 && dev_.range(n_)[1] == 0 && n * 6 <= dev_.range(n_)[2] ? U(n) : 0;
    }
    void leaves(int y, const Push& p) { if (p[15]) short_[dev_.range(y)[0]] = (p[15] - 1) / 8; }
    static Push few_push(Push p, U act = 0, U second = 0, float scale = 1) { p[11] = act; p[12] = second; p[13] = bits(scale); return p; }
    U few_groups(U groups, U n1, U rows, bool within = false, U lanes = 256) const {   // as mulfew.comp divides its lanes. within: a row in one subgroup
        const U S = dev_.subgroup_size, all = lanes / S, span = within ? 1 : (std::min)(up(groups, S), all);
        U wide = S;
        while (wide > 4 && wide / 2 >= groups) wide /= 2;
        return up(n1, all / span * (S / wide) * rows);
    }
    // Whether a few words' experts of this format are multiplied in whole numbers (int_inputs): their lanes make the bytes themselves.
    bool whole_experts(const Format& f) const { return int_inputs && dev_.intDot && dev_.intDotPackedSignedAccelerated && programs::all().count(std::string("intdown_") + f.name); }
    // y = curve(gate x) * (up x) in one program, for a few inputs.
    void both(const Twin& w, const Mat& gate, int x, int y, U T, bool wait, At a = {}) {
        const Push p{gate.n0, gate.n1, T, 0, a.y0, gate.n0 / 4, gate.n1, gate.row, a.ids >= 0 ? gate.step : 0, a.share, 0};
        work_ += 2.0 * gate.n0 * gate.n1 * T;
        const bool two = T > 1 && a.ids < 0;
        const U rows = two ? 4 : size_t(gate.n0) * gate.n1 * T >= 4'000'000 ? 8 : 2;   // many experts at once fill the card, one does not
        const Push u = shorts(few_push(p, fam_.act, w.second), x, 0, gate.n0, gate.n0, y, a.y0, gate.n1, gate.n1, T);
        go((a.ids >= 0 && whole_experts(*gate.f) ? "int" : "") + std::string(a.split ? "split_" : "") + (two ? "pairx2_" : rows == 8 ? "pair8_" : "pair2_") + gate.f->name, {w.buf, x, y, a.ids}, u, two ? up(T, 2) : T, few_groups(gate.n0 / 32, gate.n1, rows), 1, wait);
        leaves(y, u);
    }
    void norm(int x, Vec w, int y, U n, U rows, bool wait = true, U x0 = 0, U y0 = 0) {
        const U to = room_behind(y, y0, n, n, rows);
        go("norm", {x, w.buf, y, -1}, ops({n, x0, y0, U(bool(w)), U(fam_.centred), 0, rows}, {eps_, 1, 0, as_float(to ? to / 2 + 1 : 0)}), (std::min)(rows, 1024u), up(rows, 1024), 1, wait);
        if (to) short_[dev_.range(y)[0]] = to / 4;
    }
    // y = curve(a) * scale, then + b * other or * b
    void mix(U count, int a, int b, int y, U kind, U curve = 0, float scale = 1, float other = 1, U repeat = 0, bool wait = true, U a0 = 0) {
        const U groups = up(count, 256);
        go("mix", {a, b, y, -1}, ops({count, a0, 0, 0, kind << 8 | curve, repeat}, {scale, other}), (std::min)(groups, 16384u), up(groups, 16384), 1, wait);
    }
    void copy(U rows, U n, int a, U a0, U as, int y, U y0, U ys, bool wait = true) {
        go("copy", {a, y, -1, -1}, ops({rows, n, a0, as, y0, ys}), up(n, 64), rows, 1, wait);
    }
    void turn(const char* name, int x, const Layer& l, int to, U T, U heads, U d, U pos, U row0, U rows, U turned, U ring, bool wait) {
        const bool stored = name[0] == 's';
        go(stored && small ? "store8" : name, {x, l.rate, to, -1}, ops({T, heads, d, pos, row0, rows, turned, U(fam_.halves)}, {1.0f, as_float(ring)}),
           stored ? small ? 1 : up(d, 128) : up(d, 64), T, heads, wait);
    }
    void breathe() {   // Windows resets a card that works on one submission for too long.
        if (straight_ || work_ < slice_) return;
        const auto t0 = std::chrono::steady_clock::now();
        dev_.finish();
        settle();
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        slice_ = (std::max)(1e8, slice_ * (std::min)(4.0, (std::max)(0.25, 0.15 / (std::max)(s, 1e-4))));
        all_work_ += work_;
        work_ = 0;
        start();
    }

    // -------------------------------------------------------------------------------------------- the network
    void attend(const Layer& l, U T, U pos) {   // qh_, kc, vc -> a_
        const U last = pos + T, n = l.ring ? (std::min)(last, l.ring) : last, line = (n + 3) & ~3u, group = l.heads / l.kv_heads;
        if (T <= s_each_.size() && size_t(l.heads) * line <= s_each_floats_) { attend_few(l, T, pos); return; }
        if (lists(l, pos)) { attend_listed(l, T, pos); return; }
        const bool units = coop_ && T >= 16;
        // So many heads at a time as their scores have room for, and as one submission may work on.
        const double each = double(n) * T * (l.dk + l.dv);
        const U fit = U((std::max)(size_t(1), (std::min)({size_t(l.heads), s_floats_ / (size_t(T) * line), size_t(slice_ / each)})));
        for (U h = 0; h < l.heads; h += fit) {
            const U some = (std::min)(fit, l.heads - h);
            work_ += double(n) * T * some * (l.dk + l.dv);
            if (units) go(small ? "match8" : "match", {qh_, l.kc, s_, -1}, ops({T, n, l.dk, l.rows, h, group, pos, l.window}, {att_scale_, as_float(l.ring)}), up(n, 64), up(T, 64), some);
            else go(small ? "score8" : "score", {qh_, l.kc, s_, -1}, ops({T, n, l.dk, l.rows, h, group, pos, l.window}, {att_scale_, as_float(l.ring)}), up(n, 64), up(T, 4), some);
            if (chooses(l, T, pos)) keep_chosen(l, T, pos, some * T, n, line);
            go("soft", {s_, -1, -1, -1}, ops({some * T, n}), (std::min)(some * T, 1024u), up(some * T, 1024));
            if (units) go(small ? "take8" : "take", {s_, l.vc, a_, -1}, ops({T, n, l.dv, l.rows, h, group, l.heads}), up(l.dv, 64), up(T, 64), some);
            else go(small ? "blend8" : "blend", {s_, l.vc, a_, -1}, ops({T, n, l.dv, l.rows, h, group, l.heads}), up(l.dv, 16), up(T, 4), some);
            breathe();
        }
    }
    // Many words whose cells are chosen: each scores, weighs and blends its own list of cells and no others, with the program that a
    // written word uses, a word a layer of workgroups. Scoring every cell and dropping all but 2,051 afterwards made a document of
    // 64,862 words take 75 s to read where istos-qwen4 takes 13: the work grew with the square of the length.
    bool lists(const Layer& l, U pos) const {
        const U group = l.heads / l.kv_heads;
        // One word's runs must fit the scores' room, as attend_few asks of its own: else the old way.
        const size_t per = size_t(up(top_ + l.ratio - 1, 64)) * l.heads * (l.dv / 4 + 1) * 4;
        return listed_reads && !baseline && lanes_ && lists_ >= 0 && chooses(l, 1, pos) && l.gated && l.dk == l.dv && l.dk % 32 == 0 && l.dk <= 256 && group <= 8
            && per <= s_floats_;
    }
    void attend_listed(const Layer& l, U T, U pos) {
        const U n = top_ + l.ratio - 1, group = l.heads / l.kv_heads, wide = l.dv / 4, runs = up(n, 64), per = runs * l.heads * (wide + 1);
        const U line = top_ + l.ratio;
        go("cellsm", {bs_, pick_, lists_, -1}, ops({pos, l.ratio, (pos + T) / l.ratio, 0, line}), 1, T);
        const double each = double(n) * l.heads * (l.dk + l.dv);
        const U fit = U((std::max)(size_t(1), (std::min)({size_t(T), s_floats_ / (size_t(per) * 4), size_t(slice_ / each)})));
        static const bool by_lanes = std::getenv("ISTOS_LISTED_LANES") != nullptr;   // without the matrix units, to compare
        const bool units = coop_ && small && !by_lanes && l.dk % 64 == 0;
        const std::string chunk = units ? "listcoop" : small ? "chunkm18l" : "chunkm1l";
        for (U t = 0; t < T; t += fit) {
            const U some = (std::min)(fit, T - t);
            work_ += each * some;
            send(chunk, {qh_, l.kc, s_, l.vc, lists_, none_},
                 ops({n, l.dk, l.rows, group, pos + t, l.window, T, t}, {att_scale_, as_float(l.ring), as_float(line), as_float(per)}), runs, l.kv_heads, some, true);
            go("joinchunksm", {s_, y_big_, a_, -1}, ops({l.heads, wide, runs, l.kv_heads, t * l.heads * wide, 1, per, t * l.heads * wide}), up(l.heads * wide, 64), some);
            breathe();
        }
        gate_done_ = true;
    }
    // One token: every stored row is read once for all the query heads that share it. Where cells are chosen, only those are read.
    // The shapes are what was fastest on an AMD chip from 100 to 30,000 cells.
    // A small window's words go side by side, each with buffers of its own.
    void attend_few(const Layer& l, U T, U pos) {
        const U group = l.heads / l.kv_heads, wide = l.dv / 4, top = pos + T;
        const auto each = [&](auto&& one, bool wait = true) { for (U t = 0; t < T; ++t) one(t, wait && t + 1 == T); };
        const auto listed = [&](U t) { return chooses(l, 1, pos + t); };
        const auto cells = [&](U t) { return listed(t) ? top_ + l.ratio - 1 : l.ring ? (std::min)(pos + t + 1, l.ring) : pos + t + 1; };
        const auto runs = [&](U t) { return std::pair<U, U>{(std::max)(64u, up(cells(t), most_runs)), up(cells(t), (std::max)(64u, up(cells(t), most_runs)))}; };
        const std::string small_ = small ? "18" : "1";
        // Whether the window's words go in one launch of each program (below): then their lists are made in one too.
        const bool chunked = !baseline && lanes_ && l.gated && l.dk == l.dv && l.dk % 32 == 0 && l.dk <= 256 && group <= 8
            && size_t(up(l.blocks >= 0 ? (std::min)(l.rows, top_ + l.ratio - 1) : l.rows, 64)) * l.heads * (l.dv + 4) <= s_each_floats_;
        const bool together = chunked && window_together && T > 1 && !l.ring && (listed(0) ? lists_ >= 0 : !listed(T - 1));
        if (!together && T > 1 && listed(T - 1)) each([&](U t, bool wait) {   // one word's list is made where its blocks are chosen
            const U now = pos + t + 1;
            if (listed(t)) go("cells", {bs_, pick_, list_[t], -1}, ops({now / l.ratio, l.ratio, now % l.ratio, t * (top / l.ratio), t}), 1, 1, 1, wait);
            else if (wait) fence();
        });
        // Gated layers: score, softmax and blend a run of 64 cells in one program, the runs and the gate in a second. The answers
        // of a layer's runs lie where its scores would, so their room must hold the most cells a word can take. It changes the last
        // digits, so --baseline goes the way below.
        const U most = l.blocks >= 0 ? (std::min)(l.rows, top_ + l.ratio - 1) : l.rows;
        if (!baseline && lanes_ && l.gated && l.dk == l.dv && l.dk % 32 == 0 && l.dk <= 256 && group <= 8
            && size_t(up(most, 64)) * l.heads * (l.dv + 4) <= s_each_floats_) {
            // A window's words in one launch of each program, a word a layer of workgroups, where every word lists its cells or
            // none does: a launch a word made 120 small launches of a window of four, of which each filled little of the card.
            // A word's sums are those of its own launch: a run of cells past a word's own counts for nothing in it.
            if (together) {
                const bool all = listed(0);
                const U n = cells(T - 1), runs = up(n, 64), each_word = U(s_each_floats_ / 4), line = top_ + l.ratio;
                work_ += double(n) * l.heads * (l.dk + l.dv) * T;
                if (all) go("cellsm", {bs_, pick_, lists_, -1}, ops({pos, l.ratio, top / l.ratio, 0, line}), 1, T);
                send(std::string("chunkm") + small_ + (all ? "l" : ""), {qh_, l.kc, s_, l.vc, all ? lists_ : none_, none_},
                     ops({n, l.dk, l.rows, group, pos, l.window, T, 0}, {att_scale_, as_float(l.ring), as_float(line), as_float(each_word)}), runs, l.kv_heads, T, true);
                go("joinchunksm", {s_, y_big_, a_, -1}, ops({l.heads, wide, runs, l.kv_heads, 0, 1, each_word, 0}), up(l.heads * wide, 64), T);
                gate_done_ = true;
                breathe();
                return;
            }
            each([&](U t, bool wait) {
                const U n = cells(t);
                work_ += double(n) * l.heads * (l.dk + l.dv);
                go6("chunk" + small_ + (listed(t) ? "l" : ""), {qh_, l.kc, s_each_[t], l.vc, listed(t) ? list_[t] : -1, -1},
                    ops({n, l.dk, l.rows, group, pos + t, l.window, T, t}, {att_scale_, as_float(l.ring)}), up(n, 64), l.kv_heads, wait);
            });
            each([&](U t, bool wait) {
                go("joinchunks", {s_each_[t], y_big_, a_each(l, t), -1}, ops({l.heads, wide, up(cells(t), 64), l.kv_heads, t * l.heads * wide, 1}),
                   up(l.heads * wide, 64), 1, 1, wait);
            });
            gate_done_ = true;
            breathe();
            return;
        }
        each([&](U t, bool wait) {
            const U n = cells(t);
            work_ += double(n) * l.heads * (l.dk + l.dv);
            // Few cells make few workgroups, too few to fill a card. Then each takes fewer query heads and a key is read again, from
            // the cache. With many cells a workgroup takes up to 32 heads and each key is read once.
            const bool split = few_ && n <= 8192;
            const U down = (std::max)(up(group, 32), (std::min)(up(group, 4), up(split ? 1024 : 16, up(n, split ? 8 : 64)))), span = (std::min)(32u, up(up(group, down), 4) * 4);
            go("score" + small_ + (split ? "s" : "") + (listed(t) ? "l" : ""), {qh_, l.kc, s_each_[t], listed(t) ? list_[t] : -1},
               ops({n, l.dk, l.rows, group, pos + t, l.window, span}, {att_scale_, as_float(l.ring), as_float(T), as_float(t)}), up(n, split ? 8 : 64), up(group, span), l.kv_heads, wait);
        });
        each([&](U t, bool wait) { go("soft", {s_each_[t], -1, -1, -1}, ops({l.heads, cells(t)}), l.heads, 1, 1, wait); });
        // A workgroup blends a run of cells in 16 columns, short enough to stay in the cache. The runs' sums are added after.
        const U cols = wide >= 16 ? 16 : 8, heads = few_ ? 4 : up(group, 4) * 4;
        each([&](U t, bool wait) {
            const auto [run, count] = runs(t);
            go("blend" + small_ + (listed(t) ? "l" : ""), {s_each_[t], l.vc, count > 1 ? runs_[t] : a_each(l, t), listed(t) ? list_[t] : -1},
               ops({cells(t), l.dv, l.rows, group, run, count, cols, heads}), up(wide, cols) * up(group, heads), count, l.kv_heads, wait);
        });
        if (l.gated && T == 1 && runs(0).second > 1) {   // one word's gate goes into the sum of its runs
            go("addgate", {runs_[0], y_big_, a_each(l, 0), -1}, ops({l.heads * wide, runs(0).second}), up(l.heads * wide, 64));
            gate_done_ = true;
        } else if (runs(T - 1).second > 1) each([&](U t, bool wait) {
            if (runs(t).second > 1) go("addruns", {runs_[t], -1, a_each(l, t), -1}, ops({l.heads * wide, runs(t).second}), up(l.heads * wide, 64), 1, 1, wait);
            else if (wait) fence();
        });
        breathe();
    }
    int a_each(const Layer& l, U t) {   // where this layer's heads write what word t of a window hears
        const size_t bytes = size_t(l.heads) * l.dv * 4;
        const auto found = a_parts_.find({bytes, t});
        return found != a_parts_.end() ? found->second : a_parts_[{bytes, t}] = dev_.part(a_, t * bytes, bytes);
    }
    // Attention over chosen cells. Past top_ + ratio - 1 words a word attends to that many cells: the unfinished block, and of
    // the finished blocks those whose keys score highest, equal ones by their place. A block's key is the mean of its words' keys.
    bool chooses(const Layer& l, U T, U pos) const { return l.blocks >= 0 && pos + T > top_ + l.ratio - 1; }
    void block_keys(const Layer& l, int in, U T, U pos) {   // for the blocks that these words finish
        const U b = l.ratio, d = pick_dim_, held = pos % b, first = pos / b, done = (pos + T) / b, rest = (pos + T) % b;
        mul(l.pick_k, in, ik_, T);
        if (held) copy(held, d, l.open, 0, d, iw_, 0, d);
        copy(T, d, ik_, 0, d, iw_, held * d, d);
        if (keeps(T)) copy(held + T, d, iw_, 0, d, l.seen, 0, d, false);
        if (done > first) go("blockkeys", {iw_, l.pick_knorm.buf, l.blocks, l.rate}, ops({done - first, d, b, first, l.turned, U(fam_.halves)}, {eps_}), done - first);
        if (rest) copy(rest, d, iw_, (held + T - rest) * d, d, l.open, 0, d);
    }
    void choose(const Layer& l, int in, U T, U pos) {   // -> bs_, the blocks' scores, and pick_, each word's limit
        const U b = l.ratio, d = pick_dim_, H = pick_heads_, most = (pos + T) / b;
        work_ += double(most) * T * H * d;
        mul(l.pick_q, in, iq_, T);
        norm(iq_, l.pick_qnorm, iqn_, d, T * H);
        turn("turn", iqn_, l, iq_, T, H, d, pos, 0, T, l.turned, 0, true);
        static const bool alone = std::getenv("ISTOS_SCORE_ALONE") != nullptr;   // a word a workgroup, to compare
        if (coop_ && !alone && T >= 16 && H == 4 && d == 128) go("blockscorem", {iq_, l.blocks, bs_, -1}, ops({T, H, d, pos, b, most}), up(most, 256) * 4, up(T, 32));
        else go("blockscore", {iq_, l.blocks, bs_, -1}, ops({T, H, d, pos, b, most}), up(most, 64), T);
        go(T == 1 ? "chooselist" : "choose", {bs_, pick_, T == 1 ? list_[0] : -1, -1}, ops({most, pos, b, top_ + b - 1}), T);
        breathe();
    }
    void keep_chosen(const Layer& l, U T, U pos, U rows, U n, U line) {   // the scores of cells that were not taken
        go("chosen", {s_, bs_, pick_, -1}, ops({n, line, (pos + T) / l.ratio, T, l.ratio}), up(n, 64), rows);
    }

    // -------------------------------------------------------------------------------------------- hyper-connections
    // in_ = what a part reads: the streams of `rows` words from x_ + x0, each normalised, gated and averaged.
    // inj_ = what each stream takes of the part's answer.
    void read_streams(const Hyper& h, U rows, U x0 = 0) {
        const U C = streams, many = rows * C, narrow = h.down.n1;
        if (normed_ != &h || normed_rows_ != rows) {
            const U behind = streams_behind(many), to = behind ? behind : room_behind(n_, 0, width, width, many);
            go("norm", {x_, h.norm.buf, n_, -1}, ops({width, x0, 0, 1, 0, 0, many, C}, {eps_, 1, 0, as_float(to ? to / 2 + 1 : 0)}), (std::min)(many, 1024u), up(many, 1024));
            if (behind) long_ = behind / 2 + 1; else if (to) short_[dev_.range(n_)[0]] = to / 4;
        }
        normed_ = nullptr;
        if (h.inject) mul(h.inject, n_, inj_, rows, false);   // the same words as the next product: side by side
        if (few_ && rows < 16 && C == 4) {   // the same in two programs instead of five
            const auto small = [&](const std::string& name, const Mat& m, int x, int y, int value, U n1, U act, float scale, U tt, U each) {
                work_ += double(m.n0) * m.n1 * rows;
                const Push u = shorts(few_push({m.n0, n1, rows, 0, 0, m.n0 / 4, n1, m.row, 0, 1, 0}, act, 0, scale), x, 0, m.n0, m.n0, y, 0, n1, n1, rows);
                go6(name + m.f->name, {m.buf, x, y, -1, grids_, value}, u, up(rows, tt), few_groups(m.n0 / 32, n1, each));
                leaves(y, u);
            };
            const bool one = rows == 1;
            small(one ? "few2_" : rows == 2 ? "few4x2_" : "few8x2_", h.down, n_, h_, none_, narrow, 1, 1.0f / float(C), one ? 1 : 2, one ? 2 : rows == 2 ? 4 : 8);
            small(one ? "gate4_" : "gate4x2_", h.up, h_, in_, n_, width, 0, 1.0f / float(C), one ? 1 : 2, 1);
        } else {
            mul(h.down, n_, g_, rows);
            mix(rows * narrow, g_, -1, g_, 0, 0, 1.0f / float(C));
            mix(rows * narrow, g_, -1, h_, 0, 1);
            mul(h.up, h_, u_, rows);
            go("gather", {n_, u_, in_, -1}, ops({rows, width, C}), up(width, 64), rows);
        }
    }
    // `next` is what reads the streams after this, if that is known: its norm is then made on the way.
    void write_streams(int part, U T, const Hyper* next = nullptr) {
        const float all = 1.0f / float(streams);
        if (!next) { go("addgated", {x_, inj_, part, -1}, ops({T, width, streams}, {2, all}), up(width, 64), T, streams); return; }
        const U rows = T * streams;
        const U behind = streams_behind(rows), to = behind ? behind : room_behind(n_, 0, width, width, rows);
        go6("writenorm", {x_, next->norm.buf, n_, inj_, -1, part}, ops({width, T, streams, to ? to / 2 + 1 : 0}, {eps_, 2, all, apart_ ? 1.0f : 0.0f}), rows, 1);
        if (behind) long_ = behind / 2 + 1; else if (to) short_[dev_.range(n_)[0]] = to / 4;
        normed_ = next;
        normed_rows_ = T;
    }

    // -------------------------------------------------------------------------------------------- word tables
    // The table's rows for these words, chosen on the processor: the file stays mapped, only these rows are read.
    // Ask the system to bring these pieces of a mapped file into memory, all of them together: touched one after another,
    // each piece not yet in memory waits for the drive by itself. MEASURED on an NVMe drive with the 32,768 rows of 2,048
    // words: 3.9 s one by one, 0.28 s asked for in one call, 0.06 s in 16 calls side by side.
    static void ask(const std::vector<const uint8_t*>& pieces, size_t bytes) {
        std::vector<uintptr_t> pages;
        for (const uint8_t* p : pieces) for (uintptr_t at = uintptr_t(p) >> 12; at <= (uintptr_t(p) + bytes - 1) >> 12; ++at) pages.push_back(at);
        std::sort(pages.begin(), pages.end());
        pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
#ifdef _WIN32
        std::vector<WIN32_MEMORY_RANGE_ENTRY> runs;   // of neighbouring pages
        for (size_t i = 0, j = 0; i < pages.size(); i = j) {
            for (j = i + 1; j < pages.size() && pages[j] == pages[j - 1] + 1; ++j) {}
            runs.push_back({reinterpret_cast<void*>(pages[i] << 12), SIZE_T(j - i) << 12});
        }
        const size_t calls = (std::min)(size_t(16), runs.size() / 64 + 1);   // one for a written word's few rows
        const auto call = [&](size_t k) {
            const size_t from = runs.size() * k / calls, to = runs.size() * (k + 1) / calls;
            if (to > from) PrefetchVirtualMemory(GetCurrentProcess(), to - from, runs.data() + from, 0);   // only a hint
        };
        std::vector<std::thread> others;
        for (size_t k = 1; k < calls; ++k) others.emplace_back(call, k);
        call(0);
        for (auto& each : others) each.join();
#else
        for (const uintptr_t at : pages) madvise(reinterpret_cast<void*>(at << 12), 4096, MADV_WILLNEED);
#endif
    }
    void look_up(U T, U pos, std::vector<float>& to) {
        const auto& p = ple_;
        const U heads = (p.grams - 1) * p.per, d = U(p.table->row());
        to.resize(size_t(T) * heads * d);
        std::vector<const uint8_t*> rows(size_t(T) * heads);   // every row is named before the first is read
        for (U t = 0; t < T; ++t) {
            const U at_ = pos + t;
            uint64_t mixed = uint64_t(words_[at_]) * p.mult[0];
            bool cut = false;   // At the end of a text the word before and all older ones count as that end.
            for (U back = 1; back < p.grams; ++back) {
                cut = cut || back > at_ || words_[at_ - back] == p.eos;
                mixed ^= uint64_t(cut ? p.eos : words_[at_ - back]) * p.mult[back];
                for (U g = 0; g < p.per; ++g) {
                    const U h = (back - 1) * p.per + g;
                    const uint64_t row = mixed % p.size[h] + p.offset[h];
                    rows[size_t(t) * heads + h] = p.table->data + row * p.table->row_bytes();
                }
            }
        }
        ask(rows, p.table->row_bytes());
        for (size_t i = 0; i < rows.size(); ++i) decode_row(p.table->format->id, rows[i], to.data() + i * d, d);
    }
    void add_tables(U T) {
        const auto& p = ple_;
        if (straight_) {   // The rows come with the last rank before this one, see put_down(): what reads them runs beside it.
            rank();
            late_ = int((std::max)(ranks_, 1u)) - 1;
            const auto [buf, from, to] = dev_.range(p.e);
            if (buf >= used_bytes_.size()) used_bytes_.resize(buf + 1);
            used_bytes_[buf].push_back({from, to, U(late_), 0});
        }
        const U D = width, C = streams, all = D * C, rows = T * C, hist = (p.taps - 1) * p.apart;
        mul(p.key, p.e, k_, T);
        go("norm", {k_, p.nkey.buf, q_, -1}, ops({D, 0, 0, 1, 0, 0, rows, C}, {eps_, 1}), (std::min)(rows, 1024u), up(rows, 1024));
        mul(p.value, p.e, v_, T);
        go("norm", {x_, p.nquery.buf, n_, -1}, ops({D, 0, 0, 1, 0, 0, rows, C}, {eps_, 1}), (std::min)(rows, 1024u), up(rows, 1024));
        go("tablegate", {q_, n_, v_, u_}, ops({rows, D, C}), (std::min)(rows, 1024u), up(rows, 1024));
        if (hist) copy(hist, all, p.hist, 0, all, p.z, 0, all);
        go("norm", {u_, p.nconv.buf, p.z, -1}, ops({D, 0, hist * all, 1, 0, 0, rows, C}, {eps_, 1}), (std::min)(rows, 1024u), up(rows, 1024));
        go("tableadd", {p.z, p.conv.buf, x_, u_}, ops({all, p.taps, p.apart}), up(all, 64), T);
        if (hist) copy(hist, all, p.z, T * all, all, p.hist, 0, all);
    }
    void hyper_layer(size_t il, U T, U pos) {
        const auto& l = net_[il];
        const bool tight = few_ && (T < 16 || (coop_ && T >= few_experts_)) && !watcher && width <= 4096 && width % 4 == 0;
        if (int(il) == ple_.at) add_tables(T);
        read_streams(l.into_attn, T);
        if (l.recurrent) recur(l, in_, k_, T);
        else {
            if (l.blocks >= 0) block_keys(l, in_, T, pos);
            if (chooses(l, T, pos)) choose(l, in_, T, pos);
            attention(l, in_, k_, T, pos);
        }
        write_streams(k_, T, tight ? &l.into_ffn : nullptr);
        read_streams(l.into_ffn, T);
        const Hyper* next = !tight || int(il) + 1 == ple_.at ? nullptr : il + 1 < net_.size() ? &net_[il + 1].into_attn : &out_hc_;
        leave_apart_ = next != nullptr;
        if (l.router) experts(l, in_, v_, T, pos); else feed(l.twin, l.gate, l.upm, l.down, in_, v_, T);
        leave_apart_ = false;
        write_streams(v_, T, next);
        apart_ = false;
    }

    void attention(const Layer& l, int in, int out, U T, U pos) {
        const U H = l.heads, K = l.kv_heads;
        if (l.kva) {   // keys and values share one short vector per token
            const U full = U(file_.number(key("attention.key_length_mla"), 0)), turned = U(file_.number(key("rope.dimension_count"), 0));
            const U rest = full - turned, rank = l.dv;
            if (l.qa) { mul(l.qa, in, g_, T, false); mul(l.kva, in, k_, T); norm(g_, l.qa_norm, u_, l.qa.n1, T, false); norm_kv(l, T, rank); mul(l.qbm, u_, q_, T); }
            else { mul(l.q, in, q_, T, false); mul(l.kva, in, k_, T); norm_kv(l, T, rank); }
            // Each head's query moves into the short space, so the keys never have to be expanded. Rotated part first.
            copy(T * H, turned, q_, rest, full, h_, 0, l.dk, false);
            mul(l.kbm, q_, h_, T * H, false, {0, turned, full, l.dk, 1, H});
            copy(T, turned, k_, rank, l.kva.n1, u_, 0, l.dk, false);
            copy(T, rank, v_, 0, rank, u_, turned, l.dk);
            turn("turn", h_, l, qh_, T, H, l.dk, pos, 0, T, turned, 0, false);
            turn("store", u_, l, l.kc, T, 1, l.dk, pos, pos, l.rows, turned, 0, false);
            turn("store", v_, l, l.vc, T, 1, l.dv, pos, pos, l.rows, 0, 0, true);
            attend(l, T, pos);
            mul(l.vbm, a_, h_, T * H, true, {0, 0, rank, l.vbm.n1, 1, H});
            mul(l.o, h_, out, T);
            return;
        }
        mul(l.q, in, l.gated ? g_ : q_, T, false); mul(l.k, in, k_, T, false); mul(l.v, in, v_, T);
        if (l.qb) mix(T * H * l.dk, q_, l.qb.buf, q_, 1, 0, 1, 1, H * l.dk, false);
        if (l.kb) mix(T * K * l.dk, k_, l.kb.buf, k_, 1, 0, 1, 1, K * l.dk, false);
        if (l.vb) mix(T * K * l.dv, v_, l.vb.buf, v_, 1, 0, 1, 1, K * l.dv, false);
        if (l.qb) fence();
        int q = q_, k = k_;
        if (l.gated) {   // each head's query is followed by a gate for what that head says
            copy(T * H, l.dk, g_, 0, 2 * l.dk, q_, 0, l.dk, false);
            copy(T * H, l.dk, g_, l.dk, 2 * l.dk, y_big_, 0, l.dk);
        }
        if (l.qnorm) { norm(q_, l.qnorm, g_, l.dk, T * H, false); norm(k_, l.knorm, u_, l.dk, T * K); q = g_; k = u_; }
        const U turned = l.turns ? l.turned : 0;
        turn("turn", q, l, qh_, T, H, l.dk, pos, 0, T, turned, 0, false);
        turn("store", k, l, l.kc, T, K, l.dk, pos, pos, l.rows, turned, l.ring, false);
        turn("store", v_, l, l.vc, T, K, l.dv, pos, pos, l.rows, 0, l.ring, true);
        gate_done_ = false;
        attend(l, T, pos);
        if (l.gated && !gate_done_) mix(T * H * l.dv, y_big_, a_, a_, 2, 4);
        mul(l.o, a_, out, T);
        if (l.ob) mix(T * width, out, l.ob.buf, out, 1, 0, 1, 1, width);
    }
    void norm_kv(const Layer& l, U T, U rank) {   // the first `rank` of each row of k_
        copy(T, rank, k_, 0, l.kva.n1, h_, 0, rank);
        norm(h_, l.kv_norm, v_, rank, T);
    }
    void recur(const Layer& l, int in, int out, U T) {
        const U C = channels_, H = rheads_, inner = H * rwide_, back = taps_ - 1, keys = 2 * rgroups_ * deep_;
        const bool cut = keeps(T);
        work_ += 3.0 * T * inner * deep_;
        copy(back, C, l.before, 0, C, c_, 0, C, false);
        if (l.zgate) {
            mul(l.mixed, in, c_, T, false, {0, back * C});
            mul(l.zgate, in, g_, T, false);
            mul(l.alpha, in, ab_, T, false, {0, 0, 0, 2 * H}); mul(l.beta, in, ab_, T, true, {0, H, 0, 2 * H});
        } else {   // one product holds the gate, the convolution's input and the step sizes
            mul(l.mixed, in, h_, T);
            copy(T, inner, h_, 0, l.mixed.n1, g_, 0, inner, false);
            copy(T, C, h_, inner, l.mixed.n1, c_, back * C, C, false);
            copy(T, H, h_, inner + C, l.mixed.n1, ab_, 0, H);
        }
        int said = h_;
        if (l.zgate) {
            go6("convkeys", {c_, l.taps.buf, u_, l.taps_b.buf, l.before, cut ? l.tail : -1},
                ops({T, C, taps_, U(bool(l.taps_b)), keys, U(cut)}, {eps_ / float(deep_), 1 / std::sqrt(float(deep_))}), up(C, 128), T);
            // A long read takes eight lanes a column, which adds in another order: not in --baseline.
            const bool oct = !baseline && T >= 64 && deep_ <= 128 && dev_.subgroup_size == 32 && dev_.clustered;
            go6(oct ? "delta_oct" : dev_.subgroup_size < 32 ? "delta_narrow" : "delta", {u_, ab_, h_, l.fixed.buf, l.state, cut ? l.snap : -1},
                ops({T, H, rgroups_, rwide_, deep_, C, keys, cut ? T - 1 : 0}, {1 / std::sqrt(float(deep_))}), up(rwide_, oct ? 16 : (std::max)(4u, 128 / (std::max)(dev_.subgroup_size, 1u))), H);
            // the answers normalised and gated in one pass
            const U to = rwide_ % 4 ? 0 : room_behind(u_, 0, rwide_ * H, rwide_ * H, T);
            go("normgate", {h_, l.rnorm.buf, u_, g_}, ops({rwide_, 0, 0, U(bool(l.rnorm)), U(fam_.centred), 0, T * H}, {eps_, 1, float(fam_.said), as_float(to ? to / 2 + 1 : 0)}),
               (std::min)(T * H, 1024u), up(T * H, 1024));
            if (to) short_[dev_.range(u_)[0]] = to / 4;
            said = u_;
        } else {
            go("conv", {c_, l.taps.buf, u_, l.taps_b.buf}, ops({T, C, taps_, U(bool(l.taps_b))}), up(C, 256), T, 1, false);
            copy(back, C, c_, T * C, C, l.before, 0, C);
            go6("mamba", {u_, -1, h_, l.fixed.buf, l.state, ab_}, ops({T, H, rgroups_, rwide_, deep_, C, 0, H}), up(rwide_, 64), H);
            mix(T * inner, g_, h_, u_, 2, 1);
            go("norm", {u_, l.rnorm.buf, h_, -1}, ops({inner / rgroups_, 0, 0, 1, 0, 0, T * rgroups_, rgroups_}, {eps_, 1}), (std::min)(T * rgroups_, 1024u), up(T * rgroups_, 1024));
        }
        mul(l.o, said, out, T);
    }
    bool keeps(U T) const { return T > 1 && T <= cut_; }   // a window whose words may be taken back
    void fence() {   // what came before is waited for
        if (straight_) { rank(); halved_ = {}; bytes_hold_.clear(); }
        else mix(1, none_, -1, s_, 0);
    }
    void feed(const Twin& twin, const Mat& gate, const Mat& upm, const Mat& down, int in, int out, U T) {
        if (few_ && twin && T < 16) { both(twin, gate, in, h_, T, true); mul(down, h_, out, T); return; }
        if (gate) { mul(gate, in, g_, T, false); mul(upm, in, u_, T); mix(T * gate.n1, g_, u_, h_, 2, fam_.act); }
        else { mul(upm, in, u_, T); mix(T * upm.n1, u_, -1, h_, 0, fam_.act); }
        mul(down, h_, out, T);
    }
    void choose_experts(const Layer& l, U T) {   // r_ -> ids_, share_
        const bool quick = !l.pick_bias && (sigmoid_ || renorm_);
        go(quick ? pick_name(dev_, experts_, used_) : "pick", {r_, l.pick_bias.buf, ids_, share_}, ops({T, experts_, used_, sigmoid_, U(bool(l.pick_bias)), renorm_}, {expert_scale_}), T);
    }
    // The same for a few words, where every wait counts: the shared expert runs beside the choice of the others.
    void experts_few(const Layer& l, int in, int out, U T) {
        const U rows = T * used_;
        const bool split = l.table >= 0;
        At each; each.ids = split ? card_ids_ : ids_; each.share = used_; each.split = split;
        At other = each; other.ids = host_ids_;
        apart_ = leave_apart_ && l.sup && l.sweigh;   // whoever adds the answer to the streams adds this one with it
        At behind, last;
        if (apart_) { behind.y0 = T * width; last.y0 = 2 * T * width; }
        if (l.sup) { both(l.stwin, l.sgate, in, u_, T, false); if (l.sweigh) mul(l.sweigh, in, apart_ ? out : sg_, T, false, last); }
        mul(l.router, in, r_, T);
        if (l.sup) mul(l.sdown, u_, apart_ ? out : y_, T, false, behind);
        choose_experts(l, T);
        if (split) sort_places(l, rows);
        both(l.xtwin, l.xgate, in, h_, rows, !split, each);
        if (split) both(l.ftwin, l.fgate, in, h_, rows, true, other);
        const Mat& d = l.xdown;
        work_ += double(d.n0) * d.n1 * rows;
        // Both places' passes push the same, so each leaves its rows' halves where the next product reads them.
        const Push few = shorts(few_push({d.n0, d.n1, T, 0, 0, d.n0 / 4, d.n1, d.row, d.step, used_, 0}), h_, 0, d.n0, d.n0);
        const auto summed = [&](const Mat& w, int ids, U add) {   // add: to what the other place's experts left there
            Push u = few;
            u[10] = add;
            go6((whole_experts(*d.f) ? "int" : "") + std::string(split ? "split_down_" : "down_") + d.f->name, {w.buf, h_, out, ids, grids_, share_}, u, T, few_groups(d.n0 / 32 * used_, d.n1, 4));
        };
        summed(d, each.ids, 0);
        if (split) summed(l.fdown, other.ids, 1);
        if (apart_) return;
        if (l.sup && l.sweigh) go("addgated", {out, sg_, y_, -1}, ops({T, width, 1}, {1, 1}), up(width, 64), T);
        else if (l.sup) mix(T * width, out, y_, out, 1);
    }
    void experts(const Layer& l, int in, int out, U T, U pos) {
        const bool split = l.table >= 0;
        if (few_ && l.xtwin && (!split || l.ftwin) && (!l.sup || l.stwin) && (T <= brief || T * used_ < few_experts_) && !tally && !(watcher && watcher->sees_experts(U(&l - net_.data())))) { experts_few(l, in, out, T); return; }
        // In full precision: experts are often nearly tied, and the rounding of the matrix units would pick others.
        const bool units = coop_;
        coop_ = false;
        mul(l.router, in, r_, T);
        coop_ = units;
        choose_experts(l, T);
        if (tally) count_chosen(l, T);
        const U rows = T * used_;
        At each; each.ids = ids_; each.share = used_;
        At other = each;
        if (split) {   // each place's experts by their slots there; both write rows of their own
            sort_places(l, rows);
            each.ids = card_ids_; each.experts = l.kept; each.split = true;
            other = each; other.ids = host_ids_; other.experts = experts_ - l.kept;
        }
        const auto run = [&](const Mat& m, const Mat& second, int x, int y, bool wait) {
            mul(m, x, y, rows, wait && !split, each);
            if (split) mul(second, x, y, rows, wait, other);
        };
        if (l.xgate) { run(l.xgate, l.fgate, in, g_, false); run(l.xup, l.fup, in, u_, true); mix(rows * l.xgate.n1, g_, u_, h_, 2, fam_.act); }
        else { run(l.xup, l.fup, in, u_, true); mix(rows * l.xup.n1, u_, -1, h_, 0, fam_.act); }
        each.share = other.share = 1;
        run(l.xdown, l.fdown, h_, g_, true);
        const U il = U(&l - net_.data());
        if (watcher && watcher->sees_experts(il)) {
            std::vector<float> added(size_t(rows) * width), share(rows);
            std::vector<U> ids(rows);
            pause(g_, added);
            dev_.read(share_, share.data(), rows * 4);
            dev_.read(ids_, ids.data(), rows * 4);
            if (watcher->experts(il, ids.data(), share.data(), added.data(), T, pos)) dev_.upload(g_, added.data(), added.size() * 4);
            start();
        }
        go("merge", {g_, share_, out, -1}, ops({T, used_, width}), up(width, 64), T);
        if (!l.sup) return;
        feed(l.stwin, l.sgate, l.sup, l.sdown, in, y_, T);
        if (!l.sweigh) { mix(T * width, out, y_, out, 1); return; }
        mul(l.sweigh, in, sg_, T);
        go("addgated", {out, sg_, y_, -1}, ops({T, width, 1}, {1, 1}), up(width, 64), T);
    }

    void sort_places(const Layer& l, U chosen) {   // the chosen experts' slots in each place
        go("place", {ids_, l.table, card_ids_, host_ids_}, ops({chosen}), up(chosen, 64));
    }
    void count_chosen(const Layer& l, U T) {
        std::vector<U> ids(size_t(T) * used_);
        dev_.finish_read(ids_, ids.data(), ids.size() * 4);
        settle();
        halved_ = {}; bytes_hold_.clear();
        work_ = 0;
        tally->resize(net_.size() * experts_);
        uint32_t* to = tally->data() + size_t(&l - net_.data()) * experts_;
        for (const U id : ids) ++to[id];
        start();
    }
    void pause(int from, std::vector<float>& to) {   // Finish what was asked and read a buffer. start() goes on.
        dev_.finish_read(from, to.data(), to.size() * 4);
        settle();
        halved_ = {}; bytes_hold_.clear();
        short_.clear(); long_ = 0;
        work_ = 0;
    }
    void leave(const Layer& l, U T, U pos) {   // The end of a layer.
        const U il = U(&l - net_.data());
        if (watcher && watcher->sees_state(il)) {
            host_.resize(size_t(T) * width * streams);
            pause(x_, host_);
            if (watcher->state(il, host_.data(), T, pos)) dev_.upload(x_, host_.data(), host_.size() * 4);
            start();
        }
        breathe();
    }

    bool quick(U T) const { return !dev_.soft && T <= window && !watcher && !profile && !tally && word_ > 0 && word_ * T < slice_; }   // written down as one piece
    void step(const U* ids, U T, U pos, bool want, U rows = 1) {   // rows: the scores of so many last words
        try {
            go(ids, T, pos, want, rows);
        } catch (...) {   // The card takes work again. The state is not to be trusted: go_back() before the next text.
            if (coming_.valid()) coming_.wait();
            coming_ = {};
            following_ = 0;
            dev_.abandon();
            forget_ready();
            saved_ = 0;
            straight_ = false;
            throw;
        }
    }
    void go(const U* ids, U T, U pos, bool want, U rows) {
        const U first = watcher ? watcher->first_layer : 0;
        bool made = coming_.valid();   // read() had this step's rows made while the card worked on the step before
        if (made) coming_.get();
        made = made && coming_at_ == pos && coming_count_ == T && std::equal(ids, ids + T, words_.begin() + pos);   // not another text after a stop
        if (!made) coming_at_ = SIZE_MAX;
        std::copy_n(ids, T, words_.begin() + pos);
        saved_ = T <= cut_ ? T : 0;
        at_ = pos;
        if (want && quick(T)) { few(ids, T, pos, rows); return; }
        Parts::lap(nullptr);
        // Every stream starts as the word, so it goes over the bus once and the card copies it (n_ is free until the first layer).
        const bool once = streams > 1 && !watcher && !dev_.soft;
        if (made && !first && coming_at_ == pos && coming_words_.size() == size_t(T) * width * (once ? 1 : streams)) std::swap(host_, coming_words_);
        else { embed(ids, T, pos, host_, once); coming_at_ = SIZE_MAX; }
        Parts::lap(&Parts::embed);
        dev_.upload(once ? n_ : x_, first ? watcher->before(pos) : host_.data(), host_.size() * 4);
        Parts::lap(&Parts::upload);
        if (ple_.at >= int(first)) {
            if (coming_at_ == pos) std::swap(host_, coming_rows_);
            else look_up(T, pos, host_);
            Parts::lap(&Parts::table);
            dev_.upload(ple_.e, host_.data(), host_.size() * 4);
            Parts::lap(&Parts::upload);
        }
        coming_at_ = SIZE_MAX;
        if (following_) {
            const U next = pos + T, some = std::exchange(following_, 0);
            coming_ = std::async(std::launch::async, [this, next, some] {
                embed(words_.data() + next, some, next, coming_words_, streams > 1);
                if (ple_.at >= 0) look_up(some, next, coming_rows_);
                coming_at_ = next;
                coming_count_ = some;
            });
        }
        start();
        work_ = 0;
        const double before = all_work_;
        if (once) for (U c = 0; c < streams; ++c) copy(T, width, n_, 0, width, x_, c * width, streams * width, !c);
        network(T, pos, first);
        Parts::lap(&Parts::network);
        if (T == 1 && !first && !spilled_) word_ = all_work_ + work_ - before;
        if (!want) { dev_.finish(); settle(); Parts::lap(&Parts::rest); return; }
        make_room(rows);
        const int to = say(T, rows);
        if (few_scores_) dev_.finish_read(to, near_words_.data(), near_words_.size() * 4);
        else dev_.finish_read(to, logits_.data(), logits_.size() * 4);
        settle();
        arrived(rows);
    }
    void embed(const U* ids, U T, U pos, std::vector<float>& into, bool once = false) {   // once: a word, not each of its streams
        const U each = once ? 1 : streams;
        into.resize(size_t(T) * width * each);
        std::vector<const uint8_t*> rows(T);   // a row the card has no copy of is on the drive until a word first needs it
        for (U t = 0; t < T; ++t) {
            need(ids[t] < vocab, "token outside the vocabulary");
            rows[t] = embed_->data + ids[t] * embed_->row_bytes();
        }
        ask(rows, embed_->row_bytes());
        for (U t = 0; t < T; ++t) {
            float* to = into.data() + size_t(t) * each * width;
            decode_row(embed_->format->id, rows[t], to, width);
            if (embed_scale_ != 1) for (U i = 0; i < width; ++i) to[i] *= embed_scale_;
            if (plan_ && pos + t < plan_->row_of.size() && plan_->row_of[pos + t] >= 0) std::copy_n(plan_->rows.data() + plan_->row_of[pos + t], width, to);
            for (U c = 1; c < each; ++c) std::memcpy(to + c * width, to, width * 4);   // Every stream starts as the word.
        }
    }
    void few(const U* ids, U T, U pos, U rows) {
        if (dev_.kept() >= Keeping::most) drop_kept();
        const bool found = take_ready(T, pos, rows);
        int which = ready_.which;
        auto& ahead = Ahead::stats();
        const size_t size = (std::min)(T, U(8));
        if (!found) {
            ahead.unused += which >= 0;
            const double before = record_ms;
            which = record(0, T, pos, rows);
            ++ahead.written[size];
            ahead.written_ms[size] += record_ms - before;
        } else ++ahead.found[size];
        embed(ids, T, pos, host_);
        std::memcpy(dev_.input(ready_.state), host_.data(), host_.size() * 4);
        dev_.launch(which);
        flying_ = which;
        if (ple_.at >= 0) {   // The layers before the word tables run while rows not read before come from the drive.
            look_up(T, pos, host_);
            std::memcpy(dev_.input(ready_.rows), host_.data(), host_.size() * 4);
            dev_.follow();
        }
        ready_.which = -1;
        // While the card works, the step that will probably follow is written down: the next word, or as many guesses again if all of these
        // hold. prepare() puts another in its place.
        if (rows == T && pos + 2 * T <= context) {
            const double before = record_ms;
            record(which == 0, T, pos + T, T);
            ++ahead.ahead;
            ahead.ahead_ms += record_ms - before;
        }
        if (meanwhile) meanwhile();
        make_room(rows);
        if (few_scores_) dev_.await(near_words_.data(), near_words_.size() * 4);
        else dev_.await(logits_.data(), logits_.size() * 4);
        flying_ = -1;
        card_ms += dev_.flown_ms;
        arrived(rows);
    }
    int record(int which, U T, U pos, U rows) {   // the commands of a step, without what the words are
        const auto t0 = std::chrono::steady_clock::now();
        dev_.open(which);
        halved_ = {}; bytes_hold_.clear();
        short_.clear(); long_ = 0;
        ready_ = {which, T, pos, rows};
        ready_.state = dev_.take_input(x_, size_t(T) * width * streams * 4);
        dev_.inputs_taken();
        forget();
        ranks_ = 0;
        late_ = -1;
        straight_ = true;
        network(T, pos, 0);
        const int to = say(T, rows);
        const auto t1 = std::chrono::steady_clock::now();
        auto& ahead = Ahead::stats();
        ahead.jobs += jobs_.size();
        put_down();
        ahead.replays = stretches_.replays, ahead.keeps = stretches_.keeps, ahead.replayed_jobs = stretches_.replayed_jobs;
        const auto t2 = std::chrono::steady_clock::now();
        straight_ = false;
        dev_.close(to, size_t(rows) * (few_scores_ ? Nearest::uints : vocab) * 4);
        const auto t3 = std::chrono::steady_clock::now();
        const auto took = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        ++ahead.steps, ahead.plan_ms += took(t0, t1), ahead.down_ms += took(t1, t2), ahead.close_ms += took(t2, t3);
        record_ms += took(t0, t3);
        return which;
    }
    void make_room(U rows) {   // for what a step brings back
        logits_.resize(few_scores_ ? 0 : size_t(rows) * vocab);
        near_words_.resize(few_scores_ ? size_t(rows) * Nearest::uints : 0);
    }
    void arrived(U rows) {
        best_.resize(rows);
        for (U t = 0; t < rows; ++t) {
            if (few_scores_) best_[t].take(near_words_.data() + size_t(t) * Nearest::uints, logit_scale_);
            else best_[t].complete = false;
        }
        if (logit_scale_ != 1) for (auto& v : logits_) v *= logit_scale_;
        if (quick_check && two_pass(rows)) check_quick(rows);
    }
    // The best few of the quick head against those of the whole head, whose are used.
    void check_quick(U rows) {
        uint32_t kept = 0;
        dev_.begin();
        dev_.finish_read(short_list_, &kept, 4);
        const int to = rows > 1 ? all_ : r_;
        std::vector<U> words(size_t(rows) * Nearest::uints);
        dev_.begin();
        whole_head(to, rows);
        dev_.finish_read(best_of_scores(to, rows), words.data(), words.size() * 4);
        for (U t = 0; t < rows; ++t) {
            Nearest whole;
            whole.take(words.data() + size_t(t) * Nearest::uints, logit_scale_);
            std::map<U, float> got;
            for (const auto& s : best_[t].some) got[s.id] = s.score;
            auto best = whole.some;
            std::sort(best.begin(), best.end(), [](const auto& a, const auto& b) { return a.score > b.score; });
            if (best.size() > Nearest::most) best.resize(Nearest::most);
            size_t gone = 0;
            for (const auto& s : best) { const auto at = got.find(s.id); gone += at == got.end() || std::bit_cast<U>(at->second) != std::bit_cast<U>(s.score); }
            missed_ += gone;
            missed_top_ += !best.empty() && !got.count(best[0].id);
            incomplete_ += !whole.complete;
            best_[t] = whole;
            ++checked_;
        }
        kept_sum_ += double(kept) * rows;
        kept_most_ = (std::max)(kept_most_, double(kept));
    }
public:
    void say_quick() const {
        if (quick_check && !checked_) std::fprintf(stderr, "quick head: nothing checked (copy %d, few scores %d, few %d)\n", copy_, few_scores_, few_);
        if (checked_) std::fprintf(stderr, "quick head: %zu words, %zu of their best %u missing or other in a bit, %zu without the best one, %zu incomplete; rows multiplied exactly %.0f, most %.0f\n",
                                   checked_, missed_, unsigned(Nearest::most), missed_top_, incomplete_, kept_sum_ / double(checked_), kept_most_);
    }
private:
    int say(U T, U rows) {   // the scores after the last words -> r_, or all_ for more than one; or the best of them -> near_
        const int to = rows > 1 ? all_ : r_;
        if (fam_.hyper) read_streams(out_hc_, rows, (T - rows) * width * streams);
        else norm(x_, out_norm_, n_, width, rows, true, (T - rows) * width, 0);
        if (two_pass(rows)) quick_scores(fam_.hyper ? in_ : n_, to, rows); else mul(out_, fam_.hyper ? in_ : n_, to, rows);
        if (out_b_) mix(rows * vocab, to, out_b_.buf, to, 1, 0, 1, 1, vocab);
        return few_scores_ ? best_of_scores(to, rows) : to;
    }
    bool two_pass(size_t rows) const { return copy_ >= 0 && few_scores_ && few_ && !out_b_ && rows && rows <= 8; }
    // The whole head for the words read last, after their step: a step written ahead may have left other notes on where the inputs' halves lie.
    void whole_head(int to, U rows) {
        const int x = fam_.hyper ? in_ : n_;
        const U before = std::exchange(together_, rows);
        bytes_hold_.clear();
        short_.clear();
        if (const U halves = room_behind(x, 0, width, width, rows)) short_[dev_.range(x)[0]] = halves / 4;
        mul(out_, x, to, rows);
        bytes_hold_.clear();
        short_.clear();
        together_ = before;
    }
    void quick_scores(int x, int to, U rows) {
        const U blocks = Nearest::blocks(vocab), tt = rows > 4 ? up(rows, 3) <= up(rows, 4) ? 3 : 4 : rows;
        Push u = made_bytes(x, shorts(few_push({out_.n0, out_.n1, rows, 0, 0, out_.n0 / 4, out_.n1, out_.row, 0, 1, 0}), x, 0, out_.n0, out_.n0), 0, out_.n0, out_.n0, rows);
        const int bytes = bytes_of_[x];
        const Push g = ops({vocab, out_.n0, rows, 160});
        go("guess_length", {bytes, lengths_, short_list_, -1}, g, rows);
        go("guess" + std::to_string(tt), {copy_, bytes, to, -1}, g, up(vocab, 64), up(rows, tt));
        go("near_blocks", {to, near_high_, -1, -1}, ops({vocab, blocks, Nearest::most, 4}), blocks, rows);
        go("near_bar", {near_high_, bar_, -1, -1}, ops({vocab, blocks, Nearest::most, 4}), rows);
        go6("guess_keep", {to, bar_, lengths_, short_list_, rest_, -1}, g, up(vocab, 128), 1);
        go("listx" + std::to_string(tt) + "_Q6_K", {out_.buf, bytes, to, short_list_}, u, up(rows, tt), few_groups(out_.n0 / 32, out_.n1, 4, false, 128));
    }
    int best_of_scores(int to, U rows) {
        const U blocks = Nearest::blocks(vocab);
        const Push u = ops({vocab, blocks, Nearest::most, Nearest::uints}, {});
        go("near_blocks", {to, near_high_, -1, -1}, u, blocks, rows);
        go("near_bar", {near_high_, near_, -1, -1}, u, rows);
        go("near_take", {to, near_high_, near_, -1}, u, blocks, rows);
        return near_;
    }
    void network(U T, U pos, U first) {
        bytes_hold_.clear();
        together_ = T;
        const U count = T * width;
        for (size_t il = first; il < net_.size(); ++il) {
            const auto& l = net_[il];
            if (fam_.hyper) {
                hyper_layer(il, T, pos);
                leave(l, T, pos);
                continue;
            }
            norm(x_, l.norm, n_, width, T);
            // Working buffers: n_ holds what a part reads, y_ and v_ what it wrote.
            if (fam_.single && l.feeds) {
                if (l.router) experts(l, n_, v_, T, pos); else feed(l.twin, l.gate, l.upm, l.down, n_, v_, T);
                mix(count, x_, v_, x_, 1);
                leave(l, T, pos);
                continue;
            }
            if (l.recurrent) recur(l, n_, k_, T); else attention(l, n_, k_, T, pos);
            if (l.after_attn && fam_.gemma) { norm(k_, l.after_attn, v_, width, T); mix(count, x_, v_, x_, 1); }
            else mix(count, x_, k_, x_, 1);
            if (!l.feeds) { leave(l, T, pos); continue; }
            if (!fam_.parallel) norm(x_, l.ffn_norm, n_, width, T);
            if (l.router) experts(l, n_, v_, T, pos); else feed(l.twin, l.gate, l.upm, l.down, n_, v_, T);
            if (l.after_ffn) { norm(v_, l.after_ffn, k_, width, T); mix(count, x_, k_, x_, 1); }
            else mix(count, x_, v_, x_, 1);
            leave(l, T, pos);
        }
    }
};
}  // namespace any
