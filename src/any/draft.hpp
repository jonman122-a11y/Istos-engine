// Qwen4's drafter (its MTP layer) on the card, its cells, and the walk that checks its guesses. DRAFT.md says what it computes
// and which rules drafting keeps; tools/any/exact_draft.py is what it must agree with.
//
// It works on the model's card, on the states that a window's read left there. One pass is one submission: the cells of the words
// that held, then a chain of guesses, each picked on the card and fed to the next step from a table of the words' vectors. The
// model's commands for the next window can be written down while it runs. The card's kernels are used as model.hpp uses them;
// draft.comp has the few that are the drafter's own.
#pragma once
#include "model.hpp"

#include <numeric>

namespace any {

struct Guess { U word; float p; };

// ------------------------------------------------------------------------------------------------ the drafter
class Drafter {
public:
    static constexpr U most_rows = 8;     // positions in one step of the drafter
    static constexpr U most_guesses = 8;  // in one chain
    static constexpr U bulk_rows = 256;   // positions whose cells are made at once when a text is read
    std::vector<U> words;                 // the short list
    bool with_scores = false;             // bring the first guess's scores back, for checks
    std::vector<float> scores;            // over the list, then
    bool wide_words = false, wide_heads = false;   // as the model chose its programs for a few inputs: its wide_words() and wide_heads()

    // draft: the --draft file. model: the model's file, for the sizes, the embedding and the output rows. device: the model's.
    // What it takes of the card with its bulk, the experts and the table of the listed words, in system memory: a guess reads a few
    // experts and one row there. The rest grows with the context.
    static size_t least_room(U context) { return (size_t(264) << 20) + size_t(context) * 3300; }
    // The bulk, for a card that has room to spare.
    static size_t bulk(const File& draft, const File& model) {
        size_t all = 0;
        for (const auto& [name, t] : draft.tensors) if (name.find("_exps.") != std::string::npos) all += size_t(t.rows()) * row_words(*t.format, U(t.row())) * 4;
        const auto own = draft.meta.find("qwen4exp-mtp.shortlist");
        const auto& embed = model.get("token_embd.weight");
        return all + (own == draft.meta.end() ? size_t(embed.rows()) : own->second.numbers.size()) * size_t(embed.row()) * 2;
    }
    // list: the words to guess among, instead of the draft file's. away: the bulk goes to system memory.
    Drafter(Device& device, const File& draft, const File& model, U context, const std::vector<U>& list = {}, bool away = false)
        : words(list), dev_(device), draft_(draft), model_(model), context_(context), away_(away) {
        need(draft_.word("general.architecture") == "qwen4exp-mtp", "the draft file is not a Qwen4 drafter");
        const std::string arch = model_.word("general.architecture");
        const auto number = [&](const char* key) { return model_.number(arch + "." + key, 0); };
        embed_ = &model_.get("token_embd.weight");
        width_ = U(number("embedding_length")); streams_ = U(number("hyper_connection.count"));
        need(embed_->format && embed_->shape.size() == 2 && embed_->row() == width_ && width_ % embed_->format->block == 0,
             "token_embd.weight does not have the width the file states");
        heads_ = U(model_.layer(arch + ".attention.head_count", 0, 0)); stored_ = U(model_.layer(arch + ".attention.head_count_kv", 0, 0));
        size_ = U(number("attention.key_length"));
        experts_ = U(number("expert_count")); used_ = U(number("expert_used_count"));
        eps_ = float(number("attention.layer_norm_rms_epsilon"));
        turned_ = (std::min)(U(number("rope.dimension_count")), size_);
        need(width_ && width_ % 2 == 0 && streams_ && heads_ && stored_ && size_ % 32 == 0 && used_ && used_ <= 16 && experts_ <= 512,
             "the model is not one this drafter fits");
        lanes_ = dev_.subgroup_size == 32 || dev_.subgroup_size == 64;
        units_ = dev_.coop16 && dev_.subgroup_size == 32 && dev_.max_lanes >= 256 && dev_.shared_bytes >= 47104;   // as the model's
        dev_.reuse_descriptors(true, 16384);     // as the model sets it: what is recorded ahead keeps its sets

        hyper(into_attn_, "blk.0.hc_attn_", true);
        hyper(into_ffn_, "blk.0.hc_ffn_", true);
        hyper(out_, "nextn.hc_head_", false);
        enorm_ = vec("nextn.enorm"); hnorm_ = vec("nextn.hnorm"); e_proj_ = mat("nextn.e_proj"); h_proj_ = mat("nextn.h_proj");
        q_ = mat("blk.0.attn_q"); k_ = mat("blk.0.attn_k"); v_ = mat("blk.0.attn_v"); o_ = mat("blk.0.attn_output");
        qnorm_ = vec("blk.0.attn_q_norm"); knorm_ = vec("blk.0.attn_k_norm");
        router_ = mat("blk.0.ffn_gate_inp"); sweigh_ = mat("blk.0.ffn_gate_inp_shexp");
        xgate_ = mat("blk.0.ffn_gate_exps", away_); xup_ = mat("blk.0.ffn_up_exps", away_); xdown_ = mat("blk.0.ffn_down_exps", away_);
        sgate_ = mat("blk.0.ffn_gate_shexp"); sup_ = mat("blk.0.ffn_up_shexp"); sdown_ = mat("blk.0.ffn_down_shexp");
        need(e_proj_.n0 == width_ && h_proj_.n0 == width_ && q_.n1 == 2 * heads_ * size_ && k_.n1 == stored_ * size_, "the drafter does not fit the model");

        const auto own = draft_.meta.find("qwen4exp-mtp.shortlist");
        if (words.empty() && own == draft_.meta.end()) { words.resize(size_t(embed_->rows())); std::iota(words.begin(), words.end(), 0u); }
        else if (words.empty()) for (const double w : own->second.numbers) words.push_back(U(w));
        const auto* output = model_.find("output.weight");
        out_rows_ = rows_of(output ? *output : *embed_, words);
        dev_.loaded();

        std::vector<float> wave(size_t(context_) * turned_);
        const double base = number("rope.freq_base");
        for (U pos = 0; pos < context_; ++pos) for (U i = 0; i < turned_ / 2; ++i) {
            const double angle = pos * std::pow(base, -2.0 * i / turned_);
            wave[(size_t(pos) * (turned_ / 2) + i) * 2] = float(std::cos(angle));
            wave[(size_t(pos) * (turned_ / 2) + i) * 2 + 1] = float(std::sin(angle));
        }
        wave_ = filled(wave);
        plain_ = std::move(wave);
        for (U d = 0; d < 3; ++d) sections_[d] = U(model_.layer(arch + ".rope.dimension_sections", d, 0));
        none_ = filled(std::vector<float>(16, 0.0f));
        const size_t T = most_rows, state = size_t(streams_) * width_;
        const size_t widest = (std::max)({state, size_t(used_) * (std::max)(U(xgate_.n1), width_), size_t(heads_) * 2 * size_, size_t(sup_.n1)});
        for (int* b : {&x_, &n_, &g_, &h_, &u_, &k2_, &v2_, &qh_, &qq_, &gate_, &a_, &y_, &keys_}) *b = room(T * widest);
        runs_ = room(size_t(heads_) * size_ * most_runs);     // a position's blend by run, before the runs are added
        st_ = room(T * state); e_ = room(T * width_); em_ = room(T * width_); in_ = room(T * width_); inj_ = room(T * streams_); sg_ = room(T);
        zeros_ = filled(std::vector<float>(T * streams_, 0.0f));
        r_ = room(T * experts_); ids_ = room(T * used_); share_ = room(T * used_);
        s_ = room(T * heads_ * size_t((context_ + 3) & ~3u));
        logits_ = room(words.size()); scores_ = room(words.size());
        part_ = room(4 * most_parts); res_ = room(2 * most_guesses);
        full_ = room(size_t(most_gated) * 3); args_ = dev_.alloc_args(size_t(most_gated) * 12); card_ += size_t(most_gated) * 12;
        kc_ = dev_.alloc(size_t(context_) * stored_ * size_ * 2); vc_ = dev_.alloc(size_t(context_) * stored_ * size_ * 2);
        card_ += 2 * size_t(context_) * stored_ * size_ * 2;
        dev_.clear_request({kc_, vc_});     // a guess before its cells are made reads zeros, not what the card held
        make_table();
        if (units_) { wide_rooms(); wide_rooms(); }   // made now, so that a long read finds its memory
    }
    // As Model::give_back_pages(), for the drafter's two files.
    void give_back_pages() const {
        for (const auto& [name, t] : draft_.tensors) if (t.format) give_back(t);
        if (const auto* output = model_.find("output.weight")) give_back(*output);
    }
    // As Model::see(), and after it: under a picture every cell turns by its place in time, height and width, and a picture's cell
    // gives its row, not a word's vector. nullptr: text only. The plan must stay as it is until the next call.
    void see(const qe::hooks::ImagePlan* pictures) {
        if (pictures || plan_) {
            const auto wave = pictures ? Model::placed(plain_, context_, sections_, *pictures) : plain_;
            dev_.upload(wave_, wave.data(), wave.size() * 4);
        }
        plan_ = pictures;
    }
    std::vector<Span> cells(U count) const {   // as Model::cells()
        std::vector<Span> all;
        const size_t each = size_t(size_) * 2;
        for (const int buf : {kc_, vc_}) for (U h = 0; h < stored_; ++h) all.push_back({buf, size_t(h) * context_ * each, size_t((std::min)(count, context_)) * each});
        return all;
    }
    size_t on_card() const { return card_; }
    size_t off_card() const { return host_; }
    U context() const { return context_; }

    // The cells of positions pos..pos+count-1: at each the model's state and the word after it. States from the processor.
    void follow(const float* states, const U* next, U count, U pos) {
        need(pos + count <= context_, "the drafter's cells do not reach so far");
        const size_t state = size_t(streams_) * width_;
        for (U at = 0; at < count; at += most_rows) {
            const U T = (std::min)(most_rows, count - at);
            dev_.upload(st_, states + at * state, T * state * 4);
            const auto rows = rows_of_words(next + at, T, pos + at + 1);
            dev_.upload(e_, rows.data(), rows.size() * 4);
            dev_.begin();
            layer(st_, 0, T, pos + at, e_, 0, true);
            flush();
            dev_.finish();
        }
    }
    // The same for states that are on the card, rows row.. of the buffer `states`. All in one submission.
    void follow(int states, U row, const U* next, U count, U pos) {
        need(pos + count <= context_, "the drafter's cells do not reach so far");
        if (!count) return;
        const auto rows = rows_of_words(next, count, pos + 1);
        if (count > held_) { held_ = (std::max)(count, 512u); wb_ = room(size_t(held_) * width_); }
        dev_.upload(wb_, rows.data(), rows.size() * 4);
        const bool many = units_ && count >= 64;
        dev_.begin();
        if (many) wide_rooms();
        const U each = many ? bulk_rows : most_rows;
        for (U at = 0; at < count; at += each) layer(states, row + at, (std::min)(each, count - at), pos + at, wb_, at, true);
        if (many) wide_rooms();   // and back
        flush();
        dev_.finish();
    }

    // One submission, not waited for: the cells of positions pos..pos+count-1 as above, the last of them the newest, then up to
    // `most` guesses of the words after next[count-1], each on the drafter's own state. collect() waits for it. The card makes no
    // further guess once the product of the probabilities is under `sure`, where collect() would drop them.
    // back: the model whose last window began at `pos` and of which only `count` words hold: they are taken back in the same go.
    void launch(int states, U row, const U* next, U count, U pos, U most, float sure, const Model* back = nullptr) {
        need(count && count <= most_rows && pos + count <= context_, "the drafter's cells do not reach so far");
        const auto rows = rows_of_words(next, count, pos + 1);
        auto& told = Model::Ahead::stats();
        const Chain asked{states, row, count, pos, most, sure, dev_.kept_era(), back};
        int which = slot;
        for (size_t i = 0; i < chains_.size(); ++i) if (chains_[i].ready && chains_[i].same(asked)) which = slot + 1 + int(i);
        if (which == slot) {
            const auto t0 = std::chrono::steady_clock::now();
            chain_ = asked;
            write_down(slot, chain_, rows.size());
            ++told.chain_written;
            told.chain_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        } else { chain_ = chains_[size_t(which - slot - 1)]; ++told.chain_found; }
        for (auto& c : chains_) c.ready = false;
        asked_ = chain_.asked;
        std::memcpy(dev_.input(chain_.full), chain_.gated.data(), chain_.gated.size() * 12);
        std::memcpy(dev_.input(chain_.at), rows.data(), rows.size() * 4);
        dev_.launch(which);
    }
    // Writes the commands of a launch() that may follow while the card works on something else: up to `chains` of them, which end
    // with the next launch(). What the words are is not in the commands, so only how many of a window hold is a guess.
    static constexpr size_t chains = Device::drafter_recordings - 1;
    void expect(size_t which, int states, U row, U count, U pos, U most, float sure, const Model* back = nullptr) {
        if (which >= chains || dev_.soft || !count || count > most_rows || pos + count > context_) return;
        const auto t0 = std::chrono::steady_clock::now();
        Chain& c = chains_[which];
        c = Chain{states, row, count, pos, most, sure, dev_.kept_era(), back};
        write_down(slot + 1 + int(which), c, size_t(count) * width_);
        c.ready = true;
        Model::Ahead::stats().chain_ahead_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

private:
    struct Chain {   // the commands of a launch(), written down
        int states = -1;
        U row = 0, count = 0, pos = 0, most = 0;
        float sure = 0;
        size_t era = 0;     // of the stretches it replays: once those are dropped it is worth nothing
        const Model* back = nullptr;
        U asked = 0;
        size_t at = 0, full = 0;
        std::vector<std::array<U, 3>> gated{};
        bool ready = false;
        bool same(const Chain& o) const { return states == o.states && row == o.row && count == o.count && pos == o.pos && most == o.most && sure == o.sure && era == o.era && back == o.back; }
    };
    Chain chain_;
    std::array<Chain, chains> chains_;
    void write_down(int which, Chain& c, size_t floats) {
        const int states = c.states;
        const U row = c.row, count = c.count, pos = c.pos;
        const float sure = c.sure;
        asked_ = c.asked = (std::min)({c.most, most_guesses, context_ - (pos + count) + 1});
        dev_.open(which);
        c.at = dev_.take_input(e_, floats * 4);
        c.full = dev_.take_input(full_, size_t(most_gated) * 12);
        dev_.inputs_taken();
        if (c.back) c.back->taken_back(count - 1, [&](U rows, U n, int from, U a0, U as, int to, U y0, U ys) {
            go("copy", {from, to, -1, -1}, ops({rows, n, a0, as, y0, ys}), up(n, 64), rows);
        });
        layer(states, row, count, pos, e_, 0, !asked_);     // no guess wanted: the cells alone
        for (U k = 0; k < asked_; ++k) {
            head(0);
            if (!k && with_scores) copy(1, U(words.size()), logits_, 0, U(words.size()), scores_, 0, U(words.size()));
            pick(k);
            if (k + 1 == asked_) break;
            gate(k, sure * 0.999f);     // a hair under: collect() decides, and must find made what it does not drop
            go("draft_fetch", {table_, res_, em_, -1}, ops({width_, k}), up(width_ / 2, 64));
            layer(x_, 0, 1, pos + count + k, -1, 0);
        }
        end_gate();
        need(gated_.size() <= most_gated, "the drafter's chain has too many programs");
        c.gated = gated_;
        flush();
        dev_.close(res_, 8 * (std::max)(1u, asked_));
    }

public:
    // The guesses of the last launch(), while the product of their probabilities is at least `sure`.
    std::vector<Guess> collect(float sure) {
        std::vector<U> got(2 * (std::max)(1u, asked_));
        dev_.await(got.data(), got.size() * 4);
        if (with_scores && asked_) { scores.resize(words.size()); dev_.read(scores_, scores.data(), scores.size() * 4); }
        std::vector<Guess> found;
        float product = 1;
        for (U k = 0; k < asked_; ++k) {
            const float p = as_float(got[2 * k + 1]);
            product *= p;
            if (!(product >= sure) || got[2 * k] >= words.size()) break;
            found.push_back({words[got[2 * k]], p});
        }
        return found;
    }
    // One newest position, its state from the processor: its cell stays. Then up to `most` guesses.
    std::vector<Guess> guess(const float* state, U word, U pos, U most, float sure) {
        if (!most) { follow(state, &word, 1, pos); return {}; }
        dev_.upload(st_, state, size_t(streams_) * width_ * 4);
        launch(st_, 0, &word, 1, pos, most, sure);
        return collect(sure);
    }

private:
    struct Gates { Vec norm; Mat down, up, inject; };
    struct At { U x0 = 0, y0 = 0, xstep = 0, ystep = 0, share = 1, cycle = 0; int ids = -1; };
    using Push = std::array<U, 16>;
    static constexpr int slot = 2;          // the device's recording that is the drafter's
    static constexpr U most_parts = 64;     // of the list, for the pick
    static constexpr U most_runs = 64;      // of cells, for the blend of one position
    static constexpr U batch = 64;          // words of the table made at once
    static constexpr U most_gated = 1024;   // programs of a chain that its gates may call off

    Device& dev_;
    const File &draft_, &model_;
    const Tensor* embed_ = nullptr;
    U context_, width_ = 0, streams_ = 0, heads_ = 0, stored_ = 0, size_ = 0, experts_ = 0, used_ = 0, turned_ = 0, asked_ = 0, held_ = 0;
    float eps_ = 1e-5f;
    bool lanes_ = false, units_ = false, bulk_ = false;
    bool away_ = false;     // the bulk is in system memory
    std::vector<int> bulk_rooms_;   // what the cells of bulk_rows positions pass through
    // Puts the wide rooms in the place of the usual ones, or back. What go() gathered keeps the rooms it was gathered with.
    void wide_rooms() {
        const size_t T = bulk_rows, state = size_t(streams_) * width_, stored = size_t(stored_) * size_;
        const std::vector<std::pair<int*, size_t>> parts{{&x_, state}, {&n_, state}, {&u_, state}, {&g_, into_attn_.down.n1}, {&h_, into_attn_.down.n1},
            {&in_, width_}, {&em_, width_}, {&inj_, streams_}, {&k2_, stored}, {&v2_, stored}, {&keys_, stored}, {&zeros_, streams_}};
        if (bulk_rooms_.empty()) for (const auto& [b, each] : parts) bulk_rooms_.push_back(b == &zeros_ ? filled(std::vector<float>(T * each, 0.0f)) : room(T * each));
        for (size_t i = 0; i < parts.size(); ++i) std::swap(*parts[i].first, bulk_rooms_[i]);
        bulk_ = !bulk_;
    }
    size_t card_ = 0, host_ = 0;
    std::map<std::string, int> prog_;
    struct Job { int id; std::array<int, 6> b; Push p; U gx, gy, gz, rank; int gated; bool gate, ready; };
    std::vector<std::array<U, 3>> gated_;          // the groups of the programs a gate may call off
    int open_ = -1, args_ = -1, full_ = -1;        // the gate that gathers; the groups the card reads, and as they are when nothing stops
    std::vector<Job> jobs_;                        // gathered by go(), written down by flush()
    Stretches<Job> stretches_;
    std::vector<std::array<uint8_t, 6>> uses_;     // by program, see uses()
    std::vector<float> plain_;     // the rotations by position
    std::array<U, 3> sections_{};
    const qe::hooks::ImagePlan* plan_ = nullptr;
    Gates into_attn_, into_ffn_, out_;
    Vec enorm_, hnorm_, qnorm_, knorm_;
    Mat e_proj_, h_proj_, q_, k_, v_, o_, router_, sweigh_, xgate_, xup_, xdown_, sgate_, sup_, sdown_, out_rows_;
    int wave_ = -1, none_ = -1, x_ = -1, n_ = -1, g_ = -1, h_ = -1, u_ = -1, k2_ = -1, v2_ = -1, qh_ = -1, qq_ = -1, gate_ = -1, a_ = -1,
        runs_ = -1, y_ = -1, keys_ = -1, st_ = -1, e_ = -1, em_ = -1, in_ = -1, inj_ = -1, sg_ = -1, zeros_ = -1, r_ = -1, ids_ = -1, share_ = -1, s_ = -1,
        logits_ = -1, scores_ = -1, part_ = -1, res_ = -1, table_ = -1, wb_ = -1, kc_ = -1, vc_ = -1;

    int room(size_t floats, bool away = false) { const size_t bytes = (std::max)(size_t(16), floats) * 4; (away ? host_ : card_) += bytes; return dev_.alloc(bytes, away); }
    int filled(const std::vector<float>& v) { const int b = room(v.size()); dev_.upload(b, v.data(), v.size() * 4); return b; }
    Vec vec(const std::string& name) {
        const auto& t = draft_.get(name + ".weight");
        std::vector<float> v(size_t(t.row() * t.rows()));
        for (uint64_t r = 0; r < t.rows(); ++r) decode_row(t.format->id, t.data + r * t.row_bytes(), v.data() + r * t.row(), t.row());
        return {filled(v)};
    }
    // A matrix of all of a tensor's rows, or of the named ones only.
    Mat rows_of(const Tensor& t, const std::vector<U>& which = {}, bool away = false) {
        need(t.format && t.row() % 32 == 0, t.name + " has rows the card cannot multiply");
        Mat m;
        m.f = t.format;
        m.n0 = U(t.row());
        const uint64_t rows = which.empty() ? t.rows() : which.size();
        m.n1 = which.empty() ? U(t.shape.size() > 1 ? t.shape[1] : 1) : U(which.size());
        m.row = row_words(*m.f, m.n0);
        m.step = m.row * m.n1;
        if (dev_.soft) {   // the processor reads the rows where the file holds them: a row of the list is a matrix of one row
            for (const U from : which) need(from < t.rows(), "a word of the short list is outside the model's vocabulary");
            m.buf = dev_.alloc((std::max)(size_t(64), size_t(rows) * m.row * 4));
            dev_.soft->weights(m.buf, int(m.f->id), t.data, size_t(t.row_bytes()), rows, m.n0, which.empty() ? m.n1 : 1, which.empty() ? nullptr : which.data(), which.size());
            return m;
        }
        for (const U from : which) need(from < t.rows(), "a word of the short list is outside the model's vocabulary");
        m.buf = room(size_t(rows) * m.row, away);
        dev_.load(m.buf, size_t(m.row) * 4, size_t(rows), [f = m.f, n0 = m.n0, words = size_t(m.row), t = &t, which](void* to, size_t first, size_t count) {
            for (size_t r = first; r < first + count; ++r) align_row(*f, t->data + (which.empty() ? r : which[r]) * t->row_bytes(), static_cast<U*>(to) + (r - first) * words, n0);
        });
        return m;
    }
    Mat mat(const std::string& name, bool away = false) { return rows_of(draft_.get(name + ".weight"), {}, away); }
    void hyper(Gates& h, const std::string& part, bool writes) {
        h.norm = vec(part + "norm");
        h.down = mat(part + "down"); h.up = mat(part + "up");
        if (writes) h.inject = mat(part + "inject");
        need(h.down.n0 == width_ * streams_ && h.up.n1 == width_ * streams_ && h.up.n0 == h.down.n1, "incomplete hyper-connection " + part);
    }
    // Their rows of the embedding, decoded. at: the position of the first, if they stand in the text; a picture's cell has its own row.
    std::vector<float> rows_of_words(const U* ids, U count, size_t at = SIZE_MAX) const {
        std::vector<float> rows(size_t(count) * width_);
        for (U t = 0; t < count; ++t) {
            need(ids[t] < embed_->rows(), "token outside the vocabulary");
            if (plan_ && at != SIZE_MAX && at + t < plan_->row_of.size() && plan_->row_of[at + t] >= 0)
                std::copy_n(plan_->rows.data() + plan_->row_of[at + t], width_, rows.data() + size_t(t) * width_);
            else decode_row(embed_->format->id, embed_->data + ids[t] * embed_->row_bytes(), rows.data() + size_t(t) * width_, width_);
        }
        return rows;
    }
    // What the chain takes of a guessed word, e_proj of its normed embedding, for every word of the list, in half precision:
    // it is used as it is, and a guess is only a guess.
    void make_table() {
        table_ = room(words.size() * (width_ / 2), away_);
        const int raw = room(size_t(batch) * width_), normed = room(size_t(batch) * width_), made = room(size_t(batch) * width_);
        for (size_t at = 0; at < words.size(); at += batch) {
            const U some = U((std::min)(size_t(batch), words.size() - at));
            const auto rows = rows_of_words(words.data() + at, some);
            dev_.upload(raw, rows.data(), rows.size() * 4);
            dev_.begin();
            norm(raw, enorm_, normed, width_, some);
            mul(e_proj_, normed, made, some);
            go("draft_pack", {made, table_, -1, -1}, ops({some * (width_ / 2), U(at) * (width_ / 2)}), up(some * (width_ / 2), 64));
            flush();
            dev_.finish();
        }
    }

    // -------------------------------------------------------------------------------------------- dispatches, as model.hpp's
    static Push ops(std::array<U, 8> u, std::array<float, 8> f = {}) {
        Push p{};
        for (int i = 0; i < 8; ++i) { p[i] = u[i]; p[8 + i] = bits(f[i]); }
        return p;
    }
    void go(const std::string& name, std::array<int, 4> b, const Push& p, U gx, U gy = 1, U gz = 1) {
        auto made = prog_.find(name);
        if (made == prog_.end()) {
            const auto& code = *programs::all().at(name);
            made = prog_.emplace(name, dev_.pipeline(code)).first;
            uses_.resize((std::max)(uses_.size(), size_t(made->second) + 1));
            uses_[size_t(made->second)] = uses(code);
        }
        for (auto& each : b) if (each < 0) each = none_;
        int slot_of = -1;
        if (open_ >= 0) { slot_of = int(gated_.size()); gated_.push_back({gx, gy, gz}); }
        jobs_.push_back({made->second, {b[0], b[1], b[2], b[3], none_, none_}, p, gx, gy, gz, 0, slot_of, false, false});
    }
    // What go() gathers from here to the next gate runs only if the product of the guesses 0..k is `least` or more.
    void gate(U k, float least) {
        end_gate();
        go("draft_gate", {res_, full_, args_, -1}, ops({k, asked_, U(gated_.size())}, {least}), 1);
        jobs_.back().gate = true;
        open_ = int(jobs_.size()) - 1;
    }
    void end_gate() {
        if (open_ < 0) return;
        Job& g = jobs_[size_t(open_)];
        g.p[3] = U(gated_.size()) - g.p[2];
        g.gx = up((std::max)(3 * g.p[3], g.p[1]), 64);
        open_ = -1;
    }
    // Writes down what go() gathered, rank by rank as the model puts a recorded word down: a rank holds the programs that need only
    // what earlier ranks made, read from their code, and one wait separates two ranks.
    void flush() {
        struct Used { size_t from, to; U wrote, read; };   // the first rank after those that write these bytes, and that read them
        std::map<size_t, std::vector<Used>> used;          // by whole buffer
        for (auto& job : jobs_) {
            const auto each = [&](const auto& what) {
                for (int i = 0; i < 6; ++i) if (const U use = uses_[size_t(job.id)][i]) {
                    const auto [buf, from, to] = dev_.range(job.b[i]);
                    what(used[buf], from, to, use);
                }
                if (job.gated >= 0) { const auto [buf, from, to] = dev_.range(args_); what(used[buf], from, to, U(1)); }
            };
            each([&](const std::vector<Used>& all, size_t from, size_t to, U use) {
                for (const auto& u : all) if (u.from < to && from < u.to) job.rank = (std::max)(job.rank, use & 2 ? (std::max)(u.wrote, u.read) : u.wrote);
            });
            each([&](std::vector<Used>& all, size_t from, size_t to, U use) {
                auto u = std::find_if(all.begin(), all.end(), [&](const Used& x) { return x.from == from && x.to == to; });
                if (u == all.end()) u = all.insert(all.end(), {from, to, 0, 0});
                if (use & 1) u->read = (std::max)(u->read, job.rank + 1);
                if (use & 2) u->wrote = job.rank + 1;
            });
        }
        std::stable_sort(jobs_.begin(), jobs_.end(), [](const Job& a, const Job& b) { return a.rank < b.rank; });
        bool wrote_args = false;   // args_ready() follows the last program of a rank that holds a gate
        for (size_t j = 0; j < jobs_.size(); ++j) {
            wrote_args = wrote_args || jobs_[j].gate;
            if (j + 1 == jobs_.size() || jobs_[j + 1].rank != jobs_[j].rank) { jobs_[j].ready = wrote_args; wrote_args = false; }
        }
        // What the last piece of this many jobs had too comes from the stretches kept with the card (kept.hpp).
        stretches_.begin(dev_, jobs_.size(), dev_.recording_ahead());
        stretches_.put(dev_, jobs_, 0, jobs_.size(), [&](const Job& job, bool wait) {
            if (job.gated < 0) dev_.run(job.id, job.b, job.p, job.gx, job.gy, job.gz, wait);
            else dev_.run_indirect(job.id, job.b, job.p, args_, size_t(job.gated) * 12, wait);
            if (job.ready) dev_.args_ready();
        });
        stretches_.end();
        jobs_.clear();
        gated_.clear();
    }
    void mul(const Mat& m, int x, int y, U T, At a = {}) {
        const U xs = a.xstep ? a.xstep : m.n0, ys = a.ystep ? a.ystep : m.n1;
        const bool each = a.ids >= 0 || a.cycle;
        const Push p{m.n0, m.n1, T, a.x0 / 4, a.y0, xs / 4, ys, m.row, each ? m.step : 0, a.share, a.cycle};
        const std::string q = m.f->name;
        const U groups = 128 / (std::max)(dev_.subgroup_size, 1u);
        if (bulk_ && T >= 16) { go("coop_" + q, {m.buf, x, y, -1}, p, up(m.n1, 64), up(T, 64)); return; }
        if (wide_words && (each || T < 16)) {   // the model's programs for a few inputs, chosen as Model::mul() chooses them
            const bool large = m.n1 > 4096 && size_t(m.row) * m.n1 > 2'000'000;
            if (large && T == 1 && wide_heads) { go("lane_" + q, {m.buf, x, y, a.ids}, p, up(m.n1, 4 * groups), T); return; }
            const bool heavy = m.f->bytes * 8 >= 16 * m.f->block, two = T > 1 && !each;
            const U rows = heavy ? 1 : !two ? size_t(m.n0) * m.n1 >= 4'000'000 ? 4 : 2 : size_t(m.n0) * m.n1 >= 2'000'000 || T > 2 ? 8 : 4;
            const bool within = two && large && wide_heads;
            Push u = p;
            u[13] = bits(1.0f);
            if (within) u[10] = 1;
            go("few" + std::to_string(rows) + (two ? "x2_" : "_") + q, {m.buf, x, y, a.ids}, u, two ? up(T, 2) : T, few_groups(m.n0 / 32, m.n1, rows, within));
        }
        else if (each || T < 4) go("step_" + q, {m.buf, x, y, a.ids}, p, up(m.n1, 8), T);
        else if (lanes_) go("side_" + q, {m.buf, x, y, -1}, p, up(m.n1, 2 * groups), up(T, 8));
        else go("many_" + q, {m.buf, x, y, -1}, p, up(m.n1, 4), up(T, 8));
    }
    U few_groups(U groups, U n1, U rows, bool within) const {   // as Model's: how mulfew.comp divides 256 lanes
        const U S = dev_.subgroup_size, all = 256 / S, span = within ? 1 : (std::min)(up(groups, S), all);
        U wide = S;
        while (wide > 4 && wide / 2 >= groups) wide /= 2;
        return up(n1, all / span * (S / wide) * rows);
    }
    void norm(int x, Vec w, int y, U n, U rows, U repeat = 0, U x0 = 0) {
        go("norm", {x, w.buf, y, -1}, ops({n, x0, 0, 1, 0, 0, rows, repeat}, {eps_, 1}), (std::min)(rows, 1024u), up(rows, 1024));
    }
    void mix(U count, int a, int b, int y, U kind, U curve = 0, float scale = 1) {
        go("mix", {a, b, y, -1}, ops({count, 0, 0, 0, kind << 8 | curve, 0}, {scale, 1}), up(count, 256));
    }
    void copy(U rows, U n, int a, U a0, U as, int y, U y0, U ys) { go("copy", {a, y, -1, -1}, ops({rows, n, a0, as, y0, ys}), up(n, 64), rows); }
    void turn(const char* name, int x, int to, U T, U heads, U pos, U row0, U rows, U turned) {   // rows: per head where it is put
        go(name, {x, wave_, to, -1}, ops({T, heads, size_, pos, row0, rows, turned, 1}, {1.0f, 0.0f}),
           name[0] == 's' ? up(size_, 128) : up(size_, 64), T, heads);
    }
    void add_streams(int gate, int part, U T) {   // x_[stream] += 2 sigmoid(gate[stream] / C) part
        go("addgated", {x_, gate, part, -1}, ops({T, width_, streams_}, {2, 1.0f / float(streams_)}), up(width_, 64), T, streams_);
    }

    // -------------------------------------------------------------------------------------------- the layer
    void read_streams(const Gates& h, U rows, U row = 0) {   // x_, from row `row` -> in_ (and inj_)
        const U C = streams_, many = rows * C, narrow = h.down.n1;
        norm(x_, h.norm, n_, width_, many, C, row * C * width_);
        mul(h.down, n_, g_, rows);
        mix(rows * narrow, g_, -1, g_, 0, 0, 1.0f / float(C));
        mix(rows * narrow, g_, -1, h_, 0, 1);
        mul(h.up, h_, u_, rows);
        go("gather", {n_, u_, in_, -1}, ops({rows, width_, C}), up(width_, 64), rows);
        if (h.inject) mul(h.inject, n_, inj_, rows);
    }
    void head(U row) {   // x_'s row -> logits_
        read_streams(out_, 1, row);
        mul(out_rows_, in_, logits_, 1);
    }
    void pick(U k) {   // logits_ -> res_[k]: the best and its probability among the list
        const U n = U(words.size()), parts = (std::min)(most_parts, up(n, 4096));
        go("draft_pick", {logits_, part_, -1, -1}, ops({n, parts}), parts);
        go("draft_pickall", {part_, res_, -1, -1}, ops({parts, k}), 1);
    }
    // from: the states of T positions, from row `row`; e: the words after them, from row erow, or -1: em_ holds their vectors.
    // -> x_: the drafter's state after the last of them, in row 0; the cells of pos.. are written. cells: no more than those.
    void layer(int from, U row, U T, U pos, int e, U erow, bool cells = false) {
        if (e >= 0) {
            norm(e, enorm_, n_, width_, T, 0, erow * width_);
            mul(e_proj_, n_, em_, T);
        }
        norm(from, hnorm_, n_, width_ * streams_, T, 0, row * width_ * streams_);
        mul(h_proj_, n_, x_, T * streams_);
        add_streams(zeros_, em_, T);   // 2 sigmoid(0) = 1: the word, added to every stream

        read_streams(into_attn_, T);
        mul(k_, in_, k2_, T); mul(v_, in_, v2_, T);
        norm(k2_, knorm_, keys_, size_, T * stored_);
        turn("store", keys_, kc_, T, stored_, pos, pos, context_, turned_);
        turn("store", v2_, vc_, T, stored_, pos, pos, context_, 0);
        if (cells) return;
        if (T > 1) {   // only the last position goes on, in row 0
            const U last = T - 1, state = streams_ * width_;
            copy(1, state, x_, last * state, 0, x_, 0, 0);
            copy(1, width_, in_, last * width_, 0, in_, 0, 0);
            copy(1, streams_, inj_, last * streams_, 0, inj_, 0, 0);
            pos += last;
            T = 1;
        }
        mul(q_, in_, g_, T);
        copy(T * heads_, size_, g_, 0, 2 * size_, qq_, 0, size_);       // each head's query, then the gate on what it says
        copy(T * heads_, size_, g_, size_, 2 * size_, gate_, 0, size_);
        norm(qq_, qnorm_, g_, size_, T * heads_);
        turn("turn", g_, qh_, T, heads_, pos, 0, T, turned_);
        attend(T, pos);
        mix(T * heads_ * size_, gate_, a_, a_, 2, 4);
        mul(o_, a_, y_, T);
        add_streams(inj_, y_, T);

        read_streams(into_ffn_, T);
        experts(T);
        add_streams(inj_, v2_, T);
    }
    void attend(U T, U pos) {   // qh_, kc_, vc_ -> a_
        const U n = pos + T, line = (n + 3) & ~3u, group = heads_ / stored_;
        const float scale = 1.0f / std::sqrt(float(size_));
        if (T == 1) {   // every stored row is read once for the query heads that share it, as in the model's attend_few()
            // In pieces that run side by side, as the model's: few cells make few workgroups, and one workgroup over thousands of
            // cells is slow. The blend takes a run of cells each, and ADDRUNS adds the runs.
            const U wide = size_ / 4, cols = wide >= 16 ? 16u : 8u, heads = up(group, 4) * 4;
            need(group <= 32, "too many query heads per stored head");
            const U down = (std::max)(up(group, 32), (std::min)(up(group, 4), up(16, up(n, 64))));
            const U span = (std::min)(32u, up(up(group, down), 4) * 4);
            const U run = (std::max)(64u, up(n, most_runs)), runs = up(n, run);
            go("score1", {qh_, kc_, s_, -1}, ops({n, size_, context_, group, pos, 0, span}, {scale, 0, as_float(1), 0}), up(n, 64), up(group, span), stored_);
            go("soft", {s_, -1, -1, -1}, ops({heads_, n}), heads_);
            go("blend1", {s_, vc_, runs > 1 ? runs_ : a_, -1}, ops({n, size_, context_, group, run, runs, cols, heads}),
               up(wide, cols) * up(group, heads), runs, stored_);
            if (runs > 1) go("addruns", {runs_, -1, a_, -1}, ops({heads_ * wide, runs}), up(heads_ * wide, 64));
            return;
        }
        need(line <= (context_ + 3 & ~3u), "the drafter's cells do not reach so far");
        go("score", {qh_, kc_, s_, -1}, ops({T, n, size_, context_, 0, group, pos, 0}, {scale, 0}), up(n, 64), up(T, 4), heads_);
        go("soft", {s_, -1, -1, -1}, ops({heads_ * T, n}), (std::min)(heads_ * T, 1024u), up(heads_ * T, 1024));
        go("blend", {s_, vc_, a_, -1}, ops({T, n, size_, context_, 0, group, heads_}), up(size_, 16), up(T, 4), heads_);
    }
    void experts(U T) {   // in_ -> v2_
        mul(router_, in_, r_, T);
        go(pick_name(dev_, experts_, used_), {r_, -1, ids_, share_}, ops({T, experts_, used_, 0, 0, 1}, {1}), T);
        const U rows = T * used_;
        At each; each.ids = ids_; each.share = used_;
        mul(xgate_, in_, g_, rows, each); mul(xup_, in_, u_, rows, each);
        mix(rows * xgate_.n1, g_, u_, h_, 2, 1);
        each.share = 1;
        mul(xdown_, h_, g_, rows, each);
        go("merge", {g_, share_, v2_, -1}, ops({T, used_, width_}), up(width_, 64), T);
        mul(sgate_, in_, g_, T); mul(sup_, in_, u_, T);
        mix(T * sgate_.n1, g_, u_, h_, 2, 1);
        mul(sdown_, h_, y_, T);
        mul(sweigh_, in_, sg_, T);
        go("addgated", {v2_, sg_, y_, -1}, ops({T, width_, 1}, {1, 1}), up(width_, 64), T);
    }
};

// ------------------------------------------------------------------------------------------------ what the walk needs of a model
// A window of words read in one pass, whose later words can be taken back: read_each() reads it, and its states stay on the card
// where the drafter takes them. A recurrent model that can be cut does that itself (set_cuttable(), keep_words()). One that cannot,
// or whose card has no room for it, keeps its state before every window and, when a draft did not hold, returns to it and reads the
// good words again.
class Window {
public:
    // words: in the largest window.
    Window(Model& model, U words) : m_(model), cut_(model.recurrent() && model.set_cuttable((std::min)(words, Model::window))) {}
    // Reads words[0..count) at positions pos... The model has the scores after word t as its row t, until it reads again.
    // meanwhile: called while the card works, if the window is read in one step.
    void read(const U* words, U count, U pos, const std::function<void()>& meanwhile = {}) {
        if (m_.recurrent() && !cut_ && count > 1) slot_ = m_.keep(slot_);
        last_.assign(words, words + count);
        at_ = pos;
        m_.meanwhile = meanwhile;
        try { m_.read_each(words, count, pos); } catch (...) { m_.meanwhile = nullptr; throw; }
        m_.meanwhile = nullptr;
    }
    // Forgets the words of the last read after the first `kept`.
    void keep(U kept) {
        if (kept >= last_.size() || !m_.recurrent()) return;   // attention cells are by position: later words write over them
        if (cut_) { m_.keep_words(kept - 1); return; }        // kept is 1 or more: the word that was chosen
        m_.go_back(slot_);
        if (kept) m_.read(last_.data(), kept, at_);
    }
    // As keep(), but the copies are left to the drafter's next launch(), which gets what this returns. nullptr: nothing is left to do.
    const Model* keep_later(U kept) {
        if (kept >= last_.size() || !m_.recurrent()) return nullptr;
        if (!cut_) { keep(kept); return nullptr; }
        m_.took_back(kept - 1);
        return &m_;
    }
    const Model* cut_model() const { return cut_ && m_.recurrent() ? &m_ : nullptr; }   // what keep_later() returns when words do not hold
    void copy_now(U kept) { m_.copy_back(kept - 1); }
    int states() const { return m_.states(); }     // rows 0.. : after the words of the last read that are kept
    void prepare(U count, U pos) { m_.prepare(count, pos); }
    bool expect(U count, U pos) { return m_.expect(count, pos); }
    void expect_anew() { m_.expect_anew(); }
    bool card_done() const { return m_.card_done(); }

private:
    Model& m_;
    bool cut_;
    std::vector<U> last_;
    U at_ = 0;
    int slot_ = -1;
};

// Reads words[from..from+count) the model's usual way and gives the drafter the cells of those positions, except that of the last
// word of the text: the word after it is not known yet. Returns the scores after the last word read; row: where its state is in
// the model's states.
inline const std::vector<float>& read_followed(Model& m, Drafter& f, const std::vector<U>& words, size_t from, size_t count, U& row, U more = 0) {
    need(count && from + count <= words.size(), "nothing to read");
    const auto before = m.progress;
    size_t done = 0;
    U last = 0;
    m.progress = [&](U now, U count) {
        const U some = now - U(done);     // the model has just read this many, and their states are on the card
        const size_t at = from + done;
        Model::Parts::lap(nullptr);
        f.follow(m.states(), 0, words.data() + at + 1, U((std::min)(size_t(some), words.size() - 1 - at)), U(at));
        Model::Parts::lap(&Model::Parts::drafter);
        done = now;
        last = some;
        if (before) before(now, count);
    };
    const std::vector<float>* scores = nullptr;
    try { scores = &m.read(words.data() + from, U(count), U(from), more); }
    catch (...) { m.progress = before; throw; }
    m.progress = before;
    row = last - 1;
    return *scores;
}

// ------------------------------------------------------------------------------------------------ guesses from the text itself
// Where the text's last words stood before, what followed them there is a guess of what follows now: an edit writes most of
// its text a second time. The text is past, then id. -> the words after the latest earlier place where the text's last `least`
// words stood, at most `most`; nothing when there is none.
inline std::vector<U> followed_before(const std::vector<U>& past, U id, U least, U most) {
    const size_t end = past.size();
    std::vector<U> found;
    for (size_t j = end; j-- > 0;) {
        if (past[j] != id) continue;
        U n = 1;
        while (n < least && n <= j && past[j - n] == past[end - n]) ++n;
        if (n < least) continue;
        for (size_t k = j + 1; k <= end && found.size() < most; ++k) found.push_back(k < end ? past[k] : id);
        break;
    }
    return found;
}

// ------------------------------------------------------------------------------------------------ the walk
// How sure a draft must be on this PC and in this text, learnt while writing. One more word in a window costs time (little when the
// model is on the card, much when its experts come over the bus) and brings the time of a word when it holds. So a draft pays while the
// chance that it and all before it hold is above cost / time of a word. The words stay the same whatever is chosen.
struct Pace {
    static constexpr float least = 0.5f, highest = 0.9f, step = 0.1f;     // steps, so that commands written ahead still fit
    float sure = least;

    // A pass: the words read in it, those that held and were given out, the drafts' chances added up, and its time, all of it.
    void pass(U read, U given, double hoped, double ms) {
        if (!read || !(ms > 0)) return;
        if (seen_ > 8 && ms > 4 * time_ / n_) return;     // the PC did something else
        const double x = read - 1;
        for (double* sum : {&n_, &x_, &xx_, &time_, &xt_, &given_, &hoped_, &held_}) *sum *= 1 - 1.0 / 64;
        n_ += 1; x_ += x; xx_ += x * x; time_ += ms; xt_ += x * ms; given_ += given;
        if (hoped > 0) { hoped_ += hoped; held_ += given - 1; }
        if (++seen_ % 16 || seen_ < 32) return;
        const double spread = n_ * xx_ - x_ * x_;
        if (spread < 0.05 * n_ * n_) return;     // all windows of one size: nothing to learn from
        const double more = (n_ * xt_ - x_ * time_) / spread, word = time_ / given_;
        const double honest = hoped_ > 1 ? (std::min)(1.5, (std::max)(0.5, held_ / hoped_)) : 1;     // how often its chances come true
        const double wanted = more / word / honest;
        // Half a step of leeway, or it would go to and fro between two.
        if (wanted > sure + step * 0.75 && sure + step <= highest + 0.01f) sure += step;
        else if (wanted < sure - step * 0.75 && sure - step >= least - 0.01f) sure -= step;
        else return;
        std::fprintf(stderr, "drafts from %.1f on: a pass takes %.1f ms and %.1f more a word read, a word %.1f, chances come true %.2f\n", double(sure),
                     (time_ - more * x_) / n_, more, word, honest);
    }

private:
    size_t seen_ = 0;
    double n_ = 0, x_ = 0, xx_ = 0, time_ = 0, xt_ = 0, given_ = 0, hoped_ = 0, held_ = 0;     // fading sums over the last passes
};

struct Drafting {
    U most = 1;            // drafts in a window, at most; 0: none. Speed only, as `sure`.
    float sure = 0.5f;     // a draft joins the window while the product of the probabilities is at least this
    std::shared_ptr<Pace> pace;     // when set, it says how sure instead, and goes on from reply to reply
    U copy = 0;            // guesses copied from earlier text, at most; 0: none. They take the drafter's place where
    U match = 8;           // this many of the last words stood before
    std::function<void(std::vector<U>&, size_t)> change;   // for tests: rewrite the window's drafts; the position of its first word
};
struct Written {
    size_t words = 0, offered = 0, kept = 0, passes = 0;
    double drafter_ms = 0, read_ms = 0, back_ms = 0;   // waiting for the drafter, reading windows, taking words back
    std::array<size_t, 8> windows{};                    // by size - 1: how many, and their reading time
    std::array<double, 8> window_ms{};
    std::array<size_t, 7> tried{}, right{};             // by draft: offered with all before it right; right itself
    size_t copies = 0, copy_offered = 0, copy_kept = 0; // of the passes, offered and kept: those whose guesses were copied
};

// Writes up to `most` words after a prompt, with the same choices as one word at a time.
// past: the words the model has read (the prompt), just now: it still has the scores after the last, whose state is row `row` of its states.
// The drafter's cells of every earlier position must be there (read_followed()). pick(row, past) chooses a word from the model's scores;
// said(word) is told it and answers false to stop.
template <class Pick, class Said>
Written write(Window& m, Drafter& f, std::vector<U>& past, U row, size_t most, const Drafting& how, Pick pick,
              Said said) {
    Written done;
    if (!most || past.empty()) return done;
    U id = pick(0, past);
    done.words = 1;
    bool more = said(id);
    std::vector<U> next{id};     // the word after each position whose cell is still to be made: the last `next.size()` of past
    U planned = 0;
    const Model* back = nullptr;     // words of the last window are still to be taken back, all but next.size()
    auto mark = std::chrono::steady_clock::now();
    const auto lap = [&](double& into) {
        const auto now = std::chrono::steady_clock::now();
        into += std::chrono::duration<double, std::milli>(now - mark).count();
        mark = now;
    };
    auto began = std::chrono::steady_clock::now();
    while (more && done.words < most) {
        const float sure = how.pace ? how.pace->sure : how.sure;
        const U p = U(past.size());   // id is word p, chosen and not read yet
        if (p >= f.context()) break;
        const size_t fit = (std::min)({size_t(Drafter::most_rows - 1), most - done.words - 1, size_t(f.context() - p - 1)});
        const U room = U((std::min)(size_t(how.most), fit));
        std::vector<U> copied;     // guesses from the text: the drafter then only makes its cells
        if (how.copy) copied = followed_before(past, id, how.match, U((std::min)(size_t(how.copy), fit)));
        f.launch(m.states(), row, next.data(), U(next.size()), p - U(next.size()), copied.empty() ? room : 0, sure, back);
        back = nullptr;
        m.prepare(!copied.empty() ? U(copied.size()) + 1 : planned ? planned : room + 1, p);     // the model's commands are written while the drafter runs
        // One more size in the drafter's time, about 1 ms, of which one step takes about half.
        if (static const bool late = std::getenv("ISTOS_CHAIN_LATE") != nullptr; !late && copied.empty())
            for (U size = room + 1; size && !m.expect(size, p); --size) {}
        mark = std::chrono::steady_clock::now();
        std::vector<U> window{id};
        double hoped = 0, chance = 1;
        for (const auto& g : f.collect(sure)) window.push_back(g.word), hoped += chance *= g.p;
        window.insert(window.end(), copied.begin(), copied.end());
        if (how.change) how.change(window, p);
        if (const size_t fits = (std::min)(most - done.words, size_t(f.context() - p)); window.size() > fits) window.resize(fits);
        const U T = U(window.size());
        lap(done.drafter_ms);
        // While the card reads the window, the drafter's next commands are written for each number of words that may hold, the
        // likeliest first: the card would wait for them afterwards.
        static const bool late = std::getenv("ISTOS_CHAIN_LATE") != nullptr;   // to compare: all but the likeliest are written when they are needed
        const auto ahead = [&] {
            size_t which = 0;
            const auto expect = [&](U held, bool copies) {
                if (held > T || done.words + held >= most || p + held >= f.context()) return;
                const size_t fits = (std::min)({size_t(Drafter::most_rows - 1), most - done.words - held - 1, size_t(f.context() - p - held - 1)});
                f.expect(which++, m.states(), 0, held, p, copies ? 0 : U((std::min)(size_t(how.most), fits)), sure, held < T ? m.cut_model() : nullptr);
            };
            if (!copied.empty()) expect(T, true);
            expect(T, false);
            for (U held = 1; held < T; ++held) expect(held, false);
            // And the model's next windows: of any size if all of these hold, then of the largest for fewer, then of the next sizes.
            m.expect_anew();
            const U full = U(how.most) + 1;
            for (U size = full; size; --size) if (!m.card_done()) m.expect(size, p + T);
            for (U less = 0; less < full; ++less)
                for (U held = T; --held;) if (!m.card_done()) m.expect(full - less, p + held);
        };
        m.read(window.data(), T, p, late ? std::function<void()>{} : ahead);
        double took = 0;
        lap(took);
        done.read_ms += took;
        ++done.windows[(std::min)(T, U(8)) - 1];
        done.window_ms[(std::min)(T, U(8)) - 1] += took;
        ++done.passes;
        U t = 0;
        for (;;) {   // rows in order, and only while the word chosen was the draft
            past.push_back(window[t]);
            id = pick(t, past);
            ++done.words;
            more = said(id);
            if (!more || done.words == most || t + 1 == T || window[t + 1] != id) break;
            ++t;
        }
        done.offered += T - 1;
        done.kept += t;
        for (U j = 0; j + 1 < T && j <= t && j < 7; ++j) ++done.tried[j], done.right[j] += j < t;
        mark = std::chrono::steady_clock::now();
        back = m.keep_later(t + 1);
        lap(done.back_ms);
        if (!copied.empty()) ++done.copies, done.copy_offered += T - 1, done.copy_kept += t;
        planned = t + 1 == T ? T : 0;
        next.assign(window.begin() + 1, window.begin() + t + 1);
        next.push_back(id);
        row = 0;
        const auto now = std::chrono::steady_clock::now();
        if (how.pace && copied.empty()) how.pace->pass(T, t + 1, hoped, std::chrono::duration<double, std::milli>(now - began).count());
        began = now;
    }
    if (back) m.copy_now(U(next.size())), ++Model::Ahead::stats().ends_back;
    // The last cells, for a prompt that goes on from here.
    f.follow(m.states(), row, next.data(), U(next.size()), U(past.size() - next.size()));
    return done;
}

}  // namespace any
