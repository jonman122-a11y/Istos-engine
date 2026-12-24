// Watch a model while it reads, on either engine: the state after every layer, and what every chosen expert adds.
//
// The first pass measures. Every further pass repeats the texts with small changes at one place and measures how far the
// answers move from the first. A pass starts at the first layer it changes, from the state the first pass left there.
//
// Request file, one item a line:
//   text 1,2,3                         tokens of one text
//   pass                               a further pass, with the changes that follow it
//   change OP LAYER EXPERT AMOUNT      LAYER -1: every layer. EXPERT -1: the state at the end of the layer
//   states-to FILE, states-from FILE   write every state, or read those of another file of the same model
// OP: noise (its size relative to the row without its largest hundredth: a few huge numbers would drown the rest), scale, round8 (blocks of 32 share a scale) or donor (the other file's state).
//
// Results: PREFIX.json names the arrays in PREFIX.bin.
#pragma once
#include "engine/protocol.hpp"
#include "hooks/watcher.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace qe::hooks {

// What an engine offers to be watched.
struct Watched {
    using U = uint32_t;
    std::string arch;
    U layers = 0, width = 0, vocab = 0, picks = 0;   // width: of the state after a layer. picks: experts a token, 0 without
    U added = 0;                                     // width of what one expert adds
    virtual ~Watched() = default;
    // Read one text from its start, asking and telling w on the way. seen(first place, rows, scores), in order.
    virtual void read(const U* ids, U count, Watcher& w, const std::function<void(U, U, const float*)>& seen) = 0;
};

inline void need(bool fine, const std::string& why) { if (!fine) throw std::runtime_error(why); }

struct Change { std::string op; int layer = -1, expert = -1; float amount = 0; };

class Watch : public Watcher {
    using U = uint32_t;

public:
    Watch(Watched& m, const std::string& request) : m_(m), layers_(m.layers), width_(m.width) {
        std::ifstream in(request);
        need(bool(in), "cannot open the request");
        std::string line;
        while (std::getline(in, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            const auto space = line.find(' ');
            const auto what = line.substr(0, space), rest = space == std::string::npos ? "" : line.substr(space + 1);
            if (what == "text") {
                std::vector<int64_t> ids;
                std::string why;
                need(qe::protocol::parse_id_list(rest, ids, why), why);
                need(ids.size() > 1, "a text is too short");
                texts_.push_back({std::vector<U>(ids.begin(), ids.end()), total_});
                total_ += U(ids.size());
            } else if (what == "pass") {
                passes_.emplace_back();
            } else if (what == "change") {
                need(!passes_.empty(), "a change needs a pass");
                std::istringstream words(rest);
                Change c;
                need(bool(words >> c.op >> c.layer >> c.expert >> c.amount), "unreadable change");
                need(c.op == "noise" || c.op == "scale" || c.op == "round8" || c.op == "donor", "unknown change " + c.op);
                need(c.layer < int(layers_) && (c.op != "donor" || (c.layer >= 0 && c.expert < 0)), "a change outside the model");
                passes_.back().push_back(c);
            } else if (what == "states-to") to_ = rest;
            else if (what == "states-from") from_ = rest;
            else need(what.empty(), "unknown request " + what);
        }
        need(!texts_.empty(), "no texts to read");
    }

    void run(const std::string& prefix) {
        const size_t n = total_, all = size_t(layers_) * n, count = passes_.size();
        size_.assign(all, 0); peak_.assign(all, 0); peak_at_.assign(all, 0);
        used_ = m_.picks;
        if (used_) { chosen_.assign(all * used_, -1); loud_.assign(all * used_, 0); }
        states_.resize(layers_);
        for (auto& s : states_) s.resize(n * width_);
        if (!from_.empty()) {
            std::ifstream in(from_, std::ios::binary);
            U head[3]{};
            in.read(reinterpret_cast<char*>(head), sizeof head);
            need(in && head[0] == layers_ && head[1] == n && head[2] == width_, "the other file's states do not fit this model");
            donor_.assign(layers_, std::vector<float>(n * width_));
            for (auto& s : donor_) in.read(reinterpret_cast<char*>(s.data()), std::streamsize(s.size() * 4));
            need(bool(in), "the states file is cut off");
            other_gap_.resize(all);
        }
        std::vector<int32_t> first(n), pass_first(n * count);
        std::vector<float> score(n, 0), drift(n * count), end_gap(n * count);
        std::vector<Belief> was(n);
        pass_ = -1;
        first_layer = 0;
        read([&](U place, U next, const float* row) {
            const auto t = sum(row, m_.vocab);
            first[place] = t.first;
            if (next != ~0u) score[place] = row[next] - t.log;
            if (count) was[place] = belief(row, m_.vocab, t);
        });
        say("plain");
        if (!to_.empty()) {
            std::ofstream out(to_, std::ios::binary);
            const U head[3] = {layers_, U(n), width_};
            out.write(reinterpret_cast<const char*>(head), sizeof head);
            for (const auto& s : states_) out.write(reinterpret_cast<const char*>(s.data()), std::streamsize(s.size() * 4));
            need(bool(out), "the states file could not be written");
        }
        std::vector<int> landed;
        for (size_t i = 0; i < count; ++i) {
            pass_ = int(i);
            hit_.clear();
            end_gap_ = end_gap.data() + i * n;
            first_layer = layers_ - 1;
            for (const auto& c : passes_[i]) first_layer = (std::min)(first_layer, U((std::max)(c.layer, 0)));
            read([&](U place, U, const float* row) {
                const auto t = sum(row, m_.vocab);
                pass_first[i * n + place] = t.first;
                drift[i * n + place] = float(apart(was[place], row, t));
            });
            landed.push_back(int(hit_.size()));
            say("pass " + std::to_string(i + 1) + " of " + std::to_string(count));
        }

        std::vector<int32_t> ids(n), text(n);
        for (size_t t = 0; t < texts_.size(); ++t) for (size_t j = 0; j < texts_[t].ids.size(); ++j) {
            ids[texts_[t].start + j] = int32_t(texts_[t].ids[j]);
            text[texts_[t].start + j] = int32_t(t);
        }
        std::ofstream bin(prefix + ".bin", std::ios::binary);
        std::ostringstream arrays;
        size_t offset = 0;
        const auto put = [&](const char* name, const auto& v, std::vector<size_t> shape) {
            if (v.empty()) return;
            arrays << (offset ? "," : "") << "{\"name\":\"" << name << "\",\"type\":\"" << (std::is_same_v<std::decay_t<decltype(v[0])>, float> ? "f4" : "i4")
                   << "\",\"offset\":" << offset << ",\"shape\":[";
            for (size_t i = 0; i < shape.size(); ++i) arrays << (i ? "," : "") << shape[i];
            arrays << "]}";
            bin.write(reinterpret_cast<const char*>(v.data()), std::streamsize(v.size() * 4));
            offset += v.size() * 4;
        };
        put("ids", ids, {n}); put("text", text, {n}); put("first", first, {n}); put("score", score, {n});
        put("size", size_, {layers_, n}); put("peak", peak_, {layers_, n}); put("peak_at", peak_at_, {layers_, n});
        put("chosen", chosen_, {layers_, used_, n}); put("loud", loud_, {layers_, used_, n}); put("other_gap", other_gap_, {layers_, n});
        put("drift", drift, {count, n}); put("pass_first", pass_first, {count, n}); put("end_gap", end_gap, {count, n});
        need(bool(bin.flush()), "the results could not be written");
        std::ofstream json(prefix + ".json");
        json << "{\"architecture\":\"" << m_.arch << "\",\"layers\":" << layers_ << ",\"width\":" << width_ << ",\"picks\":" << used_
             << ",\"tokens\":" << n << ",\"vocab\":" << m_.vocab << ",\"places_changed\":[";
        for (size_t i = 0; i < landed.size(); ++i) json << (i ? "," : "") << landed[i];
        json << "],\"arrays\":[" << arrays.str() << "]}\n";
        need(bool(json.flush()), "the results could not be written");
    }

    // ------------------------------------------------------------------------------------------ called by the model
    const float* before(U pos) override { return &states_[first_layer - 1][size_t(start_ + pos) * width_]; }
    bool sees_state(U layer) override { return pass_ < 0 || layer + 1 == layers_ || changes(layer, false); }
    bool sees_experts(U layer) override { return pass_ < 0 || changes(layer, true); }

    bool state(U layer, float* v, U T, U pos) override {
        const size_t at = start_ + pos;
        if (pass_ < 0) {
            std::copy_n(v, size_t(T) * width_, &states_[layer][at * width_]);
            for (U t = 0; t < T; ++t) {
                const float* row = v + size_t(t) * width_;
                const size_t place = size_t(layer) * total_ + at + t;
                U top = 0;
                for (U i = 1; i < width_; ++i) if (std::fabs(row[i]) > std::fabs(row[top])) top = i;
                const double n = length(row, width_);
                size_[place] = float(n);
                peak_[place] = n > 0 ? float(double(row[top]) * row[top] / (n * n)) : 0.f;
                peak_at_[place] = int32_t(top);
                if (!donor_.empty()) other_gap_[place] = gap(row, &donor_[layer][(at + t) * width_]);
            }
            return false;
        }
        bool changed = false;
        for (const auto& c : passes_[size_t(pass_)]) if (c.expert < 0 && (c.layer < 0 || U(c.layer) == layer)) {
            if (c.op == "donor") {
                need(!donor_.empty(), "there are no states of another file");
                std::copy_n(&donor_[layer][at * width_], size_t(T) * width_, v);
            } else for (U t = 0; t < T; ++t) change(v + size_t(t) * width_, width_, c, at + t);
            hit_.insert({layer, ~0u});
            changed = true;
        }
        if (layer + 1 == layers_) for (U t = 0; t < T; ++t) end_gap_[at + t] = gap(v + size_t(t) * width_, &states_[layer][(at + t) * width_]);
        return changed;
    }

    bool experts(U layer, const U* ids, const float* share, float* rows, U T, U pos) override {
        bool changed = false;
        for (U t = 0; t < T; ++t) for (U k = 0; k < used_; ++k) {
            float* row = rows + (size_t(t) * used_ + k) * m_.added;
            const U e = ids[t * used_ + k];
            if (pass_ < 0) {
                const size_t place = (size_t(layer) * used_ + k) * total_ + start_ + pos + t;
                chosen_[place] = int32_t(e);
                loud_[place] = float(length(row, m_.added) * std::fabs(share[t * used_ + k]));
            } else for (const auto& c : passes_[size_t(pass_)]) if (c.expert >= 0 && U(c.expert) == e && (c.layer < 0 || U(c.layer) == layer)) {
                change(row, m_.added, c, size_t(start_) + pos + t);
                hit_.insert({layer, e});
                changed = true;
            }
        }
        return changed;
    }

private:
    struct Text { std::vector<U> ids; U start; };
    struct Sum { int32_t first; float log; };
    // What the first pass thought of one place: every word above one in a million, and the rest together.
    struct Belief { std::vector<U> words; std::vector<float> log; double rest = 0; };

    Watched& m_;
    const U layers_, width_;
    U total_ = 0, used_ = 0, start_ = 0;
    int pass_ = -1;
    std::vector<Text> texts_;
    std::vector<std::vector<Change>> passes_;
    std::string to_, from_;
    std::vector<float> size_, peak_, loud_, other_gap_;
    std::vector<int32_t> peak_at_, chosen_;
    std::vector<std::vector<float>> states_, donor_;
    float* end_gap_ = nullptr;
    std::set<std::pair<U, U>> hit_;

    static void say(const std::string& line) { std::printf("%s\n", line.c_str()); std::fflush(stdout); }

    bool changes(U layer, bool expert) const {
        for (const auto& c : passes_[size_t(pass_)]) if ((c.layer < 0 || U(c.layer) == layer) && (c.expert >= 0) == expert) return true;
        return false;
    }
    template <class Use> void read(const Use& use) {   // use(place, next token or ~0, scores)
        for (const auto& text : texts_) {
            start_ = text.start;
            const U n = U(text.ids.size());
            m_.read(text.ids.data(), n, *this, [&](U first, U rows, const float* v) {
                for (U r = 0; r < rows; ++r, v += m_.vocab) use(start_ + first + r, first + r + 1 < n ? text.ids[first + r + 1] : ~0u, v);
            });
        }
    }
    static double length(const float* v, U n) {
        double s = 0;
        for (U i = 0; i < n; ++i) s += double(v[i]) * v[i];
        return std::sqrt(s);
    }
    float gap(const float* a, const float* b) const {   // relative to b
        double s = 0;
        for (U i = 0; i < width_; ++i) { const double d = double(a[i]) - b[i]; s += d * d; }
        return float(std::sqrt(s) / (std::max)(1e-30, length(b, width_)));
    }
    static float usual(const float* v, U n) {   // the typical size of a number in a row
        std::vector<float> sizes(n);
        for (U i = 0; i < n; ++i) sizes[i] = std::fabs(v[i]);
        const U kept = n - (std::max)(1u, n / 100);
        std::nth_element(sizes.begin(), sizes.begin() + kept, sizes.end());
        return float(length(sizes.data(), kept) / std::sqrt(double(kept)));
    }
    static void change(float* v, U n, const Change& c, size_t place) {
        if (c.op == "scale") {
            for (U i = 0; i < n; ++i) v[i] *= c.amount;
        } else if (c.op == "noise") {
            std::mt19937 dice(1000003u + unsigned(place));
            std::normal_distribution<float> bell;
            const float by = c.amount * usual(v, n);
            for (U i = 0; i < n; ++i) v[i] += by * bell(dice);
        } else for (U s = 0; s < n; s += 32) {   // round8
            const U end = (std::min)(n, s + 32);
            float most = 0;
            for (U i = s; i < end; ++i) most = (std::max)(most, std::fabs(v[i]));
            const float step = most / 127;
            if (step > 0) for (U i = s; i < end; ++i) v[i] = std::round(v[i] / step) * step;
        }
    }

// Sums over a whole vocabulary, thousands of times. The compiler may reorder these two only.
#ifdef _MSC_VER
#pragma float_control(precise, off, push)
#endif
    static float part(const float* row, U n, float most) {
        float s = 0;
        for (U i = 0; i < n; ++i) s += std::exp(row[i] - most);
        return s;
    }
    static float highest(const float* row, U n) {
        float most = row[0];
        for (U i = 1; i < n; ++i) most = row[i] > most ? row[i] : most;
        return most;
    }
#ifdef _MSC_VER
#pragma float_control(pop)
#endif
    static Sum sum(const float* row, U n) {
        const float most = highest(row, n);
        need(std::isfinite(most), "the model's scores are not numbers");
        double s = 0;
        for (U i = 0; i < n; i += 1024) s += part(row + i, (std::min)(1024u, n - i), most);
        return {int32_t(std::find(row, row + n, most) - row), float(most + std::log(s))};
    }
    static Belief belief(const float* row, U n, Sum t) {
        Belief b;
        double kept = 0;
        for (U i = 0; i < n; ++i) if (row[i] - t.log > -13.8f) {
            b.words.push_back(i);
            b.log.push_back(row[i] - t.log);
            kept += std::exp(double(b.log.back()));
        }
        b.rest = (std::max)(0.0, 1 - kept);
        return b;
    }
    static double apart(const Belief& b, const float* row, Sum t) {   // KL divergence from the first pass
        double kl = 0, kept = 0;
        for (size_t i = 0; i < b.words.size(); ++i) {
            const double now = double(row[b.words[i]]) - t.log;
            kl += std::exp(double(b.log[i])) * (b.log[i] - now);
            kept += std::exp(now);
        }
        if (b.rest > 1e-9) kl += b.rest * std::log(b.rest / (std::max)(1e-9, 1 - kept));
        return (std::max)(0.0, kl);
    }
};

}  // namespace qe::hooks
