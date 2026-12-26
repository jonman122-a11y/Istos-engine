// Texts that others took the place of, in system memory: their cells, the drafter's, and states to go on from. A request that begins
// with one of them takes it back and reads only what is new. What a text needs is copied whole, so it comes back bit for bit.
#pragma once
#include "draft.hpp"
#include <fstream>
#include <list>
#include <optional>

namespace any {

class Parked {
public:
    struct State { size_t at; int slot; };   // after `at` words, in the model's kept states
    struct Text {
        std::vector<U> words;
        std::vector<uint64_t> marks;
        std::vector<State> states;     // oldest first
        std::vector<int> blocks;
        size_t bytes = 0;
    };
    // most: bytes of system memory for them, their states included. Without one: a quarter of what is free when the first text is put
    // away, 3 GiB at the most, nothing on a PC with less than 4 GiB free. The card's driver holds it, so it cannot be paged out.
    Parked(Model& m, Drafter* drafter, std::optional<size_t> most) : m_(m), drafter_(drafter), most_(most) {}
    bool on() const { return !most_ || *most_; }

    static constexpr size_t least = 256;     // words: reading fewer again costs less than the memory
    static size_t shared(const std::vector<U>& words, const std::vector<uint64_t>& marks, const std::vector<U>& ask, const std::vector<uint64_t>& asked) {
        size_t n = 0;
        while (n < words.size() && n + 1 < ask.size() && words[n] == ask[n] && marks[n] == asked[n]) ++n;
        return n;
    }
    // Where a read could go on: the newest state among the first `same` words.
    size_t start(const std::vector<State>& states, size_t length, size_t same) const {
        if (!m_.recurrent()) return length - same > m_.slack() ? 0 : same;
        size_t best = 0;
        for (const auto& s : states) if (s.at <= same) best = (std::max)(best, s.at);
        return best;
    }
    // The parked text from which `ask` has the fewest words to read, if that saves `least` of them against `now`.
    std::list<Text>::iterator find(const std::vector<U>& ask, const std::vector<uint64_t>& asked, size_t now) {
        auto best = texts_.end();
        size_t from = now + least;
        for (auto i = texts_.begin(); i != texts_.end(); ++i) {
            const size_t at = start(i->states, i->words.size(), shared(i->words, i->marks, ask, asked));
            if (at >= from) { best = i; from = at + 1; }
        }
        return best;
    }
    std::list<Text>::iterator none() { return texts_.end(); }

    // Puts a text away. False: there is no room for it, and its states are given up.
    bool put(Text t, std::list<Text>::iterator spared) {
        const auto pieces = spans(t.words.size());
        if (!most_) { const size_t free = free_memory(); most_ = free < reserve ? 0 : (std::min)(free / 4, size_t(3) << 30); }
        t.bytes = 0;
        for (const auto& p : pieces) t.bytes += p.bytes;
        const size_t blocks = (t.bytes + block - 1) / block, states = t.states.size() * m_.state_bytes();
        const auto full = [&] {
            size_t held = blocks * block + states;
            for (const auto& other : texts_) held += other.blocks.size() * block + other.states.size() * m_.state_bytes();
            const size_t more = blocks > spare_.size() ? (blocks - spare_.size()) * block : 0;
            return held > *most_ || free_memory() < more + reserve;
        };
        while (full()) {   // the one that was not used for longest goes first
            auto oldest = texts_.begin();
            if (oldest != texts_.end() && oldest == spared) ++oldest;
            if (oldest == texts_.end()) { drop(t); return false; }
            drop(*oldest);
            texts_.erase(oldest);
        }
        try {
            while (t.blocks.size() < blocks) {
                if (spare_.empty()) spare_.push_back(m_.card().alloc(block, true));
                t.blocks.push_back(spare_.back());
                spare_.pop_back();
            }
        } catch (const std::exception&) { drop(t); return false; }
        move(pieces, t.blocks, true);
        texts_.push_back(std::move(t));
        return true;
    }
    // Brings a text back onto the card and hands over what it was. A state of it must be gone back to before anything is read.
    Text take(std::list<Text>::iterator i) {
        Text t = std::move(*i);
        texts_.erase(i);
        move(spans(t.words.size()), t.blocks, false);
        m_.these_words(t.words);
        spare_.insert(spare_.end(), t.blocks.begin(), t.blocks.end());
        t.blocks.clear();
        return t;
    }
    void clear() { for (auto& t : texts_) drop(t); texts_.clear(); }
    // The PC runs short: memory that no text needs goes back, then the oldest texts' too.
    void make_room() {
        const size_t before = texts_.size();
        while (free_memory() < reserve && holds()) {
            if (spare_.empty()) { drop(texts_.front()); texts_.erase(texts_.begin()); }
            m_.give_back_states();
            for (const int b : spare_) m_.card().give_back(b);
            spare_.clear();
        }
        if (texts_.size() < before) std::fprintf(stderr, "istos-any: the PC is short of memory: %zu texts given up, %zu are put away\n", before - texts_.size(), texts_.size());
    }
    size_t count() const { return texts_.size(); }
    bool holds() const { return !texts_.empty() || !spare_.empty(); }

private:
    static constexpr size_t block = size_t(32) << 20, reserve = size_t(4) << 30;
    static size_t free_memory() {
        if (const char* said = std::getenv("ISTOS_FREE_MIB_FILE")) {   // tests: a file with the MiB to take for free
            std::ifstream f(said);
            size_t mib = 0;
            if (f >> mib) return mib << 20;
        }
        return size_t(cpu::CpuDevice::free_memory());
    }
    Model& m_;
    Drafter* drafter_;
    std::optional<size_t> most_;
    std::list<Text> texts_;     // least lately used first
    std::vector<int> spare_;
    void drop(Text& t) {
        for (const auto& s : t.states) m_.let_go(s.slot);
        spare_.insert(spare_.end(), t.blocks.begin(), t.blocks.end());
        t.states.clear();
        t.blocks.clear();
    }
    std::vector<Span> spans(size_t words) const {
        auto all = m_.cells(U(words));
        if (drafter_) for (const auto& s : drafter_->cells(U(words))) all.push_back(s);
        return all;
    }
    void move(const std::vector<Span>& pieces, const std::vector<int>& blocks, bool away) {
        std::vector<Device::Stretch> all;
        size_t at = 0;
        for (const auto& p : pieces) for (size_t done = 0; done < p.bytes;) {
            const size_t some = (std::min)(p.bytes - done, block - at % block);
            const int there = blocks[at / block];
            if (away) all.push_back({p.buffer, p.at + done, there, at % block, some});
            else all.push_back({there, at % block, p.buffer, p.at + done, some});
            done += some;
            at += some;
        }
        m_.card().copy(all);
    }
};

}  // namespace any
