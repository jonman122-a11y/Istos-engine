// Every weight format through every matrix program of this card, against the processor. Needs no model file.
#pragma once
#include "best.hpp"
#include "model.hpp"
#include "nearest.hpp"
#include <numeric>
#include <random>
#include <tuple>

namespace any {
// An error while commands are written down or run must not cost the device: abandon() makes it take work again.
inline bool recovers(Device& dev, int program, int from, int to, int none) {
    const std::array<U, 16> push{1, 64, 0, 64, 0, 0, 0, 0, bits(1.0f)};
    const std::array<int, 6> b{from, to, none, none, none, none};
    std::vector<uint8_t> want(128), got(128);
    const auto whole = [&](std::vector<uint8_t>& out) { dev.begin(); dev.run(program, b, push, 1, 1); dev.finish_read(to, out.data(), out.size()); };
    const auto refused = [](const auto& act) { try { act(); } catch (const std::exception&) { return true; } return false; };
    const auto record = [&] { dev.open(0); dev.inputs_taken(); dev.run(program, b, push, 1, 1); dev.close(to, 128); };
    const auto still = [&](const char* after) {
        dev.abandon();
        dev.clear_request({to});
        std::fill(got.begin(), got.end(), uint8_t(0));
        const bool ok = !refused([&] { whole(got); }) && got == want;
        dev.clear_request({to});
        std::fill(got.begin(), got.end(), uint8_t(0));
        const bool ahead = !refused([&] { record(); dev.launch(0); dev.await(got.data(), got.size()); }) && got == want;
        std::printf("  after %s: %s, %s ahead  %s\n", after, ok ? "works" : "does not work", ahead ? "works" : "does not work", ok && ahead ? "ok" : "WRONG");
        return ok && ahead;
    };
    whole(want);
    dev.reuse_descriptors(true);
    bool good = true;
    good &= refused([&] { dev.begin(); dev.run(program, b, push, 0); });
    good &= still("an error while writing commands");
    good &= refused([&] { dev.open(0); dev.run(program, b, push, 0); });
    good &= still("an error while writing ahead");
    good &= refused([&] { record(); dev.launch(0); dev.begin(); });
    good &= still("an error while the card works");
    good &= refused([&] { dev.launch(1); }) && refused([&] { dev.open(1); dev.launch(1); });
    good &= still("a start of commands that are not written");
    good &= !refused([&] { record(); dev.launch(0); dev.await(got.data(), got.size()); }) && refused([&] { dev.launch(0); });
    good &= still("a second start of the same commands");
    return good;
}

inline uint16_t shortened(float v) {   // to half precision as the shaders do it: the nearest, and halves away from zero
    uint32_t b;
    std::memcpy(&b, &v, 4);
    b = (b + 0x1000) & 0xffffe000;
    const uint32_t sign = b >> 16 & 0x8000;
    const int e = int(b >> 23 & 255) - 112;
    if (e >= 31) return uint16_t(sign | 0x7c00);
    if (e > 0) return uint16_t(sign | uint32_t(e) << 10 | (b >> 13 & 1023));
    if (e < -10) return uint16_t(sign);
    return uint16_t(sign | ((b & 0x7fffff) | 0x800000) >> (14 - e));
}

// Choosing a word on the processor: the ids a full sort gives, also where many scores are equal, banned or fewer than asked for.
inline int check_best() {
    std::mt19937 dice(3);
    int bad = 0;
    for (const size_t n : {size_t(5), size_t(64), size_t(1000), size_t(50001)}) for (const int kinds : {7, 1 << 30}) for (const size_t k : {size_t(0), size_t(1), size_t(20), size_t(256), size_t(4096)}) {
        std::vector<float> v(n);
        for (auto& x : v) x = float(int(dice() % unsigned(kinds))) * 1e-3f;
        for (size_t i = 0; i < n; i += 3) if (dice() % 2) v[i] = -std::numeric_limits<float>::infinity();
        std::vector<uint32_t> sorted(n);
        std::iota(sorted.begin(), sorted.end(), 0u);
        std::stable_sort(sorted.begin(), sorted.end(), [&](uint32_t a, uint32_t b) { return v[a] > v[b]; });
        sorted.resize((std::min)(n, k));
        bad += sorted != best_of(v, k);
    }
    // One broken score, first, in the middle or last, is noticed wherever it is.
    for (const float broken : {std::nanf(""), std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()}) for (const size_t at : {size_t(0), size_t(25000), size_t(50000)}) {
        std::vector<float> v(50001, -1.5f);
        bad += !all_numbers(v);
        v[at] = broken;
        bad += all_numbers(v);
    }
    std::printf("  the highest scores of a word: %s\n", bad ? "WRONG" : "ok");
    return bad;
}
inline int self_test(int gpu) {
    Device dev(gpu);
    std::printf("%s: subgroups of %u, matrix units %s\n", dev.name.c_str(), dev.subgroup_size, dev.coop16 && dev.subgroup_size == 32 ? "yes" : "no");
    std::mt19937 dice(7);
    const U n0 = 768, n1 = 70, T = 270, experts = 3;   // So many inputs that every expert needs several batches.
    std::normal_distribution<float> wave(0, 1);
    std::vector<float> x(size_t(n0) * T);
    for (auto& v : x) v = wave(dice);
    const int none = dev.alloc(64), xb = dev.alloc(x.size() * 6), yb = dev.alloc(size_t(n1) * T * 6), ib = dev.alloc(T * 4), hb = dev.alloc(x.size() * 2), books = dev.alloc(grid_bytes().size() * 4);
    dev.upload(books, grid_bytes().data(), grid_bytes().size() * 4);
    const int halve = dev.pipeline(programs::halve);
    dev.upload(xb, x.data(), x.size() * 4);
    std::vector<U> pick(T);
    for (auto& p : pick) p = dice() % experts;
    dev.upload(ib, pick.data(), pick.size() * 4);
    int bad = 0;
    // The numbers GGUF files give the formats. A wrong one here refuses a file, or reads it as something else.
    for (const auto& [number, name] : std::vector<std::pair<int, std::string>>{{0, "F32"}, {1, "F16"}, {2, "Q4_0"}, {3, "Q4_1"}, {6, "Q5_0"}, {7, "Q5_1"}, {8, "Q8_0"},
             {10, "Q2_K"}, {11, "Q3_K"}, {12, "Q4_K"}, {13, "Q5_K"}, {14, "Q6_K"}, {16, "IQ2_XXS"}, {17, "IQ2_XS"}, {18, "IQ3_XXS"}, {19, "IQ1_S"}, {20, "IQ4_NL"},
             {21, "IQ3_S"}, {22, "IQ2_S"}, {23, "IQ4_XS"}, {29, "IQ1_M"}, {30, "BF16"}, {4, ""}, {5, ""}, {9, ""}, {15, ""}, {24, ""}, {25, ""}, {26, ""}, {27, ""}, {28, ""}, {31, ""}}) {
        const auto* f = format(number);
        const bool ok = name == (f ? f->name : "");
        bad += !ok;
        if (!ok) std::printf("  format %d is taken for %s, not %s  WRONG\n", number, f ? f->name : "none", name.empty() ? "none" : name.c_str());
    }
    bad += check_best();
    bad += !recovers(dev, halve, xb, hb, none);
    // For experts in two places: their table, the slots the chosen ones have in each, and each place's matrices.
    const size_t most = size_t(experts) * n1 * (n0 + 64) * 2 * 4;
    const int table = dev.alloc(experts * 4), first = dev.alloc(T * 4), second = dev.alloc(T * 4), matrix[2] = {dev.alloc(most), dev.alloc(most)};
    for (const auto& f : formats()) {
        const size_t row = n0 / f.block * f.bytes, rows = size_t(n1) * experts;
        std::vector<uint8_t> raw(row * rows);
        for (auto& b : raw) b = uint8_t(dice());
        // Random bits can spell absurd scales, so every half-precision field gets a plain value.
        const auto put = [&](size_t at) { const uint16_t h = uint16_t(0x2c00 + dice() % 0x800); std::memcpy(raw.data() + at, &h, 2); };
        for (size_t b = 0; b < raw.size(); b += f.bytes) {
            if (f.id == Q::F32) { const float v = wave(dice); std::memcpy(raw.data() + b, &v, 4); }
            else if (f.id == Q::F16) put(b);
            else if (f.id == Q::BF16) { const uint16_t h = uint16_t(0x3e00 + dice() % 0x180); std::memcpy(raw.data() + b, &h, 2); }
            else if (f.id == Q::Q6_K) put(b + 208);
            else if (f.id == Q::Q3_K) put(b + 108);
            else if (f.id == Q::Q2_K) { put(b + 80); put(b + 82); }
            else if (f.id == Q::IQ1_M) {   // the scale is spread over the tops of four halves
                const uint32_t h = 0x2c00 + dice() % 0x800;
                for (int k = 0; k < 4; ++k) raw[b + 49 + 2 * k] = uint8_t((raw[b + 49 + 2 * k] & 0x0f) | (h >> 4 * k & 15) << 4);
            }
            else { put(b); if (f.id == Q::Q4_1 || f.id == Q::Q5_1 || f.id == Q::Q4_K || f.id == Q::Q5_K) put(b + 2); }
        }
        std::vector<float> w(size_t(n0) * rows);
        const U words = row_words(f, n0);
        std::vector<U> packed(size_t(words) * rows);
        for (size_t r = 0; r < rows; ++r) {
            decode_row(f.id, raw.data() + r * row, w.data() + r * n0, n0);
            align_row(f, raw.data() + r * row, packed.data() + r * words, n0);
        }
        const int wb = dev.alloc(packed.size() * 4);
        dev.upload(wb, packed.data(), packed.size() * 4);
        for (const std::string way : {"step_", "lane_", "many_", "side_", "tile_", "square_", "coop_", "wide_", "half_", "halfwide_", "group_", "sidegroup_", "halfgroup_"}) {
            if ((way == "tile_" || way == "square_") && f.id != Q::F32) continue;
            const bool wide = way.find("wide") != std::string::npos, halved = way.rfind("half", 0) == 0, coop = way[0] == 'c' || way[0] == 'w' || halved, group = way.find("group") != std::string::npos, lanes = way[0] == 'l' || way.rfind("side", 0) == 0, one = way == "step_" || way[0] == 'l', step = one || group;
            if (lanes && dev.subgroup_size != 32 && dev.subgroup_size != 64) continue;
            if (coop && !(dev.coop16 && dev.subgroup_size == 32 && dev.max_lanes >= (wide ? 512u : 256u) && dev.shared_bytes >= (wide ? 47104u : group ? 47104u : 40960u))) continue;
            const int program = dev.pipeline(*programs::all().at(way + f.name));
            dev.begin();
            if (halved) dev.run(halve, {xb, hb, none, none, none, none}, {T, n0, 0, n0, 0, 0, 0, 0, bits(1 / 32.0f)}, up(n0, 512), T);
            dev.run(program, {wb, halved ? hb : xb, yb, step ? ib : none, books, none}, {n0, n1, T, 0, 0, n0 / 4, n1, words, step ? words * n1 : 0, 1, 0},
                    up(n1, way.find("wide") != std::string::npos ? 128 : coop ? 64 : way == "tile_" || way == "square_" ? 32 : lanes ? (one ? 4 : 2) * 128 / dev.subgroup_size : one ? 8 : 4), group ? experts : up(T, coop || way == "square_" ? 64 : way == "tile_" ? 32 : one ? 1 : 8));
            std::vector<float> y(size_t(n1) * T);
            dev.finish_read(yb, y.data(), y.size() * 4);
            double worst = 0;
            for (U t = 0; t < T; ++t) for (U r = 0; r < n1; ++r) {
                const float* a = w.data() + (size_t(step ? pick[t] : 0) * n1 + r) * n0;
                double sum = 0, size = 1e-9;
                for (U i = 0; i < n0; ++i) { const double v = double(a[i]) * x[size_t(t) * n0 + i]; sum += v; size += v * v; }
                const double e = std::abs(sum - y[size_t(t) * n1 + r]) / std::sqrt(size);
                worst = e <= worst ? worst : e;
                if (!(e < 1e9)) worst = 1e9;
            }
            const bool ok = worst < (coop ? 5e-3 : 1e-4);   // Matrix units take half-precision operands.
            bad += !ok;
            std::printf("  %-7s %s  largest error %.1e  %s\n", f.name, way[0] == 'l' ? "one, by lanes" : one ? "one at a time" : coop ? group ? "matrix, grouped" : halved ? way == "half_" ? "matrix, halved" : "matrix, half wide" : way[0] == 'w' ? "matrix, wide" : "matrix units " : way == "tile_" ? "many, in tiles" : way == "square_" ? "many, squares" : group ? lanes ? "grouped, lanes" : "grouped      " : lanes ? "many, by lanes" : "many at once ", worst, ok ? "ok" : "WRONG");
        }
        // The programs for a few words read their inputs in full, or in half precision from behind them. A large number must survive that.
        const auto shorts = [&](float large) {
            x[5] = large;
            std::vector<uint16_t> h(x.size());
            for (size_t i = 0; i < x.size(); ++i) h[i] = shortened(x[i] / 32);
            std::vector<uint8_t> both(x.size() * 6);
            std::memcpy(both.data(), x.data(), x.size() * 4);
            std::memcpy(both.data() + x.size() * 4, h.data(), h.size() * 2);
            dev.upload(xb, both.data(), both.size());
        };
        const float usual = x[5];
        const bool spreads = dev.subgroup_size >= 8 && dev.max_lanes >= 256 && dev.storage16;
        // Rows spread over lanes: one matrix, the two of a gated feed-forward, and the sum over a token's experts.
        U split = 0;   // how many programs with split sums were compared
        std::map<std::string, std::vector<float>> asked;   // what the program said that asks whether its inputs are in half precision
        const bool whole = dev.intDot && dev.intDotPackedSignedAccelerated;
        if (spreads) for (const int kind : {0, 1, 2, 3, 4, 5}) for (const std::string way : {"few1_", "few2_", "few4_", "few1x2_", "few4x2_", "few8x2_", "pair2_", "pair8_", "pairx2_", "down_", "gate4_", "gate4x2_"}) {
            const bool brief = kind % 3 > 0, only = kind % 3 == 2;   // only: the program for such inputs alone
            const bool coarse = kind > 2;     // the experts' programs that turn their inputs into bytes: a few hundredths off
            const std::string name = std::string(only ? "h" : "") + (coarse ? "int" : "") + way + f.name;
            if ((only || coarse) && (!programs::all().count(name) || (coarse && !whole))) continue;
            shorts(brief && !coarse ? 1e6f : usual);
            const U used = 6, tokens = way == "down_" ? T / used : T, S = dev.subgroup_size, at_once = way.find('x') == std::string::npos ? 1 : U(way[way.find('x') + 1] - '0');
            const bool pair = way[0] == 'p', gate = way[0] == 'g';
            const U out = gate ? n1 / 4 : n1;
            dev.clear_request({yb});
            // A pair's second matrix is the next expert here, so no input may choose the last one.
            std::vector<U> chosen = pick;
            if (pair) for (auto& c : chosen) c = (std::min)(c, experts - 2);
            if (at_once > 1) std::fill(chosen.begin(), chosen.end(), 0u);   // inputs that share weights choose no experts
            dev.upload(ib, chosen.data(), chosen.size() * 4);
            dev.begin();
            U wide = S;
            const U groups = n0 / 32 * (way == "down_" ? used : 1), span = (std::min)(up(groups, S), 256 / S);
            while (wide > 4 && wide / 2 >= groups) wide /= 2;
            const auto call = [&](const std::string& program) { dev.run(dev.pipeline(*programs::all().at(program)), {wb, xb, yb, ib, books, xb},
                    {n0, out, tokens, 0, 0, n0 / 4, out, words, at_once > 1 ? 0 : words * n1, way == "down_" ? used : 1, 0, pair ? 1u : 0u, words * n1, bits(1), brief ? U(x.size() / 4) + 1 : 0u, brief ? n1 * T * 2 + 1 : 0u},
                    up(tokens, at_once), up(out, 256 / S / span * (S / wide) * (gate ? 1u : way[0] == 'f' ? U(way[3] - '0') : pair && at_once == 1 ? U(way[4] - '0') : 4u))); };
            call(name);
            std::vector<float> all(size_t(n1) * T * 3 / 2), y(all.begin(), all.begin() + size_t(n1) * tokens);
            dev.finish_read(yb, all.data(), all.size() * 4);
            std::copy_n(all.begin(), y.size(), y.begin());
            if (dev.shuffle && groups > 8 && programs::all().count("t" + name)) {   // neighbours split the sums: the same bits
                std::vector<float> again(y.size());
                dev.clear_request({yb});
                dev.begin();
                call("t" + name);
                dev.finish_read(yb, again.data(), again.size() * 4);
                const bool equal = std::memcmp(y.data(), again.data(), y.size() * 4) == 0;
                bad += !equal; ++split;
                if (!equal) std::printf("  %-7s t%s other bits than with whole sums  WRONG\n", f.name, name.c_str());
            }
            const auto* left = reinterpret_cast<const uint16_t*>(all.data() + size_t(n1) * T);
            size_t other = 0;   // answers whose half is further off than its last digit allows. Cards cut numbers near 0 off, which costs 32 * 2^-24.
            if (brief) for (size_t i = 0; i < size_t(out) * tokens; ++i) {
                const double off = std::abs(32.0 * half(left[i]) - (std::min)((std::max)(y[i], -2096128.0f), 2096128.0f));
                if (off <= std::abs(y[i]) / 2047 + 2e-6) continue;
                if (!other++) std::printf("  %-7s %s leaves %.9g in half precision as 32 * %.9g\n", f.name, way.c_str(), y[i], half(left[i]));
            }
            double worst = 0;
            for (U t = 0; t < tokens; ++t) for (U r = 0; r < out; ++r) {
                const auto product = [&](U expert, U input, U stream = 0) {   // the sum and its size
                    const float *a = w.data() + (size_t(expert) * n1 + stream * out + r) * n0, *in = x.data() + size_t(input) * n0;
                    std::pair<double, double> sum{0, 1e-9};
                    for (U i = 0; i < n0; ++i) { const double v = double(a[i]) * in[i]; sum.first += v; sum.second += v * v; }
                    return sum;
                };
                double want = 0, size = 1e-9;
                if (way == "down_") for (U k = t * used; k < (t + 1) * used; ++k) { const auto [v, s] = product(chosen[k], k); want += v * x[k]; size += s * x[k] * x[k]; }
                else if (pair) {
                    const auto [g, gs] = product(chosen[t], t);
                    const auto [u, us] = product(chosen[t] + 1, t);
                    want = g / (1 + std::exp(-g)) * u;
                    size += gs * u * u + us * g * g;
                }
                else if (gate) for (U c = 0; c < 4; ++c) {
                    const auto [v, s] = product(chosen[t], t, c);
                    const double value = x[(size_t(t) * 4 + c) * out + r], open = 1 / (1 + std::exp(-v));
                    want += value * open;
                    size += value * value * (open * open + s * open * open * (1 - open) * (1 - open));
                }
                else std::tie(want, size) = product(chosen[t], t);
                const double e = std::abs(want - y[size_t(t) * out + r]) / std::sqrt(size);
                // The word with the large number may be further off: where a weight is about zero, what is left of that number's product is rounding.
                const double weighed = brief && !coarse && t == 0 ? e / 100 : e;
                worst = weighed <= worst ? worst : weighed;
                if (!(e < 1e9)) worst = 1e9;
            }
            if (kind % 3 == 1) asked[way] = y;
            const bool same = !only || std::memcmp(asked[way].data(), y.data(), size_t(out) * tokens * 4) == 0;
            if (!same) std::printf("  %-7s h%s does not say the same bits\n", f.name, way.c_str());
            const bool ok = worst < (coarse ? 0.06 : brief ? 2e-3 : 1e-4) && !other && same;
            bad += !ok;
            std::printf("  %-7s spread, %s  %s%slargest error %.1e  %s\n", f.name, pair ? "gate and up" : way == "down_" ? "summed     " : gate ? "gated      " : "one matrix ", only ? "short alone, " : brief ? "short inputs, " : "", coarse ? "as bytes, " : "", worst, ok ? "ok" : "WRONG");
        }
        // Inputs as signed bytes (int inputs): each word alone, then the same words in steps of 2 to 6, with the programs the engine
        // takes for them. A byte to a number is coarse, so the sums are off by up to a few hundredths, but every word must get the same bits.
        // A word alone makes its bytes itself, a step has them made. All from full inputs, then from inputs in half precision.
        if (spreads && dev.intDot && dev.intDotPackedSignedAccelerated && programs::all().count(std::string("int_") + f.name)) {
            shorts(usual);
            const U most = 6, S = dev.subgroup_size, groups = n0 / 32, all = 128 / S, span = (std::min)(up(groups, S), all);
            U wide = S;
            while (wide > 4 && wide / 2 >= groups) wide /= 2;
            const int made = dev.alloc(size_t(most) * groups * 48);
            for (const bool brief : {false, true}) {
            const U behind = brief ? U(x.size() / 4) + 1 : 0u;
            bool tree = false;   // the programs whose lanes split their sums
            const auto step = [&](U from, U words_, bool only = false) {   // the scores of words_ words from word `from`. only: the program for halves
                const U tt = words_ > 2 ? up(words_, 3) <= up(words_, 4) ? 3 : 4 : words_;
                std::array<uint32_t, 16> u{};
                u[0] = words_; u[1] = n0; u[2] = from * n0; u[3] = n0; u[4] = behind;
                dev.clear_request({yb});
                dev.begin();
                if (tt > 1) dev.run(dev.pipeline(programs::bytes), {xb, made, none, none, none, none}, u, up(groups, 64), words_);
                dev.run(dev.pipeline(*programs::all().at((tree && tt > 1 ? "t" : only ? "h" : "") + (tt > 1 ? "intx" + std::to_string(tt) : std::string("int")) + "_" + f.name)), {wb, tt > 1 ? made : xb, yb, ib, books, xb},
                        {n0, n1, words_, tt > 1 ? 0 : from * n0 / 4, 0, n0 / 4, n1, words, 0, 1, 0, 0, 0, bits(1), tt > 1 ? 0 : behind, 0}, up(words_, tt), up(n1, all / span * (S / wide) * 4));
                std::vector<float> y(size_t(n1) * words_);
                dev.finish_read(yb, y.data(), y.size() * 4);
                return y;
            };
            double worst = 0;
            std::vector<float> alone;
            for (U k = 0; k < most; ++k) {
                const auto y = step(k, 1);
                alone.insert(alone.end(), y.begin(), y.end());
                for (U r = 0; r < n1; ++r) {
                    const float* a = w.data() + size_t(r) * n0;
                    double sum = 0, size = 1e-9;
                    for (U i = 0; i < n0; ++i) { const double v = double(a[i]) * x[size_t(k) * n0 + i]; sum += v; size += v * v; }
                    const double e = std::abs(sum - y[r]) / std::sqrt(size);
                    worst = e <= worst ? worst : e;
                    if (!(e < 1e9)) worst = 1e9;
                }
            }
            std::string parts;   // the steps whose words differ from the same words alone
            if (brief) for (U k = 0; k < most; ++k) if (const auto y = step(k, 1, true); std::memcmp(alone.data() + size_t(k) * n1, y.data(), y.size() * 4) != 0) { parts += " 1"; break; }
            for (const bool now : {false, true}) for (const U words_ : {2u, 3u, 4u, 5u, 6u}) {
                if (now && !(dev.shuffle && groups > 8)) continue;
                tree = now; split += now;
                const auto y = step(0, words_);
                if (std::memcmp(alone.data(), y.data(), y.size() * 4) != 0) parts += " " + std::to_string(words_);
            }
            const bool ok = worst < 0.06 && parts.empty();
            bad += !ok;
            std::printf("  %-7s bytes  %slargest error %.1e  %s%s  %s\n", f.name, brief ? "short inputs, " : "", worst, parts.empty() ? "steps of 2 3 4 5 6 as one word" : "other bits than one word in steps of",
                        parts.c_str(), ok ? "ok" : "WRONG");
            }
        }
        if (split) std::printf("  %-7s split sums  %u programs and steps compared with whole sums\n", f.name, split);
        // A state that is broken must look broken in half precision too: the next product may read nothing else.
        if (spreads && std::string(f.name) == "F32") for (const float broken : {std::nanf(""), INFINITY, -INFINITY}) for (const std::string way : {"few1_F32", "norm"}) {
            std::vector<float> in = x;
            in[n0 + 9] = broken;     // the second of three inputs
            dev.upload(xb, in.data(), in.size() * 4);
            const U rows = 3, wide = way == "norm" ? n0 : n1, S = dev.subgroup_size;
            const std::vector<U> first(T, 0u);
            dev.upload(ib, first.data(), first.size() * 4);
            dev.begin();
            if (way == "norm") dev.run(dev.pipeline(programs::norm), {xb, none, yb, none, none, none},
                                       {n0, 0, 0, 0, 0, 0, rows, 0, bits(1e-6f), bits(1), 0, n0 * rows / 2 + 1}, rows);
            else dev.run(dev.pipeline(*programs::all().at(way)), {wb, xb, yb, ib, books, xb}, {n0, n1, rows, 0, 0, n0 / 4, n1, words, 0, 1, 0, 0, 0, bits(1), 0, n1 * rows * 2 + 1},
                         rows, up(n1, 256 / S / (std::min)(up(n0 / 32, S), 256 / S)));
            std::vector<float> y(size_t(wide) * rows * 3 / 2);
            dev.finish_read(yb, y.data(), y.size() * 4);
            const auto* left = reinterpret_cast<const uint16_t*>(y.data() + size_t(wide) * rows);
            size_t hidden = 0, spoiled = 0;     // broken in full and not in half precision; the reverse
            for (size_t i = 0; i < size_t(wide) * rows; ++i) {
                hidden += !std::isfinite(y[i]) && std::isfinite(half(left[i]));
                spoiled += std::isfinite(y[i]) && !std::isfinite(half(left[i]));
            }
            const bool seen = std::any_of(y.begin() + wide, y.begin() + 2 * wide, [](float v) { return !std::isfinite(v); }), ok = seen && !hidden && !spoiled;
            bad += !ok;
            std::printf("  %-8s an input of %g: %s, %zu hidden, %zu spoiled in half precision  %s\n", way.c_str(), double(broken), seen ? "seen" : "not seen", hidden, spoiled, ok ? "ok" : "WRONG");
        }
        // One word and several must give the same bits: otherwise a word written with drafts is computed differently from one written alone.
        if (spreads) for (const bool brief : {false, true}) for (const std::vector<std::string>& same : std::vector<std::vector<std::string>>{
                 {"few1_", "few2_", "few4_", "few1x2_", "few4x2_", "few8x2_"}, {"lane_", "few4x2_ ", "few8x2_ "}, {"pair2_", "pair8_", "pairx2_"}, {"gate4_", "gate4x2_"}}) {
            const std::vector<U> zero(pick.size(), 0u);
            const U from = brief ? U(x.size() / 4) + 1 : 0;
            shorts(usual);
            dev.upload(ib, zero.data(), zero.size() * 4);
            std::vector<float> first;
            for (auto way : same) {
                const bool within = way.back() == ' ';   // rows within a subgroup, as large matrices are read in a window
                if (within) way.pop_back();
                const U S = dev.subgroup_size, at_once = way.find('x') == std::string::npos ? 1 : 2, groups = n0 / 32, span = within ? 1 : (std::min)(up(groups, S), 256 / S);
                const bool pair = way[0] == 'p', gate = way[0] == 'g', lane = way[0] == 'l';
                const U out = gate ? n1 / 4 : n1, each = gate ? 1 : pair ? at_once > 1 ? 4 : U(way[4] - '0') : lane ? 1 : U(way[3] - '0');
                U wide = S;
                while (wide > 4 && wide / 2 >= groups) wide /= 2;
                dev.begin();
                const int program = dev.pipeline(*programs::all().at(way + f.name));
                if (lane) dev.run(program, {wb, xb, yb, ib, books, none}, {n0, n1, T, 0, 0, n0 / 4, n1, words, words * n1, 1, 0, 0, 0, bits(1), from}, up(n1, 4 * 128 / S), T);
                else dev.run(program, {wb, xb, yb, ib, books, xb}, {n0, out, T, 0, 0, n0 / 4, out, words, 0, 1, within ? 1u : 0u, pair ? 1u : 0u, words * n1, bits(1), from},
                             up(T, at_once), up(out, 256 / S / span * (S / wide) * each));
                std::vector<float> y(size_t(out) * T);
                dev.finish_read(yb, y.data(), y.size() * 4);
                if (first.empty()) { first = y; continue; }
                size_t other = 0;
                for (size_t k = 0; k < y.size(); ++k) other += std::memcmp(&y[k], &first[k], 4) != 0;
                bad += other != 0;
                if (other) std::printf("  %-7s %s%s and %s give other bits for %zu of %zu answers  WRONG\n", f.name, way.c_str(), within ? " within a subgroup" : "", same[0].c_str(), other, y.size());
            }
        }
        dev.upload(ib, pick.data(), pick.size() * 4);
        // The experts of a layer in two places (model.hpp): the program that writes their slots, then each place's experts by
        // itself, by two dispatches. Both together must be what one matrix with all of them gives.
        for (const std::vector<U>& lies : {std::vector<U>{0, 0x80000000u, 1}, std::vector<U>{0x80000000u, 0, 0x80000001u}})
            for (const std::string way : {"split_pair2_", "split_pair8_", "split_down_", "group_", "sidegroup_", "halfgroup_", "step_", "lane_"}) {
                const bool pair = way.rfind("split_pair", 0) == 0, down = way == "split_down_", one = way == "step_" || way == "lane_", group = !pair && !down && !one, coop = way[0] == 'h', lanes = way == "sidegroup_" || way == "lane_";
                if ((pair || down) && !(dev.subgroup_size >= 8 && dev.max_lanes >= 256)) continue;
                if (lanes && dev.subgroup_size != 32 && dev.subgroup_size != 64) continue;
                if (coop && !(dev.coop16 && dev.subgroup_size == 32 && dev.max_lanes >= 256 && dev.shared_bytes >= 45056)) continue;
                const U used = 6, tokens = down ? T / used : T, S = dev.subgroup_size, held = pair ? experts - 1 : experts;   // a pair's up is the next one
                std::vector<U> chosen = pick;
                if (pair) for (auto& c : chosen) c = (std::min)(c, experts - 2);
                dev.upload(table, lies.data(), experts * 4);
                dev.upload(ib, chosen.data(), chosen.size() * 4);
                std::vector<U> there[2];
                for (U place = 0; place < 2; ++place) for (U slot = 0; slot < held; ++slot) for (U e = 0; e < held; ++e) if (lies[e] == (place << 31 | slot)) there[place].push_back(e);
                for (U place = 0; place < 2; ++place) {
                    std::vector<U> part;
                    for (U next = 0; next <= U(pair); ++next) for (const U e : there[place]) part.insert(part.end(), packed.begin() + size_t(e + next) * n1 * words, packed.begin() + size_t(e + next + 1) * n1 * words);
                    dev.upload(matrix[place], part.data(), part.size() * 4);
                }
                dev.clear_request({yb});
                dev.begin();
                dev.run(dev.pipeline(programs::place), {ib, table, first, second, books, none}, {T}, up(T, 64), 1);
                if (coop) dev.run(halve, {xb, hb, none, none, none, none}, {T, n0, 0, n0, 0, 0, 0, 0, bits(1 / 32.0f)}, up(n0, 512), T);
                const int program = dev.pipeline(*programs::all().at(way + f.name));
                U wide = S;
                const U groups = n0 / 32 * (down ? used : 1), span = (std::min)(up(groups, S), 256 / S);
                while (wide > 4 && wide / 2 >= groups) wide /= 2;
                for (U place = 0; place < 2; ++place) {
                    const int ids = place ? second : first;
                    if (group) dev.run(program, {matrix[place], coop ? hb : xb, yb, ids, books, none}, {n0, n1, T, 0, 0, n0 / 4, n1, words, words * n1, 1, 0},
                                       up(n1, coop ? 64 : lanes ? 2 * 128 / S : 4), U(there[place].size()));
                    else if (one) dev.run(program, {matrix[place], xb, yb, ids, books, none}, {n0, n1, tokens, 0, 0, n0 / 4, n1, words, words * n1, 1, 0},
                                          up(n1, lanes ? 4 * 128 / S : 8), tokens);
                    else dev.run(program, {matrix[place], xb, yb, ids, books, xb},
                                 {n0, n1, tokens, 0, 0, n0 / 4, n1, words, words * n1, down ? used : 1, down ? place : 0, pair ? 1u : 0u, U(there[place].size()) * words * n1, bits(1)},
                                 tokens, up(n1, 256 / S / span * (S / wide) * (pair ? U(way[10] - '0') : 4u)));
                }
                std::vector<float> y(size_t(n1) * tokens);
                dev.finish_read(yb, y.data(), y.size() * 4);
                double worst = 0;
                for (U t = 0; t < tokens; ++t) for (U r = 0; r < n1; ++r) {
                    const auto product = [&](U expert, U input) {
                        const float *a = w.data() + (size_t(expert) * n1 + r) * n0, *in = x.data() + size_t(input) * n0;
                        std::pair<double, double> sum{0, 1e-9};
                        for (U i = 0; i < n0; ++i) { const double v = double(a[i]) * in[i]; sum.first += v; sum.second += v * v; }
                        return sum;
                    };
                    double want = 0, size = 1e-9;
                    if (down) for (U k = t * used; k < (t + 1) * used; ++k) { const auto [v, s] = product(chosen[k], k); want += v * x[k]; size += s * x[k] * x[k]; }
                    else if (pair) {
                        const auto [g, gs] = product(chosen[t], t);
                        const auto [u, us] = product(chosen[t] + 1, t);
                        want = g / (1 + std::exp(-g)) * u;
                        size += gs * u * u + us * g * g;
                    }
                    else std::tie(want, size) = product(chosen[t], t);
                    const double e = std::abs(want - y[size_t(t) * n1 + r]) / std::sqrt(size);
                    worst = e <= worst ? worst : e;
                    if (!(e < 1e9)) worst = 1e9;
                }
                const bool ok = worst < (coop ? 5e-3 : 1e-4);
                bad += !ok;
                std::printf("  %-7s two places, %s  largest error %.1e  %s\n", f.name, pair ? "gate and up " : down ? "summed      " : one ? (lanes ? "lane by lane" : "one by one  ") : coop ? "matrix units" : lanes ? "by lanes    " : "grouped     ", worst, ok ? "ok" : "WRONG");
            }
        dev.upload(ib, pick.data(), pick.size() * 4);
    }
    // The grouped programs hold every word that chose an expert: here all words of the largest chunk (weights.glsl) choose one.
    {
        const U m0 = 128, many = MOST_WORDS;   // Q8_0: 34 bytes hold 32 weights
        std::vector<uint8_t> raw(size_t(n1) * 2 * 136);
        for (auto& b : raw) b = uint8_t(dice());
        for (size_t b = 0; b < raw.size(); b += 34) { const uint16_t h = uint16_t(0x2c00 + dice() % 0x800); std::memcpy(raw.data() + b, &h, 2); }
        const Format* f = nullptr;
        for (const auto& each : formats()) if (each.id == Q::Q8_0) f = &each;
        const U row = row_words(*f, m0);
        std::vector<float> w(size_t(n1) * 2 * m0), in(size_t(many) * m0), y(size_t(many) * n1);
        std::vector<U> packed(size_t(n1) * 2 * row), one(many, 1);
        for (size_t r = 0; r < n1 * 2; ++r) {
            decode_row(f->id, raw.data() + r * 136, w.data() + r * m0, m0);
            align_row(*f, raw.data() + r * 136, packed.data() + r * row, m0);
        }
        for (auto& v : in) v = wave(dice);
        const int wb = dev.alloc(packed.size() * 4), inb = dev.alloc(in.size() * 4), outb = dev.alloc(y.size() * 4), all = dev.alloc(many * 4);
        dev.upload(wb, packed.data(), packed.size() * 4);
        dev.upload(inb, in.data(), in.size() * 4);
        dev.upload(all, one.data(), many * 4);
        const int hin = dev.alloc(in.size() * 2);
        for (const std::string way : {"group_", "sidegroup_", "halfgroup_"}) {
            const bool coop = way[0] == 'h', lanes = way[0] == 's';
            if (lanes && dev.subgroup_size != 32 && dev.subgroup_size != 64) continue;
            if (coop && !(dev.coop16 && dev.subgroup_size == 32 && dev.max_lanes >= 256 && dev.shared_bytes >= 47104)) continue;
            dev.begin();
            if (coop) dev.run(halve, {inb, hin, none, none, none, none}, {many, m0, 0, m0, 0, 0, 0, 0, bits(1 / 32.0f)}, up(m0, 512), many);
            dev.run(dev.pipeline(*programs::all().at(way + f->name)), {wb, coop ? hin : inb, outb, all, none, none}, {m0, n1, many, 0, 0, m0 / 4, n1, row, row * n1, 1, 0},
                    up(n1, coop ? 64 : lanes ? 256 / dev.subgroup_size : 4), 2);
            dev.finish_read(outb, y.data(), y.size() * 4);
            double worst = 0;
            for (U t = 0; t < many; ++t) for (U r = 0; r < n1; ++r) {
                const float* a = w.data() + size_t(n1 + r) * m0;
                double sum = 0, size = 1e-9;
                for (U i = 0; i < m0; ++i) { const double v = double(a[i]) * in[size_t(t) * m0 + i]; sum += v; size += v * v; }
                const double e = std::abs(sum - y[size_t(t) * n1 + r]) / std::sqrt(size);
                worst = e <= worst ? worst : e;
            }
            const bool ok = worst < (coop ? 5e-3 : 1e-4);
            bad += !ok;
            std::printf("  %-7s %u words in one expert, %s  largest error %.1e  %s\n", f->name, many, way.substr(0, way.size() - 1).c_str(), worst, ok ? "ok" : "WRONG");
        }
    }
    // The choice of the experts, one word and many: spread and flat scores, and scores of which many are equal.
    for (const std::string name : {"pick", "pick32", "pick64"}) {
        if (name.size() > 4 && name != "pick" + std::to_string(dev.subgroup_size)) continue;
        const U words = 200, most = 256;
        const int gb = dev.alloc(size_t(words) * most * 4), bb = dev.alloc(most * 4), ib = dev.alloc(size_t(words) * 8 * 4), pb = dev.alloc(size_t(words) * 8 * 4), none = dev.alloc(4096);
        const int program = dev.pipeline(*programs::all().at(name));
        U wrong = 0, seen = 0;
        double worst = 0;
        for (const U many : {256u, 60u}) for (const U used : {8u, 2u}) for (U kind = 0; kind < 4; ++kind) for (const float wide : {0.01f, 1.0f, 40.0f, 0.0f}) for (const U T : {1u, words}) {
            const bool sigmoid = kind == 1, one = kind != 2, biased = kind == 3;   // softmax made one, sigmoid, softmax left as it is, softmax with a bias
            if (kind > 1 && name != "pick") continue;
            std::vector<float> g(size_t(T) * many), bias(many, 0.0f);
            for (auto& v : g) v = wide > 0 ? wide * wave(dice) : float(dice() % 9);
            if (biased) for (auto& v : bias) v = 0.01f * wave(dice);
            dev.upload(gb, g.data(), g.size() * 4);
            dev.upload(bb, bias.data(), bias.size() * 4);
            dev.begin();
            dev.run(program, {gb, bb, ib, pb, none, none}, {T, many, used, U(sigmoid), U(biased), U(one), 0, 0, bits(0.5f)}, T);
            std::vector<U> got(size_t(T) * used);
            std::vector<float> share(got.size());
            dev.finish_read(ib, got.data(), got.size() * 4);
            dev.read(pb, share.data(), share.size() * 4);
            for (U t = 0; t < T; ++t) {
                const float* row = g.data() + size_t(t) * many;
                const double top = *std::max_element(row, row + many);
                std::vector<double> v(many);
                double all = 0, kept = 0;
                for (U i = 0; i < many; ++i) all += v[i] = sigmoid ? 1 / (1 + std::exp(-double(row[i]))) : std::exp(row[i] - top);
                if (!sigmoid) for (auto& x : v) x /= all;
                std::vector<U> order(many);
                for (U i = 0; i < many; ++i) order[i] = i;
                std::stable_sort(order.begin(), order.end(), [&](U a, U b) { return v[a] + bias[a] > v[b] + bias[b]; });
                for (U k = 0; k < used; ++k) kept += v[order[k]];
                for (U k = 0; k < used; ++k, ++seen) {
                    const U e = got[size_t(t) * used + k];
                    const double right = v[order[k]];
                    wrong += e >= many || std::abs(v[e] + bias[e] - right - bias[order[k]]) > 1e-5 * std::abs(right) + 1e-8;
                    for (U j = 0; j < k; ++j) wrong += got[size_t(t) * used + j] == e;
                    worst = (std::max)(worst, std::abs(share[size_t(t) * used + k] - 0.5 * right / (one ? (std::max)(kept, 1e-12) : 1)));
                }
            }
        }
        const bool ok = !wrong && worst < 1e-5;
        bad += !ok;
        std::printf("  %-7s %u of %u experts wrong, largest error of a share %.1e  %s\n", name.c_str(), wrong, seen, worst, ok ? "ok" : "WRONG");
    }
    // Qwen4's recurrent layers (recur.comp): its sizes, a state that is not empty, and both ways of sharing a column among lanes.
    for (const char* name : {"delta", "delta_narrow", "delta_oct"}) {
        const bool oct = name == std::string("delta_oct");
        if (name == std::string("delta") && dev.subgroup_size < 32) continue;
        if (oct && !(dev.subgroup_size == 32 && dev.clustered)) continue;
        const U words = 39, heads = 32, groups = 16, wide = 128, deep = 128, from = 2 * groups * deep + 12, apart = from + heads * wide + 8, saved = 5;
        std::vector<float> rates(size_t(words) * 2 * heads), fixed(2 * heads), in(size_t(words) * apart),
            state(size_t(heads) * wide * deep), y(size_t(words) * heads * wide), after(state.size()), kept(size_t(saved) * state.size());
        for (auto* each : {&rates, &fixed, &in, &state}) for (auto& v : *each) v = wave(dice);
        for (U t = 0; t < words; ++t) for (U i = 0; i < 2 * groups * deep; ++i) in[size_t(t) * apart + i] = wave(dice) / std::sqrt(float(deep));
        for (U h = 0; h < heads; ++h) fixed[heads + h] = -0.1f * std::abs(fixed[heads + h]) - 0.01f;   // a state forgets: it never grows by itself
        const int rb = dev.alloc(rates.size() * 4), ob = dev.alloc(y.size() * 4), fb = dev.alloc(fixed.size() * 4), sb = dev.alloc(state.size() * 4), vb = dev.alloc(in.size() * 4), hb = dev.alloc(kept.size() * 4);
        for (const auto& [buf, v] : {std::pair<int, std::vector<float>*>{rb, &rates}, {fb, &fixed}, {sb, &state}, {vb, &in}}) dev.upload(buf, v->data(), v->size() * 4);
        const float scale = 0.25f;
        dev.begin();
        dev.run(dev.pipeline(*programs::all().at(name)), {vb, rb, ob, fb, sb, hb}, {words, heads, groups, wide, deep, apart, from, saved, bits(scale)},
                up(wide, oct ? 16 : (std::max)(4u, 128 / dev.subgroup_size)), heads);
        dev.finish_read(ob, y.data(), y.size() * 4);
        dev.read(sb, after.data(), after.size() * 4);
        dev.read(hb, kept.data(), kept.size() * 4);
        double gap = 0, size = 0, gap_state = 0, size_state = 0;
        for (U h = 0; h < heads; ++h) for (U c = 0; c < wide; ++c) {
            std::vector<double> s(state.begin() + std::ptrdiff_t((size_t(h) * wide + c) * deep), state.begin() + std::ptrdiff_t((size_t(h) * wide + c + 1) * deep));
            for (U t = 0; t < words; ++t) {
                const float* q = in.data() + size_t(t) * apart + size_t(h % groups) * deep;
                const float* k = q + size_t(groups) * deep;
                const double a = rates[size_t(t) * 2 * heads + h] + fixed[h];
                const double keep = std::exp((a > 20 ? a : std::log1p(std::exp(a))) * fixed[heads + h]), take = 1 / (1 + std::exp(-double(rates[size_t(t) * 2 * heads + heads + h])));
                double known = 0, said = 0;
                for (U i = 0; i < deep; ++i) { s[i] *= keep; known += s[i] * k[i]; }
                const double step_ = take * (in[size_t(t) * apart + from + h * wide + c] - known);
                for (U i = 0; i < deep; ++i) { s[i] += step_ * k[i]; said += s[i] * q[i]; }
                const double e = said * scale - y[(size_t(t) * heads + h) * wide + c];
                gap += e * e; size += said * scale * said * scale;
                if (t < saved) for (U i = 0; i < deep; ++i) {
                    const double off = s[i] - kept[t * state.size() + (size_t(h) * wide + c) * deep + i];
                    gap_state += off * off; size_state += s[i] * s[i];
                }
            }
            for (U i = 0; i < deep; ++i) { const double e = s[i] - after[(size_t(h) * wide + c) * deep + i]; gap_state += e * e; size_state += s[i] * s[i]; }
        }
        const double worst = std::sqrt((std::max)(gap / size, gap_state / size_state));
        const bool ok = worst < 1e-4;
        bad += !ok;
        std::printf("  %-12s recurrent layers  answers and state off by %.1e  %s\n", name, worst, ok ? "ok" : "WRONG");
    }
    // The best few scores, found on the card: every one that belongs to them, and nothing left out that reaches the bar.
    const int sb = dev.alloc(3 * 248320 * 4), hb_ = dev.alloc(3 * 970 * 4), ab = dev.alloc(3 * Nearest::uints * 4);
    for (const U many : {248320u, 154880u, 65540u, 100004u}) for (const int kind : {0, 1, 2, 3, 4}) {
        const U rows = 3, blocks = Nearest::blocks(many);
        std::vector<float> s(size_t(rows) * many);
        for (auto& v : s) v = kind == 1 ? float(int(dice() % 40)) * 0.25f : (kind == 2 ? 0.05f : 2.5f) * wave(dice) - 3;   // 1: many equal. 2: nearly level
        if (kind == 3) for (U t = 0; t < rows; ++t) for (U i = 0; i < 90; ++i) s[size_t(t) * many + 700 + i] = 20 + 0.1f * wave(dice);   // the best side by side
        if (kind == 4) { s[many + 5000] = std::nanf(""); s[size_t(2) * many + many - 1] = INFINITY; }
        dev.upload(sb, s.data(), s.size() * 4);
        const std::array<U, 16> push{many, blocks, Nearest::most, Nearest::uints};
        dev.begin();
        dev.run(dev.pipeline(programs::near_blocks), {sb, hb_, none, none, none, none}, push, blocks, rows);
        dev.run(dev.pipeline(programs::near_bar), {hb_, ab, none, none, none, none}, push, rows);
        dev.run(dev.pipeline(programs::near_take), {sb, hb_, ab, none, none, none}, push, blocks, rows);
        std::vector<U> answer(size_t(rows) * Nearest::uints);
        dev.finish_read(ab, answer.data(), answer.size() * 4);
        std::string said;
        bool ok = true;
        for (U t = 0; t < rows; ++t) {
            const float* v = s.data() + size_t(t) * many;
            const bool numbers = std::all_of(v, v + many, [](float x) { return std::isfinite(x); });
            Nearest n;
            n.take(answer.data() + size_t(t) * Nearest::uints, 1);
            said += " " + std::to_string(answer[size_t(t) * Nearest::uints]);
            if (!numbers) { ok &= !n.complete && !std::isfinite(n.top); continue; }
            ok &= n.top == *std::max_element(v, v + many);
            const size_t reach = size_t(std::count_if(v, v + many, [&](float x) { return x >= n.bar; }));
            ok &= reach == answer[size_t(t) * Nearest::uints] && (reach >= Nearest::most || n.bar < n.top - 31);
            if (!n.complete) { ok &= reach > (Nearest::uints - 4) / 2; continue; }
            std::vector<U> ids(many);
            std::iota(ids.begin(), ids.end(), 0u);
            std::partial_sort(ids.begin(), ids.begin() + std::ptrdiff_t(reach), ids.end(), [&](U a, U b) { return v[a] > v[b] || (v[a] == v[b] && a < b); });
            for (size_t i = 0; i < reach; ++i) ok &= n.some[i].id == ids[i] && n.some[i].score == v[ids[i]];
        }
        bad += !ok;
        std::printf("  nearest      %u scores, kind %d: sent%s  %s\n", many, kind, said.c_str(), ok ? "ok" : "WRONG");
    }
    if (dev.shared_bytes >= 32768 && dev.max_lanes >= 256) {   // The scores of a long text's blocks, one word a workgroup and in squares, against sums in double precision.
        const U H = 4, d = 128, words_ = 70, pos = 5130, b = 4, blocks = (pos + words_) / b;
        std::vector<float> q(size_t(H) * words_ * d), k(size_t(blocks) * d), s(size_t(words_) * blocks);
        for (auto& v : q) v = wave(dice);
        for (auto& v : k) v = wave(dice);
        const int qb = dev.alloc(q.size() * 4), kb = dev.alloc(k.size() * 4), sb = dev.alloc(s.size() * 4);
        dev.upload(qb, q.data(), q.size() * 4);
        dev.upload(kb, k.data(), k.size() * 4);
        std::vector<float> first;
        for (const std::string way : {"blockscore", "blockscorem"}) {
            const bool many = way == "blockscorem";
            dev.begin();
            dev.run(dev.pipeline(*programs::all().at(way)), {qb, kb, sb, none, none, none}, {words_, H, d, pos, b, blocks}, many ? up(blocks, 256) * 4 : up(blocks, 64), many ? up(words_, 32) : words_);
            dev.finish_read(sb, s.data(), s.size() * 4);
            double worst = 0;
            size_t unlike[2]{}, seen[2]{};   // blocks before and from 1,024 on
            for (U t = 0; t < words_; ++t) for (U j = 0; j < (pos + t + 1) / b; ++j) {
                double sum = 0;
                for (U h = 0; h < H; ++h) {
                    double one = 0;
                    for (U i = 0; i < d; ++i) one += double(q[(size_t(h) * words_ + t) * d + i]) * k[size_t(j) * d + i];
                    sum += (std::max)(one, 0.0);
                }
                const float got = s[size_t(t) * blocks + j];
                worst = (std::max)(worst, std::isfinite(got) ? std::abs(got - sum) : 1e9);
                ++seen[j >= 1024];
                if (many) unlike[j >= 1024] += got != first[size_t(t) * blocks + j];
            }
            const bool ok = worst < 1e-4;
            bad += !ok;
            std::printf("  %-12s %u blocks  largest error %.1e", way.c_str(), blocks, worst);
            if (many) std::printf("; not the same bits as one word at a time: %zu of %zu before block 1024, %zu of %zu from there", unlike[0], seen[0], unlike[1], seen[1]);
            std::printf("  %s\n", ok ? "ok" : "WRONG");
            first = s;
        }
    }
    {   // Kept stretches begin and end with a rank (kept.hpp says why). No card needed: a device that only notes what it is given.
        struct Job { int id; std::array<int, 6> b; std::array<U, 16> p; U gx, gy, gz, rank; };
        struct Notes {
            std::vector<std::vector<int>> held;   // for each stretch kept: the ids of its jobs, in order
            int open = -1;
            size_t replayed = 0;
            size_t kept() const { return held.size(); }
            size_t kept_era() const { return 0; }
            int keep_open() { held.emplace_back(); return open = int(held.size()) - 1; }
            void keep_close() { open = -1; }
            void replay(int) { ++replayed; }
        } notes;
        std::vector<Job> jobs;
        // Ranks of 3 jobs; in every rank the first job changes with the step, the two others stay: so the steady runs begin inside
        // a rank. Then ranks of one steady job each, and a last rank whose second job changes.
        const auto make = [&](U step) {
            jobs.clear();
            for (U r = 0; r < 4; ++r) for (U k = 0; k < 3; ++k) jobs.push_back({int(r * 3 + k), {int(k), 0, 0, 0, 0, 0}, {k ? 0 : step}, 1, 1, 1, r});
            for (U r = 4; r < 24; ++r) jobs.push_back({int(100 + r), {1, 0, 0, 0, 0, 0}, {}, 1, 1, 1, r});
            jobs.push_back({200, {1, 0, 0, 0, 0, 0}, {}, 1, 1, 1, 24});
            jobs.push_back({201, {2, 0, 0, 0, 0, 0}, {step}, 1, 1, 1, 24});
        };
        Stretches<Job> stretches;
        bool ok = true;
        size_t stretched = 0;
        for (U step = 0; step < 4; ++step) {
            make(step);
            stretches.begin(notes, 1, true);
            stretches.put(notes, jobs, 0, jobs.size(), [&](const Job& job, bool) { if (notes.open >= 0) notes.held[size_t(notes.open)].push_back(job.id); });
            stretches.end();
        }
        for (const auto& s : notes.held) stretched += s.size();
        // Every kept stretch holds whole ranks: its first job opens a rank and its last closes one. Every step has the same
        // jobs in the same ranks, so any of them says where a job stands.
        const auto where = [&](int id) { return size_t(std::find_if(jobs.begin(), jobs.end(), [&](const Job& j) { return j.id == id; }) - jobs.begin()); };
        for (const auto& s : notes.held) {
            if (s.empty()) { ok = false; continue; }
            const size_t first = where(s.front()), last = where(s.back());
            ok &= last < jobs.size() && last - first + 1 == s.size() && (first == 0 || jobs[first - 1].rank != jobs[first].rank) && (last + 1 == jobs.size() || jobs[last + 1].rank != jobs[last].rank);
        }
        ok &= !notes.held.empty() && stretched >= Stretches<Job>::shortest && notes.replayed > 0;
        bad += !ok;
        std::printf("  kept         %zu stretches, %zu replays, each of whole ranks  %s\n", notes.held.size(), notes.replayed, ok ? "ok" : "WRONG");
    }
    std::printf(bad ? "%d programs are wrong on this card\n" : "all programs are right on this card\n", bad);
    return bad != 0;
}

// How fast each matrix program is on this card, on sizes of an 8B model. The weights are random bits, so that codebook lookups scatter.
inline int speed_test(int gpu) {
    Device dev(gpu);
    std::printf("%s\n", dev.name.c_str());
    const U n0 = 4096, n1 = 12288;
    const int none = dev.alloc(64), xb = dev.alloc(size_t(n0) * 256 * 4), yb = dev.alloc(size_t(n1) * 256 * 4), xb2 = dev.alloc(size_t(n0) * 256 * 2), halve = dev.pipeline(programs::halve), books = dev.alloc(grid_bytes().size() * 4);
    dev.upload(books, grid_bytes().data(), grid_bytes().size() * 4);
    dev.clear_request({none, xb, yb});
    std::mt19937 dice(11);
    for (const char* q : {"Q6_K", "Q4_K", "Q5_K", "Q8_0", "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S"}) {
        const Format* f = nullptr;
        for (const auto& each : formats()) if (std::string(each.name) == q) f = &each;
        const U words = row_words(*f, n0);
        std::vector<U> random(size_t(words) * n1);
        for (auto& v : random) v = U(dice());
        const int wb = dev.alloc(random.size() * 4);
        dev.upload(wb, random.data(), random.size() * 4);
        for (const std::string way : {"step_", "lane_", "lane1_", "lane2_", "lane8_", "many_", "side_", "side2x4_", "side4x4_", "coop_", "wide_", "half_", "halfwide_"}) {   // tile_ is timed below
            const auto found = programs::all().find(way + q);
            const bool wide = way.find("wide") != std::string::npos, halved = way.rfind("half", 0) == 0, coop = way[0] == 'c' || way[0] == 'w' || halved, lane = way[0] == 'l', one = lane || way == "step_", side = way.rfind("side", 0) == 0;
            if (found == programs::all().end() || (coop && !(dev.coop16 && dev.subgroup_size == 32 && dev.max_lanes >= (wide ? 512u : 256u) && dev.shared_bytes >= (wide ? 47104u : 40960u)))) continue;
            const U T = one ? 1 : dev.max_lanes >= 256 && dev.coop16 ? 256 : 16, rows = side ? way == "side_" ? 2 : U(way[4] - '0') : way.find("wide") != std::string::npos ? 128 : coop ? 64 : way == "lane1_" ? 1 : way == "lane2_" ? 2 : way == "lane8_" || way == "step_" ? 8 : 4;
            const U tokens = !side ? 8 : way == "side_" ? 8 : U(std::stoi(way.substr(6)));
            const int program = dev.pipeline(*found->second);
            double best = 1e9;
            for (int again = 0; again < 4; ++again) {
                dev.begin();
                dev.mark();
                for (int i = 0; i < 8; ++i) {
                    if (halved) dev.run(halve, {xb, xb2, none, none, none, none}, {T, n0, 0, n0, 0, 0, 0, 0, bits(1 / 32.0f)}, up(n0, 512), T);
                    dev.run(program, {wb, halved ? xb2 : xb, yb, none, books, none}, {n0, n1, T, 0, 0, n0 / 4, n1, words, 0, 1, 0},
                            up(n1, lane || side ? rows * 128 / dev.subgroup_size : rows), up(T, coop ? 64 : one ? 1 : tokens));
                }
                dev.mark();
                dev.finish();
                best = (std::min)(best, dev.times_ms.at(0) / 8);
            }
            std::printf("  %-5s %-9s %3u inputs  %8.3f ms  %7.0f G products/s  %6.0f GB/s of weights\n", q, way.c_str(), T, best,
                        double(n0) * n1 * T / best / 1e6, double(words) * 4 * n1 / best / 1e6);
        }
    }
    // The router of a mixture of experts: a small full-precision matrix against many words.
    {
        const U m0 = 2048, m1 = 256, many = 1024;
        std::vector<U> random(size_t(m0) * m1);
        for (auto& v : random) v = bits(float(int(dice() % 2001) - 1000) * 1e-3f);
        const int wb = dev.alloc(random.size() * 4), inb = dev.alloc(size_t(m0) * many * 4), outb = dev.alloc(size_t(m1) * many * 4);
        dev.upload(wb, random.data(), random.size() * 4);
        dev.clear_request({inb, outb});
        for (const std::string way : {"side_", "tile_"}) {
            if (way == "side_" && dev.subgroup_size != 32 && dev.subgroup_size != 64) continue;
            const int program = dev.pipeline(*programs::all().at(way + "F32"));
            double best = 1e9;
            for (int again = 0; again < 4; ++again) {
                dev.begin();
                dev.mark();
                for (int i = 0; i < 8; ++i)
                    dev.run(program, {wb, inb, outb, none, none, none}, {m0, m1, many, 0, 0, m0 / 4, m1, m0, 0, 1, 0},
                            up(m1, way == "tile_" ? 32 : 256 / dev.subgroup_size), up(many, way == "tile_" ? 32 : 8));
                dev.mark();
                dev.finish();
                best = (std::min)(best, dev.times_ms.at(0) / 8);
            }
            std::printf("  F32   %-9s %4u inputs of %u  %8.3f ms\n", way.c_str(), many, m0, best);
        }
    }
    return 0;
}
}  // namespace any
