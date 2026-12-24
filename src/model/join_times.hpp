// QE_JOIN_TIMES=1 or =<file> (default off): who waits for whom when a layer's experts are split between the card and
// the processor. The card runs the experts it holds while the processor computes the missing ones; the rows are
// joined at the end of the layer. This measures, per layer of a decode window, what the card did and what it waited for:
//   front    the mixer and the router                      early    the resident experts and the shared expert
//   plan     idle until the host had queued the misses     copy     the missing experts' copies over PCIe
//   miss     their kernels                                 wait     idle until the processor's rows were ready
//   up       those rows' copies, if copies bring them      combine  the layer's last kernels (with QE_HOST_READS they fetch the rows)
// and on the host clock how long the plan, the queueing and the processor's experts took. The marks are CUDA events on
// the streams the work runs on already, read after the window's own final wait: no added wait, no other placement, the
// same arithmetic. With a file, one line per layer and window (for a replay of other splits).
// Measure what finishes last before moving any work.
#pragma once

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include <cuda_runtime.h>

namespace qe::model {

struct JoinTimes {
    enum Mark { Start, Routed, Early, CopyStart, CopyEnd, Missed, Join, RowsUp, Done, kMarks };
    enum HostMark { Woke, Decided, Queued, Computed, kHost };
    using Clock = std::chrono::steady_clock;
    struct Layer {
        std::array<cudaEvent_t, kMarks> ev{};
        std::array<Clock::time_point, kHost> host{};
        uint32_t mask = 0, host_mask = 0;
        int T = 0, hits = 0, copied = 0, computed = 0, copied_rows = 0, computed_rows = 0;
    };
    enum Part { Front, Resident, Plan, Copy, Miss, Wait, Up, Combine, kParts };
    struct Sum {
        double part[kParts] = {}, host[kHost] = {}, lead = 0;
        long layers = 0, windows = 0, copied = 0, computed = 0, computed_rows = 0, split = 0, card_last = 0;
    };

    bool on = false;
    FILE* file = nullptr;
    long win = 0;
    std::vector<Layer> layers;
    std::array<Sum, 9> sums{};   // by window width

    ~JoinTimes() {
        for (Layer& s : layers)
            for (cudaEvent_t e : s.ev)
                if (e != nullptr) cudaEventDestroy(e);
        if (file != nullptr) std::fclose(file);
    }

    void open(int n_layers) {
        const char* v = std::getenv("QE_JOIN_TIMES");
        if (v == nullptr || v[0] == '\0' || std::string(v) == "0") return;
        on = true;
        layers.resize((size_t) n_layers);
        if (std::string(v) == "1") return;
        file = std::fopen(v, "w");
        if (file == nullptr) return;
        std::setvbuf(file, nullptr, _IOFBF, 1 << 20);
        std::fprintf(file, "win,layer,T,hits,copied,computed,copied_rows,computed_rows,front,early,plan,copy,miss,wait,up,combine,"
                           "host_decide,host_queue,host_compute,card_after_route\n");
    }

    void mark(int k, Mark i, cudaStream_t s) {
        if (!on) return;
        Layer& a = layers[(size_t) k];
        if (i == Start) { a.mask = a.host_mask = 0; a.T = 0; }
        if (a.ev[i] == nullptr && cudaEventCreate(&a.ev[i]) != cudaSuccess) { (void) cudaGetLastError(); return; }
        if (cudaEventRecord(a.ev[i], s) != cudaSuccess) { (void) cudaGetLastError(); return; }
        a.mask |= 1u << i;
    }
    void mark_first(int k, Mark i, cudaStream_t s) {
        if (on && !(layers[(size_t) k].mask & (1u << i))) mark(k, i, s);
    }
    void host(int k, HostMark i) {
        if (!on) return;
        layers[(size_t) k].host[i] = Clock::now();
        layers[(size_t) k].host_mask |= 1u << i;
    }
    // the window's routed entries (T rows of K) and who computes them: 0 the card, 1 the card after a copy, -1 the processor
    void split(int k, const int32_t* id, const int* kind, int T, int K) {
        if (!on) return;
        Layer& a = layers[(size_t) k];
        a.T = T;
        a.hits = a.copied = a.computed = a.copied_rows = a.computed_rows = 0;
        for (int i = 0; i < T * K; ++i) {
            bool first = true;
            for (int j = 0; j < i && first; ++j) first = id[j] != id[i];
            if (kind[i] == 0) a.hits += first;
            else if (kind[i] == 1) { a.copied += first; ++a.copied_rows; }
            else if (kind[i] == -1) { a.computed += first; ++a.computed_rows; }
        }
    }

    // after the window's final wait: every event has completed
    void collect() {
        if (!on) return;
        std::array<bool, 9> seen{};
        for (size_t k = 0; k < layers.size(); ++k) {
            Layer& a = layers[k];
            const uint32_t need = (1u << Start) | (1u << Routed) | (1u << Early) | (1u << Done);
            if ((a.mask & need) != need || a.T < 1 || a.T > 8) { a.mask = 0; continue; }
            auto ms = [&](Mark i, Mark j) -> double {
                float x = 0.f;
                if (!(a.mask & (1u << i)) || !(a.mask & (1u << j))) return 0.0;
                if (cudaEventElapsedTime(&x, a.ev[i], a.ev[j]) != cudaSuccess) { (void) cudaGetLastError(); return 0.0; }
                return x > 0.f ? (double) x : 0.0;
            };
            auto host_ms = [&](HostMark i, HostMark j) -> double {
                if (!(a.host_mask & (1u << i)) || !(a.host_mask & (1u << j))) return 0.0;
                return std::chrono::duration<double, std::milli>(a.host[j] - a.host[i]).count();
            };
            const Mark last = (a.mask & (1u << Missed)) ? Missed : Early;   // the card's own experts are done
            const double p[kParts] = {ms(Start, Routed), ms(Routed, Early), ms(Early, CopyStart), ms(CopyStart, CopyEnd),
                                      ms((a.mask & (1u << CopyEnd)) ? CopyEnd : Early, Missed), ms(last, Join), ms(Join, RowsUp),
                                      ms((a.mask & (1u << RowsUp)) ? RowsUp : (a.mask & (1u << Join)) ? Join : last, Done)};
            const double h[kHost] = {0.0, host_ms(Woke, Decided), host_ms(Decided, Queued), host_ms(Queued, Computed)};
            const double card = ms(Routed, last);
            Sum& s = sums[(size_t) a.T];
            for (int i = 0; i < kParts; ++i) s.part[i] += p[i];
            for (int i = 0; i < kHost; ++i) s.host[i] += h[i];
            ++s.layers;
            s.copied += a.copied;
            s.computed += a.computed;
            s.computed_rows += a.computed_rows;
            if (a.computed > 0) {   // did the processor finish before the card? (the host woke just after the routing)
                const double lead = card - (h[Decided] + h[Queued] + h[Computed]);
                ++s.split;
                if (lead > 0) { ++s.card_last; s.lead += lead; }
            }
            seen[(size_t) a.T] = true;
            if (file != nullptr)
                std::fprintf(file, "%ld,%zu,%d,%d,%d,%d,%d,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n", win, k, a.T, a.hits,
                             a.copied, a.computed, a.copied_rows, a.computed_rows, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], h[1], h[2], h[3], card);
            a.mask = 0;
        }
        for (size_t t = 0; t < seen.size(); ++t) sums[t].windows += seen[t];
        ++win;
    }

    // per window (one decode step), by how many tokens it held; then the sums start again
    std::string report() {
        std::string out;
        static const char* names[kParts] = {"front", "early", "plan", "copy", "miss", "wait", "up", "combine"};
        for (size_t t = 1; t < sums.size(); ++t) {
            Sum& s = sums[t];
            if (s.windows == 0) continue;
            const double w = (double) s.windows;
            char b[256];
            std::snprintf(b, sizeof b, "; join T%zu (%ld windows), card ms/window:", t, s.windows);
            out += b;
            for (int i = 0; i < kParts; ++i) { std::snprintf(b, sizeof b, " %s %.2f", names[i], s.part[i] / w); out += b; }
            std::snprintf(b, sizeof b, "; processor %.2f (plan %.2f, queue %.2f); experts copied %.1f, computed %.1f (%.1f rows); card last in %ld of %ld split layers, by %.0f us",
                          s.host[Computed] / w, s.host[Decided] / w, s.host[Queued] / w, (double) s.copied / w, (double) s.computed / w,
                          (double) s.computed_rows / w, s.card_last, s.split, s.card_last ? 1e3 * s.lead / (double) s.card_last : 0.0);
            out += b;
            s = Sum{};
        }
        if (file != nullptr) std::fflush(file);
        return out;
    }
};

}  // namespace qe::model
