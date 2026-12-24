// QE_EXPERT_USE=<file> (default off): how often each expert is used, apart for text that is read (prompt blocks) and text
// that is written (decode windows, guesses included: a rejected guess costs its experts too). It is what a placement list
// for a model that does not fit on the card is made from (--expert-profile; tools/placement/expert_list.py). Counting needs
// the router's choices on the host, so the forms that never bring them there (fully resident layers) are off with it: the
// words stay the same, the speed does not. The file is written again at the end of every request and holds counts only.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace qe::model {

struct ExpertUse {
    enum Kind { Read, Written, kKinds };
    std::string file;
    int layers = 0, experts = 0;
    std::vector<uint64_t> count[kKinds];   // [layer * experts + expert]

    bool on() const { return !file.empty(); }

    void open(int n_layers, int n_experts) {
        const char* v = std::getenv("QE_EXPERT_USE");
        if (v == nullptr || v[0] == '\0') return;
        file = v;
        layers = n_layers;
        experts = n_experts;
        for (auto& c : count) c.assign((size_t) layers * (size_t) experts, 0);
    }
    // a prompt block: its tokens by expert
    void read(int l, const int32_t* by_expert) {
        for (int e = 0; e < experts; ++e) count[Read][(size_t) l * (size_t) experts + (size_t) e] += (uint64_t) by_expert[e];
    }
    // a decode window: its routed entries (ids checked by the caller)
    void wrote(int l, const int32_t* id, int n) {
        for (int i = 0; i < n; ++i) ++count[Written][(size_t) l * (size_t) experts + (size_t) id[i]];
    }
    bool save() const {
        FILE* f = std::fopen(file.c_str(), "wb");
        if (f == nullptr) return false;
        std::fprintf(f, "istos expert use v1 layers %d experts %d\n", layers, experts);
        for (int k = 0; k < kKinds; ++k)
            for (int l = 0; l < layers; ++l) {
                std::fprintf(f, "%s %d", k == Read ? "read" : "written", l);
                for (int e = 0; e < experts; ++e)
                    std::fprintf(f, " %llu", (unsigned long long) count[k][(size_t) l * (size_t) experts + (size_t) e]);
                std::fputc('\n', f);
            }
        return std::fclose(f) == 0;
    }
};

}  // namespace qe::model
