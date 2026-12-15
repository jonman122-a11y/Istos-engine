// src/areas/deepseek41/ds41_main.cpp - entry point of the DeepSeek-V4.1-Flash area (istos-deepseek.exe).
//
//   inspect --native <any shard> [--vram-gib N] [--ram-gib N]
//       reads every shard, checks the configuration and every tensor, and reports the tiers' sizes and an
//       ESTIMATED expert placement. Reads the file headers only (no weights), runs no GPU code.
//   Serving is unavailable in this inspection tool.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "areas/deepseek41/ds41_weights.hpp"
#include "strata/artifact/gguf_reader.hpp"

namespace {

using namespace qe::ds41;

constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;

std::string arg_value(const std::vector<std::string>& a, const char* key, const char* fallback = "") {
    for (size_t i = 0; i + 1 < a.size(); ++i)
        if (a[i] == key) return a[i + 1];
    return fallback;
}

int inspect(const std::vector<std::string>& a) {
    const std::string native = arg_value(a, "--native");
    if (native.empty()) {
        std::fprintf(stderr, "usage: istos-deepseek inspect --native <any shard> [--vram-gib N] [--ram-gib N]\n");
        return 2;
    }
    const double vram_gib = std::atof(arg_value(a, "--vram-gib", "15").c_str());
    const double ram_gib = std::atof(arg_value(a, "--ram-gib", "28").c_str());
    std::string err;
    auto w = open_weights(native, err);
    if (!w) {
        std::fprintf(stderr, "istos-deepseek: %s\n", err.c_str());
        return 1;
    }
    const Config& c = w->cfg;
    std::printf("model: %s, %zu shards, %zu tensors, all found and checked\n",
                w->model->meta().get("general.name") ? w->model->meta().get("general.name")->s.c_str() : "?",
                w->model->size(), w->all.size());
    std::printf("trunk: %d layers, width %d, hc %d, vocab %d\n", c.n_layers, c.dim, c.hc, c.vocab);
    std::printf("attention: %d heads x %d (rope %d), q rank %d, out %d groups x rank %d, window %d\n", c.n_heads,
                c.head_dim, c.rope_dim, c.q_lora_rank, c.o_groups, c.o_lora_rank, c.window);
    std::string ratios;
    for (int l = 0; l < c.n_layers; ++l) ratios += std::to_string(c.compress(l));
    std::printf("compress ratios: %s; kv sources", ratios.c_str());
    for (int s : c.kv_source_layers) std::printf(" %d", s);
    std::printf("; indexer sources");
    for (int s : c.idx_source_layers) std::printf(" %d", s);
    std::printf(" (%d x %d, top %d; candidates from %d: %d blocks of %d)\n", c.idx_heads, c.idx_head_dim, c.idx_topk,
                c.candidate_source_layer, c.candidate_topk_blocks, c.candidate_block_size);
    std::printf("moe: %d experts, top %d, ff %d, shared %d, scale %.2f, clamp %.1f\n", c.n_experts, c.n_experts_used,
                c.ff_exp, c.n_shared, c.route_scale, c.swiglu_limit[0]);
    std::printf("engram: layers");
    for (int e : c.engram_layers) std::printf(" %d", e);
    std::printf(", n-grams up to %d, %d heads, %d rows of %d per token per layer\n", c.engram_ngram, c.engram_heads,
                c.engram_cols(), c.engram_head_dim);

    std::printf("\ntiers (bytes as stored):\n");
    for (Tier t : {Tier::Dense, Tier::Head, Tier::Embed, Tier::Experts, Tier::Engram})
        std::printf("  %-8s %8.2f GiB\n", tier_name(t), (double) w->tier_bytes(t) / kGiB);
    // stored types of everything but the routed experts and the engram table (the GPU decodes these)
    std::map<std::string, std::pair<int, uint64_t>> types;
    for (const TensorRef* r : w->all)
        if (r->tier != Tier::Experts && r->tier != Tier::Engram) {
            auto& e = types[r->info->type_name()];
            e.first++;
            e.second += r->bytes;
        }
    std::printf("\nnon-expert types (tensors, MiB):\n");
    for (const auto& [k, v] : types) std::printf("  %-8s %5d %9.2f\n", k.c_str(), v.first, (double) v.second / (1 << 20));

    // expert types and sizes per layer
    std::map<std::string, int> mix;
    uint64_t expert_total = 0, expert_max = 0;
    for (int l = 0; l < c.n_layers; ++l) {
        const auto& L = w->layers[(size_t) l];
        const std::string k = std::string(L.gate_exps.info->type_name()) + "/" + L.up_exps.info->type_name() + "/" +
                              L.down_exps.info->type_name();
        mix[k]++;
        const uint64_t b = expert_bytes(*w, l);
        expert_total += b * (uint64_t) c.n_experts;
        if (b > expert_max) expert_max = b;
    }
    std::printf("\nrouted experts (gate/up/down types: layers):\n");
    for (const auto& [k, n] : mix) std::printf("  %-24s %d\n", k.c_str(), n);
    const double mean = (double) expert_total / ((double) c.n_layers * c.n_experts);
    std::printf("  one expert: mean %.2f MB, largest %.2f MB; %d in total\n", mean / 1e6, (double) expert_max / 1e6,
                c.n_layers * c.n_experts);

    // ESTIMATED placement: the dense, head tiers on the GPU; experts in VRAM what is left, then pinned RAM
    const double per_token = (double) c.n_layers * c.n_experts_used * mean;
    const double vram_n = vram_gib * kGiB / mean, ram_n = ram_gib * kGiB / mean;
    const double all_n = (double) c.n_layers * c.n_experts;
    std::printf("\nESTIMATED placement (expert cache %.1f GiB VRAM, %.1f GiB RAM):\n", vram_gib, ram_gib);
    std::printf("  GPU, fixed: dense + head %.2f GiB\n", (double) (w->tier_bytes(Tier::Dense) + w->tier_bytes(Tier::Head)) / kGiB);
    std::printf("  experts: %.0f in VRAM (%.1f%%), %.0f in RAM (%.1f%%), %.0f from the SSD (%.1f%%)\n", vram_n,
                100 * vram_n / all_n, ram_n, 100 * ram_n / all_n, all_n - vram_n - ram_n,
                100 * (all_n - vram_n - ram_n) / all_n);
    std::printf("  routed expert bytes per token, all from storage: %.2f GB (%d reads)\n", per_token / 1e9,
                c.n_layers * c.n_experts_used);
    return 0;
}

int serve(const std::vector<std::string>& a) {
    const std::string native = arg_value(a, "--native");
    std::string err;
    auto w = native.empty() ? nullptr : open_weights(native, err);
    if (!w) {
        std::fprintf(stderr, "istos-deepseek: %s\n", native.empty() ? "--native is required" : err.c_str());
        return 1;
    }
    std::fprintf(stderr, "istos-deepseek: the model checks out (%zu tensors), but this area cannot generate yet "
                         "(CPU inspection); not ready\n", w->all.size());
    return 1;
}

}  // namespace

namespace qe::ds41 {
int dequant_command(const std::vector<std::string>& args);
int t16_check_command(const std::vector<std::string>& args);

}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const std::vector<std::string> all(argv + 1, argv + argc);
    if (argc >= 2 && std::strcmp(argv[1], "dequant") == 0) return qe::ds41::dequant_command(std::vector<std::string>(argv + 2, argv + argc));
    if (argc >= 2 && std::strcmp(argv[1], "t16-check") == 0) return qe::ds41::t16_check_command(std::vector<std::string>(argv + 2, argv + argc));

    if (argc >= 2 && std::strcmp(argv[1], "inspect") == 0) return inspect(std::vector<std::string>(argv + 2, argv + argc));
    for (const auto& s : all)
        if (s == "--serve") return serve(all);

    std::printf("Istos Engine 0.0.1 (DeepSeek-V4.1-Flash area, istos-deepseek; CPU inspection)\n");
    std::printf("commands: inspect --native <shard>, dequant --native <shard> (stdin protocol), t16-check --gguf <file> --tensor <name> --expert <index> --out <prefix>\n");
    return 0;
}
