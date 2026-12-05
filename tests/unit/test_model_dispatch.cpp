// Model module and CPU expert dispatch on a supplied IQ3_S GGUF (read-only, mapped; header and a few experts paged in).
// Set QE_MODEL_GGUF to shard 1 of a compatible model to run these CPU tests.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

#include "experts/dispatch.hpp"
#include "experts/formats.hpp"
#include "model/flash_next.hpp"
#include "qe_test.hpp"

namespace {

std::string model_path() {
    if (const char* p = std::getenv("QE_MODEL_GGUF")) return p;
    return {};
}

qe::model::FlashNextModel* model() {
    static std::unique_ptr<qe::model::FlashNextModel> m;
    static bool tried = false;
    if (!tried) {
        tried = true;
        const std::string path = model_path();
        if (path.empty()) {
            std::puts("  SKIP: set QE_MODEL_GGUF to shard 1 of an IQ3_S model");
            return nullptr;
        }
        if (!std::filesystem::exists(path)) {
            std::printf("  SKIP: %s not found\n", path.c_str());
            return nullptr;
        }
        std::string err;
        m = qe::model::FlashNextModel::open(path, err);
        if (!m) std::printf("  open failed: %s\n", err.c_str());
        CHECK(m != nullptr);
    }
    return m.get();
}

std::vector<float> random_activation(int64_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> d(0.0f, 1.0f);
    std::vector<float> x((size_t) n);
    for (auto& v : x) v = d(rng);
    return x;
}

}  // namespace

TEST(model_geometry_and_layer_tensors) {
    auto* m = model();
    if (!m) return;
    const auto& g = m->geometry();
    CHECK(g.n_layers == 48 && g.n_embd == 2560 && g.hc == 4 && g.n_expert == 512 && g.n_expert_used == 10);
    CHECK(m->kind(46) == qe::model::LayerKind::Gdn);
    CHECK(m->kind(47) == qe::model::LayerKind::Attention);
    std::string err;
    qe::model::LayerTensors l46, l47;
    CHECK(m->layer(46, l46, err));
    if (!err.empty()) std::printf("  %s\n", err.c_str());
    CHECK(m->layer(47, l47, err));
    // STRATA_PATH_INVENTORY section 0: layer 47 is IQ4_XS gate/up + IQ4_NL down; layer 46 one of the IQ3 kinds
    CHECK(l47.experts.gate_up_type == 23 && l47.experts.down_type == 20);
    CHECK(l46.experts.down_type == 20);
    CHECK(l46.experts.gate_up_type == 18 || l46.experts.gate_up_type == 21 || l46.experts.gate_up_type == 22);
    // per-expert blobs from the registry's block geometry. Layer 47 (IQ4_XS gate/up + IQ4_NL down) is the largest,
    // 2,662,400 B: 3800 cache slots x 2,662,400 B = 9648.4 MiB, the measured expert cache (AGENTS.md); the
    // inventory's "largest blob 2,329,600 B" (IQ3_S + IQ4_NL) left layer 47 out.
    CHECK(l47.experts.blob_bytes() == 2662400);
    CHECK(l46.experts.blob_bytes() > 1500000 && l46.experts.blob_bytes() < 2662400);
    CHECK(l46.get("ssm_conv1d.weight") != nullptr && l46.get("attn_q.weight") == nullptr);
    CHECK(l47.get("indexer.q_proj.weight") != nullptr && l47.get("ssm_a") == nullptr);
    CHECK(l47.get("attn_output.weight")->type == 8);   // Q8_0
    CHECK(!m->layer(48, l47, err));
}

TEST(model_every_layer_resolves) {
    auto* m = model();
    if (!m) return;
    std::string err;
    int gdn = 0, attn = 0;
    for (int l = 0; l < 48; ++l) {
        qe::model::LayerTensors lt;
        const bool ok = m->layer(l, lt, err);
        if (!ok) std::printf("  layer %d: %s\n", l, err.c_str());
        CHECK(ok);
        (lt.kind == qe::model::LayerKind::Gdn ? gdn : attn) += 1;
        CHECK(qe::format_info(lt.experts.gate_up_type).has_value() && qe::format_info(lt.experts.down_type).has_value());
    }
    CHECK(gdn == 36 && attn == 12);
}

TEST(cpu_expert_bitwise_equals_ggml_one_token) {
    auto* m = model();
    if (!m) return;
    std::string err;
    for (int layer : {46, 47}) {
        qe::model::LayerTensors lt;
        CHECK(m->layer(layer, lt, err));
        qe::experts::CpuExpertKernel k;
        CHECK(qe::experts::bind_cpu_expert(lt.experts.gate_up_type, lt.experts.down_type, lt.experts.n_embd,
                                           lt.experts.n_ff, k, err));
        CHECK(k.blob_bytes == lt.experts.blob_bytes());   // Strata's blob layout = the registry's sizes
        for (int expert : {0, 211, 511}) {
            std::vector<uint8_t> blob;
            CHECK(m->expert_blob(lt, expert, blob, err));
            const auto x = random_activation(lt.experts.n_embd, 1000u + (uint32_t) expert);
            std::vector<float> y((size_t) lt.experts.n_embd), ref((size_t) lt.experts.n_embd);
            qe::experts::cpu_expert_forward(k, blob.data(), x.data(), 1, y.data());
            CHECK(qe::experts::ggml_expert_reference(lt.experts.gate_up_type, lt.experts.down_type, lt.experts.n_embd,
                                                     lt.experts.n_ff, blob.data(), x.data(), ref.data()));
            int diff = 0;
            for (size_t i = 0; i < y.size(); ++i) diff += std::memcmp(&y[i], &ref[i], 4) != 0;
            if (diff) std::printf("  layer %d expert %d: %d of %zu outputs differ from ggml\n", layer, expert, diff, y.size());
            CHECK(diff == 0);
            // the semantic check: float64 on dequantized weights, unrounded activations
            std::vector<double> y64((size_t) lt.experts.n_embd);
            CHECK(qe::experts::f64_expert_reference(lt.experts.gate_up_type, lt.experts.down_type, lt.experts.n_embd,
                                                    lt.experts.n_ff, blob.data(), x.data(), y64.data()));
            double se = 0, sr = 0;
            for (size_t i = 0; i < y.size(); ++i) { se += (y[i] - y64[i]) * (y[i] - y64[i]); sr += y64[i] * y64[i]; }
            const double rel = std::sqrt(se / sr);
            if (rel > 0.02) std::printf("  layer %d expert %d: rel L2 vs f64 %.4g\n", layer, expert, rel);
            CHECK(rel < 0.02);   // activation rounding (Q8_K / Q8_0) only
        }
    }
}

TEST(cpu_expert_group_matches_lone_tokens_where_strata_says_so) {
    // Strata's multi-token kernels (AVX-512 gate/up for IQ2_S/IQ3_XXS/IQ3_S, AVX-2 IQ4_NL down) serve groups of >= 2
    // tokens. Their rounding may differ from ggml's lone-token dot (#152); this measures it instead of assuming.
    auto* m = model();
    if (!m) return;
    std::string err;
    for (int layer : {46, 47}) {
        qe::model::LayerTensors lt;
        CHECK(m->layer(layer, lt, err));
        qe::experts::CpuExpertKernel k;
        CHECK(qe::experts::bind_cpu_expert(lt.experts.gate_up_type, lt.experts.down_type, lt.experts.n_embd,
                                           lt.experts.n_ff, k, err));
        std::vector<uint8_t> blob;
        CHECK(m->expert_blob(lt, 77, blob, err));
        const int nt = 3;
        std::vector<float> x;
        for (int t = 0; t < nt; ++t) {
            auto xt = random_activation(lt.experts.n_embd, 50u + (uint32_t) t);
            x.insert(x.end(), xt.begin(), xt.end());
        }
        std::vector<float> yg((size_t) nt * lt.experts.n_embd), y1((size_t) lt.experts.n_embd);
        qe::experts::cpu_expert_forward(k, blob.data(), x.data(), nt, yg.data());
        double worst = 0;
        int differ = 0;
        for (int t = 0; t < nt; ++t) {
            qe::experts::cpu_expert_forward(k, blob.data(), x.data() + (size_t) t * lt.experts.n_embd, 1, y1.data());
            double se = 0, sr = 0;
            for (int64_t i = 0; i < lt.experts.n_embd; ++i) {
                const float a = yg[(size_t) t * lt.experts.n_embd + i], b = y1[(size_t) i];
                differ += std::memcmp(&a, &b, 4) != 0;
                se += (double) (a - b) * (a - b);
                sr += (double) b * b;
            }
            worst = std::max(worst, std::sqrt(se / sr));
        }
        std::printf("  layer %d (gate/up type %d): group of %d vs lone tokens: %d outputs differ, worst rel %.3g\n",
                    layer, lt.experts.gate_up_type, nt, differ, worst);
        CHECK(worst < 1e-3);   // a rounding difference, never a different computation
    }
}

TEST(cpu_expert_in_row_pieces_is_bitwise_the_whole_expert) {
    // the engine's workers share one expert in row ranges; any partition must give the bits of one call
    auto* m = model();
    if (!m) return;
    std::string err;
    for (int layer : {10, 20, 46, 47}) {   // 20: a Q2_0 down layer in this pack takes Strata's own Q2_0 kernels
        qe::model::LayerTensors lt;
        CHECK(m->layer(layer, lt, err));
        qe::experts::CpuExpertKernel k;
        CHECK(qe::experts::bind_cpu_expert(lt.experts.gate_up_type, lt.experts.down_type, lt.experts.n_embd,
                                           lt.experts.n_ff, k, err));
        std::vector<uint8_t> blob;
        CHECK(m->expert_blob(lt, 123, blob, err));
        const int N = (int) lt.experts.n_embd, FF = (int) lt.experts.n_ff;
        for (int nt : {1, 3}) {
            std::vector<float> x;
            for (int t = 0; t < nt; ++t) {
                auto xt = random_activation(lt.experts.n_embd, 900u + (uint32_t) t);
                x.insert(x.end(), xt.begin(), xt.end());
            }
            std::vector<float> whole((size_t) nt * N), parts((size_t) nt * N);
            qe::experts::cpu_expert_forward(k, blob.data(), x.data(), nt, whole.data());
            for (int pieces : {2, 3, 5, 16}) {
                auto bound = [](int total, int piece, int n) {
                    return piece >= n ? total : std::min(total, ((int) ((int64_t) total * piece / n) + 63) / 64 * 64);
                };
                qe::experts::CpuExpertRun r;
                r.begin(k, blob.data(), x.data(), nt, parts.data());
                for (int p = pieces - 1; p >= 0; --p) r.gate_up(bound(FF, p, pieces), bound(FF, p + 1, pieces));   // any order
                r.mid();
                for (int p = 0; p < pieces; ++p) r.down(bound(N, p, pieces), bound(N, p + 1, pieces));
                const bool same = std::memcmp(whole.data(), parts.data(), whole.size() * 4) == 0;
                if (!same) std::printf("  layer %d, %d tokens, %d pieces: differs\n", layer, nt, pieces);
                CHECK(same);
            }
        }
    }
}
