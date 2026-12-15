// `istos trellis-check`: the GPU trellis expert kernel against the reference decode, on real experts.
//
//   istos trellis-check --dir <stacked files> --layer L --experts a,b,c [--tokens T] [--seed S] --out <file>
//
// For each listed expert of the layer and T random activation rows it runs the engine's launches for that expert
// (trellis_mv per projection at the expert's own widths; trellis_gemm with --gemm; trellis_mv_multi with --multi),
// compares the rows with the engine's reference decode (CPU, double sums) and writes a record for the Python harness
// (tests/parity/trellis_parity.py), which recomputes the same rows from trellis_format.decode:
//   int32 magic 'QTC2', layer, n_experts, T, n_embd, n_ff, k_gu, k_d;  int32 experts[n];  int32 k_gate[n], k_up[n],
//   k_down[n];  float32 x[T][n_embd];  float32 y[n_experts][T][n_embd]
// Accuracy only, a few MiB of VRAM: a half GPU lease is enough.
//
// --multi (decode path only): the experts go through trellis_mv_multi as the engine's QE_TRELLIS_MULTI launches them
// (gate and up in one launch, then down), with the tokens split into two runs and the hidden rows written in reverse
// token order, so run rebasing and non-identity x_row/out_row are exercised. A table equal to the 3INST code is
// marked computed, so it takes the computed path (the multi launches are always the two-word kernels now; the engine's
// QE_TRELLIS_TWOWORD and QE_TRELLIS_COMPUTED switches were retired). The kernels promise the
// same bits as the staged kernel: tests/parity/trellis_parity.py --variants runs this command under each variant and
// compares the written rows byte for byte (Zeus review 01, K3).
#include <cstdlib>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "model/trellis_expert.hpp"
#include "model/trellis_gemm.hpp"
#include "model/fp8_expert.hpp"
#include "model/trellis_pack.hpp"
#include "strata/core/geometry.hpp"

namespace qe {

int trellis_check_command(const std::vector<std::string>& args) {
    std::string dir, out_file;
    int layer = -1, T = 1;
    uint32_t seed = 1;
    std::vector<int> experts;
    bool gemm = false;   // --gemm: the batched prompt path's grouped product (model/trellis_gemm.hpp) instead
    bool multi = false;  // --multi: the decode path through trellis_mv_multi (see above)
    // this build's expert shapes: Flash-Next 2560 / 640 / 512 experts, Qwen4-35B-A3B 2048 / 512 / 256
    const auto& geo = strata::core::kCompiledGeometry;
    const int64_t N = geo.n_embd, FF = geo.n_ff, NE = geo.n_expert;
    for (size_t i = 0; i < args.size(); ++i) {
        const std::string& a = args[i];
        auto val = [&]() -> std::string { return i + 1 < args.size() ? args[++i] : std::string(); };
        if (a == "--dir") dir = val();
        else if (a == "--layer") layer = std::atoi(val().c_str());
        else if (a == "--tokens") T = std::atoi(val().c_str());
        else if (a == "--seed") seed = (uint32_t) std::atoll(val().c_str());
        else if (a == "--out") out_file = val();
        else if (a == "--gemm") gemm = true;
        else if (a == "--multi") multi = true;
        else if (a == "--experts") {
            std::stringstream ss(val());
            std::string item;
            while (std::getline(ss, item, ',')) experts.push_back(std::atoi(item.c_str()));
        } else { std::fprintf(stderr, "trellis-check: unknown argument %s\n", a.c_str()); return 2; }
    }
    if (multi && gemm) { std::fprintf(stderr, "trellis-check: --multi is the decode path; not with --gemm\n"); return 2; }
    if (dir.empty() || out_file.empty() || layer < 0 || experts.empty() || T < 1 || T > (gemm ? 256 : 64)) {
        std::fprintf(stderr, "trellis-check: --dir, --layer, --experts and --out are required; --tokens is 1..64 (1..256 with --gemm)\n");
        return 2;
    }
    std::string err;
    auto tl = model::TrellisLayer::open(dir, layer, N, FF, NE, err);
    if (!tl) { std::fprintf(stderr, "trellis-check: %s\n", err.c_str()); return 1; }
    for (int e : experts)
        if (e < 0 || e >= NE) { std::fprintf(stderr, "trellis-check: expert %d outside the layer\n", e); return 2; }
    // every expert at its own bit widths (a mixed pack) and with its own files' tables
    const int n_exp = (int) experts.size(), n_ent = n_exp * T;
    std::vector<int32_t> kg((size_t) n_exp), ku((size_t) n_exp), kd((size_t) n_exp);
    std::vector<size_t> bbytes((size_t) n_exp);
    for (int i = 0; i < n_exp; ++i) {
        const int e = experts[(size_t) i];
        kg[(size_t) i] = tl->gate.k(e); ku[(size_t) i] = tl->up.k(e); kd[(size_t) i] = tl->down.k(e);
        bbytes[(size_t) i] = tl->blob_bytes(e);
    }
    const size_t blob_bytes = tl->blob_bytes();
    const bool fp8 = tl->fp8();
    std::fprintf(stderr, "trellis-check: layer %d (%s), largest blob %zu bytes, %d experts x %d tokens%s\n", layer,
                 fp8 ? "FP8 pack" : tl->mixed() ? "mixed bit widths" : "uniform", blob_bytes, n_exp, T, gemm ? ", batched product" : "");

    // host inputs
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x((size_t) T * (size_t) N);
    for (auto& v : x) v = nd(rng);
    std::vector<std::vector<uint8_t>> blobs((size_t) n_exp);
    for (int i = 0; i < n_exp; ++i) {
        blobs[(size_t) i].resize(bbytes[(size_t) i]);
        tl->copy_blob(experts[(size_t) i], blobs[(size_t) i].data());
    }

    // device
    auto ok = [&](cudaError_t c, const char* what) {
        if (c == cudaSuccess) return true;
        std::fprintf(stderr, "trellis-check: %s: %s\n", what, cudaGetErrorString(c));
        return false;
    };
    cudaStream_t cs = nullptr;
    void *d_blob = nullptr, *d_lut = nullptr, *d_x = nullptr, *d_x16 = nullptr, *d_scratch = nullptr, *d_out = nullptr, *d_tab = nullptr;
    const size_t blob_al = (blob_bytes + 255) & ~(size_t) 255;
    // the entry tables' layout below: tok, ent, runs (64-aligned), then 3T segment pointers and the row bounds
    // (Zeus review 01, K1: T * 16 + 4096 was too small above 202 tokens)
    const size_t tab_bytes = (((size_t) (3 * T + 2) * 4 + 63) & ~(size_t) 63) + (size_t) (3 * T) * 8 + 64;
    if (!ok(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking), "stream") ||
        !ok(cudaMalloc(&d_blob, blob_al * (size_t) n_exp), "blobs") || !ok(cudaMalloc(&d_lut, (size_t) n_exp * 3 * 8192), "tables") ||
        !ok(cudaMalloc(&d_x, x.size() * 4), "x") || !ok(cudaMalloc(&d_x16, x.size() * 2), "x16") ||
        !ok(cudaMalloc(&d_scratch, (size_t) T * (size_t) FF * (4 + 4 + 2) + (size_t) T * (size_t) (3 * FF) * 4 + 4096), "scratch") ||
        !ok(cudaMalloc(&d_out, (size_t) n_ent * (size_t) N * 4), "out") || !ok(cudaMalloc(&d_tab, tab_bytes), "entry tables"))
        return 1;
    // an FP8 pack: the edit direction, and the segments' region offsets
    float* d_dir = nullptr;
    const int64_t wo_gu = fp8 ? tl->gate.files[0]->fp8_weight_offset() : 0, wo_d = fp8 ? tl->down.files[0]->fp8_weight_offset() : 0;
    const int64_t edit_off = fp8 ? tl->down.files[0]->fp8_edit_offset() : 0;
    if (fp8 && (!ok(cudaMalloc((void**) &d_dir, (size_t) N * 4), "direction") ||
                !ok(cudaMemcpy(d_dir, tl->edit_dir.data(), (size_t) N * 4, cudaMemcpyHostToDevice), "direction upload")))
        return 1;
    bool up = ok(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x upload") &&
              ok(cudaMemset(d_out, 0, (size_t) n_ent * (size_t) N * 4), "out zero");
    const model::TrellisProj* projs[3] = {&tl->gate, &tl->up, &tl->down};
    for (int i = 0; i < n_exp && up; ++i) {
        up = ok(cudaMemcpy((uint8_t*) d_blob + (size_t) i * blob_al, blobs[(size_t) i].data(), bbytes[(size_t) i], cudaMemcpyHostToDevice), "blob upload");
        for (int q = 0; q < 3 && up && !fp8; ++q)
            up = ok(cudaMemcpy((uint8_t*) d_lut + ((size_t) i * 3 + (size_t) q) * 8192, projs[q]->lut(experts[(size_t) i]), 8192, cudaMemcpyHostToDevice), "table");
    }
    if (!up) return 1;
    // per expert: its T tokens through the same launches the engine makes (trellis_mv per projection and k in decode
    // windows, trellis_gemm per projection and k in the prompt path), each with the expert's segment pointers
    std::vector<int32_t> tok((size_t) T), ent((size_t) T), runs = {0, T};
    for (int t = 0; t < T; ++t) { tok[(size_t) t] = t; ent[(size_t) t] = t; }
    int32_t* d_tok = (int32_t*) d_tab;
    int32_t* d_ent = d_tok + T;
    int32_t* d_runs = d_ent + T;
    unsigned long long* d_seg = (unsigned long long*) ((uint8_t*) d_tab + (((size_t) (3 * T + 2) * 4 + 63) & ~(size_t) 63));
    int32_t* d_rows = (int32_t*) (d_seg + 3 * T);
    if (!ok(cudaMemcpy(d_tok, tok.data(), (size_t) T * 4, cudaMemcpyHostToDevice), "rows") ||
        !ok(cudaMemcpy(d_ent, ent.data(), (size_t) T * 4, cudaMemcpyHostToDevice), "rows") ||
        !ok(cudaMemcpy(d_runs, runs.data(), 8, cudaMemcpyHostToDevice), "runs"))
        return 1;
    // --multi: the reversed hidden-row order and the two runs
    int32_t* d_aux = nullptr;
    int n_runs2 = 1;
    int cflag[3] = {0, 0, 0};   // per projection of the current expert: its table is the 3INST code
    std::vector<uint16_t> code3((size_t) 4096);
    if (multi) {
        std::vector<int32_t> aux((size_t) T + 3);
        for (int t = 0; t < T; ++t) aux[(size_t) t] = T - 1 - t;
        if (T >= 2) { aux[(size_t) T] = 0; aux[(size_t) T + 1] = T / 2; aux[(size_t) T + 2] = T; n_runs2 = 2; }
        else { aux[(size_t) T] = 0; aux[(size_t) T + 1] = T; }
        if (!ok(cudaMalloc((void**) &d_aux, aux.size() * 4), "multi rows") ||
            !ok(cudaMemcpy(d_aux, aux.data(), aux.size() * 4, cudaMemcpyHostToDevice), "multi rows"))
            return 1;
        if (!fp8 && !model::trellis_code3inst_table(code3.data(), cs)) { std::fprintf(stderr, "trellis-check: 3INST table\n"); return 1; }
        std::fprintf(stderr, "trellis-check: --multi, %d run(s); two-word kernels\n", n_runs2);
    }
    long n_computed = 0;
    std::vector<float> y((size_t) n_ent * (size_t) N);
    try {
        model::trellis_round_fp16((const float*) d_x, d_x16, (int64_t) x.size(), cs);
        for (int i = 0; i < n_exp; ++i) {
            const uint8_t* b = (const uint8_t*) d_blob + (size_t) i * blob_al;
            const size_t gs = tl->gate_bytes(experts[(size_t) i]), us = tl->up_bytes(experts[(size_t) i]);
            unsigned long long seg[3] = {(unsigned long long) b, (unsigned long long) (b + gs), (unsigned long long) (b + gs + us)};
            const void* lut[3] = {(uint8_t*) d_lut + (size_t) i * 3 * 8192, (uint8_t*) d_lut + ((size_t) i * 3 + 1) * 8192,
                                  (uint8_t*) d_lut + ((size_t) i * 3 + 2) * 8192};
            float* outi = (float*) d_out + (size_t) i * (size_t) T * (size_t) N;
            if (gemm) {
                float* GU = (float*) d_scratch;
                float* H = GU + (size_t) T * (size_t) (2 * FF);
                if (!ok(cudaMemcpyAsync(d_seg, seg, 24, cudaMemcpyHostToDevice, cs), "segments")) return 1;
                const int32_t lohi[2] = {0, T};
                if (!ok(cudaMemcpyAsync(d_rows, lohi, 8, cudaMemcpyHostToDevice, cs), "rows")) return 1;
                if (fp8) {
                    model::fp8_gemm(d_seg + 0, d_rows, d_rows + 1, 1, T, (const float*) d_x, d_tok, N, GU, 2 * FF, 0, (int) FF, (int) N, wo_gu, cs);
                    model::fp8_gemm(d_seg + 1, d_rows, d_rows + 1, 1, T, (const float*) d_x, d_tok, N, GU, 2 * FF, (int) FF, (int) FF, (int) N, wo_gu, cs);
                    model::trellis_swiglu_rows(GU, H, 0, T, (int) FF, cs);
                    model::fp8_gemm(d_seg + 2, d_rows, d_rows + 1, 1, T, H, nullptr, FF, outi, N, 0, (int) N, (int) FF, wo_d, cs);
                    model::fp8_edit_rows(d_seg + 2, d_rows, d_rows + 1, 1, T, edit_off, H, outi, N, d_dir, (int) N, (int) FF, cs);
                    if (!ok(cudaStreamSynchronize(cs), "expert sync")) return 1;
                    continue;
                }
                model::trellis_gemm(d_seg + 0, 0, d_rows, d_rows + 1, 1, T, (const float*) d_x, d_tok, N, GU, 2 * FF, 0, (int) FF, (int) N, kg[(size_t) i], lut[0], cs);
                model::trellis_gemm(d_seg + 1, 0, d_rows, d_rows + 1, 1, T, (const float*) d_x, d_tok, N, GU, 2 * FF, (int) FF, (int) FF, (int) N, ku[(size_t) i], lut[1], cs);
                model::trellis_swiglu_rows(GU, H, 0, T, (int) FF, cs);
                model::trellis_gemm(d_seg + 2, 0, d_rows, d_rows + 1, 1, T, H, nullptr, FF, outi, N, 0, (int) N, (int) FF, kd[(size_t) i], lut[2], cs);
            } else {
                float* g = (float*) d_scratch;
                float* u = g + (size_t) T * (size_t) FF;
                void* h = u + (size_t) T * (size_t) FF;
                std::vector<unsigned long long> sp((size_t) 3 * T);
                for (int q = 0; q < 3; ++q)
                    for (int t = 0; t < T; ++t) sp[(size_t) (q * T + t)] = seg[q];
                if (!ok(cudaMemcpyAsync(d_seg, sp.data(), sp.size() * 8, cudaMemcpyHostToDevice, cs), "segments") ||
                    !ok(cudaMemsetAsync(g, 0, (size_t) T * (size_t) FF * 8, cs), "scratch zero"))
                    return 1;
                if (fp8) {
                    model::fp8_mv(d_seg, d_runs, 1, d_tok, d_x16, N, d_ent, g, FF, wo_gu, (int) FF, (int) N, cs);
                    model::fp8_mv(d_seg + T, d_runs, 1, d_tok, d_x16, N, d_ent, u, FF, wo_gu, (int) FF, (int) N, cs);
                    model::trellis_swiglu(g, u, h, (int64_t) T * FF, cs);
                    model::fp8_mv(d_seg + 2 * T, d_runs, 1, d_ent, h, FF, d_ent, outi, N, wo_d, (int) N, (int) FF, cs);
                    model::fp8_edit_mv(d_seg + 2 * T, T, edit_off, d_ent, h, FF, d_ent, outi, N, d_dir, (int) N, (int) FF, cs);
                    if (!ok(cudaStreamSynchronize(cs), "expert sync")) return 1;
                    continue;
                }
                if (multi) {
                    const model::TrellisProj* pj[3] = {&tl->gate, &tl->up, &tl->down};
                    for (int q = 0; q < 3; ++q) {
                        cflag[q] = std::memcmp(pj[q]->lut(experts[(size_t) i]), code3.data(), 8192) == 0 ? 1 : 0;
                        n_computed += cflag[q];
                    }
                    const int32_t* d_rev = d_aux;
                    const int32_t* d_r2 = d_aux + T;
                    model::TrellisMvCall c[2];
                    c[0].k = kg[(size_t) i]; c[0].seg_ptr = d_seg; c[0].run_start = d_r2; c[0].n_runs = n_runs2;
                    c[0].x_row = d_tok; c[0].x16 = d_x16; c[0].x_stride = N; c[0].out_row = d_rev; c[0].out = g;
                    c[0].out_stride = FF; c[0].lut = lut[0]; c[0].rows = (int) FF; c[0].cols = (int) N; c[0].computed = cflag[0];
                    c[1] = c[0];
                    c[1].k = ku[(size_t) i]; c[1].seg_ptr = d_seg + T; c[1].out = u; c[1].lut = lut[1]; c[1].computed = cflag[1];
                    model::trellis_mv_multi(c, 2, cs);
                    model::trellis_swiglu(g, u, h, (int64_t) T * FF, cs);
                    model::TrellisMvCall dn;
                    dn.k = kd[(size_t) i]; dn.seg_ptr = d_seg + 2 * T; dn.run_start = d_r2; dn.n_runs = n_runs2;
                    dn.x_row = d_rev; dn.x16 = h; dn.x_stride = FF; dn.out_row = d_ent; dn.out = outi; dn.out_stride = N;
                    dn.lut = lut[2]; dn.rows = (int) N; dn.cols = (int) FF; dn.computed = cflag[2];
                    model::trellis_mv_multi(&dn, 1, cs);
                } else {
                model::trellis_mv(kg[(size_t) i], d_seg, d_runs, 1, d_tok, d_x16, N, d_ent, g, FF, lut[0], (int) FF, (int) N, cs);
                model::trellis_mv(ku[(size_t) i], d_seg + T, d_runs, 1, d_tok, d_x16, N, d_ent, u, FF, lut[1], (int) FF, (int) N, cs);
                model::trellis_swiglu(g, u, h, (int64_t) T * FF, cs);
                model::trellis_mv(kd[(size_t) i], d_seg + 2 * T, d_runs, 1, d_ent, h, FF, d_ent, outi, N, lut[2], (int) N, (int) FF, cs);
                }
            }
            if (!ok(cudaStreamSynchronize(cs), "expert sync")) return 1;   // the host arrays above are reused
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "trellis-check: %s\n", e.what());
        return 1;
    }
    if (!ok(cudaMemcpyAsync(y.data(), d_out, y.size() * 4, cudaMemcpyDeviceToHost, cs), "download") ||
        !ok(cudaStreamSynchronize(cs), "sync"))
        return 1;

    // the engine's own reference (double sums), entry by entry, at each expert's own widths and tables
    double worst = 0.0;
    std::vector<double> ref((size_t) N);
    for (int i = 0; i < n_exp; ++i)
        for (int t = 0; t < T; ++t) {
            const int e = experts[(size_t) i];
            if (fp8)
                model::fp8_expert_reference(blobs[(size_t) i].data(), tl->gate_bytes(e), tl->up_bytes(e), edit_off, wo_gu, wo_d,
                                            tl->edit_dir.data(), N, FF, x.data() + (size_t) t * (size_t) N, ref.data());
            else
                model::trellis_expert_reference3(blobs[(size_t) i].data(), tl->gate.lut(e), tl->up.lut(e), tl->down.lut(e), N, FF,
                                                 kg[(size_t) i], ku[(size_t) i], kd[(size_t) i], x.data() + (size_t) t * (size_t) N, ref.data());
            double se = 0, sr = 0;
            const float* got = y.data() + (size_t) (i * T + t) * (size_t) N;
            for (int64_t c = 0; c < N; ++c) {
                se += (got[c] - ref[(size_t) c]) * (got[c] - ref[(size_t) c]);
                sr += ref[(size_t) c] * ref[(size_t) c];
            }
            const double rel = std::sqrt(se / std::max(sr, 1e-300));
            worst = std::max(worst, rel);
            if (t < 3)
                std::fprintf(stderr, "  expert %d (k %d/%d/%d) token %d: rel L2 against the reference %.3e (|y| %.4g)\n", e, kg[(size_t) i],
                             ku[(size_t) i], kd[(size_t) i], t, rel, std::sqrt(sr));
        }
    const int k_gu = kg[0], k_d = kd[0];
    std::FILE* f = std::fopen(out_file.c_str(), "wb");
    if (!f) { std::fprintf(stderr, "trellis-check: cannot write %s\n", out_file.c_str()); return 1; }
    const int32_t head[8] = {0x32435451, layer, n_exp, T, (int32_t) N, (int32_t) FF, k_gu, k_d};   // 'QTC2'
    std::fwrite(head, 4, 8, f);
    std::fwrite(experts.data(), 4, experts.size(), f);
    std::fwrite(kg.data(), 4, kg.size(), f);
    std::fwrite(ku.data(), 4, ku.size(), f);
    std::fwrite(kd.data(), 4, kd.size(), f);
    std::fwrite(x.data(), 4, x.size(), f);
    std::fwrite(y.data(), 4, y.size(), f);
    std::fclose(f);
    std::printf("trellis-check: layer %d, %d entries, worst rel L2 against the engine's reference %.3e\n", layer, n_ent, worst);
    if (multi) std::printf("trellis-check: --multi, %ld projection tables marked computed\n", n_computed);
    if (d_aux) cudaFree(d_aux);
    if (d_dir) cudaFree(d_dir);
    cudaFree(d_blob); cudaFree(d_lut); cudaFree(d_x); cudaFree(d_x16); cudaFree(d_scratch); cudaFree(d_out); cudaFree(d_tab);
    (void) k_gu; (void) k_d;
    cudaStreamDestroy(cs);
    return worst < 1e-3 ? 0 : 1;
}

}  // namespace qe
