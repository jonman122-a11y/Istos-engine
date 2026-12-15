// istos-vision.exe: Istos's own picture encoder for Qwen3.8-Flash-Next (mmproj, projector qwen3vl_merger).
// A drop-in for strata-vision.exe: same argv, line protocol and SVE1 output; it follows the original model by default.
//
//   istos-vision --mmproj <mmproj.gguf> --gpu [--max-tokens N] [--min-tokens N] [--min-pixels N] [--max-pixels N]
//                [--mode qwen|mtmd] [--act f32|bf16] [--resize torch|pil] [--vit-gelu tanh|erf] [--no-warmup]
//                [--model <f>] [--threads N] [--flash-attn on|off|auto]      (accepted and ignored: compatibility)
//   istos-vision --dump-preprocess <image> <dir> [--mmproj <f>] [same limit/mode/resize options]
//                CPU only, no CUDA: writes rgb.npy, resized.npy, pixels.npy and exits (preprocessing check)
//
// --mode qwen (default) follows the original Qwen3-VL model and processor; --mode mtmd reproduces llama.cpp's mtmd
// (strata-vision) for comparison. --act: f32 (default in qwen mode) keeps every activation float32 by splitting
// product inputs into three BF16 parts; bf16 (default in mtmd mode) rounds them once (encoder.hpp).
// Budget: tokens (x (patch * merge)^2 px) or pixels; pixels win when both are given. With none: qwen mode uses
// transformers' Qwen2VLImageProcessor class defaults (3,136 .. 1,003,520 px), and mtmd mode uses
// 8 .. 4,096 tokens.
//
// Resident: prints "READY <n_embd>", then per stdin line
//   ENC <image> <output>   ->  "OK <n_tokens> <nx> <ny> <ms>"  or  "ERR <message>"
//   QUIT
// Paths are relative to the working directory; the image path may contain spaces (it ends at the last space).
// Output: int32 {0x31455653 'SVE1', n_tokens, nx, ny, n_embd} then float32 [n_tokens][n_embd] little endian,
// row i at grid position (x = i % nx, y = i / nx).
// ISTOS_VISION_DUMP=<dir>: every ENC also writes its stages there as <name>.npy (names as reference.py).
#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "encoder.hpp"
#include "gguf_reader.hpp"
#include "npy_dump.hpp"
#include "preprocess.hpp"

using namespace istos::vision;

namespace {

constexpr int kMtmdMinTokens = 8;          // mtmd's defaults when no limit is given
constexpr int kMtmdMaxTokens = 4096;
constexpr int64_t kQwenMinPixels = 56 * 56;          // transformers Qwen2VLImageProcessor class defaults
constexpr int64_t kQwenMaxPixels = 28 * 28 * 1280;

struct Options {
    PreprocessOptions pre;
    EncodeOptions enc;
};

// from the command line; tokens and pixels resolved against patch * merge (known once the mmproj is read)
struct Limits {
    int min_tokens = 0, max_tokens = 0;
    int64_t min_pixels = 0, max_pixels = 0;
    void apply(PreprocessOptions& pre, int factor) const {
        const int64_t f2 = (int64_t) factor * factor;
        const bool qwen = pre.mode == Mode::Qwen;
        pre.min_pixels = min_pixels > 0 ? min_pixels : min_tokens > 0 ? min_tokens * f2
                         : qwen ? kQwenMinPixels : kMtmdMinTokens * f2;
        pre.max_pixels = max_pixels > 0 ? max_pixels : max_tokens > 0 ? max_tokens * f2
                         : qwen ? kQwenMaxPixels : kMtmdMaxTokens * f2;
    }
};

bool parse_enc(const std::string& line, std::string& img, std::string& out) {
    if (line.rfind("ENC ", 0) != 0) return false;
    const std::string rest = line.substr(4);
    const size_t sp = rest.rfind(' ');
    if (sp == std::string::npos || sp == 0) return false;
    img = rest.substr(0, sp);
    out = rest.substr(sp + 1);
    return !img.empty() && !out.empty();
}

bool write_sve1(const std::string& path, const std::vector<float>& v, int n, int nx, int ny, int n_embd) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const int32_t hdr[5] = {0x31455653, n, nx, ny, n_embd};
    bool ok = std::fwrite(hdr, sizeof hdr, 1, f) == 1 &&
              std::fwrite(v.data(), sizeof(float), v.size(), f) == v.size();
    ok = std::fclose(f) == 0 && ok;
    return ok;
}

std::string join(const std::string& dir, const std::string& name) {
    if (dir.empty()) return name;
    const char last = dir.back();
    return (last == '/' || last == '\\') ? dir + name : dir + "/" + name;
}

void dump_inputs(const std::string& dir, const Rgb8& rgb, const Prepared& p) {
    write_npy(join(dir, "rgb.npy"), "|u1", {(size_t) rgb.h, (size_t) rgb.w, 3}, rgb.px.data(), 1);
    write_npy(join(dir, "resized.npy"), "|u1", {(size_t) p.resized.h, (size_t) p.resized.w, 3}, p.resized.px.data(), 1);
    write_npy(join(dir, "pixels.npy"), "<f4", {3, (size_t) p.resized.h, (size_t) p.resized.w}, p.pixels.data(), 4);
}

void say(const std::string& s) {
    std::fputs(s.c_str(), stdout);
    std::fputc('\n', stdout);
    std::fflush(stdout);
}

// mean/std come from the mmproj when given (the preprocessing check can run without it: 0.5 / 0.5)
int dump_preprocess(const std::string& image, const std::string& dir, const std::string& mmproj, const Limits& lim,
                    PreprocessOptions pre) {
    float mean[3] = {0.5f, 0.5f, 0.5f}, sd[3] = {0.5f, 0.5f, 0.5f};
    int patch = 16, merge = 2;
    std::string err;
    if (!mmproj.empty()) {
        GgufFile g;
        if (!g.open(mmproj, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        std::vector<double> m, s;
        int64_t v = 0;
        if (g.get_float_array("clip.vision.image_mean", m) && m.size() == 3) for (int c = 0; c < 3; ++c) mean[c] = (float) m[c];
        if (g.get_float_array("clip.vision.image_std", s) && s.size() == 3) for (int c = 0; c < 3; ++c) sd[c] = (float) s[c];
        if (g.get_int("clip.vision.patch_size", v)) patch = (int) v;
        if (g.get_int("clip.vision.spatial_merge_size", v)) merge = (int) v;
    }
    Rgb8 rgb;
    Prepared p;
    lim.apply(pre, patch * merge);
    if (!decode_image_file(image, rgb, err, pre.mode == Mode::Qwen) || !preprocess(rgb, pre, patch, merge, mean, sd, p, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    dump_inputs(dir, rgb, p);
    std::printf("OK %d %d %d\n", (p.npx / merge) * (p.npy / merge), p.npx / merge, p.npy / merge);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::string mmproj, dump_img, dump_dir;
    bool gpu = false, warmup = true;
    Limits lim;
    std::string mode = "qwen", act, resize = "torch", vit_gelu = "tanh";
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--mmproj") mmproj = next();
        else if (a == "--gpu") gpu = true;
        else if (a == "--max-tokens") lim.max_tokens = std::atoi(next().c_str());
        else if (a == "--min-tokens") lim.min_tokens = std::atoi(next().c_str());
        else if (a == "--max-pixels") lim.max_pixels = std::atoll(next().c_str());
        else if (a == "--min-pixels") lim.min_pixels = std::atoll(next().c_str());
        else if (a == "--mode") mode = next();
        else if (a == "--act") act = next();
        else if (a == "--resize") resize = next();
        else if (a == "--vit-gelu") vit_gelu = next();
        else if (a == "--no-warmup") warmup = false;
        else if (a == "--model" || a == "--threads" || a == "--flash-attn") (void) next();   // compatibility only
        else if (a == "--dump-preprocess") { dump_img = next(); dump_dir = next(); }
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    Options opt;
    if (mode == "qwen") opt.enc = EncodeOptions::qwen();
    else if (mode == "mtmd") { opt.enc = EncodeOptions::mtmd(); opt.pre.mode = Mode::Mtmd; }
    else { std::fprintf(stderr, "--mode must be qwen or mtmd\n"); return 2; }
    if (act == "f32") opt.enc.act = Act::F32;
    else if (act == "bf16") opt.enc.act = Act::BF16;
    else if (!act.empty()) { std::fprintf(stderr, "--act must be f32 or bf16\n"); return 2; }
    if (resize == "pil") opt.pre.resize = ResizeKind::Pil;
    else if (resize != "torch") { std::fprintf(stderr, "--resize must be torch or pil\n"); return 2; }
    if (vit_gelu == "erf") opt.enc.vit_erf = true;
    else if (vit_gelu != "tanh") { std::fprintf(stderr, "--vit-gelu must be tanh or erf\n"); return 2; }
    if (opt.pre.mode == Mode::Mtmd && (resize != "torch" || vit_gelu != "tanh")) {
        std::fprintf(stderr, "--resize and --vit-gelu apply to --mode qwen only\n");
        return 2;
    }
    if (!dump_img.empty()) return dump_preprocess(dump_img, dump_dir, mmproj, lim, opt.pre);
    if (mmproj.empty()) {
        std::fprintf(stderr, "usage: istos-vision --mmproj <mmproj.gguf> --gpu [--max-tokens N] [--min-tokens N]\n");
        return 2;
    }
    if (!gpu) {
        say("ERR istos-vision runs on the GPU only (pass --gpu); use strata-vision for the CPU");
        return 2;
    }

    const auto t_load = std::chrono::steady_clock::now();
    Encoder enc;
    std::string err;
    if (!enc.load(mmproj, err)) { say("ERR cannot load the vision encoder: " + err); return 1; }
    const VisionConfig& cfg = enc.config();
    enc.set_options(opt.enc);
    lim.apply(opt.pre, cfg.patch * cfg.merge);
    const bool qwen = opt.pre.mode == Mode::Qwen;
    std::fprintf(stderr, "istos-vision: mode %s, activations %s, resize %s, ViT GELU %s, merger GELU %s, budget %lld .. %lld px\n",
                 qwen ? "qwen" : "mtmd", opt.enc.act == Act::F32 ? "f32" : "bf16",
                 qwen ? (opt.pre.resize == ResizeKind::Torch ? "torch" : "pil") : "pil+pad",
                 opt.enc.vit_erf ? "erf" : "tanh", opt.enc.merger_erf ? "erf" : "tanh",
                 (long long) opt.pre.min_pixels, (long long) opt.pre.max_pixels);
    std::fprintf(stderr, "istos-vision: %d blocks, width %d, output %d; weights %.0f MiB, loaded in %.1f s\n",
                 cfg.blocks, cfg.width, cfg.proj_dim, enc.weight_bytes() / 1048576.0,
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load).count());

    // Warm up at a large picture before READY so the work buffers are allocated now, while the engine has not yet
    // sized its cache from the free VRAM (allocating later on a full GPU makes Windows page GPU memory).
    if (warmup) {
        const auto t0 = std::chrono::steady_clock::now();
        Rgb8 grey;
        grey.w = grey.h = 2048;
        grey.px.assign((size_t) grey.w * grey.h * 3, 128);
        Prepared p;
        std::vector<float> out;
        if (!preprocess(grey, opt.pre, cfg.patch, cfg.merge, cfg.mean, cfg.std_, p, err) ||
            !enc.encode(p, out, err)) {
            say("ERR the warm-up encode failed: " + err);
            return 1;
        }
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        std::fprintf(stderr, "istos-vision: warmed up at %d tokens in %.1f s; workspace %.0f MiB; GPU free %.0f of %.0f MiB\n",
                     p.nx() * p.ny(), std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                     enc.workspace_bytes() / 1048576.0, free_b / 1048576.0, total_b / 1048576.0);
    }
    say("READY " + std::to_string(cfg.proj_dim));

    const char* dump_env = std::getenv("ISTOS_VISION_DUMP");
    const std::string dump = dump_env ? dump_env : "";
    std::string line;
    while (std::getline(std::cin, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (line == "QUIT") break;
        std::string img, outp;
        if (!parse_enc(line, img, outp)) { say("ERR expected: ENC <image> <output>"); continue; }
        const auto t0 = std::chrono::steady_clock::now();
        try {
            Rgb8 rgb;
            Prepared p;
            std::vector<float> vec;
            err.clear();
            if (!decode_image_file(img, rgb, err, qwen)) { say("ERR " + err); continue; }
            if (!preprocess(rgb, opt.pre, cfg.patch, cfg.merge, cfg.mean, cfg.std_, p, err)) { say("ERR " + err); continue; }
            StageSink sink;
            if (!dump.empty()) {
                dump_inputs(dump, rgb, p);
                sink = [&](const std::string& name, const float* d, size_t rows, size_t cols) {
                    write_npy(join(dump, name + ".npy"), "<f4", {rows, cols}, d, 4);
                };
            }
            if (!enc.encode(p, vec, err, dump.empty() ? nullptr : &sink)) { say("ERR the vision encoder failed: " + err); continue; }
            const int nx = p.nx(), ny = p.ny(), n = nx * ny;
            if (!write_sve1(outp, vec, n, nx, ny, cfg.proj_dim)) { say("ERR cannot write " + outp); continue; }
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            char buf[96];
            std::snprintf(buf, sizeof buf, "OK %d %d %d %.0f", n, nx, ny, ms);
            say(buf);
        } catch (const std::exception& e) {
            say(std::string("ERR ") + e.what());
        }
    }
    return 0;
}
