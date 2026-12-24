// istos-any-picture: the picture encoder as a program of its own, so that its memory goes back to the card when it ends. It
// speaks istos-vision's protocol (tools/vision), which Istos serve drives.
//
//   istos-any-picture --mmproj <mmproj.gguf> [--device N] [--min-tokens N] [--max-tokens N]
//                     (--gpu, --model, --threads and --no-warmup are accepted and ignored)
//
// Prints "READY <n_embd>", then per line of its input
//   ENC <image> <output>   ->  "OK <tokens> <nx> <ny> <ms>"  or  "ERR <message>"
//   QUIT
// The output file is one SVE1 record: int32 {0x31455653, tokens, nx, ny, n_embd}, then float32 [tokens][n_embd].
// ISTOS_VISION_DUMP=<folder>: every ENC also writes its stages there as .npy (names as tools/vision/reference.py).
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>

#include "picture.hpp"

using namespace istos::vision;

static void say(const std::string& line) {
    std::fputs((line + "\n").c_str(), stdout);
    std::fflush(stdout);
}

static bool write_record(const std::string& path, const std::vector<float>& rows, int nx, int ny, int width) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const int32_t header[5] = {0x31455653, nx * ny, nx, ny, width};
    const bool written = std::fwrite(header, sizeof header, 1, f) == 1 && std::fwrite(rows.data(), 4, rows.size(), f) == rows.size();
    return std::fclose(f) == 0 && written;
}

int main(int argc, char** argv) {
    std::string mmproj;
    int gpu = 0;
    int64_t min_tokens = 0, max_tokens = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--gpu" || a == "--no-warmup") continue;
        if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); return 2; }
        const char* value = argv[++i];
        if (a == "--mmproj") mmproj = value;
        else if (a == "--device") gpu = std::atoi(value);
        else if (a == "--min-tokens") min_tokens = std::atoll(value);
        else if (a == "--max-tokens") max_tokens = std::atoll(value);
        else if (a != "--model" && a != "--threads") { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (mmproj.empty()) {
        std::fprintf(stderr, "usage: istos-any-picture --mmproj <mmproj.gguf> [--device N] [--min-tokens N] [--max-tokens N]\n");
        return 2;
    }
    try {
        // A token is (patch * merge)^2 pixels. Without limits: those of the original processor.
        constexpr int64_t token = 32 * 32;
        PreprocessOptions options;
        options.min_pixels = min_tokens > 0 ? min_tokens * token : 56 * 56;
        options.max_pixels = max_tokens > 0 ? max_tokens * token : 28 * 28 * 1280;
        const auto started = std::chrono::steady_clock::now();
        any::PictureEncoder encoder(mmproj, gpu, std::max(options.min_pixels, options.max_pixels));
        std::fprintf(stderr, "istos-any-picture: %s; %d blocks, width %d, output %d; %zu MiB on the card, loaded in %.1f s\n",
                     encoder.gpu_name().c_str(), encoder.blocks, encoder.width, encoder.out, encoder.card_bytes() >> 20,
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count());
        const char* dump = std::getenv("ISTOS_VISION_DUMP");
        say("READY " + std::to_string(encoder.out));
        std::string line;
        while (std::getline(std::cin, line)) {
            while (!line.empty() && line.back() == '\r') line.pop_back();
            if (line == "QUIT") break;
            const size_t space = line.rfind(' ');  // the picture's name may hold spaces, the output's does not
            if (line.rfind("ENC ", 0) != 0 || space <= 4) { say("ERR expected: ENC <image> <output>"); continue; }
            const std::string image = line.substr(4, space - 4), output = line.substr(space + 1);
            const auto from = std::chrono::steady_clock::now();
            try {
                Rgb8 rgb;
                Prepared picture;
                std::string err;
                if (!decode_image_file(image, rgb, err, true) ||
                    !preprocess(rgb, options, encoder.patch, encoder.merge, encoder.mean, encoder.std_, picture, err)) {
                    say("ERR " + err);
                    continue;
                }
                const auto rows = encoder.encode(picture, dump ? dump : "");
                const int nx = picture.nx(), ny = picture.ny();
                if (!write_record(output, rows, nx, ny, encoder.out)) { say("ERR cannot write " + output); continue; }
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - from).count();
                say("OK " + std::to_string(nx * ny) + " " + std::to_string(nx) + " " + std::to_string(ny) + " " + std::to_string(int64_t(ms)));
            } catch (const std::exception& e) {
                say(std::string("ERR ") + e.what());
                if (!encoder.usable()) return 1;   // Istos serve starts another
            }
        }
    } catch (const std::exception& e) {
        say(std::string("ERR ") + e.what());
        return 1;
    }
    return 0;
}
