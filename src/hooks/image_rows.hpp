// A picture prompt (GENI, ENGINE_PROTOCOL_SPEC.md 2.2): the image encoder's rows and the M-RoPE cell positions.
// Follows Strata's generate.cpp:11393-11444, with its refusal wording.
//
// Embeddings file: one strata-vision record per image, in prompt order:
//   int32 magic 0x31455653 ("SVE1"), n, nx, ny, n_embd; then n * n_embd float32 (n = nx * ny rows, row-major).
// Each image fills a run of n <|image_pad|> tokens. Positions: a text cell gets (p, p, p) and advances p by one;
// cell j of an image gets (p, p + j / nx, p + j % nx), and after the image p advances by max(nx, ny). Cells past the
// prompt continue as text. The prompt may not end in an image cell.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
#include <system_error>
#include <vector>

namespace qe::hooks {

struct ImagePlan {
    std::vector<float> rows;          // all images' rows, concatenated
    std::vector<int64_t> row_of;      // per prompt token: offset of its row in `rows`, or -1 (a text token)
    std::vector<int32_t> thw;         // [cells][3]: t, h, w per cell
    int64_t images = 0;
};

inline bool plan_image_prompt(const std::vector<int64_t>& ids, const std::string& path, int64_t n_embd, int64_t cells,
                              int64_t image_pad, ImagePlan& out, std::string& err) {
    out = ImagePlan{};
    struct Img { int64_t n, nx, ny; size_t off; };
    std::vector<Img> imgs;
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "cannot open " + path; return false; }
    for (;;) {
        int32_t hdr[5];
        const size_t got = std::fread(hdr, sizeof(int32_t), 5, f);
        if (got == 0) break;
        if (got != 5 || hdr[0] != 0x31455653 || hdr[1] < 1 || hdr[2] < 1 || hdr[3] < 1 ||
            (int64_t) hdr[2] * hdr[3] != hdr[1] || hdr[4] != (int32_t) n_embd) {
            std::fclose(f);
            err = "bad embeddings file (expected strata-vision records of width " + std::to_string((long long) n_embd) + ")";
            return false;
        }
        const size_t off = out.rows.size(), cnt = (size_t) hdr[1] * (size_t) hdr[4];
        std::error_code unread;   // room is only made for rows that the file can hold
        const auto held = std::filesystem::file_size(path, unread);
        if (unread || cnt > held / sizeof(float)) {
            std::fclose(f);
            err = "short embeddings file";
            return false;
        }
        out.rows.resize(off + cnt);
        if (std::fread(out.rows.data() + off, sizeof(float), cnt, f) != cnt) {
            std::fclose(f);
            err = "short embeddings file";
            return false;
        }
        imgs.push_back({hdr[1], hdr[2], hdr[3], off});
    }
    std::fclose(f);
    const int64_t n0 = (int64_t) ids.size();
    if (n0 > cells) {
        err = "prompt (" + std::to_string((long long) n0) + " tokens) exceeds position table (" + std::to_string((long long) cells) + ")";
        return false;
    }
    out.row_of.assign((size_t) n0, -1);
    out.thw.assign((size_t) cells * 3, 0);
    auto put = [&](int64_t c, int64_t t, int64_t h, int64_t w) {
        out.thw[(size_t) c * 3] = (int32_t) t;
        out.thw[(size_t) c * 3 + 1] = (int32_t) h;
        out.thw[(size_t) c * 3 + 2] = (int32_t) w;
    };
    int64_t p = 0, i = 0;
    size_t k = 0;
    while (i < n0) {
        if (ids[(size_t) i] != image_pad) { put(i, p, p, p); ++p; ++i; continue; }
        if (k >= imgs.size()) { err = "the prompt has more images than the embeddings file"; return false; }
        const Img& im = imgs[k++];
        for (int64_t j = 0; j < im.n; ++j)
            if (i + j >= n0 || ids[(size_t) (i + j)] != image_pad) {
                err = "image " + std::to_string(k) + " has " + std::to_string((long long) im.n) + " rows but fewer <|image_pad|> tokens";
                return false;
            }
        for (int64_t j = 0; j < im.n; ++j) {
            put(i + j, p, p + j / im.nx, p + j % im.nx);
            out.row_of[(size_t) (i + j)] = (int64_t) (im.off + (size_t) j * (size_t) n_embd);
        }
        i += im.n;
        p += std::max(im.nx, im.ny);
    }
    if (k != imgs.size()) { err = "the embeddings file has more images than the prompt"; return false; }
    if (n0 > 0 && ids[(size_t) (n0 - 1)] == image_pad) { err = "the prompt cannot end in an image"; return false; }
    for (int64_t c = n0; c < cells; ++c) put(c, p + (c - n0), p + (c - n0), p + (c - n0));
    out.images = (int64_t) imgs.size();
    return true;
}

}  // namespace qe::hooks
