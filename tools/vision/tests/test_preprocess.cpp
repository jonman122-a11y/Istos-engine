// istos-vision CPU preprocessing checks (no CUDA): both modes' grid choice, resize, padding/alpha, normalisation,
// order, positions and RoPE tables.
// The golden arrays were produced by tools/vision/reference.py (whose resize equals Pillow's bicubic byte for
// byte, tests/test_reference_small.py), so passing here means the C++ and Python preprocessing agree.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "preprocess.hpp"

using namespace istos::vision;

static int g_fail = 0;
#define CHECK(cond)                                                                    \
    do {                                                                               \
        if (!(cond)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); ++g_fail; } \
    } while (0)

static Rgb8 pattern() {   // 7 x 5: (x * 37 + y * 91 + c * 53) % 256
    Rgb8 im;
    im.w = 7;
    im.h = 5;
    for (int y = 0; y < im.h; ++y)
        for (int x = 0; x < im.w; ++x)
            for (int c = 0; c < 3; ++c) im.px.push_back((uint8_t) ((x * 37 + y * 91 + c * 53) % 256));
    return im;
}

static void test_choose_size() {
    struct Case { int w, h, w1024, h1024, wdef, hdef; };
    const Case cases[] = {{1000, 700, 1248, 864, 992, 704}, {3000, 2000, 1248, 832, 2496, 1664},
                          {4000, 100, 6496, 192, 4000, 96}, {100, 100, 1024, 1024, 96, 96},
                          {333, 777, 672, 1568, 320, 768}, {64, 64, 1024, 1024, 96, 96},
                          {1024, 1024, 1024, 1024, 1024, 1024}, {2048, 2048, 1024, 1024, 2048, 2048}};
    for (const Case& c : cases) {
        int w = 0, h = 0;
        choose_size(c.w, c.h, 1024, 1024, 16, 2, w, h);
        CHECK(w == c.w1024 && h == c.h1024);
        choose_size(c.w, c.h, 8, 4096, 16, 2, w, h);
        CHECK(w == c.wdef && h == c.hdef);
    }
    int w = 1, h = 1;
    choose_size(0, 5, 1024, 1024, 16, 2, w, h);
    CHECK(w == 0 && h == 0);
}

static void test_resize() {
    static const int golden_11x3[] = {39,90,143,53,106,165,80,133,180,104,157,122,127,185,110,151,204,143,183,152,180,172,133,164,114,166,80,129,105,91,151,52,115,125,189,83,150,133,102,160,67,123,77,92,108,59,125,118,91,153,143,125,135,124,133,134,125,111,161,160,132,157,188,151,147,202,65,118,171,81,134,195,108,162,206,132,195,128,161,158,114,179,82,143,102,105,91,72,141,68,107,163,99,136,121,127,151,82,143};
    static const int golden_4x9[] = {8,61,113,69,122,199,141,216,218,221,122,47,37,94,152,108,164,152,163,179,169,158,106,78,95,153,214,172,231,69,195,111,86,49,83,137,161,158,143,123,153,67,136,100,118,64,129,203,199,135,47,46,46,109,65,124,177,133,186,239,103,98,83,59,92,178,120,195,128,202,165,137,32,91,149,104,153,204,159,215,80,214,132,64,92,156,208,169,165,118,97,95,90,100,117,131,130,194,239,203,169,67,60,25,98,35,110,173};
    const Rgb8 src = pattern();
    const Rgb8 a = resize_bicubic(src, 11, 3);
    CHECK(a.w == 11 && a.h == 3 && a.px.size() == sizeof golden_11x3 / sizeof(int));
    for (size_t i = 0; i < a.px.size() && i < sizeof golden_11x3 / sizeof(int); ++i) CHECK(a.px[i] == golden_11x3[i]);
    const Rgb8 b = resize_bicubic(src, 4, 9);
    CHECK(b.w == 4 && b.h == 9 && b.px.size() == sizeof golden_4x9 / sizeof(int));
    for (size_t i = 0; i < b.px.size() && i < sizeof golden_4x9 / sizeof(int); ++i) CHECK(b.px[i] == golden_4x9[i]);
    Rgb8 flat;
    flat.w = 9;
    flat.h = 7;
    flat.px.assign(9 * 7 * 3, 77);
    const Rgb8 c = resize_bicubic(flat, 20, 3);
    for (uint8_t v : c.px) CHECK(v == 77);
}

static void test_pad_ceil() {
    Rgb8 strip;
    strip.w = 3;
    strip.h = 1;
    strip.px.assign(9, 255);
    const Rgb8 o = resize_pad_ceil(strip, 32, 32);
    CHECK(o.w == 32 && o.h == 32);
    int first = -1, rows = 0;
    for (int y = 0; y < 32; ++y) {
        bool any = false;
        for (int x = 0; x < 32; ++x) any = any || o.px[((size_t) y * 32 + x) * 3] != 0;
        if (any) { if (first < 0) first = y; ++rows; }
    }
    CHECK(first == 10 && rows == 11);
}

static void test_normalize() {
    Rgb8 im;
    im.w = 1;
    im.h = 2;
    im.px = {255, 0, 51, 0, 255, 128};
    const float m[3] = {0.5f, 0.5f, 0.5f}, s[3] = {0.5f, 0.5f, 0.5f};
    const std::vector<float> p = normalize_planar(im, m, s);
    CHECK(p.size() == 6);
    CHECK(p[0] == 1.0f && p[1] == -1.0f);              // R plane
    CHECK(p[2] == -1.0f && p[3] == 1.0f);              // G plane
    CHECK(std::fabs(p[4] - ((51.0f / 255.0f - 0.5f) / 0.5f)) < 1e-7f);
}

static void test_order() {
    const std::vector<int> o = merge_window_order(4, 4, 2);
    const int want[] = {0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15};
    CHECK(o.size() == 16);
    for (int i = 0; i < 16; ++i) CHECK(o[i] == want[i]);
}

static void test_positions() {
    std::vector<float> t(16 * 2);
    for (int i = 0; i < 32; ++i) t[i] = (float) i * 0.37f - 3.0f;
    const std::vector<int> o = merge_window_order(6, 4, 2);
    const std::vector<float> p = interpolate_positions(t.data(), 4, 2, 6, 4, o);
    const double golden[12] = {-3.0, -2.630000114440918, -2.555999994277954, -2.185999870300293,
                               -0.039999961853027344, 0.3299999237060547, 0.40400007367134094, 0.7740001082420349,
                               -2.111999988555908, -1.741999864578247, -1.6679999828338623, -1.2979999780654907};
    for (int i = 0; i < 12; ++i) CHECK(std::fabs(p[i] - golden[i]) < 1e-6);
    const std::vector<int> o4 = merge_window_order(4, 4, 2);
    const std::vector<float> same = interpolate_positions(t.data(), 4, 2, 4, 4, o4);
    for (int i = 0; i < 16; ++i) CHECK(same[i * 2] == t[o4[i] * 2]);
}

static void test_rope() {
    const std::vector<int> o = {3 * 10 + 5};   // row 3, column 5 of a 10-wide grid
    std::vector<float> cs, sn;
    rope_tables(o, 10, 72, 10000.0f, cs, sn);
    CHECK(cs.size() == 36 && sn.size() == 36);
    CHECK(std::fabs(cs[0] - std::cos(3.0f)) < 1e-6f && std::fabs(sn[0] - std::sin(3.0f)) < 1e-6f);
    CHECK(std::fabs(cs[18] - std::cos(5.0f)) < 1e-6f && std::fabs(sn[18] - std::sin(5.0f)) < 1e-6f);
    const float s = std::pow(10000.0f, -2.0f / 36.0f);
    CHECK(std::fabs(sn[1] - std::sin(3.0f * s)) < 1e-6f && std::fabs(sn[19] - std::sin(5.0f * s)) < 1e-6f);
}

// ------------------------------------------------------------------------------------------------- qwen mode

static void test_smart_resize_qwen() {
    struct Case { int h, w; long long lo, hi; int oh, ow; };
    const Case cases[] = {{700, 1000, 1048576, 1048576, 864, 1248}, {80, 80, 1024, 1000000000, 64, 64},
                          {112, 112, 1024, 1000000000, 128, 128},   {10, 600, 4096, 1000000000, 32, 512},
                          {2000, 3000, 1048576, 1048576, 832, 1248}, {100, 4000, 1048576, 1048576, 192, 6496},
                          {47, 33, 3136, 1003520, 96, 64},          {1, 150, 3136, 1003520, 32, 704}};
    std::string err;
    for (const Case& c : cases) {
        int h = 0, w = 0;
        CHECK(smart_resize_qwen(c.h, c.w, 32, c.lo, c.hi, h, w, err));
        CHECK(h == c.oh && w == c.ow);
    }
    int h = 0, w = 0;
    CHECK(!smart_resize_qwen(10, 2010, 32, 1024, 1000000000, h, w, err));    // aspect over 200 is refused
    CHECK(smart_resize_qwen(10, 2000, 32, 1024, 1000000000, h, w, err));     // exactly 200 is allowed
    // the tie mtmd rounds the other way: 80 / 32 = 2.5 -> 64 here, 96 in choose_size
    choose_size(80, 80, 1, 1000000, 16, 2, w, h);
    CHECK(w == 96 && h == 96);
}

static void test_resize_float() {
    static const int golden_11x3[] = {37,90,143,53,106,166,80,133,180,104,157,122,128,185,111,151,204,143,183,151,183,172,133,164,114,165,80,128,105,91,150,52,115,126,189,83,150,133,102,160,67,123,77,92,108,56,126,118,91,153,143,125,135,124,134,134,125,111,162,159,131,156,188,151,146,203,65,118,171,81,134,195,108,162,206,132,196,128,162,158,114,179,82,143,102,105,90,67,141,68,107,165,99,135,121,127,151,81,143};
    static const int golden_4x9[] = {7,60,113,69,122,199,141,216,218,221,122,47,37,94,152,108,164,152,163,178,169,158,106,77,95,153,215,172,232,69,195,111,86,48,84,137,162,158,144,123,153,67,136,100,118,63,129,203,199,135,47,46,46,109,65,124,177,133,186,239,103,98,83,59,92,178,120,195,128,202,165,138,32,90,149,104,153,204,159,215,80,215,132,65,92,156,209,169,165,118,97,94,90,101,117,131,130,194,239,204,169,67,60,25,98,35,110,173};
    const Rgb8 src = pattern();
    const Rgb8 a = resize_bicubic_float(src, 11, 3);
    CHECK(a.w == 11 && a.h == 3 && a.px.size() == sizeof golden_11x3 / sizeof(int));
    for (size_t i = 0; i < a.px.size() && i < sizeof golden_11x3 / sizeof(int); ++i) CHECK(a.px[i] == golden_11x3[i]);
    const Rgb8 b = resize_bicubic_float(src, 4, 9);
    CHECK(b.w == 4 && b.h == 9 && b.px.size() == sizeof golden_4x9 / sizeof(int));
    for (size_t i = 0; i < b.px.size() && i < sizeof golden_4x9 / sizeof(int); ++i) CHECK(b.px[i] == golden_4x9[i]);
}

static void test_normalize_qwen() {
    Rgb8 im;
    im.w = 1;
    im.h = 1;
    im.px = {0, 255, 51};
    const float m[3] = {0.5f, 0.5f, 0.5f}, s[3] = {0.5f, 0.5f, 0.5f};
    const std::vector<float> p = normalize_planar_qwen(im, m, s);
    CHECK(p[0] == -1.0f && p[1] == 1.0f);
    CHECK(p[2] == (51.0f - 127.5f) / 127.5f);
}

static void test_alpha_composite() {
    // golden from Pillow's Image.alpha_composite(white, rgba)
    const uint8_t rgba[] = {200,100,50,0, 200,100,50,1, 200,100,50,127, 200,100,50,128, 200,100,50,254, 200,100,50,255,
                            0,0,0,77, 255,255,255,3};
    const int want[] = {255,255,255, 255,254,254, 228,178,153, 227,177,152, 200,101,51, 200,100,50, 178,178,178,
                        255,255,255};
    uint8_t out[24];
    alpha_composite_white(rgba, 8, out);
    for (int i = 0; i < 24; ++i) CHECK(out[i] == want[i]);
    for (int v = 0; v < 256; ++v) {   // opaque pixels pass through unchanged
        const uint8_t px[4] = {(uint8_t) v, (uint8_t) (255 - v), (uint8_t) (v / 2), 255};
        uint8_t o[3];
        alpha_composite_white(px, 1, o);
        CHECK(o[0] == px[0] && o[1] == px[1] && o[2] == px[2]);
    }
}

static void test_positions_qwen() {
    std::vector<float> t(16 * 2);
    for (int i = 0; i < 32; ++i) t[i] = (float) i * 0.37f - 3.0f;
    const std::vector<int> o = merge_window_order(6, 4, 2);
    const std::vector<float> p = interpolate_positions_qwen(t.data(), 4, 2, 6, 4, o);
    const double golden[12] = {-3.0, -2.630000114440918, -2.555999994277954, -2.185999870300293,
                               -0.039999961853027344, 0.3299999237060547, 0.40400007367134094, 0.7740001082420349,
                               -2.111999988555908, -1.741999864578247, -1.6680001020431519, -1.2979999780654907};
    for (int i = 0; i < 12; ++i) CHECK(std::fabs(p[i] - golden[i]) < 1e-6);
    const std::vector<float> m = interpolate_positions(t.data(), 4, 2, 6, 4, o);
    for (size_t i = 0; i < m.size(); ++i) CHECK(std::fabs(p[i] - m[i]) < 1e-5f);
}

static void test_rope_qwen() {
    const std::vector<int> o = {3 * 10 + 5};
    std::vector<float> cs, sn;
    rope_tables_qwen(o, 10, 72, 10000.0f, cs, sn);
    CHECK(cs.size() == 36 && sn.size() == 36);
    CHECK(std::fabs(sn[1] - std::sin(1.798452615737915f)) < 1e-6f);
    CHECK(std::fabs(sn[19] - std::sin(2.9974210262298584f)) < 1e-6f);
    CHECK(std::fabs(sn[17] - std::sin(0.000500430294778198f)) < 1e-9f);
    std::vector<float> c2, s2;
    rope_tables(o, 10, 72, 10000.0f, c2, s2);
    for (int k = 0; k < 36; ++k) CHECK(std::fabs(cs[k] - c2[k]) < 1e-5f && std::fabs(sn[k] - s2[k]) < 1e-5f);
}

static void test_preprocess_modes() {
    Rgb8 strip;   // 40 x 9 white: qwen stretches to the exact grid, mtmd pads with black
    strip.w = 40;
    strip.h = 9;
    strip.px.assign(40 * 9 * 3, 255);
    const float m[3] = {0.5f, 0.5f, 0.5f}, s[3] = {0.5f, 0.5f, 0.5f};
    PreprocessOptions q;
    q.min_pixels = q.max_pixels = 6 * 64;   // 6 tokens of 8 x 8 px (patch 4, merge 2)
    PreprocessOptions mt = q;
    mt.mode = Mode::Mtmd;
    Prepared pq, pm;
    std::string err;
    CHECK(preprocess(strip, q, 4, 2, m, s, pq, err));
    CHECK(preprocess(strip, mt, 4, 2, m, s, pm, err));
    bool all_white = true, any_black = false;
    for (uint8_t v : pq.resized.px) all_white = all_white && v == 255;
    for (uint8_t v : pm.resized.px) any_black = any_black || v == 0;
    CHECK(all_white && any_black);
    CHECK(pq.npx % 2 == 0 && pq.npy % 2 == 0);
}

int main() {
    test_choose_size();
    test_resize();
    test_pad_ceil();
    test_normalize();
    test_order();
    test_positions();
    test_rope();
    test_smart_resize_qwen();
    test_resize_float();
    test_normalize_qwen();
    test_alpha_composite();
    test_positions_qwen();
    test_rope_qwen();
    test_preprocess_modes();
    if (g_fail) { std::printf("%d check(s) failed\n", g_fail); return 1; }
    std::printf("istos-vision preprocessing: all checks passed\n");
    return 0;
}
