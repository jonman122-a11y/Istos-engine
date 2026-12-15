#include "preprocess.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

// stb_image (public domain, v2.30, third_party/stb_image.h): the decoder and version mtmd uses, so mtmd mode decodes
// exactly as the oracle does. The original decodes with Pillow: PNG/BMP/GIF agree; JPEG can differ by a few levels
// (different IDCT and chroma upsampling), a decoder difference outside the model (README). Only the formats the
// server passes through are kept.
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_ONLY_BMP
#define STBI_ONLY_GIF
#define STBI_NO_STDIO
#if defined(_MSC_VER)
#pragma warning(push, 0)
#endif
#include "stb_image.h"
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

namespace istos::vision {

bool decode_image(const std::vector<uint8_t>& bytes, Rgb8& out, std::string& err, bool composite_white) {
    if (bytes.empty() || bytes.size() > (size_t) 0x7fffffff) { err = "empty or oversized image file"; return false; }
    int w = 0, h = 0, comp = 0;
    const int want = composite_white ? 4 : 3;
    unsigned char* data = stbi_load_from_memory(bytes.data(), (int) bytes.size(), &w, &h, &comp, want);
    if (!data) {
        const char* why = stbi_failure_reason();
        err = std::string("cannot decode the image (") + (why ? why : "unknown") + ")";
        return false;
    }
    out.w = w;
    out.h = h;
    const size_t n = (size_t) w * h;
    if (composite_white) {
        // opaque pixels come through unchanged (alpha 255 is exact in Pillow's arithmetic), so no format check
        out.px.resize(n * 3);
        alpha_composite_white(data, n, out.px.data());
    } else {
        out.px.assign(data, data + n * 3);
    }
    stbi_image_free(data);
    return true;
}

bool decode_image_file(const std::string& path, Rgb8& out, std::string& err, bool composite_white) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "cannot read the image " + path; return false; }
    std::vector<uint8_t> bytes;
    uint8_t buf[1 << 16];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) bytes.insert(bytes.end(), buf, buf + n);
    std::fclose(f);
    return decode_image(bytes, out, err, composite_white);
}

// Pillow ImagingAlphaComposite with dst = opaque white: 7 fractional bits, division by 255 by shifts.
void alpha_composite_white(const uint8_t* rgba, size_t n, uint8_t* rgb) {
    constexpr uint32_t kBits = 7;
    for (size_t i = 0; i < n; ++i) {
        const uint8_t* s = rgba + i * 4;
        uint8_t* d = rgb + i * 3;
        const uint32_t a = s[3];
        if (a == 0) { d[0] = d[1] = d[2] = 255; continue; }
        const uint32_t blend = 255u * (255u - a);
        const uint32_t outa255 = a * 255u + blend;
        const uint32_t coef1 = a * 255u * 255u * (1u << kBits) / outa255;
        const uint32_t coef2 = 255u * (1u << kBits) - coef1;
        for (int c = 0; c < 3; ++c) {
            const uint32_t t = s[c] * coef1 + 255u * coef2 + (0x80u << kBits);
            d[c] = (uint8_t) ((((t >> 8) + t) >> 8) >> kBits);
        }
    }
}

// ---------------------------------------------------------------------------------------------- grid selection

void choose_size(int width, int height, int min_tokens, int max_tokens, int patch, int merge, int& out_w, int& out_h) {
    out_w = out_h = 0;
    if (width <= 0 || height <= 0) return;
    const int align = patch * merge;
    const float fa = (float) align;
    const int min_px = min_tokens * align * align;
    const int max_px = max_tokens * align * align;
    // every step in float, like the upstream smart-resize arithmetic (the grid must match the oracle's exactly)
    auto rounded = [&](float x) { return (int) std::round(x / fa) * align; };
    auto floored = [&](float x) { return (int) std::floor(x / fa) * align; };
    auto ceiled = [&](float x) { return (int) std::ceil(x / fa) * align; };
    const float fw = (float) width, fh = (float) height;
    int w = std::max(align, rounded(fw));
    int h = std::max(align, rounded(fh));
    if (max_px > 0 && h * w > max_px) {
        const float beta = std::sqrt(fh * fw / (float) max_px);
        h = std::max(align, floored(fh / beta));
        w = std::max(align, floored(fw / beta));
    } else if (min_px > 0 && h * w < min_px) {
        const float beta = std::sqrt((float) min_px / (fh * fw));
        h = ceiled(fh * beta);
        w = ceiled(fw * beta);
    }
    out_w = w;
    out_h = h;
}

bool smart_resize_qwen(int height, int width, int factor, int64_t min_pixels, int64_t max_pixels, int& out_h,
                       int& out_w, std::string& err) {
    out_h = out_w = 0;
    if (height <= 0 || width <= 0) { err = "the image is empty"; return false; }
    const double hd = height, wd = width, fd = factor;
    const double aspect = std::max(hd, wd) / std::min(hd, wd);
    if (aspect > 200.0) {
        err = "absolute aspect ratio must be smaller than 200 (the original processor refuses it), got " +
              std::to_string(aspect);
        return false;
    }
    // Python's round() on a double: half to even, which std::nearbyint does in the default rounding mode
    int64_t h_bar = (int64_t) std::nearbyint(hd / fd) * factor;
    int64_t w_bar = (int64_t) std::nearbyint(wd / fd) * factor;
    if (h_bar * w_bar > max_pixels) {
        const double beta = std::sqrt((double) ((int64_t) height * width) / (double) max_pixels);
        h_bar = std::max<int64_t>(factor, (int64_t) std::floor(hd / beta / fd) * factor);
        w_bar = std::max<int64_t>(factor, (int64_t) std::floor(wd / beta / fd) * factor);
    } else if (h_bar * w_bar < min_pixels) {
        const double beta = std::sqrt((double) min_pixels / (double) ((int64_t) height * width));
        h_bar = (int64_t) std::ceil(hd * beta / fd) * factor;
        w_bar = (int64_t) std::ceil(wd * beta / fd) * factor;
    }
    if (h_bar <= 0 || w_bar <= 0 || h_bar > (1 << 20) || w_bar > (1 << 20)) {
        err = "no usable grid for a " + std::to_string(width) + " x " + std::to_string(height) + " picture";
        return false;
    }
    out_h = (int) h_bar;
    out_w = (int) w_bar;
    return true;
}

// ----------------------------------------------------------------------------------------------------- resize

namespace {

constexpr int kFracBits = 22;   // 32 bits - 8 (pixel) - 2 (headroom)

double cubic_weight(double x) {   // Pillow's a = -0.5 kernel
    const double a = -0.5;
    if (x < 0.0) x = -x;
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
    if (x < 2.0) return (((x - 5) * x + 8) * x - 4) * a;
    return 0.0;
}

struct Taps {
    int ksize = 0;
    std::vector<int> first, count;
    std::vector<int32_t> w;   // [out][ksize]
};

Taps make_taps(int in_size, int out_size) {
    Taps t;
    const double scale = (double) in_size / out_size;
    const double filterscale = scale < 1.0 ? 1.0 : scale;
    const double support = 2.0 * filterscale;
    t.ksize = (int) std::ceil(support) * 2 + 1;
    t.first.resize(out_size);
    t.count.resize(out_size);
    t.w.assign((size_t) out_size * t.ksize, 0);
    std::vector<double> tmp(t.ksize);
    const double one = std::ldexp(1.0, kFracBits);
    for (int o = 0; o < out_size; ++o) {
        const double center = (o + 0.5) * scale;
        const double inv = 1.0 / filterscale;
        int lo = (int) (center - support + 0.5);
        if (lo < 0) lo = 0;
        int hi = (int) (center + support + 0.5);
        if (hi > in_size) hi = in_size;
        const int n = hi - lo;
        double total = 0.0;
        for (int k = 0; k < n; ++k) {
            tmp[k] = cubic_weight(((k + lo) - center + 0.5) * inv);
            total += tmp[k];
        }
        for (int k = 0; k < n; ++k) {
            const double v = total != 0.0 ? tmp[k] / total : tmp[k];
            t.w[(size_t) o * t.ksize + k] = (int32_t) (v * one + (v < 0 ? -0.5 : 0.5));   // half away from zero
        }
        t.first[o] = lo;
        t.count[o] = n;
    }
    return t;
}

inline uint8_t to_u8(int32_t acc) {
    const int32_t v = acc >> kFracBits;
    return (uint8_t) (v < 0 ? 0 : v > 255 ? 255 : v);
}

Rgb8 pass_horizontal(const Rgb8& s, int out_w) {
    const Taps t = make_taps(s.w, out_w);
    Rgb8 d;
    d.w = out_w;
    d.h = s.h;
    d.px.resize((size_t) d.w * d.h * 3);
    for (int y = 0; y < s.h; ++y) {
        const uint8_t* row = s.px.data() + (size_t) y * s.w * 3;
        uint8_t* dst = d.px.data() + (size_t) y * d.w * 3;
        for (int o = 0; o < out_w; ++o) {
            const int32_t* w = t.w.data() + (size_t) o * t.ksize;
            const uint8_t* p = row + (size_t) t.first[o] * 3;
            int32_t r = 1 << (kFracBits - 1), g = r, b = r;
            for (int k = 0; k < t.count[o]; ++k, p += 3) {
                r += p[0] * w[k];
                g += p[1] * w[k];
                b += p[2] * w[k];
            }
            dst[o * 3 + 0] = to_u8(r);
            dst[o * 3 + 1] = to_u8(g);
            dst[o * 3 + 2] = to_u8(b);
        }
    }
    return d;
}

Rgb8 pass_vertical(const Rgb8& s, int out_h) {
    const Taps t = make_taps(s.h, out_h);
    Rgb8 d;
    d.w = s.w;
    d.h = out_h;
    const size_t row = (size_t) s.w * 3;
    d.px.resize(row * out_h);
    std::vector<int32_t> acc(row);
    for (int o = 0; o < out_h; ++o) {
        std::fill(acc.begin(), acc.end(), 1 << (kFracBits - 1));
        const int32_t* w = t.w.data() + (size_t) o * t.ksize;
        for (int k = 0; k < t.count[o]; ++k) {
            const uint8_t* src = s.px.data() + (size_t) (t.first[o] + k) * row;
            const int32_t wk = w[k];
            for (size_t i = 0; i < row; ++i) acc[i] += src[i] * wk;
        }
        uint8_t* dst = d.px.data() + (size_t) o * row;
        for (size_t i = 0; i < row; ++i) dst[i] = to_u8(acc[i]);
    }
    return d;
}

}  // namespace

Rgb8 resize_bicubic(const Rgb8& src, int out_w, int out_h) {
    Rgb8 cur = src;
    if (out_w != cur.w) cur = pass_horizontal(cur, out_w);
    if (out_h != cur.h) cur = pass_vertical(cur, out_h);
    return cur;
}

// torch antialiased bicubic (aten upsample_bicubic2d_aa, as torchvision calls it for a uint8 tensor): float32
// support, centre and weights, normalised by their sum; accumulated tap by tap in float. Mirrors reference.py's
// float_coefficients, which reproduces torch exactly (tests/test_vs_transformers_tiny.py).
namespace {

struct FTaps {
    std::vector<int> first, count;
    std::vector<float> w;   // [out][ksize]
    int ksize = 0;
};

FTaps make_float_taps(int in_size, int out_size) {
    FTaps t;
    const float scale = (float) in_size / (float) out_size;
    const float support = scale >= 1.0f ? 2.0f * scale : 2.0f;
    const float invscale = scale >= 1.0f ? 1.0f / scale : 1.0f;
    t.ksize = (int) std::ceil(support) * 2 + 1;
    t.first.resize(out_size);
    t.count.resize(out_size);
    t.w.assign((size_t) out_size * t.ksize, 0.0f);
    std::vector<float> tmp(t.ksize);
    for (int o = 0; o < out_size; ++o) {
        const float center = scale * (float) (o + 0.5);
        const int lo = std::max((int) (center - support + 0.5f), 0);
        const int n = std::min((int) (center + support + 0.5f), in_size) - lo;
        float total = 0.0f;
        for (int j = 0; j < n; ++j) {
            const float x = ((float) (j + lo) - center + 0.5f) * invscale;
            tmp[j] = (float) cubic_weight((double) x);
            total += tmp[j];
        }
        for (int j = 0; j < n; ++j) t.w[(size_t) o * t.ksize + j] = total != 0.0f ? tmp[j] / total : tmp[j];
        t.first[o] = lo;
        t.count[o] = n;
    }
    return t;
}

// one float pass over [h][w][3]; along x (horizontal) or y
std::vector<float> float_pass(const std::vector<float>& src, int w, int h, int out_size, bool horizontal) {
    const FTaps t = make_float_taps(horizontal ? w : h, out_size);
    const int ow = horizontal ? out_size : w, oh = horizontal ? h : out_size;
    std::vector<float> dst((size_t) ow * oh * 3, 0.0f);
    for (int y = 0; y < oh; ++y)
        for (int x = 0; x < ow; ++x) {
            const int o = horizontal ? x : y;
            const float* wt = t.w.data() + (size_t) o * t.ksize;
            float* d = dst.data() + ((size_t) y * ow + x) * 3;
            for (int k = 0; k < t.count[o]; ++k) {
                const int sx = horizontal ? t.first[o] + k : x, sy = horizontal ? y : t.first[o] + k;
                const float* s = src.data() + ((size_t) sy * w + sx) * 3;
                for (int c = 0; c < 3; ++c) d[c] += s[c] * wt[k];
            }
        }
    return dst;
}

}  // namespace

Rgb8 resize_bicubic_float(const Rgb8& src, int out_w, int out_h) {
    if (src.w == out_w && src.h == out_h) return src;
    std::vector<float> cur(src.px.begin(), src.px.end());
    int w = src.w, h = src.h;
    if (out_w != w) { cur = float_pass(cur, w, h, out_w, true); w = out_w; }
    if (out_h != h) { cur = float_pass(cur, w, h, out_h, false); h = out_h; }
    Rgb8 out;
    out.w = w;
    out.h = h;
    out.px.resize(cur.size());
    for (size_t i = 0; i < cur.size(); ++i) {
        const float v = std::min(std::max(cur[i], 0.0f), 255.0f);
        out.px[i] = (uint8_t) std::nearbyint(v);   // torch round(): half to even
    }
    return out;
}

Rgb8 resize_pad_ceil(const Rgb8& src, int target_w, int target_h) {
    if (src.w == target_w && src.h == target_h) return src;
    const float sw = (float) target_w / (float) src.w;
    const float sh = (float) target_h / (float) src.h;
    const float scale = std::min(sw, sh);
    const int nw = std::min((int) std::ceil((float) src.w * scale), target_w);
    const int nh = std::min((int) std::ceil((float) src.h * scale), target_h);
    const Rgb8 fit = resize_bicubic(src, nw, nh);
    Rgb8 out;
    out.w = target_w;
    out.h = target_h;
    out.px.assign((size_t) target_w * target_h * 3, 0);
    const int ox = (target_w - nw) / 2, oy = (target_h - nh) / 2;
    for (int y = 0; y < nh; ++y)
        std::copy_n(fit.px.data() + (size_t) y * nw * 3, (size_t) nw * 3,
                    out.px.data() + ((size_t) (y + oy) * target_w + ox) * 3);
    return out;
}

std::vector<float> normalize_planar(const Rgb8& img, const float mean[3], const float std_[3]) {
    const size_t n = (size_t) img.w * img.h;
    std::vector<float> out(3 * n);
    for (size_t i = 0; i < n; ++i)
        for (int c = 0; c < 3; ++c) {
            const float v = (float) img.px[i * 3 + c] / 255.0f;
            out[c * n + i] = (v - mean[c]) / std_[c];
        }
    return out;
}

std::vector<float> normalize_planar_qwen(const Rgb8& img, const float mean[3], const float std_[3]) {
    const size_t n = (size_t) img.w * img.h;
    std::vector<float> out(3 * n);
    float m[3], sd[3];
    for (int c = 0; c < 3; ++c) { m[c] = mean[c] * 255.0f; sd[c] = std_[c] * 255.0f; }
    for (size_t i = 0; i < n; ++i)
        for (int c = 0; c < 3; ++c) out[c * n + i] = ((float) img.px[i * 3 + c] - m[c]) / sd[c];
    return out;
}

// ---------------------------------------------------------------------------------- order, positions, RoPE

std::vector<int> merge_window_order(int npx, int npy, int merge) {
    std::vector<int> order;
    order.reserve((size_t) npx * npy);
    for (int wy = 0; wy < npy / merge; ++wy)
        for (int wx = 0; wx < npx / merge; ++wx)
            for (int dy = 0; dy < merge; ++dy)
                for (int dx = 0; dx < merge; ++dx) order.push_back((wy * merge + dy) * npx + wx * merge + dx);
    return order;
}

std::vector<float> interpolate_positions(const float* table, int side, int c, int npx, int npy,
                                         const std::vector<int>& order) {
    const size_t n = (size_t) npx * npy;
    std::vector<float> grid;
    const float* src = table;
    if (npx != side || npy != side) {
        // aligned corners: source coordinate = i / ((n_out - 1) / (n_in - 1)), all in float
        struct Ax { int i0, i1; float d; };
        auto axis = [&](int n_out) {
            std::vector<Ax> a(n_out);
            float sf = (float) n_out / (float) side;
            if (n_out > 1 && side > 1) sf = (float) (n_out - 1) / (float) (side - 1);
            for (int i = 0; i < n_out; ++i) {
                const float p = (float) i / sf;
                int i0 = (int) std::floor(p), i1 = i0 + 1;
                i0 = std::clamp(i0, 0, side - 1);
                i1 = std::clamp(i1, 0, side - 1);
                a[i] = {i0, i1, std::clamp(p - (float) i0, 0.0f, 1.0f)};
            }
            return a;
        };
        const auto ys = axis(npy), xs = axis(npx);
        grid.resize(n * c);
        for (int y = 0; y < npy; ++y)
            for (int x = 0; x < npx; ++x) {
                const float dy = ys[y].d, dx = xs[x].d;
                const float* a = table + ((size_t) ys[y].i0 * side + xs[x].i0) * c;
                const float* b = table + ((size_t) ys[y].i0 * side + xs[x].i1) * c;
                const float* cc = table + ((size_t) ys[y].i1 * side + xs[x].i0) * c;
                const float* d = table + ((size_t) ys[y].i1 * side + xs[x].i1) * c;
                float* o = grid.data() + ((size_t) y * npx + x) * c;
                for (int k = 0; k < c; ++k)
                    o[k] = a[k] * (1 - dx) * (1 - dy) + b[k] * dx * (1 - dy) + cc[k] * (1 - dx) * dy + d[k] * dx * dy;
            }
        src = grid.data();
    }
    std::vector<float> out(n * c);
    for (size_t i = 0; i < n; ++i) std::copy_n(src + (size_t) order[i] * c, c, out.data() + i * c);
    return out;
}

void rope_tables(const std::vector<int>& order, int npx, int head_dim, float theta, std::vector<float>& cos_out,
                 std::vector<float>& sin_out) {
    const int half = head_dim / 2, quarter = head_dim / 4;
    const float s = std::pow(theta, -2.0f / (float) half);
    std::vector<float> freq(half);
    for (int k = 0; k < half; ++k) freq[k] = std::pow(s, (float) (k < quarter ? k : k - quarter));
    const size_t n = order.size();
    cos_out.resize(n * half);
    sin_out.resize(n * half);
    for (size_t i = 0; i < n; ++i) {
        const float y = (float) (order[i] / npx), x = (float) (order[i] % npx);
        for (int k = 0; k < half; ++k) {
            const float a = (k < quarter ? y : x) * freq[k];
            cos_out[i * half + k] = std::cos(a);
            sin_out[i * half + k] = std::sin(a);
        }
    }
}

std::vector<float> interpolate_positions_qwen(const float* table, int side, int c, int npx, int npy,
                                              const std::vector<int>& order) {
    struct Tap { int i[2]; float w[2]; };
    auto taps = [&](int index, int size) {
        const float src = ((float) index * (float) (side - 1)) / (float) std::max(size - 1, 1);
        const float fl = std::floor(src);
        Tap t{};
        for (int k = 0; k < 2; ++k) {
            const float dist = std::fabs(src - fl - (float) k);
            t.w[k] = std::max(1.0f - dist, 0.0f);
            t.i[k] = std::clamp((int) fl + k, 0, side - 1);
        }
        return t;
    };
    const size_t n = order.size();
    std::vector<float> out(n * c);
    for (size_t s = 0; s < n; ++s) {
        const Tap ty = taps(order[s] / npx, npy), tx = taps(order[s] % npx, npx);
        const float* src[4];
        float w[4];
        for (int a = 0; a < 2; ++a)
            for (int b = 0; b < 2; ++b) {
                src[a * 2 + b] = table + ((size_t) ty.i[a] * side + tx.i[b]) * c;
                w[a * 2 + b] = ty.w[a] * tx.w[b];
            }
        float* o = out.data() + s * c;
        for (int k = 0; k < c; ++k) {
            float v = src[0][k] * w[0];
            v = v + src[1][k] * w[1];
            v = v + src[2][k] * w[2];
            v = v + src[3][k] * w[3];
            o[k] = v;
        }
    }
    return out;
}

void rope_tables_qwen(const std::vector<int>& order, int npx, int head_dim, float theta, std::vector<float>& cos_out,
                      std::vector<float>& sin_out) {
    const int d = head_dim / 2, q = d / 2;
    std::vector<float> inv(q);
    for (int j = 0; j < q; ++j) inv[j] = 1.0f / std::pow(theta, (float) (2 * j) / (float) d);
    const size_t n = order.size();
    cos_out.resize(n * d);
    sin_out.resize(n * d);
    for (size_t i = 0; i < n; ++i) {
        const float y = (float) (order[i] / npx), x = (float) (order[i] % npx);
        for (int k = 0; k < d; ++k) {
            const float a = (k < q ? y : x) * inv[k < q ? k : k - q];
            cos_out[i * d + k] = std::cos(a);
            sin_out[i * d + k] = std::sin(a);
        }
    }
}

bool preprocess(const Rgb8& rgb, const PreprocessOptions& opt, int patch, int merge, const float mean[3],
                const float std_[3], Prepared& out, std::string& err) {
    const int factor = patch * merge;
    int w = 0, h = 0;
    if (opt.mode == Mode::Qwen) {
        if (!smart_resize_qwen(rgb.h, rgb.w, factor, opt.min_pixels, opt.max_pixels, h, w, err)) return false;
        out.resized = opt.resize == ResizeKind::Torch ? resize_bicubic_float(rgb, w, h) : resize_bicubic(rgb, w, h);
        out.pixels = normalize_planar_qwen(out.resized, mean, std_);
    } else {
        const int f2 = factor * factor;
        choose_size(rgb.w, rgb.h, (int) (opt.min_pixels / f2), (int) (opt.max_pixels / f2), patch, merge, w, h);
        if (w <= 0 || h <= 0) { err = "the image is empty"; return false; }
        out.resized = resize_pad_ceil(rgb, w, h);
        out.pixels = normalize_planar(out.resized, mean, std_);
    }
    out.npx = w / patch;
    out.npy = h / patch;
    return true;
}

}  // namespace istos::vision
