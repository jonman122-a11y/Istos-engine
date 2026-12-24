#pragma once
// The picture encoder of the general engine: the Qwen3-VL vision tower and merger, which Qwen4 uses too, on any Vulkan GPU
// (PICTURES.md). Weights stay as the mmproj stores them; every sum is float32. The picture is decoded and prepared by
// tools/vision's preprocess.cpp.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "../vulkan_direct/vk_device.hpp"
#include "gguf_reader.hpp"
#include "npy_dump.hpp"
#include "preprocess.hpp"

namespace any {

namespace picture_programs {
inline const std::vector<uint32_t> gemm =
#include "picture_gemm.inc"
;
inline const std::vector<uint32_t> gemm_bf16 =
#include "picture_gemm_bf16.inc"
;
inline const std::vector<uint32_t> transpose =
#include "picture_transpose.inc"
;
inline const std::vector<uint32_t> norm =
#include "picture_norm.inc"
;
inline const std::vector<uint32_t> softmax =
#include "picture_softmax.inc"
;
inline const std::vector<uint32_t> rope =
#include "picture_rope.inc"
;
}  // namespace picture_programs

class PictureEncoder {
public:
    int patch = 16, merge = 2, width = 0, heads = 0, ffn = 0, blocks = 0, out = 0;
    float mean[3] = {0.5f, 0.5f, 0.5f}, std_[3] = {0.5f, 0.5f, 0.5f};

    // Loads the tower onto the card and takes the work memory for a picture of up to max_pixels, before the engine that
    // shares the card sizes its own memory. A larger picture takes more when it comes.
    PictureEncoder(const std::string& mmproj, int gpu, int64_t max_pixels) {
        std::string err;
        if (!file_.open(mmproj, err)) throw std::runtime_error(err);
        std::string projector;
        if (!file_.get_string("clip.projector_type", projector) || projector != "qwen3vl_merger")
            throw std::runtime_error("the picture encoder reads qwen3vl_merger projectors, not '" + projector + "'");
        std::vector<bool> deep;
        if (file_.get_bool_array("clip.vision.is_deepstack_layers", deep) && std::count(deep.begin(), deep.end(), true))
            throw std::runtime_error("deepstack layers are not implemented");
        patch = number("patch_size");
        width = number("embedding_length");
        ffn = number("feed_forward_length");
        blocks = number("block_count");
        heads = number("attention.head_count");
        out = number("projection_dim");
        merge = number("spatial_merge_size");
        // the programs read rows four numbers at a time, and a head turns in groups of four pairs
        if (merge != 2 || width % heads || width / heads % 8 || ffn % 4 || out % 4 || patch % 2) throw std::runtime_error("this vision tower's shape is not supported");
        std::vector<double> values;
        if (file_.get_float_array("clip.vision.image_mean", values) && values.size() == 3)
            for (int c = 0; c < 3; ++c) mean[c] = static_cast<float>(values[c]);
        if (file_.get_float_array("clip.vision.image_std", values) && values.size() == 3)
            for (int c = 0; c < 3; ++c) std_[c] = static_cast<float>(values[c]);

        device_ = std::make_unique<Device>(gpu);
        namespace p = picture_programs;
        gemm_ = device_->pipeline(p::gemm);
        gemm_bf16_ = device_->pipeline(p::gemm_bf16);
        transpose_ = device_->pipeline(p::transpose);
        norm_ = device_->pipeline(p::norm);
        softmax_ = device_->pipeline(p::softmax);
        rope_ = device_->pipeline(p::rope);

        const uint64_t C = width, pixels = 3ull * patch * patch;
        std::vector<float> kernel = floats("v.patch_embd.weight", pixels * C);
        const std::vector<float> second = floats("v.patch_embd.weight.1", pixels * C);
        for (size_t i = 0; i < kernel.size(); ++i) kernel[i] += second[i];  // the same still picture for both frames
        patch_ = {upload(kernel.data(), kernel.size() * 4), vector("v.patch_embd.bias", C), false};
        const auto* table = file_.tensor("v.position_embd.weight");
        if (!table || table->dims.size() != 2 || table->dims[0] != C) throw std::runtime_error("v.position_embd.weight is missing");
        side_ = static_cast<int>(std::lround(std::sqrt(double(table->dims[1]))));
        if (side_ < 1 || side_ > 4096 || uint64_t(side_) * side_ != table->dims[1]) throw std::runtime_error("v.position_embd.weight is not a square of places");
        positions_ = floats("v.position_embd.weight", table->count());
        for (int i = 0; i < blocks; ++i) {
            const std::string at = "v.blk." + std::to_string(i) + ".";
            Block b;
            b.ln1 = layer_norm(at + "ln1", C);
            b.qkv = matrix(at + "attn_qkv", C, 3 * C);
            b.out = matrix(at + "attn_out", C, C);
            b.ln2 = layer_norm(at + "ln2", C);
            b.up = matrix(at + "ffn_up", C, ffn);
            b.down = matrix(at + "ffn_down", ffn, C);
            layers_.push_back(b);
        }
        post_ = layer_norm("v.post_ln", C);
        merge0_ = matrix("mm.0", 4 * C, 4 * C);
        merge2_ = matrix("mm.2", 4 * C, out);
        work(static_cast<int>(max_pixels / (int64_t(patch) * patch)));
    }

    const std::string& gpu_name() const { return device_->name; }
    size_t card_bytes() const { return taken_; }  // weights and work memory

    // One prepared picture -> [nx * ny][out], row i at (x = i % nx, y = i / nx). `dump`: a folder that gets every stage as
    // .npy, named as reference.py names them.
    std::vector<float> encode(const istos::vision::Prepared& picture, const std::string& dump = {}) {
        try {
            return rows(picture, dump);
        } catch (...) {
            device_->abandon();   // so that the next picture can be read
            throw;
        }
    }
    bool usable() const { return device_->usable(); }   // no: this process has lost the card

private:
    std::vector<float> rows(const istos::vision::Prepared& picture, const std::string& dump) {
        const int npx = picture.npx, npy = picture.npy, n = npx * npy, C = width, head = C / heads, m = n / 4;
        if (n <= 0 || npx % 2 || npy % 2) throw std::runtime_error("the prepared picture has no patches");
        work(n);
        dump_ = dump;
        const auto order = istos::vision::merge_window_order(npx, npy, merge);
        const int W = picture.resized.w, H = picture.resized.h, per = 3 * patch * patch;
        std::vector<float> in(size_t(n) * per);
        float* to = in.data();
        for (int at : order)
            for (int c = 0; c < 3; ++c)
                for (int y = 0; y < patch; ++y, to += patch)
                    std::copy_n(picture.pixels.data() + (size_t(c) * H + at / npx * patch + y) * W + at % npx * patch, patch, to);
        const auto placed = istos::vision::interpolate_positions_qwen(positions_.data(), side_, C, npx, npy, order);
        std::vector<float> cosine, sine;
        istos::vision::rope_tables_qwen(order, npx, head, theta_, cosine, sine);
        device_->upload(pixels_, in.data(), in.size() * 4);
        device_->upload(x_, placed.data(), placed.size() * 4);
        device_->upload(cos_, cosine.data(), cosine.size() * 4);
        device_->upload(sin_, sine.data(), sine.size() * 4);

        device_->begin();
        pending_ = 0;
        const uint32_t U = C;
        product({pixels_, 0, uint32_t(per)}, patch_, {x_, 0, U}, n, C, per, ADD);
        stage("embed", x_, n, C);
        for (size_t i = 0; i < layers_.size(); ++i) {
            const Block& b = layers_[i];
            normalize(b.ln1, x_, h_, n, C);
            product({h_, 0, U}, b.qkv, {qkv_, 0, 3 * U}, n, 3 * C, C);
            run(rope_, {qkv_, cos_, sin_, qkv_, qkv_, qkv_}, {uint32_t(n), uint32_t(heads), uint32_t(head / 2), 3 * U, 0, U},
                (2u * n * heads + 63) / 64);
            attend(n);
            product({att_, 0, U}, b.out, {x_, 0, U}, n, C, C, ADD);
            normalize(b.ln2, x_, h_, n, C);
            product({h_, 0, U}, b.up, {hidden_, 0, uint32_t(ffn)}, n, ffn, C, TANH);
            product({hidden_, 0, uint32_t(ffn)}, b.down, {x_, 0, U}, n, C, ffn, ADD);
            stage("block_" + std::string(i < 10 ? "0" : "") + std::to_string(i), x_, n, C);
        }
        normalize(post_, x_, h_, n, C);
        stage("post_ln", h_, n, C);
        product({h_, 0, 4 * U}, merge0_, {hidden_, 0, 4 * U}, m, 4 * C, 4 * C, ERF);
        stage("merger_hidden", hidden_, m, 4 * C);
        product({hidden_, 0, 4 * U}, merge2_, {att_, 0, uint32_t(out)}, m, out, 4 * C);
        device_->finish();
        std::vector<float> result(size_t(m) * out);
        device_->read(att_, result.data(), result.size() * 4);
        return result;
    }

    static constexpr uint32_t ADD = 1, BIAS = 2, TANH = 4, ERF = 8;
    static constexpr uint64_t DISPATCH = 1ull << 31, SUBMIT = 1ull << 32;  // products: kept short for the other users of a card
    static constexpr size_t SCORES = 64u << 20;  // bytes of attention scores held at once

    struct Matrix { int weight = 0, bias = 0; bool bf16 = false; };
    struct Norm { int weight = 0, bias = 0; };
    struct Block { Norm ln1, ln2; Matrix qkv, out, up, down; };
    struct View { int buffer; uint32_t at, row; };  // a matrix in a buffer: row r starts at at + r * row

    istos::vision::GgufFile file_;
    std::unique_ptr<Device> device_;
    int gemm_ = 0, gemm_bf16_ = 0, transpose_ = 0, norm_ = 0, softmax_ = 0, rope_ = 0;
    Matrix patch_, merge0_, merge2_;
    Norm post_;
    std::vector<Block> layers_;
    std::vector<float> positions_;
    int side_ = 48;
    float theta_ = 10000.0f;
    int capacity_ = 0, scored_rows_ = 0;
    size_t taken_ = 0;
    int pixels_ = 0, x_ = 0, h_ = 0, qkv_ = 0, values_ = 0, att_ = 0, hidden_ = 0, scores_ = 0, cos_ = 0, sin_ = 0;
    uint64_t pending_ = 0;
    std::string dump_;

    int number(const std::string& key) const {
        int64_t value = 0;
        if (!file_.get_int("clip.vision." + key, value) || value <= 0 || value > (1 << 20)) throw std::runtime_error("the mmproj has no clip.vision." + key);
        return static_cast<int>(value);
    }

    std::vector<uint8_t> bytes(const istos::vision::GgufTensor& t) const {
        std::vector<uint8_t> data;
        std::string err;
        if (!file_.read(t, data, err)) throw std::runtime_error(err);
        return data;
    }

    std::vector<float> floats(const std::string& name, uint64_t count) const {
        const auto* t = file_.tensor(name);
        if (!t || t->type != istos::vision::kGgmlF32 || t->count() != count) throw std::runtime_error(name + " is not the F32 tensor expected");
        std::vector<float> result(count);
        const auto data = bytes(*t);
        std::memcpy(result.data(), data.data(), data.size());
        return result;
    }

    int take(size_t n) {
        taken_ += n;
        return device_->alloc(n);
    }

    int upload(const void* data, size_t n) {
        const int buffer = take(n);
        device_->upload(buffer, data, n);
        return buffer;
    }

    int vector(const std::string& name, uint64_t count) {
        const auto data = floats(name, count);
        return upload(data.data(), data.size() * 4);
    }

    Norm layer_norm(const std::string& name, uint64_t n) { return {vector(name + ".weight", n), vector(name + ".bias", n)}; }

    // name.weight [to][from] in BF16 or F32, name.bias [to]
    Matrix matrix(const std::string& name, uint64_t from, uint64_t to) {
        const auto* t = file_.tensor(name + ".weight");
        if (!t || t->dims.size() != 2 || t->dims[0] != from || t->dims[1] != to ||
            (t->type != istos::vision::kGgmlF32 && t->type != istos::vision::kGgmlBF16))
            throw std::runtime_error(name + ".weight is not the matrix expected");
        const auto data = bytes(*t);
        return {upload(data.data(), data.size()), vector(name + ".bias", to), t->type == istos::vision::kGgmlBF16};
    }

    // Work memory for n patches. The device frees nothing before it closes, so a later, larger picture adds to it.
    void work(int n) {
        if (n <= capacity_) return;
        const size_t N = std::max(n, 4), C = width;
        pixels_ = take(N * 3 * patch * patch * 4);
        x_ = take(N * C * 4);
        h_ = take(N * C * 4);
        qkv_ = take(N * C * 12);
        values_ = take(N * C * 4);
        att_ = take(std::max(N * C, N / 4 * size_t(out)) * 4);
        hidden_ = take(N * std::max(size_t(ffn), C) * 4);
        scored_rows_ = static_cast<int>(std::clamp<size_t>(SCORES / (N * 4), 1, N));
        scores_ = take(size_t(scored_rows_) * N * 4);
        cos_ = take(N * (C / heads / 2) * 4);
        sin_ = take(N * (C / heads / 2) * 4);
        capacity_ = n;
    }

    void run(int program, std::array<int, 6> buffers, std::array<uint32_t, 16> push, uint32_t gx, uint32_t gy = 1) {
        device_->run(program, buffers, push, gx, gy);
    }

    void count(uint64_t products) {
        pending_ += products;
        if (pending_ < SUBMIT) return;
        device_->finish();
        device_->begin();
        pending_ = 0;
    }

    // c(r, o) = sum over k of a(r, k) b(o, k), in pieces of rows.
    void gemm(View a, View b, bool bf16, View c, int rows, int cols, int inner, uint32_t flags, int bias) {
        const uint64_t row = uint64_t(cols) * inner;
        const int piece = static_cast<int>(std::max<uint64_t>(64, DISPATCH / row / 64 * 64));
        for (int r = 0; r < rows; r += piece) {
            const int n = std::min(piece, rows - r);
            run(bf16 ? gemm_bf16_ : gemm_, {a.buffer, b.buffer, c.buffer, bias, bias, bias},
                {uint32_t(n), uint32_t(cols), uint32_t(inner), a.at + r * a.row, a.row, b.at, b.row, c.at + r * c.row, c.row, flags},
                (cols + 63) / 64, (n + 63) / 64);
            count(n * row);
        }
    }

    // c = a w^T + bias, as a linear layer computes it
    void product(View a, const Matrix& w, View c, int rows, int cols, int inner, uint32_t flags = 0) {
        gemm(a, {w.weight, 0, uint32_t(inner)}, w.bf16, c, rows, cols, inner, flags | BIAS, w.bias);
    }

    void normalize(const Norm& norm, int from, int to, int rows, int columns) {
        run(norm_, {from, norm.weight, to, norm.bias, norm.bias, norm.bias},
            {uint32_t(rows), uint32_t(columns), std::bit_cast<uint32_t>(1e-6f)}, rows);
        count(uint64_t(rows) * columns * 16);
    }

    // Full attention of every patch over every patch, head by head.
    void attend(int n) {
        const uint32_t C = width, N = n, head = width / heads;
        const float scale = 1.0f / std::sqrt(float(head));
        // the values the other way round, [width][n], so that P V is a product like the others
        run(transpose_, {qkv_, values_, values_, values_, values_, values_}, {N, C, 2 * C, 3 * C}, (N * (C / 4) + 63) / 64);
        for (uint32_t h = 0; h < uint32_t(heads); ++h)
            for (int r = 0; r < n; r += scored_rows_) {
                const int rows = std::min(scored_rows_, n - r);
                gemm({qkv_, r * 3 * C + h * head, 3 * C}, {qkv_, C + h * head, 3 * C}, false, {scores_, 0, N}, rows, n, head, 0, scores_);
                run(softmax_, {scores_, scores_, scores_, scores_, scores_, scores_}, {uint32_t(rows), N, std::bit_cast<uint32_t>(scale)}, rows);
                gemm({scores_, 0, N}, {values_, h * head * N, N}, false, {att_, r * C + h * head, C}, rows, head, n, 0, scores_);
            }
    }

    void stage(const std::string& name, int buffer, int rows, int columns) {
        if (dump_.empty()) return;
        device_->finish();
        std::vector<float> data(size_t(rows) * columns);
        device_->read(buffer, data.data(), data.size() * 4);
        istos::vision::write_npy(dump_ + "/" + name + ".npy", "<f4", {size_t(rows), size_t(columns)}, data.data(), 4);
        device_->begin();
        pending_ = 0;
    }
};

}  // namespace any
