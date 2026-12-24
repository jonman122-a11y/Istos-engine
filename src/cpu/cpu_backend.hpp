#pragma once
#include "engine/serve_loop.hpp"
#include <memory>
#include <string>
#include <vector>

namespace qe::cpu {
constexpr int default_context_size = 256, vocab_size = 248320;
constexpr bool valid_context_size(int size) {
    return size == 256 || size == 512 || size == 1024 || size == 2048;
}
enum class PrefixMode { Off, Aligned, AlignedBranch };
struct Options {
    std::string model;
    std::string table;
    int threads = 4;
    int batch = 16;
    bool profile = false;
    int context_size = default_context_size;
    int vk_layers = 0;
    PrefixMode prefix_mode = PrefixMode::Off;
    bool avx2_greedy = false;
    bool idle_prepare = false;
};
struct Engine : serve::Backend {
    virtual bool idle_slice() = 0;
    virtual std::vector<int64_t> format(const std::string& text) const = 0;
    virtual std::string piece(int32_t token) const = 0;
    virtual bool terminal(int32_t token) const = 0;
};
std::unique_ptr<Engine> load(Options opts);
bool phase_check();
bool supported(const protocol::GenRequest& r);
} // namespace qe::cpu
