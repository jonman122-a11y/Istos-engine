// What a program of the processor is given: the buffers and numbers that the card's program of the same name is given.
//
// The engine writes a step as a list of jobs: a program by name, up to six buffers, sixteen numbers (eight whole, eight
// real, as the shaders' `p.u[]` and `p.f[]`) and the numbers of workgroups. On a card the program is a compute shader. Here
// it is a function of this file's kind, and it has computed when it returns. The numbers of workgroups depend on the card
// and are not used: every program takes its sizes from p.u[] as its shader does.
//
// Rules for every program here:
//  - The same answer whatever the number of threads: a row of the answer belongs to one task, and sums run in a fixed order.
//  - A buffer is read and written with the layout the shader of the same name uses, so that the engine's other programs,
//    and the card in a split run, find what they expect.
//  - A matrix of the model is not in its buffer: `w[i]` says where the file holds it (Weights).
#pragma once
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace any::cpu {

// A matrix as the file holds it. Row r of the buffer that stands for it is row(r): with `only`, the buffer's experts are those
// experts of the file, in that order, n1 rows each.
struct Packed;   // cpu_pack.hpp: the matrix as the fast kernels read it
struct Weights {
    std::shared_ptr<const Packed> packed;   // null: none is made for this format, and a product decodes the file's rows
    int format = -1;               // any::Q as a number (gguf.hpp)
    const uint8_t* data = nullptr;
    size_t row_bytes = 0;
    uint64_t rows = 0;             // of the buffer
    uint32_t n0 = 0, n1 = 0;       // numbers a row; rows of one matrix (an expert, where there are several)
    std::vector<uint32_t> only;
    const uint8_t* row(uint64_t r) const {
        if (only.empty()) return data + r * row_bytes;
        return data + (uint64_t(only[size_t(r / n1)]) * n1 + r % n1) * row_bytes;
    }
};

// Threads that sleep between jobs. each(n, f) calls f(i) for every i below n, each once, and returns when all are done.
// Which thread takes which i is not fixed, so f(i) must not depend on it.
class Team {
public:
    explicit Team(unsigned threads) {
        for (unsigned i = 1; i < (std::max)(1u, threads); ++i) workers_.emplace_back([this] { work(); });
    }
    ~Team() {
        { std::lock_guard<std::mutex> lock(m_); stop_ = true; ++round_; }
        wake_.notify_all();
        for (auto& w : workers_) w.join();
    }
    unsigned size() const { return unsigned(workers_.size()) + 1; }
    void each(size_t n, const std::function<void(size_t)>& f) {
        if (n <= 1 || workers_.empty()) { for (size_t i = 0; i < n; ++i) f(i); return; }
        {
            std::lock_guard<std::mutex> lock(m_);
            f_ = &f; n_ = n; next_.store(0); left_ = workers_.size(); failed_ = nullptr; ++round_;
        }
        wake_.notify_all();
        take();
        std::unique_lock<std::mutex> lock(m_);
        done_.wait(lock, [this] { return left_ == 0; });
        f_ = nullptr;
        if (failed_) std::rethrow_exception(failed_);   // what a task threw is thrown to the caller, once all have stopped
    }
private:
    void take() {
        try { for (size_t i; (i = next_.fetch_add(1)) < n_;) (*f_)(i); }
        catch (...) {
            next_.store(n_);   // the others take no more
            std::lock_guard<std::mutex> lock(m_);
            if (!failed_) failed_ = std::current_exception();
        }
    }
    void work() {
        size_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lock(m_);
                wake_.wait(lock, [&] { return round_ != seen; });
                seen = round_;
                if (stop_) return;
            }
            take();
            { std::lock_guard<std::mutex> lock(m_); --left_; }
            done_.notify_one();
        }
    }
    std::vector<std::thread> workers_;
    std::mutex m_;
    std::condition_variable wake_, done_;
    const std::function<void(size_t)>* f_ = nullptr;
    size_t n_ = 0, left_ = 0, round_ = 0;
    std::atomic<size_t> next_{0};
    bool stop_ = false;
    std::exception_ptr failed_;
};

struct Span {
    uint8_t* p = nullptr;
    size_t bytes = 0;
    float* f() const { return reinterpret_cast<float*>(p); }
    uint32_t* u() const { return reinterpret_cast<uint32_t*>(p); }
    uint16_t* h() const { return reinterpret_cast<uint16_t*>(p); }
    int8_t* i8() const { return reinterpret_cast<int8_t*>(p); }
    size_t floats() const { return bytes / 4; }
};

struct Run {
    std::array<Span, 6> b;                 // the bindings 0 to 5; an unused one is a small buffer of zeros
    std::array<const Weights*, 6> w{};     // for a binding that stands for a matrix of the model, else null
    const uint32_t* p = nullptr;           // the sixteen numbers
    uint32_t gx = 1, gy = 1, gz = 1;       // the card's workgroups: a few programs are given a count this way (see each program)
    Team* team = nullptr;
    uint32_t u(int i) const { return p[i]; }
    float f(int i) const { float v; std::memcpy(&v, p + 8 + i, 4); return v; }
    uint32_t fu(int i) const { return p[8 + i]; }   // a whole number passed among the real ones, as floatBitsToUint(p.f[i])
    void each(size_t n, const std::function<void(size_t)>& f) const { team->each(n, f); }
};
using Op = void (*)(const Run&);
// name: the program's name without a weight format, as "norm" or "step" (of "step_Q4_K").
using Table = std::unordered_map<std::string, Op>;

// Half precision, as the card stores it. to_half rounds to the nearest, ties to even, as GLSL's packHalf2x16 does on the cards
// this was checked on; from_half is exact.
inline float from_half(uint16_t h) {
    const uint32_t s = uint32_t(h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023;
    uint32_t bits;
    if (e == 0) {
        if (!m) bits = s;
        else { int shift = 0; uint32_t mm = m; while (!(mm & 1024)) { mm <<= 1; ++shift; } bits = s | uint32_t(113 - shift) << 23 | (mm & 1023) << 13; }
    } else if (e == 31) bits = s | 0x7f800000u | m << 13;
    else bits = s | (e + 112) << 23 | m << 13;
    float f; std::memcpy(&f, &bits, 4); return f;
}
inline uint16_t to_half(float f) {
    uint32_t x; std::memcpy(&x, &f, 4);
    const uint32_t s = (x >> 16) & 0x8000u, mag = x & 0x7fffffffu;
    if (mag >= 0x7f800000u) return uint16_t(s | 0x7c00u | (mag > 0x7f800000u ? 0x200u : 0u));
    if (mag >= 0x477ff000u) return uint16_t(s | 0x7c00u);          // rounds to infinity
    if (mag < 0x33000001u) return uint16_t(s);                      // rounds to zero
    const int e = int(mag >> 23) - 127;
    uint32_t m = (mag & 0x7fffffu) | 0x800000u;
    if (e < -14) {                                                   // subnormal
        const int shift = -e - 1;                                    // 14..24
        const uint32_t kept = m >> shift, rest = m & ((1u << shift) - 1), halfway = 1u << (shift - 1);
        return uint16_t(s | (kept + ((rest > halfway) || (rest == halfway && (kept & 1)))));
    }
    const uint32_t kept = m >> 13, rest = m & 0x1fffu;
    const uint32_t h = (uint32_t(e + 15) << 10) + (kept & 0x3ffu) + ((rest > 0x1000u) || (rest == 0x1000u && (kept & 1)));
    return uint16_t(s | h);
}

}  // namespace any::cpu
