// The device without a card: system memory for buffers, a function for every program, the processor's threads.
#pragma once
#include "cpu_run.hpp"
#include "cpu_kept.hpp"
#include "from_drive.hpp"
#include <algorithm>
#include <chrono>
#include <future>
#include "../vulkan_direct/vk_device.hpp"
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace any::cpu {

// Every program the processor has, by name without the weight format. Filled by cpu_ops.hpp.
inline void add_programs(Table& table);
// The names of the embedded programs by their code: the engine asks a device for a program by its code.
inline const std::unordered_map<const std::vector<uint32_t>*, std::string>& names();

inline unsigned threads_wanted() {
    if (const char* asked = std::getenv("ISTOS_CPU_THREADS")) { const int n = std::atoi(asked); if (n > 0) return unsigned(n); }
    // One thread a core: a second thread on a core shares its arithmetic units, and the weights come no faster.
    unsigned logical = std::thread::hardware_concurrency(), cores = 0;
#ifdef _WIN32
    DWORD bytes = 0;
    GetLogicalProcessorInformation(nullptr, &bytes);
    std::vector<SYSTEM_LOGICAL_PROCESSOR_INFORMATION> info(bytes / sizeof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION));
    if (!info.empty() && GetLogicalProcessorInformation(info.data(), &bytes)) for (const auto& i : info) cores += i.Relationship == RelationProcessorCore;
#endif
    return (std::max)(1u, cores ? cores : (std::max)(1u, logical / 2));
}

class CpuDevice : public SoftDevice {
public:
    CpuDevice() : team_(threads_wanted()) { add_programs(table_); }
    ~CpuDevice() override {
        if (pool_.brought) std::fprintf(stderr, "processor: %.1f%% of the experts asked for were packed already, %llu were not\n", 100.0 * double(pool_.met) / double(pool_.met + pool_.brought), static_cast<unsigned long long>(pool_.brought));
        for (auto& b : buffers_) if (b.whole < 0 && b.p) give(b.p, b.bytes);
    }
    void describe(Device& d) override {
        d.name = "processor, " + std::to_string(team_.size()) + " threads";
        d.free_bytes = free_memory();
        d.max_storage_buffer_range = 0xffffffffu;
        d.shared_bytes = 16384;
        d.max_lanes = 64;
        d.subgroup_size = 16;   // neither 32 nor 64: the engine then asks for the programs every card has (pick, delta_narrow)
        d.arithmetic = true;
    }
    int alloc(size_t bytes) override {
        Buffer b;
        b.bytes = (bytes + 63) & ~size_t(63);
        b.p = take(b.bytes);
        buffers_.push_back(b);
        return int(buffers_.size() - 1);
    }
    int part(int handle, size_t offset, size_t bytes) override {
        const Buffer whole = at(handle);
        if (!bytes || offset + bytes > whole.bytes || offset % 4) throw std::invalid_argument("A part of a buffer must lie inside it");
        Buffer b;
        b.p = whole.p + offset; b.bytes = bytes; b.offset = whole.offset + offset; b.whole = whole.whole < 0 ? handle : whole.whole;
        buffers_.push_back(b);
        return int(buffers_.size() - 1);
    }
    std::array<size_t, 3> range(int handle) const override {
        const Buffer& b = at(handle);
        return {size_t(b.whole < 0 ? handle : b.whole), b.offset, b.offset + b.bytes};
    }
    void upload(int handle, const void* data, size_t n) override {
        const Buffer& b = at(handle);
        if (n > b.bytes) throw std::invalid_argument("An upload does not fit its buffer");
        std::memcpy(b.p, data, n);
    }
    void read(int handle, void* out, size_t n) override {
        const Buffer& b = at(handle);
        if (n > b.bytes) throw std::invalid_argument("A read is past its buffer");
        std::memcpy(out, b.p, n);
    }
    void read_at(int handle, size_t offset, void* out, size_t n) override {
        const Buffer& b = at(handle);
        if (offset + n > b.bytes) throw std::invalid_argument("A read is past its buffer");
        std::memcpy(out, b.p + offset, n);
    }
    void duplicate(int from, int to) override {
        const Buffer &a = at(from), &b = at(to);
        if (b.bytes < a.bytes) throw std::invalid_argument("The copy does not fit its buffer");
        std::memcpy(b.p, a.p, a.bytes);
    }
    void copy(int from, size_t from_at, int to, size_t to_at, size_t bytes) override {
        const Buffer &a = at(from), &b = at(to);
        if (from_at + bytes > a.bytes || to_at + bytes > b.bytes) throw std::invalid_argument("A stretch lies outside its buffer");
        std::memcpy(b.p + to_at, a.p + from_at, bytes);
    }
    void give_back(int handle) override {
        Buffer& b = buffers_.at(size_t(handle));
        if (b.whole < 0 && b.p) give(b.p, b.bytes);
        b.p = nullptr;
        b.bytes = 0;
    }
    void clear(const std::vector<int>& handles) override {
        for (const int h : handles) { const Buffer& b = at(h); std::memset(b.p, 0, b.bytes); }
    }
    int pipeline(const std::vector<uint32_t>& code) override {
        const auto found = names().find(&code);
        if (found == names().end()) throw std::invalid_argument("The processor was asked for a program that is not one of the engine's");
        Program made;
        made.name = found->second;
        // A product's name ends in the weight format ("step_Q4_K"): the function is that of its kind, and the format comes with the matrix.
        const size_t cut = made.name.find('_');
        const auto whole = table_.find(made.name);
        made.op = whole != table_.end() ? whole->second : nullptr;
        if (!made.op && cut != std::string::npos) {
            const auto kind = table_.find(made.name.substr(0, cut));
            if (kind != table_.end() && made.name.compare(0, 5, "near_") != 0 && made.name.compare(0, 6, "draft_") != 0 && made.name.compare(0, 6, "delta_") != 0) made.op = kind->second;
        }
        programs_.push_back(made);
        return int(programs_.size() - 1);
    }
    void run(int program, const std::array<int, 6>& buffers, const std::array<uint32_t, 16>& push, uint32_t gx, uint32_t gy, uint32_t gz) override {
        const Program& made = programs_.at(size_t(program));
        if (!told_) {
            told_ = true;
            settle();
            std::fprintf(stderr, "processor: %s kernels, %zu of %zu matrices packed, %.0f MiB in %.1f s\n", plain_ ? "no" : kernels().name, packed_, weights_.size(),
                         double(packed_bytes_) / 1048576.0, pack_ms_ / 1000.0);
            if (!pool_.all.empty() && !pool_.room) std::fprintf(stderr, "processor: experts are read from the file's bytes at every use\n");
            else if (!pool_.all.empty()) std::fprintf(stderr, "processor: experts are packed when they are used, at most %.1f of %.1f GiB at a time\n", double(pool_.room) / (1 << 30), double(kept_bytes_) / (1 << 30));
        }
        if (!made.op) throw std::runtime_error("the processor has no program " + made.name + " yet");
        Run r;
        for (int i = 0; i < 6; ++i) {
            const Buffer& b = at(buffers[size_t(i)]);
            r.b[size_t(i)] = {b.p, b.bytes};
            const auto w = weights_.find(buffers[size_t(i)]);
            r.w[size_t(i)] = w == weights_.end() ? nullptr : &w->second;
        }
        r.p = push.data();
        r.gx = gx; r.gy = gy; r.gz = gz;
        r.team = &team_;
        if (trace_) std::fprintf(stderr, "cpu: %s\n", made.name.c_str());
        made.op(r);
    }
    void weights(int handle, int format, const uint8_t* data, size_t row_bytes, uint64_t rows, uint32_t n0, uint32_t n1, const uint32_t* only, size_t only_count) override {
        Weights w;
        w.format = format; w.data = data; w.row_bytes = row_bytes; w.rows = rows; w.n0 = n0; w.n1 = n1;
        if (only) w.only.assign(only, only + only_count);
        if (!plain_) {   // once, here: decoding the file's layout at every use was measured too slow
            Weights one;   // the first expert alone
            one.format = format; one.data = data; one.row_bytes = row_bytes; one.rows = n1; one.n0 = n0; one.n1 = n1;
            const auto form = n1 && rows > n1 && rows % n1 == 0 ? packing::layout(one) : packing::Layout{};
            // Experts wait until the first product, when it is known whether there is room for all (settle()).
            if (form.all && form.kind == Packed::Kind::strips && (!told_ || !pool_.all.empty())) { w.kept = std::make_shared<Kept>(pool_, w, form); kept_bytes_ += w.kept->bytes(); }
            else now(w);
        }
        weights_[handle] = std::move(w);
#ifdef _WIN32
        // The buffer stands for the matrix and is never written: its addresses stay, but Windows need not promise memory for them.
        // Two matrices may share one buffer, so only the pages that are this one's alone.
        const Buffer& b = at(handle);
        const uintptr_t page = 4096, from = (reinterpret_cast<uintptr_t>(b.p) + page - 1) / page * page, to = (reinterpret_cast<uintptr_t>(b.p) + b.bytes) / page * page;
        if (b.p && to > from) VirtualFree(reinterpret_cast<void*>(from), to - from, MEM_DECOMMIT);
#endif
    }
    static uint64_t free_memory() {
#ifdef _WIN32
        MEMORYSTATUSEX m{};
        m.dwLength = sizeof m;
        return GlobalMemoryStatusEx(&m) ? m.ullAvailPhys : 0;
#else
        return uint64_t(sysconf(_SC_AVPHYS_PAGES)) * uint64_t(sysconf(_SC_PAGESIZE));
#endif
    }
private:
    static Piece whole(const Weights& w) { return {w.data, size_t(w.rows) * w.row_bytes}; }
    void now(Weights& w) {
        const auto t0 = std::chrono::steady_clock::now();
        if (w.only.empty()) fetch({whole(w)});
        w.packed = pack(w, team_);
        if (w.packed) { ++packed_; packed_bytes_ += w.packed->size; if (w.only.empty()) let_go(whole(w)); }   // the file's copy is not read again
        pack_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    // Experts are packed at once where all of them fit beside 3 GiB for the context's cells, the file's pages and the other programs.
    // Else none is: they are computed from the file's bytes (file_products), because a part of them packed lies in memory twice and
    // leaves less of it for the file. ISTOS_CPU_EXPERTS=GiB asks for a pool of that size instead (cpu_kept.hpp), 0 for none.
    void settle() {
        if (pool_.all.empty()) return;
        const char* asked = std::getenv("ISTOS_CPU_EXPERTS");
        const double all = double(kept_bytes_) / (1 << 30), gib = asked ? std::atof(asked) : double(free_memory()) / (1 << 30) - 3.0 >= all ? all + 0.001 : 0.0;
        pool_.room = gib > 0 ? size_t(gib * (1 << 30)) : 0;
        if (kept_bytes_ > pool_.room) return;
        std::vector<Weights*> wait;   // in the file's order, and the next one is asked of the drive while one is packed
        for (auto& [handle, w] : weights_) if (w.kept) wait.push_back(&w);
        std::sort(wait.begin(), wait.end(), [](const Weights* a, const Weights* b) { return a->data < b->data; });
        for (size_t i = 0; i < wait.size(); ++i) {
            std::future<void> next;
            if (i + 1 < wait.size()) next = std::async(std::launch::async, [w = wait[i + 1]] { fetch({whole(*w)}); });
            wait[i]->kept.reset();
            now(*wait[i]);
        }
        kept_bytes_ = 0;
    }
    struct Buffer { uint8_t* p = nullptr; size_t bytes = 0, offset = 0; int whole = -1; };
    struct Program { std::string name; Op op = nullptr; };
    const Buffer& at(int handle) const {
        if (handle < 0 || size_t(handle) >= buffers_.size()) throw std::out_of_range("No such buffer");
        return buffers_[size_t(handle)];
    }
    // Zeroed, and backed by memory only where it is written: the buffers that stand for the model's matrices are never written.
    static uint8_t* take(size_t bytes) {
#ifdef _WIN32
        void* p = VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        if (!p) throw std::bad_alloc();
        return static_cast<uint8_t*>(p);
#else
        void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (p == MAP_FAILED) throw std::bad_alloc();
        return static_cast<uint8_t*>(p);
#endif
    }
    static void give(uint8_t* p, size_t bytes) {
#ifdef _WIN32
        (void)bytes;
        VirtualFree(p, 0, MEM_RELEASE);
#else
        munmap(p, bytes);
#endif
    }
    std::vector<Buffer> buffers_;
    std::vector<Program> programs_;
    Pool pool_;                                  // before the matrices, which give their experts back to it
    size_t kept_bytes_ = 0;
    std::unordered_map<int, Weights> weights_;
    Table table_;
    Team team_;
    const bool trace_ = std::getenv("ISTOS_CPU_TRACE") != nullptr;
    const bool plain_ = std::getenv("ISTOS_CPU_PLAIN") != nullptr;   // tests: nothing packed, every product decodes the file's rows
    bool told_ = false;
    size_t packed_ = 0, packed_bytes_ = 0;
    double pack_ms_ = 0;
};

}  // namespace any::cpu
