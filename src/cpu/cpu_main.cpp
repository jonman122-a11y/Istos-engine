#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#include <intrin.h>
#include "cpu_backend.hpp"
#include "greedy.hpp"
#include "prefix_checkpoint.hpp"
#include "idle_prefix.hpp"
#include "working_set.hpp"
#ifdef ISTOS_VULKAN
#include "vk_device.hpp"
#endif
#include "engine/journal.hpp"
#include "engine/telemetry.hpp"
#include "engine/ws_trim.hpp"
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <thread>

namespace {
using namespace qe;
using namespace qe::cpu;
constexpr SIZE_T MiB = 1024u * 1024u;
constexpr auto main_size = 15537914144ull;
constexpr auto table_size = 11520258240ull;
bool has_cpu() {
    int r[4]{};
    __cpuid(r, 0);
    if (r[0] < 7) return false;
    __cpuidex(r, 1, 0);
    constexpr int need = (1 << 27) | (1 << 28) | (1 << 29) | (1 << 12);
    if ((r[2] & need) != need || (_xgetbv(0) & 6) != 6) return false;
    __cpuidex(r, 7, 0);
    return (r[1] & (1 << 5)) && (r[1] & (1 << 8));
}

struct Usage {
    SIZE_T available, resident, peak, committed;
};
Usage usage() {
    MEMORYSTATUSEX m{};
    m.dwLength = sizeof(m);
    PROCESS_MEMORY_COUNTERS_EX p{};
    if (!GlobalMemoryStatusEx(&m) ||
        !GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&p), sizeof(p)))
        throw std::runtime_error("memory counters unavailable");
    return {m.ullAvailPhys / MiB, p.WorkingSetSize / MiB, p.PeakWorkingSetSize / MiB, p.PrivateUsage / MiB};
}
void memory_report(const char* phase) {
    auto u = usage();
    std::fprintf(stderr, "%s  free=%zu MiB  working=%zu MiB  peak=%zu MiB  private=%zu MiB\n",
                 phase, u.available, u.resident, u.peak, u.committed);
}
void memory_admission() {
    if (usage().available < 4096) throw std::runtime_error("less than 4 GiB available before load");
    const HANDLE process = GetCurrentProcess();
    auto read = [process](ws::Limits& out) {
        DWORD flags = 0;
        if (!GetProcessWorkingSetSizeEx(process, &out.minimum, &out.maximum, &flags)) {
            const DWORD error = GetLastError();
            std::fprintf(stderr, "Working set: query failed win32=%lu\n", error);
            return false;
        }
        out.hard = (flags & QUOTA_LIMITS_HARDWS_MAX_ENABLE) != 0;
        std::fprintf(stderr, "Working set: minimum=%zu bytes maximum=%zu bytes flags=%lu\n",
                     out.minimum, out.maximum, flags);
        return !(out.hard && (flags & QUOTA_LIMITS_HARDWS_MAX_DISABLE));
    };
    auto write = [process](size_t minimum, size_t maximum) {
        if (SetProcessWorkingSetSizeEx(process, minimum, maximum, QUOTA_LIMITS_HARDWS_MAX_ENABLE))
            return true;
        const DWORD error = GetLastError();
        std::fprintf(stderr, "Working set: request=%zu MiB refused win32=%lu\n", maximum / MiB, error);
        return false;
    };
    const auto limit = ws::admit(read, write);
    if (!limit) throw std::runtime_error("no verified 3-8 GiB hard working-set limit; stopped before model load");
    std::fprintf(stderr, "Working set: verified hard maximum=%zu MiB\n", limit / MiB);
    if (usage().available < 4096) throw std::runtime_error("less than 4 GiB available after memory check");
}
// Retain the low-memory pilot minimum. A direct operator can request extra
// reserve without changing the hard working-set admission or the watchdog.
const char* reserve_base() {
    char value[2]{};
    if (GetEnvironmentVariableA("QE_WS_TRIM_BELOW_GIB", value, 2) == 1) {
        switch (value[0]) {
            case '4': return "4";
            case '5': return "5";
            case '6': return "6";
            case '7': return "7";
            case '8': return "8";
        }
    }
    return "3";
}
void protect(bool smoke) {
    memory_admission();
    if (_putenv_s("QE_WS_TRIM_BELOW_GIB", reserve_base()) || _putenv_s("QE_WS_TRIM_MODE", "") ||
        _putenv_s("QE_WS_TRIM_SEC", "0") || _putenv_s("QE_SERVE_INPUT", ""))
        throw std::runtime_error("unable to set pilot limits");
    ws_trim::start();
    std::thread([smoke] {
        const auto start = GetTickCount64();
        for (;;) {
            try {
                const auto u = usage();
                if (u.available < 1536 || u.committed > 4096 || u.resident > 9216 ||
                    (smoke && GetTickCount64() - start >= 300000)) {
                    memory_report("STOP memory or timeout");
                    std::fflush(stderr);
                    std::_Exit(4);
                }
            } catch (...) { std::_Exit(4); }
            Sleep(200);
        }
    }).detach();
}

struct Settings {
    std::string action;
    Options opts{"models/IQ3_XXS.gguf", "models/PLE-IQ4_NL.gguf", 4};
};
bool ordinary_cpu_environment([[maybe_unused]] const wchar_t* name, [[maybe_unused]] std::wstring_view expected) {
#ifdef ISTOS_VULKAN
    return false;
#else
    wchar_t setting[16]{};
    const DWORD length = GetEnvironmentVariableW(name, setting, 16);
    return length < 16 && std::wstring_view(setting, length) == expected;
#endif
}

PrefixMode prefix_from_environment() {
    if (ordinary_cpu_environment(L"ISTOS_CPU_PREFIX", L"aligned-branch")) return PrefixMode::AlignedBranch;
    return ordinary_cpu_environment(L"ISTOS_CPU_PREFIX", L"aligned") ? PrefixMode::Aligned : PrefixMode::Off;
}

Settings parse(const std::vector<std::string>& args, [[maybe_unused]] PrefixMode prefix_env = PrefixMode::Off,
               [[maybe_unused]] bool greedy_env = false) {
    Settings s;
    if (args.empty()) throw std::invalid_argument("choose --smoke, --chat, --serve, --self-test --phase-check or --memory-check");
    s.action = args.front();
#ifdef ISTOS_VULKAN
    if (s.action == "--vulkan-probe" && args.size() == 1) return s;
#endif
    if ((s.action == "--self-test" || s.action == "--phase-check" || s.action == "--memory-check") && args.size() == 1) return s;
    if (s.action != "--chat" && s.action != "--serve" && s.action != "--smoke")
        throw std::invalid_argument("unrecognized CPU mode");
    bool threads = false, main = false, table = false, batch = false, context = false;
    [[maybe_unused]] bool prefix_arg = false;
    bool greedy_arg = false;
    for (size_t i = 1; i < args.size(); i += 2) {
        if (i+1 == args.size() || args[i+1].empty()) throw std::invalid_argument("missing argument");
        const auto& v = args[i+1];
        if (!threads && args[i] == "--threads") {
            threads = true;
            if (v.size() != 1 || v[0] < '1' || v[0] > '4') throw std::invalid_argument("threads must be 1 through 4");
            s.opts.threads = v[0] - '0';
        } else if (!batch && args[i] == "--batch") {
            batch = true;
            if (v != "16" && v != "32" && v != "34") throw std::invalid_argument("batch must be 16, 32 or 34");
            s.opts.batch = v == "16" ? 16 : v == "32" ? 32 : 34;
        } else if (!context && args[i] == "--ctx") {
            context = true;
            const auto end = v.data() + v.size();
            const auto parsed = std::from_chars(v.data(), end, s.opts.context_size);
            if (parsed.ec != std::errc{} || parsed.ptr != end || !valid_context_size(s.opts.context_size))
                throw std::invalid_argument("context must be 256, 512, 1024 or 2048");
        } else if (!greedy_arg && args[i] == "--greedy") {
            if (v != "scalar" && v != "avx2") throw std::invalid_argument("greedy expects scalar or avx2");
            greedy_arg = true;
            s.opts.avx2_greedy = v == "avx2";
        } else if (!prefix_arg && args[i] == "--prefix-cache") {
#ifdef ISTOS_VULKAN
            throw std::invalid_argument("prefix cache requires the ordinary CPU build");
#else
            if (s.action != "--serve" || (v != "aligned" && v != "aligned-branch" && v != "off"))
                throw std::invalid_argument("prefix cache expects aligned, aligned-branch or off and requires --serve");
            prefix_arg = true;
            if (v == "aligned") s.opts.prefix_mode = PrefixMode::Aligned;
            if (v == "aligned-branch") s.opts.prefix_mode = PrefixMode::AlignedBranch;
#endif
        } else if (!s.opts.profile && args[i] == "--profile") {
            if (v != "phases") throw std::invalid_argument("profile expects phases");
            s.opts.profile = true;
        } else if (!main && args[i] == "--native-gguf") {
            main = true;
            s.opts.model = v;
        } else if (!table && args[i] == "--ple-gguf") {
            table = true;
            s.opts.table = v;
        } else throw std::invalid_argument("unsupported or repeated argument");
    }
#ifndef ISTOS_VULKAN
    if (!prefix_arg && s.action == "--serve") s.opts.prefix_mode = prefix_env;
    if (!greedy_arg && s.action == "--serve") s.opts.avx2_greedy = greedy_env;
#endif
    if (main != table) throw std::invalid_argument("supply both GGUF paths together");
    return s;
}
void verify_file(const std::string& name, uintmax_t size) {
    std::error_code ec;
    if (std::filesystem::file_size(name, ec) != size || ec)
        throw std::runtime_error("missing or incorrect GGUF size, check both model files");
}
bool check_desktop_protocol() {
    struct Probe final : serve::Backend {
        std::vector<protocol::GenRequest> requests;
        int64_t n_vocab() const override { return vocab_size; }
        protocol::InfoFields info() const override {
            protocol::InfoFields f;
            f.context = 512;
            return f;
        }
        serve::GenOutcome generate(const protocol::GenRequest& req, const serve::LineOut& out,
                                   const std::atomic<bool>&) override {
            requests.push_back(req);
            out(protocol::token_line(248046));
            serve::GenOutcome result;
            result.done.generated = 1;
            result.done.prompt_tokens = static_cast<int64_t>(req.ids.size());
            return result;
        }
    } probe;

    // Desktop's greedy request omits temperature, uses comma-separated IDs
    // and sends the full token history on the next turn.
    serve::LineQueue q;
    q.push_line("GEN 501 ckpt=0 1,2,3");
    q.push_line("GEN 502 ckpt=0 1,2,3");
    q.push_line("GEN 2 temperature=0 ckpt=0 1,2,3,248046,4,5");
    q.push_line("QUIT");
    serve::LoopOptions options;
    options.max_context = probe.info().context;
    std::vector<std::string> lines;
    const int rc = serve::run_serve(probe, options, q, [&](const auto& line) { lines.push_back(line); });
    telemetry::set_extra({});
    return rc == 0 && lines.size() == 7 && lines[0].starts_with("INFO ") &&
        lines[0].find(" context=512 ") != std::string::npos && lines[1] == "READY 512 stop\n" &&
        lines[4].starts_with("ERR ") && lines[4].find("exceeds the context (512)") != std::string::npos &&
        probe.requests.size() == 2 && supported(probe.requests[0]) && supported(probe.requests[1]) &&
        probe.requests[0].ckpt == 0 && probe.requests[1].ckpt == 0 &&
        probe.requests[0].max_new == 501 && probe.requests[0].ids == std::vector<int64_t>{1, 2, 3} &&
        probe.requests[1].ids == std::vector<int64_t>{1, 2, 3, 248046, 4, 5};
}
bool check_prefix_cache() {
    constexpr std::array<int32_t, 9> ids{1, 2, 3, 4, 5, 6, 7, 8, 9};
    constexpr std::array<int32_t, 9> edited{1, 2, 3, 4, 9, 6, 7, 8, 9};
    const auto short_prefix = std::span(ids).first(4);
    const auto long_prefix = std::span(ids).first(8);
    if (prefix_boundary(0, 16) != 0 || prefix_boundary(16, 16) != 0 ||
        prefix_boundary(17, 16) != 16 || prefix_boundary(64, 32) != 32 ||
        prefix_boundary(69, 34) != 68 || prefix_boundary(2040, 16) != 2032)
        return false;

    const auto write = [](uint8_t* data, size_t size) {
        std::fill_n(data, size, uint8_t{42});
        return size;
    };
    const auto read = [](const uint8_t* data, size_t size) {
        return std::all_of(data, data + size, [](uint8_t byte) { return byte == 42; }) ? size : 0;
    };
    PrefixCheckpoint foreground, pending, public_template;
    if (!foreground.capture(short_prefix, 4, 4, write) ||
        foreground.match(ids) != 4 || foreground.match(edited) != 4 ||
        foreground.match(short_prefix) || !foreground.restore(read))
        return false;
    if (pending.capture(long_prefix, 8, 7, write) ||
        pending.capture(long_prefix, 8, 8, [](uint8_t*, size_t) { return 0; }) ||
        pending.bytes() || pending.count() || !foreground.restore(read))
        return false;

    if (!public_template.capture(short_prefix, 4, 4, write) ||
        !pending.capture(long_prefix, 8, 8, write))
        return false;
    foreground.swap(pending);
    if (foreground.match(ids) != 8 || foreground.match(long_prefix) ||
        foreground.match(edited) || !foreground.restore(read) ||
        foreground.restore([](const uint8_t*, size_t) { return 0; }))
        return false;
    // Reset removes the foreground's match regardless of prompt equality.
    foreground.clear();
    return !foreground.count() && !foreground.match(ids) && !foreground.restore(read) &&
        public_template.match(edited) == 4 && public_template.restore(read);
}

bool check_branch_checkpoints() {
    constexpr std::array<int32_t, 9> ids{1, 2, 3, 4, 5, 6, 7, 8, 9};
    constexpr std::array<int32_t, 9> edited{1, 2, 3, 4, 9, 6, 7, 8, 9};
    const auto tokens = std::span(ids);
    PrefixHistory history;
    const auto write = [](uint8_t* data, size_t size) {
        std::fill_n(data, size, uint8_t{42});
        return size;
    };
    const auto read = [](PrefixCheckpoint& checkpoint, int count) {
        return count == checkpoint.count() && checkpoint.restore([](const uint8_t* data, size_t size) {
            return std::all_of(data, data + size, [](uint8_t byte) { return byte == 42; }) ? size : 0;
        });
    };
    if (!history.public_template.capture(tokens.first(2), 2, history.remaining_bytes(), write)) return false;
    {
        PrefixCheckpoint saved;
        if (!saved.capture(tokens.first(4), 4, history.remaining_bytes(), write)) return false;
        history.publish(saved, true);
    }
    {
        PrefixCheckpoint saved;
        if (!saved.capture(tokens.first(8), 8, history.remaining_bytes(), write)) return false;
        history.publish(saved, true);
    }
    if (history.remaining_bytes() != prefix_cache_bytes - 14 ||
        history.remaining_bytes(idle_cache_bytes) != idle_cache_bytes - 14 ||
        history.remaining_bytes(13) || history.remaining_bytes(14) || history.remaining_bytes(15) != 1 ||
        history.restore_best(ids, read) != 8 || history.restore_best(edited, read) != 4 ||
        history.restore_best(tokens.first(4), read) != 2)
        return false;

    // Skipped and short capture cannot replace either committed checkpoint.
    PrefixCheckpoint failed;
    if (failed.capture(tokens.first(8), 8, 7, write) ||
        failed.capture(tokens.first(8), 8, 8, [](uint8_t*, size_t) { return 0; }))
        return false;
    history.publish(failed, true);
    if (history.restore_best(ids, read) != 8 || history.restore_best(edited, read) != 4)
        return false;

    // A failed restore must move on to the next exact match.
    if (history.restore_best(ids, [&](auto& checkpoint, int count) {
            if (count != 8) return read(checkpoint, count);
            checkpoint.clear();
            return false;
        }) != 4)
        return false;
    history.clear_private();
    return history.restore_best(ids, read) == 2 && history.remaining_bytes() == prefix_cache_bytes - 2 &&
           !history.foreground.count() && !history.previous.count() &&
           prefix_snapshot_has_room(513, 512, 1) && !prefix_snapshot_has_room(512, 512, 1) &&
           !prefix_snapshot_has_room(0, 0, 1) && !prefix_snapshot_has_room(513, 512, 0);
}

bool check_idle_prefix() {
    // Check free memory, system commit and the process guard at their exact limits.
    constexpr size_t unit = 1024u * 1024u;
    constexpr uint64_t reserve = 3ull << 30, bytes = 66ull * unit;
    constexpr uint64_t room = 256ull * unit + bytes, limit = (4ull << 30) - room;
    if (prefix_cache_bytes != 64 * unit || idle_cache_bytes != 256 * unit ||
        !admit_extended_prefix(reserve + room, reserve, room, limit, bytes) ||
        admit_extended_prefix(reserve + room - 1, reserve, room, limit, bytes) ||
        admit_extended_prefix(reserve - 1, reserve, room, limit, bytes) ||
        admit_extended_prefix(reserve + room, reserve, room - 1, limit, bytes) ||
        admit_extended_prefix(reserve + room, reserve, room, limit + 1, bytes) ||
        admit_extended_prefix(reserve + room, reserve, room, limit, 0)) return false;
    IdlePrefix idle;
    std::array<int32_t, 193> ids{};
    for (int i = 0; i < 193; ++i) ids[i] = i;
    const std::span<const int32_t> all(ids);
    idle.seed(all.first(32));
    for (int i = 32; i < 192; ++i) idle.append(i);
    idle.arm(16, 2048);
    if (!idle.pending() || !idle.begin(16)) return false;
    idle.advanced();
    if (idle.match(all, 31) != 32 || idle.match(all.first(32), 31) || idle.match(all, 32)) return false;
    ids[0] = 7;
    if (idle.match(all, 31)) return false;
    ids[0] = 0;
    while (idle.pending()) idle.advanced();
    if (idle.ready() != 144 || idle.match(all, 143) != 144) return false;
    idle.seed(all);
    idle.arm(16, 192);
    if (!idle.begin(144)) return false;
    while (idle.pending()) idle.advanced();
    if (idle.match(all, 175) != 176) return false;
    idle.clear();
    if (idle.match(all, 175) || idle.pending() || !idle.tokens().empty()) return false;
    idle.seed(all);
    idle.arm(32, 2048);
    return !idle.pending() && !idle.begin(3) && !idle.started();
}

int selftest() {
    const auto base = parse({"--serve"}).opts;
    const auto test = parse({"--serve", "--batch", "34", "--profile", "phases", "--threads", "3",
                             "--ctx", "2048"}).opts;
#ifndef ISTOS_VULKAN
    if (parse({"--serve", "--prefix-cache", "aligned"}).opts.prefix_mode != PrefixMode::Aligned ||
        parse({"--serve", "--prefix-cache", "aligned-branch"}).opts.prefix_mode != PrefixMode::AlignedBranch ||
        parse({"--serve"}, PrefixMode::Aligned).opts.prefix_mode != PrefixMode::Aligned ||
        parse({"--serve"}, PrefixMode::AlignedBranch).opts.prefix_mode != PrefixMode::AlignedBranch ||
        parse({"--serve", "--prefix-cache", "aligned"}, PrefixMode::AlignedBranch).opts.prefix_mode != PrefixMode::Aligned ||
        parse({"--serve", "--prefix-cache", "off"}, PrefixMode::AlignedBranch).opts.prefix_mode != PrefixMode::Off ||
        parse({"--chat"}, PrefixMode::AlignedBranch).opts.prefix_mode != PrefixMode::Off)
        return 1;
#else
    if (parse({"--serve"}, PrefixMode::AlignedBranch).opts.prefix_mode != PrefixMode::Off ||
        prefix_from_environment() != PrefixMode::Off ||
        ordinary_cpu_environment(L"ISTOS_CPU_GREEDY", L"avx2")) return 1;
#endif
#ifndef ISTOS_VULKAN
    if (!parse({"--serve"}, PrefixMode::Off, true).opts.avx2_greedy ||
        parse({"--serve", "--greedy", "scalar"}, PrefixMode::Off, true).opts.avx2_greedy ||
        parse({"--chat"}, PrefixMode::Off, true).opts.avx2_greedy)
        return 1;
#endif
    if (!check_greedy() || base.avx2_greedy ||
        !parse({"--serve", "--greedy", "avx2"}).opts.avx2_greedy ||
        !check_idle_prefix() || !check_prefix_cache() || !check_branch_checkpoints() || base.prefix_mode != PrefixMode::Off ||
        base.profile || base.batch != 16 || base.threads != 4 ||
        base.context_size != default_context_size || !test.profile ||
        test.batch != 34 || test.threads != 3 || test.context_size != 2048 || !check_desktop_protocol()) return 1;
    auto r = protocol::parse_command("GEN 3 temp=0 1 2 3");
    if (r.kind != protocol::CommandKind::Gen || !r.error.empty() || !supported(r.gen) ||
        r.gen.ids.size() != 3 || parse({"--smoke", "--threads", "2"}).opts.threads != 2) return 1;
    r.gen.temperature = 0.2f;
    if (supported(r.gen)) return 1;
    serve::LineQueue q;
    q.push_line("GEN 2 1");
    q.push_line("STOP");
    std::string line;
    if (!q.pop(line)) return 1;
    q.begin_request();
    if (!q.stop_flag().load()) return 1;
    std::puts("PASS  CPU features, greedy selection, protocol, cancellation and input checks");
    return 0;
}

bool answer(Engine& engine, const std::string& input, bool smoke) {
    protocol::GenRequest req;
    try { req.ids = engine.format(input); }
    catch (const std::length_error&) { std::puts("Shorter input required."); return false; }
    req.max_new = smoke ? 6 : 64;
    const auto invalid = protocol::validate_gen(req, engine.info().context, vocab_size, false);
    if (!invalid.empty()) { std::puts(invalid.c_str()); return false; }
    std::string response;
    std::atomic<bool> stop{false};
    const auto res = engine.generate(req, [&](const std::string& line) {
        if (line.starts_with("PP ")) {
            if (smoke) std::fputs(line.c_str(), stderr);
        } else if (line.starts_with("T ")) {
            int id = -1;
            if (std::from_chars(line.data()+2, line.data()+line.size(), id).ec != std::errc{} || id < 0 || id >= vocab_size)
                throw std::runtime_error("invalid token event");
            const auto text = engine.piece(id);
            response += text;
            if (!smoke) {
                for (unsigned char c : text) if (c >= 32 || c == '\n' || c == '\t') std::putchar(c);
                std::fflush(stdout);
            }
        }
    }, stop);
    if (!smoke) std::putchar('\n');
    if (res.kind != serve::GenOutcome::Kind::Done || res.done.finish == protocol::Finish::Nonfinite)
        throw std::runtime_error("generation failed or produced invalid scores");
    const auto& d = res.done;
    std::fprintf(stderr, "prompt=%lld  output=%lld  finish=%s  prompt_ms=%.1f  decode_ms=%.1f\n",
                 d.prompt_tokens, d.generated, protocol::finish_name(d.finish), d.prompt_ms, d.decode_ms);
    memory_report("Complete");
    return !smoke || (response == "OK" && d.finish == protocol::Finish::Stop);
}
int run(Settings s) {
    if (!has_cpu()) throw std::runtime_error("CPU needs AVX2, FMA, F16C, BMI2 and OS AVX support");
#ifdef ISTOS_VULKAN
    if (s.action == "--vulkan-probe") {
        try {
            const auto a = istos_vk::probe();
            // Local pipe only. The adapter key is never included in test reports.
            std::printf("{\"vendor\":%u,\"device\":%u,\"driver\":%u,\"api\":%u,"
                        "\"free_mib\":%llu,\"total_mib\":%llu,\"key\":\"%s\"}\n",
                        a.vendor, a.device, a.driver, a.api, a.free_mib, a.total_mib, a.key.c_str());
            return 0;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "Vulkan unavailable: %s\n", e.what());
            return 5;
        }
    }
#endif
    if (s.action == "--self-test") return selftest();
    if (s.action == "--phase-check") {
        if (!phase_check()) throw std::runtime_error("synthetic phase check failed");
        std::puts("PASS  synthetic CPU graph, profile counters and output parity");
        return 0;
    }
    if (s.action == "--memory-check") {
        memory_report("Before");
        memory_admission();
        std::puts("PASS  working-set check only, no model loaded");
        return 0;
    }
#ifdef ISTOS_VULKAN
    if (s.action != "--serve" || s.opts.profile || s.opts.context_size != 1024 ||
        s.opts.threads != 4 || s.opts.batch != 16)
        throw std::invalid_argument("Vulkan requires the managed IQ3 text preset");
    char depth[4]{};
    size_t depth_len{};
    if (getenv_s(&depth_len, depth, sizeof(depth), "ISTOS_VK_LAYERS") || depth_len < 2)
        throw std::invalid_argument("missing Vulkan layer count");
    for (int allowed : {1, 4, 8, 16, 32}) {
        if (std::to_string(allowed) == depth) s.opts.vk_layers = allowed;
    }
    if (!s.opts.vk_layers) throw std::invalid_argument("invalid Vulkan layer count");
    const auto device = istos_vk::probe();
    if (device.free_mib < 1024u + 512u * static_cast<unsigned>(s.opts.vk_layers) ||
        usage().available < 5120)
        throw std::runtime_error("insufficient Vulkan or host headroom");
    char expected[65]{};
    size_t length{};
    if (getenv_s(&length, expected, sizeof(expected), "ISTOS_VK_EXPECT") ||
        length != sizeof(expected) || device.key != expected)
        throw std::runtime_error("unverified Vulkan adapter");
    if (_putenv_s("GGML_VK_VISIBLE_DEVICES", std::to_string(device.ordinal).c_str()) ||
        _putenv_s("GGML_VK_ALLOW_SYSMEM_FALLBACK", ""))
        throw std::runtime_error("cannot isolate Vulkan device");
#endif
    verify_file(s.opts.model, main_size);
    verify_file(s.opts.table, table_size);
#ifdef ISTOS_VULKAN
    std::fprintf(stderr, "Istos Vulkan 03  Qwen4 IQ3_XXS  %d target blocks  FP16 KV  greedy\n", s.opts.vk_layers);
#else
    std::fprintf(stderr, "Istos CPU 04  Qwen4 IQ3_XXS  threads=%d  context=%d  FP16 KV  greedy  batch=%d  profile=%s\n",
                 s.opts.threads, s.opts.context_size, s.opts.batch, s.opts.profile ? "phases" : "off");
#endif
    if (s.opts.avx2_greedy) std::fputs("CPU greedy selector: avx2\n", stderr);
    memory_report("Before");
    protect(s.action == "--smoke");
    auto start = GetTickCount64();
    auto options = s.opts;
    options.idle_prepare = s.action == "--serve" && options.prefix_mode == PrefixMode::Aligned &&
                           options.batch == 16 && ordinary_cpu_environment(L"ISTOS_CPU_IDLE", L"1");
    auto engine = load(options);
    std::fprintf(stderr, "Loaded in %llu ms\n", GetTickCount64()-start);
    memory_report("Ready");
    if (s.action == "--serve") {
        // Keep the queue alive while the detached pipe reader can still reach it.
        static auto* q = new serve::LineQueue();
        if (options.idle_prepare) q->idle_step = [&] { return engine->idle_slice(); };
        serve::start_stdin_reader(*q);
        serve::LoopOptions opt;
        opt.max_context = engine->info().context;
        return serve::run_serve(*engine, opt, *q, [](const auto& line) { std::fputs(line.c_str(), stdout); });
    }
    if (s.action == "--smoke") {
        const bool ok = answer(*engine, "This is a display check. Reply with exactly the two uppercase letters OK.", true);
        std::puts(ok ? "PASS  exact OK and natural stop" : "FAIL  expected OK and a natural stop");
        return ok ? 0 : 3;
    }
    std::puts("One question at a time. Each reply starts fresh. Limit 64 tokens. Enter /quit to close.");
    std::string text;
    while (std::cout << "\nYou > " << std::flush && std::getline(std::cin, text) && text != "/quit") {
        if (text.empty()) continue;
        std::cout << "Qwen > " << std::flush;
        answer(*engine, text, false);
    }
    return 0;
}
} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    int rc = 1;
    try {
        rc = run(parse(std::vector<std::string>(argv+1, argv+argc),
                       prefix_from_environment(),
                       ordinary_cpu_environment(L"ISTOS_CPU_GREEDY", L"avx2")));
    }
    catch (const std::invalid_argument& e) { std::fprintf(stderr, "Usage error: %s\n", e.what()); rc = 2; }
    catch (const std::exception& e) { std::fprintf(stderr, "Istos CPU: %s\n", e.what()); }
    std::fflush(stderr);
    qe::journal::exit_now(rc);
}
