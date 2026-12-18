#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#include <intrin.h>
#include "cpu_backend.hpp"
#include "working_set.hpp"
#include "engine/journal.hpp"
#include "engine/telemetry.hpp"
#include "engine/ws_trim.hpp"
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>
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
void protect(bool smoke) {
    memory_admission();
    if (_putenv_s("QE_WS_TRIM_BELOW_GIB", "3") || _putenv_s("QE_WS_TRIM_MODE", "") ||
        _putenv_s("QE_WS_TRIM_SEC", "0") || _putenv_s("QE_SERVE_INPUT", ""))
        throw std::runtime_error("unable to set memory safeguards");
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
Settings parse(const std::vector<std::string>& args) {
    Settings s;
    if (args.empty()) throw std::invalid_argument("choose --smoke, --chat, --serve, --self-test --phase-check or --memory-check");
    s.action = args.front();
    if ((s.action == "--self-test" || s.action == "--phase-check" || s.action == "--memory-check") && args.size() == 1) return s;
    if (s.action != "--chat" && s.action != "--serve" && s.action != "--smoke")
        throw std::invalid_argument("unrecognized CPU mode");
    bool threads = false, main = false, table = false, batch = false, context = false;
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
int selftest() {
    const auto base = parse({"--serve"}).opts;
    const auto test = parse({"--serve", "--batch", "34", "--profile", "phases", "--threads", "3",
                             "--ctx", "2048"}).opts;
    if (base.profile || base.batch != 16 || base.threads != 4 ||
        base.context_size != default_context_size || !test.profile ||
        test.batch != 34 || test.threads != 3 || test.context_size != 2048 || !check_desktop_protocol()) return 1;
    const float values[]{-2, 4, 4, 1};
    const float bad[]{0, std::numeric_limits<float>::quiet_NaN()};
    auto r = protocol::parse_command("GEN 3 temp=0 1 2 3");
    if (r.kind != protocol::CommandKind::Gen || !r.error.empty() || !supported(r.gen) ||
        r.gen.ids.size() != 3 || greedy(values, 4) != 1 || greedy(bad, 2) != -1 ||
        greedy(nullptr, 1) != -1 || parse({"--smoke", "--threads", "2"}).opts.threads != 2) return 1;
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
int run(const Settings& s) {
    if (!has_cpu()) throw std::runtime_error("CPU needs AVX2, FMA, F16C, BMI2 and OS AVX support");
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
    verify_file(s.opts.model, main_size);
    verify_file(s.opts.table, table_size);
    std::fprintf(stderr, "Istos CPU  Qwen4 IQ3_XXS  threads=%d  context=%d  FP16 KV  greedy  batch=%d  profile=%s\n",
                 s.opts.threads, s.opts.context_size, s.opts.batch, s.opts.profile ? "phases" : "off");
    memory_report("Before");
    protect(s.action == "--smoke");
    auto start = GetTickCount64();
    auto engine = load(s.opts);
    std::fprintf(stderr, "Loaded in %llu ms\n", GetTickCount64()-start);
    memory_report("Ready");
    if (s.action == "--serve") {
        // Keep the queue alive while the detached pipe reader can still reach it.
        static auto* q = new serve::LineQueue();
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
    try { rc = run(parse(std::vector<std::string>(argv+1, argv+argc))); }
    catch (const std::invalid_argument& e) { std::fprintf(stderr, "Usage error: %s\n", e.what()); rc = 2; }
    catch (const std::exception& e) { std::fprintf(stderr, "Istos CPU: %s\n", e.what()); }
    std::fflush(stderr);
    qe::journal::exit_now(rc);
}
