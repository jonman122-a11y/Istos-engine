// src/engine/telemetry.cpp - see telemetry.hpp.
#include "engine/telemetry.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>

#include "engine/journal.hpp"
#include "util/json.hpp"

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#endif

namespace qe::telemetry {

double decode_rate(const protocol::DoneFields& d) {
    // the first token comes out of the prompt pass; the rest are decode steps
    return d.decode_ms > 0 && d.generated > 1 ? (double) (d.generated - 1) * 1000.0 / d.decode_ms : 0.0;
}

namespace {

using clk = std::chrono::steady_clock;
constexpr uint32_t kMagic = 0x53545349, kVersion = 1;
constexpr size_t kBytes = 65536, kHead = 20;

struct Finished { double end_unix; int64_t prompt_tokens, reused, generated; double ttft_ms, tok_s; std::string finish, kind; };

struct T {
    std::mutex m;
    bool started = false;
    std::string binary, model, engine, kv;
    int64_t context = 0;
    std::string state = "loading";
    clk::time_point state_at = clk::now();
    // the current request
    bool in_req = false;
    std::string kind;
    int64_t prompt_tokens = 0, max_new = 0, generated = 0;
    clk::time_point req_at, first_at, last_pub;
    bool have_first = false;
    // totals
    int64_t n_req = 0, n_gen = 0, n_prompt = 0, n_refused = 0, n_errors = 0;
    std::deque<Finished> recent;
    std::function<std::string()> extra;
    std::string extra_json;
#if defined(_WIN32)
    HANDLE map = nullptr;
    unsigned char* view = nullptr;
#endif
};

T& G() {
    static T* t = new T;
    return *t;
}

double unix_now() {
    return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
}

void set_state(T& t, const char* s) {
    if (t.state != s) { t.state = s; t.state_at = clk::now(); }
}

std::string status_json(T& t) {
    using std::to_string;
    const auto now = clk::now();
    auto q = [](const std::string& s) { return "\"" + json::escape(s) + "\""; };
    char b[96];
    std::string j = "{\"v\":1,\"binary\":" + q(t.binary) + ",\"model\":" + q(t.model) + ",\"engine\":" + q(t.engine) +
                    ",\"context\":" + to_string(t.context) + ",\"kv\":" + q(t.kv) + ",\"state\":" + q(t.state);
    std::snprintf(b, sizeof b, ",\"state_s\":%.1f", std::chrono::duration<double>(now - t.state_at).count());
    j += b;
    if (t.in_req) {
        double rate = 0, ttft = -1;
        if (t.have_first) {
            ttft = std::chrono::duration<double, std::milli>(t.first_at - t.req_at).count();
            const double s = std::chrono::duration<double>(now - t.first_at).count();
            if (t.generated > 1 && s > 0) rate = (double) (t.generated - 1) / s;
        }
        j += ",\"req\":{\"kind\":" + q(t.kind) + ",\"prompt_tokens\":" + to_string(t.prompt_tokens) + ",\"max_new\":" +
             to_string(t.max_new) + ",\"generated\":" + to_string(t.generated);
        if (rate > 0) { std::snprintf(b, sizeof b, ",\"tok_s\":%.3f", rate); j += b; }
        if (ttft >= 0) { std::snprintf(b, sizeof b, ",\"ttft_ms\":%.1f", ttft); j += b; }
        j += "}";
    }
    j += ",\"totals\":{\"requests\":" + to_string(t.n_req) + ",\"generated\":" + to_string(t.n_gen) + ",\"prompt_tokens\":" +
         to_string(t.n_prompt) + ",\"refused\":" + to_string(t.n_refused) + ",\"errors\":" + to_string(t.n_errors) + "}";
    j += ",\"recent\":[";
    for (size_t i = 0; i < t.recent.size(); ++i) {
        const Finished& f = t.recent[i];
        std::snprintf(b, sizeof b, "{\"end\":%.3f,\"ttft_ms\":%.1f,\"tok_s\":%.3f", f.end_unix, f.ttft_ms, f.tok_s);
        j += (i ? "," : "") + std::string(b) + ",\"prompt_tokens\":" + to_string(f.prompt_tokens) + ",\"reused\":" +
             to_string(f.reused) + ",\"generated\":" + to_string(f.generated) + ",\"finish\":" + q(f.finish) + ",\"kind\":" + q(f.kind) + "}";
    }
    j += "]";
    if (!t.extra_json.empty()) j += ",\"cache\":" + t.extra_json;
    j += ",\"journal\":" + q(journal::dir()) + "}";
    return j;
}

void publish(T& t) {
#if defined(_WIN32)
    if (!t.view) return;
    std::string j = status_json(t);
    if (j.size() > kBytes - kHead) j = "{\"v\":1,\"error\":\"status too large\"}";
    volatile uint64_t* seq = reinterpret_cast<volatile uint64_t*>(t.view + 8);
    const uint64_t s = *seq;
    *seq = s + 1;   // odd: being written
    std::atomic_thread_fence(std::memory_order_release);
    std::memcpy(t.view + kHead, j.data(), j.size());
    const uint32_t len = (uint32_t) j.size();
    std::memcpy(t.view + 16, &len, 4);
    std::atomic_thread_fence(std::memory_order_release);
    *seq = s + 2;
#else
    (void) t;
#endif
}

void refresh_extra(T& t) {
    if (!t.extra) return;
    try { t.extra_json = t.extra(); } catch (...) { t.extra_json.clear(); }
}

void sys_loop() {
    int tick = 0;
    for (;;) {
        std::this_thread::sleep_for(std::chrono::seconds(1));
        T& t = G();
        std::lock_guard<std::mutex> lk(t.m);
        publish(t);
        if (++tick % 10 != 0 || !journal::enabled(journal::Level::Info)) continue;
#if defined(_WIN32)
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof ms;
        GlobalMemoryStatusEx(&ms);
        PROCESS_MEMORY_COUNTERS_EX pm{};
        pm.cb = sizeof pm;
        GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS*) &pm, sizeof pm);
        journal::Event("sys").f("ram_avail_gib", (double) ms.ullAvailPhys / (1ull << 30), 2)
            .f("ws_gib", (double) pm.WorkingSetSize / (1ull << 30), 2).f("private_gib", (double) pm.PrivateUsage / (1ull << 30), 2)
            .u("page_faults", pm.PageFaultCount).s("state", t.state).raw("cache", t.extra_json).emit();
#endif
    }
}

std::string exe_name() {
#if defined(_WIN32)
    char buf[MAX_PATH];
    const DWORD n = GetModuleFileNameA(nullptr, buf, MAX_PATH);
    std::string p(buf, n);
    const size_t s = p.find_last_of("\\/");
    return s == std::string::npos ? p : p.substr(s + 1);
#else
    return "istos";
#endif
}

}  // namespace

void start(const std::string& model) {
    T& t = G();
    {
        std::lock_guard<std::mutex> lk(t.m);
        if (t.started) return;
        t.started = true;
        t.binary = exe_name();
        t.model = model;
    }
    journal::init(t.binary, model);
#if defined(_WIN32)
    char name[64];
    std::snprintf(name, sizeof name, "Local\\IstosStatus-%lu", (unsigned long) GetCurrentProcessId());
    t.map = CreateFileMappingA(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0, (DWORD) kBytes, name);
    if (t.map) t.view = (unsigned char*) MapViewOfFile(t.map, FILE_MAP_WRITE, 0, 0, kBytes);
    if (t.view) {
        std::memset(t.view, 0, kHead);
        std::memcpy(t.view, &kMagic, 4);
        std::memcpy(t.view + 4, &kVersion, 4);
    }
#endif
    {
        std::lock_guard<std::mutex> lk(t.m);
        publish(t);
    }
    std::thread(sys_loop).detach();
}

void ready(const protocol::InfoFields& info) {
    T& t = G();
    std::lock_guard<std::mutex> lk(t.m);
    if (!t.started) return;
    t.context = info.context;
    t.kv = info.kv;
    t.engine = info.engine;
    set_state(t, "idle");
    refresh_extra(t);
    publish(t);
    journal::Event("ready").i("context", info.context).s("kv", info.kv).s("engine", info.engine).s("mode", info.mode)
        .i("expert_slots", info.expert_slots).i("expert_cache_mib", info.expert_cache_mib).i("arena_mib", info.arena_mib).emit();
}

void set_extra(std::function<std::string()> f) {
    T& t = G();
    std::lock_guard<std::mutex> lk(t.m);
    t.extra = std::move(f);
}

void request_begin(const char* kind, int64_t prompt_tokens, int64_t max_new) {
    T& t = G();
    std::lock_guard<std::mutex> lk(t.m);
    if (!t.started) return;
    t.in_req = true;
    t.kind = kind;
    t.prompt_tokens = prompt_tokens;
    t.max_new = max_new;
    t.generated = 0;
    t.have_first = false;
    t.req_at = t.last_pub = clk::now();
    set_state(t, std::strcmp(kind, "score") == 0 ? "score" : "prompt");
    publish(t);
    journal::Event("request_begin", journal::Level::Debug).s("kind", kind).i("prompt_tokens", prompt_tokens).i("max_new", max_new).emit();
}

void token() {
    T& t = G();
    if (!t.started) return;
    std::lock_guard<std::mutex> lk(t.m);
    if (!t.in_req) return;
    const auto now = clk::now();
    if (!t.have_first) { t.have_first = true; t.first_at = now; set_state(t, "decode"); }
    ++t.generated;
    if (now - t.last_pub >= std::chrono::milliseconds(250)) {
        t.last_pub = now;
        if (t.generated % 8 == 0) refresh_extra(t);
        publish(t);
    }
}

void request_done(const protocol::DoneFields& d, double total_ms) {
    T& t = G();
    std::lock_guard<std::mutex> lk(t.m);
    if (!t.started) return;
    const double ttft = t.have_first ? std::chrono::duration<double, std::milli>(t.first_at - t.req_at).count() : -1.0;
    const double rate = decode_rate(d);
    ++t.n_req;
    t.n_gen += d.generated;
    t.n_prompt += d.prompt_tokens;
    t.recent.push_back({unix_now(), d.prompt_tokens, d.reused, d.generated, ttft, rate, protocol::finish_name(d.finish), t.kind});
    while (t.recent.size() > 20) t.recent.pop_front();
    t.in_req = false;
    set_state(t, "idle");
    refresh_extra(t);
    publish(t);
    journal::Event("request_done").s("kind", t.kind).i("prompt_tokens", d.prompt_tokens).i("reused", d.reused)
        .i("max_new", t.max_new).i("generated", d.generated).f("prompt_ms", d.prompt_ms, 1).f("decode_ms", d.decode_ms, 1)
        .f("ttft_ms", ttft, 1).f("tok_s", rate, 3).f("total_ms", total_ms, 1).s("finish", protocol::finish_name(d.finish))
        .i("drafts_accepted", d.drafts_accepted).i("drafts_offered", d.drafts_offered).raw("cache", t.extra_json).emit();
}

void request_failed(bool fatal, const std::string& /*error*/) {
    T& t = G();
    std::lock_guard<std::mutex> lk(t.m);
    if (!t.started) return;
    if (fatal) ++t.n_errors; else ++t.n_refused;
    t.in_req = false;
    set_state(t, fatal ? "failed" : "idle");
    publish(t);
    journal::Event(fatal ? "fatal" : "refused", fatal ? journal::Level::Error : journal::Level::Warn)
        .s("kind", t.kind).i("prompt_tokens", t.prompt_tokens).emit();
    if (fatal) journal::flush();
}

}  // namespace qe::telemetry
