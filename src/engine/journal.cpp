// src/engine/journal.cpp - see journal.hpp.
#include "engine/journal.hpp"
#include "engine/hang_watch.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>

#include "util/json.hpp"

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <fcntl.h>
#include <io.h>
#include <windows.h>
#endif

namespace qe::journal {

std::string file_name(const std::string& stamp, unsigned pid, const std::string& binary, int part) {
    std::string b;
    for (char c : binary) b += (std::isalnum((unsigned char) c) || c == '-' || c == '_') ? c : '_';
    char p[24] = "";
    if (part > 0) std::snprintf(p, sizeof p, "-%03d", part);
    return "istos-" + stamp + "-" + std::to_string(pid) + "-" + b + p + ".jsonl";
}

std::vector<std::string> to_prune(std::vector<FileInfo> files, uint64_t cap_bytes, const std::string& keep) {
    uint64_t total = 0;
    for (const auto& f : files) total += f.bytes;
    std::sort(files.begin(), files.end(), [](const FileInfo& a, const FileInfo& b) {
        return a.mtime != b.mtime ? a.mtime < b.mtime : a.name < b.name;
    });
    std::vector<std::string> out;
    for (const auto& f : files) {
        if (total <= cap_bytes) break;
        if (f.name == keep) continue;
        out.push_back(f.name);
        total -= f.bytes;
    }
    return out;
}

namespace {

constexpr size_t kQueueMax = 16384;

struct State {
    std::atomic<bool> on{false};
    std::atomic<int> level{(int) Level::Info};
    std::mutex m;
    std::condition_variable cv;
    std::deque<std::string> q;
    std::atomic<uint64_t> dropped{0};
    std::atomic<uint64_t> pending{0};   // queued, not yet written
    std::string dir, binary, model, stamp;
    unsigned pid = 0;
    int part = 0;
    uint64_t file_bytes = 0, file_cap = 64ull << 20, total_cap = 3ull << 30;
    std::string cur;     // the open file's name
#if defined(_WIN32)
    HANDLE file = INVALID_HANDLE_VALUE;
    std::mutex fm;       // the file handle (writer thread, flush, crash handler)
    HANDLE err_orig = INVALID_HANDLE_VALUE;   // the real stderr, behind the copying pipe
    HANDLE err_read = INVALID_HANDLE_VALUE;
    std::atomic<bool> err_busy{false};
#endif
};

State& S() {
    static State* s = new State;   // never destroyed: threads may still log during static destruction
    return *s;
}

double env_d(const char* k, double d) {
    const char* v = std::getenv(k);
    return v && *v ? std::atof(v) : d;
}

std::string now_iso() {
#if defined(_WIN32)
    SYSTEMTIME t;
    GetLocalTime(&t);
    char b[40];
    std::snprintf(b, sizeof b, "%04u-%02u-%02uT%02u:%02u:%02u.%03u", t.wYear, t.wMonth, t.wDay, t.wHour, t.wMinute, t.wSecond,
                  t.wMilliseconds);
    return b;
#else
    return "";
#endif
}

#if defined(_WIN32)
std::wstring wide(const std::string& s) {
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int) s.size(), nullptr, 0);
    std::wstring w((size_t) n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int) s.size(), w.data(), n);
    return w;
}
std::string narrow(const std::wstring& w) {
    const int n = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), (int) w.size(), nullptr, 0, nullptr, nullptr);
    std::string s((size_t) n, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.c_str(), (int) w.size(), s.data(), n, nullptr, nullptr);
    return s;
}

std::string default_dir() {
    wchar_t buf[MAX_PATH * 2];
    const DWORD n = GetModuleFileNameW(nullptr, buf, (DWORD) (sizeof(buf) / sizeof(buf[0])));
    if (n == 0) return "";
    std::wstring p(buf, n);
    const size_t s = p.find_last_of(L"\\/");
    if (s == std::wstring::npos) return "";
    return narrow(p.substr(0, s) + L"\\..\\logs");
}

void prune(State& st) {
    std::vector<FileInfo> files;
    WIN32_FIND_DATAW fd;
    HANDLE h = FindFirstFileW(wide(st.dir + "\\istos-*.jsonl").c_str(), &fd);
    if (h == INVALID_HANDLE_VALUE) return;
    do {
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) continue;
        const uint64_t bytes = ((uint64_t) fd.nFileSizeHigh << 32) | fd.nFileSizeLow;
        const int64_t mt = (int64_t) (((uint64_t) fd.ftLastWriteTime.dwHighDateTime << 32) | fd.ftLastWriteTime.dwLowDateTime);
        files.push_back({narrow(fd.cFileName), bytes, mt});
    } while (FindNextFileW(h, &fd));
    FindClose(h);
    for (const auto& name : to_prune(files, st.total_cap, st.cur)) DeleteFileW(wide(st.dir + "\\" + name).c_str());
}

bool open_file(State& st) {
    st.cur = file_name(st.stamp, st.pid, st.binary, st.part);
    HANDLE h = CreateFileW(wide(st.dir + "\\" + st.cur).c_str(), FILE_APPEND_DATA, FILE_SHARE_READ,
                           nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    st.file = h;
    st.file_bytes = 0;
    prune(st);
    return true;
}

void write_line(State& st, const std::string& line) {
    std::lock_guard<std::mutex> lk(st.fm);
    if (st.file == INVALID_HANDLE_VALUE) return;
    if (st.file_bytes + line.size() > st.file_cap && st.file_bytes > 0) {
        CloseHandle(st.file);
        st.file = INVALID_HANDLE_VALUE;
        ++st.part;
        if (!open_file(st)) return;
    }
    DWORD w = 0;
    WriteFile(st.file, line.data(), (DWORD) line.size(), &w, nullptr);
    st.file_bytes += w;
}

void writer() {
    State& st = S();
    std::deque<std::string> batch;
    for (;;) {
        {
            std::unique_lock<std::mutex> lk(st.m);
            st.cv.wait_for(lk, std::chrono::seconds(1), [&] { return !st.q.empty(); });
            batch.swap(st.q);
        }
        for (const auto& l : batch) write_line(st, l);
        st.pending -= batch.size();
        batch.clear();
    }
}

// The stderr copy: everything the engine prints to stderr goes through a pipe; this thread passes it on to the real
// stderr at once and records each complete line.
void stderr_pump() {
    State& st = S();
    std::string acc;
    char buf[8192];
    for (;;) {
        DWORD n = 0;
        if (!ReadFile(st.err_read, buf, sizeof buf, &n, nullptr) || n == 0) return;
        hang::note_aux_read();
        st.err_busy = true;
        DWORD w = 0;
        WriteFile(st.err_orig, buf, n, &w, nullptr);
        acc.append(buf, n);
        size_t at;
        while ((at = acc.find('\n')) != std::string::npos) {
            std::string line = acc.substr(0, at);
            if (!line.empty() && line.back() == '\r') line.pop_back();
            acc.erase(0, at + 1);
            if (!line.empty()) Event("stderr", Level::Info).s("line", line).emit();
        }
        if (acc.size() > 16384) { Event("stderr", Level::Info).s("line", acc).emit(); acc.clear(); }
        st.err_busy = false;
    }
}

bool start_stderr_copy(State& st) {
    HANDLE r = nullptr, w = nullptr;
    SECURITY_ATTRIBUTES sa{sizeof(sa), nullptr, FALSE};
    if (!CreatePipe(&r, &w, &sa, 1 << 16)) return false;
    const int orig = _dup(2);
    if (orig < 0) { CloseHandle(r); CloseHandle(w); return false; }
    st.err_orig = (HANDLE) _get_osfhandle(orig);
    const int wfd = _open_osfhandle((intptr_t) w, _O_BINARY | _O_WRONLY);
    if (wfd < 0 || _dup2(wfd, 2) != 0) { CloseHandle(r); return false; }
    _close(wfd);
    SetStdHandle(STD_ERROR_HANDLE, (HANDLE) _get_osfhandle(2));
    st.err_read = r;
    std::thread(stderr_pump).detach();
    return true;
}

LONG WINAPI on_crash(EXCEPTION_POINTERS* ep) {
    State& st = S();
    const DWORD code = ep && ep->ExceptionRecord ? ep->ExceptionRecord->ExceptionCode : 0;
    void* addr = ep && ep->ExceptionRecord ? ep->ExceptionRecord->ExceptionAddress : nullptr;
    HMODULE mod = nullptr;
    wchar_t path[MAX_PATH] = L"";
    if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           (LPCWSTR) addr, &mod))
        GetModuleFileNameW(mod, path, MAX_PATH);
    std::wstring p(path);
    const size_t s = p.find_last_of(L"\\/");
    char line[512];
    std::snprintf(line, sizeof line,
                  "{\"t\":\"%s\",\"lv\":\"error\",\"ev\":\"crash\",\"pid\":%u,\"code\":\"0x%08lX\",\"module\":\"%s\",\"offset\":\"0x%llX\"}\n",
                  now_iso().c_str(), st.pid, (unsigned long) code, json::escape(narrow(s == std::wstring::npos ? p : p.substr(s + 1))).c_str(),
                  (unsigned long long) ((uintptr_t) addr - (uintptr_t) mod));
    if (st.fm.try_lock()) {   // a crash inside the writer would deadlock on lock()
        DWORD w = 0;
        if (st.file != INVALID_HANDLE_VALUE) { WriteFile(st.file, line, (DWORD) std::strlen(line), &w, nullptr); FlushFileBuffers(st.file); }
        st.fm.unlock();
    }
    return EXCEPTION_CONTINUE_SEARCH;
}
#endif

}  // namespace

void init(const std::string& binary, const std::string& model) {
    State& st = S();
    static std::once_flag once;
    std::call_once(once, [&] {
#if defined(_WIN32)
        if (const char* v = std::getenv("QE_LOG"); !v || std::strcmp(v, "1") != 0) return;
        const char* lv = std::getenv("QE_LOG_LEVEL");
        if (lv && *lv) {
            const std::string l = lv;
            st.level = l == "error" ? 0 : l == "warn" ? 1 : l == "debug" ? 3 : 2;
        }
        st.total_cap = (uint64_t) (std::max(0.05, env_d("QE_LOG_MAX_GIB", 3.0)) * (double) (1ull << 30));
        st.file_cap = (uint64_t) (std::clamp(env_d("QE_LOG_FILE_MIB", 64.0), 1.0, 4096.0) * (double) (1ull << 20));
        if (st.file_cap > st.total_cap) st.file_cap = st.total_cap;
        const char* d = std::getenv("QE_LOG_DIR");
        st.dir = d && *d ? d : default_dir();
        if (st.dir.empty()) return;
        CreateDirectoryW(wide(st.dir).c_str(), nullptr);
        SYSTEMTIME t;
        GetLocalTime(&t);
        char stamp[32];
        std::snprintf(stamp, sizeof stamp, "%04u%02u%02u-%02u%02u%02u", t.wYear, t.wMonth, t.wDay, t.wHour, t.wMinute, t.wSecond);
        st.stamp = stamp;
        st.pid = GetCurrentProcessId();
        st.binary = binary;
        st.model = model;
        if (!open_file(st)) {
            std::fprintf(stderr, "istos: journal: cannot open a file in %s; logging off\n", st.dir.c_str());
            return;
        }
        st.on = true;
        std::thread(writer).detach();
        SetUnhandledExceptionFilter(on_crash);
        std::atexit([] { flush(); });
        const char* cp = std::getenv("QE_LOG_STDERR");
        const bool copy = cp && std::strcmp(cp, "1") == 0;
        if (copy && !start_stderr_copy(st)) std::fprintf(stderr, "istos: journal: stderr copy unavailable\n");
        Event("start").s("binary", binary).s("model", model).s("dir", st.dir).f("max_gib", (double) st.total_cap / (1ull << 30), 2)
            .b("stderr_copy", copy).emit();
#else
        (void) binary; (void) model;
#endif
    });
}

void exit_now(int rc) {
    Event("exit").i("code", rc).emit();
    flush();
#if defined(_WIN32)
    TerminateProcess(GetCurrentProcess(), (UINT) rc);
#endif
    std::_Exit(rc);
}

bool on() { return S().on.load(); }
bool enabled(Level lv) { return S().on.load() && (int) lv <= S().level.load(); }
std::string dir() { return S().on ? S().dir : std::string(); }

void flush() {
#if defined(_WIN32)
    State& st = S();
    if (!st.on) return;
    // the stderr pipe first (its lines become events), then the queue, then the file
    // No PeekNamedPipe here: the pump thread sits in a synchronous ReadFile on the same pipe handle, and Windows
    // serializes synchronous I/O on one file object, so a peek waits until more stderr arrives (it hung the exit
    // until the client killed the process). Give the pump a moment to pick up the last lines, bounded at about 1 s.
    if (st.err_read != INVALID_HANDLE_VALUE) {
        Sleep(20);
        for (int i = 0; i < 50 && st.err_busy; ++i) Sleep(20);
    }
    // The writer owns the FIFO. Its pending count includes batches already removed from the queue.
    st.cv.notify_one();
    for (int i = 0; i < 200 && st.pending.load() != 0; ++i) Sleep(5);
    if (st.pending.load() != 0) return;
    std::lock_guard<std::mutex> lk(st.fm);
    if (st.file != INVALID_HANDLE_VALUE) FlushFileBuffers(st.file);
#endif
}

Event::Event(std::string_view name, Level lv) : lv_(lv), live_(enabled(lv)) {
    if (!live_) return;
    static const char* names[] = {"error", "warn", "info", "debug"};
    body_.reserve(160);
    body_ += "{\"t\":\"" + now_iso() + "\",\"lv\":\"" + names[(int) lv] + "\",\"ev\":\"" + json::escape(name) + "\",\"pid\":" +
             std::to_string(S().pid);
}
Event& Event::i(std::string_view k, int64_t v) {
    if (live_) body_ += ",\"" + std::string(k) + "\":" + std::to_string(v);
    return *this;
}
Event& Event::u(std::string_view k, uint64_t v) {
    if (live_) body_ += ",\"" + std::string(k) + "\":" + std::to_string(v);
    return *this;
}
Event& Event::f(std::string_view k, double v, int decimals) {
    if (!live_) return *this;
    char b[64];
    if (v != v || v > 1e300 || v < -1e300) std::snprintf(b, sizeof b, "null");
    else std::snprintf(b, sizeof b, "%.*f", decimals, v);
    body_ += ",\"" + std::string(k) + "\":" + b;
    return *this;
}
Event& Event::b(std::string_view k, bool v) {
    if (live_) body_ += ",\"" + std::string(k) + "\":" + (v ? "true" : "false");
    return *this;
}
Event& Event::s(std::string_view k, std::string_view v) {
    if (live_) body_ += ",\"" + std::string(k) + "\":\"" + json::escape(v) + "\"";
    return *this;
}
Event& Event::raw(std::string_view k, std::string_view j) {
    if (live_ && !j.empty()) body_ += ",\"" + std::string(k) + "\":" + std::string(j);
    return *this;
}
void Event::emit() {
    if (!live_) return;
    State& st = S();
    const uint64_t d = st.dropped.exchange(0);
    if (d) body_ += ",\"dropped_before\":" + std::to_string(d);
    body_ += "}\n";
    {
        std::lock_guard<std::mutex> lk(st.m);
        if (st.q.size() >= kQueueMax) { st.dropped += d + 1; live_ = false; return; }
        st.q.push_back(std::move(body_));
        ++st.pending;
    }
    if (lv_ <= Level::Warn) st.cv.notify_one();
    live_ = false;
}

}  // namespace qe::journal
