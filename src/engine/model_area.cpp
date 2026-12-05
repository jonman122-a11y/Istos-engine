// src/engine/model_area.cpp - see model_area.hpp.
#include "engine/model_area.hpp"

#include <cstdio>
#include <string>

#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/geometry.hpp"

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

namespace qe::area {
namespace {

struct Entry {
    Area area;
    const strata::core::ModelGeometry* geometry;
};

const Entry kAreas[] = {
    {{"Flash-Next", "istos.exe"}, &strata::core::kFlashNextGeometry},
    {{"Qwen4-35B-A3B", "istos-qwen4.exe"}, &strata::core::kQwen4_35BGeometry},
};

#if defined(QE_MODEL_QWEN4_35B)
constexpr int kCompiled = 1;
#else
constexpr int kCompiled = 0;
#endif

// The pinned keys (geometry_unsupported) plus the MoE shape, which the area's kernels also fix.
std::string mismatch(const strata::core::ModelGeometry& g, const strata::core::ModelGeometry& c) {
    std::string e = strata::geometry_unsupported(g, c);
    if (!e.empty()) return e;
    if (g.n_expert != c.n_expert) return "qwen4exp.expert_count = " + std::to_string(g.n_expert);
    if (g.n_expert_used != c.n_expert_used) return "qwen4exp.expert_used_count = " + std::to_string(g.n_expert_used);
    return {};
}

#if defined(_WIN32)
std::wstring sibling(const char* exe) {
    wchar_t buf[MAX_PATH * 4];
    const DWORD n = GetModuleFileNameW(nullptr, buf, (DWORD) (sizeof buf / sizeof buf[0]));
    std::wstring self(buf, n);
    const size_t slash = self.find_last_of(L"\\/");
    std::wstring dir = slash == std::wstring::npos ? L"" : self.substr(0, slash + 1);
    std::wstring name;
    for (const char* c = exe; *c; ++c) name += (wchar_t) *c;
    return dir + name;
}

// The running command line without its first (program) argument, as Windows parses it.
std::wstring arguments_after_program() {
    const wchar_t* c = GetCommandLineW();
    bool quoted = false;
    for (; *c; ++c) {
        if (*c == L'"') quoted = !quoted;
        else if (!quoted && (*c == L' ' || *c == L'\t')) break;
    }
    return std::wstring(c);
}

int run_sibling(const Entry& e) {
    const std::wstring exe = sibling(e.area.exe);
    if (GetFileAttributesW(exe.c_str()) == INVALID_FILE_ATTRIBUTES) {
        std::fprintf(stderr, "istos: the model is %s; its area binary %s is not installed beside this one\n",
                     e.area.name, e.area.exe);
        return 1;
    }
    std::wstring cmd = L"\"" + exe + L"\"" + arguments_after_program();
    // The child dies with this process (the front end stops the binary it started, not its children).
    HANDLE job = CreateJobObjectW(nullptr, nullptr);
    if (job) {
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION lim{};
        lim.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        SetInformationJobObject(job, JobObjectExtendedLimitInformation, &lim, sizeof lim);
    }
    STARTUPINFOW si{};
    si.cb = sizeof si;
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
    si.hStdOutput = GetStdHandle(STD_OUTPUT_HANDLE);
    si.hStdError = GetStdHandle(STD_ERROR_HANDLE);
    PROCESS_INFORMATION pi{};
    if (!CreateProcessW(exe.c_str(), cmd.data(), nullptr, nullptr, TRUE, CREATE_SUSPENDED | GetPriorityClass(GetCurrentProcess()),
                        nullptr, nullptr, &si, &pi)) {
        std::fprintf(stderr, "istos: could not start %s (error %lu)\n", e.area.exe, GetLastError());
        if (job) CloseHandle(job);
        return 1;
    }
    if (job) AssignProcessToJobObject(job, pi.hProcess);
    std::fprintf(stderr, "istos: the model is %s; handing over to %s (pid %lu)\n", e.area.name, e.area.exe,
                 pi.dwProcessId);
    std::fflush(stderr);
    ResumeThread(pi.hThread);
    CloseHandle(pi.hThread);
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD code = 1;
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hProcess);
    if (job) CloseHandle(job);
    return (int) code;
}
#endif

}  // namespace

const Area& compiled() { return kAreas[kCompiled].area; }

int hand_over_if_needed(const std::string& native_gguf) {
    if (native_gguf.empty()) return -1;
    strata::core::ModelGeometry g;
    try {
        const auto shards = strata::gguf_split_paths(native_gguf);
        strata::GgufFile f(shards.front());
        if (!strata::read_geometry(f, g).empty()) return -1;   // the normal load names the problem
    } catch (const std::exception&) {
        return -1;
    }
    const std::string here = mismatch(g, *kAreas[kCompiled].geometry);
    if (here.empty()) return -1;
    for (int i = 0; i < (int) (sizeof kAreas / sizeof kAreas[0]); ++i) {
        if (i == kCompiled || !mismatch(g, *kAreas[i].geometry).empty()) continue;
#if defined(_WIN32)
        return run_sibling(kAreas[i]);
#else
        std::fprintf(stderr, "istos: the model is %s; run %s\n", kAreas[i].area.name, kAreas[i].area.exe);
        return 1;
#endif
    }
    std::fprintf(stderr, "istos: no model area runs this file (%s; this binary is the %s area)\n", here.c_str(),
                 compiled().name);
    return 1;
}

}  // namespace qe::area
