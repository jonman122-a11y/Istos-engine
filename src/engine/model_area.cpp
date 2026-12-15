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

const Entry kAreas[] = {   // indexed by kFlashNextArea, kQwen4Area
    {{"Flash-Next", "istos.exe"}, &strata::core::kFlashNextGeometry},
    {{"Qwen4-35B-A3B", "istos-qwen4.exe"}, &strata::core::kQwen4_35BGeometry},
};
constexpr int kAreaCount = (int) (sizeof kAreas / sizeof kAreas[0]);
static_assert(kFlashNextArea == 0 && kQwen4Area == 1 && kAreaCount == 2, "kAreas order");

// DeepSeek-V4.1-Flash is not a geometry variant of the Qwen areas: its own binary, chosen by architecture
const Area kDeepSeekArea{"DeepSeek-V4.1-Flash", "istos-deepseek.exe"};

#if defined(QE_MODEL_QWEN4_35B)
constexpr int kCompiled = kQwen4Area;
#else
constexpr int kCompiled = kFlashNextArea;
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

Handover failed() { return {Handover::Kind::Failed, 1}; }

Handover run_sibling(const Area& area) {
    const std::wstring exe = sibling(area.exe);
    if (GetFileAttributesW(exe.c_str()) == INVALID_FILE_ATTRIBUTES) {
        std::fprintf(stderr, "istos: the model is %s; its area binary %s is not installed beside this one\n",
                     area.name, area.exe);
        return failed();
    }
    std::wstring cmd = L"\"" + exe + L"\"" + arguments_after_program();
    STARTUPINFOW si{};
    si.cb = sizeof si;
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
    si.hStdOutput = GetStdHandle(STD_OUTPUT_HANDLE);
    si.hStdError = GetStdHandle(STD_ERROR_HANDLE);
    PROCESS_INFORMATION pi{};
    if (!CreateProcessW(exe.c_str(), cmd.data(), nullptr, nullptr, TRUE, CREATE_SUSPENDED | GetPriorityClass(GetCurrentProcess()),
                        nullptr, nullptr, &si, &pi)) {
        std::fprintf(stderr, "istos: could not start %s (error %lu)\n", area.exe, GetLastError());
        return child_outcome(false, false, false, false, 0);
    }
    // The child dies with this process (the front end stops the binary it started, not its children): a
    // kill-on-close job, required before the child runs at all (Nyx review 03)
    HANDLE job = nullptr;
    ChildOps ops;
    ops.contain = [&] {
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION lim{};
        lim.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        job = CreateJobObjectW(nullptr, nullptr);
        const bool ok = job != nullptr && SetInformationJobObject(job, JobObjectExtendedLimitInformation, &lim, sizeof lim) &&
                        AssignProcessToJobObject(job, pi.hProcess);
        if (!ok)
            std::fprintf(stderr, "istos: %s could not be tied to this process (error %lu); not handing over\n", area.exe,
                         GetLastError());
        else {
            std::fprintf(stderr, "istos: the model is %s; handing over to %s (pid %lu)\n", area.name, area.exe,
                         pi.dwProcessId);
            std::fflush(stderr);
        }
        return ok;
    };
    ops.resume = [&] {
        const bool ok = ResumeThread(pi.hThread) != (DWORD) -1;
        CloseHandle(pi.hThread);
        pi.hThread = nullptr;
        return ok;
    };
    ops.wait = [&] { return WaitForSingleObject(pi.hProcess, INFINITE) == WAIT_OBJECT_0; };
    ops.exit_code = [&](unsigned long& code) {
        DWORD c = 1;
        const bool ok = GetExitCodeProcess(pi.hProcess, &c) != 0;
        code = c;
        return ok;
    };
    ops.terminate = [&] {   // a suspended, uncontained or unwatched child must not keep running on its own
        std::fprintf(stderr, "istos: stopping %s (error %lu)\n", area.exe, GetLastError());
        TerminateProcess(pi.hProcess, 1);
    };
    const Handover h = hand_over_to(ops);
    if (pi.hThread != nullptr) CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    if (job) CloseHandle(job);
    return h;
}
#endif

}  // namespace

const Area& compiled() { return kAreas[kCompiled].area; }

int compiled_index() { return kCompiled; }

Choice choose_area(const std::string& arch, const strata::core::ModelGeometry* geometry, int compiled) {
    if (arch == "deepseek41") return {Choice::Kind::Sibling, kDeepSeekArea, {}};
    if (geometry == nullptr) return {};   // unreadable: the normal load names the problem
    std::string here = mismatch(*geometry, *kAreas[compiled].geometry);
    if (here.empty()) return {};
    for (int i = 0; i < kAreaCount; ++i)
        if (i != compiled && mismatch(*geometry, *kAreas[i].geometry).empty()) return {Choice::Kind::Sibling, kAreas[i].area, {}};
    return {Choice::Kind::None, {nullptr, nullptr}, std::move(here)};
}

Handover child_outcome(bool started, bool resumed, bool waited, bool got_code, unsigned long code) {
    if (!started || !resumed || !waited || !got_code) return {Handover::Kind::Failed, 1};
    return {Handover::Kind::Delegated, (int) (unsigned) code};   // the same 32 bits as the child's status
}

Handover hand_over_to(const ChildOps& ops) {
    if (!ops.contain()) {   // never resumed outside its kill-on-close job: ended before it runs
        ops.terminate();
        return {Handover::Kind::Failed, 1};
    }
    const bool resumed = ops.resume();
    const bool waited = resumed && ops.wait();
    unsigned long code = 1;
    const bool got_code = waited && ops.exit_code(code);
    if (!waited) ops.terminate();
    return child_outcome(true, resumed, waited, got_code, code);
}

Handover hand_over_if_needed(const std::string& native_gguf) {
    const Handover local{Handover::Kind::Local, 0};
    if (native_gguf.empty()) return local;
    std::string arch;
    strata::core::ModelGeometry g;
    bool readable = false;
    try {   // what the first shard declares; the decision is choose_area's
        const auto shards = strata::gguf_split_paths(native_gguf);
        strata::GgufFile f(shards.front());
        if (const strata::MetaValue* a = f.get("general.architecture")) arch = a->s;
        if (arch != "deepseek41") readable = strata::read_geometry(f, g).empty();
    } catch (const std::exception&) {
        return local;
    }
    const Choice c = choose_area(arch, readable ? &g : nullptr, kCompiled);
    if (c.kind == Choice::Kind::Here) return local;
    if (c.kind == Choice::Kind::None) {
        std::fprintf(stderr, "istos: no model area runs this file (%s; this binary is the %s area)\n", c.why.c_str(),
                     compiled().name);
        return {Handover::Kind::Failed, 1};
    }
#if defined(_WIN32)
    return run_sibling(c.area);
#else
    std::fprintf(stderr, "istos: the model is %s; run %s\n", c.area.name, c.area.exe);
    return {Handover::Kind::Failed, 1};
#endif
}

}  // namespace qe::area
