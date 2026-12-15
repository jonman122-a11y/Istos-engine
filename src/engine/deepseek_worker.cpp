// Explicit Windows stdio handoff to Delta's text-only ds41_generate worker (0.95.1).
// The parent owns the job and returns the worker's exit code. It never parses model output.
#include <cstdio>
#if defined(_WIN32)
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <shellapi.h>
#include <algorithm>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace {
using View = std::wstring_view;

int refuse(const char* message) {
    std::fprintf(stderr, "istos deepseek: %s\n", message);
    return 2;
}

int win_error(const char* stage, DWORD code = GetLastError()) {
    std::fprintf(stderr, "istos deepseek: %s failed (Windows error %lu)\n", stage, code);
    return 1;
}

struct Handle {
    HANDLE value = nullptr;
    ~Handle() { if (value && value != INVALID_HANDLE_VALUE) CloseHandle(value); }
    Handle() = default;
    Handle(const Handle&) = delete;
    Handle& operator=(const Handle&) = delete;
};

struct Attributes {
    std::vector<unsigned char> buffer;
    LPPROC_THREAD_ATTRIBUTE_LIST list = nullptr;
    ~Attributes() { if (list) DeleteProcThreadAttributeList(list); }
    bool init() {
        SIZE_T bytes = 0;
        InitializeProcThreadAttributeList(nullptr, 2, 0, &bytes);
        if (!bytes) return false;
        buffer.resize(bytes);
        auto* p = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(buffer.data());
        if (!InitializeProcThreadAttributeList(p, 2, 0, &bytes)) return false;
        list = p;
        return true;
    }
};

// CreateProcess takes a single command line. Quote for the child's Windows CRT argv parser,
// in particular preserving backslashes before a quote and at the end of a quoted argument.
void append_arg(std::wstring& cmd, View arg) {
    if (!cmd.empty()) cmd += L' ';
    cmd += L'"';
    size_t slashes = 0;
    for (wchar_t c : arg) {
        if (c == L'\\') { ++slashes; continue; }
        cmd.append(c == L'"' ? 2 * slashes + 1 : slashes, L'\\');
        slashes = 0;
        cmd += c;
    }
    cmd.append(slashes * 2, L'\\');
    cmd += L'"';
}

int run(const std::wstring& exe, const std::vector<View>& args, unsigned arena) {
    std::wstring cmd;
    append_arg(cmd, exe);
    append_arg(cmd, L"--serve");
    append_arg(cmd, L"--arena-gib");
    const auto amount = std::to_wstring(arena);
    append_arg(cmd, amount);
    for (View arg : args) append_arg(cmd, arg);

    // Set the launcher's arena override for the child to the same explicit cap. The
    // supported worker itself sets its initial and maximum arena budgets from the CLI.
    if (!SetEnvironmentVariableW(L"DS41_ARENA_GIB", amount.c_str()))
        return win_error("setting child arena environment");
    Handle job;
    job.value = CreateJobObjectW(nullptr, nullptr);
    if (!job.value) return win_error("creating child job");
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    if (!SetInformationJobObject(job.value, JobObjectExtendedLimitInformation, &limits, sizeof(limits)))
        return win_error("configuring child job");

    // Duplicate even non-inheritable pipe handles, then inherit only those duplicates.
    // Attach the worker to its job atomically at launch: killing Istos must never orphan the worker.
    Handle stdio[3];
    HANDLE handles[3]{};
    constexpr DWORD ids[]{STD_INPUT_HANDLE, STD_OUTPUT_HANDLE, STD_ERROR_HANDLE};
    for (size_t i = 0; i < 3; ++i) {
        if (!DuplicateHandle(GetCurrentProcess(), GetStdHandle(ids[i]), GetCurrentProcess(), &stdio[i].value,
                             0, TRUE, DUPLICATE_SAME_ACCESS)) return win_error("duplicating standard handle");
        handles[i] = stdio[i].value;
    }
    Attributes attributes;
    if (!attributes.init() ||
        !UpdateProcThreadAttribute(attributes.list, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
                                   handles, sizeof(handles), nullptr, nullptr) ||
        !UpdateProcThreadAttribute(attributes.list, 0, PROC_THREAD_ATTRIBUTE_JOB_LIST,
                                   &job.value, sizeof(job.value), nullptr, nullptr))
        return win_error("preparing child attributes");

    STARTUPINFOEXW startup{};
    startup.StartupInfo.cb = sizeof(startup);
    startup.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    startup.StartupInfo.hStdInput = handles[0];
    startup.StartupInfo.hStdOutput = handles[1];
    startup.StartupInfo.hStdError = handles[2];
    startup.lpAttributeList = attributes.list;
    PROCESS_INFORMATION pi{};
    DWORD flags = EXTENDED_STARTUPINFO_PRESENT | GetPriorityClass(GetCurrentProcess());
    if (!GetConsoleCP()) flags |= CREATE_NO_WINDOW;
    if (!CreateProcessW(exe.c_str(), cmd.data(), nullptr, nullptr, TRUE, flags, nullptr, nullptr,
                        &startup.StartupInfo, &pi)) return win_error("starting worker");
    CloseHandle(pi.hThread);
    Handle process;
    process.value = pi.hProcess;
    if (WaitForSingleObject(process.value, INFINITE) != WAIT_OBJECT_0) return win_error("waiting for worker");
    DWORD code;
    if (!GetExitCodeProcess(process.value, &code)) return win_error("reading worker status");
    return static_cast<int>(code);
}

// Accept the text-serving options emitted by Delta's Windows front end. Do not forward
// arbitrary diagnostics, file-writing options, multi-GPU flags or a second memory override.
int dispatch(int argc, wchar_t** argv) {
    int i = 1;
    if (i < argc && View(argv[i]) == L"--serve") ++i;
    if (argc - i < 4 || View(argv[i]) != L"deepseek" || View(argv[i + 1]) != L"--worker" || View(argv[i + 3]) != L"--")
        return refuse("usage: istos [--serve] deepseek --worker <absolute worker.exe> -- -m <gguf> [worker options]");
    const std::filesystem::path exe(argv[i + 2]);
    if (!exe.is_absolute() || _wcsicmp(exe.extension().c_str(), L".exe") != 0)
        return refuse("worker must be an absolute .exe path");
    i += 4;
    constexpr View pairs[]{L"-m", L"--model", L"--backend", L"--experts", L"--engram", L"--engram-hot",
        L"--ctx", L"--stop", L"--slots", L"--vram-margin", L"--prompt-margin", L"--prompt-batch", L"--rank",
        L"--pf-b", L"--pcie", L"--route-bias", L"--route-bias-file", L"--threads", L"--prefill-chunk",
        L"--temp", L"--seed", L"--tier-batch-pcie", L"--enc-replay", L"--bias-prompt"};
    constexpr View flags[]{L"--arena-adapt", L"--kv-fp4", L"--vram-lru", L"--no-vram-lru", L"--chunk-mmq",
        L"--no-chunk-mmq", L"--no-chunk-prefetch", L"--no-actquant", L"--enc-skip", L"--no-enc-skip", L"--quiet"};
    unsigned arena = 28;
    bool has_arena = false, has_model = false;
    std::vector<View> args;
    while (i < argc) {
        View flag(argv[i++]);
        if (flag == L"--serve") continue;  // supplied by some front ends; always emitted exactly once
        if (flag == L"--arena-gib") {
            if (has_arena || i >= argc) return refuse("supply at most one --arena-gib with a whole number from 0 to 28");
            has_arena = true;
            View n(argv[i++]);
            if (n.empty() || n.size() > 2 || n.find_first_not_of(L"0123456789") != View::npos)
                return refuse("--arena-gib must be a whole number from 0 to 28");
            arena = static_cast<unsigned>(std::stoi(std::wstring(n)));
            if (arena > 28) return refuse("--arena-gib exceeds the 28 GiB expert arena budget");
        } else if (std::find(std::begin(flags), std::end(flags), flag) != std::end(flags)) {
            args.push_back(flag);
        } else {
            if (std::find(std::begin(pairs), std::end(pairs), flag) == std::end(pairs))
                return refuse("unsupported text-worker option");
            if (i >= argc || !*argv[i] || *argv[i] == L'-') return refuse("missing worker option value");
            has_model |= flag == L"-m" || flag == L"--model";
            args.push_back(flag);
            args.emplace_back(argv[i++]);
        }
    }
    if (!has_model) return refuse("model required (-m <gguf>)");
    return run(exe.native(), args, arena);
}
}  // namespace
#endif

namespace qe {
int deepseek_worker_command() {
#if defined(_WIN32)
    // main()'s narrow argv depends on the process code page. Parse the original wide
    // command line so user-supplied Unicode paths reach CreateProcessW unchanged.
    int count = 0;
    auto** args = CommandLineToArgvW(GetCommandLineW(), &count);
    if (!args) return win_error("reading command line");
    int rc = dispatch(count, args);
    LocalFree(args);
    return rc;
#else
    std::fputs("istos deepseek: the native worker handoff requires Windows\n", stderr);
    return 2;
#endif
}
}  // namespace qe
