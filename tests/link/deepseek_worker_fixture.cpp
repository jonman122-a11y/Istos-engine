#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <windows.h>

// Deterministic stdin/stdout worker for the Windows process-boundary test. Opens no model.
int wmain(int argc, wchar_t** argv) {
    std::wstring arena, model, engram;
    int serves = 0, budgets = 0;
    for (int i = 1; i < argc; ++i) {
        const std::wstring option(argv[i]);
        if (option == L"--serve") ++serves;
        else if (option == L"--arena-gib" && i + 1 < argc) { ++budgets; arena = argv[++i]; }
        else if (option == L"-m" && i + 1 < argc) model = argv[++i];
        else if (option == L"--engram" && i + 1 < argc) engram = argv[++i];
        else return 4;
    }
    wchar_t env[16]{};
    GetEnvironmentVariableW(L"DS41_ARENA_GIB", env, 16);
    if (serves != 1 || budgets != 1 || arena != env || model != L"weights \u03a9\\test fixture.gguf" ||
        engram != L"a path with \"quotes\" and a trailing slash\\") return 5;
    std::cout << "READY 4096 stop" << std::endl;
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line == "INFO") std::cout << GetCurrentProcessId() << " " << std::stoi(arena) << std::endl;
        else if (line.starts_with("GEN 1 ")) {
            std::cout << "T 7\nDONE 1 2 0.0 0.0 length 0 0 0 0 0 0 0 0 2" << std::endl;
        } else if (line.starts_with("GEN 4 ")) std::cout << "T 7" << std::endl;
        else if (line == "STOP") std::cout << "DONE 1 2 0.0 0.0 cancel 0 0 0 0 0 0 0 0 2" << std::endl;
        else if (line == "QUIT") return 23;
        else return 6;
    }
    return 0;
}
