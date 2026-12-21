// Local, single-model CPU subprocess. Only JSON frames go to stdout.
#include "worker.hpp"

int wmain(int argc, wchar_t** argv) {
    using namespace istos_gguf;
    try {
        if (argc == 2 && std::wstring_view(argv[1]) == L"--selftest") {
            selftest();
            std::cout << "Istos GGUF worker self-test passed\n";
            return 0;
        }
        check(argc == 4, "invalid_startup");
        return serve(argv[1], number(argv[2], 256, 8192), number(argv[3], 1, 32));
    } catch (const Failure& e) {
        error(e.code);
    } catch (...) {
        error("worker_failure");
    }
    return 1;
}
