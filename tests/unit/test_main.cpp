#include "qe_test.hpp"

int main() {
    int failed_cases = 0;
    for (auto& c : qe_test::cases()) {
        const int before = qe_test::failures();
        c.fn();
        const bool ok = qe_test::failures() == before;
        std::printf("%s %s\n", ok ? "ok  " : "FAIL", c.name);
        failed_cases += ok ? 0 : 1;
    }
    std::printf("%zu cases, %d failed\n", qe_test::cases().size(), failed_cases);
    return failed_cases == 0 ? 0 : 1;
}
