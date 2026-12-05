// Minimal test registry: no external dependency. TEST(name) { CHECK(expr); }
#pragma once
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

namespace qe_test {
struct Case { const char* name; std::function<void()> fn; };
inline std::vector<Case>& cases() { static std::vector<Case> c; return c; }
inline int& failures() { static int f = 0; return f; }
struct Reg { Reg(const char* n, std::function<void()> f) { cases().push_back({n, std::move(f)}); } };
}  // namespace qe_test

#define QE_CAT2(a, b) a##b
#define QE_CAT(a, b) QE_CAT2(a, b)
#define TEST(name) static void name(); static qe_test::Reg QE_CAT(reg_, name)(#name, name); static void name()
#define CHECK(expr) do { if (!(expr)) { std::printf("  FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr); ++qe_test::failures(); } } while (0)
#define CHECK_NEAR(a, b, tol) CHECK(((a) - (b)) <= (tol) && ((b) - (a)) <= (tol))
