// Synthetic checks. No model, working-set changes or GPU access.
#include "working_set.hpp"
#include <cstdio>
#include <cstdlib>
using namespace qe::cpu::ws;
static void check(bool ok) { if (!ok) std::abort(); }
static void check_expert_policy() {
    check(expert_trigger_bytes == 7936 * MiB);
    check(!expert_pressure(41.0, 3.25));
    check(!expert_pressure(2.0, 3.25));
    check(!expert_pressure(3.25, 3.25));
    check(expert_pressure(3.5, 3.25));
    check(expert_pressure(4.25, 3.25));
    check(!expert_pressure(4.251, 3.25));
    check(!expert_pressure(0.5, 0));
    check(expert_cap_bytes == 8192 * MiB);
    check(!cold_expert(0, 50)); // Untouched or already attempted.
    check(!cold_expert(38, 37)); // Out-of-order observation.
    check(!cold_expert(38, 49));
    check(cold_expert(38, 50));
    check(cold_expert(38, 51));
    constexpr uint64_t stamps[] = {0, 38, 30, 39, 20};
    check(cold_run(stamps, 5, 50) == 0);
    check(cold_run(stamps + 1, 4, 50) == 2);
    check(cold_run(stamps + 1, 1, 50) == 1);
    check(cold_run(stamps + 1, 0, 50) == 0);
    check(cold_run(stamps + 4, 1, 50) == 1);

    constexpr size_t page = 4096;
    const auto aligned = interior_pages(2 * page, 3 * page, page);
    check(aligned.begin == 2 * page && aligned.bytes == 3 * page);
    const auto interior = interior_pages(2 * page + 12, 3 * page, page);
    check(interior.begin == 3 * page && interior.bytes == 2 * page);
    check(interior_pages(page + 10, page, page).bytes == 0);
    check(interior_pages(std::numeric_limits<uintptr_t>::max() - page, 2 * page, page).bytes == 0);
    check(interior_pages(page, page, 0).bytes == 0);
    check(interior_pages(page, 0, page).bytes == 0);
}

int main() {
    check_expert_policy();
    constexpr size_t m = 204800;
    constexpr size_t caps[] = {ceiling_bytes, 6144*MiB, 4096*MiB, 3072*MiB};
    unsigned tests = 0;
    auto test = [&](Limits before, int accept, Limits after, int fail_read,
                    size_t expected, int writes, int reads) {
        int w = 0, r = 0;
        auto read = [&](Limits& out) {
            out = r == 0 ? before : after;
            return ++r != fail_read;
        };
        auto write = [&](size_t minimum, size_t maximum) {
            check(w < 4 && minimum == before.minimum && maximum == caps[w]);
            return ++w == accept;
        };
        check(admit(read, write) == expected && w == writes && r == reads);
        ++tests;
    };
    const Limits soft{m, 1413120, false};
    const Limits eight{m,caps[0],true};
    for (int i = 0; i < 4; ++i)
        test(soft, i+1, {m,caps[i],true}, 0, caps[i], i+1, 2);
    test(soft,0,eight,0,0,4,1); // Every setter failed. Never use stale readback.
    test(soft,1,eight,1,0,0,1);
    test(soft,1,eight,2,0,1,2);
    test(soft,1,{m,caps[0],false},0,0,1,2);
    test(soft,2,eight,0,0,2,2);
    test(soft,1,{m,floor_bytes-1,true},0,0,1,2);
    test(soft,1,{m,caps[1],true},0,caps[1],1,2);
    test(soft,1,{caps[1]+1,caps[1],true},0,0,1,2);
    test({m,caps[2],true},0,{},0,caps[2],0,1);
    test({m,floor_bytes-1,true},0,{},0,0,0,1);
    test({0,caps[0],true},0,{},0,0,0,1);
    test({m,caps[0]+MiB,true},1,eight,0,caps[0],1,2);
    std::printf("PASS %u working-set admission cases and expert trim policy checks\n",tests);
}
