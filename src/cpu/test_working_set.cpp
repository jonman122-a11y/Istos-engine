// Synthetic checks. No model, working-set changes or GPU access.
#include "working_set.hpp"
#include <cstdio>
#include <cstdlib>
using namespace qe::cpu::ws;
static void check(bool ok) { if (!ok) std::abort(); }
int main() {
    constexpr size_t m = 204800;
    constexpr size_t caps[] = {8192*MiB, 6144*MiB, 4096*MiB, 3072*MiB};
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
    std::printf("PASS %u working-set policy checks\n",tests);
}
