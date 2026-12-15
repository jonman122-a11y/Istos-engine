// The batched prompt read's memory policy and the cache's loan records (src/model/prompt_memory.hpp), on the CPU:
// - the order of chunk sizes a read tries;
// - the settings' defaults;
// - the loan limit;
// - the borrow test;
// - collecting a lent chunk's experts.
// Testable since they left layer_replay.cpp (Nyx review 01, change C, step 4). collect only does arithmetic on device
// addresses, so the test hands it addresses that nothing maps.
#include <cstdint>
#include <map>
#include <utility>
#include <vector>

#include "model/prompt_memory.hpp"
#include "qe_test.hpp"

using qe::model::CacheLoans;
using qe::model::prompt_chunk_order;
using qe::model::prompt_keep_free_from;
using qe::model::prompt_loan_cap_from;
using qe::model::prompt_loan_limit;

namespace {

constexpr size_t kMiB = (size_t) 1 << 20;
constexpr size_t kGiB = (size_t) 1 << 30;

bool same(const std::vector<int>& a, const std::vector<int>& b) { return a == b; }

}  // namespace

TEST(prompt_chunk_order_tries_the_holding_size_first_then_largest_down) {
    // 1,000 tokens: 1,024 holds the whole read; then every other size from the largest down
    CHECK(same(prompt_chunk_order(1000, 8192), {1024, 8192, 6144, 4096, 3072, 2048, 1536, 768, 512, 256}));
    // a size equal to the read holds it
    CHECK(same(prompt_chunk_order(1024, 8192), {1024, 8192, 6144, 4096, 3072, 2048, 1536, 768, 512, 256}));
    // one token: the smallest size holds it
    CHECK(same(prompt_chunk_order(1, 8192), {256, 8192, 6144, 4096, 3072, 2048, 1536, 1024, 768, 512}));
    // only one size holds it, and nothing smaller exists
    CHECK(same(prompt_chunk_order(100, 256), {256}));
    CHECK(same(prompt_chunk_order(300, 512), {512, 256}));
    // prompt_max limits the sizes on both sides
    CHECK(same(prompt_chunk_order(1000, 2048), {1024, 2048, 1536, 768, 512, 256}));
}

TEST(prompt_chunk_order_without_a_holding_size_goes_largest_down) {
    CHECK(same(prompt_chunk_order(9000, 8192), {8192, 6144, 4096, 3072, 2048, 1536, 1024, 768, 512, 256}));
    CHECK(same(prompt_chunk_order(5000, 4096), {4096, 3072, 2048, 1536, 1024, 768, 512, 256}));
    // a prompt_max between sizes: the sizes below it
    CHECK(same(prompt_chunk_order(5000, 5000), {4096, 3072, 2048, 1536, 1024, 768, 512, 256}));
    // no size at or below prompt_max: no batched read (the read goes through windows)
    CHECK(prompt_chunk_order(1000, 0).empty());
    CHECK(prompt_chunk_order(1000, 200).empty());
}

TEST(prompt_memory_settings_defaults_and_parsing) {
    CHECK(prompt_keep_free_from(nullptr) == 1024 * kMiB);
    CHECK(prompt_keep_free_from("2048") == 2048 * kMiB);
    CHECK(prompt_keep_free_from("0") == 0);
    CHECK(prompt_keep_free_from("-5") == 0);    // negative: none
    CHECK(prompt_keep_free_from("abc") == 0);   // as atoi reads it
    CHECK(prompt_loan_cap_from(nullptr) == 4096 * kMiB);
    CHECK(prompt_loan_cap_from("512") == 512 * kMiB);
    CHECK(prompt_loan_cap_from("-1") == 0);
}

TEST(prompt_loan_limit_cap_lru_and_ram) {
    const size_t cap = 4 * kGiB;
    CHECK(prompt_loan_limit(cap, false, false, 0.0) == cap);
    CHECK(prompt_loan_limit(cap, true, false, 0.0) == 0);   // QE_TRELLIS_LRU: no loans
    // QE_RAM_ADAPT: at most the room above the light level (room_gib), never more than the cap
    CHECK(prompt_loan_limit(cap, false, true, 2.5) == (size_t) (2.5 * 1073741824.0));
    CHECK(prompt_loan_limit(cap, false, true, 10.0) == cap);
    CHECK(prompt_loan_limit(cap, false, true, 0.0) == 0);
    CHECK(prompt_loan_limit(cap, false, true, -1.0) == 0);
    CHECK(prompt_loan_limit(0, false, true, 10.0) == 0);   // QE_PROMPT_LOAN_MIB=0: no loans either way
}

TEST(prompt_loan_limit_ram_adapt_takes_the_place_of_the_lru_zero_as_before) {
    // As before the move (layer_replay.cpp at 0a55e1c): with QE_TRELLIS_LRU and QE_RAM_ADAPT both on, the RAM limit
    // replaces the LRU's zero, so loans are possible. No serve config sets either switch. A change to this is a
    // behaviour change, with its own check.
    CHECK(prompt_loan_limit(4 * kGiB, true, true, 2.0) == 2 * kGiB);
}

TEST(cache_loans_may_borrow_while_another_512_mib_chunk_fits) {
    CacheLoans loans;
    CHECK(loans.may_borrow(512 * kMiB));
    CHECK(!loans.may_borrow(512 * kMiB - 1));
    CHECK(!loans.may_borrow(0));
    loans.lent_bytes = 3 * kGiB + 512 * kMiB;
    CHECK(loans.may_borrow(4 * kGiB));                // 3.5 GiB lent + 0.5 GiB = the limit
    loans.lent_bytes += 1;
    CHECK(!loans.may_borrow(4 * kGiB));
}

TEST(cache_loans_collect_takes_the_chunk_experts_in_order) {
    const uintptr_t base = 0x7f0000000000ull;
    const size_t bytes = 512 * kMiB;
    // layers 2 to 4, 4 experts each; places inside the chunk, below it, at its end (outside) and at its start (inside)
    std::map<std::pair<int, int>, uintptr_t> place = {
        {{2, 0}, base + 4096},          // in
        {{2, 1}, base - 64},            // below the chunk
        {{2, 3}, base},                 // in, at the start
        {{3, 0}, base + bytes},         // at the end: outside
        {{3, 2}, base + bytes - 1},     // in, the last byte
        {{4, 1}, base + 100 * kMiB},    // in
        {{4, 3}, base + 2 * bytes},     // another chunk
    };
    auto dev_of = [&](int l, int e) -> const void* {
        auto it = place.find({l, e});
        return it == place.end() ? nullptr : (const void*) it->second;
    };
    auto copy_bytes = [](int l, int e) { return (size_t) (1000 + l * 10 + e); };   // differ per expert (QE_SLOT_BY_SIZE)
    CacheLoans::Lent ln;
    const size_t total = CacheLoans::collect(ln, (const uint8_t*) base, bytes, 2, 5, 4, dev_of, copy_bytes);
    const std::vector<std::pair<int, int>> ex = {{2, 0}, {2, 3}, {3, 2}, {4, 1}};
    CHECK(ln.ex == ex);
    CHECK(ln.off == (std::vector<size_t>{4096, 0, bytes - 1, 100 * kMiB}));
    CHECK(ln.hoff == (std::vector<size_t>{0, 1020, 1020 + 1023, 1020 + 1023 + 1032}));
    CHECK(total == (size_t) (1020 + 1023 + 1032 + 1041));
    CHECK(ln.pointed.empty() && !ln.host && !ln.registered);   // the replay fills those around the copy
}

TEST(cache_loans_collect_with_no_expert_in_the_chunk) {
    CacheLoans::Lent ln;
    const uint8_t* base = (const uint8_t*) (uintptr_t) 0x7f0000000000ull;
    const size_t total = CacheLoans::collect(
        ln, base, 512 * kMiB, 0, 3, 8, [](int, int) -> const void* { return nullptr; }, [](int, int) { return (size_t) 64; });
    CHECK(total == 0 && ln.ex.empty() && ln.off.empty() && ln.hoff.empty());
}
