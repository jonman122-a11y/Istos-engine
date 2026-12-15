// The journal's file names and size cap (src/engine/journal.*), and the decode rate the monitor reports
// (src/engine/telemetry.*). The writer, the stderr copy and the status block are checked on a real serve.
#include "engine/journal.hpp"
#include "engine/telemetry.hpp"
#include "qe_test.hpp"

using qe::journal::FileInfo;

TEST(journal_file_names_are_sortable_and_safe) {
    CHECK(qe::journal::file_name("20261205-170203", 4242, "istos-deepseek.exe", 0) == "istos-20261205-170203-4242-istos-deepseek_exe.jsonl");
    CHECK(qe::journal::file_name("20261205-170203", 7, "a b/c", 3) == "istos-20261205-170203-7-a_b_c-003.jsonl");
}

TEST(journal_prune_removes_oldest_until_under_the_cap) {
    std::vector<FileInfo> f = {{"c", 40, 30}, {"a", 40, 10}, {"b", 40, 20}, {"d", 40, 40}};
    const auto out = qe::journal::to_prune(f, 100, "d");
    CHECK(out.size() == 2);
    CHECK(out[0] == "a" && out[1] == "b");
    CHECK(qe::journal::to_prune(f, 160, "d").empty());
}

TEST(journal_prune_never_removes_the_open_file) {
    std::vector<FileInfo> f = {{"open", 500, 1}, {"old", 10, 2}};
    const auto out = qe::journal::to_prune(f, 100, "open");
    CHECK(out.size() == 1 && out[0] == "old");   // still over the cap, but the open file stays
}

TEST(journal_events_are_free_when_off) {
    // init() was never called in this process: nothing is enabled and emitting is a no-op
    CHECK(!qe::journal::on());
    CHECK(!qe::journal::enabled(qe::journal::Level::Error));
    qe::journal::Event("test").i("x", 1).s("y", "z").emit();
    CHECK(qe::journal::dir().empty());
}

TEST(telemetry_decode_rate_skips_the_prompt_token) {
    qe::protocol::DoneFields d;
    d.generated = 11;
    d.decode_ms = 2000.0;
    CHECK_NEAR(qe::telemetry::decode_rate(d), 5.0, 1e-9);
    d.generated = 1;
    CHECK(qe::telemetry::decode_rate(d) == 0.0);
}
