#include <algorithm>
#include <fstream>
#include <iterator>

#include "engine/score_recovery.hpp"
#include "qe_test.hpp"

namespace {

struct Replay {
    bool reset_ok = true, end_ok = true;
    bool defer = false;
    int begin_result = 64, fail_chunk = 0;
    int resets = 0, begins = 0, chunks = 0, ends = 0;
    int64_t prefix = 0;

    bool reset(std::string& err) {
        ++resets;
        if (!reset_ok) err = "sync failed";
        return reset_ok;
    }
    void set_defer_commit(bool v) { defer = v; }
    int prompt_chunk_max() const { return 64; }
    int prompt_begin(int64_t n, std::string& err) {
        ++begins;
        prefix = n;
        if (begin_result < 0) err = "allocation failed";
        return begin_result;
    }
    bool prompt_chunk(const int32_t* src, const int32_t* target, int64_t p, int n, std::string& err, int follow) {
        ++chunks;
        CHECK(target == src + 1 && *src == p && target[n - 1] == p + n);
        CHECK(follow == (int) std::min<int64_t>(begin_result, prefix - p - n));   // the next chunk's tokens, 0 after the last
        if (chunks != fail_chunk) return true;
        err = "read failed";
        return false;
    }
    bool prompt_end(std::string& err) {
        ++ends;
        if (!end_ok) err = "second expert-cache chunk could not be restored";
        return end_ok;
    }
};

std::vector<int32_t> token_ids() {
    std::vector<int32_t> ids(132);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int32_t) i;
    return ids;
}

std::string contents(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

}  // namespace

TEST(score_reset_failure_never_starts_batched_prefix) {
    Replay r;
    r.reset_ok = false;
    int64_t start = -1;
    bool batched = true;
    std::string err;
    CHECK(!qe::score_detail::start_sequence(r, token_ids(), true, 4, start, batched, err));
    CHECK(r.resets == 1 && r.begins == 0 && r.chunks == 0 && r.ends == 0);
    CHECK(!r.defer && !batched && start == 0 && err == "reset: sync failed");
}

TEST(score_begin_failure_stops_without_retrying_restore) {
    Replay r;
    r.begin_result = -1;
    int64_t start = -1;
    bool batched = false;
    std::string err;
    CHECK(!qe::score_detail::start_sequence(r, token_ids(), false, 4, start, batched, err));
    CHECK(r.resets == 1 && r.begins == 1 && r.chunks == 0 && r.ends == 0);
    CHECK(batched && start == 0 && err == "prompt_begin: allocation failed");
}

TEST(score_prompt_restore_failure_preserves_both_errors) {
    for (int failed_chunk : {0, 1}) {
        Replay r;
        r.end_ok = false;
        r.fail_chunk = failed_chunk;
        int64_t start = -1;
        bool batched = false;
        std::string err;
        CHECK(!qe::score_detail::start_sequence(r, token_ids(), true, 4, start, batched, err));
        CHECK(r.resets == 1 && r.begins == 1 && r.ends == 1);
        CHECK(r.chunks == (failed_chunk == 0 ? 2 : 1));
        CHECK(r.defer && batched && start == 0);
        CHECK((err.find("prompt_chunk: read failed") != std::string::npos) == (failed_chunk != 0));
        CHECK(err.find("prompt_end: second expert-cache chunk could not be restored") != std::string::npos);
    }
}

TEST(score_batched_prefix_success_and_no_fit_fallback) {
    for (int max_chunk : {0, 64}) {
        Replay r;
        r.begin_result = max_chunk;
        int64_t start = -1;
        bool batched = false;
        std::string err;
        CHECK(qe::score_detail::start_sequence(r, token_ids(), true, 4, start, batched, err));
        CHECK(r.prefix == 127 && r.ends == 1 && r.chunks == (max_chunk == 0 ? 0 : 2));
        CHECK(batched && start == (max_chunk == 0 ? 0 : 127) && err.empty());
    }
}

TEST(score_capture_only_contains_committed_tail_rows) {
    // A batched prefix supplies no rows. Two layers propose three rows, keep one,
    // then retry at the next position. Uncommitted rows must never reappear.
    std::vector<std::vector<float>> cap{{1, 2, 3, 4, 5, 6}, {7, 8, 9, 10, 11, 12}};
    CHECK(qe::score_detail::keep_capture_rows(cap, 2, 0, 3, 1));
    CHECK(cap[0].size() == 2 && cap[1].size() == 2 && cap[1][1] == 8);
    cap[0].insert(cap[0].end(), {13, 14, 15, 16});
    cap[1].insert(cap[1].end(), {17, 18, 19, 20});
    CHECK(qe::score_detail::keep_capture_rows(cap, 2, 1, 2, 2));
    CHECK(cap[0][2] == 13 && cap[1][5] == 20);
    CHECK(!qe::score_detail::keep_capture_rows(cap, 2, 128, 2, 1));
    cap[1].pop_back();
    CHECK(!qe::score_detail::keep_capture_rows(cap, 2, 1, 2, 1));
    CHECK(cap[0].size() == 6);
}

TEST(score_output_abandon_keeps_existing_file_and_never_publishes_partial_dump) {
    namespace fs = std::filesystem;
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto dir = fs::temp_directory_path() / ("istos-score-test-" + std::to_string(stamp));
    if (!fs::create_directory(dir)) { CHECK(false); return; }
    const auto score_path = dir / "score.txt";
    const auto dump_path = dir / "dump.top";
    std::ofstream(score_path, std::ios::binary) << "original";
    {
        qe::score_detail::ScoreFile score, dump;
        CHECK(score.open(score_path.string()) && dump.open(dump_path.string()));
        if (score.get()) std::fputs("SEQ 0 2\nSC 1 0 0 1\n", score.get());
        if (dump.get()) std::fputs("QTOP partial", dump.get());
        CHECK(contents(score_path) == "original" && !fs::exists(dump_path));
    }
    CHECK(contents(score_path) == "original" && !fs::exists(dump_path));
    CHECK(std::distance(fs::directory_iterator(dir), fs::directory_iterator()) == 1);
    {
        qe::score_detail::ScoreFile score;
        CHECK(!score.open(dir.string()));
        if (score.open(score_path.string())) {
            std::fputs("complete score", score.get());
            CHECK(score.close() && score.publish());
        } else {
            CHECK(false);
        }
    }
    CHECK(contents(score_path) == "complete score");
    fs::remove(score_path);
    fs::remove(dir);
}
