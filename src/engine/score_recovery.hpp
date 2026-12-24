#pragma once

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace qe::score_detail {

// A new file becomes visible under the requested name only after replay and
// closing the stream succeed. Place it beside the destination for a same-volume rename.
class ScoreFile {
public:
    ScoreFile() = default;
    ScoreFile(const ScoreFile&) = delete;
    ScoreFile& operator=(const ScoreFile&) = delete;
    ~ScoreFile() {
        if (file_) std::fclose(file_);
        if (!staged_.empty()) std::remove(staged_.c_str());
    }

    bool open(const std::string& path) {
        target_ = path;
        if (!regular_target()) return false;
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        for (int attempt = 0; attempt < 32; ++attempt) {
            const auto name = ".istos-score-" + std::to_string(stamp) + "-" + std::to_string(attempt) + ".part";
            std::string candidate = (target_.parent_path() / name).string();
#if defined(_MSC_VER)
            if (fopen_s(&file_, candidate.c_str(), "wbx") != 0) file_ = nullptr;
#else
            file_ = std::fopen(candidate.c_str(), "wbx");
#endif
            if (file_) {
                staged_ = std::move(candidate);
                return true;
            }
            if (errno != EEXIST) break;
        }
        return false;
    }

    std::FILE* get() const { return file_; }

    bool close() {
        if (!file_) return true;
        const bool wrote = std::ferror(file_) == 0;
        const bool closed = std::fclose(file_) == 0;
        file_ = nullptr;
        return wrote && closed;
    }

    bool publish() {
        if (staged_.empty()) return true;
        if (file_ || !regular_target()) return false;
        std::error_code ec;
        std::filesystem::rename(staged_, target_, ec);
        if (ec) return false;
        staged_.clear();
        return true;
    }

private:
    bool regular_target() const {
        const auto name = target_.filename().string();
        if (name.empty() || name.find(':') != std::string::npos) return false;
        std::error_code ec;
        const auto status = std::filesystem::symlink_status(target_, ec);
        return status.type() == std::filesystem::file_type::not_found || std::filesystem::is_regular_file(status);
    }

    std::filesystem::path target_;
    std::string staged_;
    std::FILE* file_ = nullptr;
};

// forward_window appends every proposed row. Only the committed prefix belongs to the
// capture. The position index here is relative to the first scored window, after any batch.
inline bool keep_capture_rows(std::vector<std::vector<float>>& cap, size_t row, size_t prior, int proposed, int kept) {
    if (!row || kept < 1 || kept > proposed || prior > SIZE_MAX / row || (size_t) proposed > SIZE_MAX / row - prior)
        return false;
    for (const auto& layer : cap)
        if (layer.size() != (prior + (size_t) proposed) * row) return false;
    if (kept != proposed)
        for (auto& layer : cap) layer.resize((prior + (size_t) kept) * row);
    return true;
}

// No new work can follow a replay failure. A failed chunk still returns its
// workspace and expert loans exactly once, preserving a second error if that fails too.
template <class Replay>
bool start_sequence(Replay& replay, const std::vector<int32_t>& ids, bool defer_commit, int batched_tail,
                    int64_t& p_start, bool& tried_batch, std::string& err) {
    p_start = 0;
    tried_batch = false;
    err.clear();
    if (!replay.reset(err)) {
        err = "reset: " + err;
        return false;
    }
    replay.set_defer_commit(defer_commit);
    const int64_t positions = (int64_t) ids.size() - 1;
    if (batched_tail <= 0 || positions <= (int64_t) batched_tail + 64 || replay.prompt_chunk_max() <= 0) return true;

    tried_batch = true;
    const int64_t prefix = positions - batched_tail;
    const int max_chunk = replay.prompt_begin(prefix, err);
    if (max_chunk < 0) {
        err = "prompt_begin: " + err;
        return false;
    }
    bool ok = true;
    for (int64_t q = 0; max_chunk > 0 && q < prefix;) {
        const int n = (int) std::min<int64_t>(max_chunk, prefix - q);
        if (!replay.prompt_chunk(ids.data() + q, ids.data() + q + 1, q, n, err, (int) std::min<int64_t>(max_chunk, prefix - q - n))) {
            err = "prompt_chunk: " + err;
            ok = false;
            break;
        }
        q += n;
    }
    std::string end_error;
    if (!replay.prompt_end(end_error)) {
        if (!ok) err += "\nscore: ";
        err += "prompt_end: " + end_error;
        return false;
    }
    if (!ok) return false;
    if (max_chunk > 0) p_start = prefix;
    return true;
}

}  // namespace qe::score_detail
