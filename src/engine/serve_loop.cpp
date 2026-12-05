#include "engine/serve_loop.hpp"

#include <chrono>
#include <exception>
#include <cstdio>
#include <thread>

#if defined(_WIN32)
#include <io.h>
#else
#include <cerrno>
#include <unistd.h>
#endif

namespace qe::serve {

using protocol::CommandKind;

void LineQueue::push_line(std::string line) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    std::lock_guard<std::mutex> lk(mu_);
    if (line == "STOP") {   // intercepted at any time; aimed at the latest request line received before it
        if (last_req_ == 0) return;
        // running (or popped and not begun yet: begin_request honours the target, Zeus review 04 F1), or still queued
        if (last_req_ >= running_) stop_target_ = last_req_;
        if (last_req_ == running_) stop_.store(true);
        return;
    }
    const uint64_t seq = ++pushed_;
    if (line.rfind("GEN", 0) == 0 || line.rfind("SCORE", 0) == 0) last_req_ = seq;
    lines_.emplace_back(seq, std::move(line));
    cv_.notify_one();
}

void LineQueue::push_eof() {
    std::lock_guard<std::mutex> lk(mu_);
    eof_ = true;
    cv_.notify_one();
}

bool LineQueue::pop(std::string& line) {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return !lines_.empty() || eof_; });
    if (lines_.empty()) return false;
    running_ = lines_.front().first;
    line = std::move(lines_.front().second);
    lines_.pop_front();
    return true;
}

void LineQueue::begin_request() {
    std::lock_guard<std::mutex> lk(mu_);
    stop_.store(stop_target_ == running_);
    if (stop_target_ <= running_) stop_target_ = 0;
}

void start_stdin_reader(LineQueue& q) {
    std::thread([&q] {
        std::string buf;
        char chunk[65536];
        for (;;) {
#if defined(_WIN32)
            const int n = _read(0, chunk, (unsigned) sizeof chunk);
#else
            const ssize_t n = ::read(0, chunk, sizeof chunk);
            if (n < 0 && errno == EINTR) continue;
#endif
            if (n <= 0) break;
            buf.append(chunk, (size_t) n);
            size_t start = 0, nl;
            while ((nl = buf.find('\n', start)) != std::string::npos) {
                q.push_line(buf.substr(start, nl - start));
                start = nl + 1;
            }
            buf.erase(0, start);
        }
        if (!buf.empty()) q.push_line(buf);
        q.push_eof();
    }).detach();
}

// An exception out of a request (std::bad_alloc from a large capture, for one) becomes a fatal outcome with an ERR
// line instead of terminating the process silently (Zeus review 01, S2)
template <class F>
static GenOutcome guarded(F&& f) {
    try {
        return f();
    } catch (const std::exception& e) {
        GenOutcome r;
        r.kind = GenOutcome::Kind::Fatal;
        r.error = std::string("engine: ") + e.what();
        return r;
    }
}

int run_serve(Backend& backend, const LoopOptions& opt, LineQueue& in, const LineOut& out) {
    out(protocol::info_line(backend.info()));
    out(protocol::ready_line(opt.max_context));
    std::string line;
    while (in.pop(line)) {
        const protocol::Command c = protocol::parse_command(line);
        switch (c.kind) {
            case CommandKind::Quit:
                return 0;
            case CommandKind::Stop:   // only reachable if a caller bypassed LineQueue; stale between requests
                continue;
            case CommandKind::Vram:
                // fixed expert cache: one ERR line, stay up (Strata's wording; serve logs it and carries on)
                out(protocol::err_line(c.error.empty()
                                           ? "VRAM needs an engine started with --vram-elastic (one NVIDIA GPU, --serve)"
                                           : c.error));
                continue;
            case CommandKind::Pin: {
                // placement never changes between requests in this engine yet, so both states are already true
                const bool on = c.raw == "PIN 1";
                if (c.raw != "PIN 1" && c.raw != "PIN 0") out(protocol::err_line("expected: PIN 0|1"));
                else out(std::string("PIN ") + (on ? "1" : "0") + "\n");
                continue;
            }
            case CommandKind::Score: {
                in.begin_request();
                if (!c.error.empty()) { out(protocol::err_line(c.error)); continue; }
                // refusals Strata makes too, in its wording where it has one
                if (c.score.capture && !opt.score_capture) { out(protocol::err_line("capture: this engine was started without --score-capture")); continue; }
                if (c.score.cvec) { out(protocol::err_line("cvec: no control vector is loaded (start the engine with --control-vector-scaled)")); continue; }
                if (c.score.adapter && *c.score.adapter != "none" && opt.adapter_slots <= 0) {
                    out(protocol::err_line("adapter: this engine was started without --adapter-slots"));
                    continue;
                }
                const int64_t n = (int64_t) c.score.ids.size();
                if (n + 1 + 8 > opt.max_context) {
                    char b[160];
                    std::snprintf(b, sizeof b, "prompt (%lld tokens) + max_new (1) exceeds the context (%lld)", (long long) n,
                                  (long long) opt.max_context);
                    out(protocol::err_line(b));
                    continue;
                }
                bool bad = false;
                for (int64_t t : c.score.ids) bad = bad || t < 0 || t >= backend.n_vocab();
                if (bad) { out(protocol::err_line("a token id is outside the vocabulary")); continue; }
                const auto t0 = std::chrono::steady_clock::now();
                GenOutcome r = guarded([&] { return backend.score(c.score, out, in.stop_flag()); });
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                if (r.kind == GenOutcome::Kind::Done) {
                    char b[160];
                    std::snprintf(b, sizeof b, "DONE score %lld %lld %.1f %s\n", (long long) r.done.generated, (long long) n, ms,
                                  r.done.finish == protocol::Finish::Cancel ? "cancel"
                                  : r.done.finish == protocol::Finish::Nonfinite ? "nonfinite" : "ok");
                    out(b);
                } else {
                    out(protocol::err_line(r.error));
                    if (r.kind == GenOutcome::Kind::Fatal) return 1;
                }
                continue;
            }
            case CommandKind::Adapter:
                if (opt.adapter_slots > 0) backend.adapter(c.raw, out);
                else out(protocol::err_line("adapter: this engine was started without --adapter-slots"));
                continue;
            case CommandKind::Save:
            case CommandKind::Restore:
                out("SERR invalid 0 session files are not supported by this engine yet\n");
                continue;
            case CommandKind::Batch:
                out(protocol::err_line("BGEN: no such free slot (--batch 0) or a bad max_new"));
                continue;
            case CommandKind::Unknown:
                out(protocol::err_line(c.error));
                continue;
            case CommandKind::Gen:
                break;
        }
        in.begin_request();   // a STOP from before this request is stale; one aimed at it while queued applies
        if (!c.error.empty()) { out(protocol::err_line(c.error)); continue; }
        const std::string why = protocol::validate_gen(c.gen, opt.max_context, backend.n_vocab(), opt.vision);
        if (!why.empty()) { out(protocol::err_line(why)); continue; }
        GenOutcome r = guarded([&] { return backend.generate(c.gen, out, in.stop_flag()); });
        switch (r.kind) {
            case GenOutcome::Kind::Done:
                out(protocol::done_line(r.done));
                break;
            case GenOutcome::Kind::Refused:
                out(protocol::err_line(r.error));
                break;
            case GenOutcome::Kind::Fatal:
                out(protocol::err_line(r.error));
                return 1;
        }
    }
    return 0;   // stdin EOF
}

}  // namespace qe::serve
