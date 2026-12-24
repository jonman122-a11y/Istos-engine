#include "engine/serve_loop.hpp"
#include "engine/resource_control.hpp"
#include "engine/telemetry.hpp"

#include "engine/hang_watch.hpp"

#include <chrono>
#include <exception>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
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
    hang::set_idle(true);   // waiting for a request is not a hang
    const auto has_input = [&] { return !lines_.empty() || eof_; };
    if (idle_step && !cv_.wait_for(lk, std::chrono::milliseconds(1500), has_input)) {
        while (!has_input()) {
            lk.unlock();
            hang::set_idle(false);
            hang::set_phase("preparing CPU prefix");
            const bool more = idle_step();
            hang::set_idle(true);
            lk.lock();
            if (!more) break;
        }
    }
    cv_.wait(lk, has_input);
    hang::set_idle(false);
    hang::set_phase("serving a request");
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
    // QE_SERVE_INPUT=<file>: read the commands from that file instead of stdin (diagnostics: Nsight Systems does not
    // pass stdin on to the profiled process, so a decode trace needs its GEN lines from a file). EOF ends the serve.
    int fd = 0;
    if (const char* f = std::getenv("QE_SERVE_INPUT"); f != nullptr && f[0] != '\0') {
#if defined(_WIN32)
        fd = _open(f, _O_RDONLY | _O_BINARY);
#else
        fd = ::open(f, O_RDONLY);
#endif
        if (fd < 0) { std::fprintf(stderr, "QE_SERVE_INPUT: cannot open %s\n", f); fd = 0; }
    }
#if defined(_WIN32)
    // A text-mode _read ending in CR can issue a second OS read to peek for LF. Keep redirected
    // input one read per call for watchdog accounting. push_line already removes the trailing CR.
    if (fd == 0 && !_isatty(fd)) _setmode(fd, _O_BINARY);
#endif
    std::thread([&q, fd] {
        std::string buf;
        char chunk[65536];
        for (;;) {
#if defined(_WIN32)
            const int n = _read(fd, chunk, (unsigned) sizeof chunk);
#else
            const ssize_t n = ::read(fd, chunk, sizeof chunk);
            if (n < 0 && errno == EINTR) continue;
#endif
            if (n <= 0) break;
            hang::note_aux_read();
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

int run_serve(Backend& backend, const LoopOptions& opt, LineQueue& in, const LineOut& raw_out) {
    // Istos Monitor and the journal (engine/telemetry.hpp; no-ops unless the serve started them): every T line counts
    // one generated token
    resources::Pacer pacer;
    bool generating = false;
    const LineOut out = [&](const std::string& l) {
        if (l.size() > 2 && l[0] == 'T' && l[1] == ' ') telemetry::token();
        raw_out(l);
        hang::note_output();
        if (generating && (l.rfind("T ", 0) == 0 || l.rfind("PP ", 0) == 0) &&
            !in.stop_flag().load(std::memory_order_relaxed)) pacer.progress();
    };
    const protocol::InfoFields info = backend.info();
    telemetry::set_extra([&backend] { return backend.status_json(); });
    telemetry::ready(info);
    out(protocol::info_line(info));
    out(protocol::ready_line(opt.max_context));
    std::string line;
    while (in.pop(line)) {
        const protocol::Command c = protocol::parse_command(line);
        switch (c.kind) {
            case CommandKind::Quit:
                return 0;
            case CommandKind::Reset:
                if (info.cpu_prefix && backend.reset()) out("RESET OK\n");
                else out(protocol::err_line("RESET unavailable"));
                continue;
            case CommandKind::Stop:   // only reachable if a caller bypassed LineQueue; stale between requests
                continue;
            case CommandKind::Vram:
                // fixed expert cache: one ERR line, stay up (Strata's wording; serve logs it and carries on)
                out(protocol::err_line(c.error.empty()
                                           ? "VRAM needs an engine started with --vram-elastic (one NVIDIA GPU, --serve)"
                                           : c.error));
                continue;
            case CommandKind::Pin: {
                // PIN 0 is always true; PIN 1 only when the backend's placement cannot change between requests
                const bool on = c.raw == "PIN 1";
                if (c.raw != "PIN 1" && c.raw != "PIN 0") out(protocol::err_line("expected: PIN 0|1"));
                else if (on && !backend.placement_fixed())
                    out(protocol::err_line("PIN 1: the expert placement adapts between requests in this engine "
                                           "(--adapt-every, QE_LOOKAHEAD or QE_TRELLIS_LRU); it is not pinned"));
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
                telemetry::request_begin("score", n, 0);
                GenOutcome r = guarded([&] { return backend.score(c.score, out, in.stop_flag()); });
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                if (r.kind == GenOutcome::Kind::Done) telemetry::request_done(r.done, ms);
                else telemetry::request_failed(r.kind == GenOutcome::Kind::Fatal, r.error);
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
        // Reject before activating an adapter or relabeling its cached prefix.
        if (opt.dflash2 && protocol::invalid_dflash_threshold(c.gen)) {
            out(protocol::err_line("spec_min_p applies only to MTP, use zero with --dflash2"));
            continue;
        }
        const std::string why = protocol::validate_gen(c.gen, opt.max_context, backend.n_vocab(), opt.vision);
        if (!why.empty()) { out(protocol::err_line(why)); continue; }
        const auto t0 = std::chrono::steady_clock::now();
        telemetry::request_begin("gen", (int64_t) c.gen.ids.size(), c.gen.max_new);
        pacer.begin();
        generating = true;
        GenOutcome r = guarded([&] { return backend.generate(c.gen, out, in.stop_flag()); });
        generating = false;
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        switch (r.kind) {
            case GenOutcome::Kind::Done:
                telemetry::request_done(r.done, ms);
                out(protocol::done_line(r.done));
                break;
            case GenOutcome::Kind::Refused:
                telemetry::request_failed(false, r.error);
                out(protocol::err_line(r.error));
                break;
            case GenOutcome::Kind::Fatal:
                telemetry::request_failed(true, r.error);
                out(protocol::err_line(r.error));
                return 1;
        }
    }
    return 0;   // stdin EOF
}

}  // namespace qe::serve
