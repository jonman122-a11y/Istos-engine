// The resident serve loop: stdin lines in, protocol lines out (ENGINE_PROTOCOL_SPEC.md sections 1-3, M2 subset).
// The model is behind the Backend interface, so the loop's protocol behaviour is unit-tested with a fake backend.
#pragma once
#include <atomic>
#include <cstdint>
#include <utility>
#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <string>

#include "engine/protocol.hpp"

namespace qe::serve {

using protocol::GenRequest;

// Lines for serve: one complete protocol line per call (with its '\n'); the real writer flushes every line.
using LineOut = std::function<void(const std::string&)>;

struct GenOutcome {
    enum class Kind { Done, Refused, Fatal } kind = Kind::Done;
    protocol::DoneFields done;   // Done
    std::string error;           // Refused: "ERR <error>", engine stays up; Fatal: "ERR <error>", then exit 1
};

class Backend {
public:
    virtual ~Backend() = default;
    virtual int64_t n_vocab() const = 0;
    virtual protocol::InfoFields info() const = 0;
    // Explicit foreground-cache wipe, serialized with requests. Only advertised on supporting workers.
    virtual bool reset() { return false; }
    // One request: may emit RESUME, PP and T lines through `out`; checks `stop` between prompt chunks and between
    // decode windows and then ends with finish=cancel. Never prints DONE itself.
    virtual GenOutcome generate(const GenRequest& req, const LineOut& out, const std::atomic<bool>& stop) = 0;
    // ADAPTER LOAD / UNLOAD / LIST: the backend prints the answer lines itself. The default refuses.
    virtual void adapter(const std::string& line, const LineOut& out) {
        (void) line;
        out(protocol::err_line("adapter: this engine was started without --adapter-slots"));
    }
    // One SCORE: emits the SC rows (and heartbeat lines) through `out`; never prints DONE itself. Done carries
    // rows in done.generated and the id count in done.prompt_tokens; finish Cancel after a STOP.
    // The default refuses, for a backend without scoring.
    // The backend's own numbers for Istos Monitor and the journal, as one JSON object (e.g. the expert cache's
    // hits and misses), or "" for none. Called on the serve thread, between and during requests. Numbers only.
    virtual std::string status_json() const { return {}; }
    // Whether the expert placement stays the same between requests. PIN 1 is acknowledged only then; an adapting
    // cache answers ERR instead (Nyx review 01, finding 2: PIN used to be acknowledged without asking). Default: not
    // fixed, so only a backend that states the guarantee acknowledges PIN 1 (Nyx review 03: native DeepSeek, which can
    // replace slots, inherited "fixed").
    virtual bool placement_fixed() const { return false; }
    virtual GenOutcome score(const protocol::ScoreRequest&, const LineOut&, const std::atomic<bool>&) {
        GenOutcome r;
        r.kind = GenOutcome::Kind::Refused;
        r.error = "score: not supported by this engine yet";
        return r;
    }
};

// Where command lines come from. STOP never reaches the queue: whoever reads the input sets the stop flag instead
// (Strata's reader thread does the same), so a STOP is seen while a request runs.
// A STOP targets the latest request line (GEN, GENI, SCORE) received before it (Zeus review 01, S3): if that request
// is running the flag is set now; if it is still queued the STOP waits for it, so "GEN ...\nSTOP\n" in one read
// cancels that GEN and a STOP aimed at a pipelined second request no longer cancels the first. A STOP with no
// request before it, or aimed at one that already finished, is stale.
class LineQueue {
public:
    // Called by the reader for every received line (trailing \r removed by the caller or here).
    void push_line(std::string line);
    void push_eof();
    // Blocks until a line or EOF; false at EOF with no line left.
    bool pop(std::string& line);
    // Set before starting the reader. One optional slice on the serve thread
    // after an idle interval, then check for input before each further slice.
    std::function<bool()> idle_step;
    // At the start of the request just popped: the stop flag is set exactly when a STOP aimed at it has arrived.
    void begin_request();
    std::atomic<bool>& stop_flag() { return stop_; }

private:
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::pair<uint64_t, std::string>> lines_;   // (sequence number, line)
    bool eof_ = false;
    uint64_t pushed_ = 0, last_req_ = 0, running_ = 0, stop_target_ = 0;
    std::atomic<bool> stop_{false};
};

// Starts a detached thread that reads stdin with raw reads (EOF noticed promptly) into `q`.
void start_stdin_reader(LineQueue& q);

struct LoopOptions {
    int64_t max_context = 0;
    bool vision = false;
    int adapter_slots = 0;
    bool score_capture = false;
    bool dflash2 = false;
};

// Prints INFO and READY, then serves until QUIT or EOF (return 0) or a fatal error (return 1).
int run_serve(Backend& backend, const LoopOptions& opt, LineQueue& in, const LineOut& out);

}  // namespace qe::serve
