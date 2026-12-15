// src/engine/journal.hpp - Istos's log ("journal"): JSON Lines files with a total size cap, off by default.
//
// Structured events contain metadata. Optional stderr capture can contain sensitive diagnostics.
//   - with QE_LOG_STDERR=1, every engine stderr line, timestamped (the stderr stream is copied into the journal; Strata still gets it)
//   - structured events: start (binary, model, settings, versions), requests (token counts, timings, finish),
//     refusals and errors, state changes, a system snapshot every 10 s (RAM, the process's memory), hang and crash
//     reports (an unhandled exception's code, module and offset), and anything a module adds with Event.
//
// Files: <dir>\istos-<yyyymmdd-hhmmss>-<pid>-<binary>[-NNN].jsonl, one line per event:
//   {"t":"2026-12-05T17:02:03.123","lv":"info","ev":"request_done","pid":123,...fields}
// A file is closed at QE_LOG_FILE_MIB (64) and the next one opened. The directory is kept under QE_LOG_MAX_GIB
// (3) of journal files in total, oldest first; the open file is never removed.
//
// Switches: QE_LOG=1 enables the journal; QE_LOG_DIR (default <exe folder>\..\logs); QE_LOG_LEVEL
// error|warn|info|debug (default info); QE_LOG_MAX_GIB; QE_LOG_FILE_MIB; QE_LOG_STDERR=1 copies stderr.
//
// Writing never blocks the engine: events go to a bounded queue and a writer thread; when the queue is full the event
// is dropped and counted (reported in the next line written). Lines are flushed to the OS within a second, and at
// once for warnings and errors; flush() before a hard exit.
#pragma once
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace qe::journal {

enum class Level { Error = 0, Warn = 1, Info = 2, Debug = 3 };

/// Opens the journal for this process (reads the switches above). Safe to call once; later calls do nothing.
/// `binary` and `model` name the process in every file name and in the start event.
void init(const std::string& binary, const std::string& model);
/// True when init ran and the journal is writing.
bool on();
/// True when an event at `lv` would be written.
bool enabled(Level lv);
/// Best-effort drain before a hard exit. A blocked writer can lose the last batch.
void flush();
/// Ends the process now with `rc`: an "exit" event, flush(), then TerminateProcess (no DLL teardown to wait on, the
/// same as the hang watch). Use instead of std::_Exit at the end of serving.
[[noreturn]] void exit_now(int rc);
/// The directory in use ("" when off).
std::string dir();

/// One structured event: Event("request_done").i("generated", n).f("tok_s", x).s("finish", "stop").emit();
/// String values are escaped; keep them short and free of user content.
class Event {
public:
    explicit Event(std::string_view name, Level lv = Level::Info);
    Event& i(std::string_view key, int64_t v);
    Event& u(std::string_view key, uint64_t v);
    Event& f(std::string_view key, double v, int decimals = 3);
    Event& b(std::string_view key, bool v);
    Event& s(std::string_view key, std::string_view v);
    Event& raw(std::string_view key, std::string_view json);   // an already-formed JSON value (object, array, ...)
    void emit();
private:
    Level lv_;
    bool live_;
    std::string body_;
};

// Pure helpers (unit-tested): file names and the pruning decision.
std::string file_name(const std::string& stamp, unsigned pid, const std::string& binary, int part);
struct FileInfo { std::string name; uint64_t bytes; int64_t mtime; };
/// Which files to delete, oldest first, so that the journal files total at most `cap_bytes`; `keep` is never chosen.
std::vector<std::string> to_prune(std::vector<FileInfo> files, uint64_t cap_bytes, const std::string& keep);

}  // namespace qe::journal
