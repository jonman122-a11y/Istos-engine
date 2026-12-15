// src/engine/telemetry.hpp - what a serving engine tells Istos Monitor and the journal about itself.
//
// Status: a small shared-memory block, "Local\IstosStatus-<pid>" (64 KiB), for local monitoring:
//   offset 0: u32 magic 0x53545349 ("ISTS"), 4: u32 version (1), 8: u64 sequence (odd while being written),
//   16: u32 length, 20: that many bytes of JSON:
//   {"v":1,"binary":..,"model":..,"engine":..,"context":..,"kv":..,"state":"loading|idle|prompt|decode|score",
//    "state_s":..,"req":{"kind","prompt_tokens","max_new","generated","tok_s","ttft_ms"},
//    "totals":{"requests","generated","prompt_tokens","refused","errors"},"recent":[last 20 finished requests],
//    "cache":{the backend's own numbers},"journal":dir}
// Numbers only: never prompt or answer text, never token ids.
//
// Journal: request_done (info), refused (warn), fatal (error), and a "sys" snapshot every 10 s (RAM, the process's
// memory, state, the backend's numbers). The serve loop calls these; a backend adds its numbers with set_extra.
// Everything is a no-op until start() ran (unit tests of the serve loop do not start it).
#pragma once
#include <cstdint>
#include <functional>
#include <string>

#include "engine/protocol.hpp"

namespace qe::telemetry {

/// Opens the journal and the status block. `model` is the area name. Call once, before the model loads.
void start(const std::string& model);
/// The backend's INFO fields, when the model has loaded (the serve loop calls it before READY).
void ready(const protocol::InfoFields& info);
/// The backend's own numbers as a JSON object (e.g. the expert cache); called on the serve thread only.
void set_extra(std::function<std::string()> f);

void request_begin(const char* kind, int64_t prompt_tokens, int64_t max_new);
/// One generated token went out (a T line). Cheap; refreshes the status at most every 0.25 s.
void token();
/// The request ended with DONE (`total_ms` from request_begin) or with an ERR line.
void request_done(const protocol::DoneFields& d, double total_ms);
void request_failed(bool fatal, const std::string& error);

/// The tokens-per-second of a finished request (0 when nothing was decoded).
double decode_rate(const protocol::DoneFields& d);

}  // namespace qe::telemetry
