// Serve-to-engine line protocol: the supported request and response types.
// Pure parsing and formatting, no I/O and no GPU, so every rule here is unit-tested on the CPU.
//
// Semantics follow Strata speed-v2 (78c1fda0, src/program/generate.cpp): an unknown command-line flag is fatal;
// GEN/GENI keys sit between max_new and the ids and unknown keys are skipped; a refusal is one ERR line and the
// engine stays up; a fatal error is an ERR line and a prompt non-zero exit. The four "kill-on-sight" prefixes that
// make serve terminate the engine are only printable through fatal_verify_line().
#pragma once
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace qe::protocol {

// ------------------------------------------------------------------------------------------------ command line
struct EngineArgs {
    bool serve = false;
    std::string pack, native_gguf, ple_gguf, mtp_dir, dflash2_dir, expert_profile;
    std::string native_dense_gguf, native_head_gguf;
    int64_t max_context = 4096;          // Strata's default when --max-context is absent
    std::string kv = "fp16";        // Strata's default
    int64_t expert_cache = -1;           // -1: not given
    int spec = 0;
    int suffix_draft = 3, mtp_max_t = 0, lookup_chain = 0;   // Strata's defaults
    // Strata's verify-window cap (generate.cpp:2733-2741): --spec, two more when the suffix drafter is on and no
    // --mtp-max-t is given, or the lookup chain's length; at most 8. 0 without --spec.
    int verify_window() const;
    double spec_min_p = 0.0;
    double pcie_frac = -1.0;             // < 0: not given (Strata's native-pack default is 0.55)
    int pool_workers = 0;
    // Istos Engine's own: layers whose routed experts come from a trellis requantisation (not a Strata flag)
    std::string trellis_dir;             // --trellis-dir <dir of L<n>-{gate,up,down}.qtrl1e>
    std::vector<int> trellis_layers;     // --trellis-layers 2-18 or 2,3,10-12
    int64_t short_read = 64;             // --short-read N: a prompt part shorter than N tokens is read in windows
    int adapt_every = 0, adapt_swaps = 0;   // --adapt-every N: the expert cache follows the traffic (0: fixed)
    double adapt_decay = 0.97;
    // when an expert moves in: --adapt-min-use (the engine's own) uses, and --adapt-min-gain more than the one it replaces
    double adapt_min_use = 2.0, adapt_min_gain = 1.5;
    double resident_budget_gib = 0.0;
    bool vision = false;
    bool mmap_experts = false;
    int adapter_slots = 0;
    bool score_capture = false;
    int batch = 0;
    bool vram_elastic = false;
    int64_t vram_reserve_mib = 700;
    // Strata's conversation-cache flags, accepted and named, not applied (engine/effective_settings.cpp). -1: not given,
    // so an explicit 0 is named too (Nyx review 03: it looked like an omitted flag while six checkpoints stayed on)
    int64_t conversation_cache_mib = -1, conversation_cache_slots = -1, conversation_cache_min_tokens = -1;
    // Every accepted flag the engine does not act on yet (reported on stderr at start, never on stdout).
    std::vector<std::string> ignored;
    // Istos Engine's own flags (not Strata's): --mode canonical|fast.
    std::string mode = "fast";
};

struct ArgsResult {
    bool ok = false;
    int exit_code = 0;          // when !ok: 2 like Strata (unknown flag, missing value, bad number)
    std::string error;          // for stderr
    EngineArgs args;
};

// argv excludes the program name. Accepts every flag Strata speed-v2 accepts (strata_flags.inc).
ArgsResult parse_engine_args(const std::vector<std::string>& argv);
// Number of values a Strata flag takes, or nullopt for a flag Strata does not know.
std::optional<int> strata_flag_arity(std::string_view flag);

// ------------------------------------------------------------------------------------------------ commands
enum class CommandKind { Gen, Stop, Quit, Vram, Score, Pin, Adapter, Save, Restore, Batch, Unknown, Reset };

struct GenRequest {
    bool image = false;                  // GENI
    int64_t max_new = 0;
    float temperature = 0.0f, top_p = 1.0f, min_p = 0.0f;
    int top_k = 20;                      // Strata's default when absent
    int penalty_last_n = 0;
    float penalty_repeat = 1.0f, penalty_freq = 0.0f, penalty_present = 0.0f;
    uint64_t seed = 0;
    std::optional<double> pcie_frac, spec_min_p;
    int aux_cpus = -1;
    int ckpt = 1;
    int64_t pin = 0;
    int cvec = 1;
    std::optional<std::string> logit_bias, adapter, cvec_scale, cvec_layers;
    std::vector<uint64_t> img_keys;
    std::string embeddings_path;         // GENI
    std::vector<int64_t> ids;
    bool sampled() const { return temperature > 0.0f; }
};

inline bool invalid_dflash_threshold(const GenRequest& req) { return req.spec_min_p.value_or(0.0) > 0; }

// SCORE key=val... <ids> (ENGINE_PROTOCOL_SPEC.md 4.1). Unknown keys are refused, unlike GEN.
struct ScoreRequest {
    int64_t from = 1;                    // first scored index (the row after ids[0..from-1])
    int topk = 0;                        // 0..64
    std::vector<int32_t> cands;          // at most 64
    std::optional<std::string> adapter;  // an id or "none"
    bool det = false;
    bool capture = false;                // cap= given
    bool cap_all = false, cap_res = true, cap_mid = false, cap_router = false;
    std::vector<int> cap_layers;         // ascending
    int64_t cap_from = -1, cap_to = -1;  // defaults: from-1 and n-1
    std::string cap_file;                // decoded path
    bool cvec = false;                   // any cvec*= key (not supported yet)
    std::vector<int64_t> ids;
};

struct Command {
    CommandKind kind = CommandKind::Unknown;
    GenRequest gen;                      // Gen
    ScoreRequest score;                  // Score
    std::optional<int64_t> vram_reserve; // Vram (absent: the start-up reserve)
    std::string raw;                     // the line as received (trailing \r removed)
    std::string error;                   // non-empty: refuse with "ERR <error>", stay up
};

// One line from serve (without the newline). Never throws.
Command parse_command(std::string_view line);

// Strata's id list: commas or spaces between ids, each an int32 >= 0, at least one.
bool parse_id_list(std::string_view text, std::vector<int64_t>& out, std::string& err);

// Strata's logit_bias=id:value,... (core/logit_bias.hpp): ids unique and inside the vocabulary, values -100..100,
// -100 a hard ban (-inf). `out` is one float per vocabulary entry.
bool parse_logit_bias(const std::string& text, int64_t vocab, std::vector<float>& out, std::string& error);

// Request checks that need engine facts (Strata's order and wording). Empty string: accepted.
std::string validate_gen(const GenRequest& g, int64_t max_context, int64_t n_vocab, bool vision);

// ------------------------------------------------------------------------------------------------ output lines
// Each returns one line including the trailing '\n'.
struct InfoFields {
    int64_t context = 0;
    std::string kv;
    int64_t expert_slots = 0, expert_cache_mib = 0, vram_free_mib = 0, arena_mib = 0;
    int spec = 0, mtp_max = 0, pool_workers = 0;
    double pcie_frac = 0.0, spec_min_p = 0.0;
    int64_t conversation_cache_mib = 0, conversation_cache_slots = 0, conversation_cache_min_free_mib = 0,
            conversation_cache_min_tokens = 0;
    bool logit_bias = false;             // INFO logit_bias=1 only once the engine applies biases
    std::string mode = "fast";
    std::string engine;                  // version string
    bool cpu_prefix = false;
};
std::string info_line(const InfoFields& f);
std::string ready_line(int64_t max_context);         // "READY <ctx> stop"
std::string token_line(int64_t id);                  // "T <id>"
std::string pp_line(int64_t done, int64_t total, double ms, double tok_s);
std::string resume_line(int64_t reused);

enum class Finish { Stop, Length, Cancel, Nonfinite };
const char* finish_name(Finish f);
struct DoneFields {
    int64_t generated = 0, prompt_tokens = 0;
    double prompt_ms = 0.0, decode_ms = 0.0;
    Finish finish = Finish::Stop;
    int64_t drafts_accepted = 0, drafts_offered = 0, reused = 0;
};
std::string done_line(const DoneFields& d);          // the first 9 fields (serve reads 1-5, uses 9)

// A refusal or ordinary error: "ERR <msg>". A message that would start like one of serve's kill-on-sight prefixes
// is rewritten so that it cannot (serve would otherwise terminate a healthy engine).
std::string err_line(std::string_view msg);
// The only way to print a kill-on-sight line: the engine really is unusable and exits right after.
enum class FatalVerify { TimedOut, EarlierWindow };
std::string fatal_verify_line(FatalVerify kind, int layer);
// True when serve would treat `line` as fatal (serve/server.py FATAL_PREFIXES).
bool is_kill_on_sight(std::string_view line);

constexpr int64_t kImagePadToken = 248056;

}  // namespace qe::protocol
