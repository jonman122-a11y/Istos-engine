// The model behind the serve loop: GEN (greedy or sampled, logit bias), GENI (pictures), SCORE with residual
// capture, residual adapters, MTP drafts (and DFlash 2 in the Qwen4 build), the batched prompt path, and prefix
// reuse with conversation checkpoints. See docs/MODEL_AREAS.md for runtime settings.
//
// Startup values are resolved once (engine/effective_settings.hpp) and so is placement (engine/strata_residency.hpp,
// Strata's pinned ranking, with no tail skip unless STRATA_ROUTE_TAIL_SKIP asks for one). A request this backend
// cannot serve (control vectors, an unknown adapter) is refused, and serve stays up.
#include "engine/model_backend.hpp"

#include <algorithm>
#include <chrono>
#include <cctype>
#include <cmath>
#include <functional>
#include <memory>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "engine/checkpoint_policy.hpp"
#include "engine/effective_settings.hpp"
#include "engine/strata_residency.hpp"
#include "hooks/adapter_file.hpp"
#include "hooks/capture.hpp"
#include "hooks/image_rows.hpp"
#include "hooks/score.hpp"
#include "model/flash_next.hpp"
#include "model/layer_replay.hpp"
#include "strata/artifact/gguf_split.hpp"
#include "strata/kernels/native_router.hpp"

namespace qe {


namespace {

constexpr int32_t kEos[] = {248044, 248046};
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

class ModelBackend final : public serve::Backend {
public:
    std::unique_ptr<model::FlashNextModel> model;
    std::unique_ptr<model::GpuLayerReplay> replay;
    protocol::EngineArgs args;
    int64_t n_gpu = 0, n_ram = 0;
    bool fixed_placement = true;   // set at open: see placement_fixed()
    std::vector<float> logits;
    int window = 6;   // Strata's verify-window cap for these arguments (EngineArgs::verify_window)

    // Nothing moves experts between requests when every expert has its own VRAM slot, or when nothing adapts the
    // cache: no --adapt-every, no QE_LOOKAHEAD demand reads, no QE_TRELLIS_LRU admissions, no QE_RAM_ADAPT host-store
    // moves (serve_loop.hpp: PIN 1).
    bool placement_fixed() const override { return fixed_placement; }
    struct Adapter { int handle; int rank; int layer; float scale; uint64_t key; std::string path; };
    std::vector<std::pair<std::string, Adapter>> adapters;   // in load order
    std::string active;                                      // the id last activated ("" = none)
    std::vector<int> cap_layers;                             // the running SCORE's capture
    std::vector<std::vector<float>> cap_data;                // the residuals, where they are asked for
    hooks::RouterRows cap_routes;                            // the router's choices, where they are
    std::vector<std::vector<float>> cap_mid_data;            // and the residual between mixer and experts
    bool cap_res = false, cap_mid = false, cap_router = false;   // which of these
    int64_t cap_lo = 0, cap_hi = 0;
    int64_t cap_base = -1;   // the position of cap_data's first row (the first captured window's start)
    bool capturing = false;
    std::vector<int32_t> session;                            // the tokens the model state has consumed (live session)
    std::string session_adapter;
    int64_t short_read = 64;                                 // --short-read
    int64_t prompt_min = 96;
    bool score_prefix = false;   // QE_SCORE_PREFIX_BATCHED=1: a SCORE reads its unscored prefix in batched chunks (not det)
    std::string dump_state;      // QE_DUMP_STATE=<path prefix>: diagnostic; the state after a SCORE's prefix to a file
    // Diagnostic (QE_DUMP_STATE): the running state and the K/V cells [0, p) after position p, as save_state copies them,
    // to <prefix>-<p>.bin, with the piece sizes in <prefix>-<p>.json (running pieces in order, then the cells' pieces).
    // For comparing the batched prompt path's hand-off with a windows read of the same prefix. Never on by default.
    void dump_state_at(int64_t p) {
        if (dump_state.empty()) return;
        model::StateSnapshot snap;
        std::string e;
        if (!replay->save_state(snap, e, 0, p)) { std::fprintf(stderr, "dump state: %s\n", e.c_str()); return; }
        const std::string base = dump_state + "-" + std::to_string(p);
        if (std::FILE* f = std::fopen((base + ".bin").c_str(), "wb")) {
            std::fwrite(snap.host, 1, snap.bytes, f);
            std::fclose(f);
        }
        if (std::FILE* f = std::fopen((base + ".json").c_str(), "wb")) {
            std::string j = "{\"position\":" + std::to_string(p) + ",\"state_bytes\":" + std::to_string(snap.state) +
                            ",\"bytes\":" + std::to_string(snap.bytes) + ",\"ple_prev\":[" + std::to_string(snap.ple_prev[0]) + "," +
                            std::to_string(snap.ple_prev[1]) + "],\"running\":[";
            bool first = true;
            for (size_t sz : replay->piece_sizes(false)) { j += (first ? "" : ",") + std::to_string(sz); first = false; }
            j += "],\"cells\":[";
            first = true;
            for (size_t sz : replay->piece_sizes(true, 0, p)) { j += (first ? "" : ",") + std::to_string(sz); first = false; }
            j += "]}\n";
            std::fwrite(j.data(), 1, j.size(), f);
            std::fclose(f);
        }
        std::fprintf(stderr, "dump state: %s.bin (%zu bytes)\n", base.c_str(), snap.bytes);
    }
    int mtp_spec = 0;                                        // --spec with --mtp: the drafted window's cap
    double mtp_min_p = 0.0;                                  // --spec-min-p
    int64_t max_context = 0;
    bool positions_identity = true;                          // the M-RoPE table holds t = h = w = cell
    // Conversation checkpoints (Strata's conversation cache): the app sends the whole conversation again with every
    // request, without the reasoning it generated, so the live session is rarely a prefix of the next prompt and
    // everything used to be read again from token 0. A checkpoint is the running state (model::StateSnapshot) after
    // `p` prompt tokens: good for a later prompt that starts with the same p tokens while the K/V cells below p hold
    // them (`cells`: the tokens the cells hold now, read or generated, under `cells_tag`, the adapter).
    // - The root: where the first message after the system part starts (the second <|im_start|>, QE_CONV_ROOT_TOKEN):
    //   the system prompt and tools every conversation shares; kept before the rest, so a new conversation starts
    //   there.
    // - The end of every prompt read: the next turn or tool step of that conversation continues there. Its cells
    //   from the root on are parked with it (up to QE_CONV_PARK_CELLS, default 32768), so the conversation can also
    //   continue after another one used the cells past the root (a background request, a second chat).
    // QE_CONV_CHECKPOINTS: how many (default 6, 0 = off); QE_CONV_CACHE_MIB: their pinned host memory in all (default
    // 3072); QE_CONV_CHECKPOINT_MIN: the shortest prefix worth one (default 512 tokens).
    struct Ckpt {
        int64_t p = 0;
        std::vector<int32_t> toks;   // the p tokens it was taken after
        std::string tag;
        model::StateSnapshot snap;   // snap.kv_from < snap.kv_to: parked cells
        uint64_t used = 0;
        bool root = false;
        int64_t needs() const { return snap.kv_to > snap.kv_from ? snap.kv_from : p; }   // cells that must still hold toks
    };
    std::vector<Ckpt> ckpts;
    effective::Settings eff;   // the values below come from it at open (effective_settings.hpp)
    size_t ckpt_max = 6;
    int64_t ckpt_min = 512, park_cells = 32768, root_token = 248045;
    size_t cache_bytes = (size_t) 3072 << 20;
    uint64_t ckpt_clock = 0;
    std::vector<int32_t> cells;
    std::string cells_tag;
    std::vector<int64_t> save_at;   // the running read's checkpoint positions
    int64_t save_root = -1, park_from = -1;

    void drop_ckpts() { ckpts.clear(); cells.clear(); }
    int64_t root_of(const std::vector<int32_t>& ids) const {   // the start of the first message after the system part
        int seen = 0;
        for (size_t i = 0; i < ids.size(); ++i)
            if (ids[i] == root_token && ++seen == 2) return (int64_t) i;
        return -1;
    }
    bool ckpt_valid(const Ckpt& c, const std::vector<int32_t>& ids) const {
        const size_t q = (size_t) c.p, a = (size_t) c.needs();
        return c.tag == cells_tag && c.tag == active && ids.size() > q && cells.size() >= a &&
               std::equal(c.toks.begin(), c.toks.end(), ids.begin()) &&
               std::equal(c.toks.begin(), c.toks.begin() + (long) a, cells.begin());
    }
    void save_ckpt(int64_t p, const std::vector<int32_t>& ids) {
        if (ckpt_max == 0 || p <= 0 || p >= (int64_t) ids.size()) return;
        const bool root = p == save_root;
        const int64_t from = (!root && park_from >= 0 && park_from < p && p - park_from <= park_cells) ? park_from : p;
        for (Ckpt& c : ckpts)
            if (c.p == p && c.tag == active && c.needs() <= from && std::equal(c.toks.begin(), c.toks.end(), ids.begin())) {
                c.used = ++ckpt_clock;
                c.root = c.root || root;
                return;
            }
        Ckpt c;
        if (!engine::make_checkpoint_room(ckpts, c, ckpt_max, cache_bytes,
                                          replay->state_bytes(), replay->kv_bytes(from, p))) return;
        const auto t = Clock::now();
        std::string e;
        if (!replay->save_state(c.snap, e, from, p)) {
            std::fprintf(stderr, "istos: checkpoint at %lld not saved: %s\n", (long long) p, e.c_str());
            return;
        }
        c.p = p;
        c.toks.assign(ids.begin(), ids.begin() + p);
        c.tag = active;
        c.used = ++ckpt_clock;
        c.root = root;
        std::fprintf(stderr, "istos: checkpoint saved at %lld%s, cells parked from %lld (%.1f ms, %.0f MiB); %zu kept\n",
                     (long long) p, root ? " (root)" : "", (long long) c.needs(), ms_since(t), c.snap.bytes / 1048576.0, ckpts.size() + 1);
        ckpts.push_back(std::move(c));
    }
    int64_t next_save(int64_t after, int64_t limit) const {
        for (int64_t q : save_at)
            if (q > after && q < limit) limit = q;
        return limit;
    }
    void maybe_save(int64_t p, const std::vector<int32_t>& ids) {
        if (std::find(save_at.begin(), save_at.end(), p) != save_at.end()) save_ckpt(p, ids);
    }

    const Adapter* find(const std::string& id) const {
        for (const auto& [k, v] : adapters)
            if (k == id) return &v;
        return nullptr;
    }
    // The request's adapter (absent or "none": none). False with Strata's wording for an unknown id.
    bool use_adapter(const std::optional<std::string>& want, std::string& err) {
        const std::string id = want && *want != "none" ? *want : std::string();
        const Adapter* a = id.empty() ? nullptr : find(id);
        if (!id.empty() && a == nullptr) { err = "adapter: unknown id " + id; return false; }
        if (!replay->adapter_activate(a ? a->handle : -1, err)) return false;
        active = id;
        return true;
    }

    // ADAPTER LOAD <id> <scale> <path> | UNLOAD <id> | LIST (ENGINE_PROTOCOL_SPEC.md 4.3)
    void adapter(const std::string& line, const serve::LineOut& out) override {
        auto fail = [&](const std::string& m) { out(protocol::err_line("adapter: " + m)); };
        auto valid_id = [](const std::string& id) {
            if (id.empty() || id.size() > 64 || id[0] == '.' || id == "none") return false;
            for (char ch : id)
                if (!(std::isalnum((unsigned char) ch) || ch == '.' || ch == '_' || ch == '-')) return false;
            return true;
        };
        if (line == "ADAPTER LIST") {
            for (const auto& [id, a] : adapters) {
                char b[160];
                std::snprintf(b, sizeof b, "ADAPTER %s %d %.9g %016llx ", id.c_str(), a.rank, (double) a.scale, (unsigned long long) a.key);
                out(std::string(b) + a.path + "\n");
            }
            out("ADAPTERS " + std::to_string(adapters.size()) + " " + std::to_string(args.adapter_slots) + "\n");
            return;
        }
        if (line.rfind("ADAPTER UNLOAD ", 0) == 0) {
            const std::string id = line.substr(15);
            for (size_t i = 0; i < adapters.size(); ++i)
                if (adapters[i].first == id) {
                    replay->adapter_free(adapters[i].second.handle);
                    engine::forget_adapter_checkpoints(id, ckpts, session, session_adapter, cells, cells_tag);
                    if (active == id) active.clear();
                    adapters.erase(adapters.begin() + (long long) i);
                    out("ADAPTER OK " + id + " unloaded\n");
                    return;
                }
            return fail("unknown id " + id);
        }
        if (line.rfind("ADAPTER LOAD ", 0) != 0) return fail("expected ADAPTER LOAD <id> <scale> <path>, UNLOAD <id> or LIST");
        const size_t s1 = line.find(' ', 13), s2 = s1 == std::string::npos ? s1 : line.find(' ', s1 + 1);
        if (s2 == std::string::npos) return fail("expected ADAPTER LOAD <id> <scale> <path>");
        const std::string id = line.substr(13, s1 - 13), scale_text = line.substr(s1 + 1, s2 - s1 - 1), path = line.substr(s2 + 1);
        char* end = nullptr;
        const float scale = std::strtof(scale_text.c_str(), &end);
        if (!valid_id(id)) return fail("the id must be 1-64 of [A-Za-z0-9._-], not starting with '.', not 'none'");
        if (end == scale_text.c_str() || *end != '\0' || !std::isfinite(scale) || std::fabs(scale) > 10000.0f)
            return fail("the scale must be a finite number within 10000");
        if (find(id) != nullptr) return fail("the id " + id + " is already loaded");
        if ((int) adapters.size() >= args.adapter_slots) return fail("every adapter slot is in use");
        hooks::AdapterFile f;
        std::string err;
        const auto& g = model->geometry();
        if (!hooks::read_adapter_file(path, g.hc * g.n_embd, g.n_layers, f, err)) return fail(err);
        const int handle = replay->adapter_upload(f.a, f.b, f.n, f.rank, f.layer, f.alpha * scale, err);
        if (handle < 0) return fail(err);
        adapters.push_back({id, Adapter{handle, f.rank, f.layer, scale, f.key, path}});
        char b[160];
        std::snprintf(b, sizeof b, "ADAPTER OK %s %d %016llx\n", id.c_str(), f.rank, (unsigned long long) f.key);
        out(b);
    }

    int64_t n_vocab() const override { return replay->n_vocab(); }

    protocol::InfoFields info() const override {
        protocol::InfoFields f;
        f.context = args.max_context;
        f.kv = replay->kv_encoding();   // the allocated cache, including experimental packed layouts
        if (eff.conv.checkpoints > 0) {
            f.conversation_cache_slots = (int64_t) eff.conv.checkpoints;
            f.conversation_cache_mib = eff.conv.cache_mib;
            f.conversation_cache_min_tokens = eff.conv.min_tokens;
        }
        f.expert_slots = n_gpu;
        f.spec = args.spec;
        f.pool_workers = args.pool_workers;
        f.pcie_frac = args.pcie_frac < 0 ? 0.55 : args.pcie_frac;
        f.spec_min_p = args.spec_min_p;
        f.logit_bias = true;
        f.mode = "canonical";
        f.engine = "istos-0.0.1";
        return f;
    }

    // Reads ids[0..n) from position 0 in windows; the logits of the last position are left in `last`.
    // Returns false on an engine error; `cancelled` when a STOP arrived between windows.
    bool read(const std::vector<int32_t>& ids, int64_t n, const serve::LineOut* out, const std::atomic<bool>& stop,
              std::vector<float>& last, int64_t& read_n, bool& cancelled, std::string& err,
              const std::function<void(int64_t, int, const float*)>& on_window = {}, int64_t first_window_at = 0,
              int64_t start = 0, const std::vector<const float*>* embd_rows = nullptr, bool mtp_fill = false,
              bool batched = false) {
        const int64_t V = n_vocab();
        const auto t0 = Clock::now();
        cancelled = false;
        read_n = 0;
        if (!replay->keep_routing(capturing && cap_router, err)) return false;
        if (start == 0) {
            session.clear();
            cells.clear();
            if (!replay->reset(err)) return false;
        }
        cells.resize((size_t) start);
        cells_tag = active;
        int64_t p_from = start;
        // The batched prompt path for a long enough stretch (as Strata: --short-read): everything up to
        // first_window_at in chunks, the rest in windows. Not for picture rows, nor an adapter when QE_ADAPTER_PROMPT=0
        // (prompt_chunk_max() is 0 then), and never the scored part of a SCORE. A SCORE's capture is safe beside it:
        // the chunks end at first_window_at = from - 1, and a capture starts there or later (capfrom >= from - 1).
        // A chunk costs about a second whatever its size (it feeds most of a layer's experts to the GPU), so a
        // short stretch is cheaper in windows: at least prompt_min tokens (QE_PROMPT_MIN, default 96).
        const char* single_env = std::getenv("QE_DFLASH2_DIAG_SINGLE");
        const bool single_prompt = replay->dflash2_ready() && std::getenv("QE_DFLASH2_DIAG_AT") &&
                                   single_env && std::strcmp(single_env, "1") == 0;
        if (batched && !single_prompt && (!capturing || cap_lo >= first_window_at) && embd_rows == nullptr && first_window_at - start >= std::max(short_read, prompt_min)) {
            const int64_t cmax = replay->prompt_begin(first_window_at - start, err, start);
            if (cmax < 0) return false;
            struct EndRead {
                model::GpuLayerReplay* r; bool done = false;
                ~EndRead() { if (!done) { std::string e; r->prompt_end(e); } }
            } end_read{replay.get()};
            while (cmax > 0 && p_from < first_window_at) {
                if (stop.load()) {   // the loan back now: a failed restore is fatal here too (Zeus review 01, Z2)
                    end_read.done = true;
                    if (!replay->prompt_end(err)) return false;
                    cancelled = true;
                    return true;
                }
                const int T = (int) std::min<int64_t>(cmax, next_save(p_from, first_window_at) - p_from);
                const int64_t rest_from = p_from + T;
                const int follow = rest_from < first_window_at ? (int) std::min<int64_t>(cmax, next_save(rest_from, first_window_at) - rest_from) : 0;
                if (!replay->prompt_chunk(ids.data() + p_from, ids.data() + p_from + 1, p_from, T, err, follow)) return false;
                session.insert(session.end(), ids.begin() + p_from, ids.begin() + p_from + T);
                cells.insert(cells.end(), ids.begin() + p_from, ids.begin() + p_from + T);
                p_from += T;
                maybe_save(p_from, ids);
                read_n = p_from;
                if (out != nullptr) {
                    const double ms = ms_since(t0);
                    (*out)(protocol::pp_line(p_from, n, ms, ms > 0 ? (double) (p_from - start) * 1000.0 / ms : 0.0));
                }
            }
            end_read.done = true;   // the cache's loan back before the windows (a failure is fatal: the cache is short)
            if (!replay->prompt_end(err)) return false;
        }
        bool dumped = false;
        if (capturing && first_window_at > start && p_from == first_window_at) { dump_state_at(p_from); dumped = true; }
        for (int64_t p = p_from; p < n;) {
            if (stop.load()) { cancelled = true; return true; }
            if (capturing && !dumped && p == first_window_at && p > start) { dump_state_at(p); dumped = true; }
            // windows of window, re-aligned at first_window_at (SCORE: the scored part starts its own windows)
            const int64_t limit = next_save(p, p < first_window_at ? first_window_at : n);
            const int T = (int) std::min<int64_t>(single_prompt && p < first_window_at ? 1 : window, limit - p);
            // only windows that meet [cap_lo, cap_hi) keep rows (Zeus review 01, S2: every window from position 0
            // used to, about 2 MiB a position with cap=all); the windows are consecutive, so the rows are too
            const bool cap_this = capturing && p + T > cap_lo && p < cap_hi;
            if (cap_this && cap_base < 0) cap_base = p;
            if (!replay->forward_window(ids.data() + p, p, T, logits.data(), cap_layers, cap_this && (cap_res || cap_mid) ? &cap_data : nullptr, err,
                                        embd_rows ? embd_rows->data() + p : nullptr, cap_this && cap_mid ? &cap_mid_data : nullptr))
                return false;
            if (cap_this && cap_router) {
                const model::StepRouting r = replay->routing();
                cap_routes.add(r.ids, r.weights, T, T);
            }
            // the draft layer's cells: row t pairs the final residual at p + t with the token at p + t + 1 (the
            // prompt's last cell has no next token yet: the first draft round catches it up)
            if (mtp_fill && p + T < (int64_t) ids.size() && !replay->mtp_prefill(T, ids.data() + p + 1, p, err)) return false;
            if (on_window) on_window(p, T, logits.data());
            session.insert(session.end(), ids.begin() + p, ids.begin() + p + T);   // what the state has consumed
            cells.insert(cells.end(), ids.begin() + p, ids.begin() + p + T);
            p += T;
            maybe_save(p, ids);
            read_n = p;
            if (p == n) last.assign(logits.begin() + (size_t) (T - 1) * (size_t) V, logits.begin() + (size_t) T * (size_t) V);
            if (out != nullptr && (p == n || ((p - start) / window) % 16 == 0)) {
                const double ms = ms_since(t0);
                (*out)(protocol::pp_line(p, n, ms, ms > 0 ? (double) (p - start) * 1000.0 / ms : 0.0));
            }
        }
        return true;
    }

    serve::GenOutcome generate(const serve::GenRequest& req, const serve::LineOut& out, const std::atomic<bool>& stop) override {
        serve::GenOutcome r;
        auto refuse = [&](const char* m) { r.kind = serve::GenOutcome::Kind::Refused; r.error = m; return r; };
        const bool dflash = replay->dflash2_ready();
        if (dflash && protocol::invalid_dflash_threshold(req))
            return refuse("spec_min_p applies only to MTP, use zero with --dflash2");
        // GENI (ENGINE_PROTOCOL_SPEC.md 2.2): the encoder's rows replace the <|image_pad|> embeddings, and every
        // cell gets its M-RoPE position (hooks/image_rows.hpp)
        hooks::ImagePlan img;
        std::vector<const float*> row_ptr;
        if (req.image) {
            std::string ve, pe;
            if (!hooks::plan_image_prompt(req.ids, req.embeddings_path, (int64_t) model->geometry().n_embd,
                                          replay->position_cells(), protocol::kImagePadToken, img, ve) ||
                (!replay->set_cell_positions(&img.thw, pe) && !(ve = "the image position upload failed").empty())) {
                r.kind = serve::GenOutcome::Kind::Refused;
                r.error = ve;
                return r;
            }
            row_ptr.assign(req.ids.size(), nullptr);
            for (size_t t = 0; t < req.ids.size(); ++t)
                if (img.row_of[t] >= 0) row_ptr[t] = img.rows.data() + img.row_of[t];
            session.clear();            // a picture request is always read from token 0 and not continued
            positions_identity = false;
        } else if (!positions_identity) {
            std::string pe;             // the table back to the identity for a text request
            if (!replay->set_cell_positions(nullptr, pe)) { r.kind = serve::GenOutcome::Kind::Fatal; r.error = pe; return r; }
            positions_identity = true;
            session.clear();
        }
        std::vector<float> bias;
        if (req.logit_bias) {
            std::string be;
            if (!protocol::parse_logit_bias(*req.logit_bias, n_vocab(), bias, be)) {
                r.kind = serve::GenOutcome::Kind::Refused;
                r.error = "logit_bias: " + be;
                return r;
            }
        }
        // Strata's per-request sampling (generate.cpp:12393-12405): greedy when temperature is absent; a request
        // without a seed draws one from the clock
        model::PickSpec spec;
        spec.greedy = req.temperature <= 0.0f;
        spec.temperature = req.temperature;
        spec.top_p = req.top_p;
        spec.top_k = req.top_k;
        spec.min_p = req.min_p;
        spec.penalty_last_n = req.penalty_last_n;
        spec.penalty_repeat = req.penalty_repeat;
        spec.penalty_freq = req.penalty_freq;
        spec.penalty_present = req.penalty_present;
        spec.seed = req.seed ? req.seed : (uint64_t) Clock::now().time_since_epoch().count();
        spec.logit_bias = bias.empty() ? nullptr : &bias;
        const bool plain_greedy = spec.greedy && bias.empty() && std::min(spec.penalty_last_n, 4096) <= 0;
        {
            std::string ae;
            if (!use_adapter(req.adapter, ae)) {
                r.kind = serve::GenOutcome::Kind::Refused;
                r.error = ae;
                return r;
            }
        }
        if (req.cvec_scale || req.cvec_layers) return refuse("cvec: no control vector is loaded (start the engine with --control-vector-scaled)");
        const int64_t V = n_vocab();
        std::vector<int32_t> ids(req.ids.begin(), req.ids.end());
        const int64_t n = (int64_t) ids.size();
        std::vector<float> last;
        int64_t read_n = 0;
        bool cancelled = false;
        std::string err;
        const auto t0 = Clock::now();
        // Strata reads the first n-1 prompt tokens in windows and feeds the last one alone, as the first decode
        // window (generate.cpp:12643: `consumed` is ids[0..n-2], the window starts with ids[n-1])
        // Prefix reuse (the live session only): when everything the state has consumed is a prefix of this prompt,
        // under the same adapter, the read resumes there. At most n-1 tokens are reused: the last prompt token is
        // always fed. Anything else starts from token 0.
        int64_t start = 0;
        if (!replay->mtp_ring_active() && !session.empty() && session_adapter == active && (int64_t) session.size() <= n - 1 &&
            std::equal(session.begin(), session.end(), ids.begin()))
            start = (int64_t) session.size();
        session_adapter = active;
        const engine::GenerationCheckpoints checkpoints(session, req.image, req.ckpt, ckpt_max);
        save_at.clear();
        save_root = park_from = -1;
        if (checkpoints.use_cache) {
            // the deepest checkpoint this prompt continues, when it is deeper than the live session
            Ckpt* best = nullptr;
            for (Ckpt& c : ckpts)
                if (c.p > start && c.p <= n - 1 && ckpt_valid(c, ids) && (best == nullptr || c.p > best->p)) best = &c;
            if (best != nullptr) {
                const auto tr = Clock::now();
                if (!replay->load_state(best->snap, err)) {
                    drop_ckpts();
                    session.clear();
                    r.kind = serve::GenOutcome::Kind::Fatal;
                    r.error = err;
                    return r;
                }
                best->used = ++ckpt_clock;
                session.assign(best->toks.begin(), best->toks.end());
                cells.resize((size_t) best->needs());
                cells.insert(cells.end(), best->toks.begin() + best->needs(), best->toks.end());
                start = best->p;
                std::fprintf(stderr, "istos: checkpoint restored at %lld of %lld, cells from %lld (%.1f ms)\n", (long long) start,
                             (long long) n, (long long) best->needs(), ms_since(tr));
            }
        }
        if (checkpoints.may_save()) {
            const int64_t root = root_of(ids);
            if (root >= ckpt_min && root < n - 1) {
                park_from = root;
                bool have = false;
                for (const Ckpt& c : ckpts) have = have || (c.p == root && ckpt_valid(c, ids));
                if (!have && root > start) { save_at.push_back(root); save_root = root; }
            }
            if (n - 1 >= ckpt_min && n - 1 > start) save_at.push_back(n - 1);
        }
        if (start > 0) out(protocol::resume_line(start));
        r.done.reused = start;
        const bool use_draft = replay->draft_ready() && mtp_spec >= 2;
        const bool read_ok = read(ids, n, &out, stop, last, read_n, cancelled, err, {}, n - 1, start,
                                  req.image ? &row_ptr : nullptr, use_draft && !dflash, !req.image);
        save_at.clear();
        save_root = park_from = -1;
        if (req.image) cells.clear();   // cells read with a picture's positions: no checkpoint holds them
        if (!read_ok) {
            drop_ckpts();
            session.clear();
            r.kind = serve::GenOutcome::Kind::Fatal;
            r.error = err;
            return r;
        }
        r.done.prompt_tokens = n;
        r.done.prompt_ms = ms_since(t0);
        {
            const std::string pr = replay->profile_report();   // the prompt read apart from the decode
            if (!pr.empty()) std::fprintf(stderr, "prompt %s\n", pr.c_str());
        }
        if (cancelled) { r.done.finish = protocol::Finish::Cancel; return r; }
        const auto t1 = Clock::now();
        r.done.finish = protocol::Finish::Length;
        auto step_failed = [&] {   // the conversation is lost, and the engine unless only the processor was held up
            session.clear();
            drop_ckpts();
            r.kind = replay->stalled() ? serve::GenOutcome::Kind::Refused : serve::GenOutcome::Kind::Fatal;
            r.error = err;
            return r;
        };
        if (use_draft) {
            // Draft and verify (Strata's serve loop, generate.cpp:13328-13552): a window is
            // the token to feed and the drafts after it; row t's pick is the model's token after window[t]; drafts
            // are kept while they equal the picks; the state advances by the kept rows; the draft layer then guesses
            // what follows the last kept pick.
            const float min_p = (float) (req.spec_min_p ? *req.spec_min_p : mtp_min_p);
            int32_t window[8] = {ids[(size_t) (n - 1)]}, outv[8] = {}, drafts[8] = {};
            float dprob[8] = {};
            int T = 1;
            int64_t p = n - 1;             // the window's first position
            bool first = true;             // read() ran the first window (the last prompt token) and committed it
            std::vector<int32_t> hist(ids.begin(), ids.begin() + (size_t) p);   // the tokens before the window
            struct Defer {
                model::GpuLayerReplay* r;
                ~Defer() {
                    std::string e;
                    r->set_defer_commit(false);
                    r->set_head_split(0);
                    // QE_ROUTER_SHADOW=1: the router's shadow counts so far (strata native_router.hpp)
                    const std::string line = strata::kernels::native_router_shadow_line();
                    if (!line.empty()) std::fprintf(stderr, "istos: %s\n", line.c_str());
                    r->set_head_picks(false, e);
                }
            } defer{replay.get()};
            // greedy: the picks and the non-finite guard on the device, only T ids come back
            const bool dev_picks = plain_greedy;
            // sampled generation keeps the window's logits on the device as greedy does (Ares review 14; was
            // QE_DEV_SAMPLE=1, now always on): the non-finite guard from
            // the head's device flags and every row's pick in one sampler launch (pick_rows: the per-row calls'
            // counters and penalty histories), instead of 3.8 MiB of logits to the host per 4-row window, a host scan
            // and one sampler launch and read-back per row
            const bool dev_sample = !plain_greedy;
            int64_t made = 0;
            bool done = false;
            auto fatal = [&](const std::string& e) {
                session.clear();
                r.kind = serve::GenOutcome::Kind::Fatal;
                r.error = e;
                return r;
            };
            if ((dev_picks || dev_sample) && !replay->set_head_picks(true, err)) return fatal(err);
            {
                // QE_HEAD_SPLIT (Hermes E2): the decode windows' head may skip rows that cannot reach a pick: greedy needs
                // each row's top 1, a top-k sampler (k <= 20, temperature > 0) its top k, when there are no penalties,
                // bias or min-p (they could lift a skipped row). Anything else keeps the dense head.
                const bool neutral = std::min(spec.penalty_last_n, 4096) <= 0 ||
                                     (spec.penalty_repeat == 1.0f && spec.penalty_freq == 0.0f && spec.penalty_present == 0.0f);
                int split_k = 0;
                if (!dflash && bias.empty() && neutral) {
                    if (spec.greedy) split_k = 1;
                    else if (spec.top_k >= 1 && spec.top_k <= 20 && spec.temperature > 0.0f && spec.min_p <= 0.0f) split_k = spec.top_k;
                }
                replay->set_head_split(split_k);
            }
            // QE_PROFILE: the loop's own host time per window outside forward_window (the picks, the commit, the draft)
            static const bool loop_prof = [] { const char* v = std::getenv("QE_PROFILE"); return v != nullptr && std::atoi(v) > 0; }();
            double lp_fwd = 0, lp_pick = 0, lp_commit = 0, lp_draft = 0, lp_rest = 0;
            long lp_windows = 0;
            auto lp_now = [] { return Clock::now(); };
            auto lp_ms = [](Clock::time_point a0, Clock::time_point b0) { return std::chrono::duration<double, std::milli>(b0 - a0).count(); };
            struct LoopReport {
                const bool& on; double& f; double& pk; double& c; double& d; double& r; long& w;
                ~LoopReport() {
                    if (on && w > 0)
                        std::fprintf(stderr, "decode loop: %ld windows, ms/window: forward %.2f picks %.2f commit %.2f draft %.2f rest %.2f\n",
                                     w, f / w, pk / w, c / w, d / w, r / w);
                }
            } lp_report{loop_prof, lp_fwd, lp_pick, lp_commit, lp_draft, lp_rest, lp_windows};
            Clock::time_point lp_t = lp_now();
            static const bool trace_draft = [] { const char* v = std::getenv("QE_DRAFT_TRACE"); return v && std::atoi(v) != 0; }();
            Clock::time_point round_start = lp_t, verify_start = lp_t;
            // QE_DEV_ACCEPT=1 (Athena's engine kernel comparison #1): a window that ran as the full-window graph does
            // not wait for its head; the picks (greedy or sampled), the accept count, the commit and the MTP round
            // and chain are queued behind it on the device and the host waits once. The same tokens; the host
            // recomputes the accept count from the picks and stops on any difference.
            static const bool dev_accept_on = [] { const char* v = std::getenv("QE_DEV_ACCEPT"); return v && v[0] == '1'; }();
            static const float dev_cum_thr = [] { const char* v = std::getenv("QE_SPEC_CUM"); return v && *v ? (float) std::atof(v) : 0.0f; }();
            const bool dev_accept = dev_accept_on && !replay->mtp_ring_active() && !dflash &&
                                    (dev_picks || dev_sample) && min_p <= 0.0f && dev_cum_thr <= 0.0f;
            const int fused_steps = std::min(mtp_spec - 1, 15);
            struct DeferOff { model::GpuLayerReplay* r; ~DeferOff() { r->set_defer_head_wait(false); } } defer_off{replay.get()};
            while (!done && made < req.max_new) {
                bool fused = false;
                if (!first) {
                    replay->set_defer_commit(true);
                    const bool fused_want = dev_accept && T >= 2 && fused_steps >= 1 && p + T - 1 + fused_steps < max_context - 1;
                    replay->set_defer_head_wait(fused_want);
                    if (loop_prof) { lp_rest += lp_ms(lp_t, lp_now()); lp_t = lp_now(); }
                    if (!replay->forward_window(window, p, T, logits.data(), {}, nullptr, err)) return step_failed();
                    fused = fused_want && replay->window_full();
                    replay->set_defer_head_wait(false);
                    if (loop_prof) { lp_fwd += lp_ms(lp_t, lp_now()); lp_t = lp_now(); ++lp_windows; }
                }
                // the picks: row t after window[0..t]
                bool finite = true;
                int dev_a = -1, nd_fused = 0;
                if (fused) {   // the device path: one wait for the picks, the accept count, the commit and the drafts
                    if (dev_sample) {
                        spec.counter = (uint64_t) p;
                        if (!replay->pick_rows(T, spec, hist, window, outv, err, false)) return fatal(err);
                    }
                    const int limit = (int) std::min<int64_t>(req.max_new - made, 1 << 30);
                    if (!replay->fused_tail(T, dev_sample, kEos[0], kEos[1], limit, fused_steps, err) ||
                        !replay->fused_tail_read(dev_a, outv, drafts, dprob, nd_fused, err))
                        return fatal(err);
                    for (int t = 0; t < T; ++t) {
                        finite = finite && replay->head_row_finite(t);
                        hist.push_back(window[t]);
                    }
                }
                if (dev_sample && !first && !fused) {   // (the first window's logits came from the prompt read: the host path below)
                    for (int t = 0; t < T; ++t) finite = finite && replay->head_row_finite(t);
                    spec.counter = (uint64_t) p;
                    if (!replay->pick_rows(T, spec, hist, window, outv, err)) return fatal(err);
                    for (int t = 0; t < T; ++t) hist.push_back(window[t]);
                }
                for (int t = 0; t < T && !(dev_sample && !first) && !fused; ++t) {
                    const float* row = logits.data() + (size_t) t * (size_t) V;
                    hist.push_back(window[t]);
                    if (dev_picks && !first) {   // the first window's logits came from the prompt read
                        outv[t] = replay->head_pick(t);
                        finite = finite && replay->head_row_finite(t);
                        continue;
                    }
                    int64_t top = 0;
                    for (int64_t v = 0; v < V; ++v) {
                        finite = finite && std::isfinite(row[(size_t) v]);
                        if (row[(size_t) v] > row[(size_t) top]) top = v;
                    }
                    if (!plain_greedy) {
                        spec.counter = (uint64_t) (p + t);
                        int32_t tok = 0;
                        if (!replay->pick(t, spec, hist, tok, err)) return fatal(err);
                        top = tok;
                    }
                    outv[t] = (int32_t) top;
                }
                int a = 0;
                while (a < T - 1 && window[a + 1] == outv[a]) ++a;
                // nothing is kept past an end token or past what this request may emit
                for (int i = 0; i <= a; ++i)
                    if (outv[i] == kEos[0] || outv[i] == kEos[1] || made + i + 1 >= req.max_new) { a = i; break; }
                if (fused && a != dev_a) return fatal("device-side acceptance disagrees with the host (" + std::to_string(dev_a) + " against " + std::to_string(a) + ")");
                if (loop_prof && !first) { lp_pick += lp_ms(lp_t, lp_now()); lp_t = lp_now(); }
                if (!first && !fused && !replay->commit(a + 1, err)) return fatal(err);
                if (loop_prof && !first) { lp_commit += lp_ms(lp_t, lp_now()); lp_t = lp_now(); }
                if (!finite) { r.done.finish = protocol::Finish::Nonfinite; session.clear(); drop_ckpts(); break; }
                if (!first) {
                    session.insert(session.end(), window, window + a + 1);
                    if (!req.image) { cells.resize((size_t) p); cells.insert(cells.end(), window, window + a + 1); }
                    r.done.drafts_offered += T - 1;
                    r.done.drafts_accepted += a;
                }
                if (trace_draft) {
                    const auto end = lp_now();
                    std::fprintf(stderr, "draft_window backend=%s start=%lld offered=%d accepted=%d emitted=%d round_ms=%.3f draft_ms=%.3f verify_ms=%.3f rejected=%d\n",
                                 dflash ? "dflash2" : "mtp", (long long) made, T - 1, a, a + 1,
                                 lp_ms(round_start, end), lp_ms(round_start, verify_start), lp_ms(verify_start, end),
                                 (int) (a < T - 1 && window[a + 1] != outv[a]));
                }
                hist.resize((size_t) (p + a + 1));
                for (int i = 0; i <= a && !done; ++i) {
                    out(protocol::token_line(outv[i]));
                    ++made;
                    r.done.generated = made;
                    if (outv[i] == kEos[0] || outv[i] == kEos[1]) { r.done.finish = protocol::Finish::Stop; done = true; }
                    else if (made == req.max_new) done = true;
                }
                // leaving before the draft round, which is what writes the kept rows' draft-layer cells: write them
                // now, so a continued turn (prefix reuse) does not attend stale speculative cells (Zeus review 01 S5,
                // review 02 R1). The same cells and inputs the draft round's front would use; output is unaffected.
                // The first round too: its window is the last prompt token alone, whose cell read() leaves to the
                // first draft round (Zeus review 04 F2). The stop flag is read once, so a STOP cannot skip the write.
                const bool stopped = !done && stop.load();
                // (the fused round already wrote the kept rows' draft-layer cells)
                if (!dflash && !fused && (done || stopped) && !replay->mtp_prefill(a + 1, outv, p, err)) return fatal(err);
                if (done) break;
                if (stopped) { r.done.finish = protocol::Finish::Cancel; break; }
                int nd = 0;
                if (loop_prof) { lp_rest += lp_ms(lp_t, lp_now()); lp_t = lp_now(); }
                if (trace_draft) round_start = lp_now();
                replay->expect(outv + a, 1);   // the next window starts with it
                if (fused) nd = nd_fused;   // the drafts came with the window's one wait
                else if (!replay->propose_drafts(T, outv, p, a, mtp_spec - 1, min_p, drafts, dprob, nd, err)) return fatal(err);
                if (trace_draft) verify_start = lp_now();
                if (loop_prof) { lp_draft += lp_ms(lp_t, lp_now()); lp_t = lp_now(); }
                p += a + 1;
                window[0] = outv[a];
                T = 1;
                // QE_SPEC_CUM: a draft joins the window only while the drafts' cumulative probability (the chance
                // that all of them are kept, as the draft layer estimates it) stays at or above it (0 = off), so a
                // confident run drafts deep and an uncertain one stops early (Ares review 72, adaptive depth)
                static const float cum_thr = [] { const char* v = std::getenv("QE_SPEC_CUM"); return v && *v ? (float) std::atof(v) : 0.0f; }();
                float cum = 1.0f;
                while (T - 1 < nd && T < mtp_spec) {
                    if (!dflash) {
                        if (min_p > 0 && dprob[T - 1] < min_p) break;
                        cum *= dprob[T - 1];
                        if (cum < cum_thr) break;
                    }
                    window[T] = drafts[T - 1];
                    ++T;
                }
                T = (int) std::min<int64_t>(T, std::min<int64_t>(req.max_new - made, max_context - p));
                if (T < 1) break;   // the context is full
                first = false;
            }
        } else {
            int64_t pos = n;
            int pick_row = 0;   // the last prompt token is a window of its own
            // after the first token the logits stay on the device: the greedy pick and the non-finite guard come
            // from the head (the drafted path's head picks), so one id comes back instead of the whole logits row
            // (Ares review 61, item 2). Sampled requests too (Ares review 72): their sampler (pick) reads the device
            // logits either way, so the 1 MB copy, its host copy and the host scan per token were pure overhead
            // (a few percent of Qwen4 decode, the same tokens). QE_DEV_GREEDY=0: the host scan of every row.
            static const bool dev_greedy_on = [] { const char* v = std::getenv("QE_DEV_GREEDY"); return !(v && v[0] == '0'); }();
            const bool dev_greedy = dev_greedy_on;
            struct PicksOff {
                model::GpuLayerReplay* r; bool on;
                ~PicksOff() { std::string e; if (on) r->set_head_picks(false, e); }
            } picks_off{replay.get(), dev_greedy};
            if (dev_greedy && !replay->set_head_picks(true, err)) {
                r.kind = serve::GenOutcome::Kind::Fatal;
                r.error = err;
                return r;
            }
            bool on_device = false;   // this step's pick came from the device (every step after the first)
            for (int64_t made = 0; made < req.max_new;) {
                int64_t top = 0;
                bool finite = true;
                if (on_device) {
                    top = replay->head_pick(0);
                    finite = replay->head_row_finite(0);
                } else {
                    for (int64_t v = 0; v < V; ++v) {
                        finite = finite && std::isfinite(last[(size_t) v]);
                        if (last[(size_t) v] > last[(size_t) top]) top = v;
                    }
                }
                // the state that produced the non-finite row is not kept for a continued turn, as on the MTP path
                // (Zeus review 01, S4)
                if (!finite) { r.done.finish = protocol::Finish::Nonfinite; session.clear(); drop_ckpts(); break; }
                if (!plain_greedy) {   // the sampler on the head row: the draw's counter is the row's position
                    spec.counter = (uint64_t) (pos - 1);
                    int32_t tok = 0;
                    if (!replay->pick(pick_row, spec, ids, tok, err)) {
                        r.kind = serve::GenOutcome::Kind::Fatal;
                        r.error = err;
                        return r;
                    }
                    top = tok;
                }
                out(protocol::token_line(top));
                ++made;
                r.done.generated = made;
                if (top == kEos[0] || top == kEos[1]) { r.done.finish = protocol::Finish::Stop; break; }
                if (made == req.max_new) break;
                if (stop.load()) { r.done.finish = protocol::Finish::Cancel; break; }
                const int32_t tok = (int32_t) top;
                ids.push_back(tok);
                pick_row = 0;
                if (!replay->forward_window(&tok, pos, 1, logits.data(), {}, nullptr, err)) return step_failed();
                session.push_back(tok);
                if (!req.image) { cells.resize((size_t) pos); cells.push_back(tok); }
                if (dev_greedy) on_device = true;
                else last.assign(logits.begin(), logits.begin() + (size_t) V);
                ++pos;
            }
        }
        r.done.decode_ms = ms_since(t1);
        {
            const std::string pr = replay->profile_report();
            if (!pr.empty()) std::fprintf(stderr, "decode %s\n", pr.c_str());
        }
        return r;
    }

    serve::GenOutcome score(const protocol::ScoreRequest& req, const serve::LineOut& out, const std::atomic<bool>& stop) override {
        serve::GenOutcome r;
        const int64_t V = n_vocab();
        std::vector<int32_t> ids(req.ids.begin(), req.ids.end());
        const int64_t P = (int64_t) ids.size() - 1;   // the last id is only a target
        std::vector<float> last;
        int64_t read_n = 0, rows = 0;
        bool cancelled = false;
        std::string err;
        if (!use_adapter(req.adapter, err)) {
            r.kind = serve::GenOutcome::Kind::Refused;
            r.error = err;
            return r;
        }
        // a picture request left its M-RoPE table: a SCORE is text, so the identity table first (Zeus review 01, S1)
        if (!positions_identity) {
            std::string pe;
            if (!replay->set_cell_positions(nullptr, pe)) { r.kind = serve::GenOutcome::Kind::Fatal; r.error = pe; return r; }
            positions_identity = true;
            session.clear();
        }
        // capture (train_serve.hpp resolve_capture): layers, the range [capfrom, capto) inside the scored part
        cap_layers.clear();
        std::vector<std::vector<float>>().swap(cap_data);
        cap_lo = cap_hi = 0;
        cap_base = -1;
        std::string cap_err;
        if (req.capture) {
            const auto& g = model->geometry();
            if (req.cap_all) for (int l = 0; l < (int) g.n_layers; ++l) cap_layers.push_back(l);
            else cap_layers = req.cap_layers;
            cap_lo = req.cap_from < 0 ? req.from - 1 : req.cap_from;
            cap_hi = req.cap_to < 0 ? P : req.cap_to;
            if (cap_layers.empty()) cap_err = "capture: cap= names no layer";
            else if (cap_layers.back() >= g.n_layers) cap_err = "capture: layers are 0.." + std::to_string(g.n_layers - 1);
            else if (!req.cap_res && !req.cap_mid && !req.cap_router) cap_err = "capture: capsite= names no site";
            else if (req.cap_file.empty()) cap_err = "capture: capfile= is required";
            else if (cap_lo < req.from - 1) cap_err = "capture: capfrom must be >= from-1 (" + std::to_string(req.from - 1) + "): only the scored part's verify windows capture";
            else if (cap_hi > P) cap_err = "capture: capto must be <= " + std::to_string(P) + " (the last id is only a target)";
            else if (cap_lo >= cap_hi) cap_err = "capture: capfrom must be below capto";
            if (!cap_err.empty()) {
                r.kind = serve::GenOutcome::Kind::Refused;
                r.error = cap_err;
                return r;
            }
            cap_res = req.cap_res;
            cap_mid = req.cap_mid;
            cap_router = req.cap_router;
            cap_data.assign(cap_layers.size(), {});
            cap_mid_data.assign(cap_layers.size(), {});
            cap_routes.start(cap_layers, g.n_expert_used);
        }
        auto on_window = [&](int64_t p, int T, const float* lg) {
            for (int t = 0; t < T; ++t) {
                const int64_t index = p + t + 1;
                if (index < req.from) continue;
                out(hooks::format_score_row(lg + (size_t) t * (size_t) V, V, index, ids[(size_t) index], req.topk, req.cands) + "\n");
                ++rows;
            }
        };
        session.clear();   // SCORE never reuses or keeps a state
        capturing = req.capture;
        // the unscored prefix in chunks only when asked (QE_SCORE_PREFIX_BATCHED) and never for det: the chunks round
        // activations to 16 bits, so the scored rows differ from an all-windows read by the path's own noise
        const bool read_ok = read(ids, P, nullptr, stop, last, read_n, cancelled, err, on_window, req.from - 1, 0, nullptr,
                                  false, score_prefix && !req.det);
        capturing = false;
        if (!read_ok) {
            r.kind = serve::GenOutcome::Kind::Fatal;
            r.error = err;
            return r;
        }
        session.clear();
        r.done.generated = rows;
        r.done.prompt_tokens = (int64_t) ids.size();
        if (cancelled) r.done.finish = protocol::Finish::Cancel;
        if (req.capture && !cancelled) {   // CAP <records> <bytes> <path> or CAPERR <reason>, before DONE
            const auto& g = model->geometry();
            const size_t row = (size_t) (g.hc * g.n_embd);
            hooks::CaptureLayout c;
            c.n_layers = g.n_layers; c.hc = g.hc; c.n_embd = g.n_embd; c.k = g.n_expert_used;
            c.from = cap_lo; c.to = cap_hi;
            c.layers = cap_layers;
            c.res = cap_res;
            c.mid = cap_mid;
            c.router = cap_router;
            c.token_ids.assign(ids.begin() + cap_lo, ids.begin() + cap_hi);
            c.extra = "\"adapter\":\"" + (active.empty() ? std::string("none") : active) + "\",\"score_from\":" +
                      std::to_string(req.from) + ",\"cvec_keys\":\"\"";
            hooks::CaptureWriter w;
            std::string we;
            bool ok = w.open(req.cap_file, c, we);
            // rows from cap_base (the first captured window); every position in [cap_lo, cap_hi) is covered
            ok = ok && cap_base >= 0 && cap_base <= cap_lo && !cap_data.empty() &&
                 (!(cap_res || cap_mid) || cap_data[0].size() >= (size_t) (cap_hi - cap_base) * row) &&
                 (!cap_router || cap_routes.positions() >= (size_t) (cap_hi - cap_base));
            if (!ok && we.empty()) we = "capture: the captured windows do not cover capfrom..capto";
            for (int64_t p = cap_lo; p < cap_hi && ok; ++p) {
                std::vector<const float*> rr;
                if (cap_res)
                    for (auto& v : cap_data) rr.push_back(v.data() + (size_t) (p - cap_base) * row);
                if (cap_mid)
                    for (auto& v : cap_mid_data) rr.push_back(v.data() + (size_t) (p - cap_base) * row);
                ok = cap_router ? w.write_record(rr, cap_routes.ids_at((size_t) (p - cap_base)), cap_routes.weights_at((size_t) (p - cap_base)))
                                : w.write_record(rr);
            }
            if (ok) ok = w.finish(we);
            if (!ok) out("CAPERR " + (we.empty() ? std::string("capture: writing the file failed") : we) + "\n");
            else {
                size_t record = 0;
                (void) hooks::capture_sites(c, record);
                const uint64_t bytes = hooks::capture_header(c).size() + (uint64_t) (cap_hi - cap_lo) * record;
                out("CAP " + std::to_string(cap_hi - cap_lo) + " " + std::to_string(bytes) + " " + req.cap_file + "\n");
            }
        }
        std::vector<std::vector<float>>().swap(cap_mid_data);
        std::vector<std::vector<float>>().swap(cap_data);   // released after the CAP line, not kept to the next SCORE
        cap_routes = {};
        return r;
    }
};

}  // namespace

std::unique_ptr<serve::Backend> make_model_backend(const protocol::EngineArgs& a, std::string& err) {
    auto b = std::make_unique<ModelBackend>();
    b->args = a;
    b->window = std::max(1, std::min(8, a.verify_window()));
    if (a.verify_window() < 2) { err = "a native pack needs --spec >= 2 (Strata's rule)"; return nullptr; }
    if (a.pack.empty() || a.native_gguf.empty() || a.ple_gguf.empty() || a.expert_profile.empty() || a.expert_cache <= 0) {
        err = "the engine needs --pack, --native, --ple-gguf, --expert-profile and --expert-cache";
        return nullptr;
    }
    std::vector<std::string> shards;
    try {
        shards = strata::gguf_split_paths(a.native_gguf);
    } catch (const std::exception& e) { err = e.what(); return nullptr; }
    b->model = model::FlashNextModel::open(shards.front(), err);
    if (!b->model) return nullptr;
    if (!a.trellis_layers.empty()) {   // routed experts of these layers from a trellis requantisation
        if (a.trellis_dir.empty()) { err = "--trellis-layers needs --trellis-dir"; return nullptr; }
        if (!b->model->attach_trellis(a.trellis_dir, a.trellis_layers, err)) return nullptr;
        std::fprintf(stderr, "istos: trellis experts for %zu layers from %s\n", a.trellis_layers.size(), a.trellis_dir.c_str());
    }
    model::ReplayConfig cfg;
    cfg.pack_dir = a.pack;
    cfg.gguf_shards = shards;
    cfg.layer_lo = 0;
    cfg.layer_hi = (int) b->model->geometry().n_layers;
    cfg.full_model = true;
    cfg.ple_gguf = a.ple_gguf;
    cfg.max_positions = a.max_context;
    cfg.experts = model::ReplayConfig::Experts::Strata;
    {   // serve: the physical sets, the logical prefixes (QE_SKIP_LOGICAL) and the ranks (QE_TRELLIS_LRU's ages)
        placement::RankedOptions want;
        want.logical_gpu = want.logical_ram = want.rank = true;
        placement::RankedPlan plan;
        if (!strata_residency(*b->model, a.expert_profile, a.expert_cache, a.resident_budget_gib, want, plan, err))
            return nullptr;
        cfg.gpu_set = std::move(plan.gpu);
        cfg.ram_set = std::move(plan.ram);
        b->n_gpu = plan.n_gpu;
        b->n_ram = plan.n_ram;
        cfg.logical_set = std::move(plan.logical_gpu);
        cfg.logical_ram = std::move(plan.logical_ram);
        cfg.rank = std::move(plan.rank);
        const auto& geo = b->model->geometry();
        const bool all_resident = b->n_gpu >= (int64_t) geo.n_layers * (int64_t) geo.n_expert;
        const auto env_on = [](const char* name) { const char* v = std::getenv(name); return v != nullptr && std::atoi(v) != 0; };
        b->fixed_placement = all_resident || (a.adapt_every <= 0 && !env_on("QE_LOOKAHEAD") && !env_on("QE_TRELLIS_LRU") &&
                                              !env_on("QE_RAM_ADAPT"));   // RAM_ADAPT moves host experts to storage
    }
    const double frac = a.pcie_frac < 0 ? 0.55 : a.pcie_frac;
    cfg.pcie_num = std::max(0, std::min(256, (int) (frac * 256.0 + 0.5)));
    cfg.mtp_dir = a.mtp_dir;
    cfg.dflash2_dir = a.dflash2_dir;
    cfg.pool_workers = a.pool_workers;
    cfg.mtp_max_t = std::max(2, std::min(a.spec, 8));
    b->mtp_spec = (a.mtp_dir.empty() && a.dflash2_dir.empty()) ? 0 : std::min(a.spec, 8);
    b->mtp_min_p = a.spec_min_p;
    b->short_read = a.short_read;
    if (const char* v = std::getenv("QE_PROMPT_MIN")) b->prompt_min = std::max(1, std::atoi(v));
    if (const char* v = std::getenv("QE_SCORE_PREFIX_BATCHED")) b->score_prefix = std::atoi(v) != 0;
    if (const char* v = std::getenv("QE_DUMP_STATE")) b->dump_state = v;
    // the effective KV format and conversation cache, resolved once for this setup and for INFO (effective_settings.hpp)
    b->eff = effective::resolve(a, [](const char* name) -> const char* { return std::getenv(name); });
    for (const auto& note : b->eff.notes) std::fprintf(stderr, "istos: %s\n", note.c_str());
    b->ckpt_max = b->eff.conv.checkpoints;
    b->ckpt_min = b->eff.conv.min_tokens;
    b->park_cells = b->eff.conv.park_cells;
    b->root_token = b->eff.conv.root_token;
    b->cache_bytes = (size_t) b->eff.conv.cache_mib << 20;
    b->max_context = a.max_context;
    cfg.adapt_every = a.adapt_every;
    cfg.adapt_swaps = a.adapt_swaps;
    cfg.adapt_decay = a.adapt_decay;
    cfg.adapt_min_use = a.adapt_min_use;
    cfg.adapt_min_gain = a.adapt_min_gain;
    cfg.tail_rank = 0;   // canonical: no route tail skip unless asked for
    if (const char* v = std::getenv("STRATA_ROUTE_TAIL_SKIP")) cfg.tail_rank = std::max(0, std::min(9, std::atoi(v)));
    const char* spill = std::getenv("QE_EXPERT_SPILL");
    if (spill && std::string(spill) == "1") {
        if (!(a.resident_budget_gib >= 0.0 && a.resident_budget_gib <= 28.0) ||
            cfg.tail_rank || cfg.adapt_every > 0) {
            err = "expert spill requires bounded residency and all selected experts";
            return nullptr;
        }
        cfg.spill_host_bytes = int64_t(a.resident_budget_gib * 1073741824.0);
    }
    b->replay = model::GpuLayerReplay::create(cfg, *b->model, err);
    if (!b->replay) return nullptr;
    if (b->replay->initial_expert_count() != b->n_gpu) {
        b->n_gpu = b->replay->initial_expert_count();
        b->fixed_placement = false;
    }
    if (cfg.spill_host_bytes >= 0) {
        b->n_ram = b->replay->initial_host_count();
        if (b->n_gpu < (int64_t)cfg.gpu_set.size()) b->fixed_placement = false;
    }
    // Target checkpoints do not carry the draft history. A wrapped cache cannot
    // satisfy a rewind, so the opt-in ring rebuilds each request from row zero.
    if (b->replay->mtp_ring_active()) {
        b->ckpt_max = b->eff.conv.checkpoints = 0;
        std::fprintf(stderr, "istos: MTP ring rebuilds every request, no prefix or checkpoint reuse\n");
    }
    b->logits.resize((size_t) 8 * (size_t) b->replay->n_vocab());
    // --vision: the position table exists from the start, as in Strata (the identity until a picture request)
    if (a.vision && !b->replay->set_cell_positions(nullptr, err)) return nullptr;
    std::fprintf(stderr, "istos: canonical mode; %lld experts in VRAM, %lld in pinned RAM (by Strata's rule), PCIe share "
                         "%d/256, tail rank %d, context %lld\n",
                 (long long) b->n_gpu, (long long) b->n_ram, cfg.pcie_num, cfg.tail_rank, (long long) a.max_context);
    return b;
}

}  // namespace qe
