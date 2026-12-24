#include "engine/protocol.hpp"

#include <algorithm>
#include <charconv>
#include <cstdarg>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cctype>
#include <cstring>
#include <limits>

namespace qe::protocol {
namespace {

struct FlagArity { std::string_view name; int values; };
#define QE_STRATA_FLAG(name, values) FlagArity{name, values},
constexpr FlagArity kStrataFlags[] = {
#include "engine/strata_flags.inc"
};
#undef QE_STRATA_FLAG

bool parse_int64(std::string_view s, int64_t& v) {
    if (s.empty()) return false;
    const auto r = std::from_chars(s.data(), s.data() + s.size(), v);
    return r.ec == std::errc{} && r.ptr == s.data() + s.size();
}

bool parse_double(const std::string& s, double& v) {
    if (s.empty()) return false;
    char* end = nullptr;
    v = std::strtod(s.c_str(), &end);
    return end == s.c_str() + s.size() && std::isfinite(v);
}

std::string fmt(const char* f, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, f);
    std::vsnprintf(buf, sizeof buf, f, ap);
    va_end(ap);
    return buf;
}

constexpr std::string_view kKillPrefixes[] = {
    "ERR verify: timed out at layer ", "ERR verify batch: timed out at layer ",
    "ERR verify: an earlier window never finished", "ERR verify batch: an earlier window never finished"};

bool starts_with(std::string_view s, std::string_view p) { return s.substr(0, p.size()) == p; }

}  // namespace

std::optional<int> strata_flag_arity(std::string_view flag) {
    for (const auto& f : kStrataFlags)
        if (f.name == flag) return f.values;
    return std::nullopt;
}

int EngineArgs::verify_window() const {
    int s = spec, mt = mtp_max_t;
    if (suffix_draft > 0 && s >= 2 && mt == 0) {
        mt = s;
        s = std::min(s + 2, 8);
    }
    if (lookup_chain > 0 && s >= 2) {
        if (mt == 0) mt = s;
        s = std::max(s, std::min(mt + lookup_chain, 8));
    }
    return s;
}

ArgsResult parse_engine_args(const std::vector<std::string>& argv) {
    ArgsResult r;
    EngineArgs& a = r.args;
    auto fail = [&](std::string msg) {
        r.ok = false;
        r.exit_code = 2;
        r.error = std::move(msg);
        return r;
    };
    for (size_t i = 0; i < argv.size(); ++i) {
        const std::string& f = argv[i];
        if (f == "--mode") {   // Istos Engine's own flag
            if (i + 1 >= argv.size()) return fail("--mode needs a value");
            a.mode = argv[++i];
            if (a.mode != "canonical" && a.mode != "fast") return fail("--mode is canonical or fast");
            continue;
        }
        if (f == "--dflash2") {
            if (i + 1 >= argv.size() || argv[i + 1].empty() || argv[i + 1].rfind("--", 0) == 0)
                return fail("--dflash2 needs the draft checkpoint directory");
            a.dflash2_dir = argv[++i];
            continue;
        }
        if (f == "--trellis-dir" || f == "--trellis-layers") {   // the engine's own flags
            if (i + 1 >= argv.size()) return fail(f + " needs a value");
            const std::string v = argv[++i];
            if (f == "--trellis-dir") { a.trellis_dir = v; continue; }
            size_t at = 0;
            while (at < v.size()) {
                size_t comma = v.find(',', at);
                if (comma == std::string::npos) comma = v.size();
                const std::string part = v.substr(at, comma - at);
                const size_t dash = part.find('-');
                int64_t lo = 0, hi = 0;
                if (!parse_int64(part.substr(0, dash), lo) || (dash != std::string::npos && !parse_int64(part.substr(dash + 1), hi)) || lo < 0)
                    return fail("--trellis-layers needs layer numbers and ranges, such as 2-18 or 2,3,10-12");
                if (dash == std::string::npos) hi = lo;
                if (hi < lo || hi > 4096) return fail("--trellis-layers: a range runs low-high");
                for (int64_t l = lo; l <= hi; ++l) a.trellis_layers.push_back((int) l);
                at = comma + 1;
            }
            continue;
        }
        if (f == "--adapt-min-use") {   // the engine's own flag
            double use = 0.0;
            if (i + 1 >= argv.size() || !parse_double(argv[++i], use) || use < 0) return fail("--adapt-min-use needs a number >= 0");
            a.adapt_min_use = use;
            continue;
        }
        const auto arity = strata_flag_arity(f);
        if (!arity) return fail("unknown argument: " + f);
        if (*arity > 0 && i + static_cast<size_t>(*arity) >= argv.size()) return fail(f + " needs a value");
        const std::string v = *arity >= 1 ? argv[i + 1] : std::string();
        i += static_cast<size_t>(*arity);
        int64_t n = 0;
        double d = 0.0;
        auto need_int = [&](int64_t lo, int64_t& out) {
            if (!parse_int64(v, n) || n < lo) return false;
            out = n;
            return true;
        };
        if (f == "--serve") a.serve = true;
        else if (f == "--pack") a.pack = v;
        else if (f == "--native") a.native_gguf = v;
        else if (f == "--ple-gguf") a.ple_gguf = v;
        else if (f == "--mtp") a.mtp_dir = v;
        else if (f == "--expert-profile") a.expert_profile = v;
        else if (f == "--native-dense-gguf") a.native_dense_gguf = v;
        else if (f == "--native-head-gguf") a.native_head_gguf = v;
        else if (f == "--max-context") { if (!need_int(8, a.max_context)) return fail("--max-context needs an integer >= 8"); }
        else if (f == "--kv") {
            if (v != "fp16" && v != "int8") a.ignored.push_back(f + " " + v + " (only fp16 and int8 are planned)");
            a.kv = v;
        }
        else if (f == "--expert-cache") {
            // Strata also accepts "auto" forms; the number is what the live config passes
            if (parse_int64(v, n) && n >= 0) a.expert_cache = n;
            else a.ignored.push_back(f + " " + v);
        }
        else if (f == "--spec") { int64_t s = 0; if (!need_int(0, s)) return fail("--spec needs an integer >= 0"); a.spec = (int) s; }
        else if (f == "--spec-min-p") { if (!parse_double(v, d)) return fail("--spec-min-p needs a number"); a.spec_min_p = std::clamp(d, 0.0, 1.0); }
        else if (f == "--suffix-draft") { int64_t x = 0; if (!need_int(0, x)) return fail("--suffix-draft needs an integer >= 0"); a.suffix_draft = (int) x; }
        else if (f == "--mtp-max-t") { int64_t x = 0; if (!need_int(0, x)) return fail("--mtp-max-t needs an integer >= 0"); a.mtp_max_t = (int) x; }
        else if (f == "--lookup-chain") { int64_t x = 0; if (!need_int(0, x)) return fail("--lookup-chain needs an integer >= 0"); a.lookup_chain = (int) x; }
        else if (f == "--pcie-frac") { if (!parse_double(v, d)) return fail("--pcie-frac needs a number"); a.pcie_frac = std::clamp(d, 0.0, 1.0); }
        else if (f == "--adapt-every") { int64_t x = 0; if (!need_int(0, x)) return fail("--adapt-every needs an integer >= 0"); a.adapt_every = (int) x; }
        else if (f == "--adapt-swaps") { int64_t x = 0; if (!need_int(0, x)) return fail("--adapt-swaps needs an integer >= 0"); a.adapt_swaps = (int) x; }
        else if (f == "--adapt-decay") { if (!parse_double(v, d)) return fail("--adapt-decay needs a number"); a.adapt_decay = std::clamp(d, 0.0, 1.0); }
        else if (f == "--adapt-min-gain") { if (!parse_double(v, d) || d < 0) return fail("--adapt-min-gain needs a number >= 0"); a.adapt_min_gain = d; }
        else if (f == "--short-read") { int64_t x = 0; if (!need_int(0, x)) return fail("--short-read needs an integer >= 0"); a.short_read = x; }
        else if (f == "--pool-workers") { int64_t w = 0; if (!need_int(0, w)) return fail("--pool-workers needs an integer >= 0"); a.pool_workers = (int) w; }
        else if (f == "--resident-budget-gib") {
            if (!parse_double(v, d) || d < 0) return fail("--resident-budget-gib needs a number >= 0");
            a.resident_budget_gib = d;
            a.mmap_experts = true;   // Strata: implies --mmap-experts and the resident copy
        }
        else if (f == "--vision") a.vision = true;
        else if (f == "--mmap-experts") a.mmap_experts = true;
        else if (f == "--adapter-slots") { int64_t s = 0; if (!need_int(0, s) || s > 64) return fail("--adapter-slots needs 0..64"); a.adapter_slots = (int) s; }
        else if (f == "--score-capture") a.score_capture = true;
        else if (f == "--batch") { int64_t b = 0; if (!need_int(0, b)) return fail("--batch needs an integer >= 0"); a.batch = (int) b; }
        else if (f == "--vram-elastic") a.vram_elastic = true;
        else if (f == "--vram-reserve-mib") { if (!need_int(0, a.vram_reserve_mib)) return fail("--vram-reserve-mib needs an integer >= 0"); }
        else if (f == "--conversation-cache-mib") { if (!need_int(0, a.conversation_cache_mib)) return fail(f + " needs a nonnegative integer within range"); }
        else if (f == "--conversation-cache-slots") { if (!need_int(0, a.conversation_cache_slots)) return fail(f + " needs a nonnegative integer within range"); }
        else if (f == "--conversation-cache-min-tokens") { if (!need_int(0, a.conversation_cache_min_tokens)) return fail(f + " needs a nonnegative integer within range"); }
        else {
            std::string item = f;
            for (int k = 1; k <= *arity; ++k) item += " " + argv[i - static_cast<size_t>(*arity) + static_cast<size_t>(k)];
            a.ignored.push_back(item);
        }
    }
    if (!a.dflash2_dir.empty()) {
        if (!a.mtp_dir.empty()) return fail("choose one drafter: --dflash2 or --mtp");
        if (a.spec < 2 || a.spec > 8) return fail("--dflash2 needs --spec in 2..8");
        if (a.spec_min_p > 0) return fail("--spec-min-p applies to MTP; use zero with --dflash2");
    }
    r.ok = true;
    return r;
}

bool parse_id_list(std::string_view text, std::vector<int64_t>& out, std::string& err) {
    out.clear();
    size_t i = 0;
    while (i < text.size()) {
        while (i < text.size() && (text[i] == ',' || text[i] == ' ' || text[i] == '\t')) ++i;
        if (i >= text.size()) break;
        size_t j = i;
        while (j < text.size() && text[j] != ',' && text[j] != ' ' && text[j] != '\t') ++j;
        int32_t id = 0;
        const auto r = std::from_chars(text.data() + i, text.data() + j, id);
        if (r.ec != std::errc{} || r.ptr != text.data() + j || id < 0) {
            err = "invalid token id: expected an integer in [0, 2147483647]";
            out.clear();
            return false;
        }
        out.push_back(id);
        i = j;
    }
    if (out.empty()) { err = "token list was empty"; return false; }
    return true;
}

Command parse_command(std::string_view line) {
    Command c;
    if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
    c.raw = std::string(line);
    if (line == "STOP") { c.kind = CommandKind::Stop; return c; }
    if (line == "QUIT") { c.kind = CommandKind::Quit; return c; }
    if (line == "RESET") { c.kind = CommandKind::Reset; return c; }
    if (starts_with(line, "VRAM")) {
        c.kind = CommandKind::Vram;
        std::string_view rest = line.substr(4);
        while (!rest.empty() && rest.front() == ' ') rest.remove_prefix(1);
        if (!rest.empty()) {
            int64_t v = 0;
            // Strata: strtoll then a sign check; trailing text after the number is tolerated
            size_t k = 0;
            while (k < rest.size() && (rest[k] == '-' || (rest[k] >= '0' && rest[k] <= '9'))) ++k;
            if (k == 0 || !parse_int64(rest.substr(0, k), v) || v < 0) c.error = "expected: VRAM [reserve_mib]";
            else c.vram_reserve = v;
        }
        return c;
    }
    if (starts_with(line, "SCORE")) {
        // Strata's parse_score_command (train_serve.hpp): key=val tokens, then the ids as the last field
        c.kind = CommandKind::Score;
        ScoreRequest& o = c.score;
        if (!starts_with(line, "SCORE ")) { c.error = "score: expected SCORE"; return c; }
        const std::string l(line);
        size_t i = 6;
        std::string ids_text;
        auto fail = [&](const std::string& m) { c.error = "score: " + m; return c; };
        bool cap_keys = false;
        while (i < l.size()) {
            while (i < l.size() && l[i] == ' ') ++i;
            if (i >= l.size()) break;
            const size_t j = l.find(' ', i);
            const std::string tok = l.substr(i, j == std::string::npos ? std::string::npos : j - i);
            i = j == std::string::npos ? l.size() : j;
            const size_t eq = tok.find('=');
            if (eq == std::string::npos) {
                while (i < l.size() && l[i] == ' ') ++i;
                if (i < l.size()) return fail("the ids must be the last field");
                ids_text = tok;
                break;
            }
            const std::string key = tok.substr(0, eq), val = tok.substr(eq + 1);
            int64_t v = 0;
            if (key == "from") {
                if (!parse_int64(val, v) || v < 1) return fail("from= must be an integer >= 1");
                o.from = v;
            } else if (key == "topk") {
                if (!parse_int64(val, v) || v < 0 || v > 64) return fail("topk= must be 0..64");
                o.topk = (int) v;
            } else if (key == "cands") {
                std::vector<int64_t> ids;
                std::string pe;
                if (!parse_id_list(val, ids, pe)) return fail("cands=: " + pe);
                if (ids.size() > 64) return fail("cands= takes at most 64 ids");
                o.cands.assign(ids.begin(), ids.end());
            } else if (key == "adapter") {
                o.adapter = val;
            } else if (key == "det") {
                if (val != "0" && val != "1") return fail("det= must be 0 or 1");
                o.det = val == "1";
            } else if (key == "ckpt") {
                if (val != "0") return fail("SCORE takes only ckpt=0 (it never reuses or keeps a checkpoint)");
            } else if (key == "cap") {
                o.capture = true;
                if (val == "all") o.cap_all = true;
                else {
                    std::vector<int64_t> ls;
                    std::string pe;
                    if (!parse_id_list(val, ls, pe)) return fail("cap=: " + pe);
                    o.cap_layers.assign(ls.begin(), ls.end());
                    std::sort(o.cap_layers.begin(), o.cap_layers.end());
                    o.cap_layers.erase(std::unique(o.cap_layers.begin(), o.cap_layers.end()), o.cap_layers.end());
                }
            } else if (key == "capsite") {
                cap_keys = true;
                o.cap_res = o.cap_mid = o.cap_router = false;
                size_t a = 0;
                for (;;) {
                    const size_t b = std::min(val.find(',', a), val.size());
                    const std::string sname = val.substr(a, b - a);
                    if (sname == "res") o.cap_res = true;
                    else if (sname == "mid") o.cap_mid = true;
                    else if (sname == "router") o.cap_router = true;
                    else return fail("capsite= takes res, mid and/or router");
                    if (b == val.size()) break;
                    a = b + 1;
                }
            } else if (key == "capfrom" || key == "capto") {
                cap_keys = true;
                if (!parse_int64(val, v) || v < 0) return fail(key + "= must be an integer >= 0");
                (key == "capfrom" ? o.cap_from : o.cap_to) = v;
            } else if (key == "capfile") {
                cap_keys = true;
                // percent-decoding, as serve encodes the path
                std::string dec;
                for (size_t q = 0; q < val.size(); ++q) {
                    if (val[q] == '%' && q + 2 < val.size() + 0 && std::isxdigit((unsigned char) val[q + 1]) &&
                        std::isxdigit((unsigned char) val[q + 2])) {
                        dec.push_back((char) std::strtol(val.substr(q + 1, 2).c_str(), nullptr, 16));
                        q += 2;
                    } else if (val[q] == '%') {
                        return fail("capfile=: a percent-encoded path");
                    } else {
                        dec.push_back(val[q]);
                    }
                }
                if (dec.empty()) return fail("capfile=: a percent-encoded path");
                // the path is echoed in CAP and CAPERR lines: a decoded newline or other control character could
                // inject a protocol line (Zeus review 01, S6)
                for (char ch : dec)
                    if ((unsigned char) ch < 0x20 || ch == 0x7f) return fail("capfile=: a control character in the path");
                o.cap_file = dec;
            } else if (key == "cvec" || key == "cvec_scale" || key == "cvec_layers") {
                o.cvec = true;
            } else {
                return fail("unknown SCORE key " + key);
            }
        }
        std::string pe;
        if (!parse_id_list(ids_text, o.ids, pe)) return fail("ids: " + pe);
        if (o.ids.size() < 2) return fail("SCORE needs at least 2 ids");
        if (o.from > (int64_t) o.ids.size() - 1) return fail("from= must be below the number of ids");
        if (cap_keys && !o.capture) return fail("capsite=/capfrom=/capto=/capfile= need cap=");
        return c;
    }
    if (starts_with(line, "PIN")) { c.kind = CommandKind::Pin; return c; }
    if (starts_with(line, "ADAPTER")) { c.kind = CommandKind::Adapter; return c; }
    if (starts_with(line, "SAVE ")) { c.kind = CommandKind::Save; return c; }
    if (starts_with(line, "RESTORE ")) { c.kind = CommandKind::Restore; return c; }
    if (starts_with(line, "BGEN") || starts_with(line, "BSTOP") || starts_with(line, "BYIELD")) {
        c.kind = CommandKind::Batch;
        return c;
    }
    const bool geni = starts_with(line, "GENI ");
    if (!geni && !starts_with(line, "GEN ")) {
        c.kind = CommandKind::Unknown;
        c.error = "expected: GEN <max_new> <id,id,...> or GENI <max_new> <file> <id,id,...>";
        return c;
    }
    c.kind = CommandKind::Gen;
    GenRequest& g = c.gen;
    g.image = geni;
    // Strata: strtoll from after "GEN "/"GENI " (leading spaces allowed); then keys until the first token without '='
    const std::string s(line);
    const char* p = s.c_str() + (geni ? 5 : 4);
    char* endp = nullptr;
    const long long max_new = std::strtoll(p, &endp, 10);
    g.max_new = max_new;
    for (;;) {
        while (*endp == ' ') ++endp;
        const char* start = endp;
        while (*endp != '\0' && *endp != ' ') ++endp;
        if (endp == start) break;
        const std::string tok(start, static_cast<size_t>(endp - start));
        const size_t eq = tok.find('=');
        if (eq == std::string::npos) { endp = const_cast<char*>(start); break; }
        const std::string key = tok.substr(0, eq), val = tok.substr(eq + 1);
        const float fv = std::strtof(val.c_str(), nullptr);
        if (key == "logit_bias") g.logit_bias = val;
        else if (key == "cvec") g.cvec = std::atoi(val.c_str());
        else if (key == "adapter") g.adapter = val;
        else if (key == "cvec_scale") g.cvec_scale = val;
        else if (key == "cvec_layers") g.cvec_layers = val;
        else if (key == "ckpt") g.ckpt = std::atoi(val.c_str()) != 0;
        else if (key == "pin") g.pin = std::max<long long>(0, std::atoll(val.c_str()));
        else if (key == "temperature") g.temperature = fv;
        else if (key == "top_p") g.top_p = fv;
        else if (key == "top_k") g.top_k = std::atoi(val.c_str());
        else if (key == "min_p") g.min_p = fv;
        else if (key == "penalty_last_n") g.penalty_last_n = std::atoi(val.c_str());
        else if (key == "penalty_repeat") g.penalty_repeat = fv;
        else if (key == "penalty_freq") g.penalty_freq = fv;
        else if (key == "penalty_present") g.penalty_present = fv;
        else if (key == "seed") g.seed = std::strtoull(val.c_str(), nullptr, 10);
        else if (key == "pcie_frac") g.pcie_frac = std::clamp((double) fv, 0.0, 1.0);
        else if (key == "spec_min_p") g.spec_min_p = std::clamp((double) fv, 0.0, 1.0);
        else if (key == "aux_cpus") g.aux_cpus = std::atoi(val.c_str()) != 0 ? 1 : 0;
        else if (key == "img_keys") {
            g.img_keys.clear();
            const char* q = val.c_str();
            while (*q != '\0') {
                char* qe = nullptr;
                const unsigned long long v = std::strtoull(q, &qe, 16);
                if (qe == q) { g.img_keys.clear(); break; }
                g.img_keys.push_back(static_cast<uint64_t>(v));
                const bool comma = *qe == ',';
                if (!comma && *qe != '\0') { g.img_keys.clear(); break; }
                q = comma ? qe + 1 : qe;
            }
        }
        // unknown keys are skipped (Strata G:11312)
    }
    if (geni) {
        while (*endp == ' ') ++endp;
        const char* gap = std::strchr(endp, ' ');
        if (gap != nullptr) {
            g.embeddings_path.assign(endp, static_cast<size_t>(gap - endp));
            endp = const_cast<char*>(gap);
        }
    }
    std::string pe;
    if (max_new < 1 || (geni && g.embeddings_path.empty()) || !parse_id_list(endp, g.ids, pe))
        c.error = "bad request: " + (pe.empty() ? std::string("max_new") : pe);
    return c;
}

bool parse_logit_bias(const std::string& text, int64_t vocab, std::vector<float>& out, std::string& error) {
    out.clear();
    if (text.empty() || vocab <= 0) { error = "empty logit_bias or invalid vocabulary"; return false; }
    std::vector<float> bias((size_t) vocab, 0.0f);
    std::vector<bool> seen((size_t) vocab, false);
    const char* p = text.c_str();
    int64_t banned = 0;
    for (;;) {
        if (*p < '0' || *p > '9') { error = "invalid logit_bias token ID"; return false; }
        char* end = nullptr;
        const unsigned long long id = std::strtoull(p, &end, 10);
        if (*end != ':' || id >= (unsigned long long) vocab || seen[(size_t) id]) {
            error = "logit_bias ID outside vocabulary, duplicated, or missing ':'";
            return false;
        }
        p = end + 1;
        const float value = std::strtof(p, &end);
        if (end == p || !std::isfinite(value) || value < -100 || value > 100 || (*end && *end != ',')) {
            error = "invalid logit_bias value (expected -100..100)";
            return false;
        }
        seen[(size_t) id] = true;
        bias[(size_t) id] = value == -100 ? -std::numeric_limits<float>::infinity() : value;
        banned += value == -100;
        if (!*end) break;
        p = end + 1;
    }
    if (banned == vocab) { error = "logit_bias bans the entire vocabulary"; return false; }
    out = std::move(bias);
    return true;
}

std::string validate_gen(const GenRequest& g, int64_t max_context, int64_t n_vocab, bool vision) {
    if (g.image && !vision) return "this engine was started without --vision";
    const int64_t n = static_cast<int64_t>(g.ids.size());
    if (max_context < 8 || n > max_context - 8 || g.max_new > max_context - 8 - n)
        return fmt("prompt (%lld tokens) + max_new (%lld) exceeds the context (%lld)", (long long) n,
                   (long long) g.max_new, (long long) max_context);
    for (int64_t t : g.ids)
        if (t < 0 || t >= n_vocab) return "a token id is outside the vocabulary";
    return {};
}

std::string info_line(const InfoFields& f) {
    std::string s = "INFO logit_bias=" + std::string(f.logit_bias ? "1" : "0");
    s += " context=" + std::to_string(f.context) + " kv=" + f.kv;
    s += " expert_slots=" + std::to_string(f.expert_slots) + " expert_cache_mib=" + std::to_string(f.expert_cache_mib);
    s += " spec=" + std::to_string(f.spec) + " mtp_max=" + std::to_string(f.mtp_max);
    s += " vram_free_mib=" + std::to_string(f.vram_free_mib) + " arena_mib=" + std::to_string(f.arena_mib);
    s += " pool_workers=" + std::to_string(f.pool_workers);
    s += fmt(" pcie_frac=%.2f spec_min_p=%.2f", f.pcie_frac, f.spec_min_p);
    s += " conversation_cache_mib=" + std::to_string(f.conversation_cache_mib) +
         " conversation_cache_slots=" + std::to_string(f.conversation_cache_slots) +
         " conversation_cache_min_free_mib=" + std::to_string(f.conversation_cache_min_free_mib) +
         " conversation_cache_min_tokens=" + std::to_string(f.conversation_cache_min_tokens);
    if (f.cpu_prefix) s += " cpu_prefix=1";
    s += " vram_elastic=0 mode=" + f.mode + " engine=" + f.engine + "\n";
    return s;
}

std::string ready_line(int64_t max_context) { return "READY " + std::to_string(max_context) + " stop\n"; }
std::string token_line(int64_t id) { return "T " + std::to_string(id) + "\n"; }
std::string pp_line(int64_t done, int64_t total, double ms, double tok_s) {
    return fmt("PP %lld %lld %.0f %.1f\n", (long long) done, (long long) total, ms, tok_s);
}
std::string resume_line(int64_t reused) { return "RESUME " + std::to_string(reused) + "\n"; }

const char* finish_name(Finish f) {
    switch (f) {
        case Finish::Stop: return "stop";
        case Finish::Length: return "length";
        case Finish::Cancel: return "cancel";
        case Finish::Nonfinite: return "nonfinite";
    }
    return "stop";
}

std::string done_line(const DoneFields& d) {
    return fmt("DONE %lld %lld %.1f %.1f %s %lld %lld %lld\n", (long long) d.generated, (long long) d.prompt_tokens,
               d.prompt_ms, d.decode_ms, finish_name(d.finish), (long long) d.drafts_accepted,
               (long long) d.drafts_offered, (long long) d.reused);
}

bool is_kill_on_sight(std::string_view line) {
    for (auto p : kKillPrefixes)
        if (starts_with(line, p)) return true;
    return false;
}

std::string err_line(std::string_view msg) {
    std::string s = "ERR " + std::string(msg);
    for (char& ch : s)
        if (ch == '\n' || ch == '\r') ch = ' ';
    if (is_kill_on_sight(s)) s = "ERR refused (" + std::string(msg.substr(0, msg.find_first_of("\r\n"))) + ")";
    return s + "\n";
}

std::string fatal_verify_line(FatalVerify kind, int layer) {
    if (kind == FatalVerify::TimedOut) return "ERR verify: timed out at layer " + std::to_string(layer) + "\n";
    return "ERR verify: an earlier window never finished\n";
}

}  // namespace qe::protocol
