// CPU pilot for SC117 Qwen4. Istos owns the line protocol, resets, admission,
// greedy decoding and working-set regulator. The pinned llama.cpp library
// supplies the tokenizer, GGUF mapping, CPU operators and model graph.
#include "cpu_backend.hpp"
#include "llama.h"
#include "phase_trace.h"
#include "ggml-backend.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace qe::cpu {
using namespace std::chrono;
using Clock = steady_clock;
using Outcome = serve::GenOutcome;

int greedy(const float* logits, int n) {
    if (!logits || n <= 0) return -1;
    int best = 0;
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(logits[i])) return -1;
        if (logits[i] > logits[best]) best = i;
    }
    return best;
}

bool supported(const protocol::GenRequest& r) {
    return !r.image && !r.logit_bias && !r.cvec_scale && !r.cvec_layers && !r.pcie_frac &&
        !r.spec_min_p && r.aux_cpus < 0 && (!r.adapter || *r.adapter == "none") &&
        r.temperature == 0 && r.penalty_repeat == 1 && r.penalty_freq == 0 && r.penalty_present == 0;
}

namespace {
struct Library {
    Library() {
        llama_log_set([](ggml_log_level level, const char* msg, void*) {
            if (level == GGML_LOG_LEVEL_ERROR) std::fputs(msg, stderr);
        }, nullptr);
        llama_backend_init();
    }
    ~Library() { llama_backend_free(); }
};
// Phase boundaries follow the request, including a one-row prefill tail.
// The CPU backend executes synchronously on this thread. Never publish a
// partial timing record or keep a pointer to counters after a failed graph.
struct Phase {
    istos_phases p{};
    int64_t calls = 0, elapsed = 0;
    void report(const char* which) const {
        if (calls && !p.nodes) throw std::runtime_error("CPU phase counters unavailable");
        std::fprintf(stderr, "PHASE %s calls=%lld nodes=%lld head_us=%lld qkv_us=%lld routed_us=%lld "
                     "hc_us=%lld other_us=%lld barrier_us=%lld eval_us=%lld\n",
                     which, calls, p.nodes, p.head, p.qkv, p.routed, p.hc, p.other, p.barrier, elapsed);
    }
};
struct Scope {
    Phase& phase;
    const int64_t start = ggml_time_us();
    explicit Scope(Phase& value) : phase(value) { istos_cpu_trace(&phase.p); }
    ~Scope() {
        istos_cpu_trace(nullptr);
        phase.elapsed += ggml_time_us() - start;
        ++phase.calls;
    }
};
class Host final : public Engine {
    Library lib;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model{nullptr, llama_model_free};
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx{nullptr, llama_free};
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch{nullptr, llama_batch_ext_free};
    const llama_vocab* vocab = nullptr;
    int workers, batch_size, context_size;
    bool profile;

    void eval(const llama_token* t, int n, int pos) {
        auto* b = batch.get();
        llama_batch_ext_clear(b);
        for (int i = 0; i < n; ++i) {
            llama_pos p = pos + i;
            if (llama_batch_ext_add_token(b, 0, t[i]) != i || !llama_batch_ext_set_pos(b, i, &p))
                throw std::runtime_error("batch input rejected");
        }
        if (!llama_batch_ext_set_output_logits(b, n - 1, true) ||
            llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b) != 0)
            throw std::runtime_error("CPU forward pass failed");
    }

public:
    explicit Host(const Options& o)
        : workers(o.threads), batch_size(o.batch), context_size(o.context_size), profile(o.profile) {
        if (batch_size != 16 && batch_size != 32 && batch_size != 34)
            throw std::invalid_argument("unsupported CPU batch");
        if (!valid_context_size(context_size))
            throw std::invalid_argument("unsupported CPU context");
        if (!llama_supports_mmap() || ggml_backend_dev_count() != 1 ||
            ggml_backend_dev_type(ggml_backend_dev_get(0)) != GGML_BACKEND_DEVICE_TYPE_CPU)
            throw std::runtime_error("expected precisely one CPU backend with mapped-file support");
        auto mp = llama_model_default_params();
        mp.load_mode = LLAMA_LOAD_MODE_MMAP;
        mp.lazy_mode = LLAMA_LAZY_MODE_ON;
        mp.n_gpu_layers = 0;
        mp.use_extra_bufts = false;
        mp.check_tensors = false;
        mp.load_mtp = false;
        const char* paths[] = {o.model.c_str(), o.table.c_str()};
        model.reset(llama_model_load_from_splits(paths, 2, mp));
        if (!model) throw std::runtime_error("could not map the IQ3_XXS model and PLE table");
        char arch[64]{};
        vocab = llama_model_get_vocab(model.get());
        if (llama_model_meta_val_str(model.get(), "general.architecture", arch, sizeof(arch)) < 0 ||
            std::string(arch) != "qwen4exp" || !vocab || llama_vocab_n_tokens(vocab) != vocab_size ||
            llama_model_n_embd(model.get()) != 2048 || llama_model_n_layer(model.get()) != 40)
            throw std::runtime_error("unexpected Qwen4 model geometry");
        auto cp = llama_context_default_params();
        cp.n_ctx = static_cast<decltype(cp.n_ctx)>(context_size);
        cp.n_batch = cp.n_ubatch = batch_size;
        cp.n_seq_max = 1;
        cp.n_threads = cp.n_threads_batch = workers;
        cp.offload_kqv = cp.op_offload = false;
        cp.type_k = cp.type_v = GGML_TYPE_F16;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        ctx.reset(llama_init_from_model(model.get(), cp));
        if (!ctx || !llama_get_memory(ctx.get())) throw std::runtime_error("CPU context creation failed");
        batch.reset(llama_batch_ext_init(ctx.get()));
        if (!batch) throw std::runtime_error("batch allocation failed");
    }

    int64_t n_vocab() const override { return vocab_size; }
    bool placement_fixed() const override { return true; }
    protocol::InfoFields info() const override {
        protocol::InfoFields f;
        f.context = context_size;
        f.kv = "fp16";
        f.pool_workers = workers;
        f.engine = "istos-cpu-qwen4";
        f.mode = "cpu";
        return f;
    }
    std::vector<int64_t> format(const std::string& text) const override {
        if (text.empty() || text.size() > 4096) throw std::length_error("empty or long input");
        std::vector<llama_token> ids(static_cast<size_t>(context_size));
        std::vector<int64_t> result;
        auto add = [&](const std::string& s, bool special) {
            const int n = llama_tokenize(vocab, s.data(), static_cast<int>(s.size()), ids.data(), context_size,
                                         false, special);
            if (n < 0) throw std::length_error("input too long");
            result.insert(result.end(), ids.begin(), ids.begin() + n);
        };
        add("<|im_start|>user\n", true);
        add(text, false);
        add("<|im_end|>\n<|im_start|>assistant\n<think></think>", true);
        return result;
    }
    bool terminal(int32_t id) const override { return id == 248044 || id == 248046; }
    std::string piece(int32_t id) const override {
        if (terminal(id)) return {};
        char buf[4096];
        const int n = llama_token_to_piece(vocab, id, buf, sizeof(buf), 0, false);
        if (n < 0) throw std::runtime_error("unable to render token");
        return std::string(buf, static_cast<size_t>(n));
    }

    Outcome generate(const protocol::GenRequest& r, const serve::LineOut& out,
                     const std::atomic<bool>& stop) override {
        Outcome result;
        auto& d = result.done;
        d.prompt_tokens = static_cast<int64_t>(r.ids.size());
        const auto invalid = protocol::validate_gen(r, context_size, vocab_size, false);
        if (!invalid.empty() || !supported(r) || r.max_new < 1 || r.ids.empty()) {
            result.kind = Outcome::Kind::Refused;
            result.error = invalid.empty() ? "CPU pilot accepts plain greedy text only" : invalid;
            return result;
        }
        d.finish = protocol::Finish::Cancel;
        if (stop.load()) return result;
        llama_memory_clear(llama_get_memory(ctx.get()), true);
        std::vector<llama_token> ids;
        ids.reserve(r.ids.size());
        for (const auto id : r.ids) ids.push_back(static_cast<llama_token>(id));
        const int n = static_cast<int>(ids.size());
        Phase prompt, decode;
        auto step = [&](Phase& phase, const llama_token* tokens, int count, int pos) {
            if (!profile) return eval(tokens, count, pos);
            Scope measured(phase);
            eval(tokens, count, pos);
        };
        const auto start = Clock::now();
        for (int pos = 0; pos < n; ) {
            if (stop.load()) return result;
            const int count = std::min(n - pos, batch_size);
            step(prompt, ids.data() + pos, count, pos);
            pos += count;
            d.prompt_ms = duration<double, std::milli>(Clock::now() - start).count();
            out(protocol::pp_line(pos, n, d.prompt_ms, 1000.0 * pos / std::max(d.prompt_ms, 0.001)));
        }
        Clock::time_point first{};
        for (int i = 0; i < r.max_new; ++i) {
            if (stop.load()) break;
            auto token = greedy(llama_get_logits_ith(ctx.get(), -1), vocab_size);
            if (token < 0) { d.finish = protocol::Finish::Nonfinite; break; }
            if (i == 0) first = Clock::now();
            out(protocol::token_line(token));
            ++d.generated;
            if (terminal(token)) { d.finish = protocol::Finish::Stop; break; }
            if (d.generated == r.max_new) { d.finish = protocol::Finish::Length; break; }
            if (stop.load()) break;
            step(decode, &token, 1, n + i);
        }
        if (d.generated) d.decode_ms = duration<double, std::milli>(Clock::now() - first).count();
        if (profile && d.finish != protocol::Finish::Cancel && d.finish != protocol::Finish::Nonfinite) {
            prompt.report("pp");
            decode.report("decode");
            std::fflush(stderr);
        }
        return result;
    }
};
} // namespace
std::unique_ptr<Engine> load(Options o) { return std::make_unique<Host>(o); }
} // namespace qe::cpu
