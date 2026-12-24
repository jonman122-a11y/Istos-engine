#include <cmath>
#include <string>
#include <vector>

#include "engine/protocol.hpp"
#include "engine/serve_loop.hpp"
#include "engine/resource_control.hpp"
#include "model/dflash2_tap_check.hpp"
#include <limits>
#include "qe_test.hpp"

using namespace qe::protocol;
using qe::serve::GenOutcome;

namespace {

// Representative engine startup arguments. The parser does not open these fixtures.
std::vector<std::string> example_argv() {
    return {"--serve", "--pack", "fixtures/packs/iq3_s", "--native", "fixtures/model-00001-of-00002.gguf",
            "--ple-gguf", "fixtures/model-00002-of-00002.gguf", "--expert-profile", "fixtures/profile.bin",
            "--expert-cache", "3800", "--prefill", "auto", "--spec", "4", "--mtp", "fixtures/mtp",
            "--max-context", "73728", "--kv", "int8", "--mmap-experts", "--vision", "--spec-min-p", "0.5",
            "--pool-workers", "4", "--adapt-every", "2", "--adapt-swaps", "160", "--adapt-decay", "0.97",
            "--resident-budget-gib", "28", "--short-read", "16", "--conversation-cache-mib", "3072",
            "--conversation-cache-slots", "2", "--conversation-cache-min-tokens", "8192"};
}

bool has(const std::vector<std::string>& v, const std::string& s) {
    for (const auto& x : v) if (x == s) return true;
    return false;
}

}  // namespace

TEST(dflash2_tap_positions_and_feature_summaries) {
    namespace check = qe::model::dflash2_check;
    int64_t pos = 7;
    CHECK(check::position(nullptr, pos) && pos == -1);
    CHECK(check::position("0", pos) && pos == 0);
    CHECK(check::position("118", pos) && pos == 118);
    for (const char* invalid : {"-1", "", " 1", "1x", "99999999999999999999"}) CHECK(!check::position(invalid, pos));

    check::Features values{};
    values[0].fill(2.0f);
    values[1] = values[0];
    values[2].fill(-2.0f);
    values[3][0] = std::numeric_limits<float>::quiet_NaN();
    values[3][1] = std::numeric_limits<float>::infinity();
    values[4][7] = 1.0f;
    const auto s = check::summarize(values);
    CHECK(s[0].nonzero == check::width && s[0].rms == 2.0 && s[0].min_delta == -1.0);
    CHECK(s[1].min_delta == 0.0 && s[1].sketch == s[0].sketch);
    CHECK(s[2].min_delta == 2.0 && s[2].sketch[0] == -s[0].sketch[0]);
    CHECK(s[3].finite == check::width - 2 && s[3].nonzero == 0 && s[3].rms == 0.0);
    CHECK(s[4].nonzero == 1 && std::abs(s[4].sketch[0]) == 1.0);
}

TEST(args_accept_the_example_argv) {
    auto r = parse_engine_args(example_argv());
    CHECK(r.ok);
    CHECK(r.args.serve);
    CHECK(r.args.max_context == 73728);
    CHECK(r.args.kv == "int8");
    CHECK(r.args.expert_cache == 3800);
    CHECK(r.args.spec == 4);
    CHECK(r.args.vision);
    CHECK(r.args.pool_workers == 4);
    CHECK(r.args.resident_budget_gib == 28.0);
    CHECK(r.args.conversation_cache_slots == 2);
    CHECK(r.args.native_gguf == "fixtures/model-00001-of-00002.gguf");
    CHECK(has(r.args.ignored, "--prefill auto"));
    CHECK(r.args.adapt_every == 2 && r.args.adapt_swaps == 160 && r.args.adapt_decay == 0.97);
    CHECK(r.args.mode == "fast");
}

TEST(args_say_when_an_expert_moves_in) {
    const auto before = parse_engine_args(example_argv());
    CHECK(before.ok && before.args.adapt_min_use == 2.0 && before.args.adapt_min_gain == 1.5);
    auto argv = example_argv();
    argv.insert(argv.end(), {"--adapt-min-use", "0.9", "--adapt-min-gain", "0.1"});
    const auto set = parse_engine_args(argv);
    CHECK(set.ok && set.args.adapt_min_use == 0.9 && set.args.adapt_min_gain == 0.1);
    for (const char* flag : {"--adapt-min-use", "--adapt-min-gain"}) {
        CHECK(!parse_engine_args({"--serve", flag}).ok);
        CHECK(!parse_engine_args({"--serve", flag, "-1"}).ok);
        CHECK(!parse_engine_args({"--serve", flag, "often"}).ok);
    }
}

TEST(args_accept_every_strata_flag) {
    // every flag in the extracted table parses with the right number of values (numbers are valid everywhere)
    const char* sample[] = {"--adapt-async", "--control-vector-layer-range", "--no-pool", "--gpu-stages",
                            "--expert-cache-device3", "--prompt-cache-tail", "--lookup-chain-min", "--keep-canonical"};
    for (const char* f : sample) {
        auto k = strata_flag_arity(f);
        CHECK(k.has_value());
        if (!k) continue;
        std::vector<std::string> argv{f};
        for (int i = 0; i < *k; ++i) argv.push_back("1");
        auto r = parse_engine_args(argv);
        CHECK(r.ok);
    }
    CHECK(strata_flag_arity("--control-vector-layer-range") == 2);
    CHECK(strata_flag_arity("--serve") == 0);
    CHECK(!strata_flag_arity("--model").has_value());
}

TEST(args_refuse_like_strata) {
    auto r = parse_engine_args({"--serve", "--max-neww", "16"});
    CHECK(!r.ok);
    CHECK(r.exit_code == 2);
    CHECK(r.error == "unknown argument: --max-neww");
    r = parse_engine_args({"--pack"});
    CHECK(!r.ok && r.error == "--pack needs a value");
    r = parse_engine_args({"--control-vector-layer-range", "3"});
    CHECK(!r.ok);
    r = parse_engine_args({"--max-context", "big"});
    CHECK(!r.ok);
    r = parse_engine_args({"--mode", "canonical"});
    CHECK(r.ok && r.args.mode == "canonical");
    r = parse_engine_args({"--mode", "turbo"});
    CHECK(!r.ok);
}

TEST(args_qwen4_dflash2) {
    const auto good = parse_engine_args({"--dflash2", "draft-directory", "--spec", "8"});
    CHECK(good.ok && good.args.dflash2_dir == "draft-directory");
    CHECK(!parse_engine_args({"--dflash2", "--spec", "8"}).ok);
    CHECK(!parse_engine_args({"--dflash2", "d", "--spec", "1"}).ok);
    CHECK(!parse_engine_args({"--dflash2", "d", "--spec", "9"}).ok);
    CHECK(!parse_engine_args({"--mtp", "m", "--dflash2", "d", "--spec", "8"}).ok);
    CHECK(!parse_engine_args({"--dflash2", "d", "--spec", "8", "--spec-min-p", "0.5"}).ok);
}

TEST(gen_keys_and_ids) {
    auto c = parse_command("GEN 512 temperature=0.6 top_p=0.95 future_key=7 ckpt=0 pin=12 1,2,3");
    CHECK(c.kind == CommandKind::Gen);
    CHECK(c.error.empty());
    CHECK(c.gen.max_new == 512);
    CHECK(c.gen.temperature == 0.6f);
    CHECK(c.gen.top_p == 0.95f);
    CHECK(c.gen.top_k == 20);   // Strata's default
    CHECK(c.gen.ckpt == 0);
    CHECK(c.gen.pin == 12);
    CHECK(c.gen.ids == (std::vector<int64_t>{1, 2, 3}));
    CHECK(c.gen.sampled());

    c = parse_command("GEN 4 7\r");
    CHECK(c.error.empty() && c.gen.ids == std::vector<int64_t>{7} && !c.gen.sampled());

    c = parse_command("GEN 8 top_k=5 seed=99 penalty_repeat=1.1 penalty_last_n=64 logit_bias=5:-1 adapter=a1 9 10");
    CHECK(c.gen.top_k == 5 && c.gen.seed == 99 && c.gen.penalty_last_n == 64);
    CHECK(c.gen.logit_bias == std::optional<std::string>("5:-1"));
    CHECK(c.gen.adapter == std::optional<std::string>("a1"));
    CHECK(c.gen.ids == (std::vector<int64_t>{9, 10}));

    c = parse_command("GEN 8 pcie_frac=1.7 spec_min_p=-1 aux_cpus=5 1");
    CHECK(*c.gen.pcie_frac == 1.0 && *c.gen.spec_min_p == 0.0 && c.gen.aux_cpus == 1);
}

TEST(geni_path_and_img_keys) {
    auto c = parse_command("GENI 64 img_keys=ab12,ff fixtures/emb.bin 1,248056,248056,2");
    CHECK(c.kind == CommandKind::Gen && c.gen.image);
    CHECK(c.error.empty());
    CHECK(c.gen.embeddings_path == "fixtures/emb.bin");
    CHECK(c.gen.img_keys == (std::vector<uint64_t>{0xab12, 0xff}));
    CHECK(c.gen.ids.size() == 4);
    c = parse_command("GENI 64 img_keys=zz,1 fixtures/emb.bin 1");
    CHECK(c.gen.img_keys.empty());
    c = parse_command("GENI 64 fixtures/emb.bin");
    CHECK(!c.error.empty());   // no ids after the path
}

TEST(gen_refusals) {
    CHECK(parse_command("GEN 0 1,2").error == "bad request: max_new");
    CHECK(parse_command("GEN x 1,2").error == "bad request: max_new");
    CHECK(parse_command("GEN 5 1,-2").error == "bad request: invalid token id: expected an integer in [0, 2147483647]");
    CHECK(parse_command("GEN 5 1,abc").error.find("invalid token id") != std::string::npos);
    CHECK(parse_command("GEN 5 ").error == "bad request: token list was empty");
    CHECK(parse_command("HELLO").kind == CommandKind::Unknown);
    CHECK(parse_command("HELLO").error.rfind("expected: GEN", 0) == 0);

    GenRequest g;
    g.max_new = 10;
    g.ids = {1, 2, 3};
    CHECK(validate_gen(g, 100, 1000, false).empty());
    CHECK(validate_gen(g, 20, 1000, false) == "prompt (3 tokens) + max_new (10) exceeds the context (20)");
    g.ids = {1, 1000};
    CHECK(validate_gen(g, 100, 1000, false) == "a token id is outside the vocabulary");
    g.ids = {1};
    g.image = true;
    CHECK(validate_gen(g, 100, 1000, false) == "this engine was started without --vision");
    g.image = false;
    g.temperature = 0.7f;
    g.top_k = 65;   // the sampler itself widens 0 or more than 64 to 64: not a refusal
    CHECK(validate_gen(g, 100, 1000, false).empty());
}

TEST(vram_and_other_commands) {
    auto c = parse_command("VRAM");
    CHECK(c.kind == CommandKind::Vram && c.error.empty() && !c.vram_reserve);
    c = parse_command("VRAM 3772");
    CHECK(c.vram_reserve == std::optional<int64_t>(3772));
    c = parse_command("VRAM -5");
    CHECK(c.error == "expected: VRAM [reserve_mib]");
    CHECK(parse_command("QUIT").kind == CommandKind::Quit);
    CHECK(parse_command("STOP\r").kind == CommandKind::Stop);
    CHECK(parse_command("SCORE from=1 topk=1 ckpt=0 1,2").kind == CommandKind::Score);
    CHECK(parse_command("PIN 1").kind == CommandKind::Pin);
    CHECK(parse_command("ADAPTER LIST").kind == CommandKind::Adapter);
    CHECK(parse_command("BGEN 0 4 1").kind == CommandKind::Batch);
}

TEST(output_lines) {
    CHECK(ready_line(73728) == "READY 73728 stop\n");
    CHECK(token_line(248046) == "T 248046\n");
    CHECK(pp_line(512, 2048, 1234.4, 414.75) == "PP 512 2048 1234 414.8\n");
    CHECK(resume_line(100) == "RESUME 100\n");
    DoneFields d;
    d.generated = 3;
    d.prompt_tokens = 10;
    d.prompt_ms = 12.34;
    d.decode_ms = 5;
    d.finish = Finish::Cancel;
    d.reused = 4;
    CHECK(done_line(d) == "DONE 3 10 12.3 5.0 cancel 0 0 4\n");
    InfoFields f;
    f.context = 73728;
    f.kv = "int8";
    f.engine = "istos-0.0.1";
    const std::string info = info_line(f);
    CHECK(info.rfind("INFO logit_bias=0 context=73728 kv=int8 ", 0) == 0);
    CHECK(info.find("batch_slots") == std::string::npos);
    CHECK(info.find(" engine=istos-0.0.1\n") != std::string::npos);
}

TEST(err_lines_never_kill_by_accident) {
    CHECK(err_line("bad request: max_new") == "ERR bad request: max_new\n");
    CHECK(err_line("two\nlines") == "ERR two lines\n");
    const std::string sneaky = err_line("verify: timed out at layer 7");
    CHECK(!is_kill_on_sight(sneaky));
    CHECK(sneaky.rfind("ERR ", 0) == 0);
    CHECK(!is_kill_on_sight(err_line("verify batch: an earlier window never finished")));
    CHECK(is_kill_on_sight(fatal_verify_line(FatalVerify::TimedOut, 12)));
    CHECK(is_kill_on_sight(fatal_verify_line(FatalVerify::EarlierWindow, 0)));
    CHECK(!is_kill_on_sight("ERR verify: something else"));
}

TEST(score_command_parsing) {
    auto c = parse_command("SCORE from=1 topk=5 cands=7,9 det=1 ckpt=0 10,11,12");
    CHECK(c.kind == CommandKind::Score && c.error.empty());
    CHECK(c.score.from == 1 && c.score.topk == 5 && c.score.det);
    CHECK(c.score.cands == (std::vector<int32_t>{7, 9}));
    CHECK(c.score.ids == (std::vector<int64_t>{10, 11, 12}));
    CHECK(parse_command("SCORE from=3 1,2,3").error == "score: from= must be below the number of ids");
    CHECK(parse_command("SCORE from=0 1,2").error == "score: from= must be an integer >= 1");
    CHECK(parse_command("SCORE topk=65 1,2").error == "score: topk= must be 0..64");
    CHECK(parse_command("SCORE bogus=1 1,2").error == "score: unknown SCORE key bogus");
    CHECK(parse_command("SCORE from=1 1,2 extra").error == "score: the ids must be the last field");
    CHECK(parse_command("SCORE from=1 7").error == "score: SCORE needs at least 2 ids");
    CHECK(parse_command("SCORE ckpt=1 1,2").error.find("ckpt=0") != std::string::npos);
    auto cc = parse_command("SCORE cap=47,46 capsite=res capfrom=0 capto=1 capfile=C%3A%5Cx%20y.cap 1,2");
    CHECK(cc.error.empty() && cc.score.capture && cc.score.cap_layers == (std::vector<int>{46, 47}));
    CHECK(cc.score.cap_file == "C:\\x y.cap" && cc.score.cap_from == 0 && cc.score.cap_to == 1 && !cc.score.cap_router);
    CHECK(parse_command("SCORE capfile=x 1,2").error == "score: capsite=/capfrom=/capto=/capfile= need cap=");
    CHECK(parse_command("SCORE cap=all capsite=res,router 1,2").score.cap_router);
    const auto between = parse_command("SCORE cap=all capsite=mid,router 1,2").score;
    CHECK(between.cap_mid && between.cap_router && !between.cap_res);
    CHECK(parse_command("SCORE cap=all capsite=middle 1,2").error == "score: capsite= takes res, mid and/or router");
    CHECK(parse_command("SCORE adapter=a1 1,2").score.adapter == std::optional<std::string>("a1"));
}

// ------------------------------------------------------------------------------------------- the serve loop
namespace {

struct FakeBackend : qe::serve::Backend {
    bool caching = false;
    unsigned resets = 0;
    bool reset() override { ++resets; return caching; }
    bool placement_fixed() const override { return true; }   // a test double that states its guarantee
    int requests = 0;
    std::function<void(int step)> on_step;   // test hook (e.g. push STOP mid-request)
    GenOutcome::Kind next_kind = GenOutcome::Kind::Done;
    int64_t n_vocab() const override { return 1000; }
    InfoFields info() const override {
        InfoFields f;
        f.context = 64;
        f.kv = "int8";
        f.engine = "fake";
        f.cpu_prefix = caching;
        return f;
    }
    GenOutcome score(const ScoreRequest& req, const qe::serve::LineOut& out, const std::atomic<bool>& stop) override {
        GenOutcome r;
        int64_t rows = 0;
        for (int64_t i = req.from; i < (int64_t) req.ids.size(); ++i) {
            if (stop.load()) { r.done.finish = Finish::Cancel; break; }
            out("SC " + std::to_string(i) + " " + std::to_string(req.ids[(size_t) i]) + " -1.000000000 1\n");
            ++rows;
        }
        r.done.generated = rows;
        return r;
    }
    GenOutcome generate(const GenRequest& req, const qe::serve::LineOut& out,
                        const std::atomic<bool>& stop) override {
        ++requests;
        GenOutcome r;
        r.kind = next_kind;
        if (r.kind != GenOutcome::Kind::Done) {
            r.error = r.kind == GenOutcome::Kind::Fatal ? "a CUDA fault" : "busy";
            return r;
        }
        out(pp_line((int64_t) req.ids.size(), (int64_t) req.ids.size(), 1, 1));
        int64_t made = 0;
        r.done.finish = Finish::Length;
        for (int64_t i = 0; i < req.max_new; ++i) {
            if (on_step) on_step((int) i);
            if (stop.load()) { r.done.finish = Finish::Cancel; break; }
            out(token_line(100 + i));
            ++made;
        }
        r.done.generated = made;
        r.done.prompt_tokens = (int64_t) req.ids.size();
        return r;
    }
};

struct Rig {
    FakeBackend be;
    qe::serve::LineQueue q;
    std::vector<std::string> out;
    int run(std::vector<std::string> lines, bool eof = true) {
        for (auto& l : lines) q.push_line(l);
        if (eof) q.push_eof();
        qe::serve::LoopOptions o;
        o.max_context = 64;
        return qe::serve::run_serve(be, o, q, [&](const std::string& s) { out.push_back(s); });
    }
};

}  // namespace

TEST(desktop_cache_wipe_is_explicit_and_serial) {
    Rig a;
    CHECK(a.run({"RESET"}) == 0);
    CHECK(a.be.resets == 0 && a.out.back().rfind("ERR ", 0) == 0);
    Rig b;
    b.be.caching = true;
    CHECK(b.run({"GEN 1 2,3", "RESET", "RESET other"}) == 0);
    CHECK(b.out.front().find(" cpu_prefix=1 ") != std::string::npos);
    CHECK(b.be.requests == 1 && b.be.resets == 1);
    CHECK(b.out[b.out.size()-2] == "RESET OK\n");
    CHECK(b.out.back().rfind("ERR ", 0) == 0);
}

TEST(desktop_pacing_has_expiry_and_limits) {
    using namespace qe::resources;
    CHECK(level((100U << 2) | 2U, 125) == 2);
    CHECK(level((100U << 2) | 1U, 126) == 0);
    CHECK(level((100U << 2) | 3U, 101) == 0);
    CHECK(level((100U << 2) | 2U, 99) == 0);
    CHECK(level(0xfffffffdU, 0) == 1);
    unsigned credit = 0;
    CHECK(budget(1, 64, credit) == 0);
    CHECK(budget(1, 64, credit) == 16);
    CHECK(budget(2, 60000, credit) == 120);
    CHECK(budget(0, 60000, credit) == 0 && credit == 0);
}

TEST(dflash_rejects_mtp_threshold_before_touching_backend_state) {
    for (bool dflash : {false, true}) {
        Rig r;
        r.q.push_line("GEN 1 adapter=a 1,2");
        r.q.push_line("GEN 1 adapter=b spec_min_p=0.5 1,2,3");
        r.q.push_line("GEN 1 adapter=b spec_min_p=0 1,2,3");
        r.q.push_eof();
        qe::serve::LoopOptions options;
        options.max_context = 64;
        options.adapter_slots = 2;
        options.dflash2 = dflash;
        CHECK(qe::serve::run_serve(r.be, options, r.q, [&](const std::string& s) { r.out.push_back(s); }) == 0);
        CHECK(r.be.requests == (dflash ? 2 : 3));
        if (dflash) {
            CHECK(r.out.size() == 9);
            CHECK(r.out.size() > 5 && r.out[5].rfind("ERR spec_min_p", 0) == 0);
        }
        CHECK(!r.out.empty() && r.out.back().rfind("DONE ", 0) == 0);
    }
}

TEST(serve_handshake_and_gen) {
    Rig r;
    CHECK(r.run({"GEN 2 1,2,3", "QUIT", "GEN 2 1"}) == 0);
    CHECK(r.out.size() >= 6);
    CHECK(r.out[0].rfind("INFO ", 0) == 0);
    CHECK(r.out[1] == "READY 64 stop\n");
    CHECK(r.out[2].rfind("PP 3 3", 0) == 0);
    CHECK(r.out[3] == "T 100\n");
    CHECK(r.out[4] == "T 101\n");
    CHECK(r.out[5].rfind("DONE 2 3 ", 0) == 0 && r.out[5].find(" length ") != std::string::npos);
    CHECK(r.out.size() == 6);   // QUIT ended the loop: the last GEN was never served
    CHECK(r.be.requests == 1);
}

TEST(serve_refusals_stay_up) {
    Rig r;
    CHECK(r.run({"VRAM 3772", "GEN 0 1", "GEN 70 1,2", "BOGUS", "PIN 1", "SCORE from=1 1,2", "ADAPTER LIST",
                 "SAVE x", "GEN 1 5"}) == 0);
    // INFO, READY, then one answer line per refused command, then the last GEN's PP, T, DONE
    CHECK(r.out[2].rfind("ERR VRAM needs an engine started with --vram-elastic", 0) == 0);
    CHECK(r.out[3] == "ERR bad request: max_new\n");
    CHECK(r.out[4] == "ERR prompt (2 tokens) + max_new (70) exceeds the context (64)\n");
    CHECK(r.out[5].rfind("ERR expected: GEN", 0) == 0);
    CHECK(r.out[6] == "PIN 1\n");
    CHECK(r.out[7] == "SC 1 2 -1.000000000 1\n");
    CHECK(r.out[8].rfind("DONE score 1 2 ", 0) == 0);
    CHECK(r.out[9] == "ERR adapter: this engine was started without --adapter-slots\n");
    CHECK(r.out[10].rfind("SERR invalid 0 ", 0) == 0);
    CHECK(r.out.back().rfind("DONE 1 1 ", 0) == 0);
    CHECK(r.be.requests == 1);
    for (const auto& l : r.out) CHECK(!is_kill_on_sight(l));
}

TEST(serve_stop_semantics) {
    Rig r;
    // a STOP before the request is stale; a STOP during decode ends it with cancel
    r.be.on_step = [&](int step) { if (step == 2) r.q.push_line("STOP"); };
    CHECK(r.run({"STOP", "GEN 10 1"}) == 0);
    int tokens = 0;
    for (const auto& l : r.out) tokens += l.rfind("T ", 0) == 0;
    CHECK(tokens == 2);
    CHECK(r.out.back().find(" cancel ") != std::string::npos);
    CHECK(r.out.back().rfind("DONE 2 1 ", 0) == 0);
}

TEST(serve_idle_yields_to_input_and_eof) {
    qe::serve::LineQueue q;
    int slices = 0;
    q.idle_step = [&] {
        // Synchronously push from a callback to prove the queue lock is free.
        if (++slices == 2) {
            q.push_line("GEN 2 3");
            q.push_line("STOP");
            q.push_line("RESET");
            q.push_eof();
        }
        return slices < 3;
    };
    std::string line;
    q.push_line("INFO");
    CHECK(q.pop(line) && line == "INFO" && slices == 0);
    CHECK(q.pop(line) && line == "GEN 2 3" && slices == 2);
    q.begin_request();
    CHECK(q.stop_flag().load());
    CHECK(q.pop(line) && line == "RESET" && slices == 2);
    CHECK(!q.pop(line) && slices == 2);
}

TEST(serve_stop_queued_request) {
    // Zeus review 01, S3: a STOP that arrives while its request is still queued cancels that request, not the one
    // running before it
    {
        Rig r;
        CHECK(r.run({"GEN 5 1", "STOP"}) == 0);
        CHECK(r.out.back().find(" cancel ") != std::string::npos);
        CHECK(r.out.back().rfind("DONE 0 1 ", 0) == 0);
    }
    {
        Rig r;
        bool sent = false;
        r.be.on_step = [&](int step) { if (step == 1 && !sent) { sent = true; r.q.push_line("STOP"); } };
        CHECK(r.run({"GEN 3 1", "GEN 3 2"}) == 0);   // the STOP comes after both lines: aimed at the second
        int done = 0, cancels = 0;
        for (const auto& l : r.out) {
            if (l.rfind("DONE ", 0) == 0) { ++done; cancels += l.find(" cancel ") != std::string::npos; }
        }
        CHECK(done == 2);
        CHECK(cancels == 1);
        CHECK(r.out.back().find(" cancel ") != std::string::npos);
    }
}

TEST(serve_fatal_and_refused_outcomes) {
    Rig a;
    a.be.next_kind = GenOutcome::Kind::Refused;
    CHECK(a.run({"GEN 1 1", "GEN 1 1"}) == 0);
    CHECK(a.out[2] == "ERR busy\n" && a.out[3] == "ERR busy\n" && a.be.requests == 2);
    Rig b;
    b.be.next_kind = GenOutcome::Kind::Fatal;
    CHECK(b.run({"GEN 1 1", "GEN 1 1"}) == 1);
    CHECK(b.out.back() == "ERR a CUDA fault\n");
    CHECK(b.be.requests == 1);
}

TEST(serve_eof_is_a_clean_exit) {
    Rig r;
    CHECK(r.run({}) == 0);
    CHECK(r.out.size() == 2);
}

TEST(serve_score_rows_and_refusals) {
    Rig r;
    CHECK(r.run({"SCORE from=1 topk=1 det=1 ckpt=0 5,6,7", "SCORE bogus=1 1,2", "SCORE cap=47 capfile=x 1,2",
                 "SCORE adapter=a1 1,2", "SCORE from=1 1,5000", "SCORE cvec=1 1,2"}) == 0);
    CHECK(r.out[2] == "SC 1 6 -1.000000000 1\n");
    CHECK(r.out[3] == "SC 2 7 -1.000000000 1\n");
    CHECK(r.out[4].rfind("DONE score 2 3 ", 0) == 0 && r.out[4].find(" ok\n") != std::string::npos);
    CHECK(r.out[5] == "ERR score: unknown SCORE key bogus\n");
    CHECK(r.out[6] == "ERR capture: this engine was started without --score-capture\n");
    CHECK(r.out[7] == "ERR adapter: this engine was started without --adapter-slots\n");
    CHECK(r.out[8] == "ERR a token id is outside the vocabulary\n");
    CHECK(r.out[9].rfind("ERR cvec:", 0) == 0);
    CHECK(r.out.size() == 10);
}

TEST(logit_bias_follows_stratas_rules) {
    std::vector<float> b;
    std::string e;
    CHECK(parse_logit_bias("5:-1,7:2.5,9:-100", 16, b, e));
    CHECK(b.size() == 16 && b[5] == -1.0f && b[7] == 2.5f && b[0] == 0.0f);
    CHECK(std::isinf(b[9]) && b[9] < 0);
    CHECK(!parse_logit_bias("16:1", 16, b, e));
    CHECK(!parse_logit_bias("5:1,5:2", 16, b, e));
    CHECK(!parse_logit_bias("5:101", 16, b, e));
    CHECK(!parse_logit_bias("x:1", 16, b, e));
    CHECK(!parse_logit_bias("", 16, b, e));
    CHECK(!parse_logit_bias("0:-100", 1, b, e) && e == "logit_bias bans the entire vocabulary");
}

TEST(verify_window_follows_stratas_rule) {
    CHECK(parse_engine_args(example_argv()).args.verify_window() == 6);                       // --spec 4, suffix drafter on
    CHECK(parse_engine_args({"--spec", "2", "--suffix-draft", "0"}).args.verify_window() == 2);
    CHECK(parse_engine_args({"--spec", "4", "--suffix-draft", "0"}).args.verify_window() == 4);
    CHECK(parse_engine_args({"--spec", "7"}).args.verify_window() == 8);
    CHECK(parse_engine_args({"--spec", "4", "--mtp-max-t", "4"}).args.verify_window() == 4);
    CHECK(parse_engine_args({"--spec", "2", "--suffix-draft", "0", "--lookup-chain", "3"}).args.verify_window() == 5);
}

// PIN follows the backend (Nyx review 01, finding 2): PIN 1 is acknowledged only when the placement cannot change.
TEST(serve_pin_follows_the_backends_placement) {
    struct Adaptive : FakeBackend {
        bool placement_fixed() const override { return false; }
    } be;
    qe::serve::LineQueue q;
    std::vector<std::string> out;
    q.push_line("PIN 1");
    q.push_line("PIN 0");
    q.push_eof();
    qe::serve::LoopOptions o;
    o.max_context = 64;
    CHECK(qe::serve::run_serve(be, o, q, [&](const std::string& s) { out.push_back(s); }) == 0);
    CHECK(out.size() == 4);   // INFO, READY, then the two replies
    CHECK(out.size() == 4 && out[2].rfind("ERR PIN 1: the expert placement adapts", 0) == 0);
    CHECK(out.size() == 4 && out[3] == "PIN 0\n");
}

// A backend that states no guarantee is not pinned (Nyx review 03: native DeepSeek inherited "fixed" while it can
// replace slots); one that states it is, as the fake backend above does.
TEST(serve_pin_default_is_not_pinned) {
    struct Silent : FakeBackend {
        bool placement_fixed() const override { return qe::serve::Backend::placement_fixed(); }   // the base default
    } silent;
    FakeBackend stated;
    for (const bool use_silent : {true, false}) {
        qe::serve::LineQueue q;
        std::vector<std::string> out;
        q.push_line("PIN 1");
        q.push_eof();
        qe::serve::LoopOptions o;
        o.max_context = 64;
        qe::serve::Backend& be = use_silent ? static_cast<qe::serve::Backend&>(silent) : stated;
        CHECK(qe::serve::run_serve(be, o, q, [&](const std::string& s) { out.push_back(s); }) == 0);
        CHECK(out.size() == 3);   // INFO, READY, the reply
        if (out.size() == 3) CHECK(use_silent ? out[2].rfind("ERR PIN 1", 0) == 0 : out[2] == "PIN 1\n");
    }
}
