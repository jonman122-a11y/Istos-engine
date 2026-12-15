// Model area handover (src/engine/model_area.*): where the model runs is its own decision, never read from the
// sign of a child's exit code (Nyx review 01, finding 5: a Windows crash status such as 0xC0000005 is negative as an
// int and used to let the parent load a model of the wrong shape itself).
#include <cstring>
#include <string>
#include <vector>

#include "engine/model_area.hpp"
#include "qe_test.hpp"
#include "strata/core/geometry.hpp"

using qe::area::Handover;
using qe::area::child_outcome;

TEST(handover_a_child_that_succeeds_is_delegated_with_its_code) {
    const Handover h = child_outcome(true, true, true, true, 0);
    CHECK(h.kind == Handover::Kind::Delegated);
    CHECK(h.exit_code == 0);
}

TEST(handover_a_child_that_fails_is_still_delegated_never_local) {
    const Handover ordinary = child_outcome(true, true, true, true, 1);
    CHECK(ordinary.kind == Handover::Kind::Delegated);
    CHECK(ordinary.exit_code == 1);
    const Handover crash = child_outcome(true, true, true, true, 0xC0000005ul);   // negative as an int
    CHECK(crash.kind == Handover::Kind::Delegated);
    CHECK(crash.exit_code < 0);
    CHECK((unsigned) crash.exit_code == 0xC0000005u);                           // the same 32 bits go back out
    const Handover high = child_outcome(true, true, true, true, 0xFFFFFFFFul);
    CHECK(high.kind == Handover::Kind::Delegated);
    CHECK((unsigned) high.exit_code == 0xFFFFFFFFu);
}

TEST(handover_a_child_not_started_resumed_or_waited_for_is_a_failure) {
    for (const Handover h : {child_outcome(false, false, false, false, 0), child_outcome(true, false, false, false, 0),
                             child_outcome(true, true, false, false, 0), child_outcome(true, true, true, false, 0)}) {
        CHECK(h.kind == Handover::Kind::Failed);
        CHECK(h.exit_code == 1);
    }
}

TEST(handover_without_a_model_path_or_a_readable_file_runs_here) {
    CHECK(qe::area::hand_over_if_needed("").kind == Handover::Kind::Local);
    // an unreadable file: the normal load names the problem, so this binary keeps it
    CHECK(qe::area::hand_over_if_needed("fixtures/missing/model-00001-of-00002.gguf").kind == Handover::Kind::Local);
}

// The area selector (choose_area): every area against every shape, from what a first shard declares (Nyx review 01,
// finding 5). Pure: geometry structs, no model files.
using qe::area::Choice;
using qe::area::choose_area;
using qe::area::kFlashNextArea;
using qe::area::kQwen4Area;

namespace {
bool runs_in(const Choice& c, const char* exe) { return c.kind == Choice::Kind::Sibling && std::strcmp(c.area.exe, exe) == 0; }
}  // namespace

TEST(area_each_qwen_shape_runs_in_its_own_build) {
    const auto& flash = strata::core::kFlashNextGeometry;
    const auto& qwen4 = strata::core::kQwen4_35BGeometry;
    CHECK(choose_area("qwen4exp", &flash, kFlashNextArea).kind == Choice::Kind::Here);
    CHECK(choose_area("qwen4exp", &qwen4, kQwen4Area).kind == Choice::Kind::Here);
    CHECK(runs_in(choose_area("qwen4exp", &qwen4, kFlashNextArea), "istos-qwen4.exe"));
    CHECK(runs_in(choose_area("qwen4exp", &flash, kQwen4Area), "istos.exe"));
    CHECK(qe::area::compiled_index() == kFlashNextArea || qe::area::compiled_index() == kQwen4Area);
}

TEST(area_deepseek_is_chosen_by_architecture_alone) {
    for (const int built : {kFlashNextArea, kQwen4Area}) {
        CHECK(runs_in(choose_area("deepseek41", nullptr, built), "istos-deepseek.exe"));
        CHECK(runs_in(choose_area("deepseek41", &strata::core::kQwen4_35BGeometry, built), "istos-deepseek.exe"));
    }
}

TEST(area_unreadable_metadata_stays_here_for_the_normal_load_to_report) {
    CHECK(choose_area("", nullptr, kFlashNextArea).kind == Choice::Kind::Here);
    CHECK(choose_area("qwen35moe", nullptr, kQwen4Area).kind == Choice::Kind::Here);
}

TEST(area_wrong_expert_counts_and_unknown_shapes_have_no_area) {
    auto g = strata::core::kQwen4_35BGeometry;
    g.n_expert = 128;   // the right dimensions, the wrong MoE shape
    Choice c = choose_area("qwen4exp", &g, kQwen4Area);
    CHECK(c.kind == Choice::Kind::None);
    CHECK(c.why == "qwen4exp.expert_count = 128");
    c = choose_area("qwen4exp", &g, kFlashNextArea);   // from the other build: named against its own shape
    CHECK(c.kind == Choice::Kind::None);
    CHECK(c.why.find("block_count = 40") != std::string::npos);
    g = strata::core::kQwen4_35BGeometry;
    g.n_expert_used = 10;
    c = choose_area("qwen4exp", &g, kQwen4Area);
    CHECK(c.kind == Choice::Kind::None && c.why == "qwen4exp.expert_used_count = 10");
    g = strata::core::kFlashNextGeometry;
    g.n_embd = 4096;    // a shape no area is compiled for
    for (const int built : {kFlashNextArea, kQwen4Area}) {
        c = choose_area("qwen4exp", &g, built);
        CHECK(c.kind == Choice::Kind::None && !c.why.empty() && c.area.exe == nullptr);
    }
}

// The handover's steps with stubs (hand_over_to; Nyx review 03: a child could be resumed without verified job
// containment, while docs/MODEL_AREAS.md promises kill-on-close).
namespace {
struct Stub {
    bool contain_ok = true, resume_ok = true, wait_ok = true, code_ok = true;
    unsigned long code = 0;
    std::vector<std::string> calls;
    qe::area::ChildOps ops() {
        qe::area::ChildOps o;
        o.contain = [this] { calls.push_back("contain"); return contain_ok; };
        o.resume = [this] { calls.push_back("resume"); return resume_ok; };
        o.wait = [this] { calls.push_back("wait"); return wait_ok; };
        o.exit_code = [this](unsigned long& c) { calls.push_back("exit_code"); c = code; return code_ok; };
        o.terminate = [this] { calls.push_back("terminate"); };
        return o;
    }
};
bool called(const Stub& s, const char* what) {
    for (const auto& c : s.calls)
        if (c == what) return true;
    return false;
}
}  // namespace

TEST(handover_a_child_that_cannot_be_contained_never_runs) {
    Stub s;
    s.contain_ok = false;   // the job could not be created, limited or assigned
    const Handover h = qe::area::hand_over_to(s.ops());
    CHECK(h.kind == Handover::Kind::Failed && h.exit_code == 1);
    CHECK(called(s, "terminate"));
    CHECK(!called(s, "resume") && !called(s, "wait"));
}

TEST(handover_a_contained_child_runs_and_its_code_comes_back) {
    Stub s;
    s.code = 0xC0000005ul;
    const Handover h = qe::area::hand_over_to(s.ops());
    CHECK(h.kind == Handover::Kind::Delegated && (unsigned) h.exit_code == 0xC0000005u);
    CHECK(s.calls.size() == 4 && s.calls[0] == "contain" && s.calls[1] == "resume" && s.calls[2] == "wait" &&
          s.calls[3] == "exit_code");
    CHECK(!called(s, "terminate"));
}

TEST(handover_a_child_not_resumed_or_waited_for_is_stopped) {
    Stub r;
    r.resume_ok = false;
    CHECK(qe::area::hand_over_to(r.ops()).kind == Handover::Kind::Failed);
    CHECK(called(r, "terminate") && !called(r, "wait"));
    Stub w;
    w.wait_ok = false;
    CHECK(qe::area::hand_over_to(w.ops()).kind == Handover::Kind::Failed);
    CHECK(called(w, "terminate") && !called(w, "exit_code"));
}
