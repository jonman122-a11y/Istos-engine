// Stretches of a step's commands that are kept with the card and put into later steps whole.
//
// A step at another place differs from the last step of its kind in a few programs (those that attend, and what keeps the
// context). Handing every program to the driver again was four fifths of what writing a step down cost on an RTX 3090 (0.96 of
// 1.2 ms for about 1,200 programs, MEASURED 2026-12-24, development notes), and with drafts a step is often
// written while the card has nothing to do, because its window came out another size than the one written ahead. So the jobs
// that stay the same are kept, in stretches, as secondary command buffers (vk_device.hpp keep_open()), and a later step that
// holds the same jobs in the same order with the same waits replays the stretch.
//
// Where a stretch ends: at a job whose place was seen to change. A job's place is its kind of step, its program and its buffers;
// when a place holds other pushed numbers or groups than the time before, it changes with the position and is never part of a
// stretch again. So the borders stay where they are from step to step. (Cut wherever the last step of the same size happened to
// differ, as this did at first, three drafts made 2,407 stretches in a run of replies where one draft made 629: the last step of
// a size lay further back, other jobs had changed since, and the same jobs were kept again between other borders.)
//
// A stretch begins where a rank begins and ends where a rank ends. Needed, and not understood: on an RTX 3090 (driver of
// December 2026) the first reply after a load with two drafts was wrong in 22 of 38 loads, always from the same step on: a
// window of 2 at position 82 whose first stretch began with the third job of rank 0 (a norm and a copy written by themselves,
// then the copy that opened the secondary buffer, and the rank's wait inside it). Every score before that step was bit for bit
// the right one. With a wait in the step before each stretch it was wrong in 0 of 8 loads, with a wait after each in 3 of 8,
// with stretches cut at the ranks in 0 of 24, taken in turns with loads as built (MEASURED 2026-12-24, development notes). By the rules a wait inside a
// secondary buffer orders everything recorded before it, in the step too, and the validation layer saw nothing; other
// stretches that began inside a rank ran right thousands of times, and later replies replayed that very stretch and were
// right. So what is known is the cure and where it happened, not the cause.
// The best lead, an inference and not shown in isolation: the norm (job 0, rank 0) was in the step itself, its first readers
// (two stream products of rank 1) came behind rank 0's wait, and that wait was the second command INSIDE the secondary buffer.
// Nothing else ordered them. A driver that does not carry a wait at the head of a secondary buffer back over the programs
// given before vkCmdExecuteCommands would let those readers see the norm's output half written: a few fixed outcomes, as
// measured (three pairs of marks in 22 wrong loads). A step written after launch mattered only in that it made the third
// job's place known early, which moved the stretch's beginning into the rank.
// Do not let a stretch begin or end inside a rank again without measuring that case.
//
// The drafter's jobs may take their groups from a buffer that the card reads when it gets there (run_indirect()). Those groups
// are not part of the commands and are not compared: a chain at another place replays such a job although its groups changed.
// Its place in the buffer is part of the job's place in the sense above.
//
// What makes this safe: a stretch is replayed only when its jobs equal the kept ones one by one (program, buffers, pushed numbers,
// groups, and where the waits between ranks fall), compared in full and not by their marks. Buffers are never freed or made anew
// under the same number on a device, and programs that are chosen anew get other numbers, so equal jobs mean equal commands.
// Nothing is carried into or out of a stretch: every job binds and pushes for itself, and the device forgets what was bound.
// Steps that are timed by program (--profile) or watched are written as before.
#pragma once

#include <algorithm>
#include <cstdint>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace any {

struct Keeping {
    static inline bool on = true;   // --no-kept: every step is written job by job
    static inline size_t most = 4096;   // stretches on a device before all are dropped and kept anew (--kept-most, for tests)
};

// Job: {int id; std::array<int, 6> b; Push p; U gx, gy, gz, rank;} as the model and the drafter gather them, sorted by rank.
// The drafter's also say (int gated; bool gate, ready): their place in the buffer of groups, or -1; whether they write that buffer;
// and whether args_ready() follows them.
template <class Job>
class Stretches {
public:
    static constexpr size_t shortest = 8;   // jobs of a stretch worth keeping

    // Between begin() and end() the jobs of one step go through put(), in order. kind: steps that are compared with each other
    // (the model: the number of words; the drafter: the number of jobs). may: this step may keep and replay at all.
    template <class Device> void begin(Device& dev, size_t kind, bool may) {
        if (era_ != dev.kept_era()) {   // someone dropped them all
            kept_.clear();
            last_.clear();   // what changes is known still: changing_ stays
            era_ = dev.kept_era();
        }
        may_ = may && Keeping::on && dev.kept() < Keeping::most;
        kind_ = kind;
    }
    // jobs[from, to) into the recording that is open. A stretch never reaches across two calls. one(job, wait): the caller's way
    // of writing a job down, with a wait after it or not; all it records must follow from the job and `wait`.
    template <class Device, class One> void put(Device& dev, const std::vector<Job>& jobs, size_t from, size_t to, One&& one) {
        const auto ends = [&](size_t j) { return j + 1 == jobs.size() || jobs[j + 1].rank != jobs[j].rank; };   // a wait follows
        const auto run = [&](size_t a, size_t b) {
            for (size_t i = a; i < b; ++i) one(jobs[i], ends(i));
        };
        if (!may_) return run(from, to);
        // Each job's mark, and whether its place has held the same before: a place that was not there yet is not kept either.
        marks_.resize(to - from);
        steady_.resize(to - from);
        for (size_t j = from; j < to; ++j) {
            const Job& job = jobs[j];
            const auto [gated, gate, ready] = indirect(job);   // a gated job's place in the buffer of groups is part of where it is
            uint64_t h = start, place = (start ^ kind_) * prime;
            const auto mix = [&](uint64_t& into, uint32_t v) { into = (into ^ v) * prime; };
            mix(h, uint32_t(job.id)), mix(place, uint32_t(job.id));
            for (int b : job.b) mix(h, uint32_t(b)), mix(place, uint32_t(b));
            mix(place, uint32_t(gated));
            mix(h, uint32_t(gated)), mix(h, gate), mix(h, ready), mix(h, ends(j));
            if (gated < 0) mix(h, job.gx), mix(h, job.gy), mix(h, job.gz);
            for (auto v : job.p) mix(h, uint32_t(v));
            marks_[j - from] = h;
            const auto [was, fresh] = last_.try_emplace(place, h);
            if (!fresh && was->second != h) { changing_.insert(place); was->second = h; }
            steady_[j - from] = !fresh && !changing_.count(place);
        }
        const auto known = [&](size_t j) { return bool(steady_[j - from]); };
        for (size_t j = from; j < to;) {
            size_t e = j + 1;
            if (known(j)) while (e < to && known(e)) ++e;
            // Only whole ranks (see above): what stands before the rank's beginning, and after its end, is written job by job.
            size_t a = j, b = e;
            while (a < e && a > 0 && jobs[a - 1].rank == jobs[a].rank) ++a;
            while (b > a && !ends(b - 1)) --b;
            if (b - a < shortest || dev.kept() >= Keeping::most) { run(j, e); j = e; continue; }
            run(j, a);
            j = a, e = b;
            uint64_t key = start;
            for (size_t i = j; i < e; ++i) key = (key ^ marks_[i - from]) * prime;
            const auto same = [&](const Kept& k) {
                if (k.jobs.size() != e - j || k.ends != ends(e - 1)) return false;
                for (size_t i = j; i < e; ++i) {
                    const Job& a = jobs[i];
                    const Job& b = k.jobs[i - j];
                    if (a.id != b.id || a.b != b.b || a.p != b.p || indirect(a) != indirect(b)) return false;
                    if (std::get<0>(indirect(a)) < 0 && (a.gx != b.gx || a.gy != b.gy || a.gz != b.gz)) return false;
                    if (i + 1 < e && (a.rank != jobs[i + 1].rank) != (b.rank != k.jobs[i - j + 1].rank)) return false;
                }
                return true;
            };
            auto& found = kept_[key];
            const auto at = std::find_if(found.begin(), found.end(), same);
            if (at != found.end()) {
                dev.replay(at->stretch);
                ++replays, replayed_jobs += e - j;
            } else {
                const int stretch = dev.keep_open();
                run(j, e);
                dev.keep_close();
                found.push_back({std::vector<Job>(jobs.begin() + j, jobs.begin() + e), stretch, ends(e - 1)});
                ++keeps;
            }
            j = e;
        }
    }
    void end() {}
    size_t replays = 0, keeps = 0, replayed_jobs = 0;

private:
    static std::tuple<int, bool, bool> indirect(const Job& job) {   // gated, gate, ready
        if constexpr (requires { job.gated; }) return {job.gated, job.gate, job.ready};
        else return {-1, false, false};
    }
    static constexpr uint64_t start = 1469598103934665603ull, prime = 1099511628211ull;
    struct Kept { std::vector<Job> jobs; int stretch; bool ends; };
    std::unordered_map<uint64_t, std::vector<Kept>> kept_;           // by the marks of a stretch's jobs
    std::unordered_map<uint64_t, uint64_t> last_;                    // by place: the mark of the job that was there last
    std::unordered_set<uint64_t> changing_;                          // places that change with the position
    std::vector<uint64_t> marks_;
    std::vector<char> steady_;
    size_t kind_ = 0, era_ = 0;
    bool may_ = false;
};

}  // namespace any
