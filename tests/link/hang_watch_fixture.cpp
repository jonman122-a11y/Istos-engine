// Synthetic worker with independent background activity. No model or CUDA calls.
#include "engine/hang_watch.hpp"
#include "engine/journal.hpp"
#include "engine/serve_loop.hpp"
#include "engine/telemetry.hpp"
#include <chrono>
#include <cstdio>
#include <string>
#include <thread>

int main(int argc, char** argv) {
    using namespace std::chrono_literals;
    if (argc != 2) return 2;
    const std::string mode(argv[1]);
    qe::telemetry::start("fixture");
    if (!qe::journal::enabled(qe::journal::Level::Info)) return 3;
    if (mode == "idle") qe::hang::set_idle(true);
    if (mode == "input" || mode == "lines") {
        // The production reader outlives the serving loop and is released at process exit.
        static auto* inbox = new qe::serve::LineQueue;
        qe::serve::start_stdin_reader(*inbox);
        if (mode == "lines") {
            std::string line;
            const bool ok = inbox->pop(line) && line == "INFO" &&
                            inbox->pop(line) && line == "QUIT" && !inbox->pop(line);
            qe::journal::exit_now(ok ? 0 : 5);
        }
    }
    qe::hang::start("synthetic stall");
    std::thread([mode] {
        if (mode == "blocked") {
            const std::string block(1 << 20, 'x');
            std::fwrite(block.data(), 1, block.size(), stderr);
        }
        for (;;) {
            qe::journal::Event("sys").i("fixture", 1).emit();
            if (mode == "copy") {
                std::fprintf(stderr, "fixture\n");
                std::fflush(stderr);
            }
            if (mode == "output") qe::hang::note_output();
            if (mode == "reads") {
                FILE* f = std::fopen("fixture.bin", "rb");
                if (!f || std::fgetc(f) != 'x') qe::journal::exit_now(4);
                std::fclose(f);
            }
            std::this_thread::sleep_for(125ms);
        }
    }).detach();
    std::this_thread::sleep_for(6500ms);
    qe::journal::exit_now(0);
}
