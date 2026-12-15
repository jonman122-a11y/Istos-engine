// Write synthetic diagnostics while the thread being watched sleeps. No model or GPU.
#include "engine/hang_watch.hpp"
#include "engine/journal.hpp"
#include "engine/telemetry.hpp"
#include <chrono>
#include <cstring>
#include <thread>
int main(int argc, char** argv) {
    using namespace std::chrono_literals;
    qe::telemetry::start("fixture");
    if (!qe::journal::enabled(qe::journal::Level::Info)) return 3;
    if (argc > 1 && std::strcmp(argv[1], "idle") == 0) qe::hang::set_idle(true);
    qe::hang::start("synthetic stall");
    std::thread([] {
        for (;;) {
            qe::journal::Event("sys").i("fixture", 1).emit();
            std::this_thread::sleep_for(125ms);
        }
    }).detach();
    std::this_thread::sleep_for(5500ms);
    qe::journal::exit_now(0);
}
