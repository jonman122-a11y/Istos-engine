// QE_READ_THREADS, parsed in one place (src/model/read_settings.hpp; Nyx review 01, B): the values the six copies in
// layer_replay.cpp gave.
#include "model/read_settings.hpp"
#include "qe_test.hpp"

using qe::model::read_threads_from;

TEST(read_threads_default_and_values) {
    CHECK(read_threads_from(nullptr) == 12);   // unset
    CHECK(read_threads_from("8") == 8);
    CHECK(read_threads_from("32") == 32);
    CHECK(read_threads_from("1") == 1);        // 1 or less: the CPU experts' pool does the reads
    CHECK(read_threads_from("0") == 0);
}

TEST(read_threads_clamps_as_the_copies_did) {
    CHECK(read_threads_from("64") == 32);
    CHECK(read_threads_from("-3") == 0);
    CHECK(read_threads_from("abc") == 0);      // atoi: 0, not the default
    CHECK(read_threads_from("") == 0);
}
