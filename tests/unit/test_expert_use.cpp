// QE_EXPERT_USE (model/expert_use.hpp): the counts and the file a placement list is made from (tools/placement/expert_list.py).
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

#include "model/expert_use.hpp"
#include "qe_test.hpp"

namespace {
void set_env(const std::string& value) {
#if defined(_WIN32)
    _putenv_s("QE_EXPERT_USE", value.c_str());
#else
    if (value.empty()) unsetenv("QE_EXPERT_USE");
    else setenv("QE_EXPERT_USE", value.c_str(), 1);
#endif
}
}  // namespace

TEST(expert_use_counts_reading_and_writing_apart) {
    const std::string path = (std::filesystem::temp_directory_path() / "qe-expert-use-test.txt").string();
    set_env(path);
    qe::model::ExpertUse use;
    use.open(2, 3);
    set_env("");
    CHECK(use.on());
    const int32_t block[3] = {5, 0, 11};
    use.read(1, block);
    use.read(1, block);
    const int32_t ids[4] = {2, 0, 2, 1};   // two words with two experts each
    use.wrote(0, ids, 4);
    CHECK(use.save());
    std::ifstream f(path);
    std::stringstream text;
    text << f.rdbuf();
    CHECK(text.str() == "istos expert use v1 layers 2 experts 3\nread 0 0 0 0\nread 1 10 0 22\nwritten 0 1 1 2\nwritten 1 0 0 0\n");
    f.close();
    std::filesystem::remove(path);
}

TEST(expert_use_is_off_without_its_file) {
    set_env("");
    qe::model::ExpertUse use;
    use.open(2, 3);
    CHECK(!use.on());
}
