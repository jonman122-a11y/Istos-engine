#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

#include "hooks/image_rows.hpp"
#include "qe_test.hpp"

using namespace qe::hooks;

namespace {
const int64_t PAD = 248056;

std::string write_sve(const char* name, const std::vector<std::vector<int32_t>>& images, int32_t n_embd, size_t cut = 0) {
    const std::string path = (std::filesystem::temp_directory_path() / name).string();
    std::FILE* f = std::fopen(path.c_str(), "wb");
    float v = 1.0f;
    for (size_t k = 0; k < images.size(); ++k) {
        const int32_t nx = images[k][0], ny = images[k][1];
        const int32_t hdr[5] = {0x31455653, nx * ny, nx, ny, n_embd};
        std::fwrite(hdr, 4, 5, f);
        size_t count = (size_t) nx * ny * n_embd;
        if (k + 1 == images.size()) count -= cut;
        for (size_t i = 0; i < count; ++i, v += 1.0f) std::fwrite(&v, 4, 1, f);
    }
    std::fclose(f);
    return path;
}
}  // namespace

TEST(image_plan_positions_and_rows_follow_strata) {
    // text, text, a 3x2 image (nx 3, ny 2: 6 cells), text, a 1x2 image, text
    const std::string path = write_sve("qe_img_a.sve", {{3, 2}, {1, 2}}, 4);
    const std::vector<int64_t> ids = {5, 6, PAD, PAD, PAD, PAD, PAD, PAD, 7, PAD, PAD, 8};
    ImagePlan p;
    std::string err;
    CHECK(plan_image_prompt(ids, path, 4, 16, PAD, p, err));
    CHECK(p.images == 2);
    auto cell = [&](int c) { return std::vector<int32_t>{p.thw[c * 3], p.thw[c * 3 + 1], p.thw[c * 3 + 2]}; };
    CHECK(cell(0) == (std::vector<int32_t>{0, 0, 0}));
    CHECK(cell(1) == (std::vector<int32_t>{1, 1, 1}));
    CHECK(cell(2) == (std::vector<int32_t>{2, 2, 2}));      // image 1 at p = 2: (p, p + y, p + x)
    CHECK(cell(4) == (std::vector<int32_t>{2, 2, 4}));
    CHECK(cell(5) == (std::vector<int32_t>{2, 3, 2}));
    CHECK(cell(7) == (std::vector<int32_t>{2, 3, 4}));
    CHECK(cell(8) == (std::vector<int32_t>{5, 5, 5}));      // p += max(3, 2)
    CHECK(cell(9) == (std::vector<int32_t>{6, 6, 6}));      // image 2 at p = 6
    CHECK(cell(10) == (std::vector<int32_t>{6, 7, 6}));
    CHECK(cell(11) == (std::vector<int32_t>{8, 8, 8}));     // p += max(1, 2)
    CHECK(cell(12) == (std::vector<int32_t>{9, 9, 9}));     // past the prompt: text positions go on
    CHECK(cell(15) == (std::vector<int32_t>{12, 12, 12}));
    CHECK(p.row_of[0] == -1 && p.row_of[8] == -1 && p.row_of[11] == -1);
    CHECK(p.row_of[2] == 0 && p.row_of[3] == 4 && p.row_of[7] == 20);
    CHECK(p.row_of[9] == 24 && p.row_of[10] == 28);
    CHECK(p.rows.size() == 32 && p.rows[0] == 1.0f && p.rows[24] == 25.0f);
    std::remove(path.c_str());
}

TEST(image_plan_refusals_use_strata_wording) {
    ImagePlan p;
    std::string err;
    const std::string one = write_sve("qe_img_b.sve", {{2, 1}}, 4);
    CHECK(!plan_image_prompt({5, PAD, PAD, 6}, "no-such-file.sve", 4, 16, PAD, p, err) && err == "cannot open no-such-file.sve");
    CHECK(!plan_image_prompt({5, PAD, PAD, 6}, one, 8, 16, PAD, p, err));
    CHECK(err == "bad embeddings file (expected strata-vision records of width 8)");
    CHECK(!plan_image_prompt({5, PAD, PAD, 6, PAD, 7}, one, 4, 16, PAD, p, err) && err == "the prompt has more images than the embeddings file");
    CHECK(!plan_image_prompt({5, PAD, 6}, one, 4, 16, PAD, p, err) && err == "image 1 has 2 rows but fewer <|image_pad|> tokens");
    CHECK(!plan_image_prompt({5, 6}, one, 4, 16, PAD, p, err) && err == "the embeddings file has more images than the prompt");
    CHECK(!plan_image_prompt({5, PAD, PAD}, one, 4, 16, PAD, p, err) && err == "the prompt cannot end in an image");
    CHECK(!plan_image_prompt({5, PAD, PAD, 6}, one, 4, 3, PAD, p, err) && err == "prompt (4 tokens) exceeds position table (3)");
    CHECK(plan_image_prompt({5, PAD, PAD, 6}, one, 4, 16, PAD, p, err));
    const std::string cut = write_sve("qe_img_c.sve", {{2, 1}}, 4, 3);
    CHECK(!plan_image_prompt({5, PAD, PAD, 6}, cut, 4, 16, PAD, p, err) && err == "short embeddings file");
    std::remove(one.c_str());
    std::remove(cut.c_str());
}
