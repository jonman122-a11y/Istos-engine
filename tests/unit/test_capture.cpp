#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

#include "hooks/capture.hpp"
#include "qe_test.hpp"
#include "util/json.hpp"

using namespace qe::hooks;

TEST(json_parses_capture_like_headers) {
    std::string err;
    auto v = qe::json::parse(R"({"a":1,"b":[1,-2,3.5],"c":{"d":"x\"y"},"e":true,"f":null,"g":9007199254740993})", err);
    CHECK(v.has_value());
    CHECK(v->get("a")->as_int() == 1);
    CHECK(v->get("b")->items.size() == 3);
    CHECK(v->get("b")->items[1].as_int() == -2);
    CHECK(!v->get("b")->items[2].as_int().has_value());
    CHECK(*v->get("c")->get("d")->as_string() == "x\"y");
    CHECK(v->get("g")->as_int() == 9007199254740993LL);
    CHECK(!qe::json::parse("{\"a\":}", err).has_value());
    CHECK(!qe::json::parse("[1,2", err).has_value());
    CHECK(!qe::json::parse("{} x", err).has_value());
}

TEST(capture_header_matches_strata_bytes) {
    // Strata's capture_header() for this layout (same member order, compact, padded to 64)
    CaptureLayout c;
    c.n_layers = 48; c.hc = 4; c.n_embd = 8; c.k = 10; c.from = 0; c.to = 2;
    c.layers = {46, 47};
    c.token_ids = {248045, 846};
    c.extra = "\"adapter\":\"none\",\"score_from\":1,\"cvec_keys\":\"\"";
    const std::string h = capture_header(c);
    const std::string json =
        "{\"format\":\"strata-capture\",\"version\":1,\"n_layers\":48,\"hc\":4,\"n_embd\":8,\"k\":10,\"from\":0,\"to\":2,"
        "\"positions\":2,\"token_ids\":[248045,846],\"record_bytes\":256,\"sites\":[{\"site\":\"res\",\"layer\":46,"
        "\"dtype\":\"f32\",\"shape\":[4,8],\"offset\":0},{\"site\":\"res\",\"layer\":47,\"dtype\":\"f32\",\"shape\":[4,8],"
        "\"offset\":128}],\"adapter\":\"none\",\"score_from\":1,\"cvec_keys\":\"\"}";
    CHECK(h.size() % 64 == 0);
    CHECK(h.substr(0, 8) == "STRCAP01");
    const uint32_t n = (uint8_t) h[8] | ((uint8_t) h[9] << 8) | ((uint8_t) h[10] << 16) | ((uint32_t) (uint8_t) h[11] << 24);
    CHECK(n == h.size() - 12);
    CHECK(h.substr(12, json.size()) == json);
    CHECK(h.find_first_not_of(' ', 12 + json.size()) == std::string::npos);
}

TEST(capture_write_read_round_trip) {
    const auto dir = std::filesystem::temp_directory_path() / "qe_capture_test";
    std::filesystem::create_directories(dir);
    const std::string path = (dir / "rt.cap").string();
    std::filesystem::remove(path);
    CaptureLayout c;
    c.hc = 2; c.n_embd = 4; c.from = 0; c.to = 3; c.layers = {46, 47}; c.token_ids = {7, 8, 9};
    c.extra = "\"adapter\":\"z45\"";
    std::string err;
    {
        CaptureWriter w;
        CHECK(w.open(path, c, err));
        for (int p = 0; p < 3; ++p) {
            std::vector<float> a(8), b(8);
            for (int i = 0; i < 8; ++i) { a[(size_t) i] = (float) (p * 100 + i); b[(size_t) i] = (float) (-p * 100 - i); }
            CHECK(w.write_record({a.data(), b.data()}));
        }
        CHECK(std::filesystem::exists(path + ".part"));
        CHECK(w.finish(err));
    }
    CHECK(std::filesystem::exists(path) && !std::filesystem::exists(path + ".part"));
    CaptureReader r;
    CHECK(r.open(path, err));
    CHECK(r.complete() && r.records() == 3);
    CHECK(r.has_res(46) && r.has_res(47) && !r.has_res(45));
    CHECK(r.layout().token_ids == (std::vector<int32_t>{7, 8, 9}));
    CHECK(r.extra() == "\"adapter\":\"z45\"");
    std::vector<float> v;
    CHECK(r.read_res(47, v, err));
    CHECK(v.size() == 24 && v[0] == 0.0f && v[8 + 3] == -103.0f && v[16 + 7] == -207.0f);
    // a capture never replaces a file; an abandoned writer leaves nothing
    CaptureWriter w2;
    CHECK(!w2.open(path, c, err));
    const std::string other = (dir / "abandoned.cap").string();
    std::filesystem::remove(other);
    {
        CaptureWriter w3;
        CHECK(w3.open(other, c, err));
    }
    CHECK(!std::filesystem::exists(other) && !std::filesystem::exists(other + ".part"));
    std::filesystem::remove_all(dir);
}
