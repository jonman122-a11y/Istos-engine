#include <cstdio>
#include <filesystem>
#include <fstream>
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

namespace {
// Three positions of layers 0, 2 and 5 of a model with six layers, two experts a token, read in windows of two and one.
constexpr int kLayers = 6, kPicks = 2;
int32_t routed(int layer, int position, int rank) { return 10 * layer + 2 * position + rank; }
RouterRows three_positions() {
    RouterRows rows;
    rows.start({0, 2, 5}, kPicks);
    for (int from : {0, 2}) {
        const int tokens = from == 0 ? 2 : 3, kept = from == 0 ? 2 : 1;   // (the second window's drafts are thrown away)
        std::vector<int32_t> ids;
        std::vector<float> weights;
        for (int l = 0; l < kLayers; ++l)
            for (int t = 0; t < tokens; ++t)
                for (int k = 0; k < kPicks; ++k) {
                    ids.push_back(t < kept ? routed(l, from + t, k) : -1);
                    weights.push_back(t < kept ? 0.5f / (float) (1 + routed(l, from + t, k)) : -1.0f);
                }
        rows.add(ids.data(), weights.data(), tokens, kept);
    }
    return rows;
}
void check_router(const CaptureReader& r) {
    std::vector<int32_t> ids;
    std::vector<float> weights;
    std::string err;
    for (int l : {0, 2, 5}) {
        CHECK(r.read_router(l, ids, weights, err));
        CHECK(ids.size() == 6 && weights.size() == 6);
        for (int p = 0; p < 3; ++p)
            for (int k = 0; k < kPicks; ++k)
                CHECK(ids[(size_t) (p * kPicks + k)] == routed(l, p, k) &&
                      weights[(size_t) (p * kPicks + k)] == 0.5f / (float) (1 + routed(l, p, k)));
    }
    CHECK(!r.read_router(1, ids, weights, err));
}
}  // namespace

TEST(capture_complete_needs_the_exact_size) {
    const auto dir = std::filesystem::temp_directory_path() / "qe_capture_size_test";
    std::filesystem::create_directories(dir);
    const std::string path = (dir / "s.cap").string();
    std::filesystem::remove(path);
    CaptureLayout c;
    c.hc = 2; c.n_embd = 4; c.from = 0; c.to = 2; c.layers = {39}; c.token_ids = {5, 6};
    std::string err;
    {
        CaptureWriter w;
        CHECK(w.open(path, c, err));
        std::vector<float> a(8, 1.5f);
        CHECK(w.write_record({a.data()}) && w.write_record({a.data()}));
        CHECK(w.finish(err));
    }
    const auto full = std::filesystem::file_size(path);
    CaptureReader r;
    CHECK(r.open(path, err) && r.complete() && r.trailing_bytes() == 0);
    {
        std::ofstream f(path, std::ios::binary | std::ios::app);
        f.put('\0');
    }
    CaptureReader r2;
    CHECK(r2.open(path, err) && r2.records() == 2 && r2.trailing_bytes() == 1 && !r2.complete());
    std::filesystem::resize_file(path, full - 3);   // the last record cut short
    CaptureReader r3;
    CHECK(r3.open(path, err) && r3.records() == 1 && r3.trailing_bytes() == 29 && !r3.complete());
    std::filesystem::resize_file(path, 20);   // inside the header
    CaptureReader r4;
    CHECK(!r4.open(path, err));
    std::filesystem::remove_all(dir);
}

TEST(capture_router_rows_are_the_kept_tokens_of_the_named_layers) {
    const RouterRows rows = three_positions();
    CHECK(rows.positions() == 3);
    for (int p = 0; p < 3; ++p) {
        const auto ids = rows.ids_at((size_t) p);
        const auto weights = rows.weights_at((size_t) p);
        CHECK(ids.size() == 3 && weights.size() == 3);
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < kPicks; ++k) CHECK(ids[(size_t) j][k] == routed(rows.layers[(size_t) j], p, k));
    }
}

TEST(capture_router_site_alone_and_beside_the_residuals) {
    const auto dir = std::filesystem::temp_directory_path() / "qe_capture_router_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    const RouterRows rows = three_positions();
    CaptureLayout c;
    c.n_layers = kLayers; c.hc = 1; c.n_embd = 2; c.k = kPicks; c.from = 4; c.to = 7; c.layers = {0, 2, 5}; c.token_ids = {7, 8, 9};
    c.router = true;
    for (int residuals : {0, 1, 2, 3}) {   // none, after the layer, between mixer and experts, both
        const bool res = residuals & 1, mid = residuals & 2;
        c.res = res;
        c.mid = mid;
        const std::string path = (dir / (std::to_string(residuals) + ".cap")).string();
        std::string err;
        CaptureWriter w;
        CHECK(w.open(path, c, err));
        for (int p = 0; p < 3; ++p) {
            const float a[2] = {(float) p, 1.0f}, b[2] = {(float) p, 2.0f}, d[2] = {(float) p, 5.0f}, m[2] = {(float) p, 6.0f};
            std::vector<const float*> both;
            if (res) both = {a, b, d};
            if (mid) both.insert(both.end(), {a, b, m});
            CHECK(w.write_record(both, rows.ids_at((size_t) p), rows.weights_at((size_t) p)));
        }
        CHECK(w.finish(err));
        size_t record = 0;
        (void) capture_sites(c, record);
        CHECK(record == (size_t) (3 * kPicks * 8 + (res + mid) * 3 * 2 * 4));
        CHECK(std::filesystem::file_size(path) == capture_header(c).size() + 3 * record);
        CaptureReader r;
        CHECK(r.open(path, err) && r.complete());
        CHECK(r.layout().res == res && r.layout().mid == mid && r.layout().router && r.layout().layers == c.layers);
        CHECK(r.has_res(5) == res);
        check_router(r);
        std::vector<float> v;
        CHECK(r.read_res(5, v, err) == res);
        if (res) CHECK(v == (std::vector<float>{0, 5, 1, 5, 2, 5}));
        CHECK(r.read_res(5, v, err, true) == mid);
        if (mid) CHECK(v == (std::vector<float>{0, 6, 1, 6, 2, 6}));
    }
    std::filesystem::remove_all(dir);
}
