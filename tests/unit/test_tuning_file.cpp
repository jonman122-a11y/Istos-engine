#include "tuning/tuning_file.hpp"
#include "qe_test.hpp"

using namespace qe;

TEST(tuning_round_trip_and_types) {
    TuningFile t;
    t.values["gpu_name"] = std::string("NVIDIA GeForce RTX 3090");
    t.values["pcie_h2d_bytes_per_s"] = 2.5e10;
    t.values["canonical"] = true;
    t.values["note"] = std::string("quote \" and \\ and\nnewline");
    std::string err;
    auto back = TuningFile::from_json(t.to_json(), err);
    CHECK(back.has_value());
    CHECK(back->text("gpu_name").value_or("") == "NVIDIA GeForce RTX 3090");
    CHECK_NEAR(back->number("pcie_h2d_bytes_per_s").value_or(0), 2.5e10, 1.0);
    CHECK(back->flag("canonical").value_or(false));
    CHECK(back->text("note").value_or("") == "quote \" and \\ and\nnewline");
    CHECK(!back->number("gpu_name").has_value());  // wrong type is not coerced
}

TEST(tuning_refuses_nested_and_garbage) {
    std::string err;
    CHECK(!TuningFile::from_json("{\"a\": {\"b\": 1}}", err).has_value());
    CHECK(!TuningFile::from_json("{\"a\": 1,}", err).has_value());
    CHECK(!TuningFile::from_json("{\"a\": 1} trailing", err).has_value());
    CHECK(TuningFile::from_json("{}", err).has_value());
}

TEST(tuning_combination_needs_every_key_field) {
    TuningFile a, b;
    for (const char* k : TuningFile::kKeyFields) {
        a.values[k] = std::string("x");
        b.values[k] = std::string("x");
    }
    CHECK(a.same_combination(b));
    b.values["driver"] = std::string("other");
    CHECK(!a.same_combination(b));
    b.values.erase("driver");
    CHECK(!a.same_combination(b));
}
