// Minimal JSON reader for small headers (capture files, manifests): objects, arrays, strings, numbers, true/false/null.
// Numbers keep their text so 64-bit integers survive; depth and size are bounded. No external dependency.
#pragma once
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace qe::json {

struct Value {
    enum class Kind { Null, Bool, Number, String, Array, Object } kind = Kind::Null;
    bool b = false;
    std::string text;                          // Number (as written) or String (decoded)
    std::vector<Value> items;                  // Array
    std::vector<std::pair<std::string, Value>> members;   // Object, in file order

    const Value* get(std::string_view key) const;   // Object member or nullptr
    std::optional<int64_t> as_int() const;           // integral Number only
    std::optional<double> as_double() const;
    const std::string* as_string() const;
};

// Parses the whole text (trailing whitespace allowed). nullopt with `err` set on any error.
std::optional<Value> parse(std::string_view text, std::string& err);

// Escapes a string for output inside quotes.
std::string escape(std::string_view s);

}  // namespace qe::json
