#include "tuning/tuning_file.hpp"

#include <cctype>
#include <cstdio>
#include <cstdlib>

namespace qe {

std::optional<double> TuningFile::number(const std::string& k) const {
    auto it = values.find(k);
    if (it == values.end() || !std::holds_alternative<double>(it->second)) return std::nullopt;
    return std::get<double>(it->second);
}

std::optional<std::string> TuningFile::text(const std::string& k) const {
    auto it = values.find(k);
    if (it == values.end() || !std::holds_alternative<std::string>(it->second)) return std::nullopt;
    return std::get<std::string>(it->second);
}

std::optional<bool> TuningFile::flag(const std::string& k) const {
    auto it = values.find(k);
    if (it == values.end() || !std::holds_alternative<bool>(it->second)) return std::nullopt;
    return std::get<bool>(it->second);
}

bool TuningFile::same_combination(const TuningFile& other) const {
    for (const char* k : kKeyFields) {
        auto a = values.find(k), b = other.values.find(k);
        if (a == values.end() || b == other.values.end() || a->second != b->second) return false;
    }
    return true;
}

namespace {

std::string quote(const std::string& s) {
    std::string out = "\"";
    for (char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\t': out += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof buf, "\\u%04x", c);
                    out += buf;
                } else {
                    out += c;
                }
        }
    }
    return out + "\"";
}

struct Parser {
    const std::string& s;
    size_t i = 0;
    std::string err;

    void ws() {
        while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
    }
    bool eat(char c) {
        ws();
        if (i < s.size() && s[i] == c) {
            ++i;
            return true;
        }
        return false;
    }
    std::optional<std::string> str() {
        ws();
        if (i >= s.size() || s[i] != '"') return std::nullopt;
        ++i;
        std::string out;
        while (i < s.size() && s[i] != '"') {
            char c = s[i++];
            if (c == '\\') {
                if (i >= s.size()) return std::nullopt;
                char e = s[i++];
                switch (e) {
                    case '"': out += '"'; break;
                    case '\\': out += '\\'; break;
                    case '/': out += '/'; break;
                    case 'n': out += '\n'; break;
                    case 't': out += '\t'; break;
                    case 'u': {
                        if (i + 4 > s.size()) return std::nullopt;
                        long v = std::strtol(s.substr(i, 4).c_str(), nullptr, 16);
                        i += 4;
                        if (v > 0x7f) return std::nullopt;  // ASCII only in tuning files
                        out += static_cast<char>(v);
                        break;
                    }
                    default: return std::nullopt;
                }
            } else {
                out += c;
            }
        }
        if (i >= s.size()) return std::nullopt;
        ++i;
        return out;
    }
    std::optional<TuningValue> value() {
        ws();
        if (i >= s.size()) return std::nullopt;
        if (s[i] == '"') {
            auto v = str();
            if (!v) return std::nullopt;
            return TuningValue{*v};
        }
        if (s.compare(i, 4, "true") == 0) {
            i += 4;
            return TuningValue{true};
        }
        if (s.compare(i, 5, "false") == 0) {
            i += 5;
            return TuningValue{false};
        }
        const char* start = s.c_str() + i;
        char* end = nullptr;
        double d = std::strtod(start, &end);
        if (end == start) return std::nullopt;
        i += static_cast<size_t>(end - start);
        return TuningValue{d};
    }
};

}  // namespace

std::string TuningFile::to_json() const {
    std::string out = "{\n";
    bool first = true;
    for (const auto& [k, v] : values) {
        if (!first) out += ",\n";
        first = false;
        out += "  " + quote(k) + ": ";
        if (std::holds_alternative<bool>(v)) {
            out += std::get<bool>(v) ? "true" : "false";
        } else if (std::holds_alternative<double>(v)) {
            char buf[64];
            std::snprintf(buf, sizeof buf, "%.17g", std::get<double>(v));
            out += buf;
        } else {
            out += quote(std::get<std::string>(v));
        }
    }
    return out + "\n}\n";
}

std::optional<TuningFile> TuningFile::from_json(const std::string& text, std::string& err) {
    Parser p{text};
    TuningFile t;
    if (!p.eat('{')) {
        err = "expected '{'";
        return std::nullopt;
    }
    if (!p.eat('}')) {
        do {
            auto k = p.str();
            if (!k || !p.eat(':')) {
                err = "expected \"key\": at offset " + std::to_string(p.i);
                return std::nullopt;
            }
            auto v = p.value();
            if (!v) {
                err = "bad or nested value for " + *k;
                return std::nullopt;
            }
            t.values[*k] = *v;
        } while (p.eat(','));
        if (!p.eat('}')) {
            err = "expected '}' at offset " + std::to_string(p.i);
            return std::nullopt;
        }
    }
    p.ws();
    if (p.i != text.size()) {
        err = "trailing content";
        return std::nullopt;
    }
    return t;
}

}  // namespace qe
