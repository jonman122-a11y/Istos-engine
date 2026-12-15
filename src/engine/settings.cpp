// src/engine/settings.cpp - see settings.hpp.
#include "engine/settings.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>

#include "util/json.hpp"

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace qe::settings {
namespace {

bool valid_name(const std::string& n) {
    if (n.size() < 4 || n.compare(0, 3, "QE_") != 0) return false;
    for (char c : n)
        if (!((c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_')) return false;
    return true;
}

// One section's entries into `out` (later sections overwrite earlier ones).
void take(const json::Value* sec, std::map<std::string, std::string>& out, std::vector<std::string>& refused) {
    if (sec == nullptr || sec->kind != json::Value::Kind::Object) return;
    for (const auto& [k, v] : sec->members) {
        if (!valid_name(k)) { refused.push_back(k); continue; }
        switch (v.kind) {
            case json::Value::Kind::Null: out.erase(k); break;   // the built-in default
            case json::Value::Kind::Bool: out[k] = v.b ? "1" : "0"; break;
            case json::Value::Kind::Number:
            case json::Value::Kind::String: out[k] = v.text; break;
            default: refused.push_back(k); break;
        }
    }
}

std::string default_path() {
#if defined(_WIN32)
    wchar_t buf[MAX_PATH * 2];
    const DWORD n = GetModuleFileNameW(nullptr, buf, (DWORD) (sizeof(buf) / sizeof(buf[0])));
    if (n == 0 || n >= sizeof(buf) / sizeof(buf[0])) return "";
    std::wstring p(buf, n);
    const size_t s = p.find_last_of(L"\\/");
    if (s == std::wstring::npos) return "";
    p = p.substr(0, s) + L"\\..\\settings\\istos-settings.json";
    const int len = WideCharToMultiByte(CP_UTF8, 0, p.c_str(), (int) p.size(), nullptr, 0, nullptr, nullptr);
    std::string out((size_t) len, '\0');
    WideCharToMultiByte(CP_UTF8, 0, p.c_str(), (int) p.size(), out.data(), len, nullptr, nullptr);
    return out;
#else
    return "";
#endif
}

void set_env(const std::string& k, const std::string& v) {
#if defined(_WIN32)
    _putenv_s(k.c_str(), v.c_str());
#else
    setenv(k.c_str(), v.c_str(), 1);
#endif
}

std::string join(const std::vector<std::pair<std::string, std::string>>& v) {
    std::string s;
    for (const auto& entry : v) s += (s.empty() ? "" : " ") + entry.first;
    return s;
}

}  // namespace

Plan plan(std::string_view text, const std::string& area, const std::function<const char*(const char*)>& get) {
    Plan p;
    std::string err;
    const auto doc = json::parse(text, err);
    if (!doc) { p.error = err; return p; }
    if (doc->kind != json::Value::Kind::Object) { p.error = "the settings file is not a JSON object"; return p; }
    std::map<std::string, std::string> want;
    take(doc->get("engine"), want, p.refused);
    if (const json::Value* m = doc->get("models"); m != nullptr && m->kind == json::Value::Kind::Object)
        take(m->get(area), want, p.refused);
    for (const auto& [k, v] : want) {
        if (const char* now = get(k.c_str()); now != nullptr) p.kept.emplace_back(k, now);
        else p.set.emplace_back(k, v);
    }
    return p;
}

Plan apply(const std::string& area) {
    std::string path;
    bool explicit_path = false;
    if (const char* s = std::getenv("QE_SETTINGS"); s != nullptr && *s) {
        const std::string v = s;
        if (v == "none" || v == "0" || v == "off") {
            std::fprintf(stderr, "istos: settings: none (QE_SETTINGS=%s)\n", s);
            return {};
        }
        path = v;
        explicit_path = true;
    } else {
        path = default_path();
    }
    if (path.empty()) return {};
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        if (explicit_path) std::fprintf(stderr, "istos: settings: cannot read %s; built-in defaults\n", path.c_str());
        return {};
    }
    std::stringstream ss;
    ss << f.rdbuf();
    Plan p = plan(ss.str(), area, [](const char* k) { return std::getenv(k); });
    if (!p.error.empty()) {
        std::fprintf(stderr, "istos: settings: %s does not parse (%s); built-in defaults\n", path.c_str(), p.error.c_str());
        return p;
    }
    for (const auto& [k, v] : p.set) set_env(k, v);
    std::fprintf(stderr, "istos: settings %s (%s): applied [%s]; environment kept [%s]%s\n", path.c_str(), area.c_str(),
                 join(p.set).c_str(), join(p.kept).c_str(), p.refused.empty() ? "" : "; refused some entries (not QE_*)");
    return p;
}

}  // namespace qe::settings
