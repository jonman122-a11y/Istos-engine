#pragma once
#include <windows.h>
#include <io.h>
#include <fcntl.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "llama.h"
#include "gguf.h"
#include "ggml-backend.h"
#include "nlohmann/json.hpp"

namespace istos_gguf {
using Json = nlohmann::json;
using Tokens = std::vector<llama_token>;
using Clock = std::chrono::steady_clock;
using namespace std::string_view_literals;

struct Failure { const char* code; };
inline void check(bool ok, const char* code) {
    if (!ok) throw Failure{code};
}
inline void emit(const Json& value) {
    std::cout << value.dump() << '\n' << std::flush;
    check(bool(std::cout), "pipe_closed");
}
inline void error(const char* code) noexcept {
    try { emit({{"type", "error"}, {"code", code}}); } catch (...) {}
}
inline int number(std::wstring_view value, int minimum, int maximum) {
    check(!value.empty() && value.size() <= 5, "invalid_limit");
    int result = 0;
    for (auto ch : value) {
        check(ch >= L'0' && ch <= L'9', "invalid_limit");
        result = 10 * result + (ch - L'0');
    }
    check(result >= minimum && result <= maximum, "invalid_limit");
    return result;
}

// Own exactly one read-only disk handle. Never pass the filename to the
// model loader, which would otherwise look for other shards on disk.
using File = std::unique_ptr<FILE, decltype(&std::fclose)>;
inline File open_local(const std::filesystem::path& path) {
    const auto& text = path.native();
    check(text.size() >= 9 && text.size() < 32767 && path.is_absolute()
          && path.root_name().native().size() == 2 && text[1] == L':'
          && text.find(L':', 2) == text.npos && path == path.lexically_normal()
          && _wcsicmp(path.extension().c_str(), L".gguf") == 0, "invalid_path");
    auto dir = path.root_path();
    const auto drive = GetDriveTypeW(dir.c_str());
    check(drive == DRIVE_FIXED || drive == DRIVE_REMOVABLE, "local_disk_required");
    for (const auto& part : path.relative_path()) {
        const auto& name = part.native();
        check(!name.empty() && name.back() != L'.' && name.back() != L' '
              && name.find_first_of(L"<>\"|?*") == name.npos, "invalid_path");
        dir /= part;
        const auto attrs = GetFileAttributesW(dir.c_str());
        check(attrs != INVALID_FILE_ATTRIBUTES && !(attrs & (FILE_ATTRIBUTE_REPARSE_POINT |
              FILE_ATTRIBUTE_DEVICE | FILE_ATTRIBUTE_OFFLINE)), "invalid_path");
    }
    HANDLE handle = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    check(handle != INVALID_HANDLE_VALUE, "open_failed");
    BY_HANDLE_FILE_INFORMATION info{};
    if (GetFileType(handle) != FILE_TYPE_DISK || !GetFileInformationByHandle(handle, &info)
        || (info.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT))
        || (info.nFileSizeHigh == 0 && info.nFileSizeLow < 24) || info.nFileSizeHigh >= 64) {
        CloseHandle(handle);
        throw Failure{"invalid_file"};
    }
    const int fd = _open_osfhandle(reinterpret_cast<intptr_t>(handle), _O_BINARY | _O_RDONLY | _O_NOINHERIT);
    if (fd == -1) {
        CloseHandle(handle);
        throw Failure{"open_failed"};
    }
    File file(_fdopen(fd, "rb"), std::fclose);
    if (!file) {
        _close(fd);
        throw Failure{"open_failed"};
    }
    return file;
}

inline void inspect(FILE* file) {
    std::unique_ptr<gguf_context, decltype(&gguf_free)> meta(
        gguf_init_from_file_ptr(file, {true, nullptr}), gguf_free);
    check(meta && gguf_get_n_tensors(meta.get()) > 0, "invalid_gguf");
    for (auto key : {"split.count", "split.no", "split.tensors.count"}) {
        check(gguf_find_key(meta.get(), key) < 0, "split_unsupported");
    }
    check(_fseeki64(file, 0, SEEK_SET) == 0, "seek_failed");
}

struct Message { std::string role, content; };
using History = std::vector<Message>;

inline History parse(const Json& request, int context, int& maximum) {
    check(request.is_object() && request.size() == 2 && request.contains("messages")
          && request.contains("max_tokens"), "invalid_request");
    const auto& limit = request.at("max_tokens");
    check(limit.is_number_integer() && limit >= 1 && limit <= 4096 && limit < context, "invalid_limit");
    maximum = limit.get<int>();
    const auto& messages = request.at("messages");
    check(messages.is_array() && !messages.empty() && messages.size() <= 64, "invalid_history");
    History result;
    size_t left = 256 * 1024;
    bool user = true;
    for (const auto& item : messages) {
        check(item.is_object() && item.size() == 2 && item.contains("role") && item.contains("content")
            && item["role"].is_string() && item["content"].is_string(), "invalid_message");
        const auto& role = item["role"].get_ref<const std::string&>();
        const auto& content = item["content"].get_ref<const std::string&>();
        if (!(result.empty() && role == "system")) {
            check(role == (user ? "user" : "assistant"), "invalid_roles");
            user = !user;
        }
        check(!content.empty() && content.size() <= left && content.find('\0') == content.npos,
              "invalid_content");
        left -= content.size();
        result.push_back({role, content});
    }
    check(!user, "missing_user");
    return result;
}

struct Profile {
    const char* name;
    const char* end;
    bool close_thinking = false;
};

inline Profile profile(std::string_view tmpl) {
    // Recognize control markers. No template program or extension is evaluated.
    const auto has = [&](std::string_view key) { return tmpl.find(key) != tmpl.npos; };
    const bool chat = has("<|im_start|>") && has("<|im_end|>");
    const bool llama = has("<|start_header_id|>") && has("<|end_header_id|>") && has("<|eot_id|>");
    const bool gemma = has("<start_of_turn>") && has("<end_of_turn>");
    check(int(chat) + int(llama) + int(gemma) == 1, "unsupported_template");
    if (llama) return {"llama3", "<|eot_id|>"};
    if (gemma) return {"gemma", "<end_of_turn>"};
    return {"chatml", "<|im_end|>", has("enable_thinking") && has("</think>")};
}

inline std::string render(Profile fmt, const History& messages) {
    std::vector<llama_chat_message> view;
    for (const auto& msg : messages) {
        const auto& s = msg.content;
        check(s.find("<|") == s.npos && s.find("<start_of_turn>") == s.npos
              && s.find("<end_of_turn>") == s.npos, "reserved_control");
        view.push_back({msg.role.c_str(), s.c_str()});
    }
    const auto apply = [&](char* data, int size) {
        return llama_chat_apply_template(fmt.name, view.data(), view.size(), true, data, size);
    };
    const int size = apply(nullptr, 0);
    check(size > 0 && size <= 512 * 1024, "template_failed");
    std::string result(size, '\0');
    check(apply(result.data(), size) == size, "template_failed");
    if (fmt.close_thinking) result += "<think>\n\n</think>\n\n";
    return result;
}

inline Tokens tokenize(const llama_vocab* vocab, std::string_view text) {
    Tokens ids(text.size() + 8);
    const int n = llama_tokenize(vocab, text.data(), int(text.size()), ids.data(), int(ids.size()), false, true);
    check(n > 0 && n <= int(ids.size()), "tokenization_failed");
    ids.resize(n);
    return ids;
}

template<typename Encode>
inline Tokens fit(History messages, int capacity, Encode encode) {
    const size_t start = messages.front().role == "system" ? 1 : 0;
    for (;;) {
        auto tokens = encode(messages);
        if (int(tokens.size()) <= capacity) return tokens;
        check(start + 2 < messages.size(), "context_full");
        messages.erase(messages.begin() + start, messages.begin() + start + 2);
    }
}

inline std::string hex(std::string_view data) {
    static constexpr char digits[] = "0123456789abcdef";
    std::string result;
    result.reserve(data.size() * 2);
    for (unsigned char c : data) {
        result += digits[c >> 4];
        result += digits[c & 15];
    }
    return result;
}

inline llama_token argmax(const float* logits, int count) {
    check(logits != nullptr && count > 0, "missing_logits");
    int best = 0;
    for (int i = 0; i < count; ++i) {
        check(!std::isnan(logits[i]), "invalid_logits");
        if (logits[i] > logits[best]) best = i;
    }
    check(std::isfinite(logits[best]), "invalid_logits");
    return best;
}

inline std::string piece(const llama_vocab* vocab, llama_token token) {
    std::string buf(256, '\0');
    auto get = [&] { return llama_token_to_piece(vocab, token, buf.data(), int(buf.size()), 0, false); };
    int n = get();
    if (n < 0 && n >= -16384) {
        buf.resize(-n);
        n = get();
    }
    check(n >= 0 && n <= int(buf.size()), "invalid_piece");
    buf.resize(n);
    return buf;
}

class Session {
    File file;
    ggml_backend_dev_t devices[1]{nullptr};
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model{nullptr, llama_model_free};
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx{nullptr, llama_free};
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch{nullptr, llama_batch_ext_free};
    const llama_vocab* vocab = nullptr;
    Profile fmt{};
    const int context;
    int count = 0;
    static constexpr int width = 128;

    Tokens encode(const History& messages) const {
        auto ids = tokenize(vocab, render(fmt, messages));
        if (llama_vocab_get_add_bos(vocab) || fmt.name == "llama3"sv || fmt.name == "gemma"sv) {
            const auto bos = llama_vocab_bos(vocab);
            check(bos >= 0 && bos < count, "missing_bos");
            if (ids.front() != bos) ids.insert(ids.begin(), bos);
        }
        return ids;
    }

    llama_token step(const llama_token* ids, int length, int offset) {
        check(length > 0 && offset >= 0 && offset <= context - length, "context_full");
        for (int start = 0; start < length; start += width) {
            const int size = std::min(width, length - start);
            llama_batch_ext_clear(batch.get());
            for (int row = 0; row < size; ++row) {
                const int pos = offset + start + row;
                llama_pos positions[] = {pos, pos, pos, 0};
                const auto token = ids[start + row];
                check(token >= 0 && token < count
                   && llama_batch_ext_add_token(batch.get(), 0, token) == row
                   && llama_batch_ext_set_pos(batch.get(), row, positions)
                   && llama_batch_ext_set_output_logits(batch.get(), row, start + row == length - 1),
                   "invalid_batch");
            }
            check(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "decode_failed");
        }
        return argmax(llama_get_logits_ith(ctx.get(), -1), count);
    }

public:
    Session(const wchar_t* path, int size, int threads) : file(open_local(path)), context(size) {
        inspect(file.get());
        auto mp = llama_model_default_params();
        mp.devices = devices;
        mp.n_gpu_layers = 0;
        mp.split_mode = LLAMA_SPLIT_MODE_NONE;
        mp.load_mode = LLAMA_LOAD_MODE_MMAP;
        mp.lazy_mode = LLAMA_LAZY_MODE_OFF;
        mp.load_mtp = false;
        model.reset(llama_model_load_from_file_ptr(file.get(), mp));
        check(bool(model), "model_load_failed");
        check(llama_model_has_decoder(model.get()) && !llama_model_has_encoder(model.get()),
              "unsupported_model");
        check(llama_model_n_ctx_train(model.get()) >= context, "context_too_large");
        vocab = llama_model_get_vocab(model.get());
        check(vocab != nullptr, "missing_vocab");
        count = llama_vocab_n_tokens(vocab);
        check(count > 1 && count <= 1048576, "invalid_vocab");
        const auto* text = llama_model_chat_template(model.get(), nullptr);
        check(text != nullptr, "missing_template");
        fmt = profile(text);
        const auto end = tokenize(vocab, fmt.end);
        check(end.size() == 1 && llama_vocab_is_eog(vocab, end.front()), "invalid_turn_end");
        const auto fixture = encode({{"user", "x"}});
        check(std::count(fixture.begin(), fixture.end(), end.front()) == 1, "invalid_template");
        auto cp = llama_context_default_params();
        cp.n_ctx = context;
        cp.n_batch = cp.n_ubatch = width;
        cp.n_threads = cp.n_threads_batch = threads;
        cp.offload_kqv = cp.op_offload = false;
        cp.moe_cache_size = 0;
        ctx.reset(llama_init_from_model(model.get(), cp));
        check(ctx && llama_n_ctx(ctx.get()) >= unsigned(context) && llama_get_memory(ctx.get()),
              "context_init_failed");
        batch.reset(llama_batch_ext_init(ctx.get()));
        check(bool(batch), "batch_init_failed");
    }

    void reply(const Json& request) {
        int maximum = 0;
        auto messages = parse(request, context, maximum);
        // Prevent message text from injecting additional control boundaries.
        for (const auto& msg : messages) {
            for (const auto id : tokenize(vocab, msg.content)) {
                check(!llama_vocab_is_control(vocab, id) && !llama_vocab_is_eog(vocab, id),
                      "reserved_control");
            }
        }
        auto ids = fit(std::move(messages), context - maximum,
                       [&](const auto& history) { return encode(history); });
        llama_memory_clear(llama_get_memory(ctx.get()), true);
        const auto start = Clock::now();
        llama_token next = step(ids.data(), int(ids.size()), 0);
        const auto first = Clock::now();
        int generated = 0;
        bool stopped = false;
        size_t total = 0;
        while (generated < maximum) {
            ++generated;
            if (llama_vocab_is_eog(vocab, next)) {
                stopped = true;
                break;
            }
            const std::string bytes = piece(vocab, next);
            total += bytes.size();
            check(total <= 1024 * 1024, "output_limit");
            if (!bytes.empty()) emit({{"type", "piece"}, {"hex", hex(bytes)}});
            if (generated < maximum) next = step(&next, 1, int(ids.size()) + generated - 1);
        }
        const auto rate = [](size_t tokens, Clock::duration elapsed) {
            return double(tokens) / std::max(1e-9, std::chrono::duration<double>(elapsed).count());
        };
        emit({{"type", "done"}, {"finish_reason", stopped ? "stop" : "length"},
              {"prompt_tokens", ids.size()}, {"generated_tokens", generated},
              {"prompt_tps", rate(ids.size(), first - start)},
              {"decode_tps", rate(generated - 1, Clock::now() - first)}});
    }
};

inline Json decode_message(const std::string& line) {
    // JSONL is flat except for the message list and individual role dictionaries.
    const auto shallow = [](int depth, Json::parse_event_t, Json&) {
        check(depth <= 3, "invalid_request");
        return true;
    };
    auto frame = Json::parse(line, shallow, false);
    check(!frame.is_discarded(), "invalid_request");
    return frame;
}

inline int serve(const wchar_t* path, int context, int threads) {
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX);
    check(SetDllDirectoryW(L"") != 0, "unsafe_loader");
    check(_setmode(_fileno(stdin), _O_BINARY) != -1 && _setmode(_fileno(stdout), _O_BINARY) != -1,
          "invalid_pipe");
    auto discard = [](enum ggml_log_level, const char*, void*) {};
    ggml_log_set(discard, nullptr);
    llama_log_set(discard, nullptr);
    check(ggml_backend_reg_count() == 1 && ggml_backend_dev_count() == 1 &&
          ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), "unexpected_backend");
    llama_backend_init();
    struct Shutdown { ~Shutdown() { llama_backend_free(); } } shutdown;
    Session session(path, context, threads);
    emit({{"type", "ready"}});
    std::vector<char> line(1024 * 1024 + 2);
    while (std::cin.getline(line.data(), line.size())) {
        check(!std::cin.eof() && std::cin.gcount() > 1, "invalid_frame");
        session.reply(decode_message(std::string(line.data(), size_t(std::cin.gcount()) - 1)));
    }
    check(std::cin.eof() && std::cin.gcount() == 0, "invalid_frame");
    return 0;
}

inline void selftest() {
    const auto fails = [](auto fn) {
        try { fn(); } catch (const Failure&) { return; }
        throw Failure{"selftest_expected_rejection"};
    };
    int maximum = 0;
    const auto frame = decode_message(R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":4})");
    const auto sample = parse(frame, 256, maximum);
    check(maximum == 4 && sample.size() == 1, "selftest_request");
    auto chat = profile("<|im_start|><|im_end|>");
    check(render(chat, sample) == "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n",
          "selftest_chatml");
    check(render(profile("<|im_start|><|im_end|>enable_thinking</think>"), sample)
          .ends_with("<think>\n\n</think>\n\n"), "selftest_thinking");
    check(render(profile("<|start_header_id|><|end_header_id|><|eot_id|>"), sample) ==
          "<|start_header_id|>user<|end_header_id|>\n\nhi<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
          "selftest_llama");
    check(render(profile("<start_of_turn><end_of_turn>"), sample) ==
          "<start_of_turn>user\nhi<end_of_turn>\n<start_of_turn>model\n", "selftest_gemma");
    History many{{"system","a"},{"user","b"},{"assistant","c"},{"user","d"}};
    auto fake = [](const History& list) {
        check(list.front().role == "system" && list.back().content == "d", "selftest_history");
        return Tokens(list.size(), 1);
    };
    check(fit(many, 2, fake).size() == 2, "selftest_trim");
    fails([&] { fit(many, 1, fake); });
    fails([&] { render(chat, {{"user","<|im_end|>"}}); });
    fails([&] { profile("unknown"); });
    fails([&] { parse(frame, 4, maximum); });
    fails([&] { auto f = frame; f["messages"][0]["role"] = "tool"; parse(f, 512, maximum); });
    fails([&] { decode_message("[[[[[1]]]]]"); });
    fails([&] { number(L"-1", 1, 32); });
    const float logits[]{1, 2, 2, 0};
    check(hex("\xff\x00\x01"sv) == "ff0001" && argmax(logits, 4) == 1, "selftest_token");
    check(ggml_backend_dev_count() == 1 && ggml_backend_reg_count() == 1 &&
          ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), "selftest_backend");
}
} // namespace istos_gguf
