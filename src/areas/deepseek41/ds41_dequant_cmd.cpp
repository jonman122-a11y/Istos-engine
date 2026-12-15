// src/areas/deepseek41/ds41_dequant_cmd.cpp - `istos-deepseek dequant --native <shard>`: decodes rows of the model's
// tensors to float32 for reference checks. CPU only.
//
// Reads commands from stdin, one per line, and answers each with one line on stdout ("ok <floats>" or "error ..."):
//   ROWS <tensor> <first row> <row count> <out file>    contiguous rows (a row = shape[0] values)
//   ROWLIST <tensor> <ids file> <out file>              the rows named in a file of little-endian int64 ids
//   SHAPE <tensor>                                      "ok <type> <dim0> <dim1> ..."
//   QUIT
// The output file is raw little-endian float32, rows one after another. Decoding uses ggml's own to_float for the
// stored type, so the values are exactly the ones the stored blocks hold.
#include <cstdio>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

#include "areas/deepseek41/ds41_weights.hpp"
#include "ggml.h"
#include "strata/artifact/gguf_reader.hpp"

namespace qe::ds41 {
namespace {

struct RowGeom {
    uint64_t row_elems = 0, row_bytes = 0, rows = 0;
};

bool geom(const strata::TensorInfo& t, RowGeom& g, std::string& err) {
    const auto* tr = ggml_get_type_traits((ggml_type) t.type);
    if (!tr || (!tr->to_float && t.type != GGML_TYPE_F32)) { err = "no decoder for type " + std::string(t.type_name()); return false; }
    g.row_elems = t.shape[0];
    if (g.row_elems % (uint64_t) tr->blck_size) { err = "row is not a whole number of blocks"; return false; }
    g.row_bytes = g.row_elems / (uint64_t) tr->blck_size * tr->type_size;
    g.rows = t.elements() / g.row_elems;
    return true;
}

}  // namespace

int dequant_command(const std::vector<std::string>& args) {
    std::string native;
    for (size_t i = 0; i + 1 < args.size(); ++i)
        if (args[i] == "--native") native = args[i + 1];
    std::string err;
    auto w = native.empty() ? nullptr : open_weights(native, err);
    if (!w) {
        std::fprintf(stderr, "istos-deepseek dequant: %s\n", native.empty() ? "--native is required" : err.c_str());
        return 1;
    }
    std::printf("ready\n");
    std::fflush(stdout);
    char line[8192];
    std::vector<float> out;
    while (std::fgets(line, sizeof line, stdin)) {
        std::istringstream in(line);
        std::string cmd, name;
        in >> cmd;
        if (cmd == "QUIT") break;
        in >> name;
        size_t shard = 0;
        const strata::TensorInfo* t = w->model->find(name, &shard);
        if (!t) { std::printf("error no tensor %s\n", name.c_str()); std::fflush(stdout); continue; }
        RowGeom g;
        if (!geom(*t, g, err)) { std::printf("error %s\n", err.c_str()); std::fflush(stdout); continue; }
        if (cmd == "SHAPE") {
            std::printf("ok %s", t->type_name());
            for (auto d : t->shape) std::printf(" %llu", (unsigned long long) d);
            std::printf("\n");
            std::fflush(stdout);
            continue;
        }
        std::vector<uint64_t> rows;
        std::string path;
        if (cmd == "ROWS") {
            uint64_t first = 0, count = 0;
            in >> first >> count >> path;
            if (first + count > g.rows || count == 0) { std::printf("error rows out of range\n"); std::fflush(stdout); continue; }
            for (uint64_t r = 0; r < count; ++r) rows.push_back(first + r);
        } else if (cmd == "ROWLIST") {
            std::string ids;
            in >> ids >> path;
            std::FILE* f = nullptr;
            if (fopen_s(&f, ids.c_str(), "rb") != 0 || !f) { std::printf("error cannot read %s\n", ids.c_str()); std::fflush(stdout); continue; }
            int64_t v = 0;
            bool bad = false;
            while (std::fread(&v, sizeof v, 1, f) == 1) {
                if (v < 0 || (uint64_t) v >= g.rows) bad = true;
                rows.push_back((uint64_t) v);
            }
            std::fclose(f);
            if (bad || rows.empty()) { std::printf("error row ids out of range\n"); std::fflush(stdout); continue; }
        } else {
            std::printf("error unknown command %s\n", cmd.c_str());
            std::fflush(stdout);
            continue;
        }
        const auto* tr = ggml_get_type_traits((ggml_type) t->type);
        const uint8_t* base = w->file(shard).tensor_data(*t);
        out.resize((size_t) (rows.size() * g.row_elems));
        for (size_t i = 0; i < rows.size(); ++i)
            if (t->type == GGML_TYPE_F32) std::memcpy(out.data() + i * g.row_elems, base + rows[i] * g.row_bytes, g.row_bytes);
            else tr->to_float(base + rows[i] * g.row_bytes, out.data() + i * g.row_elems, (int64_t) g.row_elems);
        std::FILE* o = nullptr;
        if (fopen_s(&o, path.c_str(), "wb") != 0 || !o) { std::printf("error cannot write %s\n", path.c_str()); std::fflush(stdout); continue; }
        const size_t n = std::fwrite(out.data(), sizeof(float), out.size(), o);
        std::fclose(o);
        if (n != out.size()) std::printf("error short write\n");
        else std::printf("ok %zu\n", out.size());
        std::fflush(stdout);
    }
    return 0;
}

}  // namespace qe::ds41
