// src/areas/deepseek41/ds41_t16_cmd.cpp - `istos-deepseek t16-check`: the CPU T16 decoder (ds41_t16.hpp) on one
// expert matrix of a T16 GGUF. CPU only.
//
//   t16-check --gguf <T16 file> --tensor blk.19.ffn_gate_exps.weight --expert 6 --out <prefix>
//             [--x <float32 file of k values>] [--tiles "0,0;1,0;0,1;last"]
// writes <prefix>.json (geometry, absolute offsets, the value table, the listed tiles' states and values),
// <prefix>.winner (W_inner [k][n] as fp16 bits) and, with --x, <prefix>.y (float64, n values).
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "areas/deepseek41/ds41_t16.hpp"
#include "strata/artifact/gguf_reader.hpp"

namespace qe::ds41 {

namespace {

std::string t16_arg(const std::vector<std::string>& a, const char* key, const char* fallback = "") {
    for (size_t i = 0; i + 1 < a.size(); ++i)
        if (a[i] == key) return a[i + 1];
    return fallback;
}

}  // namespace

int t16_check_command(const std::vector<std::string>& a) {
    const std::string path = t16_arg(a, "--gguf"), name = t16_arg(a, "--tensor"), out = t16_arg(a, "--out"),
                      xpath = t16_arg(a, "--x"), tiles = t16_arg(a, "--tiles", "0,0;1,0;0,1;last");
    const int expert = std::atoi(t16_arg(a, "--expert", "0").c_str());
    if (path.empty() || name.empty() || out.empty()) {
        std::fprintf(stderr, "t16-check: --gguf, --tensor and --out are required\n");
        return 2;
    }
    try {
        strata::GgufFile g(path);
        const strata::TensorInfo* t = g.find(name);
        if (!t) { std::fprintf(stderr, "t16-check: no tensor %s\n", name.c_str()); return 1; }
        const int k2 = t16::k2_of(t->type);
        if (!k2 || t->shape.size() != 3) {
            std::fprintf(stderr, "t16-check: %s is not a T16 expert tensor (type %u)\n", name.c_str(), t->type);
            return 1;
        }
        const int64_t k = (int64_t) t->shape[0], n = (int64_t) t->shape[1], E = (int64_t) t->shape[2];
        if (k % 128 || n % 128 || expert < 0 || expert >= E) { std::fprintf(stderr, "t16-check: bad geometry or expert\n"); return 1; }
        const uint64_t mb = t16::matrix_bytes(k, n, k2);
        const uint64_t room = g.file_size() - g.data_start();
        if (t->offset > room || mb * (uint64_t) E > room - t->offset) { std::fprintf(stderr, "t16-check: tensor outside the file\n"); return 1; }
        const uint8_t* blob = g.tensor_data(*t) + mb * (uint64_t) expert;
        const uint64_t toff = g.data_start() + t->offset, eoff = toff + mb * (uint64_t) expert;

        std::vector<uint16_t> w((size_t) (k * n));
        std::vector<double> y;
        if (!xpath.empty()) {
            std::vector<float> x((size_t) k);
            std::ifstream xf(xpath, std::ios::binary);
            if (!xf.read((char*) x.data(), (std::streamsize) (k * 4))) { std::fprintf(stderr, "t16-check: cannot read %lld floats from %s\n", (long long) k, xpath.c_str()); return 1; }
            y.resize((size_t) n);
            t16::forward_ref(blob, k, n, k2, x.data(), w, y.data());
        } else {
            t16::decode_inner_bits(blob, k, n, k2, w.data());
        }
        {
            std::ofstream f(out + ".winner", std::ios::binary);
            f.write((const char*) w.data(), (std::streamsize) (w.size() * 2));
        }
        if (!y.empty()) {
            std::ofstream f(out + ".y", std::ios::binary);
            f.write((const char*) y.data(), (std::streamsize) (y.size() * 8));
        }
        FILE* j = std::fopen((out + ".json").c_str(), "w");
        if (!j) { std::fprintf(stderr, "t16-check: cannot write %s.json\n", out.c_str()); return 1; }
        std::fprintf(j, "{\"tensor\": \"%s\", \"type\": %u, \"type_name\": \"%s\", \"k\": %lld, \"n\": %lld, \"experts\": %lld,\n",
                     name.c_str(), t->type, t16::type_name(t->type), (long long) k, (long long) n, (long long) E);
        std::fprintf(j, " \"expert\": %d, \"tensor_file_offset\": %llu, \"expert_file_offset\": %llu, \"matrix_bytes\": %llu, \"trellis_bytes\": %llu,\n",
                     expert, (unsigned long long) toff, (unsigned long long) eoff, (unsigned long long) mb,
                     (unsigned long long) t16::trellis_bytes(k, n, k2));
        std::fprintf(j, " \"value_table_f16_bits\": [");
        for (int b = 0; b < 511; ++b) std::fprintf(j, "%s%u", b ? ", " : "", (unsigned) t16::value_table_bits()[(size_t) b]);
        std::fprintf(j, "],\n \"tiles\": [");
        size_t at = 0;
        bool first = true;
        while (at < tiles.size()) {
            size_t end = tiles.find(';', at);
            if (end == std::string::npos) end = tiles.size();
            const std::string item = tiles.substr(at, end - at);
            at = end + 1;
            int64_t kb = k / 16 - 1, nb = n / 16 - 1;
            if (item != "last") {
                const size_t c = item.find(',');
                if (c == std::string::npos) continue;
                kb = std::atoll(item.substr(0, c).c_str());
                nb = std::atoll(item.substr(c + 1).c_str());
            }
            const uint8_t* tile = blob + (uint64_t) (nb * (k / 16) + kb) * t16::tile_bytes(k2);
            std::fprintf(j, "%s\n  {\"kb\": %lld, \"nb\": %lld, \"file_offset\": %llu, \"states\": [", first ? "" : ",", (long long) kb,
                         (long long) nb, (unsigned long long) (eoff + (uint64_t) (nb * (k / 16) + kb) * t16::tile_bytes(k2)));
            for (int p = 0; p < 256; ++p) std::fprintf(j, "%s%u", p ? ", " : "", t16::tile_state(tile, p, k2));
            std::fprintf(j, "], \"value_bits\": [");
            for (int p = 0; p < 256; ++p)
                std::fprintf(j, "%s%u", p ? ", " : "", (unsigned) t16::value_table_bits()[(size_t) t16::code_of(t16::tile_state(tile, p, k2))]);
            std::fprintf(j, "]}");
            first = false;
        }
        std::fprintf(j, "\n ]}\n");
        std::fclose(j);
        std::printf("t16-check: %s expert %d (%s, k %lld n %lld) -> %s.*\n", name.c_str(), expert, t16::type_name(t->type),
                    (long long) k, (long long) n, out.c_str());
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "t16-check: %s\n", e.what());
        return 1;
    }
}

}  // namespace qe::ds41
