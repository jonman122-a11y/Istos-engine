// istos-vision: write arrays as .npy (format 1.0) for stage-by-stage comparison with reference.py.
#pragma once
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace istos::vision {

// descr: "<f4" or "|u1"; shape in C order. True when the whole file was written.
inline bool write_npy(const std::string& path, const char* descr, const std::vector<size_t>& shape, const void* data,
                      size_t elem_bytes) {
    std::string dims;
    size_t count = 1;
    for (size_t i = 0; i < shape.size(); ++i) {
        dims += std::to_string(shape[i]) + (shape.size() == 1 || i + 1 < shape.size() ? "," : "");
        count *= shape[i];
    }
    std::string head = std::string("{'descr': '") + descr + "', 'fortran_order': False, 'shape': (" + dims + "), }";
    const size_t total = 10 + head.size() + 1;
    head.append((64 - total % 64) % 64, ' ');
    head.push_back('\n');
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const uint16_t hlen = (uint16_t) head.size();
    bool ok = std::fwrite("\x93NUMPY\x01\x00", 1, 8, f) == 8 && std::fwrite(&hlen, 2, 1, f) == 1 &&
              std::fwrite(head.data(), 1, head.size(), f) == head.size() &&
              (count == 0 || std::fwrite(data, elem_bytes, count, f) == count);
    ok = std::fclose(f) == 0 && ok;
    return ok;
}

}  // namespace istos::vision
