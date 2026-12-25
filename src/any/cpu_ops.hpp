// Every program the processor has. A group a file; each adds its functions to the table by the program's name.
#pragma once
#include "cpu_device.hpp"
#include "gguf.hpp"
#include "programs.hpp"
#include "cpu_ops_general.hpp"
#include "cpu_ops_products.hpp"
#include "cpu_ops_attention.hpp"
#include "cpu_ops_cells.hpp"
#include "cpu_ops_recurrence.hpp"
#include "cpu_ops_experts.hpp"
#include "cpu_ops_draft.hpp"
#include "cpu_check.hpp"

namespace any::cpu {
inline const std::unordered_map<const std::vector<uint32_t>*, std::string>& names() {
    static const auto found = [] {
        std::unordered_map<const std::vector<uint32_t>*, std::string> by_code;
        for (const auto& [name, code] : programs::all()) by_code[code] = name;
        return by_code;
    }();
    return found;
}
inline void add_programs(Table& table) {
    add_general(table);
    add_products(table);
    add_attention(table);
    add_cells(table);
    add_recurrence(table);
    add_experts(table);
    add_draft(table);
}
}  // namespace any::cpu
