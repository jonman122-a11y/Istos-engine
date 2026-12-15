#include "experts/deepseek_router.hpp"

#include <charconv>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <sstream>
#include <string>

namespace qe {
namespace {

bool parse_row(const std::string& line, deepseek::RouterRow& row) {
    std::istringstream words(line);
    std::string token;
    for (float& value : row) {
        if (!(words >> token)) return false;
        const char* begin = token.data();
        const char* end = begin + token.size();
        if (*begin == '+') {
            ++begin;
            if (begin == end || *begin == '+' || *begin == '-') return false;
        }
        const auto [pos, err] = std::from_chars(begin, end, value);
        if (pos != end || err != std::errc{} || !std::isfinite(value)) return false;
    }
    return !(words >> token);
}

}  // namespace

int deepseek_router_command(int argc) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: istos deepseek-router < rows.txt\n");
        return 2;
    }
    std::string line;
    deepseek::RouterRow correction, logits;
    if (!std::getline(std::cin, line) || !parse_row(line, correction)) {
        std::fprintf(stderr, "deepseek-router: first row must contain 384 finite correction values\n");
        return 2;
    }
    int row = 0;
    while (std::getline(std::cin, line)) {
        ++row;
        deepseek::Choices selected;
        if (!parse_row(line, logits) || !deepseek::route_text(logits, correction, selected)) {
            std::fprintf(stderr, "deepseek-router: expected 384 finite logits on input line %d\n", row + 1);
            return 2;
        }
        for (int i = 0; i < deepseek::top_k; ++i) {
            const auto& c = selected[i];
            std::printf("%s%d:%.9g", i ? " " : "", c.expert, c.weight);
        }
        std::putchar('\n');
    }
    if (!row || !std::cin.eof()) {
        std::fprintf(stderr, "deepseek-router: need at least one complete logit row and a clean end of input\n");
        return 2;
    }
    return 0;
}

}  // namespace qe
