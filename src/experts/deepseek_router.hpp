#pragma once
#include <array>

namespace qe::deepseek {

// V4.1-Flash-1017 text trunk. One row after the float32 projection and gate temperature.
inline constexpr int experts = 384;
inline constexpr int top_k = 6;
using RouterRow = std::array<float, experts>;
struct Choice { int expert; float weight; };
using Choices = std::array<Choice, top_k>;

// Returns false for non-finite inputs. Equal selection scores prefer the lower expert ID.
bool route_text(const RouterRow& logits, const RouterRow& correction, Choices& selected);

}  // namespace qe::deepseek
