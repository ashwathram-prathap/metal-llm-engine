#pragma once
#include "engine/float_view.hpp"
#include <cstddef>
#include <span>
#include <vector>
namespace engine::math {
std::vector<float> linear(std::span<const float> x, std::size_t rows, std::size_t in,
    FloatView weights, std::size_t out, FloatView bias);
std::vector<float> layer_norm(std::span<const float> x, std::size_t width,
    FloatView scale, FloatView bias, float epsilon);
void softmax(std::span<float> x);
void gelu(std::span<float> x);
std::vector<float> causal_attention(std::span<const float> qkv, std::size_t tokens,
    std::size_t width, std::size_t heads);
void add_in_place(std::span<float> x, std::span<const float> residual);
}
