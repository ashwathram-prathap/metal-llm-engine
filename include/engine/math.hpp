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
std::vector<float> linear_transposed(std::span<const float> x, std::size_t rows,
    std::size_t in, FloatView weights, std::size_t out, FloatView bias = {nullptr, 0});
std::vector<float> rms_norm(std::span<const float> x, std::size_t width, FloatView scale, float epsilon);
// Each row stores head_dim/2 cosines followed by head_dim/2 sines. Uses the
// CPU RoPE formula so device backends can consume exactly the same F32 values.
void rope_table(std::span<float> table, std::size_t head_dim, std::size_t offset, float theta);
void rope(std::span<float> x, std::size_t heads, std::size_t head_dim, std::size_t offset, float theta);
void swiglu(std::span<float> gate, std::span<const float> up);
std::vector<float> grouped_attention(std::span<const float> queries, std::span<const float> keys,
    std::span<const float> values, std::size_t heads, std::size_t kv_heads,
    std::size_t head_dim, std::size_t offset);
}
