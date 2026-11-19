#pragma once
#include "engine/metal/runtime.hpp"
namespace engine::metal {
void embedding(Batch&, const Buffer& weights, const Buffer& ids, const Buffer& x, std::size_t rows, std::size_t width,
               WeightStorage storage = WeightStorage::f32);
void linear(Batch&, const Buffer& x, const Buffer& weights, const Buffer* bias, const Buffer& y,
            std::size_t rows, std::size_t in, std::size_t out, std::size_t x_offset = 0, WeightStorage storage = WeightStorage::f32);
void rms_norm(Batch&, const Buffer& x, const Buffer& scale, const Buffer& y, std::size_t rows, std::size_t width, float epsilon);
void softmax(Batch&, const Buffer& x, std::size_t rows, std::size_t width);
// cos_sin contains rows * dim host-generated values from math::rope_table.
void rope(Batch&, const Buffer& x, const Buffer& cos_sin, std::size_t rows, std::size_t heads, std::size_t dim);
void append(Batch&, const Buffer& k, const Buffer& v, const Buffer& keys, const Buffer& values, std::size_t count, std::size_t offset);
void attention_scores(Batch&, const Buffer& q, const Buffer& k, const Buffer& scores, std::size_t rows,
                      std::size_t heads, std::size_t kv_heads, std::size_t dim, std::size_t offset);
void attention_values(Batch&, const Buffer& scores, const Buffer& v, const Buffer& y, std::size_t rows,
                      std::size_t heads, std::size_t kv_heads, std::size_t dim, std::size_t offset);
void attention(Batch&, const Buffer& q, const Buffer& k, const Buffer& v, const Buffer& scores, const Buffer& y,
               std::size_t rows, std::size_t heads, std::size_t kv_heads, std::size_t dim, std::size_t offset);
void swiglu(Batch&, const Buffer& gate, const Buffer& up, std::size_t count);
void add(Batch&, const Buffer& x, const Buffer& residual, std::size_t count);
}
