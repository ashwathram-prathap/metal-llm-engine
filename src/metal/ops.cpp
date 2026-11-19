#include "engine/metal/ops.hpp"
#include "engine/metal/params.h"
#include <array>
#include <cmath>
#include <stdexcept>

namespace engine::metal {
namespace {
void fits(const Buffer& b, std::size_t count) {
    if (!count || count > b.size()) throw std::invalid_argument("Metal buffer shape mismatch");
    (void)u32(count); // Kernels use uint indexing, including flattened products.
}
std::size_t elements(std::size_t a, std::size_t b) { const auto n = product(a, b); (void)u32(n); return n; }
std::size_t groups(std::size_t n, std::size_t width = 256) { return (n + width - 1) / width; }
void weight_fits(const Buffer& weights, std::size_t rows, std::size_t width, WeightStorage storage) {
    const auto count = elements(rows, width);
    if (storage == WeightStorage::f32) { fits(weights, count); return; }
    const auto bytes = storage == WeightStorage::f16 ? product(count, 2) : product(rows, q4_row_bytes(width));
    (void)u32(bytes); // Packed kernels also use uint for byte offsets.
    if (!bytes || bytes > product(weights.size(), sizeof(float))) throw std::invalid_argument("packed Metal weight size mismatch");
}
template<class Params, std::size_t N>
void run(Batch& batch, const char* name, const std::array<Buffer, N>& buffers, const Params& params,
         MTL::Size grid, MTL::Size block = {256, 1, 1}) {
    batch.dispatch(name, buffers, &params, sizeof(params), grid, block);
}
AttentionParams attention_params(std::size_t rows, std::size_t heads, std::size_t kv_heads, std::size_t dim, std::size_t offset) {
    if (!rows || !heads || !kv_heads || heads % kv_heads || !dim || offset > UINT32_MAX - u32(rows))
        throw std::invalid_argument("Metal attention shape mismatch");
    return {u32(rows), u32(heads), u32(kv_heads), u32(dim), u32(offset), u32(offset + rows)};
}
}
void embedding(Batch& b, const Buffer& weights, const Buffer& ids, const Buffer& x, std::size_t rows, std::size_t width, WeightStorage storage) {
    fits(ids, rows); fits(x, elements(rows, width)); weight_fits(weights, 1, width, storage);
    const auto* name = storage == WeightStorage::f32 ? "embedding" : (storage == WeightStorage::f16 ? "embedding_f16" : "embedding_q4");
    run(b, name, std::array{weights, ids, x}, EmbeddingParams{u32(rows * width), u32(width)}, {groups(rows * width), 1, 1});
}
void linear(Batch& b, const Buffer& x, const Buffer& weights, const Buffer* bias, const Buffer& y,
            std::size_t rows, std::size_t in, std::size_t out, std::size_t x_offset, WeightStorage storage) {
    const auto count = elements(rows, in);
    if (x_offset > x.size() || count > x.size() - x_offset) throw std::invalid_argument("Metal linear input offset");
    fits(x, x_offset + count); weight_fits(weights, out, in, storage); fits(y, elements(rows, out));
    if (bias) fits(*bias, out);
    const auto params = LinearParams{u32(rows), u32(in), u32(out), bias ? 1U : 0U, u32(x_offset)};
    // The unused bias slot still binds a valid buffer, avoiding unbound resources.
    const auto buffers = std::array{x, weights, bias ? *bias : weights, y};
    const auto* vec = storage == WeightStorage::f32 ? "matvec" : (storage == WeightStorage::f16 ? "matvec_f16" : "matvec_q4");
    const auto* matrix = storage == WeightStorage::f32 ? "matmul" : (storage == WeightStorage::f16 ? "matmul_f16" : "matmul_q4");
    if (rows == 1 && storage == WeightStorage::q4_0 && in % 32 == 0)
        run(b, "matvec_block_q4", buffers, params, {groups(out, q4_rows_per_simd * q4_simd_groups), 1, 1}, {32 * q4_simd_groups, 1, 1});
    else if (rows == 1) run(b, vec, buffers, params, {groups(out, 4), 1, 1}, {128, 1, 1});
    else run(b, matrix, buffers, params, {groups(out, 16), groups(rows, 16), 1}, {16, 16, 1});
}
void rms_norm(Batch& b, const Buffer& x, const Buffer& scale, const Buffer& y, std::size_t rows, std::size_t width, float epsilon) {
    if (!std::isfinite(epsilon) || epsilon <= 0) throw std::invalid_argument("Metal RMSNorm epsilon");
    fits(x, elements(rows, width)); fits(y, rows * width); fits(scale, width);
    run(b, "rmsnorm", std::array{x, scale, y}, NormParams{u32(rows), u32(width), epsilon}, {rows, 1, 1});
}
void softmax(Batch& b, const Buffer& x, std::size_t rows, std::size_t width) {
    fits(x, elements(rows, width));
    run(b, "softmax_rows", std::array{x}, RowsParams{u32(rows), u32(width)}, {rows, 1, 1});
}
void rope(Batch& b, const Buffer& x, const Buffer& cos_sin, std::size_t rows, std::size_t heads, std::size_t dim) {
    if (!dim || dim % 2) throw std::invalid_argument("Metal RoPE dimensions");
    fits(x, elements(elements(rows, heads), dim));
    fits(cos_sin, elements(rows, dim));
    run(b, "rope", std::array{x, cos_sin}, RopeParams{u32(rows), u32(heads), u32(dim)}, {groups(rows * heads * (dim / 2)), 1, 1});
}
void append(Batch& b, const Buffer& k, const Buffer& v, const Buffer& keys, const Buffer& values, std::size_t count, std::size_t offset) {
    if (offset > keys.size() || count > keys.size() - offset) throw std::invalid_argument("Metal cache offset");
    fits(k, count); fits(v, count); fits(keys, offset + count); fits(values, offset + count);
    run(b, "kv_append", std::array{k, v, keys, values}, CacheParams{u32(count), u32(offset)}, {groups(count), 1, 1});
}
void attention_scores(Batch& b, const Buffer& q, const Buffer& k, const Buffer& scores, std::size_t rows,
                      std::size_t heads, std::size_t kv_heads, std::size_t dim, std::size_t offset) {
    const auto p = attention_params(rows, heads, kv_heads, dim, offset);
    fits(q, elements(elements(rows, heads), dim)); fits(k, elements(elements(p.total, kv_heads), dim));
    fits(scores, elements(elements(rows, heads), p.total));
    run(b, "attention_scores", std::array{q, k, scores}, p, {groups(rows * heads * p.total, 4), 1, 1}, {128, 1, 1});
}
void attention_values(Batch& b, const Buffer& scores, const Buffer& v, const Buffer& y, std::size_t rows,
                      std::size_t heads, std::size_t kv_heads, std::size_t dim, std::size_t offset) {
    const auto p = attention_params(rows, heads, kv_heads, dim, offset);
    fits(y, elements(elements(rows, heads), dim)); fits(v, elements(elements(p.total, kv_heads), dim));
    fits(scores, elements(elements(rows, heads), p.total));
    run(b, "attention_values", std::array{scores, v, y}, p, {groups(rows * heads * dim, 4), 1, 1}, {128, 1, 1});
}
void attention(Batch& b, const Buffer& q, const Buffer& k, const Buffer& v, const Buffer& scores, const Buffer& y,
               std::size_t rows, std::size_t heads, std::size_t kv_heads, std::size_t dim, std::size_t offset) {
    attention_scores(b, q, k, scores, rows, heads, kv_heads, dim, offset);
    softmax(b, scores, elements(rows, heads), offset + rows);
    attention_values(b, scores, v, y, rows, heads, kv_heads, dim, offset);
}
void swiglu(Batch& b, const Buffer& gate, const Buffer& up, std::size_t count) {
    fits(gate, count); fits(up, count);
    run(b, "swiglu", std::array{gate, up}, ElementParams{u32(count)}, {groups(count), 1, 1});
}
void add(Batch& b, const Buffer& x, const Buffer& residual, std::size_t count) {
    fits(x, count); fits(residual, count);
    run(b, "residual_add", std::array{x, residual}, ElementParams{u32(count)}, {groups(count), 1, 1});
}
}
