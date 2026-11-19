#include "engine/math.hpp"
#include <cmath>
#include <limits>
#include <stdexcept>

namespace engine::math {
namespace {
std::size_t product(std::size_t a, std::size_t b) {
    if (a && b > std::numeric_limits<std::size_t>::max() / a) throw std::invalid_argument("matrix size overflow");
    return a * b;
}
struct RopeRotation { float cosine, sine; };
RopeRotation rope_rotation(std::size_t position, std::size_t d, std::size_t head_dim, float theta) {
    // Keep the original CPU F32 operation order, including pow and angle rounding.
    // Metal consumes these host values instead of evaluating its own transcendentals.
    const float frequency = 1.0F / std::pow(theta, static_cast<float>(2 * d) / static_cast<float>(head_dim));
    const float angle = static_cast<float>(position) * frequency;
    return {std::cos(angle), std::sin(angle)};
}
void check_rope_positions(std::size_t offset, std::size_t rows) {
    if (rows && offset > std::numeric_limits<std::size_t>::max() - (rows - 1))
        throw std::invalid_argument("RoPE position overflow");
}
}
std::vector<float> linear_transposed(std::span<const float> x, std::size_t rows,
        std::size_t in, FloatView weights, std::size_t out, FloatView bias) {
    if (!in || !out || x.size() != product(rows, in) || weights.size() != product(out, in)
        || (!bias.empty() && bias.size() != out)) throw std::invalid_argument("transposed linear shape mismatch");
    std::vector<float> result(product(rows, out));
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t o = 0; o < out; ++o) {
            double sum = 0;
            for (std::size_t i = 0; i < in; ++i) sum += static_cast<double>(x[r * in + i]) * weights[o * in + i];
            result[r * out + o] = static_cast<float>(sum);
            if (!bias.empty()) result[r * out + o] += bias[o];
        }
    }
    return result;
}
std::vector<float> rms_norm(std::span<const float> x, std::size_t width, FloatView scale, float epsilon) {
    if (!width || x.size() % width || scale.size() != width || !std::isfinite(epsilon) || epsilon <= 0)
        throw std::invalid_argument("RMSNorm shape/epsilon mismatch");
    std::vector<float> result(x.size());
    for (std::size_t r = 0; r < x.size(); r += width) {
        double sum = 0;
        for (std::size_t d = 0; d < width; ++d) sum += static_cast<double>(x[r + d]) * x[r + d];
        const float inverse = static_cast<float>(1 / std::sqrt(sum / static_cast<double>(width) + epsilon));
        for (std::size_t d = 0; d < width; ++d) result[r + d] = scale[d] * (x[r + d] * inverse);
    }
    return result;
}
void rope_table(std::span<float> table, std::size_t head_dim, std::size_t offset, float theta) {
    if (!head_dim || head_dim % 2 || table.size() % head_dim || !std::isfinite(theta) || theta <= 0)
        throw std::invalid_argument("RoPE table shape/theta mismatch");
    const auto rows = table.size() / head_dim, half = head_dim / 2;
    check_rope_positions(offset, rows);
    for (std::size_t t = 0; t < rows; ++t) for (std::size_t d = 0; d < half; ++d) {
        const auto [cosine, sine] = rope_rotation(offset + t, d, head_dim, theta);
        table[t * head_dim + d] = cosine;
        table[t * head_dim + half + d] = sine;
    }
}
void rope(std::span<float> x, std::size_t heads, std::size_t head_dim, std::size_t offset, float theta) {
    if (!heads || !head_dim || head_dim % 2 || x.size() % product(heads, head_dim)
        || !std::isfinite(theta) || theta <= 0) throw std::invalid_argument("RoPE shape/theta mismatch");
    const auto rows = x.size() / (heads * head_dim);
    const auto half = head_dim / 2;
    check_rope_positions(offset, rows);
    for (std::size_t t = 0; t < rows; ++t) {
        for (std::size_t d = 0; d < half; ++d) {
            // Qwen rotates matching channels in the two halves, not adjacent pairs.
            const auto [cosine, sine] = rope_rotation(offset + t, d, head_dim, theta);
            for (std::size_t h = 0; h < heads; ++h) {
                const auto i = (t * heads + h) * head_dim + d;
                const float a = x[i], b = x[i + half];
                x[i] = a * cosine - b * sine;
                x[i + half] = b * cosine + a * sine;
            }
        }
    }
}
void swiglu(std::span<float> gate, std::span<const float> up) {
    if (gate.size() != up.size()) throw std::invalid_argument("SwiGLU shape mismatch");
    for (std::size_t i = 0; i < gate.size(); ++i) gate[i] = (gate[i] / (1.0F + std::exp(-gate[i]))) * up[i];
}
std::vector<float> grouped_attention(std::span<const float> queries, std::span<const float> keys,
        std::span<const float> values, std::size_t heads, std::size_t kv_heads,
        std::size_t head_dim, std::size_t offset) {
    if (!heads || !kv_heads || heads % kv_heads || !head_dim)
        throw std::invalid_argument("invalid GQA head dimensions");
    const auto width = product(heads, head_dim), kv_width = product(kv_heads, head_dim);
    if (queries.size() % width || keys.size() % kv_width || values.size() != keys.size())
        throw std::invalid_argument("GQA shape mismatch");
    const auto rows = queries.size() / width, total = keys.size() / kv_width;
    if (offset > total || rows != total - offset) throw std::invalid_argument("GQA position mismatch");
    const float scale = 1.0F / std::sqrt(static_cast<float>(head_dim));
    std::vector<float> result(queries.size()), scores(total);
    for (std::size_t t = 0; t < rows; ++t) {
        const auto visible = offset + t + 1;
        for (std::size_t h = 0; h < heads; ++h) {
            const auto kv_head = h / (heads / kv_heads);
            for (std::size_t s = 0; s < visible; ++s) {
                double dot = 0;
                for (std::size_t d = 0; d < head_dim; ++d)
                    dot += static_cast<double>(queries[t * width + h * head_dim + d]) * keys[s * kv_width + kv_head * head_dim + d];
                scores[s] = static_cast<float>(dot) * scale;
            }
            softmax(std::span(scores).first(visible));
            for (std::size_t d = 0; d < head_dim; ++d) {
                double sum = 0;
                for (std::size_t s = 0; s < visible; ++s)
                    sum += static_cast<double>(scores[s]) * values[s * kv_width + kv_head * head_dim + d];
                result[t * width + h * head_dim + d] = static_cast<float>(sum);
            }
        }
    }
    return result;
}
}
