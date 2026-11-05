#include "engine/math.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace engine::math {
namespace {
std::size_t product(std::size_t a, std::size_t b) {
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) throw std::invalid_argument("matrix size overflow");
    return a * b;
}
}
std::vector<float> linear(std::span<const float> x, std::size_t rows, std::size_t in,
        FloatView weights, std::size_t out, FloatView bias) {
    if (!in || !out || x.size() != product(rows, in) || weights.size() != product(in, out)
        || bias.size() != out) throw std::invalid_argument("linear shape mismatch");
    std::vector<float> y(product(rows, out));
    // Wide reductions keep a serial correctness baseline stable under
    // cancellation. Stored weights, operation outputs, and activations are F32.
    std::vector<double> sums(out);
    for (std::size_t r = 0; r < rows; ++r) {
        float* dst = y.data() + r * out;
        std::fill(sums.begin(), sums.end(), 0.0);
        // GPT-2's Conv1D weights are [input, output]. Stream contiguous rows.
        for (std::size_t k = 0; k < in; ++k) {
            const double a = x[r * in + k];
            for (std::size_t j = 0; j < out; ++j) sums[j] += a * weights[k * out + j];
        }
        // Add bias after the dot product, as in xW + b; accumulating it through
        // every product loses low-order bits, especially after cancellation.
        for (std::size_t j = 0; j < out; ++j) dst[j] = static_cast<float>(sums[j]) + bias[j];
    }
    return y;
}
std::vector<float> layer_norm(std::span<const float> x, std::size_t width,
        FloatView scale, FloatView bias, float epsilon) {
    if (!width || x.size() % width || scale.size() != width || bias.size() != width || !std::isfinite(epsilon) || !(epsilon > 0))
        throw std::invalid_argument("layer norm shape/epsilon mismatch");
    std::vector<float> y(x.size());
    for (std::size_t r = 0; r < x.size(); r += width) {
        double mean = 0;
        for (std::size_t j = 0; j < width; ++j) mean += x[r + j];
        mean /= static_cast<double>(width);
        double variance = 0;
        for (std::size_t j = 0; j < width; ++j) { const double d = x[r + j] - mean; variance += d * d; }
        const float inverse = static_cast<float>(1.0 / std::sqrt(variance / static_cast<double>(width) + epsilon));
        const float center = static_cast<float>(mean);
        for (std::size_t j = 0; j < width; ++j) y[r + j] = (x[r + j] - center) * inverse * scale[j] + bias[j];
    }
    return y;
}
void softmax(std::span<float> x) {
    if (x.empty()) throw std::invalid_argument("softmax requires a nonempty row");
    const float maximum = *std::max_element(x.begin(), x.end());
    double total = 0;
    for (float& value : x) { value = std::exp(value - maximum); total += value; }
    for (float& value : x) value = static_cast<float>(value / total);
}
void gelu(std::span<float> x) {
    for (float& v : x) v = 0.5F * v * (1.0F + std::tanh(0.7978845608028654F * (v + 0.044715F * v * v * v)));
}
std::vector<float> causal_attention(std::span<const float> qkv, std::size_t tokens,
        std::size_t width, std::size_t heads) {
    if (!heads || !width || width % heads || qkv.size() != product(tokens, product(width, 3)))
        throw std::invalid_argument("attention shape mismatch");
    const auto head_dim = width / heads;
    const float scale = 1.0F / std::sqrt(static_cast<float>(head_dim));
    std::vector<float> output(product(tokens, width), 0), scores(tokens);
    for (std::size_t t = 0; t < tokens; ++t) {
        for (std::size_t h = 0; h < heads; ++h) {
            for (std::size_t s = 0; s <= t; ++s) {
                double dot = 0;
                for (std::size_t d = 0; d < head_dim; ++d)
                    dot += static_cast<double>(qkv[t * 3 * width + h * head_dim + d]) * qkv[s * 3 * width + width + h * head_dim + d];
                scores[s] = static_cast<float>(dot) * scale;
            }
            softmax(std::span(scores).first(t + 1));
            for (std::size_t d = 0; d < head_dim; ++d) {
                double sum = 0;
                for (std::size_t s = 0; s <= t; ++s)
                    sum += static_cast<double>(scores[s]) * qkv[s * 3 * width + 2 * width + h * head_dim + d];
                output[t * width + h * head_dim + d] = static_cast<float>(sum);
            }
        }
    }
    return output;
}
void add_in_place(std::span<float> x, std::span<const float> residual) {
    if (x.size() != residual.size()) throw std::invalid_argument("residual shape mismatch");
    for (std::size_t i = 0; i < x.size(); ++i) x[i] += residual[i];
}
}
