#include "engine/sampling.hpp"
#include "engine/gpt2.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
namespace engine {
void validate_sampling(const SamplingConfig& c) {
    if (!std::isfinite(c.temperature) || c.temperature < 0 || !std::isfinite(c.top_p) || c.top_p <= 0 || c.top_p > 1)
        throw std::invalid_argument("sampling requires finite temperature >= 0 and 0 < top-p <= 1");
}
std::vector<double> sampling_probabilities(std::span<const float> logits, const SamplingConfig& c) {
    validate_sampling(c);
    const int best = greedy(logits); // Also rejects empty/nonfinite inputs.
    std::vector<double> probabilities(logits.size());
    if (c.temperature == 0) { probabilities[static_cast<std::size_t>(best)] = 1; return probabilities; }
    std::vector<std::size_t> order(logits.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](auto a, auto b) { return logits[a] == logits[b] ? a < b : logits[a] > logits[b]; });
    if (c.top_k && c.top_k < order.size()) order.resize(c.top_k);
    double total = 0;
    for (const auto id : order) {
        probabilities[id] = std::exp((static_cast<double>(logits[id]) - logits[static_cast<std::size_t>(best)]) / c.temperature);
        total += probabilities[id];
    }
    // Keep the smallest descending prefix reaching p, including the crossing token.
    double cumulative = 0, kept = 0;
    for (const auto id : order) {
        if (cumulative < c.top_p) { cumulative += probabilities[id] / total; kept += probabilities[id]; }
        else probabilities[id] = 0;
    }
    for (auto& p : probabilities) p /= kept;
    return probabilities;
}
int Sampler::sample(std::span<const float> logits) {
    if (config_.temperature == 0) return greedy(logits);
    const auto probabilities = sampling_probabilities(logits, config_);
    // Specify the draw mapping instead of relying on library-specific distributions.
    const double draw = static_cast<double>(random_() >> 11U) * 0x1.0p-53;
    double cumulative = 0;
    int last = 0;
    for (std::size_t i = 0; i < probabilities.size(); ++i) {
        if (probabilities[i] > 0) last = static_cast<int>(i);
        cumulative += probabilities[i];
        if (draw < cumulative) return static_cast<int>(i);
    }
    return last; // Covers only roundoff at the cumulative sum's upper endpoint.
}
}
