#pragma once
#include <cstdint>
#include <random>
#include <span>
#include <vector>
namespace engine {
struct SamplingConfig { double temperature = 0; std::size_t top_k = 0; double top_p = 1; };
void validate_sampling(const SamplingConfig& config);
std::vector<double> sampling_probabilities(std::span<const float> logits, const SamplingConfig& config);
class Sampler {
public:
    Sampler(SamplingConfig config, std::uint64_t seed) : config_(config), random_(seed) { validate_sampling(config); }
    int sample(std::span<const float> logits);
private:
    SamplingConfig config_;
    std::mt19937_64 random_;
};
}
