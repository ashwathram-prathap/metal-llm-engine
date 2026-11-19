#pragma once
#include "engine/safetensors.hpp"
#include "engine/kv_cache.hpp"
#include <filesystem>
#include <span>
#include <string>
#include <vector>

namespace engine {
struct GPT2Config {
    std::size_t width, layers, heads, positions, vocab, inner;
    float epsilon;
};
class GPT2 {
public:
    explicit GPT2(const std::filesystem::path& directory);
    const GPT2Config& config() const { return config_; }
    // Row-major [tokens, vocab] when all_positions is true; otherwise last row.
    std::vector<float> logits(std::span<const int> ids, bool all_positions = false) const;
    KVCache make_cache() const { return KVCache(this, config_.layers, config_.width); }
    std::vector<float> logits_cached(std::span<const int> new_ids, KVCache& cache, bool all_positions = false) const;
private:
    GPT2Config config_;
    SafeTensors weights_;
    std::string prefix_;
    const TensorView& tensor(const std::string& name) const;
    void require_shape(const std::string& name, std::vector<std::size_t> shape) const;
};
int greedy(std::span<const float> logits);
}
