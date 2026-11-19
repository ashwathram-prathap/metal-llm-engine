#pragma once
#include "engine/kv_cache.hpp"
#include "engine/safetensors.hpp"
#include <filesystem>
#include <span>

namespace engine {
struct Qwen2Config {
    std::size_t width, layers, heads, kv_heads, head_dim, inner, positions, vocab;
    float epsilon, theta;
    bool tied;
};
Qwen2Config read_qwen2_config(const std::filesystem::path& path);
void validate_qwen2_weights(const Qwen2Config& config, const SafeTensors& weights);
class Qwen2 {
public:
    explicit Qwen2(const std::filesystem::path& directory);
    const Qwen2Config& config() const { return config_; }
    const char* precision() const { return storage_name(weights_.at("model.embed_tokens.weight").values.storage()); }
    KVCache make_cache() const { return KVCache(this, config_.layers, config_.kv_heads * config_.head_dim); }
    std::vector<float> logits(std::span<const int> ids, bool all_positions = false) const;
    std::vector<float> logits_cached(std::span<const int> ids, KVCache& cache, bool all_positions = false) const;
private:
    Qwen2Config config_;
    SafeTensors weights_;
};
}
