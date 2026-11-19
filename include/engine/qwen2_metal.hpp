#pragma once
#include "engine/qwen2.hpp"
#include <memory>
namespace engine {
class Qwen2Metal {
public:
    explicit Qwen2Metal(const std::filesystem::path& directory);
    ~Qwen2Metal();
    const Qwen2Config& config() const;
    const char* precision() const;
    std::size_t peak_gpu_bytes() const;
    KVCache make_cache() const;
    std::vector<float> logits(std::span<const int> ids, bool all = false) const;
    std::vector<float> logits_cached(std::span<const int> ids, KVCache& cache, bool all = false) const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
