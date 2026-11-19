#pragma once
#include "engine/gpt2.hpp"
#include "engine/qwen2.hpp"
#include <memory>
namespace engine {
// A small CLI facade, not a tensor graph or a backend abstraction.
class CpuModel {
public:
    explicit CpuModel(const std::filesystem::path& directory);
    std::size_t vocab() const;
    std::size_t positions() const;
    bool is_qwen() const { return qwen_ != nullptr; }
    KVCache make_cache() const;
    std::vector<float> logits(std::span<const int> ids, bool all = false) const;
    std::vector<float> logits_cached(std::span<const int> ids, KVCache& cache, bool all = false) const;
private:
    std::unique_ptr<GPT2> gpt2_;
    std::unique_ptr<Qwen2> qwen_;
};
}
