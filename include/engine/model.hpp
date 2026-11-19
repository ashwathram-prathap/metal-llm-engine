#pragma once
#include "engine/gpt2.hpp"
#include "engine/qwen2.hpp"
#if ENGINE_METAL
#include "engine/qwen2_metal.hpp"
#endif
#include <memory>
#include <string>
namespace engine {
// A small CLI facade over explicit architectures/backends, not a tensor graph.
class Model {
public:
    explicit Model(const std::filesystem::path& directory, const std::string& backend = "cpu");
    std::size_t vocab() const;
    std::size_t positions() const;
    const char* precision() const;
    std::size_t peak_gpu_bytes() const;
    bool is_qwen() const { return qwen_model_; }
    const std::string& backend() const { return backend_; }
    KVCache make_cache() const;
    std::vector<float> logits(std::span<const int> ids, bool all = false) const;
    std::vector<float> logits_cached(std::span<const int> ids, KVCache& cache, bool all = false) const;
private:
    std::string backend_;
    bool qwen_model_ = false;
    std::unique_ptr<GPT2> gpt2_;
    std::unique_ptr<Qwen2> qwen_;
#if ENGINE_METAL
    std::unique_ptr<Qwen2Metal> metal_;
#endif
};
}
