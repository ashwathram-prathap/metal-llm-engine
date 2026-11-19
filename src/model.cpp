#include "engine/model.hpp"
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>
namespace engine {
CpuModel::CpuModel(const std::filesystem::path& dir) {
    std::ifstream input(dir / "config.json");
    if (!input) throw std::runtime_error("cannot open config.json");
    const auto type = nlohmann::json::parse(input).at("model_type").get<std::string>();
    if (type == "gpt2") gpt2_ = std::make_unique<GPT2>(dir);
    else if (type == "qwen2") qwen_ = std::make_unique<Qwen2>(dir);
    else throw std::invalid_argument("unsupported model type: " + type);
}
std::size_t CpuModel::vocab() const { return qwen_ ? qwen_->config().vocab : gpt2_->config().vocab; }
std::size_t CpuModel::positions() const { return qwen_ ? qwen_->config().positions : gpt2_->config().positions; }
KVCache CpuModel::make_cache() const { return qwen_ ? qwen_->make_cache() : gpt2_->make_cache(); }
std::vector<float> CpuModel::logits(std::span<const int> ids, bool all) const {
    return qwen_ ? qwen_->logits(ids, all) : gpt2_->logits(ids, all);
}
std::vector<float> CpuModel::logits_cached(std::span<const int> ids, KVCache& cache, bool all) const {
    return qwen_ ? qwen_->logits_cached(ids, cache, all) : gpt2_->logits_cached(ids, cache, all);
}
}
