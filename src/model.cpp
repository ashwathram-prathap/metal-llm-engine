#include "engine/model.hpp"
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>
namespace engine {
Model::Model(const std::filesystem::path& dir, const std::string& backend) : backend_(backend) {
    if (backend != "cpu" && backend != "metal") throw std::invalid_argument("--backend requires cpu or metal");
    std::ifstream input(dir / "config.json");
    if (!input) throw std::runtime_error("cannot open config.json");
    const auto type = nlohmann::json::parse(input).at("model_type").get<std::string>();
    qwen_model_ = type == "qwen2";
    if (backend == "metal") {
        if (!qwen_model_) throw std::invalid_argument("Metal backend currently supports Qwen2 only; use --backend cpu for GPT-2");
#if ENGINE_METAL
        metal_ = std::make_unique<Qwen2Metal>(dir);
#else
        throw std::runtime_error("Metal backend was disabled in this build; configure with -DENGINE_METAL=ON");
#endif
    } else if (type == "gpt2") gpt2_ = std::make_unique<GPT2>(dir);
    else if (qwen_model_) qwen_ = std::make_unique<Qwen2>(dir);
    else throw std::invalid_argument("unsupported model type: " + type);
}
std::size_t Model::vocab() const {
#if ENGINE_METAL
    if (metal_) return metal_->config().vocab;
#endif
    return qwen_ ? qwen_->config().vocab : gpt2_->config().vocab;
}
const char* Model::precision() const {
#if ENGINE_METAL
    if (metal_) return metal_->precision();
#endif
    return qwen_ ? qwen_->precision() : "F32";
}
std::size_t Model::peak_gpu_bytes() const {
#if ENGINE_METAL
    if (metal_) return metal_->peak_gpu_bytes();
#endif
    return 0;
}
std::size_t Model::positions() const {
#if ENGINE_METAL
    if (metal_) return metal_->config().positions;
#endif
    return qwen_ ? qwen_->config().positions : gpt2_->config().positions;
}
KVCache Model::make_cache() const {
#if ENGINE_METAL
    if (metal_) return metal_->make_cache();
#endif
    return qwen_ ? qwen_->make_cache() : gpt2_->make_cache();
}
std::vector<float> Model::logits(std::span<const int> ids, bool all) const {
#if ENGINE_METAL
    if (metal_) return metal_->logits(ids, all);
#endif
    return qwen_ ? qwen_->logits(ids, all) : gpt2_->logits(ids, all);
}
std::vector<float> Model::logits_cached(std::span<const int> ids, KVCache& cache, bool all) const {
#if ENGINE_METAL
    if (metal_) return metal_->logits_cached(ids, cache, all);
#endif
    return qwen_ ? qwen_->logits_cached(ids, cache, all) : gpt2_->logits_cached(ids, cache, all);
}
}
