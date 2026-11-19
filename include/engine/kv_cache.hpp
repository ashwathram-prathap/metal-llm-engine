#pragma once
#include <cstddef>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

namespace engine {
class GPT2;
class Qwen2;
class Qwen2Metal;
struct DeviceCache {
    virtual ~DeviceCache() = default;
};
// A request owns its cache. The model remains immutable and may serve other requests.
// Keys are already position-encoded. Values use only the KV heads, never repeated Q heads.
class KVCache {
public:
    KVCache(KVCache&&) = default;
    KVCache& operator=(KVCache&&) = default;
    KVCache(const KVCache&) = delete;
    KVCache& operator=(const KVCache&) = delete;
    std::size_t size() const { return length_; }
    std::size_t bytes() const { return 2 * layers_.size() * length_ * width_ * sizeof(float); }
    void clear() { length_ = 0; for (auto& layer : layers_) { layer.keys.clear(); layer.values.clear(); } }
private:
    friend class GPT2;
    friend class Qwen2;
    friend class Qwen2Metal;
    struct Layer { std::vector<float> keys, values; };
    const void* owner_;
    std::size_t length_ = 0, width_;
    std::vector<Layer> layers_;
    std::unique_ptr<DeviceCache> device_;
    KVCache(const void* owner, std::size_t layers, std::size_t width)
        : owner_(owner), width_(width), layers_(layers) {}
    void validate(const void* owner, std::size_t added, std::size_t limit) const {
        if (owner_ != owner) throw std::invalid_argument("KV cache belongs to a different model");
        if (!added || length_ > limit || added > limit - length_)
            throw std::invalid_argument("input plus KV cache exceeds context capacity or is empty");
    }
    Layer& append(std::size_t layer, std::span<const float> keys, std::span<const float> values) {
        auto& dst = layers_.at(layer);
        if (keys.size() != values.size() || keys.size() % width_ || dst.keys.size() != length_ * width_)
            throw std::logic_error("inconsistent KV cache layer");
        dst.keys.insert(dst.keys.end(), keys.begin(), keys.end());
        dst.values.insert(dst.values.end(), values.begin(), values.end());
        return dst;
    }
};
}
