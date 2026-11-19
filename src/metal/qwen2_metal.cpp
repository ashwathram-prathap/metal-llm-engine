#include "engine/qwen2_metal.hpp"
#include "engine/metal/ops.hpp"
#include "engine/math.hpp"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <unordered_map>

namespace engine {
namespace {
using metal::Buffer;
struct MetalCache final : DeviceCache {
    struct Layer { Buffer keys, values; };
    std::vector<Layer> layers;
    std::size_t capacity = 0;
    Buffer ids, x, norm, q, k, v, attn, projected, gate, up, scores, logits, rope_cos_sin;
    void reserve(metal::Batch& batch, const metal::Runtime& runtime, const Qwen2Config& c, std::size_t length, std::size_t total) {
        if (total <= capacity) return;
        const auto next = std::min(c.positions, std::max(total, std::max(std::size_t{128}, capacity * 2)));
        const auto width = c.kv_heads * c.head_dim;
        std::vector<Layer> replacement(c.layers);
        for (std::size_t l = 0; l < c.layers; ++l) {
            replacement[l] = {runtime.buffer(metal::product(next, width), false), runtime.buffer(metal::product(next, width), false)};
            if (length) {
                batch.copy(layers[l].keys, replacement[l].keys, length * width);
                batch.copy(layers[l].values, replacement[l].values, length * width);
            }
        }
        layers = std::move(replacement);
        capacity = next;
    }
    void scratch(const metal::Runtime& r, const Qwen2Config& c, std::size_t n, std::size_t total, bool all) {
        auto ensure = [&r](Buffer& buffer, std::size_t count) { if (buffer.size() < count) buffer = r.buffer(count); };
        ensure(ids, n);
        ensure(rope_cos_sin, metal::product(n, c.head_dim));
        for (auto* b : {&x, &norm, &q, &attn, &projected}) ensure(*b, metal::product(n, c.width));
        for (auto* b : {&k, &v}) ensure(*b, metal::product(n, c.kv_heads * c.head_dim));
        for (auto* b : {&gate, &up}) ensure(*b, metal::product(n, c.inner));
        ensure(scores, metal::product(metal::product(n, c.heads), total));
        ensure(logits, metal::product(all ? n : 1, c.vocab));
    }
};
}
struct Qwen2Metal::Impl {
    Qwen2Config config;
    metal::Runtime runtime;
    std::unordered_map<std::string, Buffer> weights;
    std::unordered_map<std::string, WeightStorage> storage;
    mutable std::size_t peak_allocated = 0;
    explicit Impl(const std::filesystem::path& dir) : config(read_qwen2_config(dir / "config.json")) {
        // The parser validates the unchanged checkpoint, then expands BF16 directly
        // into shared Metal storage. No CPU model or second F32 weight copy exists.
        SafeTensors tensors(dir / "model.safetensors", [this](const std::string& name, std::size_t count) {
            auto buffer = std::make_shared<Buffer>(runtime.buffer(count));
            weights.emplace(name, *buffer);
            return TensorAllocation{buffer, buffer->host()};
        }, [this](const std::string& name, WeightStorage format, std::size_t bytes) {
            auto buffer = std::make_shared<Buffer>(runtime.buffer((bytes + 3) / 4));
            weights.emplace(name, *buffer); storage.emplace(name, format);
            return PackedAllocation{buffer, std::as_writable_bytes(buffer->host()).first(bytes)};
        });
        validate_qwen2_weights(config, tensors);
        for (const auto& [name, tensor] : tensors.tensors())
            if (tensor.shape.size() != 2 && tensor.values.storage() != WeightStorage::f32)
                throw std::invalid_argument("Metal normalization and bias weights must be F32: " + name);
        peak_allocated = runtime.peak_allocated_bytes();
    }
    const Buffer& weight(const std::string& name) const { return weights.at(name + ".weight"); }
    WeightStorage format(const std::string& name) const {
        const auto found = storage.find(name + ".weight");
        return found == storage.end() ? WeightStorage::f32 : found->second;
    }
};
Qwen2Metal::Qwen2Metal(const std::filesystem::path& dir) : impl_(std::make_unique<Impl>(dir)) {}
Qwen2Metal::~Qwen2Metal() = default;
const Qwen2Config& Qwen2Metal::config() const { return impl_->config; }
const char* Qwen2Metal::precision() const { return storage_name(impl_->format("model.embed_tokens")); }
std::size_t Qwen2Metal::peak_gpu_bytes() const { return impl_->peak_allocated; }
KVCache Qwen2Metal::make_cache() const {
    KVCache cache(this, config().layers, config().kv_heads * config().head_dim);
    cache.device_ = std::make_unique<MetalCache>();
    return cache;
}
std::vector<float> Qwen2Metal::logits(std::span<const int> ids, bool all) const {
    auto cache = make_cache();
    return logits_cached(ids, cache, all);
}
std::vector<float> Qwen2Metal::logits_cached(std::span<const int> ids, KVCache& cache, bool all) const {
    const auto& c = config();
    cache.validate(this, ids.size(), c.positions);
    for (const int id : ids) if (id < 0 || static_cast<std::size_t>(id) >= c.vocab) throw std::out_of_range("invalid input token ID");
    auto& s = static_cast<MetalCache&>(*cache.device_);
    const auto n = ids.size(), offset = cache.size();
    const auto& r = impl_->runtime;
    bool capturing = false;
    try {
        if (const auto* path = std::getenv("LLM_METAL_CAPTURE"); path && offset == 0) {
            r.start_capture(path); capturing = true;
        }
        const auto* profile = std::getenv("LLM_METAL_PROFILE");
        // Only one-token decode calls are instrumented, never the prompt.
        // The profiler driver sets this variable only around the requested call.
        metal::Batch batch(r, profile && offset > 0 && n == 1 ? profile : "");
        s.reserve(batch, r, c, offset, offset + n);
        s.scratch(r, c, n, offset + n, all);
        impl_->peak_allocated = std::max(impl_->peak_allocated, r.peak_allocated_bytes());
        std::memcpy(s.ids.host().data(), ids.data(), ids.size_bytes());
        // Fill shared storage once before submission. Every layer's Q/K uses the
        // same absolute-position table; it stays unchanged until batch.finish().
        math::rope_table(s.rope_cos_sin.host().first(n * c.head_dim), c.head_dim, offset, c.theta);
        metal::embedding(batch, impl_->weight("model.embed_tokens"), s.ids, s.x, n, c.width, impl_->format("model.embed_tokens"));
        auto norm = [&](const Buffer& input, const std::string& name) {
            metal::rms_norm(batch, input, impl_->weight(name), s.norm, n, c.width, c.epsilon);
        };
        auto project = [&](const Buffer& input, const std::string& name, const Buffer& output, std::size_t in, std::size_t out, bool bias = false) {
            metal::linear(batch, input, impl_->weight(name), bias ? &impl_->weights.at(name + ".bias") : nullptr, output, n, in, out, 0, impl_->format(name));
        };
        for (std::size_t l = 0; l < c.layers; ++l) {
            const auto p = "model.layers." + std::to_string(l) + ".";
            norm(s.x, p + "input_layernorm");
            project(s.norm, p + "self_attn.q_proj", s.q, c.width, c.width, true);
            project(s.norm, p + "self_attn.k_proj", s.k, c.width, c.kv_heads * c.head_dim, true);
            project(s.norm, p + "self_attn.v_proj", s.v, c.width, c.kv_heads * c.head_dim, true);
            metal::rope(batch, s.q, s.rope_cos_sin, n, c.heads, c.head_dim);
            metal::rope(batch, s.k, s.rope_cos_sin, n, c.kv_heads, c.head_dim);
            metal::append(batch, s.k, s.v, s.layers[l].keys, s.layers[l].values, n * c.kv_heads * c.head_dim, offset * c.kv_heads * c.head_dim);
            metal::attention(batch, s.q, s.layers[l].keys, s.layers[l].values, s.scores, s.attn, n, c.heads, c.kv_heads, c.head_dim, offset);
            project(s.attn, p + "self_attn.o_proj", s.projected, c.width, c.width);
            metal::add(batch, s.x, s.projected, n * c.width);
            norm(s.x, p + "post_attention_layernorm");
            project(s.norm, p + "mlp.gate_proj", s.gate, c.width, c.inner);
            project(s.norm, p + "mlp.up_proj", s.up, c.width, c.inner);
            metal::swiglu(batch, s.gate, s.up, n * c.inner);
            project(s.gate, p + "mlp.down_proj", s.projected, c.inner, c.width);
            metal::add(batch, s.x, s.projected, n * c.width);
        }
        norm(s.x, "model.norm");
        metal::linear(batch, s.norm, impl_->weight(c.tied ? "model.embed_tokens" : "lm_head"), nullptr,
                      s.logits, all ? n : 1, c.width, c.vocab, all ? 0 : (n - 1) * c.width,
                      impl_->format(c.tied ? "model.embed_tokens" : "lm_head"));
        batch.finish();
        if (capturing) { r.stop_capture(); capturing = false; }
        const auto result = s.logits.host().first((all ? n : 1) * c.vocab);
        std::vector<float> values(result.begin(), result.end()); // Only final logits cross into the CPU sampler/API.
        cache.length_ += n;
        return values;
    } catch (...) {
        if (capturing) r.stop_capture();
        cache.clear();
        // An abandoned batch may have encoded a cache-growth blit without executing
        // it. Discard all device state, so a later call cannot reuse that allocation.
        cache.device_ = std::make_unique<MetalCache>();
        throw;
    }
}
}
