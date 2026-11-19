#include "engine/qwen2.hpp"
#include "engine/math.hpp"
#include <stdexcept>

namespace engine {
Qwen2::Qwen2(const std::filesystem::path& dir)
    : config_(read_qwen2_config(dir / "config.json")), weights_(dir / "model.safetensors") {
    validate_qwen2_weights(config_, weights_);
}
std::vector<float> Qwen2::logits(std::span<const int> ids, bool all_positions) const {
    auto cache = make_cache();
    return logits_cached(ids, cache, all_positions);
}
std::vector<float> Qwen2::logits_cached(std::span<const int> ids, KVCache& cache, bool all_positions) const {
    const auto& c = config_;
    cache.validate(this, ids.size(), c.positions);
    for (const int id : ids) if (id < 0 || static_cast<std::size_t>(id) >= c.vocab) throw std::out_of_range("invalid input token ID");
    const auto n = ids.size(), offset = cache.size();
    try {
        const auto embedding = weights_.at("model.embed_tokens.weight").values;
        std::vector<float> x(n * c.width);
        for (std::size_t t = 0; t < n; ++t)
            for (std::size_t d = 0; d < c.width; ++d) x[t * c.width + d] = embedding[static_cast<std::size_t>(ids[t]) * c.width + d];
        auto norm = [&](std::span<const float> input, const std::string& name) {
            return math::rms_norm(input, c.width, weights_.at(name + ".weight").values, c.epsilon);
        };
        auto project = [&](std::span<const float> input, const std::string& name, bool bias = false) {
            const auto& w = weights_.at(name + ".weight");
            return math::linear_transposed(input, n, w.shape[1], w.values, w.shape[0],
                bias ? weights_.at(name + ".bias").values : FloatView{nullptr, 0});
        };
        for (std::size_t l = 0; l < c.layers; ++l) {
            const auto p = "model.layers." + std::to_string(l) + ".";
            const auto normalized = norm(x, p + "input_layernorm");
            auto q = project(normalized, p + "self_attn.q_proj", true);
            auto k = project(normalized, p + "self_attn.k_proj", true);
            auto v = project(normalized, p + "self_attn.v_proj", true);
            math::rope(q, c.heads, c.head_dim, offset, c.theta);
            math::rope(k, c.kv_heads, c.head_dim, offset, c.theta);
            const auto& stored = cache.append(l, k, v);
            const auto attention = math::grouped_attention(q, stored.keys, stored.values, c.heads, c.kv_heads, c.head_dim, offset);
            math::add_in_place(x, project(attention, p + "self_attn.o_proj"));
            const auto mlp_input = norm(x, p + "post_attention_layernorm");
            auto gate = project(mlp_input, p + "mlp.gate_proj");
            math::swiglu(gate, project(mlp_input, p + "mlp.up_proj"));
            math::add_in_place(x, project(gate, p + "mlp.down_proj"));
        }
        x = norm(x, "model.norm");
        const auto hidden = all_positions ? std::span<const float>(x) : std::span<const float>(x).last(c.width);
        auto result = math::linear_transposed(hidden, all_positions ? n : 1, c.width,
            c.tied ? embedding : weights_.at("lm_head.weight").values, c.vocab);
        cache.length_ += n;
        return result;
    } catch (...) { cache.clear(); throw; }
}
}
