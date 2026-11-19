#include "engine/qwen2.hpp"
#include "engine/math.hpp"
#include <cmath>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace engine {
namespace {
Qwen2Config read_config(const std::filesystem::path& path) {
    std::ifstream stream(path);
    if (!stream) throw std::runtime_error("cannot open config.json");
    const auto j = nlohmann::json::parse(stream);
    if (j.at("model_type") != "qwen2" || j.at("hidden_act") != "silu"
        || j.value("use_sliding_window", false) || (j.contains("rope_scaling") && !j["rope_scaling"].is_null()))
        throw std::runtime_error("unsupported Qwen2 configuration (requires full attention, default RoPE, SiLU)");
    auto positive = [&j](const char* name) {
        if (!j.at(name).is_number_integer()) throw std::runtime_error("invalid config integer");
        const auto n = j.at(name).get<std::int64_t>();
        if (n <= 0 || n > 1'000'000) throw std::runtime_error("config dimension outside supported bounds");
        return static_cast<std::size_t>(n);
    };
    Qwen2Config c{positive("hidden_size"), positive("num_hidden_layers"), positive("num_attention_heads"),
        positive("num_key_value_heads"), 0, positive("intermediate_size"), positive("max_position_embeddings"),
        positive("vocab_size"), j.at("rms_norm_eps").get<float>(), j.at("rope_theta").get<float>(), j.value("tie_word_embeddings", false)};
    c.head_dim = c.width / c.heads;
    if (c.width % c.heads || c.heads % c.kv_heads || c.head_dim % 2 || !c.head_dim
        || !std::isfinite(c.epsilon) || c.epsilon <= 0 || !std::isfinite(c.theta) || c.theta <= 0
        || (j.contains("head_dim") && positive("head_dim") != c.head_dim))
        throw std::runtime_error("invalid Qwen2 dimensions or numerical parameters");
    return c;
}
}
Qwen2::Qwen2(const std::filesystem::path& dir) : config_(read_config(dir / "config.json")), weights_(dir / "model.safetensors") {
    const auto& c = config_;
    require_shape("model.embed_tokens.weight", {c.vocab, c.width});
    require_shape("model.norm.weight", {c.width});
    if (!c.tied) require_shape("lm_head.weight", {c.vocab, c.width});
    for (std::size_t l = 0; l < c.layers; ++l) {
        const auto p = "model.layers." + std::to_string(l) + ".";
        require_shape(p + "input_layernorm.weight", {c.width});
        require_shape(p + "post_attention_layernorm.weight", {c.width});
        for (const auto* name : {"q_proj", "k_proj", "v_proj"}) {
            const auto out = std::string_view(name) == "q_proj" ? c.width : c.kv_heads * c.head_dim;
            require_shape(p + "self_attn." + name + ".weight", {out, c.width});
            require_shape(p + "self_attn." + name + ".bias", {out});
        }
        require_shape(p + "self_attn.o_proj.weight", {c.width, c.width});
        require_shape(p + "mlp.gate_proj.weight", {c.inner, c.width});
        require_shape(p + "mlp.up_proj.weight", {c.inner, c.width});
        require_shape(p + "mlp.down_proj.weight", {c.width, c.inner});
    }
}
void Qwen2::require_shape(const std::string& name, std::vector<std::size_t> shape) const {
    if (weights_.at(name).shape != shape) throw std::runtime_error("unexpected tensor shape: " + name);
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
