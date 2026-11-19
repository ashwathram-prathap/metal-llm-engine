#include "engine/qwen2.hpp"
#include <cmath>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace engine {
Qwen2Config read_qwen2_config(const std::filesystem::path& path) {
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
void validate_qwen2_weights(const Qwen2Config& c, const SafeTensors& weights) {
    auto require_shape = [&weights](const std::string& name, std::vector<std::size_t> shape) {
        if (weights.at(name).shape != shape) throw std::runtime_error("unexpected tensor shape: " + name);
    };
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
}
