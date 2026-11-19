#include "engine/gpt2.hpp"
#include "engine/math.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace engine {
namespace {
GPT2Config read_config(const std::filesystem::path& path) {
    std::ifstream stream(path);
    if (!stream) throw std::runtime_error("cannot open config.json");
    const auto j = nlohmann::json::parse(stream);
    if (j.at("model_type") != "gpt2" || j.at("activation_function") != "gelu_new"
        || !j.value("scale_attn_weights", true) || j.value("scale_attn_by_inverse_layer_idx", false)
        || j.value("reorder_and_upcast_attn", false) || j.value("add_cross_attention", false)
        || !j.value("tie_word_embeddings", true))
        throw std::runtime_error("unsupported GPT-2 configuration");
    auto positive = [&j](const char* name) {
        if (!j.at(name).is_number_integer()) throw std::runtime_error("invalid config integer");
        const auto n = j.at(name).get<std::int64_t>();
        if (n <= 0 || n > 1'000'000) throw std::runtime_error("config dimension outside supported bounds");
        return static_cast<std::size_t>(n);
    };
    GPT2Config c{positive("n_embd"), positive("n_layer"), positive("n_head"), positive("n_positions"),
        positive("vocab_size"), 0, j.at("layer_norm_epsilon").get<float>()};
    c.inner = j.contains("n_inner") && !j["n_inner"].is_null() ? positive("n_inner") : 4 * c.width;
    if (c.width % c.heads || !std::isfinite(c.epsilon) || c.epsilon <= 0)
        throw std::runtime_error("invalid GPT-2 head dimensions or epsilon");
    return c;
}
}
GPT2::GPT2(const std::filesystem::path& dir) : config_(read_config(dir / "config.json")), weights_(dir / "model.safetensors") {
    prefix_ = weights_.tensors().contains("wte.weight") ? "" : "transformer.";
    const auto& c = config_;
    require_shape("wte.weight", {c.vocab, c.width});
    require_shape("wpe.weight", {c.positions, c.width});
    require_shape("ln_f.weight", {c.width}); require_shape("ln_f.bias", {c.width});
    for (std::size_t l = 0; l < c.layers; ++l) {
        const auto p = "h." + std::to_string(l) + ".";
        for (const auto* n : {"ln_1", "ln_2"}) {
            require_shape(p + n + ".weight", {c.width}); require_shape(p + n + ".bias", {c.width});
        }
        for (const auto& [name, in, out] : std::vector<std::tuple<std::string, std::size_t, std::size_t>>{
            {"attn.c_attn", c.width, 3 * c.width}, {"attn.c_proj", c.width, c.width},
            {"mlp.c_fc", c.width, c.inner}, {"mlp.c_proj", c.inner, c.width}}) {
            require_shape(p + name + ".weight", {in, out}); require_shape(p + name + ".bias", {out});
        }
    }
}
const TensorView& GPT2::tensor(const std::string& name) const { return weights_.at(prefix_ + name); }
void GPT2::require_shape(const std::string& name, std::vector<std::size_t> shape) const {
    if (tensor(name).shape != shape) throw std::runtime_error("unexpected tensor shape: " + name);
}
std::vector<float> GPT2::logits(std::span<const int> ids, bool all_positions) const {
    auto cache = make_cache();
    return logits_cached(ids, cache, all_positions);
}
std::vector<float> GPT2::logits_cached(std::span<const int> ids, KVCache& cache, bool all_positions) const {
    const auto& c = config_;
    const auto n = ids.size();
    cache.validate(this, n, c.positions);
    const auto offset = cache.size();
    for (const int id : ids) if (id < 0 || static_cast<std::size_t>(id) >= c.vocab) throw std::out_of_range("invalid input token ID");
    try {
    const auto embedding = tensor("wte.weight").values;
    const auto position = tensor("wpe.weight").values;
    std::vector<float> x(n * c.width);
    for (std::size_t t = 0; t < n; ++t) {
        if (ids[t] < 0 || static_cast<std::size_t>(ids[t]) >= c.vocab) throw std::out_of_range("invalid input token ID");
        for (std::size_t d = 0; d < c.width; ++d)
            x[t * c.width + d] = embedding[static_cast<std::size_t>(ids[t]) * c.width + d] + position[(offset + t) * c.width + d];
    }
    auto norm = [this, &c](std::span<const float> v, const std::string& name) {
        return math::layer_norm(v, c.width, tensor(name + ".weight").values, tensor(name + ".bias").values, c.epsilon);
    };
    auto project = [this, n](std::span<const float> v, const std::string& name) {
        const auto& w = tensor(name + ".weight");
        return math::linear(v, n, w.shape[0], w.values, w.shape[1], tensor(name + ".bias").values);
    };
    for (std::size_t l = 0; l < c.layers; ++l) {
        const auto p = "h." + std::to_string(l) + ".";
        auto qkv = project(norm(x, p + "ln_1"), p + "attn.c_attn");
        std::vector<float> q(n * c.width), k(q.size()), v(q.size());
        for (std::size_t t = 0; t < n; ++t) {
            std::copy_n(qkv.begin() + static_cast<std::ptrdiff_t>(t * 3 * c.width), c.width, q.begin() + static_cast<std::ptrdiff_t>(t * c.width));
            std::copy_n(qkv.begin() + static_cast<std::ptrdiff_t>((t * 3 + 1) * c.width), c.width, k.begin() + static_cast<std::ptrdiff_t>(t * c.width));
            std::copy_n(qkv.begin() + static_cast<std::ptrdiff_t>((t * 3 + 2) * c.width), c.width, v.begin() + static_cast<std::ptrdiff_t>(t * c.width));
        }
        const auto& stored = cache.append(l, k, v);
        auto attention = math::grouped_attention(q, stored.keys, stored.values, c.heads, c.heads, c.width / c.heads, offset);
        math::add_in_place(x, project(attention, p + "attn.c_proj"));
        auto hidden = project(norm(x, p + "ln_2"), p + "mlp.c_fc");
        math::gelu(hidden);
        math::add_in_place(x, project(hidden, p + "mlp.c_proj"));
    }
    x = norm(x, "ln_f");
    const auto rows = all_positions ? n : 1;
    std::vector<float> result(rows * c.vocab);
    // The output projection is tied to the token embedding, stored [vocab, width].
    for (std::size_t r = 0; r < rows; ++r) {
        const auto t = all_positions ? r : n - 1;
        for (std::size_t word = 0; word < c.vocab; ++word) {
            double dot = 0;
            for (std::size_t d = 0; d < c.width; ++d) dot += static_cast<double>(x[t * c.width + d]) * embedding[word * c.width + d];
            result[r * c.vocab + word] = static_cast<float>(dot);
        }
    }
    cache.length_ += n;
    return result;
    } catch (...) { cache.clear(); throw; }
}
int greedy(std::span<const float> values) {
    if (values.empty() || values.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) throw std::invalid_argument("invalid logit vector");
    for (float x : values) if (!std::isfinite(x)) throw std::runtime_error("nonfinite logit");
    return static_cast<int>(std::max_element(values.begin(), values.end()) - values.begin());
}
}
