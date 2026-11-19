#include "engine/metal/ops.hpp"
#include "engine/math.hpp"
#include "engine/qwen2_metal.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <random>

namespace {
using namespace engine;
using nlohmann::json;
// Declared before device execution. Never adapt these to observed failures.
constexpr double kernel_atol = 1e-4, kernel_rtol = 1e-5;
constexpr double logit_atol = 1e-3, logit_rtol = 1e-4;
json report{{"kernel_atol", kernel_atol}, {"kernel_rtol", kernel_rtol}, {"logit_atol", logit_atol},
    {"logit_rtol", logit_rtol}, {"precision", "F32"}, {"cpu_reductions", "F64"}, {"metal_reductions", "F32"},
    {"cases", json::array()}, {"passed", false}};
std::vector<float> data(std::size_t size, float scale = 1) {
    std::mt19937 random(18);
    std::vector<float> result(size);
    for (float& v : result) v = (static_cast<float>(random() % 2001) / 1000.F - 1) * scale;
    return result;
}
void check(bool okay, const std::string& message) { if (!okay) throw std::runtime_error(message); }
template<class F> void rejects(F action) {
    bool threw = false; try { action(); } catch (const std::exception&) { threw = true; }
    check(threw, "invalid Metal request accepted");
}
void compare(const std::string& name, std::span<const float> actual, std::span<const float> expected,
             double atol = kernel_atol, double rtol = kernel_rtol) {
    check(actual.size() == expected.size(), name + " shape mismatch");
    double max_error = 0, fraction = 0; std::size_t violations = 0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const auto error = std::abs(static_cast<double>(actual[i]) - expected[i]);
        const auto allowance = atol + rtol * std::abs(static_cast<double>(expected[i]));
        if (!std::isfinite(actual[i]) || error > allowance) ++violations;
        max_error = std::max(max_error, error);
        if (allowance > 0) fraction = std::max(fraction, error / allowance);
    }
    report["cases"].push_back({{"name", name}, {"compared_values", actual.size()}, {"atol", atol}, {"rtol", rtol},
        {"max_abs_error", max_error}, {"max_tolerance_fraction", fraction}, {"violations", violations}});
    check(violations == 0, name + " numerical mismatch");
}
void kernels(const metal::Runtime& r) {
    for (const std::size_t rows : {1U, 3U, 17U}) for (const std::size_t in : {1U, 31U, 32U, 33U, 896U, 4864U}) {
        const std::size_t out = 37;
        const auto x = data(rows * in), w = data(out * in, .1F), bias = data(out, .1F);
        auto bx = r.upload(x), bw = r.upload(w), bb = r.upload(bias), by = r.buffer(rows * out);
        for (const bool has_bias : {false, true}) {
            metal::Batch batch(r);
            metal::linear(batch, bx, bw, has_bias ? &bb : nullptr, by, rows, in, out);
            batch.finish();
            compare("linear-" + std::to_string(rows) + "x" + std::to_string(in) + (has_bias ? "-bias" : "-no-bias"), by.host(),
                math::linear_transposed(x, rows, in, w, out, has_bias ? FloatView(bias) : FloatView(nullptr, 0)));
        }
        metal::Batch batch(r);
        metal::linear(batch, bx, bw, nullptr, by, 1, in, out, (rows - 1) * in);
        batch.finish();
        compare("linear-last-row-offset", by.host().first(out), math::linear_transposed(std::span(x).last(in), 1, in, w, out));
    }
    for (const std::size_t width : {1U, 3U, 31U, 257U, 896U, 1024U}) {
        const auto scale = data(width);
        auto x = data(3 * width); std::fill_n(x.begin(), width, 0.F);
        auto bx = r.upload(x), bs = r.upload(scale), by = r.buffer(x.size());
        metal::Batch batch(r);
        metal::rms_norm(batch, bx, bs, by, 3, width, 1e-6F); batch.finish();
        compare("rmsnorm-" + std::to_string(width), by.host(), math::rms_norm(x, width, scale, 1e-6F));
        auto logits = data(3 * width, 1000.F);
        if (width > 1) logits[0] = -INFINITY;
        auto probabilities = r.upload(logits);
        metal::Batch softmax_batch(r); metal::softmax(softmax_batch, probabilities, 3, width); softmax_batch.finish();
        for (std::size_t row = 0; row < 3; ++row) math::softmax(std::span(logits).subspan(row * width, width));
        compare("softmax-" + std::to_string(width), probabilities.host(), logits);
    }
    for (const std::size_t offset : {0U, 7U, 511U, 32767U}) {
        auto x = data(3 * 14 * 64), expected = x;
        auto keys = data(3 * 2 * 64), expected_keys = keys;
        auto bx = r.upload(x), bk = r.upload(keys), table = r.buffer(3 * 64);
        math::rope_table(table.host(), 64, offset, 1e6F);
        metal::Batch batch(r);
        metal::rope(batch, bx, table, 3, 14, 64);
        metal::rope(batch, bk, table, 3, 2, 64); // Reuse the same table with GQA's smaller head count.
        batch.finish();
        math::rope(expected, 14, 64, offset, 1e6F);
        compare("rope-offset-" + std::to_string(offset), bx.host(), expected);
        math::rope(expected_keys, 2, 64, offset, 1e6F);
        compare("rope-keys-offset-" + std::to_string(offset), bk.host(), expected_keys);
    }
    for (const std::size_t offset : {0U, 3U, 129U}) for (const std::size_t rows : {1U, 3U, 17U}) {
        const std::size_t heads = 6, kv = 2, dim = 8, total = offset + rows;
        auto q = data(rows * heads * dim), k = data(total * kv * dim), v = data(total * kv * dim, .4F);
        auto bq = r.upload(q), bk = r.upload(k), bv = r.upload(v);
        auto keys = r.buffer(k.size(), false), values = r.buffer(v.size(), false);
        auto scores = r.buffer(rows * heads * total), result = r.buffer(q.size());
        metal::Batch batch(r);
        metal::append(batch, bk, bv, keys, values, k.size(), 0);
        metal::attention(batch, bq, keys, values, scores, result, rows, heads, kv, dim, offset); batch.finish();
        compare("attention-rows-" + std::to_string(rows) + "-offset-" + std::to_string(offset), result.host(),
                math::grouped_attention(q, k, v, heads, kv, dim, offset));
        // Assert masked scores are exactly zero after softmax, independently of the value sum.
        for (std::size_t t = 0; t < rows; ++t) for (std::size_t h = 0; h < heads; ++h)
            for (std::size_t s = offset + t + 1; s < total; ++s)
                check(scores.host()[(t * heads + h) * total + s] == 0, "future attention probability is nonzero");
        auto copied = r.buffer(k.size()); metal::Batch copy(r); copy.copy(keys, copied, k.size()); copy.finish();
        compare("kv-append-private-readback", copied.host(), k, 0, 0);
    }
    auto gate = data(517, 20), up = data(517), expected = gate;
    auto bg = r.upload(gate), bu = r.upload(up);
    metal::Batch nonlinear(r); metal::swiglu(nonlinear, bg, bu, gate.size()); nonlinear.finish();
    math::swiglu(expected, up); compare("swiglu", bg.host(), expected);
    metal::Batch add(r); metal::add(add, bg, bu, gate.size()); add.finish();
    math::add_in_place(expected, up); compare("residual-add", bg.host(), expected);
    const auto embedding = data(23 * 7); const std::vector<int> ids{22, 0, 5};
    auto be = r.upload(embedding), bi = r.buffer(ids.size()), bo = r.buffer(ids.size() * 7);
    std::memcpy(bi.host().data(), ids.data(), ids.size() * sizeof(int));
    metal::Batch embed(r); metal::embedding(embed, be, bi, bo, ids.size(), 7); embed.finish();
    std::vector<float> gathered;
    for (int id : ids) gathered.insert(gathered.end(), embedding.begin() + id * 7, embedding.begin() + (id + 1) * 7);
    compare("embedding", bo.host(), gathered, 0, 0);
    metal::Batch invalid(r);
    rejects([&] { metal::linear(invalid, bg, bu, nullptr, bo, 3, 257, 23); });
    rejects([&] { metal::rms_norm(invalid, bg, bu, bo, 0, 1, 1e-6F); });
    rejects([&] { metal::rope(invalid, bg, bu, 1, 1, 3); });
    rejects([&] { metal::rope(invalid, bg, bo, 1, 1, 64); }); // Table too short, even though x fits.
    rejects([&] { metal::attention(invalid, bg, bg, bg, bg, bg, 1, 3, 2, 8, 0); });
    rejects([&] { (void)r.buffer(1, false).host(); });
}
struct Scratch {
    std::filesystem::path path;
    Scratch() {
        std::random_device random;
        for (int i = 0; i < 10; ++i) {
            path = std::filesystem::temp_directory_path() / ("metal-tests-" + std::to_string(random()));
            if (std::filesystem::create_directory(path)) return;
        }
        throw std::runtime_error("cannot create Metal test scratch directory");
    }
    ~Scratch() { std::error_code error; std::filesystem::remove_all(path, error); }
};
void model_fixture(const std::filesystem::path& dir) {
    std::ofstream(dir / "config.json") << json{{"model_type", "qwen2"}, {"hidden_act", "silu"},
        {"hidden_size", 32}, {"intermediate_size", 37}, {"num_hidden_layers", 2}, {"num_attention_heads", 4},
        {"num_key_value_heads", 2}, {"max_position_embeddings", 257}, {"vocab_size", 43},
        {"rms_norm_eps", 1e-6}, {"rope_theta", 1e6}, {"tie_word_embeddings", false}};
    json header; std::vector<float> weights;
    auto tensor = [&](const std::string& name, std::vector<std::size_t> shape, bool norm = false) {
        std::size_t count = 1; for (auto d : shape) count *= d;
        const auto start = weights.size() * 4;
        auto values = data(count, .1F); if (norm) std::fill(values.begin(), values.end(), 1);
        weights.insert(weights.end(), values.begin(), values.end());
        header[name] = {{"dtype", "F32"}, {"shape", shape}, {"data_offsets", {start, weights.size() * 4}}};
    };
    tensor("model.embed_tokens.weight", {43, 32}); tensor("lm_head.weight", {43, 32}); tensor("model.norm.weight", {32}, true);
    for (int l = 0; l < 2; ++l) {
        const auto p = "model.layers." + std::to_string(l) + ".";
        tensor(p + "input_layernorm.weight", {32}, true); tensor(p + "post_attention_layernorm.weight", {32}, true);
        for (const auto* proj : {"q_proj", "k_proj", "v_proj"}) {
            const std::size_t out = std::string_view(proj) == "q_proj" ? 32 : 16;
            tensor(p + "self_attn." + proj + ".weight", {out, 32}); tensor(p + "self_attn." + proj + ".bias", {out});
        }
        tensor(p + "self_attn.o_proj.weight", {32, 32}); tensor(p + "mlp.gate_proj.weight", {37, 32});
        tensor(p + "mlp.up_proj.weight", {37, 32}); tensor(p + "mlp.down_proj.weight", {32, 37});
    }
    const auto text = header.dump(); const std::uint64_t length = text.size();
    std::ofstream out(dir / "model.safetensors", std::ios::binary);
    out.write(reinterpret_cast<const char*>(&length), 8); out << text;
    out.write(reinterpret_cast<const char*>(weights.data()), static_cast<std::streamsize>(weights.size() * 4));
}
void models() {
    Scratch scratch; model_fixture(scratch.path);
    Qwen2 cpu(scratch.path); Qwen2Metal gpu(scratch.path), other(scratch.path);
    std::vector<int> ids(257); for (std::size_t i = 0; i < ids.size(); ++i) ids[i] = static_cast<int>(i % 43);
    const auto expected = cpu.logits(ids, true);
    compare("model-prefill", gpu.logits(ids, true), expected, logit_atol, logit_rtol);
    for (const std::size_t chunk : {1U, 3U, 17U, 129U}) {
        auto cache = gpu.make_cache(); std::vector<float> actual;
        for (std::size_t offset = 0; offset < ids.size();) {
            const auto n = std::min(chunk, ids.size() - offset);
            const auto part = gpu.logits_cached(std::span(ids).subspan(offset, n), cache, true);
            actual.insert(actual.end(), part.begin(), part.end()); offset += n;
        }
        compare("model-chunks-" + std::to_string(chunk), actual, expected, logit_atol, logit_rtol);
        check(cache.size() == ids.size() && cache.bytes() == 2 * 2 * ids.size() * 16 * 4, "Metal cache logical size");
        rejects([&] { (void)gpu.logits_cached(std::span(ids).first(1), cache); });
        check(cache.size() == ids.size(), "invalid request mutated cache");
        cache.clear(); check(cache.size() == 0 && cache.bytes() == 0, "Metal cache reset");
        compare("model-reset", gpu.logits_cached(ids, cache, true), expected, logit_atol, logit_rtol);
        rejects([&] { (void)other.logits_cached(std::span(ids).first(1), cache); });
    }
    auto cache = gpu.make_cache();
    rejects([&] { (void)gpu.logits_cached({}, cache); });
    rejects([&] { (void)gpu.logits_cached(std::vector<int>{43}, cache); });
    rejects([&] { (void)gpu.logits_cached(std::vector<int>{-1}, cache); });
    auto cpu_cache = cpu.make_cache(); rejects([&] { (void)gpu.logits_cached(std::span(ids).first(1), cpu_cache); });
    auto prefix = std::vector<int>{1, 2, 3}; auto cc = cpu.make_cache(); auto gc = gpu.make_cache();
    for (std::size_t i = 0; i < 8; ++i) {
        auto c = cpu.logits_cached(std::span(prefix).subspan(cc.size()), cc);
        auto g = gpu.logits_cached(std::span(prefix).subspan(gc.size()), gc);
        auto ci = std::max_element(c.begin(), c.end()) - c.begin(), gi = std::max_element(g.begin(), g.end()) - g.begin();
        check(ci == gi, "fixture greedy CPU/Metal mismatch"); prefix.push_back(static_cast<int>(ci));
    }
    report["cache_growth_reset_identity_bounds_and_greedy"] = true;
}
}
int main(int argc, char** argv) {
    try { metal::Runtime runtime; report["device"] = runtime.name(); kernels(runtime); models(); report["passed"] = true; }
    catch (const std::exception& error) { report["error"] = error.what(); }
    if (argc == 2) { std::ofstream output(argv[1]); output << report.dump(2) << '\n'; if (!output) return 2; }
    std::cout << report.dump(2) << '\n';
    return report["passed"].get<bool>() ? 0 : 1;
}
