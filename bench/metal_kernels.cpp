// Isolated, warmed dispatch timings. These are not per-dispatch timings taken
// inside inference: each row repeats one operation in its own command buffer.
#include "engine/metal/ops.hpp"
#include "engine/math.hpp"
#include "engine/qwen2.hpp"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <nlohmann/json.hpp>

using namespace engine;
using nlohmann::json;
int main(int argc, char** argv) {
    if (argc != 3) { std::cerr << "usage: metal_bench MODEL_DIR OUTPUT.json\n"; return 2; }
    json report{{"passed", false}, {"timing", "isolated warmed command-buffer GPU timestamps; CPU submission/wait excluded"},
        {"rope_table", "CPU-generated once before timing; end-to-end inference includes table preparation"},
        {"precision", "F32"}, {"quantization", "none"}, {"samples_per_kernel", 7}, {"dispatches_per_sample", 5}, {"kernels", json::array()}};
    try {
        const auto c = read_qwen2_config(std::filesystem::path(argv[1]) / "config.json");
        metal::Runtime runtime; report["device"] = runtime.name();
        auto buffer = [&](std::size_t count, float value = .01F) {
            auto result = runtime.buffer(count); std::fill(result.host().begin(), result.host().end(), value); return result;
        };
        for (const auto [prompt, outputs] : {std::pair<std::size_t, std::size_t>{47, 64}, {512, 128}}) {
            for (const bool decode : {false, true}) {
                const std::size_t rows = decode ? 1 : prompt, offset = decode ? prompt : 0, total = offset + rows;
                auto x = buffer(rows * c.width), weights = buffer(c.inner * c.width), bias = buffer(c.inner),
                    scale = buffer(c.width, 1), norm = buffer(rows * c.width), gate = buffer(rows * c.inner), up = buffer(rows * c.inner),
                    q = buffer(rows * c.width), k = buffer(rows * c.kv_heads * c.head_dim), v = buffer(rows * c.kv_heads * c.head_dim),
                    scores = buffer(rows * c.heads * total), y = buffer(rows * c.width),
                    keys = runtime.buffer(total * c.kv_heads * c.head_dim, false), values = runtime.buffer(total * c.kv_heads * c.head_dim, false);
                auto initial_k = buffer(total * c.kv_heads * c.head_dim), initial_v = buffer(total * c.kv_heads * c.head_dim);
                auto rope_cos_sin = runtime.buffer(rows * c.head_dim);
                math::rope_table(rope_cos_sin.host(), c.head_dim, offset, c.theta);
                { metal::Batch b(runtime); metal::append(b, initial_k, initial_v, keys, values, initial_k.size(), 0); b.finish(); }
                auto measure = [&](const char* name, json shape, const std::function<void(metal::Batch&)>& operation) {
                    { metal::Batch warm(runtime); operation(warm); warm.finish(); }
                    std::vector<double> samples, host_samples;
                    for (int sample = 0; sample < 7; ++sample) {
                        const auto start = std::chrono::steady_clock::now();
                        metal::Batch batch(runtime);
                        for (int repeat = 0; repeat < 5; ++repeat) operation(batch);
                        const auto ms = batch.finish() / 5;
                        if (!(ms > 0)) throw std::runtime_error("GPU timestamps unavailable");
                        samples.push_back(ms);
                        host_samples.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() / 5);
                    }
                    auto sorted = samples; std::sort(sorted.begin(), sorted.end());
                    report["kernels"].push_back({{"kernel", name}, {"phase", decode ? "decode-at-prompt-length" : "prefill"},
                        {"prompt_tokens", prompt}, {"output_tokens", outputs}, {"rows", rows}, {"cache_offset", offset},
                        {"shape", shape}, {"gpu_ms_samples", samples}, {"host_ms_samples", host_samples}, {"median_gpu_ms", sorted[3]}});
                };
                measure(decode ? "matvec" : "matmul", {{"input", c.width}, {"output", c.inner}},
                    [&](metal::Batch& b) { metal::linear(b, x, weights, &bias, gate, rows, c.width, c.inner); });
                measure("rmsnorm", {{"width", c.width}}, [&](metal::Batch& b) { metal::rms_norm(b, x, scale, norm, rows, c.width, c.epsilon); });
                measure("rope", {{"heads", c.heads}, {"head_dim", c.head_dim}}, [&](metal::Batch& b) { metal::rope(b, q, rope_cos_sin, rows, c.heads, c.head_dim); });
                measure("kv_append", {{"kv_width", c.kv_heads * c.head_dim}}, [&](metal::Batch& b) { metal::append(b, k, v, keys, values, rows * c.kv_heads * c.head_dim, offset * c.kv_heads * c.head_dim); });
                measure("attention_scores", {{"heads", c.heads}, {"visible_tokens", total}}, [&](metal::Batch& b) { metal::attention_scores(b, q, keys, scores, rows, c.heads, c.kv_heads, c.head_dim, offset); });
                measure("softmax", {{"rows", rows * c.heads}, {"width", total}}, [&](metal::Batch& b) { metal::softmax(b, scores, rows * c.heads, total); });
                measure("attention_values", {{"heads", c.heads}, {"visible_tokens", total}}, [&](metal::Batch& b) { metal::attention_values(b, scores, values, y, rows, c.heads, c.kv_heads, c.head_dim, offset); });
                measure("swiglu", {{"width", c.inner}}, [&](metal::Batch& b) { metal::swiglu(b, gate, up, rows * c.inner); });
                measure("residual_add", {{"width", c.width}}, [&](metal::Batch& b) { metal::add(b, x, y, rows * c.width); });
            }
        }
        report["passed"] = true;
    } catch (const std::exception& error) { report["error"] = error.what(); }
    std::ofstream output(argv[2]); output << report.dump(2) << '\n'; if (!output) return 2;
    std::cout << report.dump(2) << '\n';
    return report["passed"].get<bool>() ? 0 : 1;
}
