#include "engine/qwen2_metal.hpp"
#include "engine/tokenizer.hpp"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>

using nlohmann::json;
int main(int argc, char** argv) {
    if (argc != 4) { std::cerr << "usage: decode_profile MODEL_DIR PROMPT_IDS.json OUTPUT_DIR\n"; return 2; }
    try {
        const std::filesystem::path out(argv[3]);
        std::filesystem::create_directories(out);
        std::ifstream input(argv[2]); const auto ids = json::parse(input).get<std::vector<int>>();
        engine::Qwen2Metal model(argv[1]);
        engine::Tokenizer tokenizer(argv[1]);
        json report{{"model", argv[1]}, {"precision", model.precision()}, {"prompt_ids", ids},
            {"samples", json::array()}, {"warmups", 1}, {"passed", false}};
        unsetenv("LLM_METAL_PROFILE");
        for (int repeat = -1; repeat < 3; ++repeat) {
            auto cache = model.make_cache();
            const auto prompt_logits = model.logits_cached(ids, cache);
            const int token = static_cast<int>(std::max_element(prompt_logits.begin(), prompt_logits.begin() +
                static_cast<std::ptrdiff_t>(tokenizer.size())) - prompt_logits.begin());
            const auto start = std::chrono::steady_clock::now();
            const auto expected = model.logits_cached(std::span(&token, 1), cache);
            const double host_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            if (repeat < 0) continue;
            cache.clear();
            (void)model.logits_cached(ids, cache);
            const auto path = out / ("dispatches-" + std::to_string(repeat) + ".json");
            if (setenv("LLM_METAL_PROFILE", path.c_str(), 1) != 0) throw std::runtime_error("cannot enable profiler");
            const auto actual = model.logits_cached(std::span(&token, 1), cache);
            unsetenv("LLM_METAL_PROFILE");
            if (expected != actual) throw std::runtime_error("profiling changed decode logits");
            report["samples"].push_back({{"file", path.filename().string()}, {"cache_offset", ids.size()},
                {"input_token", token}, {"uninstrumented_host_ms", host_ms}, {"profiled_logits_bit_identical", true}});
        }
        report["passed"] = true;
        std::ofstream output(out / "profile.json"); output << report.dump(2) << '\n';
        if (!output) throw std::runtime_error("cannot write decode profile report");
        std::cout << report.dump(2) << '\n';
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
