// Evaluation stays in the engine: Python is only an independent correctness oracle.
#include "../src/cli.hpp"
#include "engine/memory.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <unordered_map>

namespace {
nlohmann::json memory(const engine::Model& model) {
    const auto m = engine::memory_use();
    return {{"peak_rss_bytes", m.peak_rss_bytes}, {"physical_footprint_bytes", m.physical_footprint_bytes},
        {"peak_physical_footprint_bytes", m.peak_physical_footprint_bytes}, {"peak_metal_allocated_bytes", model.peak_gpu_bytes()}};
}
}
int main(int argc, char** argv) {
    using nlohmann::json;
    try {
        if (argc < 2) throw std::invalid_argument("usage: llm_eval ppl|soak --model DIR --ids FILE [--seconds 600 --output-tokens 64]");
        const std::string mode = argv[1];
        std::unordered_map<std::string,std::string> args;
        for (int i = 2; i < argc; i += 2) {
            const std::string key = argv[i];
            if (i + 1 == argc || (key != "--model" && key != "--ids" && key != "--seconds" && key != "--output-tokens") ||
                !args.emplace(key, argv[i+1]).second) throw std::invalid_argument("unknown/duplicate/incomplete evaluation option");
        }
        if (mode != "ppl" && mode != "soak") throw std::invalid_argument("evaluation mode must be ppl or soak");
        std::ifstream input(args.at("--ids"));
        if (!input) throw std::runtime_error("cannot read evaluation IDs");
        const auto data = json::parse(input);
        const auto start = cli::Clock::now();
        engine::Tokenizer tokenizer(args.at("--model"));
        engine::Model model(args.at("--model"), "metal");
        const auto load_ms = cli::milliseconds(start);
        if (mode == "ppl") {
            if (!data.is_array() || data.empty()) throw std::invalid_argument("perplexity requires nonempty windows");
            double total_nll = 0;
            std::size_t targets = 0;
            json windows = json::array();
            const auto begin = cli::Clock::now();
            for (const auto& window : data) {
                const auto ids = window.get<std::vector<int>>();
                if (ids.size() < 2 || ids.size() > model.positions()) throw std::invalid_argument("invalid perplexity window length");
                for (int id : ids) if (id < 0 || static_cast<std::size_t>(id) >= model.vocab()) throw std::invalid_argument("invalid target token");
                const auto tick = cli::Clock::now();
                const auto logits = model.logits(std::span(ids).first(ids.size()-1), true);
                double nll = 0;
                for (std::size_t t = 0; t + 1 < ids.size(); ++t) {
                    const auto row = std::span(logits).subspan(t * model.vocab(), model.vocab());
                    const double maximum = *std::max_element(row.begin(), row.end());
                    double sum = 0;
                    for (const float value : row) {
                        if (!std::isfinite(value)) throw std::runtime_error("nonfinite perplexity logit");
                        sum += std::exp(static_cast<double>(value) - maximum);
                    }
                    nll += maximum + std::log(sum) - row[static_cast<std::size_t>(ids[t+1])];
                }
                total_nll += nll; targets += ids.size()-1;
                windows.push_back({{"tokens", ids.size()}, {"targets", ids.size()-1}, {"nll", nll}, {"elapsed_ms", cli::milliseconds(tick)}});
                std::cerr << "Scored window " << windows.size() << '/' << data.size() << '\n';
            }
            std::cout << json{{"mode", mode}, {"backend", "metal"}, {"precision", model.precision()}, {"load_ms", load_ms},
                {"elapsed_ms", cli::milliseconds(begin)}, {"targets", targets}, {"nll", total_nll},
                {"perplexity", std::exp(total_nll / static_cast<double>(targets))}, {"windows", windows}, {"memory", memory(model)},
                {"policy", "independent windows; no BOS; score tokens 1..N-1 over full model vocabulary; F64 logsumexp"}}.dump(2) << '\n';
        } else {
            const auto ids = data.get<std::vector<int>>();
            auto positive = [&](const char* key, const char* fallback) {
                const auto text = args.contains(key) ? args.at(key) : std::string(fallback);
                if (text.empty() || text.find_first_not_of("0123456789") != std::string::npos) throw std::invalid_argument("expected positive integer");
                const auto n = std::stoull(text); if (!n) throw std::invalid_argument("expected positive integer"); return n;
            };
            const auto seconds = positive("--seconds", "600"), count = positive("--output-tokens", "64");
            engine::Sampler sampler({0,0,1}, 0);
            (void)model.logits(ids);
            std::cout << json{{"type", "start"}, {"mode", mode}, {"model", args.at("--model")}, {"precision", model.precision()},
                {"prompt_ids", ids}, {"output_tokens", count}, {"target_seconds", seconds}, {"load_ms", load_ms},
                {"warmups", 1}, {"fresh_cache_per_request", true}}.dump() << std::endl;
            const auto begin = cli::Clock::now();
            std::size_t repeats = 0;
            do {
                auto context = ids; auto cache = model.make_cache();
                const auto offset = cli::milliseconds(begin);
                auto sample = cli::generate(model, tokenizer, context, cache, sampler, count, true, true, false);
                sample["type"] = "sample"; sample["index"] = repeats++; sample["start_ms"] = offset;
                sample["end_ms"] = cli::milliseconds(begin); sample["memory"] = memory(model);
                std::cout << sample.dump() << std::endl;
            } while (cli::milliseconds(begin) < static_cast<double>(seconds) * 1000);
            std::cout << json{{"type", "complete"}, {"elapsed_ms", cli::milliseconds(begin)}, {"repeats", repeats}, {"memory", memory(model)}}.dump() << std::endl;
        }
    } catch (const std::exception& e) { std::cerr << "error: " << e.what() << '\n'; return 1; }
}
