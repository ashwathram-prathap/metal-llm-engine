#include "engine/gpt2.hpp"
#include "engine/tokenizer.hpp"
#include <chrono>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <sys/resource.h>
#include <unordered_map>

namespace {
using Clock = std::chrono::steady_clock;
double milliseconds(Clock::time_point start) { return std::chrono::duration<double, std::milli>(Clock::now() - start).count(); }
std::uint64_t peak_rss_bytes() {
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) != 0) throw std::runtime_error("cannot read peak RSS");
#ifdef __APPLE__
    return static_cast<std::uint64_t>(usage.ru_maxrss);
#else
    return static_cast<std::uint64_t>(usage.ru_maxrss) * 1024;
#endif
}
std::size_t number(const std::string& text) {
    if (text.empty() || text.find_first_not_of("0123456789") != std::string::npos) throw std::invalid_argument("expected a nonnegative integer");
    return std::stoull(text);
}
void usage() {
    std::cout << "llm <generate|tokenize|logits|bench> --model DIR [--prompt TEXT | --ids FILE]\n"
                 "  generate: --max-new-tokens N [--json true]\n"
                 "  logits:   --output FILE [--all true] (little-endian float32)\n"
                 "  bench:    --max-new-tokens N [--repeat N] [--warmup N]\n";
}
}
int main(int argc, char** argv) {
    try {
        if (argc < 2 || std::string(argv[1]) == "--help") { usage(); return argc < 2 ? 1 : 0; }
        const std::string command = argv[1];
        if (command != "tokenize" && command != "generate" && command != "logits" && command != "bench")
            throw std::invalid_argument("unknown command: " + command);
        std::unordered_map<std::string, std::string> args;
        const std::unordered_map<std::string, std::string> allowed{
            {"--model", ""}, {"--prompt", ""}, {"--ids", ""}, {"--max-new-tokens", ""},
            {"--output", ""}, {"--all", ""}, {"--json", ""}, {"--repeat", ""}, {"--warmup", ""}};
        for (int i = 2; i < argc; i += 2) {
            if (i + 1 == argc || !allowed.contains(argv[i]) || !args.emplace(argv[i], argv[i + 1]).second)
                throw std::invalid_argument("unknown, duplicate, or incomplete option: " + std::string(argv[i]));
        }
        auto get = [&args](const std::string& key, const std::string& fallback) {
            return args.contains(key) ? args.at(key) : fallback;
        };
        for (const auto* flag : {"--all", "--json"})
            if (args.contains(flag) && args.at(flag) != "true" && args.at(flag) != "false")
                throw std::invalid_argument(std::string(flag) + " requires true or false");
        if (!args.contains("--model")) throw std::invalid_argument("--model is required");
        if (args.contains("--prompt") == args.contains("--ids")) throw std::invalid_argument("supply exactly one of --prompt and --ids");
        const auto load_start = Clock::now();
        engine::Tokenizer tokenizer(args.at("--model"));
        std::vector<int> ids;
        if (args.contains("--ids")) {
            std::ifstream input(args.at("--ids"));
            if (!input) throw std::runtime_error("cannot open token ID file");
            const auto list = nlohmann::json::parse(input);
            if (!list.is_array()) throw std::runtime_error("token IDs must be a JSON array");
            for (const auto& id : list) {
                if (!id.is_number_integer() || id.get<std::int64_t>() < 0 || id.get<std::uint64_t>() >= tokenizer.size())
                    throw std::runtime_error("invalid token ID");
                ids.push_back(id.get<int>());
            }
        } else ids = tokenizer.encode(args.at("--prompt"));
        if (command == "tokenize") {
            std::cout << nlohmann::json{{"ids", ids}, {"decoded", tokenizer.decode(ids)}}.dump() << '\n';
            return 0;
        }
        if (ids.empty()) throw std::invalid_argument("empty prompts are unsupported; use an explicit end-of-text token");
        engine::GPT2 model(args.at("--model"));
        if (model.config().vocab != tokenizer.size()) throw std::runtime_error("model/tokenizer vocabulary mismatch");
        const double load_ms = milliseconds(load_start);
        if (command == "logits") {
            if (!args.contains("--output")) throw std::invalid_argument("--output is required for logits");
            const bool all = get("--all", "false") == "true";
            const auto start = Clock::now();
            const auto values = model.logits(ids, all);
            const double forward_ms = milliseconds(start);
            std::ofstream output(args.at("--output"), std::ios::binary);
            output.write(reinterpret_cast<const char*>(values.data()), static_cast<std::streamsize>(values.size() * sizeof(float)));
            if (!output) throw std::runtime_error("cannot write logits file");
            std::cout << nlohmann::json{{"ids", ids}, {"rows", all ? ids.size() : 1}, {"vocab", model.config().vocab},
                {"load_ms", load_ms}, {"forward_ms", forward_ms}}.dump() << '\n';
            return 0;
        }
        const auto count = number(get("--max-new-tokens", "16"));
        if (ids.size() > model.config().positions || count > model.config().positions - ids.size())
            throw std::invalid_argument("prompt plus generation exceeds the model context capacity");
        const bool benchmark = command == "bench";
        const bool json_output = benchmark || get("--json", "false") == "true";
        const auto repeats = benchmark ? number(get("--repeat", "3")) : 1;
        const auto warmups = benchmark ? number(get("--warmup", "1")) : 0;
        if (!repeats || repeats > 1000 || warmups > 100) throw std::invalid_argument("invalid benchmark repeat/warmup count");
        if (benchmark && count == 0) throw std::invalid_argument("benchmark needs at least one generated token");
        for (std::size_t i = 0; i < warmups; ++i) (void)model.logits(ids);
        nlohmann::json samples = nlohmann::json::array();
        for (std::size_t r = 0; r < repeats; ++r) {
            auto context = ids;
            std::vector<int> generated;
            std::vector<double> steps;
            const auto start = Clock::now();
            for (std::size_t i = 0; i < count; ++i) {
                const auto step_start = Clock::now();
                const int next = engine::greedy(model.logits(context));
                steps.push_back(milliseconds(step_start));
                generated.push_back(next); context.push_back(next);
                if (!json_output && next != tokenizer.eos()) {
                    const int token[] = {next};
                    std::cout << tokenizer.decode(token) << std::flush;
                }
                // Benchmarks force a fixed token count so EOS cannot bias throughput.
                if (!benchmark && next == tokenizer.eos()) break;
            }
            const double elapsed = milliseconds(start);
            double decode_ms = 0;
            for (std::size_t i = 1; i < steps.size(); ++i) decode_ms += steps[i];
            samples.push_back({{"generated_ids", generated}, {"step_ms", steps}, {"elapsed_ms", elapsed},
                {"first_token_ms", steps.empty() ? 0 : steps.front()}, {"decode_ms", decode_ms},
                {"tokens_per_second", elapsed > 0 ? 1000.0 * static_cast<double>(generated.size()) / elapsed : 0}});
        }
        if (json_output) std::cout << nlohmann::json{{"prompt_ids", ids}, {"load_ms", load_ms},
            {"warmups", warmups}, {"repeats", repeats}, {"backend", "naive_cpu"}, {"precision", "F32"},
            {"reduction_precision", "F64"},
            {"kv_cache", false}, {"context_capacity", model.config().positions},
            {"peak_rss_bytes", peak_rss_bytes()}, {"samples", samples}}.dump() << '\n';
        else std::cout << '\n';
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}
