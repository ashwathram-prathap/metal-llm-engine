#include "cli.hpp"
#include "engine/chat.hpp"
#include "engine/memory.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <sys/resource.h>
#include <unordered_map>

namespace {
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
double real(const std::string& text) {
    std::size_t end = 0;
    const auto result = std::stod(text, &end);
    if (end != text.size() || !std::isfinite(result)) throw std::invalid_argument("expected a finite decimal number");
    return result;
}
void usage() {
    std::cout << "llm <generate|chat|chat-template|tokenize|logits|bench> --model DIR\n"
                 "  Inference: --backend cpu|metal (default cpu; Metal currently Qwen2 only)\n"
                 "  Input: --prompt TEXT | --ids FILE (JSON array); chat reads lines without --prompt\n"
                 "  generate/chat: --max-new-tokens N [--cache true|false] [--json true]\n"
                 "    --temperature T (0 = greedy) --top-k K (0 = all) --top-p P --seed N\n"
                 "  chat: --system TEXT; /reset and /exit in interactive mode\n"
                 "  chat-template: --prompt TEXT | --messages FILE (role/content array), [--system TEXT]\n"
                 "  tokenize: [--special true|false] (chat ALWAYS treats content as plain text)\n"
                 "  logits: --output FILE [--all true] [--cache true --chunk-size N]\n"
                 "  bench: --max-new-tokens N [--repeat N] [--warmup N] [--cache true|false]\n"
                 "    Bench forces greedy fixed-length output, excluding load and tokenization.\n";
}
}
int main(int argc, char** argv) {
    try {
        if (argc < 2 || std::string(argv[1]) == "--help") { usage(); return argc < 2 ? 1 : 0; }
        const std::string command = argv[1];
        const std::unordered_map<std::string, std::vector<std::string>> specific{
            {"tokenize", {"--prompt", "--ids", "--special"}},
            {"chat-template", {"--prompt", "--messages", "--system"}},
            {"logits", {"--backend", "--prompt", "--ids", "--output", "--all", "--cache", "--chunk-size"}},
            {"generate", {"--backend", "--prompt", "--ids", "--max-new-tokens", "--json", "--cache", "--temperature", "--top-k", "--top-p", "--seed"}},
            {"chat", {"--backend", "--prompt", "--system", "--max-new-tokens", "--json", "--cache", "--temperature", "--top-k", "--top-p", "--seed"}},
            {"bench", {"--backend", "--prompt", "--ids", "--max-new-tokens", "--repeat", "--warmup", "--cache"}}};
        if (!specific.contains(command)) throw std::invalid_argument("unknown command: " + command);
        std::unordered_map<std::string, std::string> args;
        const auto& allowed = specific.at(command);
        for (int i = 2; i < argc; i += 2) {
            const std::string key = argv[i];
            if (i + 1 == argc || (key != "--model" && std::find(allowed.begin(), allowed.end(), key) == allowed.end())
                || !args.emplace(key, argv[i + 1]).second)
                throw std::invalid_argument("unknown, duplicate, or incomplete option: " + key);
        }
        auto get = [&args](const std::string& key, const std::string& fallback) { return args.contains(key) ? args.at(key) : fallback; };
        for (const auto* flag : {"--all", "--json", "--cache", "--special"})
            if (args.contains(flag) && args.at(flag) != "true" && args.at(flag) != "false")
                throw std::invalid_argument(std::string(flag) + " requires true or false");
        if (!args.contains("--model")) throw std::invalid_argument("--model is required");
        if (command != "chat" && command != "chat-template" && args.contains("--prompt") == args.contains("--ids"))
            throw std::invalid_argument("supply exactly one of --prompt and --ids");
        const auto load_start = cli::Clock::now();
        engine::Tokenizer tokenizer(args.at("--model"));
        if (command == "chat-template") {
            if (args.contains("--prompt") == args.contains("--messages")) throw std::invalid_argument("supply exactly one of --prompt and --messages");
            std::vector<engine::ChatMessage> messages;
            if (args.contains("--system")) messages.push_back({"system", args.at("--system")});
            if (args.contains("--messages")) {
                std::ifstream file(args.at("--messages"));
                if (!file) throw std::runtime_error("cannot open messages file");
                const auto list = nlohmann::json::parse(file);
                if (!list.is_array()) throw std::invalid_argument("messages must be a JSON array");
                for (const auto& m : list) messages.push_back({m.at("role").get<std::string>(), m.at("content").get<std::string>()});
            } else messages.push_back({"user", args.at("--prompt")});
            const auto ids = engine::qwen_chat_prompt(tokenizer, messages);
            std::cout << nlohmann::json{{"ids", ids}, {"decoded", tokenizer.decode(ids)}}.dump() << '\n';
            return 0;
        }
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
        } else if (args.contains("--prompt") && command != "chat") ids = tokenizer.encode(args.at("--prompt"), get("--special", "true") == "true");
        if (command == "tokenize") {
            std::cout << nlohmann::json{{"ids", ids}, {"decoded", tokenizer.decode(ids)}}.dump() << '\n';
            return 0;
        }
        const bool cached = get("--cache", "true") == "true", json_output = get("--json", "false") == "true";
        const engine::SamplingConfig sampling{real(get("--temperature", "0")), number(get("--top-k", "0")), real(get("--top-p", "1"))};
        const auto seed = number(get("--seed", "0"));
        engine::Sampler sampler(sampling, seed);
        engine::Model model(args.at("--model"), get("--backend", "cpu"));
        if (model.vocab() < tokenizer.size() || model.is_qwen() != tokenizer.is_qwen()) throw std::runtime_error("model/tokenizer vocabulary mismatch");
        const double load_ms = cli::milliseconds(load_start);
        const auto count = number(get("--max-new-tokens", command == "chat" ? "128" : "16"));
        if (command == "chat") {
            cli::chat(model, tokenizer, sampler, args.contains("--prompt") ? std::optional(args.at("--prompt")) : std::nullopt,
                get("--system", engine::qwen_default_system), count, cached, json_output);
            return 0;
        }
        if (ids.empty()) throw std::invalid_argument("empty prompts are unsupported; use an explicit end-of-text token");
        if (command == "logits") {
            if (!args.contains("--output")) throw std::invalid_argument("--output is required for logits");
            const bool all = get("--all", "false") == "true";
            const auto chunk = number(get("--chunk-size", std::to_string(ids.size())));
            if (!chunk || (args.contains("--chunk-size") && !cached)) throw std::invalid_argument("positive chunk-size requires caching");
            const auto start = cli::Clock::now();
            std::vector<float> values;
            auto cache = model.make_cache();
            if (!cached) values = model.logits(ids, all);
            else for (std::size_t offset = 0; offset < ids.size();) {
                const auto n = std::min(chunk, ids.size() - offset);
                auto result = model.logits_cached(std::span<const int>(ids).subspan(offset, n), cache, all);
                if (all) values.insert(values.end(), result.begin(), result.end());
                else values = std::move(result);
                offset += n;
            }
            const double forward_ms = cli::milliseconds(start);
            std::ofstream output(args.at("--output"), std::ios::binary);
            output.write(reinterpret_cast<const char*>(values.data()), static_cast<std::streamsize>(values.size() * sizeof(float)));
            if (!output) throw std::runtime_error("cannot write logits file");
            std::cout << nlohmann::json{{"ids", ids}, {"rows", all ? ids.size() : 1}, {"vocab", model.vocab()},
                {"load_ms", load_ms}, {"forward_ms", forward_ms}}.dump() << '\n';
            return 0;
        }
        const bool benchmark = command == "bench";
        if (ids.size() > model.positions() || count > model.positions() - ids.size()) throw std::invalid_argument("prompt plus generation exceeds the model context capacity");
        const auto repeats = benchmark ? number(get("--repeat", "3")) : 1;
        const auto warmups = benchmark ? number(get("--warmup", "1")) : 0;
        if (!repeats || repeats > 1000 || warmups > 100 || (benchmark && !count)) throw std::invalid_argument("invalid benchmark repeat/warmup/output count");
        for (std::size_t i = 0; i < warmups; ++i) (void)model.logits(ids);
        nlohmann::json samples = nlohmann::json::array();
        for (std::size_t r = 0; r < repeats; ++r) {
            auto context = ids;
            auto cache = model.make_cache();
            samples.push_back(cli::generate(model, tokenizer, context, cache, sampler, count, cached, benchmark, !benchmark && !json_output));
        }
        if (json_output || benchmark) std::cout << nlohmann::json{{"prompt_ids", ids}, {"load_ms", load_ms},
            {"warmups", warmups}, {"repeats", repeats}, {"backend", model.backend() == "cpu" ? "naive_cpu" : "metal"}, {"precision", model.precision()},
            {"checkpoint_precision", std::string(model.precision()) == "F32" ? (model.is_qwen() ? "BF16" : "F32") : model.precision()},
            {"activation_and_cache_precision", "F32"}, {"reduction_precision", model.backend() == "cpu" ? "F64" : "F32"},
            {"kv_cache", cached}, {"context_capacity", model.positions()}, {"seed", seed},
            {"sampling", {{"temperature", sampling.temperature}, {"top_k", sampling.top_k}, {"top_p", sampling.top_p}}},
            {"peak_rss_bytes", peak_rss_bytes()}, {"peak_physical_footprint_bytes", engine::memory_use().peak_physical_footprint_bytes},
            {"peak_metal_allocated_bytes", model.peak_gpu_bytes()}, {"samples", samples}}.dump() << '\n';
        else std::cout << '\n';
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}
