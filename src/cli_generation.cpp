#include "cli.hpp"
#include "engine/chat.hpp"
#include <iostream>
#include <unistd.h>
namespace cli {
bool is_eos(const engine::Tokenizer& tokenizer, int id) {
    return id == tokenizer.eos() || (tokenizer.is_qwen() && id == tokenizer.special_id("<|endoftext|>"));
}
nlohmann::json generate(const engine::CpuModel& model, const engine::Tokenizer& tokenizer,
        std::vector<int>& context, engine::KVCache& cache, engine::Sampler& sampler,
        std::size_t count, bool cached, bool fixed_length, bool stream) {
    if (context.empty() || context.size() > model.positions() || count > model.positions() - context.size())
        throw std::invalid_argument("prompt plus generation exceeds the model context capacity or is empty");
    std::vector<int> generated;
    std::vector<double> steps;
    const auto start = Clock::now();
    for (std::size_t i = 0; i < count; ++i) {
        const auto step_start = Clock::now();
        const auto logits = cached ? model.logits_cached(std::span<const int>(context).subspan(cache.size()), cache) : model.logits(context);
        // Qwen pads its embedding matrix beyond the tokenizer vocabulary. Those
        // unnamed rows have no text representation and are excluded from sampling.
        const int next = sampler.sample(std::span<const float>(logits).first(tokenizer.size()));
        steps.push_back(milliseconds(step_start));
        generated.push_back(next); context.push_back(next);
        if (stream && !is_eos(tokenizer, next)) {
            const int token[] = {next};
            std::cout << tokenizer.decode(token) << std::flush;
        }
        if (!fixed_length && is_eos(tokenizer, next)) break;
    }
    const double elapsed = milliseconds(start);
    double decode_ms = 0;
    for (std::size_t i = 1; i < steps.size(); ++i) decode_ms += steps[i];
    return {{"generated_ids", generated}, {"step_ms", steps}, {"elapsed_ms", elapsed},
        {"first_token_ms", steps.empty() ? 0 : steps.front()}, {"decode_ms", decode_ms},
        {"tokens_per_second", elapsed > 0 ? 1000.0 * static_cast<double>(generated.size()) / elapsed : 0},
        {"cache_tokens", cache.size()}, {"cache_logical_bytes", cache.bytes()}};
}
void chat(const engine::CpuModel& model, const engine::Tokenizer& tokenizer, engine::Sampler& sampler,
        const std::optional<std::string>& prompt, const std::string& system,
        std::size_t count, bool cached, bool json_output) {
    if (!model.is_qwen() || !tokenizer.is_qwen()) throw std::invalid_argument("chat requires a Qwen2 model and tokenizer");
    auto cache = model.make_cache();
    std::vector<int> history;
    const bool interactive = !prompt.has_value();
    const bool terminal = interactive && isatty(STDIN_FILENO) && !json_output;
    if (terminal) std::cout << "Qwen CPU chat. /reset clears history; /exit quits.\n";
    for (;;) {
        std::string line;
        if (prompt) line = *prompt;
        else {
            if (terminal) std::cout << "You: " << std::flush;
            if (!std::getline(std::cin, line) || line == "/exit") break;
            if (line == "/reset") { cache.clear(); history.clear(); continue; }
        }
        std::vector<engine::ChatMessage> messages;
        if (history.empty()) messages.push_back({"system", system});
        messages.push_back({"user", line});
        auto suffix = engine::qwen_chat_prompt(tokenizer, messages, true, false);
        auto context = history;
        context.insert(context.end(), suffix.begin(), suffix.end());
        if (context.size() > model.positions() || count > model.positions() - context.size()) {
            if (!interactive) throw std::invalid_argument("chat turn exceeds context capacity");
            std::cerr << "error: chat turn exceeds context capacity; use /reset or a shorter message\n";
            continue;
        }
        const auto input_ids = context;
        if (terminal) std::cout << "Assistant: " << std::flush;
        const auto result = generate(model, tokenizer, context, cache, sampler, count, cached, false, !json_output);
        if (json_output) std::cout << nlohmann::json{{"prompt_ids", input_ids}, {"sample", result}}.dump() << '\n';
        else std::cout << '\n';
        // The sampled last token has not entered the cache yet. Canonicalize its
        // stop marker, or explicitly close a response truncated by the token cap.
        if (!result.at("generated_ids").empty() && is_eos(tokenizer, context.back())) context.back() = tokenizer.eos();
        else context.push_back(tokenizer.eos());
        const auto newline = tokenizer.encode("\n", false);
        context.insert(context.end(), newline.begin(), newline.end());
        history = std::move(context);
        if (!interactive) break;
    }
}
}
