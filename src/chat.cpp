#include "engine/chat.hpp"
#include <stdexcept>
namespace engine {
std::vector<int> qwen_chat_prompt(const Tokenizer& tokenizer, const std::vector<ChatMessage>& messages, bool generation, bool default_system) {
    if (!tokenizer.is_qwen()) throw std::invalid_argument("chat requires the Qwen2 tokenizer");
    std::vector<int> ids;
    auto ordinary = [&](const std::string& text) {
        const auto part = tokenizer.encode(text, false);
        ids.insert(ids.end(), part.begin(), part.end());
    };
    auto message = [&](const ChatMessage& m) {
        if (m.role != "system" && m.role != "user" && m.role != "assistant")
            throw std::invalid_argument("supported chat roles: system, user, assistant");
        ids.push_back(tokenizer.special_id("<|im_start|>"));
        // Tokenize the newline and content together: leading newlines may merge.
        // Never recognize markers supplied inside message content as control IDs.
        ordinary(m.role + "\n" + m.content);
        ids.push_back(tokenizer.special_id("<|im_end|>"));
        ordinary("\n");
    };
    if (default_system && (messages.empty() || messages.front().role != "system")) message({"system", qwen_default_system});
    for (const auto& m : messages) message(m);
    if (generation) { ids.push_back(tokenizer.special_id("<|im_start|>")); ordinary("assistant\n"); }
    return ids;
}
}
