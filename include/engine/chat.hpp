#pragma once
#include "engine/tokenizer.hpp"
#include <string>
#include <vector>
namespace engine {
struct ChatMessage { std::string role, content; };
inline constexpr const char* qwen_default_system = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.";
std::vector<int> qwen_chat_prompt(const Tokenizer& tokenizer, const std::vector<ChatMessage>& messages,
    bool add_generation_prompt = true, bool include_default_system = true);
}
