#pragma once
#include "engine/model.hpp"
#include "engine/sampling.hpp"
#include "engine/tokenizer.hpp"
#include <chrono>
#include <nlohmann/json.hpp>
#include <optional>

namespace cli {
using Clock = std::chrono::steady_clock;
inline double milliseconds(Clock::time_point start) { return std::chrono::duration<double, std::milli>(Clock::now() - start).count(); }
bool is_eos(const engine::Tokenizer& tokenizer, int id);
nlohmann::json generate(const engine::CpuModel& model, const engine::Tokenizer& tokenizer,
    std::vector<int>& context, engine::KVCache& cache, engine::Sampler& sampler,
    std::size_t count, bool cached, bool fixed_length, bool stream);
void chat(const engine::CpuModel& model, const engine::Tokenizer& tokenizer, engine::Sampler& sampler,
    const std::optional<std::string>& prompt, const std::string& system,
    std::size_t count, bool cached, bool json_output);
}
