#pragma once
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace engine {
enum class WeightStorage { f32, f16, q4_0 };
inline constexpr std::size_t q4_group = 32, q4_block_bytes = 18;
float half_to_float(std::uint16_t bits);
std::uint16_t float_to_half(float value);
std::size_t q4_row_bytes(std::size_t columns);
// A signed scale selects the larger-magnitude endpoint of [-8,7]. Codes are
// rounded using the F32 scale; the stored scale is IEEE binary16, ties to even.
void quantize_q4_row(std::span<const float> row, std::span<std::byte> output);
float q4_value(const std::byte* data, std::size_t index, std::size_t columns);
const char* storage_name(WeightStorage storage);
}
