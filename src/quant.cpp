#include "engine/quant.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace engine {
float half_to_float(std::uint16_t bits) {
    const auto sign = static_cast<std::uint32_t>(bits & 0x8000U) << 16U;
    const auto exponent = (bits >> 10U) & 31U;
    const auto fraction = static_cast<std::uint32_t>(bits & 1023U);
    if (exponent == 31) return std::bit_cast<float>(sign | 0x7f800000U | (fraction << 13U));
    if (exponent) return std::bit_cast<float>(sign | ((exponent + 112U) << 23U) | (fraction << 13U));
    if (!fraction) return std::bit_cast<float>(sign);
    const auto highest = 31U - static_cast<unsigned>(std::countl_zero(fraction));
    return std::bit_cast<float>(sign | ((highest + 103U) << 23U) | ((fraction << (23U - highest)) & 0x7fffffU));
}
std::uint16_t float_to_half(float value) {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    const auto sign = (bits >> 16U) & 0x8000U;
    const auto exponent = (bits >> 23U) & 255U;
    auto fraction = bits & 0x7fffffU;
    if (exponent == 255) return static_cast<std::uint16_t>(sign | 0x7c00U | (fraction ? 0x200U : 0U));
    int target = static_cast<int>(exponent) - 112;
    if (target >= 31) return static_cast<std::uint16_t>(sign | 0x7c00U);
    if (target <= 0) {
        if (target < -10) return static_cast<std::uint16_t>(sign);
        fraction |= 0x800000U;
        const auto shift = static_cast<unsigned>(14 - target);
        auto rounded = fraction >> shift;
        const auto remainder = fraction & ((1U << shift) - 1U), halfway = 1U << (shift - 1U);
        if (remainder > halfway || (remainder == halfway && (rounded & 1U))) ++rounded;
        return static_cast<std::uint16_t>(sign | rounded);
    }
    fraction += 0xfffU + ((fraction >> 13U) & 1U);
    if (fraction & 0x800000U) { fraction = 0; ++target; }
    return static_cast<std::uint16_t>(sign | (static_cast<unsigned>(target) << 10U) | (fraction >> 13U));
}
std::size_t q4_row_bytes(std::size_t columns) {
    if (!columns || columns > std::numeric_limits<std::size_t>::max() - 31)
        throw std::invalid_argument("invalid Q4 row width");
    const auto blocks = (columns + 31) / 32;
    if (blocks > std::numeric_limits<std::size_t>::max() / 18) throw std::invalid_argument("Q4 row overflow");
    return blocks * 18;
}
void quantize_q4_row(std::span<const float> row, std::span<std::byte> output) {
    if (output.size() != q4_row_bytes(row.size())) throw std::invalid_argument("Q4 output size mismatch");
    for (std::size_t start = 0; start < row.size(); start += 32) {
        float endpoint = 0;
        const auto count = std::min(std::size_t{32}, row.size() - start);
        for (std::size_t i = 0; i < count; ++i) {
            const float value = row[start + i];
            if (!std::isfinite(value)) throw std::invalid_argument("nonfinite quantization input");
            if (std::abs(value) > std::abs(endpoint)) endpoint = value;
        }
        const float scale = endpoint / -8.F;
        const auto stored = float_to_half(scale);
        if (!std::isfinite(half_to_float(stored))) throw std::invalid_argument("Q4 scale exceeds binary16 range");
        auto* block = output.data() + (start / 32) * 18;
        std::memcpy(block, &stored, 2);
        const float inverse = scale != 0 ? 1.F / scale : 0;
        auto code = [&](std::size_t i) {
            if (i >= count || scale == 0) return 8U;
            const float shifted = (std::isfinite(inverse) ? row[start + i] * inverse : row[start + i] / scale) + 8.5F;
            return static_cast<unsigned>(std::clamp(shifted, 0.F, 15.F));
        };
        for (std::size_t i = 0; i < 16; ++i) block[2 + i] = static_cast<std::byte>(code(i) | (code(i + 16) << 4U));
    }
}
float q4_value(const std::byte* data, std::size_t index, std::size_t columns) {
    const auto row = index / columns, column = index % columns;
    const auto* block = data + row * ((columns + 31) / 32) * 18 + (column / 32) * 18;
    std::uint16_t scale; std::memcpy(&scale, block, 2);
    const auto packed = std::to_integer<unsigned>(block[2 + column % 16]);
    const auto code = (packed >> ((column % 32 >= 16) ? 4U : 0U)) & 15U;
    return static_cast<float>(static_cast<int>(code) - 8) * half_to_float(scale);
}
const char* storage_name(WeightStorage storage) {
    switch (storage) { case WeightStorage::f32: return "F32"; case WeightStorage::f16: return "F16"; case WeightStorage::q4_0: return "Q4_0"; }
    throw std::invalid_argument("unknown weight storage");
}
}
