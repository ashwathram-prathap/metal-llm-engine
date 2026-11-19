#pragma once
#include "engine/quant.hpp"
#include <cstddef>
#include <cstring>
#include <span>
#include <vector>

namespace engine {
// Safetensors headers need not align the payload. memcpy avoids both alignment
// and object-lifetime assumptions; compilers lower a fixed-size load directly.
class FloatView {
public:
    FloatView(const std::byte* data, std::size_t size) : data_(data), size_(size) {}
    FloatView(std::span<const float> values)
        : FloatView(reinterpret_cast<const std::byte*>(values.data()), values.size()) {}
    FloatView(const std::vector<float>& values) : FloatView(std::span<const float>(values)) {}
    FloatView(const std::byte* data, std::size_t size, WeightStorage storage, std::size_t columns = 0)
        : data_(data), size_(size), storage_(storage), columns_(columns) {}
    float operator[](std::size_t index) const {
        if (storage_ == WeightStorage::f16) {
            std::uint16_t bits; std::memcpy(&bits, data_ + index * 2, 2); return half_to_float(bits);
        }
        if (storage_ == WeightStorage::q4_0) return q4_value(data_, index, columns_);
        float value;
        std::memcpy(&value, data_ + index * sizeof(float), sizeof(float));
        return value;
    }
    std::size_t size() const { return size_; }
    bool empty() const { return size_ == 0; }
    WeightStorage storage() const { return storage_; }
    const std::byte* data() const { return data_; }
private:
    const std::byte* data_;
    std::size_t size_;
    WeightStorage storage_ = WeightStorage::f32;
    std::size_t columns_ = 0;
};
}
