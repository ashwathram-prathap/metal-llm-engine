#pragma once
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
    float operator[](std::size_t index) const {
        float value;
        std::memcpy(&value, data_ + index * sizeof(float), sizeof(float));
        return value;
    }
    std::size_t size() const { return size_; }
    bool empty() const { return size_ == 0; }
private:
    const std::byte* data_;
    std::size_t size_;
};
}
