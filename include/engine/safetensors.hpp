#pragma once
#include "engine/float_view.hpp"
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace engine {
struct TensorView {
    std::vector<std::size_t> shape;
    FloatView values;
};
// Optional storage supplied by a backend. The owner keeps the writable span alive.
// BF16 is expanded directly into it, avoiding an intermediate weight-sized copy.
struct TensorAllocation {
    std::shared_ptr<void> owner;
    std::span<float> values;
};
using TensorAllocator = std::function<TensorAllocation(const std::string&, std::size_t)>;
struct PackedAllocation { std::shared_ptr<void> owner; std::span<std::byte> bytes; };
using PackedAllocator = std::function<PackedAllocation(const std::string&, WeightStorage, std::size_t)>;

// Views borrow either the F32 mapping or owned BF16-to-F32 expansion buffers.
// The SafeTensors owner must outlive every view.
class SafeTensors {
public:
    explicit SafeTensors(const std::filesystem::path& path, TensorAllocator allocate = {}, PackedAllocator packed = {});
    ~SafeTensors();
    SafeTensors(const SafeTensors&) = delete;
    SafeTensors& operator=(const SafeTensors&) = delete;
    const TensorView& at(const std::string& name) const;
    const std::unordered_map<std::string, TensorView>& tensors() const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
