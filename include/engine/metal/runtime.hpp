#pragma once
#include "engine/float_view.hpp"
#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include <filesystem>
#include <map>
#include <memory>
#include <span>
#include <string>

namespace engine::metal {
class DispatchProfiler;
// Metal owns these allocations. Shared storage is directly addressable by CPU/GPU;
// private storage is used for the persistent KV cache and never read by the CPU.
class Buffer {
public:
    Buffer() = default;
    Buffer(MTL::Device* device, std::size_t count, bool shared = true);
    MTL::Buffer* get() const { return buffer_.get(); }
    std::size_t size() const { return count_; }
    std::span<float> host() const;
private:
    NS::SharedPtr<MTL::Buffer> buffer_;
    std::size_t count_ = 0;
};
class Runtime {
public:
    Runtime();
    MTL::Device* device() const { return device_.get(); }
    MTL::CommandQueue* queue() const { return queue_.get(); }
    MTL::ComputePipelineState* pipeline(const std::string& name) const;
    Buffer buffer(std::size_t count, bool shared = true) const;
    std::size_t peak_allocated_bytes() const { return peak_allocated_; }
    Buffer upload(FloatView values) const;
    std::string name() const;
    void start_capture(const std::filesystem::path& path) const;
    void stop_capture() const;
private:
    NS::SharedPtr<MTL::Device> device_;
    NS::SharedPtr<MTL::CommandQueue> queue_;
    std::map<std::string, NS::SharedPtr<MTL::ComputePipelineState>> pipelines_;
    mutable std::size_t peak_allocated_ = 0;
};
// One batch per forward pass. Dispatches are ordered; completion is the CPU/GPU
// ownership boundary. GPU timestamps are useful only after waitUntilCompleted.
class Batch {
public:
    explicit Batch(const Runtime& runtime, const std::filesystem::path& profile_path = {});
    ~Batch();
    Batch(const Batch&) = delete;
    Batch& operator=(const Batch&) = delete;
    void copy(const Buffer& source, const Buffer& target, std::size_t count);
    void dispatch(const char* kernel, std::span<const Buffer> buffers, const void* params,
                  std::size_t parameter_bytes, MTL::Size groups, MTL::Size threads);
    double finish(); // GPU command-buffer execution milliseconds, excludes CPU submit/wait.
private:
    double submit();
    const Runtime& runtime_;
    NS::SharedPtr<NS::AutoreleasePool> pool_;
    NS::SharedPtr<MTL::CommandBuffer> command_;
    MTL::ComputeCommandEncoder* encoder_ = nullptr;
    std::unique_ptr<DispatchProfiler> profiler_;
    bool finished_ = false;
};
std::size_t product(std::size_t a, std::size_t b);
std::uint32_t u32(std::size_t value);
}
