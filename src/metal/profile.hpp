#pragma once
#include <Metal/Metal.hpp>
#include <filesystem>
#include <nlohmann/json.hpp>

namespace engine::metal {
// Diagnostic only: isolate actual inference dispatches into command buffers.
// GPU timestamps exclude CPU waits; throughput must be measured without this.
class DispatchProfiler {
public:
    DispatchProfiler(MTL::Device* device, const std::filesystem::path& path);
    void record(const char* kernel, const void* params, std::size_t bytes,
        MTL::Size groups, MTL::Size threads, double gpu_ms);
    double complete();
private:
    std::filesystem::path path_;
    nlohmann::json report_;
    double total_ms_ = 0;
};
}
