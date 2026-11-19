#include "profile.hpp"
#include "engine/metal/params.h"
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string_view>

namespace engine::metal {
DispatchProfiler::DispatchProfiler(MTL::Device* device, const std::filesystem::path& path) : path_(path),
    report_{{"device", device->name()->utf8String()},
        {"method", "Actual decode operations isolated into one command buffer each; GPUStartTime/GPUEndTime after completion"},
        {"limitation", "Serialization changes scheduling/cache residency and includes GPU command overhead. CPU submit/wait excluded. Payload bandwidth is not physical DRAM traffic."},
        {"dispatches", nlohmann::json::array()}} {}
void DispatchProfiler::record(const char* kernel, const void* params, std::size_t bytes,
    MTL::Size groups, MTL::Size threads, double gpu_ms) {
    if (!(gpu_ms > 0) || !std::isfinite(gpu_ms)) throw std::runtime_error("invalid GPU dispatch time");
    nlohmann::json record{{"kernel", kernel}, {"groups", {groups.width, groups.height, groups.depth}},
        {"threads", {threads.width, threads.height, threads.depth}}, {"gpu_ms", gpu_ms}};
    const std::string_view name(kernel);
    if (name.starts_with("matvec") || name.starts_with("matmul")) {
        if (bytes != sizeof(LinearParams)) throw std::runtime_error("profile linear ABI mismatch");
        LinearParams p; std::memcpy(&p, params, sizeof(p));
        const std::uint64_t weights = name.ends_with("q4") ? std::uint64_t{p.out} * ((p.in + 31) / 32) * 18
            : std::uint64_t{p.out} * p.in * (name.ends_with("f16") ? 2 : 4);
        record["linear"] = {{"rows", p.rows}, {"in", p.in}, {"out", p.out}, {"input_offset", p.x_offset},
            {"weight_bytes", weights}, {"input_bytes", std::uint64_t{p.rows} * p.in * 4},
            {"bias_bytes", p.bias ? std::uint64_t{p.out} * 4 : 0}, {"output_bytes", std::uint64_t{p.rows} * p.out * 4}};
    }
    total_ms_ += gpu_ms;
    report_["dispatches"].push_back(std::move(record));
}
double DispatchProfiler::complete() {
    report_["summed_dispatch_gpu_ms"] = total_ms_;
    std::ofstream out(path_); out << report_.dump(2) << '\n';
    if (!out) throw std::runtime_error("cannot write GPU dispatch profile");
    return total_ms_;
}
}
