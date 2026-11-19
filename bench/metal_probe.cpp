#include "engine/metal/runtime.hpp"
#include <iostream>
#include <nlohmann/json.hpp>
int main() {
    auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    auto device = NS::TransferPtr(MTL::CreateSystemDefaultDevice());
    auto all = NS::TransferPtr(MTL::CopyAllDevices());
    nlohmann::json report{{"default_device_available", bool(device)}, {"enumerated_devices", all ? all->count() : 0},
        {"passed", bool(device)}};
    if (device) {
        report["device"] = device->name()->utf8String(); report["unified_memory"] = device->hasUnifiedMemory();
        report["counter_sampling_stage"] = device->supportsCounterSampling(MTL::CounterSamplingPointAtStageBoundary);
        report["counter_sampling_dispatch"] = device->supportsCounterSampling(MTL::CounterSamplingPointAtDispatchBoundary);
    }
    else report["error"] = "No Metal GPU is exposed to this process; GPU tests/benchmarks cannot execute";
    std::cout << report.dump(2) << '\n';
    return device ? 0 : 1;
}
