#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#include "engine/metal/runtime.hpp"
#include "profile.hpp"
#include <algorithm>
#include <limits>
#include <stdexcept>

namespace engine::metal {
namespace {
std::string error_text(NS::Error* error) {
    return error ? error->localizedDescription()->utf8String() : "no error detail";
}
}
std::size_t product(std::size_t a, std::size_t b) {
    if (a && b > std::numeric_limits<std::size_t>::max() / a) throw std::invalid_argument("Metal size overflow");
    return a * b;
}
std::uint32_t u32(std::size_t value) {
    if (value > std::numeric_limits<std::uint32_t>::max()) throw std::invalid_argument("Metal dimension exceeds uint32");
    return static_cast<std::uint32_t>(value);
}
Buffer::Buffer(MTL::Device* device, std::size_t count, bool shared) : count_(count) {
    const auto bytes = product(count, sizeof(float));
    if (!bytes || bytes > device->maxBufferLength()) throw std::invalid_argument("invalid Metal buffer size");
    buffer_ = NS::TransferPtr(device->newBuffer(bytes, shared ? MTL::ResourceStorageModeShared : MTL::ResourceStorageModePrivate));
    if (!buffer_) throw std::runtime_error("Metal buffer allocation failed");
}
std::span<float> Buffer::host() const {
    if (!buffer_ || buffer_->storageMode() != MTL::StorageModeShared) throw std::logic_error("buffer is not CPU accessible");
    return {static_cast<float*>(buffer_->contents()), count_};
}
Runtime::Runtime() {
    auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    device_ = NS::TransferPtr(MTL::CreateSystemDefaultDevice());
    if (!device_) throw std::runtime_error("Metal GPU unavailable: MTLCreateSystemDefaultDevice returned null (no CPU fallback)");
    if (!device_->hasUnifiedMemory()) throw std::runtime_error("Metal backend requires Apple unified memory");
    queue_ = NS::TransferPtr(device_->newCommandQueue());
    if (!queue_) throw std::runtime_error("cannot create Metal command queue");
    NS::Error* error = nullptr;
    auto library = NS::TransferPtr(device_->newLibrary(NS::String::string(ENGINE_METALLIB_PATH, NS::UTF8StringEncoding), &error));
    if (!library) throw std::runtime_error("cannot load Metal library: " + error_text(error));
    for (const auto* name : {"embedding", "matvec", "matmul", "rmsnorm", "softmax_rows", "rope", "kv_append",
                            "attention_scores", "attention_values", "swiglu", "residual_add",
                            "embedding_f16", "embedding_q4", "matvec_f16", "matvec_q4", "matvec_block_q4", "matmul_f16", "matmul_q4"}) {
        auto function = NS::TransferPtr(library->newFunction(NS::String::string(name, NS::UTF8StringEncoding)));
        if (!function) throw std::runtime_error(std::string("missing Metal kernel: ") + name);
        auto pipeline = NS::TransferPtr(device_->newComputePipelineState(function.get(), &error));
        if (!pipeline) throw std::runtime_error(std::string("Metal pipeline ") + name + ": " + error_text(error));
        if (pipeline->threadExecutionWidth() != 32 || pipeline->maxTotalThreadsPerThreadgroup() < 256)
            throw std::runtime_error("Metal kernel requires 32-lane SIMD groups and 256-thread groups");
        pipelines_.emplace(name, std::move(pipeline));
    }
}
MTL::ComputePipelineState* Runtime::pipeline(const std::string& name) const { return pipelines_.at(name).get(); }
Buffer Runtime::buffer(std::size_t count, bool shared) const {
    Buffer result(device(), count, shared);
    // Sample before any replaced buffer is released, including KV growth's
    // brief overlap of old and new allocations.
    peak_allocated_ = std::max(peak_allocated_, static_cast<std::size_t>(device()->currentAllocatedSize()));
    return result;
}
Buffer Runtime::upload(FloatView values) const {
    auto result = buffer(values.size());
    const auto target = result.host();
    for (std::size_t i = 0; i < values.size(); ++i) target[i] = values[i];
    return result;
}
std::string Runtime::name() const { return device_->name()->utf8String(); }
void Runtime::start_capture(const std::filesystem::path& path) const {
    auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    auto* manager = MTL::CaptureManager::sharedCaptureManager();
    if (!manager->supportsDestination(MTL::CaptureDestinationGPUTraceDocument))
        throw std::runtime_error("GPU capture unavailable; launch with MTL_CAPTURE_ENABLED=1");
    auto descriptor = NS::TransferPtr(MTL::CaptureDescriptor::alloc()->init());
    descriptor->setCaptureObject(queue());
    descriptor->setDestination(MTL::CaptureDestinationGPUTraceDocument);
    descriptor->setOutputURL(NS::URL::fileURLWithPath(NS::String::string(path.c_str(), NS::UTF8StringEncoding)));
    NS::Error* error = nullptr;
    if (!manager->startCapture(descriptor.get(), &error)) throw std::runtime_error("Metal capture failed: " + error_text(error));
}
void Runtime::stop_capture() const { MTL::CaptureManager::sharedCaptureManager()->stopCapture(); }
Batch::Batch(const Runtime& runtime, const std::filesystem::path& profile_path) : runtime_(runtime), pool_(NS::TransferPtr(NS::AutoreleasePool::alloc()->init())),
    command_(NS::RetainPtr(runtime.queue()->commandBuffer())) {
    if (!command_) throw std::runtime_error("cannot create Metal command buffer");
    if (!profile_path.empty()) profiler_ = std::make_unique<DispatchProfiler>(runtime.device(), profile_path);
}
Batch::~Batch() { if (encoder_) encoder_->endEncoding(); }
void Batch::copy(const Buffer& source, const Buffer& target, std::size_t count) {
    if (finished_ || count > source.size() || count > target.size()) throw std::invalid_argument("invalid Metal copy");
    if (encoder_) { encoder_->endEncoding(); encoder_ = nullptr; }
    auto* blit = command_->blitCommandEncoder();
    if (!blit) throw std::runtime_error("cannot create Metal blit encoder");
    blit->copyFromBuffer(source.get(), 0, target.get(), 0, product(count, sizeof(float)));
    blit->endEncoding();
    if (profiler_) {
        profiler_->record("kv_growth_copy", nullptr, 0, {count, 1, 1}, {1, 1, 1}, submit());
        command_ = NS::RetainPtr(runtime_.queue()->commandBuffer());
    }
}
void Batch::dispatch(const char* kernel, std::span<const Buffer> buffers, const void* params,
                     std::size_t bytes, MTL::Size groups, MTL::Size threads) {
    if (finished_) throw std::logic_error("Metal batch already completed");
    if (!encoder_) encoder_ = command_->computeCommandEncoder(MTL::DispatchTypeSerial);
    if (!encoder_) throw std::runtime_error("cannot create Metal compute encoder");
    encoder_->setComputePipelineState(runtime_.pipeline(kernel));
    encoder_->setLabel(NS::String::string(kernel, NS::UTF8StringEncoding));
    for (std::size_t i = 0; i < buffers.size(); ++i) encoder_->setBuffer(buffers[i].get(), 0, i);
    encoder_->setBytes(params, bytes, buffers.size());
    encoder_->dispatchThreadgroups(groups, threads);
    if (profiler_) {
        encoder_->endEncoding(); encoder_ = nullptr;
        profiler_->record(kernel, params, bytes, groups, threads, submit());
        command_ = NS::RetainPtr(runtime_.queue()->commandBuffer());
    }
}
double Batch::finish() {
    if (finished_) throw std::logic_error("Metal batch already completed");
    if (encoder_) { encoder_->endEncoding(); encoder_ = nullptr; }
    finished_ = true;
    return profiler_ ? profiler_->complete() : submit();
}
double Batch::submit() {
    if (!command_) throw std::runtime_error("cannot create Metal command buffer");
    command_->commit();
    command_->waitUntilCompleted();
    if (command_->status() != MTL::CommandBufferStatusCompleted)
        throw std::runtime_error("Metal execution failed: " + error_text(command_->error()));
    const double gpu_ms = 1000 * (command_->GPUEndTime() - command_->GPUStartTime());
    return gpu_ms;
}
}
