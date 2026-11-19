#include "engine/memory.hpp"
#include <mach/mach.h>
#include <stdexcept>
#include <sys/resource.h>
namespace engine {
MemoryUse memory_use() {
    rusage usage{};
    task_vm_info_data_t info{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (getrusage(RUSAGE_SELF, &usage) != 0 || task_info(mach_task_self(), TASK_VM_INFO,
        reinterpret_cast<task_info_t>(&info), &count) != KERN_SUCCESS || info.ledger_phys_footprint_peak < 0)
        throw std::runtime_error("cannot query process memory high-water marks");
    return {static_cast<std::uint64_t>(usage.ru_maxrss), info.phys_footprint,
            static_cast<std::uint64_t>(info.ledger_phys_footprint_peak)};
}
}
