#pragma once
#include <cstdint>
namespace engine {
struct MemoryUse { std::uint64_t peak_rss_bytes, physical_footprint_bytes, peak_physical_footprint_bytes; };
MemoryUse memory_use();
}
