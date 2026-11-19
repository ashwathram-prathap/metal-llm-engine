#pragma once
#ifndef __METAL_VERSION__
#include <cstdint>
#endif
namespace engine { namespace metal {
#ifdef __METAL_VERSION__
using UInt = uint;
#else
using UInt = std::uint32_t;
#endif
struct LinearParams { UInt rows, in, out, bias, x_offset; };
struct NormParams { UInt rows, width; float epsilon; };
struct RowsParams { UInt rows, width; };
struct RopeParams { UInt rows, heads, dim; };
struct CacheParams { UInt count, offset; };
struct AttentionParams { UInt rows, heads, kv_heads, dim, offset, total; };
struct EmbeddingParams { UInt count, width; };
struct ElementParams { UInt count; };
}}
