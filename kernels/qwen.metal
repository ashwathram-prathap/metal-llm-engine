#include <metal_stdlib>
#include "engine/metal/params.h"
using namespace metal;
using namespace engine::metal;
#include "packed.metal"

// No fast-math or implicit multiply-add contraction. F32 reductions are explicit;
// the unchanged CPU implementation uses F64 and is the independent oracle.
kernel void embedding(device const float* weights [[buffer(0)]], device const int* ids [[buffer(1)]],
                      device float* x [[buffer(2)]], constant EmbeddingParams& p [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i < p.count) x[i] = weights[uint(ids[i / p.width]) * p.width + i % p.width];
}
kernel void matvec(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                   device const float* bias [[buffer(2)]], device float* y [[buffer(3)]],
                   constant LinearParams& p [[buffer(4)]], uint group [[threadgroup_position_in_grid]],
                   uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint out = group * 4 + tid / 32;
    float sum = 0;
    if (out < p.out) for (uint i = lane; i < p.in; i += 32) sum += x[p.x_offset + i] * w[out * p.in + i];
    sum = simd_sum(sum);
    if (out < p.out && lane == 0) y[out] = sum + (p.bias ? bias[out] : 0.0f);
}
kernel void matmul(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                   device const float* bias [[buffer(2)]], device float* y [[buffer(3)]],
                   constant LinearParams& p [[buffer(4)]], uint2 block [[threadgroup_position_in_grid]],
                   uint2 tid [[thread_position_in_threadgroup]]) {
    threadgroup float a[16][16], b[16][16];
    const uint row = block.y * 16 + tid.y, col = block.x * 16 + tid.x;
    float sum = 0;
    for (uint k = 0; k < p.in; k += 16) {
        a[tid.y][tid.x] = row < p.rows && k + tid.x < p.in ? x[p.x_offset + row * p.in + k + tid.x] : 0.0f;
        b[tid.y][tid.x] = col < p.out && k + tid.y < p.in ? w[col * p.in + k + tid.y] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; i < 16; ++i) sum += a[tid.y][i] * b[i][tid.x];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row < p.rows && col < p.out) y[row * p.out + col] = sum + (p.bias ? bias[col] : 0.0f);
}
// All 256 threads participate in barriers, even for widths smaller than a group.
inline float sum256(float value, threadgroup float* scratch, uint tid) {
    scratch[tid] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128; stride; stride /= 2) {
        if (tid < stride) scratch[tid] += scratch[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return scratch[0];
}
inline float max256(float value, threadgroup float* scratch, uint tid) {
    scratch[tid] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128; stride; stride /= 2) {
        if (tid < stride) scratch[tid] = max(scratch[tid], scratch[tid + stride]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return scratch[0];
}
kernel void rmsnorm(device const float* x [[buffer(0)]], device const float* weight [[buffer(1)]],
                    device float* y [[buffer(2)]], constant NormParams& p [[buffer(3)]],
                    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float scratch[256];
    float sum = 0;
    for (uint d = tid; d < p.width; d += 256) { const float v = x[row * p.width + d]; sum += v * v; }
    const float inverse = 1.0f / sqrt(sum256(sum, scratch, tid) / float(p.width) + p.epsilon);
    for (uint d = tid; d < p.width; d += 256) y[row * p.width + d] = weight[d] * (x[row * p.width + d] * inverse);
}
kernel void softmax_rows(device float* x [[buffer(0)]], constant RowsParams& p [[buffer(1)]],
                         uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float scratch[256];
    const uint base = row * p.width;
    float maximum = -INFINITY;
    for (uint d = tid; d < p.width; d += 256) maximum = max(maximum, x[base + d]);
    maximum = max256(maximum, scratch, tid);
    // A second barrier protects readers of scratch[0] before the sum reuses it.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0;
    for (uint d = tid; d < p.width; d += 256) { const float value = exp(x[base + d] - maximum); x[base + d] = value; sum += value; }
    const float denominator = sum256(sum, scratch, tid);
    for (uint d = tid; d < p.width; d += 256) x[base + d] /= denominator;
}
kernel void rope(device float* x [[buffer(0)]], device const float* cos_sin [[buffer(1)]],
                 constant RopeParams& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    const uint half_dim = p.dim / 2;
    if (i >= p.rows * p.heads * half_dim) return;
    const uint d = i % half_dim, h = (i / half_dim) % p.heads, row = i / (half_dim * p.heads);
    // CPU and GPU libm differ at large positions. Read the CPU's exact F32
    // rotation values, shared by all query/key heads at this row.
    const float c = cos_sin[row * p.dim + d], s = cos_sin[row * p.dim + half_dim + d];
    const uint base = (row * p.heads + h) * p.dim + d;
    const float a = x[base], b = x[base + half_dim];
    x[base] = a * c - b * s; x[base + half_dim] = b * c + a * s;
}
kernel void kv_append(device const float* k [[buffer(0)]], device const float* v [[buffer(1)]],
                      device float* keys [[buffer(2)]], device float* values [[buffer(3)]],
                      constant CacheParams& p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i < p.count) { keys[p.offset + i] = k[i]; values[p.offset + i] = v[i]; }
}
kernel void attention_scores(device const float* q [[buffer(0)]], device const float* keys [[buffer(1)]],
                             device float* scores [[buffer(2)]], constant AttentionParams& p [[buffer(3)]],
                             uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    const uint i = group * 4 + tid / 32, count = p.rows * p.heads * p.total;
    const uint s = i % p.total, h = (i / p.total) % p.heads, row = i / (p.total * p.heads);
    float sum = 0;
    const bool visible = i < count && s <= p.offset + row;
    if (visible) for (uint d = lane; d < p.dim; d += 32)
        sum += q[(row * p.heads + h) * p.dim + d] * keys[(s * p.kv_heads + h / (p.heads / p.kv_heads)) * p.dim + d];
    sum = simd_sum(sum);
    if (i < count && lane == 0) scores[i] = visible ? sum * (1.0f / sqrt(float(p.dim))) : -INFINITY;
}
kernel void attention_values(device const float* scores [[buffer(0)]], device const float* values [[buffer(1)]],
                             device float* y [[buffer(2)]], constant AttentionParams& p [[buffer(3)]],
                             uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    const uint i = group * 4 + tid / 32, count = p.rows * p.heads * p.dim;
    const uint d = i % p.dim, h = (i / p.dim) % p.heads, row = i / (p.dim * p.heads);
    float sum = 0;
    if (i < count) for (uint s = lane; s <= p.offset + row; s += 32)
        sum += scores[(row * p.heads + h) * p.total + s] * values[(s * p.kv_heads + h / (p.heads / p.kv_heads)) * p.dim + d];
    sum = simd_sum(sum);
    if (i < count && lane == 0) y[i] = sum;
}
kernel void swiglu(device float* gate [[buffer(0)]], device const float* up [[buffer(1)]],
                   constant ElementParams& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < p.count) { const float g = gate[i]; gate[i] = (g / (1.0f + exp(-g))) * up[i]; }
}
kernel void residual_add(device float* x [[buffer(0)]], device const float* residual [[buffer(1)]],
                         constant ElementParams& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < p.count) x[i] += residual[i];
}
