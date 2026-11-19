// Normal binary16 values convert exactly in hardware. Decode subnormals with
// integer operations to avoid a GPU half arithmetic flush-to-zero policy.
inline float stored_half(device const uchar* bytes, uint index) {
    // Metal buffer bases and every 18-byte Q4 block are two-byte aligned.
    const ushort raw = reinterpret_cast<device const ushort*>(bytes)[index];
    const uint h = raw;
    const uint sign = (h & 32768u) << 16, e = (h >> 10) & 31u, m = h & 1023u;
    if (e > 0 && e < 31) return float(as_type<half>(raw));
    if (e == 31) return as_type<float>(sign | 0x7f800000u | (m << 13));
    if (!m) return as_type<float>(sign);
    const uint highest = 31u - clz(m);
    return as_type<float>(sign | ((highest + 103u) << 23) | ((m << (23u - highest)) & 0x7fffffu));
}
template<bool Q4> inline float stored_weight(device const uchar* w, uint row, uint column, uint width) {
    // Linear kernels already know both coordinates. Recovering them from a
    // flattened index would add expensive integer division to every weight load.
    if (!Q4) return stored_half(w, row * width + column);
    const uint block = (row * ((width + 31) / 32) + column / 32) * 18;
    const uint packed = w[block + 2 + column % 16];
    const uint code = (packed >> ((column % 32 >= 16) ? 4u : 0u)) & 15u;
    return float(int(code) - 8) * stored_half(w + block, 0);
}
template<bool Q4> inline void weight_matvec_body(device const float* x, device const uchar* w,
    device const float* bias, device float* y, constant LinearParams& p, uint group, uint tid, uint lane) {
    const uint out = group * 4 + tid / 32;
    float sum = 0;
    if (out < p.out) for (uint i = lane; i < p.in; i += 32)
        sum += x[p.x_offset + i] * stored_weight<Q4>(w, out, i, p.in);
    sum = simd_sum(sum);
    if (out < p.out && lane == 0) y[out] = sum + (p.bias ? bias[out] : 0.0f);
}
template<bool Q4> inline void packed_matrix(device const float* x, device const uchar* w,
    device const float* bias, device float* y, constant LinearParams& p, uint2 block, uint2 tid,
    threadgroup float* a, threadgroup float* b) {
    const uint row = block.y * 16 + tid.y, col = block.x * 16 + tid.x;
    float sum = 0;
    for (uint k = 0; k < p.in; k += 16) {
        a[tid.y * 16 + tid.x] = row < p.rows && k + tid.x < p.in ? x[p.x_offset + row * p.in + k + tid.x] : 0.0f;
        b[tid.y * 16 + tid.x] = col < p.out && k + tid.y < p.in ? stored_weight<Q4>(w, col, k + tid.y, p.in) : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; i < 16; ++i) sum += a[tid.y * 16 + i] * b[i * 16 + tid.x];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row < p.rows && col < p.out) y[row * p.out + col] = sum + (p.bias ? bias[col] : 0.0f);
}
// Each entry specializes the decode policy at compile time. There is no
// per-element format branch or persistent dequantized matrix allocation.
#define PACKED_VEC(NAME, Q4) \
kernel void NAME(device const float* x [[buffer(0)]], device const uchar* w [[buffer(1)]], \
    device const float* bias [[buffer(2)]], device float* y [[buffer(3)]], constant LinearParams& p [[buffer(4)]], \
    uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    weight_matvec_body<Q4>(x, w, bias, y, p, group, tid, lane); \
}
#define PACKED_MATRIX(NAME, Q4) \
kernel void NAME(device const float* x [[buffer(0)]], device const uchar* w [[buffer(1)]], \
    device const float* bias [[buffer(2)]], device float* y [[buffer(3)]], constant LinearParams& p [[buffer(4)]], \
    uint2 block [[threadgroup_position_in_grid]], uint2 tid [[thread_position_in_threadgroup]]) { \
    threadgroup float a[256], b[256]; \
    packed_matrix<Q4>(x, w, bias, y, p, block, tid, a, b); \
}
#define PACKED_EMBED(NAME, Q4) \
kernel void NAME(device const uchar* w [[buffer(0)]], device const int* ids [[buffer(1)]], device float* x [[buffer(2)]], \
    constant EmbeddingParams& p [[buffer(3)]], uint i [[thread_position_in_grid]]) { \
    if (i < p.count) x[i] = stored_weight<Q4>(w, uint(ids[i / p.width]), i % p.width, p.width); \
}
PACKED_VEC(matvec_f16, false)
PACKED_VEC(matvec_q4, true)

// Eight lanes split a 32-weight block; a SIMD group advances four blocks at a
// time. Each lane loads two code bytes once and uses both nibbles in registers.
// Adjacent output rows reuse the same input fragment. Full blocks only: the
// original scalar kernel retains the padded/partial-row behavior.
kernel void matvec_block_q4(device const float* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const float* bias [[buffer(2)]], device float* y [[buffer(3)]], constant LinearParams& p [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint first_row = (group * q4_simd_groups + tid / 32) * q4_rows_per_simd;
    const uint blocks = p.in / 32, pair = (lane % 8) * 2;
    float4 sums[q4_rows_per_simd];
    for (uint row = 0; row < q4_rows_per_simd; ++row) sums[row] = float4(0);
    if (first_row < p.out) for (uint block = lane / 8; block < blocks; block += 4) {
        const uint column = p.x_offset + block * 32 + pair;
        // packed_float2 needs only float alignment, including odd input offsets.
        const float2 low = *reinterpret_cast<device const packed_float2*>(x + column);
        const float2 high = *reinterpret_cast<device const packed_float2*>(x + column + 16);
        const float4 input(low, high);
        for (uint row = 0; row < q4_rows_per_simd; ++row) if (first_row + row < p.out) {
            device const uchar* packed = w + ((first_row + row) * blocks + block) * 18;
            // Every block/pair is two-byte aligned, but not necessarily four-byte
            // aligned: a uint load would be invalid for alternate 18-byte blocks.
            const uint codes = reinterpret_cast<device const ushort*>(packed + 2)[pair / 2];
            const float scale = stored_half(packed, 0);
            const float4 weight = (float4(uint4(codes & 15u, (codes >> 8) & 15u,
                (codes >> 4) & 15u, (codes >> 12) & 15u)) - 8.0f) * scale;
            // Keep per-weight F32 reconstruction before multiplying by x. Moving
            // the scale outside the dot would change its rounding semantics.
            sums[row] += input * weight;
        }
    }
    for (uint row = 0; row < q4_rows_per_simd; ++row) {
        const float4 sum = sums[row];
        const float value = simd_sum((sum.x + sum.y) + (sum.z + sum.w));
        const uint out = first_row + row;
        if (out < p.out && lane == 0) y[out] = value + (p.bias ? bias[out] : 0.0f);
    }
}
PACKED_MATRIX(matmul_f16, false)
PACKED_MATRIX(matmul_q4, true)
PACKED_EMBED(embedding_f16, false)
PACKED_EMBED(embedding_q4, true)
