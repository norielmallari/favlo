#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MPPTensorOpsMatMul2d.h>

using namespace metal;
using namespace mpp::tensor_ops;

using scales_plane = tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>;

// Left is [rows, K], right is [cols, K], both row-major. Destination is [rows, cols].
kernel void matmul_f16(
    device half* activation [[buffer(0)]],
    device half* weights [[buffer(1)]],
    device float* destination [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& cols [[buffer(4)]],
    constant uint& inner [[buffer(5)]],
    constant uint& out_stride [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    tensor<device half, dextents<int, 2>, tensor_inline> left(
        activation, dextents<int, 2>(int(inner), int(rows)), array<int, 2>{1, int(inner)});
    tensor<device half, dextents<int, 2>, tensor_inline> right(
        weights, dextents<int, 2>(int(inner), int(cols)), array<int, 2>{1, int(inner)});
    tensor<device float, dextents<int, 2>, tensor_inline> out(
        destination, dextents<int, 2>(int(cols), int(rows)), array<int, 2>{1, int(out_stride)});
    constexpr auto desc = matmul2d_descriptor(
        64, 64, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tile_left = left.slice(0, int(tgid.y) * 64);
    auto tile_right = right.slice(0, int(tgid.x) * 64);
    auto tile_out = out.slice(int(tgid.x) * 64, int(tgid.y) * 64);
    op.run(tile_left, tile_right, tile_out);
}

kernel void matmul_fp4(
    device half* activation [[buffer(0)]],
    device uchar* weights [[buffer(1)]],
    device uchar* scales [[buffer(2)]],
    device float* destination [[buffer(3)]],
    constant uint& rows [[buffer(4)]],
    constant uint& cols [[buffer(5)]],
    constant uint& inner [[buffer(6)]],
    constant uint& out_stride [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    tensor<device half, dextents<int, 2>, tensor_inline> left(
        activation, dextents<int, 2>(int(inner), int(rows)), array<int, 2>{1, int(inner)});
    tensor<device metal_fp4_e2m1_format, dextents<int, 2>, tensor_inline, scales_plane> right(
        weights,
        dextents<int, 2>(int(inner), int(cols)),
        array<int, 2>{1, int(inner)},
        scales_plane(scales));
    tensor<device float, dextents<int, 2>, tensor_inline> out(
        destination, dextents<int, 2>(int(cols), int(rows)), array<int, 2>{1, int(out_stride)});
    constexpr auto desc = matmul2d_descriptor(
        32, 128, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tile_left = left.slice(0, int(tgid.y) * 32);
    auto tile_right = right.slice(0, int(tgid.x) * 128);
    auto tile_out = out.slice(int(tgid.x) * 128, int(tgid.y) * 32);
    op.run(tile_left, tile_right, tile_out);
}

kernel void matmul_fp8(
    device half* activation [[buffer(0)]],
    device uchar* weights [[buffer(1)]],
    device uchar* scales [[buffer(2)]],
    device float* destination [[buffer(3)]],
    constant uint& rows [[buffer(4)]],
    constant uint& cols [[buffer(5)]],
    constant uint& inner [[buffer(6)]],
    constant uint& out_stride [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    tensor<device half, dextents<int, 2>, tensor_inline> left(
        activation, dextents<int, 2>(int(inner), int(rows)), array<int, 2>{1, int(inner)});
    tensor<device metal_fp8_e4m3_format, dextents<int, 2>, tensor_inline, scales_plane> right(
        weights,
        dextents<int, 2>(int(inner), int(cols)),
        array<int, 2>{1, int(inner)},
        scales_plane(scales));
    tensor<device float, dextents<int, 2>, tensor_inline> out(
        destination, dextents<int, 2>(int(cols), int(rows)), array<int, 2>{1, int(out_stride)});
    constexpr auto desc = matmul2d_descriptor(
        32, 128, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tile_left = left.slice(0, int(tgid.y) * 32);
    auto tile_right = right.slice(0, int(tgid.x) * 128);
    auto tile_out = out.slice(int(tgid.x) * 128, int(tgid.y) * 32);
    op.run(tile_left, tile_right, tile_out);
}

constant float QWEN4_E2M1[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

static inline float qwen4_fp4_dot(uint word, float4 a0, float4 a1) {
    float sum = QWEN4_E2M1[word & 15u] * a0.x;
    sum = fma(QWEN4_E2M1[(word >> 4u) & 15u], a0.y, sum);
    sum = fma(QWEN4_E2M1[(word >> 8u) & 15u], a0.z, sum);
    sum = fma(QWEN4_E2M1[(word >> 12u) & 15u], a0.w, sum);
    sum = fma(QWEN4_E2M1[(word >> 16u) & 15u], a1.x, sum);
    sum = fma(QWEN4_E2M1[(word >> 20u) & 15u], a1.y, sum);
    sum = fma(QWEN4_E2M1[(word >> 24u) & 15u], a1.z, sum);
    sum = fma(QWEN4_E2M1[word >> 28u], a1.w, sum);
    return sum;
}

static inline float qwen4_nibble(uint word, device const half* act) {
    float sum = QWEN4_E2M1[word & 15u] * float(act[0]);
    sum = fma(QWEN4_E2M1[(word >> 4u) & 15u], float(act[1]), sum);
    sum = fma(QWEN4_E2M1[(word >> 8u) & 15u], float(act[2]), sum);
    sum = fma(QWEN4_E2M1[(word >> 12u) & 15u], float(act[3]), sum);
    sum = fma(QWEN4_E2M1[(word >> 16u) & 15u], float(act[4]), sum);
    sum = fma(QWEN4_E2M1[(word >> 20u) & 15u], float(act[5]), sum);
    sum = fma(QWEN4_E2M1[(word >> 24u) & 15u], float(act[6]), sum);
    sum = fma(QWEN4_E2M1[word >> 28u], float(act[7]), sum);
    return sum;
}

// Four output rows share one activation load. cols is a multiple of 4.
kernel void gemv_fp4_x4_experts(
    device const half* activation [[buffer(0)]],
    device const uchar* images [[buffer(1)]],
    device const ulong* bases [[buffer(2)]],
    device float* destination [[buffer(3)]],
    constant uint& cols [[buffer(4)]],
    constant uint& inner [[buffer(5)]],
    constant uint& scale_bytes [[buffer(6)]],
    constant uint& act_stride [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    uint row0 = tgid.x * 4u;
    device const half* act = activation + (act_stride == 0u ? 0u : tgid.y * act_stride);
    device const uchar* codes = images + bases[tgid.y];
    uint stride = inner >> 1u;
    uint blocks = inner >> 5u;
    device const uchar* rows = codes + (ulong)row0 * stride;
    device const uchar* scales = codes + scale_bytes + (ulong)row0 * blocks;
    float4 acc = float4(0.0f);
    uint words = inner >> 3u;
    for (uint i = lane; i < words; i += 32u) {
        uint block = i >> 2u;
        uint k = i << 3u;
        float part0 = qwen4_nibble(((device const uint*)rows)[i], act + k);
        float part1 = qwen4_nibble(((device const uint*)(rows + stride))[i], act + k);
        float part2 = qwen4_nibble(((device const uint*)(rows + stride * 2u))[i], act + k);
        float part3 = qwen4_nibble(((device const uint*)(rows + stride * 3u))[i], act + k);
        acc.x = fma(exp2(float(scales[block]) - 127.0f), part0, acc.x);
        acc.y = fma(exp2(float(scales[blocks + block]) - 127.0f), part1, acc.y);
        acc.z = fma(exp2(float(scales[blocks * 2u + block]) - 127.0f), part2, acc.z);
        acc.w = fma(exp2(float(scales[blocks * 3u + block]) - 127.0f), part3, acc.w);
    }
    acc.x = simd_sum(acc.x);
    acc.y = simd_sum(acc.y);
    acc.z = simd_sum(acc.z);
    acc.w = simd_sum(acc.w);
    if (lane < 4u) {
        destination[tgid.y * 32u * cols + row0 + lane] = acc[lane];
    }
}

static inline float qwen4_e4m3(uchar code) {
    uint sign = code >> 7u;
    uint exp = (code >> 3u) & 15u;
    uint mant = code & 7u;
    float mag = 0.0f;
    if (exp == 0u) {
        mag = float(mant) * 0.001953125f;
    } else if (!(exp == 15u && mant == 7u)) {
        mag = (1.0f + float(mant) * 0.125f) * exp2(float(exp) - 7.0f);
    }
    return sign == 0u ? mag : -mag;
}

kernel void gemv_fp8_x4_experts(
    device const half* activation [[buffer(0)]],
    device const uchar* images [[buffer(1)]],
    device const ulong* bases [[buffer(2)]],
    device float* destination [[buffer(3)]],
    constant uint& cols [[buffer(4)]],
    constant uint& inner [[buffer(5)]],
    constant uint& scale_bytes [[buffer(6)]],
    constant uint& act_stride [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    uint row0 = tgid.x * 4u;
    device const half* act = activation + (act_stride == 0u ? 0u : tgid.y * act_stride);
    device const uchar* codes = images + bases[tgid.y];
    uint blocks = inner >> 5u;
    device const uchar* rows = codes + (ulong)row0 * inner;
    device const uchar* scales = codes + scale_bytes + (ulong)row0 * blocks;
    float4 acc = float4(0.0f);
    for (uint i = lane; i < inner; i += 32u) {
        uint block = i >> 5u;
        float value = float(act[i]);
        acc.x = fma(qwen4_e4m3(rows[i]) * exp2(float(scales[block]) - 127.0f), value, acc.x);
        acc.y = fma(
            qwen4_e4m3(rows[inner + i]) * exp2(float(scales[blocks + block]) - 127.0f), value, acc.y);
        acc.z = fma(
            qwen4_e4m3(rows[inner * 2u + i]) * exp2(float(scales[blocks * 2u + block]) - 127.0f),
            value,
            acc.z);
        acc.w = fma(
            qwen4_e4m3(rows[inner * 3u + i]) * exp2(float(scales[blocks * 3u + block]) - 127.0f),
            value,
            acc.w);
    }
    acc.x = simd_sum(acc.x);
    acc.y = simd_sum(acc.y);
    acc.z = simd_sum(acc.z);
    acc.w = simd_sum(acc.w);
    if (lane < 4u) {
        destination[tgid.y * 32u * cols + row0 + lane] = acc[lane];
    }
}

// Eight routed experts. Each threadgroup owns four rows of one expert.
// ids were chosen on device. fp4 and fp8 share the grid.
kernel void gemv_mixed_x4(
    device const half* activation [[buffer(0)]],
    device const uchar* images [[buffer(1)]],
    device const ulong* offsets [[buffer(2)]],
    device const uchar* widths [[buffer(3)]],
    device const uint* ids [[buffer(4)]],
    device float* destination [[buffer(5)]],
    constant uint& cols [[buffer(6)]],
    constant uint& inner [[buffer(7)]],
    constant uint& layer [[buffer(8)]],
    constant uint& mode [[buffer(9)]],
    constant uint& act_stride [[buffer(10)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    uint row0 = tgid.x * 4u;
    uint slot = layer * 256u + ids[tgid.y];
    bool fp8 = widths[slot] == 8u;
    uint gate_data = fp8 ? 2097152u : 1048576u;
    uint down_data = fp8 ? 1048576u : 524288u;
    ulong data = offsets[slot];
    ulong scale_at = data + gate_data;
    if (mode == 1u) {
        data += gate_data + 65536u;
        scale_at = data + down_data;
    }
    device const half* act = activation + (act_stride == 0u ? 0u : tgid.y * act_stride);
    device const uchar* codes = images + data;
    device const uchar* scales = images + scale_at;
    float4 acc = float4(0.0f);
    if (fp8) {
        uint blocks = inner >> 5u;
        device const uchar* rows = codes + (ulong)row0 * inner;
        device const uchar* row_scales = scales + (ulong)row0 * blocks;
        for (uint i = lane; i < inner; i += 32u) {
            uint block = i >> 5u;
            float value = float(act[i]);
            acc.x = fma(qwen4_e4m3(rows[i]) * exp2(float(row_scales[block]) - 127.0f), value, acc.x);
            acc.y = fma(
                qwen4_e4m3(rows[inner + i]) * exp2(float(row_scales[blocks + block]) - 127.0f),
                value,
                acc.y);
            acc.z = fma(
                qwen4_e4m3(rows[inner * 2u + i]) * exp2(float(row_scales[blocks * 2u + block]) - 127.0f),
                value,
                acc.z);
            acc.w = fma(
                qwen4_e4m3(rows[inner * 3u + i]) * exp2(float(row_scales[blocks * 3u + block]) - 127.0f),
                value,
                acc.w);
        }
    } else {
        uint stride = inner >> 1u;
        uint blocks = inner >> 5u;
        device const uchar* rows = codes + (ulong)row0 * stride;
        device const uchar* row_scales = scales + (ulong)row0 * blocks;
        uint words = inner >> 3u;
        for (uint i = lane; i < words; i += 32u) {
            uint block = i >> 2u;
            uint k = i << 3u;
            half4 h0 = *(device const half4*)(act + k);
            half4 h1 = *(device const half4*)(act + k + 4u);
            float4 a0 = float4(h0);
            float4 a1 = float4(h1);
            acc.x = fma(
                exp2(float(row_scales[block]) - 127.0f),
                qwen4_fp4_dot(((device const uint*)rows)[i], a0, a1),
                acc.x);
            acc.y = fma(
                exp2(float(row_scales[blocks + block]) - 127.0f),
                qwen4_fp4_dot(((device const uint*)(rows + stride))[i], a0, a1),
                acc.y);
            acc.z = fma(
                exp2(float(row_scales[blocks * 2u + block]) - 127.0f),
                qwen4_fp4_dot(((device const uint*)(rows + stride * 2u))[i], a0, a1),
                acc.z);
            acc.w = fma(
                exp2(float(row_scales[blocks * 3u + block]) - 127.0f),
                qwen4_fp4_dot(((device const uint*)(rows + stride * 3u))[i], a0, a1),
                acc.w);
        }
    }
    acc.x = simd_sum(acc.x);
    acc.y = simd_sum(acc.y);
    acc.z = simd_sum(acc.z);
    acc.w = simd_sum(acc.w);
    if (lane < 4u) {
        destination[tgid.y * 32u * cols + row0 + lane] = acc[lane];
    }
}

// One output row per threadgroup. The 32 lanes read that row together.
// act_stride is in halfs. Zero shares the activation at buffer 0.
kernel void gemv_fp4_experts(
    device const half* activation [[buffer(0)]],
    device const uchar* images [[buffer(1)]],
    device const ulong* bases [[buffer(2)]],
    device float* destination [[buffer(3)]],
    constant uint& cols [[buffer(4)]],
    constant uint& inner [[buffer(5)]],
    constant uint& scale_bytes [[buffer(6)]],
    constant uint& act_stride [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]])
{
    device const half* act = activation + (act_stride == 0u ? 0u : gid.y * act_stride);
    device const uchar* codes = images + bases[gid.y];
    device const uchar* row = codes + (ulong)gid.x * (inner >> 1u);
    device const uchar* scales = codes + scale_bytes + (ulong)gid.x * (inner >> 5u);
    float sum = 0.0f;
    uint blocks = inner >> 5u;
    for (uint block = 0u; block < blocks; ++block) {
        float scale = exp2(float(scales[block]) - 127.0f);
        device const uint* words = (device const uint*)(row + block * 16u);
        device const half* a = act + block * 32u;
        float part = qwen4_nibble(words[0], a);
        part += qwen4_nibble(words[1], a + 8u);
        part += qwen4_nibble(words[2], a + 16u);
        part += qwen4_nibble(words[3], a + 24u);
        sum = fma(scale, part, sum);
    }
    destination[gid.y * 32u * cols + gid.x] = sum;
}

kernel void gemv_fp8_experts(
    device const half* activation [[buffer(0)]],
    device const uchar* images [[buffer(1)]],
    device const ulong* bases [[buffer(2)]],
    device float* destination [[buffer(3)]],
    constant uint& cols [[buffer(4)]],
    constant uint& inner [[buffer(5)]],
    constant uint& scale_bytes [[buffer(6)]],
    constant uint& act_stride [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]])
{
    device const half* act = activation + (act_stride == 0u ? 0u : gid.y * act_stride);
    device const uchar* codes = images + bases[gid.y];
    device const uchar* row = codes + (ulong)gid.x * inner;
    device const uchar* scales = codes + scale_bytes + (ulong)gid.x * (inner >> 5u);
    float sum = 0.0f;
    uint blocks = inner >> 5u;
    for (uint block = 0u; block < blocks; ++block) {
        float scale = exp2(float(scales[block]) - 127.0f);
        float part = 0.0f;
        uint base = block * 32u;
        for (uint i = 0u; i < 32u; ++i) {
            part = fma(qwen4_e4m3(row[base + i]), float(act[base + i]), part);
        }
        sum = fma(scale, part, sum);
    }
    destination[gid.y * 32u * cols + gid.x] = sum;
}

// One NAX tile per expert. tgid.x is the N tile and tgid.y is the expert.
// The activation stride is in halfs. A stride of 0 shares row 0.
kernel void matmul_fp4_experts(
    device half* activation [[buffer(0)]],
    device uchar* images [[buffer(1)]],
    device const ulong* bases [[buffer(2)]],
    device float* destination [[buffer(3)]],
    constant uint& experts [[buffer(4)]],
    constant uint& cols [[buffer(5)]],
    constant uint& inner [[buffer(6)]],
    constant uint& scale_bytes [[buffer(7)]],
    constant uint& act_stride [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    uint expert = tgid.y;
    device uchar* codes = images + bases[expert];
    device half* act = activation + (act_stride == 0 ? 0 : expert * act_stride);
    device float* dest = destination + expert * 32u * cols;
    tensor<device half, dextents<int, 2>, tensor_inline> left(
        act, dextents<int, 2>(int(inner), 32), array<int, 2>{1, int(inner)});
    tensor<device metal_fp4_e2m1_format, dextents<int, 2>, tensor_inline, scales_plane> right(
        codes,
        dextents<int, 2>(int(inner), int(cols)),
        array<int, 2>{1, int(inner)},
        scales_plane(codes + scale_bytes));
    tensor<device float, dextents<int, 2>, tensor_inline> out(
        dest, dextents<int, 2>(int(cols), 32), array<int, 2>{1, int(cols)});
    constexpr auto desc = matmul2d_descriptor(
        32, 128, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tile_left = left.slice(0, 0);
    auto tile_right = right.slice(0, int(tgid.x) * 128);
    auto tile_out = out.slice(int(tgid.x) * 128, 0);
    op.run(tile_left, tile_right, tile_out);
}

kernel void matmul_fp8_experts(
    device half* activation [[buffer(0)]],
    device uchar* images [[buffer(1)]],
    device const ulong* bases [[buffer(2)]],
    device float* destination [[buffer(3)]],
    constant uint& experts [[buffer(4)]],
    constant uint& cols [[buffer(5)]],
    constant uint& inner [[buffer(6)]],
    constant uint& scale_bytes [[buffer(7)]],
    constant uint& act_stride [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    uint expert = tgid.y;
    device uchar* codes = images + bases[expert];
    device half* act = activation + (act_stride == 0 ? 0 : expert * act_stride);
    device float* dest = destination + expert * 32u * cols;
    tensor<device half, dextents<int, 2>, tensor_inline> left(
        act, dextents<int, 2>(int(inner), 32), array<int, 2>{1, int(inner)});
    tensor<device metal_fp8_e4m3_format, dextents<int, 2>, tensor_inline, scales_plane> right(
        codes,
        dextents<int, 2>(int(inner), int(cols)),
        array<int, 2>{1, int(inner)},
        scales_plane(codes + scale_bytes));
    tensor<device float, dextents<int, 2>, tensor_inline> out(
        dest, dextents<int, 2>(int(cols), 32), array<int, 2>{1, int(cols)});
    constexpr auto desc = matmul2d_descriptor(
        32, 128, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tile_left = left.slice(0, 0);
    auto tile_right = right.slice(0, int(tgid.x) * 128);
    auto tile_out = out.slice(int(tgid.x) * 128, 0);
    op.run(tile_left, tile_right, tile_out);
}

kernel void embed_f16(
    device const half* table [[buffer(0)]],
    device const int* ids [[buffer(1)]],
    device half* rows [[buffer(2)]],
    constant uint& width [[buffer(3)]],
    constant uint& count [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    uint token = gid / width;
    uint lane = gid - token * width;
    if (token >= count) {
        return;
    }
    int id = ids[token];
    rows[gid] = id < 0 ? half(0) : table[uint(id) * width + lane];
}

kernel void rmsnorm_f16(
    device const half* src [[buffer(0)]],
    device const half* gain [[buffer(1)]],
    device half* dst [[buffer(2)]],
    constant uint& width [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    uint token [[threadgroup_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]],
    uint lanes [[threads_per_threadgroup]])
{
    float sum = 0.0f;
    for (uint i = lane; i < width; i += lanes) {
        float value = float(src[token * width + i]);
        sum += value * value;
    }
    threadgroup float scratch[256];
    scratch[lane] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint step = lanes / 2; step > 0; step >>= 1) {
        if (lane < step) {
            scratch[lane] += scratch[lane + step];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float scale = rsqrt(scratch[0] / float(width) + eps);
    for (uint i = lane; i < width; i += lanes) {
        float value = float(src[token * width + i]) * scale;
        dst[token * width + i] = half(value * (1.0f + float(gain[i])));
    }
}

kernel void cast_f32_f16(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    dst[gid] = half(src[gid]);
}

kernel void add_f16(
    device half* dst [[buffer(0)]],
    device const half* src [[buffer(1)]],
    constant float& scale [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    dst[gid] = half(float(dst[gid]) + scale * float(src[gid]));
}

kernel void silu_f16(
    device const half* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    float value = float(src[gid]);
    dst[gid] = half(value / (1.0f + exp(-value)));
}

kernel void mul_f16(
    device half* dst [[buffer(0)]],
    device const half* other [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    dst[gid] = half(float(dst[gid]) * float(other[gid]));
}

kernel void sigmoid_f16(
    device const half* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    dst[gid] = half(1.0f / (1.0f + exp(-float(src[gid]))));
}

// One value head. State is row-major [value, key]. One simdgroup owns one row so the
// 128-wide load is contiguous. Decay, then the delta rule.
kernel void gdn_token(
    device float* state [[buffer(0)]],
    device const half* query [[buffer(1)]],
    device const half* key [[buffer(2)]],
    device const half* value [[buffer(3)]],
    device const float* alphas [[buffer(4)]],
    device const float* betas [[buffer(5)]],
    device half* out [[buffer(6)]],
    constant uint& slot [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    uint row = tgid.x;
    uint head = tgid.y;
    uint col = lane * 4u;
    device float* rec = state + ((ulong)(slot * 32u + head) * 16384u) + row * 128u + col;
    float alpha = alphas[head];
    float gain = betas[head];
    float4 stored = *(device const float4*)rec;
    device const half* k = key + head * 128u + col;
    float4 step = float4(float(k[0]), float(k[1]), float(k[2]), float(k[3]));
    float pred = simd_sum(alpha * dot(stored, step));
    float error = float(value[head * 128u + row]) - pred;
    float4 next = alpha * stored + (gain * error) * step;
    *(device float4*)rec = next;
    device const half* q = query + head * 128u + col;
    float4 query_v = float4(float(q[0]), float(q[1]), float(q[2]), float(q[3]));
    float acc = simd_sum(dot(next, query_v));
    if (lane == 0u) {
        out[head * 128u + row] = half(acc);
    }
}

// Depthwise conv, SiLU, and the three-tap roll for every token in the chunk.
kernel void conv_span(
    device half* qkv [[buffer(0)]],
    device half* history [[buffer(1)]],
    device const half* weight [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    constant uint& width [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= width) {
        return;
    }
    float older = float(history[gid]);
    float mid = float(history[width + gid]);
    float newest = float(history[2u * width + gid]);
    float w0 = float(weight[gid * 4u]);
    float w1 = float(weight[gid * 4u + 1u]);
    float w2 = float(weight[gid * 4u + 2u]);
    float w3 = float(weight[gid * 4u + 3u]);
    for (uint token = 0u; token < count; ++token) {
        float current = float(qkv[token * width + gid]);
        float acc = w3 * current + w0 * older + w1 * mid + w2 * newest;
        qkv[token * width + gid] = half(acc / (1.0f + exp(-acc)));
        older = mid;
        mid = newest;
        newest = current;
    }
    history[gid] = half(older);
    history[width + gid] = half(mid);
    history[2u * width + gid] = half(newest);
}

// L2 of one head inside a token whose pitch is `stride` elements.
kernel void l2_rows(
    device half* data [[buffer(0)]],
    constant uint& dim [[buffer(1)]],
    constant float& extra [[buffer(2)]],
    constant float& eps [[buffer(3)]],
    constant uint& stride [[buffer(4)]],
    constant uint& heads [[buffer(5)]],
    uint index [[threadgroup_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]],
    uint lanes [[threads_per_threadgroup]])
{
    uint token = index / heads;
    uint head = index - token * heads;
    device half* row = data + token * stride + head * dim;
    float sum = 0.0f;
    for (uint i = lane; i < dim; i += lanes) {
        float value = float(row[i]);
        sum += value * value;
    }
    threadgroup float scratch[256];
    scratch[lane] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint step = lanes / 2u; step > 0u; step >>= 1u) {
        if (lane < step) {
            scratch[lane] += scratch[lane + step];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float scale = rsqrt(scratch[0] + eps) * extra;
    for (uint i = lane; i < dim; i += lanes) {
        row[i] = half(float(row[i]) * scale);
    }
}

// One alpha and beta per head of every token. Same map as gdn_gates.
kernel void gdn_gates_rows(
    device const half* proj_a [[buffer(0)]],
    device const half* proj_b [[buffer(1)]],
    device const half* log_a [[buffer(2)]],
    device const half* bias [[buffer(3)]],
    device float* alpha [[buffer(4)]],
    device float* beta [[buffer(5)]],
    constant uint& count [[buffer(6)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= count * 32u) {
        return;
    }
    uint lane = gid - (gid / 32u) * 32u;
    float shifted = clamp(float(proj_a[gid]) + float(bias[lane]), -20.0f, 20.0f);
    float soft = log(1.0f + exp(shifted));
    alpha[gid] = exp(-exp(float(log_a[lane])) * soft);
    beta[gid] = 1.0f / (1.0f + exp(-float(proj_b[gid])));
}

// One state row stays resident while the chunk walks in order. Query and key are the
// 16-head L2, repeated by reading head/2. Value is already 32 heads.
kernel void gdn_span(
    device float* state [[buffer(0)]],
    device const half* qkv [[buffer(1)]],
    device const float* alpha [[buffer(2)]],
    device const float* beta [[buffer(3)]],
    device half* out [[buffer(4)]],
    constant uint& slot [[buffer(5)]],
    constant uint& count [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    uint row = tgid.x;
    uint head = tgid.y;
    uint col = lane * 4u;
    uint in_head = head >> 1u;
    device float* rec = state + ((ulong)(slot * 32u + head) * 16384u) + row * 128u + col;
    float4 mine = *(device const float4*)rec;
    for (uint token = 0u; token < count; ++token) {
        device const half* tok = qkv + token * 8192u;
        float decay = alpha[token * 32u + head];
        float gain = beta[token * 32u + head];
        device const half* step_h = tok + 2048u + in_head * 128u + col;
        float4 step = float4(float(step_h[0]), float(step_h[1]), float(step_h[2]), float(step_h[3]));
        float pred = simd_sum(decay * dot(mine, step));
        float error = float(tok[4096u + head * 128u + row]) - pred;
        mine = decay * mine + (gain * error) * step;
        device const half* query_h = tok + in_head * 128u + col;
        float4 query_v = float4(float(query_h[0]), float(query_h[1]), float(query_h[2]), float(query_h[3]));
        float acc = simd_sum(dot(mine, query_v));
        if (lane == 0u) {
            out[token * 4096u + head * 128u + row] = half(acc);
        }
    }
    *(device float4*)rec = mine;
}

// alpha = exp(-exp(A_log) * softplus(a + dt_bias)), beta = sigmoid(b).
kernel void gdn_gates(
    device const half* proj_a [[buffer(0)]],
    device const half* proj_b [[buffer(1)]],
    device const half* log_a [[buffer(2)]],
    device const half* bias [[buffer(3)]],
    device float* alpha [[buffer(4)]],
    device float* beta [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= 32) {
        return;
    }
    float shifted = clamp(float(proj_a[gid]) + float(bias[gid]), -20.0f, 20.0f);
    float soft = log(1.0f + exp(shifted));
    float decay = -exp(float(log_a[gid])) * soft;
    alpha[gid] = exp(decay);
    beta[gid] = 1.0f / (1.0f + exp(-float(proj_b[gid])));
}

kernel void conv4(
    device const half* current [[buffer(0)]],
    device const half* history [[buffer(1)]],
    device const half* weight [[buffer(2)]],
    device half* out [[buffer(3)]],
    constant uint& width [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= width) {
        return;
    }
    float acc = float(weight[gid * 4 + 3]) * float(current[gid]);
    for (uint tap = 0; tap < 3; ++tap) {
        acc += float(weight[gid * 4 + tap]) * float(history[tap * width + gid]);
    }
    out[gid] = half(acc);
}

kernel void swiglu_experts(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint& half_width [[buffer(2)]],
    constant uint& experts [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint expert = gid / half_width;
    uint lane = gid - expert * half_width;
    if (expert >= experts) {
        return;
    }
    uint base = expert * 32u * half_width * 2u;
    float gate = src[base + lane];
    float up = src[base + half_width + lane];
    dst[expert * 32u * half_width + lane] = half((gate / (1.0f + exp(-gate))) * up);
}

kernel void accumulate_experts(
    device half* dst [[buffer(0)]],
    device const float* src [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    constant uint& width [[buffer(3)]],
    constant uint& experts [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= width) {
        return;
    }
    float acc = float(dst[gid]);
    uint stride = 32u * width;
    for (uint expert = 0; expert < experts; ++expert) {
        acc += scales[expert] * src[expert * stride + gid];
    }
    dst[gid] = half(acc);
}

kernel void swiglu(
    device const half* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint& half_width [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= half_width) {
        return;
    }
    float gate = float(src[gid]);
    float up = float(src[half_width + gid]);
    dst[gid] = half((gate / (1.0f + exp(-gate))) * up);
}

kernel void mean_gated(
    device const half* src [[buffer(0)]],
    device const half* gate [[buffer(1)]],
    device half* dst [[buffer(2)]],
    constant uint& width [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= width) {
        return;
    }
    float acc = 0.0f;
    for (uint branch = 0; branch < 4; ++branch) {
        uint at = branch * width + gid;
        acc += float(src[at]) * float(gate[at]);
    }
    dst[gid] = half(acc * 0.25f);
}

kernel void residual_write(
    device half* streams [[buffer(0)]],
    device const half* update [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    constant uint& width [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint branch = gid / width;
    uint lane = gid - branch * width;
    if (branch >= 4) {
        return;
    }
    streams[gid] = half(float(streams[gid]) + scales[branch] * float(update[lane]));
}

kernel void rope_partial(
    device half* data [[buffer(0)]],
    constant uint& heads [[buffer(1)]],
    constant uint& pos [[buffer(2)]],
    constant float& theta [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint head = gid >> 5;
    uint pair = gid & 31u;
    if (head >= heads) {
        return;
    }
    float freq = pow(theta, -float(pair) / 32.0f) * float(pos);
    float c = cos(freq);
    float s = sin(freq);
    uint base = head * 256 + pair * 2;
    float a = float(data[base]);
    float b = float(data[base + 1]);
    data[base] = half(a * c - b * s);
    data[base + 1] = half(a * s + b * c);
}

kernel void sigmoid_mul(
    device half* data [[buffer(0)]],
    device const half* gate [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    float opened = 1.0f / (1.0f + exp(-float(gate[gid])));
    data[gid] = half(float(data[gid]) * opened);
}

kernel void copy_f16(
    device const half* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    dst[gid] = src[gid];
}

kernel void bias_logits(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    device const uint* counts [[buffer(2)]],
    constant float& temperature [[buffer(3)]],
    constant float& presence [[buffer(4)]],
    constant uint& seed [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    float noise = fract(sin((float(gid) + 1.0f) * 12.9898f + float(seed)) * 43758.5453f);
    noise = clamp(noise, 1e-6f, 1.0f - 1e-6f);
    float gumbel = -log(-log(noise));
    float scale = temperature > 0.0f ? temperature : 1.0f;
    float seen = counts[gid] > 0u ? presence : 0.0f;
    dst[gid] = src[gid] / scale - seen + (temperature > 0.0f ? gumbel : 0.0f);
}

kernel void argmax_f32(
    device const float* logits [[buffer(0)]],
    device int* winner [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint lane [[thread_position_in_threadgroup]],
    uint lanes [[threads_per_threadgroup]],
    uint group [[threadgroup_position_in_grid]],
    uint groups [[threadgroups_per_grid]])
{
    float best = -INFINITY;
    uint index = 0;
    uint begin = group * lanes + lane;
    uint step = lanes * groups;
    for (uint i = begin; i < count; i += step) {
        float value = logits[i];
        if (value > best) {
            best = value;
            index = i;
        }
    }
    threadgroup float values[256];
    threadgroup uint ids[256];
    values[lane] = best;
    ids[lane] = index;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint step = lanes / 2; step > 0; step >>= 1) {
        if (lane < step && values[lane + step] > values[lane]) {
            values[lane] = values[lane + step];
            ids[lane] = ids[lane + step];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0) {
        winner[group] = int(ids[0]);
    }
}

// One query head. Keys and values are [time, 256] for the shared KV head.
kernel void gqa_query(
    device const half* query [[buffer(0)]],
    device const half* keys [[buffer(1)]],
    device const half* values [[buffer(2)]],
    device half* out [[buffer(3)]],
    constant uint& time [[buffer(4)]],
    constant uint& limit [[buffer(5)]],
    uint lane [[thread_position_in_threadgroup]])
{
    // One dot per token. Repeating it per output channel made prefill grow with the prompt.
    threadgroup float parts[8];
    threadgroup float shared_score;
    float peak = -INFINITY;
    float sum = 0.0f;
    float acc = 0.0f;
    uint last = min(limit + 1u, time);
    uint simd = lane >> 5u;
    for (uint index = 0u; index < last; ++index) {
        float partial = float(query[lane]) * float(keys[index * 256u + lane]);
        float group = simd_sum(partial);
        if ((lane & 31u) == 0u) {
            parts[simd] = group;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) {
            float score = parts[0];
            for (uint part = 1u; part < 8u; ++part) {
                score += parts[part];
            }
            shared_score = score * 0.0625f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float score = shared_score;
        float next = max(peak, score);
        float decay = exp(peak - next);
        float add = exp(score - next);
        sum = sum * decay + add;
        acc = acc * decay + add * float(values[index * 256u + lane]);
        peak = next;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    out[lane] = half(sum == 0.0f ? 0.0f : acc / sum);
}

kernel void silu_div(
    device const half* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant float& denom [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    float value = float(src[gid]) / denom;
    dst[gid] = half(value / (1.0f + exp(-value)));
}

kernel void inject_scales(
    device const half* raw [[buffer(0)]],
    device float* scales [[buffer(1)]],
    constant float& denom [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= 4) {
        return;
    }
    float value = float(raw[gid]) / denom;
    scales[gid] = 2.0f / (1.0f + exp(-value));
}

kernel void l2_heads(
    device half* data [[buffer(0)]],
    constant uint& dim [[buffer(1)]],
    constant float& extra [[buffer(2)]],
    constant float& eps [[buffer(3)]],
    uint head [[threadgroup_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]],
    uint lanes [[threads_per_threadgroup]])
{
    float sum = 0.0f;
    for (uint i = lane; i < dim; i += lanes) {
        float value = float(data[head * dim + i]);
        sum += value * value;
    }
    threadgroup float scratch[256];
    scratch[lane] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint step = lanes / 2; step > 0; step >>= 1) {
        if (lane < step) {
            scratch[lane] += scratch[lane + step];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float scale = rsqrt(scratch[0] + eps) * extra;
    for (uint i = lane; i < dim; i += lanes) {
        data[head * dim + i] = half(float(data[head * dim + i]) * scale);
    }
}

kernel void repeat_heads(
    device const half* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint& dim [[buffer(2)]],
    constant uint& copies [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint out_head = gid / dim;
    uint lane = gid - out_head * dim;
    uint in_head = out_head / copies;
    dst[gid] = src[in_head * dim + lane];
}

kernel void split_q_gate(
    device const half* src [[buffer(0)]],
    device half* query [[buffer(1)]],
    device half* gate [[buffer(2)]],
    constant uint& heads [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint head = gid / 256;
    uint lane = gid - head * 256;
    if (head >= heads) {
        return;
    }
    query[gid] = src[head * 512 + lane];
    gate[gid] = src[head * 512 + 256 + lane];
}

// One chunk. Each token is 16 heads of 512, split into a 256 query and a 256 gate.
kernel void split_rows(
    device const half* src [[buffer(0)]],
    device half* query [[buffer(1)]],
    device half* gate [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= count * 4096u) {
        return;
    }
    uint token = gid / 4096u;
    uint local = gid - token * 4096u;
    uint head = local / 256u;
    uint lane = local - head * 256u;
    uint base = token * 8192u + head * 512u;
    query[gid] = src[base + lane];
    gate[gid] = src[base + 256u + lane];
}

// NeoX rotate-half. Position is pos0 plus the token index. Rotary width is 64.
kernel void rope_rows(
    device half* data [[buffer(0)]],
    constant uint& heads [[buffer(1)]],
    constant uint& pos0 [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint half_dim = 32u;
    uint span = heads * half_dim;
    if (gid >= count * span) {
        return;
    }
    uint token = gid / span;
    uint local = gid - token * span;
    uint head = local / half_dim;
    uint index = local - head * half_dim;
    float freq = pow(1e7f, -float(index) / float(half_dim)) * float(pos0 + token);
    float c = cos(freq);
    float s = sin(freq);
    uint base = (token * heads + head) * 256u;
    float left = float(data[base + index]);
    float right = float(data[base + half_dim + index]);
    data[base + index] = half(left * c - right * s);
    data[base + half_dim + index] = half(right * c + left * s);
}

// Write one chunk of keys or values. Layout matches the one-token store.
kernel void store_kv_rows(
    device const half* src [[buffer(0)]],
    device half* cache [[buffer(1)]],
    constant uint& slot [[buffer(2)]],
    constant uint& kind [[buffer(3)]],
    constant uint& pos0 [[buffer(4)]],
    constant uint& count [[buffer(5)]],
    constant uint& ctx [[buffer(6)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= count * 512u) {
        return;
    }
    uint token = gid / 512u;
    uint local = gid - token * 512u;
    uint head = local / 256u;
    uint lane = local - head * 256u;
    uint pos = pos0 + token;
    ulong dest = (((ulong)(slot * 2u + kind) * 2u + head) * ctx + pos) * 256u + lane;
    cache[dest] = src[gid];
}

// NeoX rotate-half on the first `rotary` dims of each head. Stride is the head pitch.
kernel void rope_neo(
    device half* data [[buffer(0)]],
    constant uint& stride [[buffer(1)]],
    constant uint& rotary [[buffer(2)]],
    constant uint& pos [[buffer(3)]],
    constant float& theta [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    uint half_dim = rotary >> 1;
    uint head = gid / half_dim;
    uint index = gid - head * half_dim;
    float freq = pow(theta, -float(index) / float(half_dim)) * float(pos);
    float c = cos(freq);
    float s = sin(freq);
    uint base = head * stride;
    float left = float(data[base + index]);
    float right = float(data[base + half_dim + index]);
    data[base + index] = half(left * c - right * s);
    data[base + half_dim + index] = half(right * c + left * s);
}

// RMSNorm that multiplies the stored weight. The zero-centred norm is rmsnorm_f16.
kernel void rmsnorm_mul(
    device const half* src [[buffer(0)]],
    device const half* gain [[buffer(1)]],
    device half* dst [[buffer(2)]],
    constant uint& width [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    uint token [[threadgroup_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]],
    uint lanes [[threads_per_threadgroup]])
{
    float sum = 0.0f;
    for (uint i = lane; i < width; i += lanes) {
        float value = float(src[token * width + i]);
        sum += value * value;
    }
    threadgroup float scratch[256];
    scratch[lane] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint step = lanes / 2; step > 0; step >>= 1) {
        if (lane < step) {
            scratch[lane] += scratch[lane + step];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float scale = rsqrt(scratch[0] / float(width) + eps);
    for (uint i = lane; i < width; i += lanes) {
        float value = float(src[token * width + i]) * scale;
        dst[token * width + i] = half(value * float(gain[i]));
    }
}

kernel void conv_roll(
    device const half* current [[buffer(0)]],
    device half* history [[buffer(1)]],
    constant uint& width [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= width) {
        return;
    }
    half mid = history[width + gid];
    half newest = history[2 * width + gid];
    history[gid] = mid;
    history[width + gid] = newest;
    history[2 * width + gid] = current[gid];
}

kernel void gemv_f16(
    device const half* activation [[buffer(0)]],
    device const half* weights [[buffer(1)]],
    device half* destination [[buffer(2)]],
    constant uint& inner [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    device const half4* act = (device const half4*)activation;
    device const half4* row_w = (device const half4*)(weights + row * inner);
    float sum = 0.0f;
    uint n = inner >> 2u;
    for (uint i = lane; i < n; i += 32u) {
        half4 a = act[i];
        half4 w = row_w[i];
        sum = fma(float(a.x), float(w.x), sum);
        sum = fma(float(a.y), float(w.y), sum);
        sum = fma(float(a.z), float(w.z), sum);
        sum = fma(float(a.w), float(w.w), sum);
    }
    sum = simd_sum(sum);
    if (lane == 0u) {
        destination[row] = half(sum);
    }
}

// Vocabulary row. Same dot as gemv_f16, stored as float for the sampler.
kernel void gemv_f32(
    device const half* activation [[buffer(0)]],
    device const half* weights [[buffer(1)]],
    device float* destination [[buffer(2)]],
    constant uint& inner [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    device const half4* act = (device const half4*)activation;
    device const half4* row_w = (device const half4*)(weights + row * inner);
    float sum = 0.0f;
    uint n = inner >> 2u;
    for (uint i = lane; i < n; i += 32u) {
        half4 a = act[i];
        half4 w = row_w[i];
        sum = fma(float(a.x), float(w.x), sum);
        sum = fma(float(a.y), float(w.y), sum);
        sum = fma(float(a.z), float(w.z), sum);
        sum = fma(float(a.w), float(w.w), sum);
    }
    sum = simd_sum(sum);
    if (lane == 0u) {
        destination[row] = sum;
    }
}

// Top 8 of 256 fp16 logits. A tie keeps the lower index. Weights are the softmax.
kernel void router8_f16(
    device const half* logits [[buffer(0)]],
    device uint* index [[buffer(1)]],
    device float* weight [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]])
{
    threadgroup float vals[256];
    threadgroup float part_v[8];
    threadgroup uint part_i[8];
    threadgroup uint chosen[8];
    threadgroup float chosen_v[8];
    vals[tid] = float(logits[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint pass = 0u; pass < 8u; ++pass) {
        float value = vals[tid];
        uint ident = tid;
        for (uint offset = 16u; offset > 0u; offset >>= 1u) {
            float other_v = simd_shuffle_xor(value, offset);
            uint other_i = simd_shuffle_xor(ident, offset);
            if (other_v > value || (other_v == value && other_i < ident)) {
                value = other_v;
                ident = other_i;
            }
        }
        if (lane == 0u) {
            part_v[simd] = value;
            part_i[simd] = ident;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float best = part_v[0];
            uint best_i = part_i[0];
            for (uint group = 1u; group < 8u; ++group) {
                if (part_v[group] > best || (part_v[group] == best && part_i[group] < best_i)) {
                    best = part_v[group];
                    best_i = part_i[group];
                }
            }
            chosen[pass] = best_i;
            chosen_v[pass] = best;
            vals[best_i] = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid != 0u) {
        return;
    }
    float peak = chosen_v[0];
    float sum = 0.0f;
    float raised[8];
    for (uint k = 0u; k < 8u; ++k) {
        raised[k] = exp(chosen_v[k] - peak);
        sum += raised[k];
    }
    for (uint k = 0u; k < 8u; ++k) {
        index[k] = chosen[k];
        weight[k] = raised[k] / sum;
    }
}

kernel void zero_f16(
    device half* dst [[buffer(0)]],
    uint gid [[thread_position_in_grid]])
{
    dst[gid] = half(0.0);
}

kernel void zero_f32(
    device float* dst [[buffer(0)]],
    uint gid [[thread_position_in_grid]])
{
    dst[gid] = 0.0f;
}

// Shared-expert gate as a register dot, then scale the down projection into acc.
kernel void shared_scale(
    device const half* hidden [[buffer(0)]],
    device const half* weight [[buffer(1)]],
    device const half* down [[buffer(2)]],
    device half* acc [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]])
{
    device const half4* h = (device const half4*)hidden;
    device const half4* w = (device const half4*)weight;
    float dot = 0.0f;
    for (uint i = lane; i < 512u; i += 32u) {
        half4 a = h[i];
        half4 b = w[i];
        dot = fma(float(a.x), float(b.x), dot);
        dot = fma(float(a.y), float(b.y), dot);
        dot = fma(float(a.z), float(b.z), dot);
        dot = fma(float(a.w), float(b.w), dot);
    }
    float scale = 1.0f / (1.0f + exp(-simd_sum(dot)));
    for (uint i = lane; i < 2048u; i += 32u) {
        acc[i] = half(float(acc[i]) + scale * float(down[i]));
    }
}

kernel void sigmoid_add(
    device half* dst [[buffer(0)]],
    device const half* src [[buffer(1)]],
    device const half* gate [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    float scale = 1.0f / (1.0f + exp(-float(gate[0])));
    dst[gid] = half(float(dst[gid]) + scale * float(src[gid]));
}

kernel void embed_rows(
    device const half* table [[buffer(0)]],
    device const uint* ids [[buffer(1)]],
    device half* dst [[buffer(2)]],
    constant uint& width [[buffer(3)]],
    constant uint& count [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.y >= count || gid.x >= width) {
        return;
    }
    dst[gid.y * width + gid.x] = table[ids[gid.y] * width + gid.x];
}

kernel void expand_streams(
    device const half* hidden [[buffer(0)]],
    device half* streams [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.y >= count || gid.x >= 2048u) {
        return;
    }
    half value = hidden[gid.y * 2048u + gid.x];
    for (uint branch = 0u; branch < 4u; ++branch) {
        streams[gid.y * 8192u + branch * 2048u + gid.x] = value;
    }
}

// Four RMSNorm slices of 2048. The gain is the concatenated hc_norm vector.
kernel void rmsnorm_streams(
    device const half* rows [[buffer(0)]],
    device const half* gain [[buffer(1)]],
    device half* dst [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint token [[threadgroup_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]],
    uint lanes [[threads_per_threadgroup]])
{
    threadgroup float scratch[256];
    for (uint branch = 0u; branch < 4u; ++branch) {
        uint base = token * 8192u + branch * 2048u;
        float sum = 0.0f;
        for (uint i = lane; i < 2048u; i += lanes) {
            float value = float(rows[base + i]);
            sum += value * value;
        }
        scratch[lane] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint step = lanes / 2; step > 0; step >>= 1) {
            if (lane < step) {
                scratch[lane] += scratch[lane + step];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float scale = rsqrt(scratch[0] / 2048.0f + 1e-6f);
        uint gain_at = branch * 2048u;
        for (uint i = lane; i < 2048u; i += lanes) {
            float value = float(rows[base + i]) * scale;
            dst[base + i] = half(value * (1.0f + float(gain[gain_at + i])));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void mean_gated_rows(
    device const half* src [[buffer(0)]],
    device const half* gate [[buffer(1)]],
    device half* dst [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint token = gid / 2048u;
    uint lane = gid - token * 2048u;
    if (token >= count) {
        return;
    }
    float acc = 0.0f;
    for (uint branch = 0u; branch < 4u; ++branch) {
        uint at = token * 8192u + branch * 2048u + lane;
        acc += float(src[at]) * float(gate[at]);
    }
    dst[token * 2048u + lane] = half(acc * 0.25f);
}

kernel void cast_strided(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint& cols [[buffer(2)]],
    constant uint& stride [[buffer(3)]],
    constant uint& rows [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    uint row = gid / cols;
    uint col = gid - row * cols;
    if (row >= rows) {
        return;
    }
    dst[gid] = half(src[row * stride + col]);
}

kernel void swiglu_rows(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint& rows [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint row = gid / 512u;
    uint col = gid - row * 512u;
    if (row >= rows) {
        return;
    }
    float gate = src[row * 1024u + col];
    float up = src[row * 1024u + 512u + col];
    dst[row * 512u + col] = half((gate / (1.0f + exp(-gate))) * up);
}

kernel void scatter_add(
    device half* acc [[buffer(0)]],
    device const float* src [[buffer(1)]],
    device const uint* index [[buffer(2)]],
    device const float* scale [[buffer(3)]],
    constant uint& rows [[buffer(4)]],
    constant uint& width [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.y >= rows || gid.x >= width) {
        return;
    }
    uint token = index[gid.y];
    float value = float(acc[token * width + gid.x]);
    value += scale[gid.y] * src[gid.y * width + gid.x];
    acc[token * width + gid.x] = half(value);
}

// Same add as scatter_add, kept in float so every expert group sums before the cast.
kernel void scatter_f32(
    device float* acc [[buffer(0)]],
    device const float* src [[buffer(1)]],
    device const uint* index [[buffer(2)]],
    device const float* scale [[buffer(3)]],
    constant uint& rows [[buffer(4)]],
    constant uint& width [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.y >= rows || gid.x >= width) {
        return;
    }
    uint token = index[gid.y];
    float value = acc[token * width + gid.x];
    value += scale[gid.y] * src[gid.y * width + gid.x];
    acc[token * width + gid.x] = value;
}

// Block-inject scales, then the residual write. One row is four streams of 2048.
kernel void inject_rows(
    device half* streams [[buffer(0)]],
    device const half* raw [[buffer(1)]],
    device const half* update [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    constant uint& stride [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    uint span = 4u * 2048u;
    uint token = gid / span;
    uint local = gid - token * span;
    if (token >= count) {
        return;
    }
    uint branch = local / 2048u;
    uint lane = local - branch * 2048u;
    float value = float(raw[token * stride + branch]) / 4.0f;
    float scale = 2.0f / (1.0f + exp(-value));
    uint at = token * 8192u + local;
    streams[at] = half(float(streams[at]) + scale * float(update[token * 2048u + lane]));
}

// Causal GQA over the half cache. One simdgroup owns one query head of one token.
kernel void attend_rows(
    device const half* query [[buffer(0)]],
    device const half* cache [[buffer(1)]],
    device half* destination [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    constant uint& pos0 [[buffer(4)]],
    constant uint& slot [[buffer(5)]],
    constant uint& ctx [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    uint token = tgid.x;
    uint head = tgid.y;
    uint kv = head >> 3;
    device const half* q = query + (token * 16u + head) * 256u;
    float qreg[8];
    for (uint i = 0u; i < 8u; ++i) {
        qreg[i] = float(q[lane * 8u + i]);
    }
    float running_max = -INFINITY;
    float running_sum = 0.0f;
    float outv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint tokens = pos0 + token + 1u;
    uint key_slot = (slot * 4u + kv) * ctx;
    uint value_slot = (slot * 4u + 2u + kv) * ctx;
    for (uint step = 0u; step < tokens; ++step) {
        device const half* ks = cache + (key_slot + step) * 256u;
        float partial = 0.0f;
        for (uint i = 0u; i < 8u; ++i) {
            partial += qreg[i] * float(ks[lane * 8u + i]);
        }
        float score = simd_sum(partial) * 0.0625f;
        float next = max(running_max, score);
        float rescale = exp(running_max - next);
        float prob = exp(score - next);
        running_sum = running_sum * rescale + prob;
        device const half* vs = cache + (value_slot + step) * 256u;
        for (uint i = 0u; i < 8u; ++i) {
            outv[i] = outv[i] * rescale + prob * float(vs[lane * 8u + i]);
        }
        running_max = next;
    }
    device half* dest = destination + (token * 16u + head) * 256u;
    float inv = running_sum == 0.0f ? 0.0f : 1.0f / running_sum;
    for (uint i = 0u; i < 8u; ++i) {
        dest[lane * 8u + i] = half(outv[i] * inv);
    }
}

kernel void add_scalar(
    device half* dst [[buffer(0)]],
    device const half* src [[buffer(1)]],
    constant float& scale [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= count) {
        return;
    }
    dst[gid] = half(float(dst[gid]) + scale * float(src[gid]));
}

float decode_e4m3(uchar code) {
    float sign = (code & 0x80u) != 0u ? -1.0f : 1.0f;
    uint field = (code & 0x78u) >> 3u;
    uint mantissa = code & 0x07u;
    if ((code & 0x7fu) == 0x7fu) {
        return sign * NAN;
    }
    float magnitude = field == 0u
        ? float(mantissa) * exp2(-9.0f)
        : ldexp(1.0f + float(mantissa) * 0.125f, int(field) - 7);
    return sign * magnitude;
}

float decode_e8m0(uchar code) {
    if (code == 0u) {
        return 0.0f;
    }
    return exp2(float(int(code) - 127));
}

// One threadgroup owns one token. The route record is 8 ids then 8 floats.
kernel void router8_rows(
    device const half* logits [[buffer(0)]],
    device uchar* route [[buffer(1)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint token [[threadgroup_position_in_grid]])
{
    device const half* row = logits + token * 256u;
    threadgroup float vals[256];
    threadgroup float part_v[8];
    threadgroup uint part_i[8];
    threadgroup uint chosen[8];
    threadgroup float chosen_v[8];
    vals[tid] = float(row[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint pass = 0u; pass < 8u; ++pass) {
        float value = vals[tid];
        uint ident = tid;
        for (uint offset = 16u; offset > 0u; offset >>= 1u) {
            float other_v = simd_shuffle_xor(value, offset);
            uint other_i = simd_shuffle_xor(ident, offset);
            if (other_v > value || (other_v == value && other_i < ident)) {
                value = other_v;
                ident = other_i;
            }
        }
        if (lane == 0u) {
            part_v[simd] = value;
            part_i[simd] = ident;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float best = part_v[0];
            uint best_i = part_i[0];
            for (uint group = 1u; group < 8u; ++group) {
                if (part_v[group] > best || (part_v[group] == best && part_i[group] < best_i)) {
                    best = part_v[group];
                    best_i = part_i[group];
                }
            }
            chosen[pass] = best_i;
            chosen_v[pass] = best;
            vals[best_i] = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid != 0u) {
        return;
    }
    float peak = chosen_v[0];
    float sum = 0.0f;
    float raised[8];
    for (uint k = 0u; k < 8u; ++k) {
        raised[k] = exp(chosen_v[k] - peak);
        sum += raised[k];
    }
    device uint* index = (device uint*)(route + token * 64u);
    device float* weight = (device float*)(route + token * 64u + 32u);
    for (uint k = 0u; k < 8u; ++k) {
        index[k] = chosen[k];
        weight[k] = raised[k] / sum;
    }
}

kernel void shared_scale_rows(
    device const half* hidden [[buffer(0)]],
    device const half* weight [[buffer(1)]],
    device const half* down [[buffer(2)]],
    device half* acc [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint token [[threadgroup_position_in_grid]])
{
    device const half* row = hidden + token * 2048u;
    device const half4* h = (device const half4*)row;
    device const half4* w = (device const half4*)weight;
    float dot = 0.0f;
    for (uint i = lane; i < 512u; i += 32u) {
        half4 a = h[i];
        half4 b = w[i];
        dot = fma(float(a.x), float(b.x), dot);
        dot = fma(float(a.y), float(b.y), dot);
        dot = fma(float(a.z), float(b.z), dot);
        dot = fma(float(a.w), float(b.w), dot);
    }
    float scale = 1.0f / (1.0f + exp(-simd_sum(dot)));
    device const half* down_row = down + token * 2048u;
    device half* acc_row = acc + token * 2048u;
    for (uint i = lane; i < 2048u; i += 32u) {
        acc_row[i] = half(float(acc_row[i]) + scale * float(down_row[i]));
    }
}

kernel void gather_f16(
    device const half* hidden [[buffer(0)]],
    device const uint* index [[buffer(1)]],
    device half* gather [[buffer(2)]],
    constant uint& width [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]],
    uint lanes [[threads_per_threadgroup]])
{
    uint token = index[row];
    for (uint col = lane; col < width; col += lanes) {
        gather[row * width + col] = hidden[token * width + col];
    }
}

// Sixteen packed rows per token: 128 E4M3 codes and four E8M0 scales.
kernel void ngram_restore(
    device const uchar* raw [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = count * 2048u;
    if (gid >= total) {
        return;
    }
    uint token = gid / 2048u;
    uint lane = gid - token * 2048u;
    uint head = lane / 128u;
    uint col = lane - head * 128u;
    uint at = (token * 16u + head) * 132u;
    float value = decode_e4m3(raw[at + col]) * decode_e8m0(raw[at + 128u + col / 32u]);
    dst[gid] = half(value);
}

// Gate is sigmoid of the signed square root of the branch dot. Value is shared.
kernel void ple_gate(
    device const half* value [[buffer(0)]],
    device const half* key [[buffer(1)]],
    device const half* query [[buffer(2)]],
    device half* dst [[buffer(3)]],
    constant uint& count [[buffer(4)]],
    constant uint& value_stride [[buffer(5)]],
    uint token [[threadgroup_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]],
    uint lanes [[threads_per_threadgroup]])
{
    if (token >= count) {
        return;
    }
    threadgroup float scratch[256];
    for (uint branch = 0u; branch < 4u; ++branch) {
        uint base = token * 8192u + branch * 2048u;
        float sum = 0.0f;
        for (uint i = lane; i < 2048u; i += lanes) {
            sum += float(key[base + i]) * float(query[base + i]);
        }
        scratch[lane] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint step = lanes / 2u; step > 0u; step >>= 1u) {
            if (lane < step) {
                scratch[lane] += scratch[lane + step];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float score = scratch[0] * rsqrt(2048.0f);
        float magnitude = sqrt(max(fabs(score), 1e-6f));
        float signed_score = score == 0.0f ? 0.0f : copysign(magnitude, score);
        float gate = 1.0f / (1.0f + exp(-signed_score));
        for (uint i = lane; i < 2048u; i += lanes) {
            float item = float(value[token * value_stride + i]);
            dst[base + i] = half(gate * item);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Nine-deep history. Taps are frames 0, 3, and 6, then the current frame.
kernel void ple_conv_span(
    device const half* current [[buffer(0)]],
    device half* history [[buffer(1)]],
    device const half* weight [[buffer(2)]],
    device half* out [[buffer(3)]],
    constant uint& count [[buffer(4)]],
    uint channel [[thread_position_in_grid]])
{
    if (channel >= 8192u) {
        return;
    }
    float hist[9];
    for (uint frame = 0u; frame < 9u; ++frame) {
        hist[frame] = float(history[frame * 8192u + channel]);
    }
    float w0 = float(weight[channel * 4u]);
    float w1 = float(weight[channel * 4u + 1u]);
    float w2 = float(weight[channel * 4u + 2u]);
    float w3 = float(weight[channel * 4u + 3u]);
    for (uint token = 0u; token < count; ++token) {
        float value = float(current[token * 8192u + channel]);
        float acc = w0 * hist[0] + w1 * hist[3] + w2 * hist[6] + w3 * value;
        acc = clamp(acc, -40.0f, 40.0f);
        out[token * 8192u + channel] = half(acc / (1.0f + exp(-acc)));
        for (uint frame = 0u; frame < 8u; ++frame) {
            hist[frame] = hist[frame + 1u];
        }
        hist[8] = value;
    }
    for (uint frame = 0u; frame < 9u; ++frame) {
        history[frame * 8192u + channel] = half(hist[frame]);
    }
}
