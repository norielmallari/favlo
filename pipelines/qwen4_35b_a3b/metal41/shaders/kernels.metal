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

constant float QWEN4_E4M3_LUT[256] = {
    0.00000000e+00f, 1.95312500e-03f, 3.90625000e-03f, 5.85937500e-03f,
    7.81250000e-03f, 9.76562500e-03f, 1.17187500e-02f, 1.36718750e-02f,
    1.56250000e-02f, 1.75781250e-02f, 1.95312500e-02f, 2.14843750e-02f,
    2.34375000e-02f, 2.53906250e-02f, 2.73437500e-02f, 2.92968750e-02f,
    3.12500000e-02f, 3.51562500e-02f, 3.90625000e-02f, 4.29687500e-02f,
    4.68750000e-02f, 5.07812500e-02f, 5.46875000e-02f, 5.85937500e-02f,
    6.25000000e-02f, 7.03125000e-02f, 7.81250000e-02f, 8.59375000e-02f,
    9.37500000e-02f, 1.01562500e-01f, 1.09375000e-01f, 1.17187500e-01f,
    1.25000000e-01f, 1.40625000e-01f, 1.56250000e-01f, 1.71875000e-01f,
    1.87500000e-01f, 2.03125000e-01f, 2.18750000e-01f, 2.34375000e-01f,
    2.50000000e-01f, 2.81250000e-01f, 3.12500000e-01f, 3.43750000e-01f,
    3.75000000e-01f, 4.06250000e-01f, 4.37500000e-01f, 4.68750000e-01f,
    5.00000000e-01f, 5.62500000e-01f, 6.25000000e-01f, 6.87500000e-01f,
    7.50000000e-01f, 8.12500000e-01f, 8.75000000e-01f, 9.37500000e-01f,
    1.00000000e+00f, 1.12500000e+00f, 1.25000000e+00f, 1.37500000e+00f,
    1.50000000e+00f, 1.62500000e+00f, 1.75000000e+00f, 1.87500000e+00f,
    2.00000000e+00f, 2.25000000e+00f, 2.50000000e+00f, 2.75000000e+00f,
    3.00000000e+00f, 3.25000000e+00f, 3.50000000e+00f, 3.75000000e+00f,
    4.00000000e+00f, 4.50000000e+00f, 5.00000000e+00f, 5.50000000e+00f,
    6.00000000e+00f, 6.50000000e+00f, 7.00000000e+00f, 7.50000000e+00f,
    8.00000000e+00f, 9.00000000e+00f, 1.00000000e+01f, 1.10000000e+01f,
    1.20000000e+01f, 1.30000000e+01f, 1.40000000e+01f, 1.50000000e+01f,
    1.60000000e+01f, 1.80000000e+01f, 2.00000000e+01f, 2.20000000e+01f,
    2.40000000e+01f, 2.60000000e+01f, 2.80000000e+01f, 3.00000000e+01f,
    3.20000000e+01f, 3.60000000e+01f, 4.00000000e+01f, 4.40000000e+01f,
    4.80000000e+01f, 5.20000000e+01f, 5.60000000e+01f, 6.00000000e+01f,
    6.40000000e+01f, 7.20000000e+01f, 8.00000000e+01f, 8.80000000e+01f,
    9.60000000e+01f, 1.04000000e+02f, 1.12000000e+02f, 1.20000000e+02f,
    1.28000000e+02f, 1.44000000e+02f, 1.60000000e+02f, 1.76000000e+02f,
    1.92000000e+02f, 2.08000000e+02f, 2.24000000e+02f, 2.40000000e+02f,
    2.56000000e+02f, 2.88000000e+02f, 3.20000000e+02f, 3.52000000e+02f,
    3.84000000e+02f, 4.16000000e+02f, 4.48000000e+02f, 0.00000000e+00f,
    -0.00000000e+00f, -1.95312500e-03f, -3.90625000e-03f, -5.85937500e-03f,
    -7.81250000e-03f, -9.76562500e-03f, -1.17187500e-02f, -1.36718750e-02f,
    -1.56250000e-02f, -1.75781250e-02f, -1.95312500e-02f, -2.14843750e-02f,
    -2.34375000e-02f, -2.53906250e-02f, -2.73437500e-02f, -2.92968750e-02f,
    -3.12500000e-02f, -3.51562500e-02f, -3.90625000e-02f, -4.29687500e-02f,
    -4.68750000e-02f, -5.07812500e-02f, -5.46875000e-02f, -5.85937500e-02f,
    -6.25000000e-02f, -7.03125000e-02f, -7.81250000e-02f, -8.59375000e-02f,
    -9.37500000e-02f, -1.01562500e-01f, -1.09375000e-01f, -1.17187500e-01f,
    -1.25000000e-01f, -1.40625000e-01f, -1.56250000e-01f, -1.71875000e-01f,
    -1.87500000e-01f, -2.03125000e-01f, -2.18750000e-01f, -2.34375000e-01f,
    -2.50000000e-01f, -2.81250000e-01f, -3.12500000e-01f, -3.43750000e-01f,
    -3.75000000e-01f, -4.06250000e-01f, -4.37500000e-01f, -4.68750000e-01f,
    -5.00000000e-01f, -5.62500000e-01f, -6.25000000e-01f, -6.87500000e-01f,
    -7.50000000e-01f, -8.12500000e-01f, -8.75000000e-01f, -9.37500000e-01f,
    -1.00000000e+00f, -1.12500000e+00f, -1.25000000e+00f, -1.37500000e+00f,
    -1.50000000e+00f, -1.62500000e+00f, -1.75000000e+00f, -1.87500000e+00f,
    -2.00000000e+00f, -2.25000000e+00f, -2.50000000e+00f, -2.75000000e+00f,
    -3.00000000e+00f, -3.25000000e+00f, -3.50000000e+00f, -3.75000000e+00f,
    -4.00000000e+00f, -4.50000000e+00f, -5.00000000e+00f, -5.50000000e+00f,
    -6.00000000e+00f, -6.50000000e+00f, -7.00000000e+00f, -7.50000000e+00f,
    -8.00000000e+00f, -9.00000000e+00f, -1.00000000e+01f, -1.10000000e+01f,
    -1.20000000e+01f, -1.30000000e+01f, -1.40000000e+01f, -1.50000000e+01f,
    -1.60000000e+01f, -1.80000000e+01f, -2.00000000e+01f, -2.20000000e+01f,
    -2.40000000e+01f, -2.60000000e+01f, -2.80000000e+01f, -3.00000000e+01f,
    -3.20000000e+01f, -3.60000000e+01f, -4.00000000e+01f, -4.40000000e+01f,
    -4.80000000e+01f, -5.20000000e+01f, -5.60000000e+01f, -6.00000000e+01f,
    -6.40000000e+01f, -7.20000000e+01f, -8.00000000e+01f, -8.80000000e+01f,
    -9.60000000e+01f, -1.04000000e+02f, -1.12000000e+02f, -1.20000000e+02f,
    -1.28000000e+02f, -1.44000000e+02f, -1.60000000e+02f, -1.76000000e+02f,
    -1.92000000e+02f, -2.08000000e+02f, -2.24000000e+02f, -2.40000000e+02f,
    -2.56000000e+02f, -2.88000000e+02f, -3.20000000e+02f, -3.52000000e+02f,
    -3.84000000e+02f, -4.16000000e+02f, -4.48000000e+02f, 0.00000000e+00f,
};

constant float QWEN4_E8M0_LUT[256] = {
    0.00000000e+00f, 1.17549435e-38f, 2.35098870e-38f, 4.70197740e-38f,
    9.40395481e-38f, 1.88079096e-37f, 3.76158192e-37f, 7.52316385e-37f,
    1.50463277e-36f, 3.00926554e-36f, 6.01853108e-36f, 1.20370622e-35f,
    2.40741243e-35f, 4.81482486e-35f, 9.62964972e-35f, 1.92592994e-34f,
    3.85185989e-34f, 7.70371978e-34f, 1.54074396e-33f, 3.08148791e-33f,
    6.16297582e-33f, 1.23259516e-32f, 2.46519033e-32f, 4.93038066e-32f,
    9.86076132e-32f, 1.97215226e-31f, 3.94430453e-31f, 7.88860905e-31f,
    1.57772181e-30f, 3.15544362e-30f, 6.31088724e-30f, 1.26217745e-29f,
    2.52435490e-29f, 5.04870979e-29f, 1.00974196e-28f, 2.01948392e-28f,
    4.03896783e-28f, 8.07793567e-28f, 1.61558713e-27f, 3.23117427e-27f,
    6.46234854e-27f, 1.29246971e-26f, 2.58493941e-26f, 5.16987883e-26f,
    1.03397577e-25f, 2.06795153e-25f, 4.13590306e-25f, 8.27180613e-25f,
    1.65436123e-24f, 3.30872245e-24f, 6.61744490e-24f, 1.32348898e-23f,
    2.64697796e-23f, 5.29395592e-23f, 1.05879118e-22f, 2.11758237e-22f,
    4.23516474e-22f, 8.47032947e-22f, 1.69406589e-21f, 3.38813179e-21f,
    6.77626358e-21f, 1.35525272e-20f, 2.71050543e-20f, 5.42101086e-20f,
    1.08420217e-19f, 2.16840434e-19f, 4.33680869e-19f, 8.67361738e-19f,
    1.73472348e-18f, 3.46944695e-18f, 6.93889390e-18f, 1.38777878e-17f,
    2.77555756e-17f, 5.55111512e-17f, 1.11022302e-16f, 2.22044605e-16f,
    4.44089210e-16f, 8.88178420e-16f, 1.77635684e-15f, 3.55271368e-15f,
    7.10542736e-15f, 1.42108547e-14f, 2.84217094e-14f, 5.68434189e-14f,
    1.13686838e-13f, 2.27373675e-13f, 4.54747351e-13f, 9.09494702e-13f,
    1.81898940e-12f, 3.63797881e-12f, 7.27595761e-12f, 1.45519152e-11f,
    2.91038305e-11f, 5.82076609e-11f, 1.16415322e-10f, 2.32830644e-10f,
    4.65661287e-10f, 9.31322575e-10f, 1.86264515e-09f, 3.72529030e-09f,
    7.45058060e-09f, 1.49011612e-08f, 2.98023224e-08f, 5.96046448e-08f,
    1.19209290e-07f, 2.38418579e-07f, 4.76837158e-07f, 9.53674316e-07f,
    1.90734863e-06f, 3.81469727e-06f, 7.62939453e-06f, 1.52587891e-05f,
    3.05175781e-05f, 6.10351562e-05f, 1.22070312e-04f, 2.44140625e-04f,
    4.88281250e-04f, 9.76562500e-04f, 1.95312500e-03f, 3.90625000e-03f,
    7.81250000e-03f, 1.56250000e-02f, 3.12500000e-02f, 6.25000000e-02f,
    1.25000000e-01f, 2.50000000e-01f, 5.00000000e-01f, 1.00000000e+00f,
    2.00000000e+00f, 4.00000000e+00f, 8.00000000e+00f, 1.60000000e+01f,
    3.20000000e+01f, 6.40000000e+01f, 1.28000000e+02f, 2.56000000e+02f,
    5.12000000e+02f, 1.02400000e+03f, 2.04800000e+03f, 4.09600000e+03f,
    8.19200000e+03f, 1.63840000e+04f, 3.27680000e+04f, 6.55360000e+04f,
    1.31072000e+05f, 2.62144000e+05f, 5.24288000e+05f, 1.04857600e+06f,
    2.09715200e+06f, 4.19430400e+06f, 8.38860800e+06f, 1.67772160e+07f,
    3.35544320e+07f, 6.71088640e+07f, 1.34217728e+08f, 2.68435456e+08f,
    5.36870912e+08f, 1.07374182e+09f, 2.14748365e+09f, 4.29496730e+09f,
    8.58993459e+09f, 1.71798692e+10f, 3.43597384e+10f, 6.87194767e+10f,
    1.37438953e+11f, 2.74877907e+11f, 5.49755814e+11f, 1.09951163e+12f,
    2.19902326e+12f, 4.39804651e+12f, 8.79609302e+12f, 1.75921860e+13f,
    3.51843721e+13f, 7.03687442e+13f, 1.40737488e+14f, 2.81474977e+14f,
    5.62949953e+14f, 1.12589991e+15f, 2.25179981e+15f, 4.50359963e+15f,
    9.00719925e+15f, 1.80143985e+16f, 3.60287970e+16f, 7.20575940e+16f,
    1.44115188e+17f, 2.88230376e+17f, 5.76460752e+17f, 1.15292150e+18f,
    2.30584301e+18f, 4.61168602e+18f, 9.22337204e+18f, 1.84467441e+19f,
    3.68934881e+19f, 7.37869763e+19f, 1.47573953e+20f, 2.95147905e+20f,
    5.90295810e+20f, 1.18059162e+21f, 2.36118324e+21f, 4.72236648e+21f,
    9.44473297e+21f, 1.88894659e+22f, 3.77789319e+22f, 7.55578637e+22f,
    1.51115727e+23f, 3.02231455e+23f, 6.04462910e+23f, 1.20892582e+24f,
    2.41785164e+24f, 4.83570328e+24f, 9.67140656e+24f, 1.93428131e+25f,
    3.86856262e+25f, 7.73712525e+25f, 1.54742505e+26f, 3.09485010e+26f,
    6.18970020e+26f, 1.23794004e+27f, 2.47588008e+27f, 4.95176016e+27f,
    9.90352031e+27f, 1.98070406e+28f, 3.96140813e+28f, 7.92281625e+28f,
    1.58456325e+29f, 3.16912650e+29f, 6.33825300e+29f, 1.26765060e+30f,
    2.53530120e+30f, 5.07060240e+30f, 1.01412048e+31f, 2.02824096e+31f,
    4.05648192e+31f, 8.11296384e+31f, 1.62259277e+32f, 3.24518554e+32f,
    6.49037107e+32f, 1.29807421e+33f, 2.59614843e+33f, 5.19229686e+33f,
    1.03845937e+34f, 2.07691874e+34f, 4.15383749e+34f, 8.30767497e+34f,
    1.66153499e+35f, 3.32306999e+35f, 6.64613998e+35f, 1.32922800e+36f,
    2.65845599e+36f, 5.31691198e+36f, 1.06338240e+37f, 2.12676479e+37f,
    4.25352959e+37f, 8.50705917e+37f, 1.70141183e+38f, 3.40282347e+38f,
};

static inline float qwen4_fp8_dot4(uint word, float scale, float a0, float a1, float a2, float a3) {
    float sum = QWEN4_E4M3_LUT[word & 255u] * a0;
    sum = fma(QWEN4_E4M3_LUT[(word >> 8u) & 255u], a1, sum);
    sum = fma(QWEN4_E4M3_LUT[(word >> 16u) & 255u], a2, sum);
    sum = fma(QWEN4_E4M3_LUT[word >> 24u], a3, sum);
    return sum * scale;
}

// Four output rows of one packed fp8 expert. Codes stay in the image.
// A zero scale byte is a zero block, matching the dense fp8 GEMV.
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
    uint words = inner >> 2u;
    for (uint i = lane; i < words; i += 32u) {
        uint k = i << 2u;
        uint block = k >> 5u;
        half4 loaded = *(device const half4*)(act + k);
        float4 a = float4(loaded);
        uint w0 = *(device const uint*)(rows + k);
        uint w1 = *(device const uint*)(rows + inner + k);
        uint w2 = *(device const uint*)(rows + inner * 2u + k);
        uint w3 = *(device const uint*)(rows + inner * 3u + k);
        acc.x = fma(qwen4_fp8_dot4(w0, QWEN4_E8M0_LUT[scales[block]], a.x, a.y, a.z, a.w), 1.0f, acc.x);
        acc.y = fma(qwen4_fp8_dot4(w1, QWEN4_E8M0_LUT[scales[blocks + block]], a.x, a.y, a.z, a.w), 1.0f, acc.y);
        acc.z = fma(qwen4_fp8_dot4(w2, QWEN4_E8M0_LUT[scales[blocks * 2u + block]], a.x, a.y, a.z, a.w), 1.0f, acc.z);
        acc.w = fma(qwen4_fp8_dot4(w3, QWEN4_E8M0_LUT[scales[blocks * 3u + block]], a.x, a.y, a.z, a.w), 1.0f, acc.w);
    }
    acc.x = simd_sum(acc.x);
    acc.y = simd_sum(acc.y);
    acc.z = simd_sum(acc.z);
    acc.w = simd_sum(acc.w);
    if (lane < 4u) {
        destination[tgid.y * 32u * cols + row0 + lane] = acc[lane];
    }
}

// Mixed decode. Thirty-two rows share one staged activation. Width 8 stays fp8.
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
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    uint row0 = tgid.x * 32u + sg * 4u;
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
    threadgroup half staged[2048];
    for (uint i = tid; i < inner; i += 256u) {
        staged[i] = act[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const uchar* codes = images + data;
    device const uchar* scales = images + scale_at;
    uint blocks = inner >> 5u;
    float4 acc = float4(0.0f);
    float4 acc2 = float4(0.0f);
    if (fp8) {
        device const uchar* rows = codes + (ulong)row0 * inner;
        device const uchar* row_scales = scales + (ulong)row0 * blocks;
        uint words = inner >> 2u;
        uint i = lane;
        for (; i + 32u < words; i += 64u) {
            uint k = i << 2u;
            uint block = k >> 5u;
            half4 loaded = *(threadgroup const half4*)(staged + k);
            float4 a = float4(loaded);
            acc.x = fma(qwen4_fp8_dot4(*(device const uint*)(rows + k), QWEN4_E8M0_LUT[row_scales[block]], a.x, a.y, a.z, a.w), 1.0f, acc.x);
            acc.y = fma(qwen4_fp8_dot4(*(device const uint*)(rows + inner + k), QWEN4_E8M0_LUT[row_scales[blocks + block]], a.x, a.y, a.z, a.w), 1.0f, acc.y);
            acc.z = fma(qwen4_fp8_dot4(*(device const uint*)(rows + inner * 2u + k), QWEN4_E8M0_LUT[row_scales[blocks * 2u + block]], a.x, a.y, a.z, a.w), 1.0f, acc.z);
            acc.w = fma(qwen4_fp8_dot4(*(device const uint*)(rows + inner * 3u + k), QWEN4_E8M0_LUT[row_scales[blocks * 3u + block]], a.x, a.y, a.z, a.w), 1.0f, acc.w);
            uint i2 = i + 32u;
            uint k2 = i2 << 2u;
            uint block2 = k2 >> 5u;
            half4 loaded2 = *(threadgroup const half4*)(staged + k2);
            float4 b = float4(loaded2);
            acc2.x = fma(qwen4_fp8_dot4(*(device const uint*)(rows + k2), QWEN4_E8M0_LUT[row_scales[block2]], b.x, b.y, b.z, b.w), 1.0f, acc2.x);
            acc2.y = fma(qwen4_fp8_dot4(*(device const uint*)(rows + inner + k2), QWEN4_E8M0_LUT[row_scales[blocks + block2]], b.x, b.y, b.z, b.w), 1.0f, acc2.y);
            acc2.z = fma(qwen4_fp8_dot4(*(device const uint*)(rows + inner * 2u + k2), QWEN4_E8M0_LUT[row_scales[blocks * 2u + block2]], b.x, b.y, b.z, b.w), 1.0f, acc2.z);
            acc2.w = fma(qwen4_fp8_dot4(*(device const uint*)(rows + inner * 3u + k2), QWEN4_E8M0_LUT[row_scales[blocks * 3u + block2]], b.x, b.y, b.z, b.w), 1.0f, acc2.w);
        }
        for (; i < words; i += 32u) {
            uint k = i << 2u;
            uint block = k >> 5u;
            half4 loaded = *(threadgroup const half4*)(staged + k);
            float4 a = float4(loaded);
            acc.x = fma(qwen4_fp8_dot4(*(device const uint*)(rows + k), QWEN4_E8M0_LUT[row_scales[block]], a.x, a.y, a.z, a.w), 1.0f, acc.x);
            acc.y = fma(qwen4_fp8_dot4(*(device const uint*)(rows + inner + k), QWEN4_E8M0_LUT[row_scales[blocks + block]], a.x, a.y, a.z, a.w), 1.0f, acc.y);
            acc.z = fma(qwen4_fp8_dot4(*(device const uint*)(rows + inner * 2u + k), QWEN4_E8M0_LUT[row_scales[blocks * 2u + block]], a.x, a.y, a.z, a.w), 1.0f, acc.z);
            acc.w = fma(qwen4_fp8_dot4(*(device const uint*)(rows + inner * 3u + k), QWEN4_E8M0_LUT[row_scales[blocks * 3u + block]], a.x, a.y, a.z, a.w), 1.0f, acc.w);
        }
    } else {
        uint stride = inner >> 1u;
        device const uchar* rows = codes + (ulong)row0 * stride;
        device const uchar* row_scales = scales + (ulong)row0 * blocks;
        uint words = inner >> 3u;
        uint i = lane;
        for (; i + 32u < words; i += 64u) {
            uint block = i >> 2u;
            uint k = i << 3u;
            half4 h0 = *(threadgroup const half4*)(staged + k);
            half4 h1 = *(threadgroup const half4*)(staged + k + 4u);
            float4 a0 = float4(h0);
            float4 a1 = float4(h1);
            acc.x = fma(QWEN4_E8M0_LUT[row_scales[block]], qwen4_fp4_dot(((device const uint*)rows)[i], a0, a1), acc.x);
            acc.y = fma(QWEN4_E8M0_LUT[row_scales[blocks + block]], qwen4_fp4_dot(((device const uint*)(rows + stride))[i], a0, a1), acc.y);
            acc.z = fma(QWEN4_E8M0_LUT[row_scales[blocks * 2u + block]], qwen4_fp4_dot(((device const uint*)(rows + stride * 2u))[i], a0, a1), acc.z);
            acc.w = fma(QWEN4_E8M0_LUT[row_scales[blocks * 3u + block]], qwen4_fp4_dot(((device const uint*)(rows + stride * 3u))[i], a0, a1), acc.w);
            uint i2 = i + 32u;
            uint block2 = i2 >> 2u;
            uint k2 = i2 << 3u;
            half4 g0 = *(threadgroup const half4*)(staged + k2);
            half4 g1 = *(threadgroup const half4*)(staged + k2 + 4u);
            float4 b0 = float4(g0);
            float4 b1 = float4(g1);
            acc2.x = fma(QWEN4_E8M0_LUT[row_scales[block2]], qwen4_fp4_dot(((device const uint*)rows)[i2], b0, b1), acc2.x);
            acc2.y = fma(QWEN4_E8M0_LUT[row_scales[blocks + block2]], qwen4_fp4_dot(((device const uint*)(rows + stride))[i2], b0, b1), acc2.y);
            acc2.z = fma(QWEN4_E8M0_LUT[row_scales[blocks * 2u + block2]], qwen4_fp4_dot(((device const uint*)(rows + stride * 2u))[i2], b0, b1), acc2.z);
            acc2.w = fma(QWEN4_E8M0_LUT[row_scales[blocks * 3u + block2]], qwen4_fp4_dot(((device const uint*)(rows + stride * 3u))[i2], b0, b1), acc2.w);
        }
        for (; i < words; i += 32u) {
            uint block = i >> 2u;
            uint k = i << 3u;
            half4 h0 = *(threadgroup const half4*)(staged + k);
            half4 h1 = *(threadgroup const half4*)(staged + k + 4u);
            float4 a0 = float4(h0);
            float4 a1 = float4(h1);
            acc.x = fma(QWEN4_E8M0_LUT[row_scales[block]], qwen4_fp4_dot(((device const uint*)rows)[i], a0, a1), acc.x);
            acc.y = fma(QWEN4_E8M0_LUT[row_scales[blocks + block]], qwen4_fp4_dot(((device const uint*)(rows + stride))[i], a0, a1), acc.y);
            acc.z = fma(QWEN4_E8M0_LUT[row_scales[blocks * 2u + block]], qwen4_fp4_dot(((device const uint*)(rows + stride * 2u))[i], a0, a1), acc.z);
            acc.w = fma(QWEN4_E8M0_LUT[row_scales[blocks * 3u + block]], qwen4_fp4_dot(((device const uint*)(rows + stride * 3u))[i], a0, a1), acc.w);
        }
    }
    acc += acc2;
    acc.x = simd_sum(acc.x);
    acc.y = simd_sum(acc.y);
    acc.z = simd_sum(acc.z);
    acc.w = simd_sum(acc.w);
    if (lane < 4u) {
        destination[tgid.y * 32u * cols + row0 + lane] = acc[lane];
    }
}

// Pure-fp4 decode. Thirty-two rows share one staged activation.
kernel void gemv_fp4_pure(
    device const half* activation [[buffer(0)]],
    device const uchar* images [[buffer(1)]],
    device const ulong* offsets [[buffer(2)]],
    device const uint* ids [[buffer(3)]],
    device float* destination [[buffer(4)]],
    constant uint& cols [[buffer(5)]],
    constant uint& inner [[buffer(6)]],
    constant uint& layer [[buffer(7)]],
    constant uint& mode [[buffer(8)]],
    constant uint& act_stride [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    uint row0 = tgid.x * 32u + sg * 4u;
    uint slot = layer * 256u + ids[tgid.y];
    ulong data = offsets[slot];
    ulong scale_at = data + 1048576u;
    if (mode == 1u) {
        data += 1048576u + 65536u;
        scale_at = data + 524288u;
    }
    device const half* act = activation + (act_stride == 0u ? 0u : tgid.y * act_stride);
    threadgroup half staged[2048];
    for (uint i = tid; i < inner; i += 256u) {
        staged[i] = act[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint stride = inner >> 1u;
    uint blocks = inner >> 5u;
    device const uchar* codes = images + data;
    device const uchar* scales = images + scale_at;
    device const uchar* rows = codes + (ulong)row0 * stride;
    device const uchar* row_scales = scales + (ulong)row0 * blocks;
    float4 acc = float4(0.0f);
    float4 acc2 = float4(0.0f);
    uint words = inner >> 3u;
    uint i = lane;
    for (; i + 32u < words; i += 64u) {
        uint block = i >> 2u;
        uint k = i << 3u;
        half4 h0 = *(threadgroup const half4*)(staged + k);
        half4 h1 = *(threadgroup const half4*)(staged + k + 4u);
        float4 a0 = float4(h0);
        float4 a1 = float4(h1);
        acc.x = fma(
            QWEN4_E8M0_LUT[row_scales[block]],
            qwen4_fp4_dot(((device const uint*)rows)[i], a0, a1),
            acc.x);
        acc.y = fma(
            QWEN4_E8M0_LUT[row_scales[blocks + block]],
            qwen4_fp4_dot(((device const uint*)(rows + stride))[i], a0, a1),
            acc.y);
        acc.z = fma(
            QWEN4_E8M0_LUT[row_scales[blocks * 2u + block]],
            qwen4_fp4_dot(((device const uint*)(rows + stride * 2u))[i], a0, a1),
            acc.z);
        acc.w = fma(
            QWEN4_E8M0_LUT[row_scales[blocks * 3u + block]],
            qwen4_fp4_dot(((device const uint*)(rows + stride * 3u))[i], a0, a1),
            acc.w);
        uint i2 = i + 32u;
        uint block2 = i2 >> 2u;
        uint k2 = i2 << 3u;
        half4 g0 = *(threadgroup const half4*)(staged + k2);
        half4 g1 = *(threadgroup const half4*)(staged + k2 + 4u);
        float4 b0 = float4(g0);
        float4 b1 = float4(g1);
        acc2.x = fma(
            QWEN4_E8M0_LUT[row_scales[block2]],
            qwen4_fp4_dot(((device const uint*)rows)[i2], b0, b1),
            acc2.x);
        acc2.y = fma(
            QWEN4_E8M0_LUT[row_scales[blocks + block2]],
            qwen4_fp4_dot(((device const uint*)(rows + stride))[i2], b0, b1),
            acc2.y);
        acc2.z = fma(
            QWEN4_E8M0_LUT[row_scales[blocks * 2u + block2]],
            qwen4_fp4_dot(((device const uint*)(rows + stride * 2u))[i2], b0, b1),
            acc2.z);
        acc2.w = fma(
            QWEN4_E8M0_LUT[row_scales[blocks * 3u + block2]],
            qwen4_fp4_dot(((device const uint*)(rows + stride * 3u))[i2], b0, b1),
            acc2.w);
    }
    for (; i < words; i += 32u) {
        uint block = i >> 2u;
        uint k = i << 3u;
        half4 h0 = *(threadgroup const half4*)(staged + k);
        half4 h1 = *(threadgroup const half4*)(staged + k + 4u);
        float4 a0 = float4(h0);
        float4 a1 = float4(h1);
        acc.x = fma(
            QWEN4_E8M0_LUT[row_scales[block]],
            qwen4_fp4_dot(((device const uint*)rows)[i], a0, a1),
            acc.x);
        acc.y = fma(
            QWEN4_E8M0_LUT[row_scales[blocks + block]],
            qwen4_fp4_dot(((device const uint*)(rows + stride))[i], a0, a1),
            acc.y);
        acc.z = fma(
            QWEN4_E8M0_LUT[row_scales[blocks * 2u + block]],
            qwen4_fp4_dot(((device const uint*)(rows + stride * 2u))[i], a0, a1),
            acc.z);
        acc.w = fma(
            QWEN4_E8M0_LUT[row_scales[blocks * 3u + block]],
            qwen4_fp4_dot(((device const uint*)(rows + stride * 3u))[i], a0, a1),
            acc.w);
    }
    acc += acc2;
    acc.x = simd_sum(acc.x);
    acc.y = simd_sum(acc.y);
    acc.z = simd_sum(acc.z);
    acc.w = simd_sum(acc.w);
    if (lane < 4u) {
        destination[tgid.y * 32u * cols + row0 + lane] = acc[lane];
    }
}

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

// Every head of one attention norm, in place. Same sum and gain as rmsnorm_f16.
kernel void rmsnorm_heads(
    device half* data [[buffer(0)]],
    device const half* gain [[buffer(1)]],
    constant uint& width [[buffer(2)]],
    constant float& eps [[buffer(3)]],
    uint head [[threadgroup_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]],
    uint lanes [[threads_per_threadgroup]])
{
    uint base = head * width;
    float sum = 0.0f;
    for (uint i = lane; i < width; i += lanes) {
        float value = float(data[base + i]);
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
    float scale = rsqrt(scratch[0] / float(width) + eps);
    for (uint i = lane; i < width; i += lanes) {
        float value = float(data[base + i]) * scale;
        data[base + i] = half(value * (1.0f + float(gain[i])));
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

// Decode recurrence. Query and key L2, the head repeat, and the decay live in this
// kernel. Query scale is 1/sqrt(128). The half store matches l2_heads.
kernel void gdn_fused(
    device float* state [[buffer(0)]],
    device const half* qkv [[buffer(1)]],
    device const half* proj_a [[buffer(2)]],
    device const half* proj_b [[buffer(3)]],
    device const half* log_a [[buffer(4)]],
    device const half* bias [[buffer(5)]],
    device half* out [[buffer(6)]],
    constant uint& slot [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    uint row = tgid.x;
    uint head = tgid.y;
    uint source = head >> 1u;
    uint col = lane * 4u;
    device const half* query_row = qkv + source * 128u + col;
    device const half* key_row = qkv + 2048u + source * 128u + col;
    float4 query_raw = float4(float(query_row[0]), float(query_row[1]), float(query_row[2]), float(query_row[3]));
    float4 key_raw = float4(float(key_row[0]), float(key_row[1]), float(key_row[2]), float(key_row[3]));
    float query_scale = rsqrt(simd_sum(dot(query_raw, query_raw)) + 1e-6f) * 0.0883883476f;
    float key_scale = rsqrt(simd_sum(dot(key_raw, key_raw)) + 1e-6f);
    float4 query_v = float4(
        float(half(query_raw.x * query_scale)),
        float(half(query_raw.y * query_scale)),
        float(half(query_raw.z * query_scale)),
        float(half(query_raw.w * query_scale)));
    float4 step = float4(
        float(half(key_raw.x * key_scale)),
        float(half(key_raw.y * key_scale)),
        float(half(key_raw.z * key_scale)),
        float(half(key_raw.w * key_scale)));
    float shifted = clamp(float(proj_a[head]) + float(bias[head]), -20.0f, 20.0f);
    float alpha = exp(-exp(float(log_a[head])) * log(1.0f + exp(shifted)));
    float gain = 1.0f / (1.0f + exp(-float(proj_b[head])));
    device float* rec = state + ((ulong)(slot * 32u + head) * 16384u) + row * 128u + col;
    float4 stored = *(device const float4*)rec;
    float pred = simd_sum(alpha * dot(stored, step));
    float error = float(qkv[4096u + head * 128u + row]) - pred;
    float4 next = alpha * stored + (gain * error) * step;
    *(device float4*)rec = next;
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

// Conv, the history roll, and SiLU. The roll keeps the pre-activation half.
kernel void conv_silu(
    device half* current [[buffer(0)]],
    device half* history [[buffer(1)]],
    device const half* weight [[buffer(2)]],
    constant uint& width [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= width) {
        return;
    }
    half raw = current[gid];
    float value = float(raw);
    float acc = float(weight[gid * 4u + 3u]) * value;
    acc += float(weight[gid * 4u]) * float(history[gid]);
    acc += float(weight[gid * 4u + 1u]) * float(history[width + gid]);
    acc += float(weight[gid * 4u + 2u]) * float(history[2u * width + gid]);
    half mid = history[width + gid];
    half newest = history[2u * width + gid];
    history[gid] = mid;
    history[width + gid] = newest;
    history[2u * width + gid] = raw;
    half linear = half(acc);
    float opened = float(linear);
    current[gid] = half(opened / (1.0f + exp(-opened)));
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

kernel void copy_f16x4(
    device const half4* src [[buffer(0)]],
    device half4* dst [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    dst[gid] = src[gid];
}

kernel void copy_u32(
    device const uint* src [[buffer(0)]],
    device uint* dst [[buffer(1)]],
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

// Eight query heads of one key/value head, packed as [token, head, 256].
kernel void pack_queries(
    device const half* query [[buffer(0)]],
    device half* packed [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    constant uint& kv [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= count * 8u * 256u) {
        return;
    }
    uint row = gid / 256u;
    uint lane = gid - row * 256u;
    uint token = row >> 3u;
    uint local = row & 7u;
    uint head = kv * 8u + local;
    packed[gid] = query[(token * 16u + head) * 256u + lane];
}

// Copy ``rows`` of 256 from a cache plane and zero the tile padding.
kernel void copy_rows(
    device const half* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint& rows [[buffer(2)]],
    constant uint& padded [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint row = gid >> 8u;
    uint col = gid & 255u;
    if (row >= padded) {
        return;
    }
    dst[gid] = row < rows ? src[row * 256u + col] : half(0.0);
}

kernel void attend_clear(
    device float* row_max [[buffer(0)]],
    device float* row_sum [[buffer(1)]],
    device float* row_out [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < rows * 256u) {
        row_out[gid] = 0.0f;
    }
    if (gid < rows) {
        row_max[gid] = -INFINITY;
        row_sum[gid] = 0.0f;
    }
}

// Fold one key window into the running softmax. A causal window hides keys
// after this token; a prefix window does not. Padded columns stay zero.
kernel void attend_window(
    device const float* scores [[buffer(0)]],
    device half* probs [[buffer(1)]],
    device float* row_max [[buffer(2)]],
    device float* row_sum [[buffer(3)]],
    device float* row_out [[buffer(4)]],
    constant uint& rows [[buffer(5)]],
    constant uint& valid [[buffer(6)]],
    constant uint& padded [[buffer(7)]],
    constant uint& stride [[buffer(8)]],
    constant uint& causal [[buffer(9)]],
    uint row [[thread_position_in_grid]])
{
    if (row >= rows) {
        return;
    }
    uint limit = valid;
    if (causal != 0u) {
        limit = min(valid, (row >> 3u) + 1u);
    }
    float window_max = -INFINITY;
    for (uint col = 0u; col < limit; ++col) {
        window_max = max(window_max, scores[row * stride + col] * 0.0625f);
    }
    float previous = row_max[row];
    float next = max(previous, window_max);
    float scale = exp(previous - next);
    float sum = row_sum[row] * scale;
    for (uint col = 0u; col < padded; ++col) {
        half stored = half(0.0);
        if (col < limit) {
            stored = half(exp(scores[row * stride + col] * 0.0625f - next));
            sum += float(stored);
        }
        probs[row * padded + col] = stored;
    }
    for (uint lane = 0u; lane < 256u; ++lane) {
        row_out[row * 256u + lane] *= scale;
    }
    row_max[row] = next;
    row_sum[row] = sum;
}

// [rows, 256] to [256, rows], so the value mix is one matmul2d.
kernel void transpose_half(
    device const half* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint& rows [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint col = gid >> 8u;
    uint lane = gid & 255u;
    if (col >= rows) {
        return;
    }
    dst[lane * rows + col] = src[col * 256u + lane];
}

kernel void attend_add(
    device float* row_out [[buffer(0)]],
    device const float* contrib [[buffer(1)]],
    constant uint& rows [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= rows * 256u) {
        return;
    }
    row_out[gid] += contrib[gid];
}

// Write the normalized mix back into the query-head layout.
kernel void attend_store(
    device const float* row_sum [[buffer(0)]],
    device const float* row_out [[buffer(1)]],
    device half* destination [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    constant uint& kv [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    uint row = gid >> 8u;
    uint lane = gid & 255u;
    if (row >= count * 8u) {
        return;
    }
    uint token = row >> 3u;
    uint local = row & 7u;
    uint head = kv * 8u + local;
    float inv = row_sum[row] == 0.0f ? 0.0f : 1.0f / row_sum[row];
    destination[(token * 16u + head) * 256u + lane] = half(row_out[gid] * inv);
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

kernel void ngram_half(
    device const half* raw [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = count * 2048u;
    if (gid >= total) {
        return;
    }
    dst[gid] = raw[gid];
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

// Four packed streams, one threadgroup each. Same scale as rmsnorm_f16.
kernel void rmsnorm4(
    device const half* src [[buffer(0)]],
    device const half* gain [[buffer(1)]],
    device half* dst [[buffer(2)]],
    constant uint& width [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    uint branch [[threadgroup_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]],
    uint lanes [[threads_per_threadgroup]])
{
    float sum = 0.0f;
    uint base = branch * width;
    for (uint i = lane; i < width; i += lanes) {
        float value = float(src[base + i]);
        sum += value * value;
    }
    sum = simd_sum(sum);
    threadgroup float scratch[8];
    uint sg = lane / 32u;
    uint simd_lane = lane & 31u;
    if (simd_lane == 0u) {
        scratch[sg] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = scratch[0] + scratch[1] + scratch[2] + scratch[3] + scratch[4] + scratch[5] + scratch[6] + scratch[7];
    float scale = rsqrt(total / float(width) + eps);
    for (uint i = lane; i < width; i += lanes) {
        float value = float(src[base + i]) * scale;
        dst[base + i] = half(value * (1.0f + float(gain[base + i])));
    }
}

// Thirty-two rows share one staged activation. Each simdgroup still owns four rows.
kernel void gemv_fp8_half(
    device const half* activation [[buffer(0)]],
    device const uchar* codes [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device half* destination [[buffer(3)]],
    constant uint& inner [[buffer(4)]],
    constant uint& cols [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_index_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]])
{
    uint row0 = group * 32u + sg * 4u;
    bool live = row0 + 3u < cols;
    uint blocks = inner >> 5u;
    device const uchar* rows = codes + (ulong)row0 * inner;
    device const uchar* row_scales = scales + (ulong)row0 * blocks;
    threadgroup half staged[2048];
    float4 acc = float4(0.0f);
    float4 acc2 = float4(0.0f);
    for (uint base = 0u; base < inner; base += 2048u) {
        uint n = min(2048u, inner - base);
        uint n4 = n >> 2u;
        for (uint i = tid; i < n4; i += 256u) {
            ((threadgroup half4*)staged)[i] = ((device const half4*)(activation + base))[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live) {
            uint slice_words = n >> 2u;
            uint i = lane;
            for (; i + 32u < slice_words; i += 64u) {
                uint k = base + (i << 2u);
                uint local = i << 2u;
                uint block = k >> 5u;
                float a0 = float(staged[local]);
                float a1 = float(staged[local + 1u]);
                float a2 = float(staged[local + 2u]);
                float a3 = float(staged[local + 3u]);
                uint w0 = *(device const uint*)(rows + k);
                uint w1 = *(device const uint*)(rows + inner + k);
                uint w2 = *(device const uint*)(rows + inner * 2u + k);
                uint w3 = *(device const uint*)(rows + inner * 3u + k);
                acc.x = fma(qwen4_fp8_dot4(w0, QWEN4_E8M0_LUT[row_scales[block]], a0, a1, a2, a3), 1.0f, acc.x);
                acc.y = fma(qwen4_fp8_dot4(w1, QWEN4_E8M0_LUT[row_scales[blocks + block]], a0, a1, a2, a3), 1.0f, acc.y);
                acc.z = fma(qwen4_fp8_dot4(w2, QWEN4_E8M0_LUT[row_scales[blocks * 2u + block]], a0, a1, a2, a3), 1.0f, acc.z);
                acc.w = fma(qwen4_fp8_dot4(w3, QWEN4_E8M0_LUT[row_scales[blocks * 3u + block]], a0, a1, a2, a3), 1.0f, acc.w);
                uint k2 = k + 128u;
                uint local2 = local + 128u;
                uint block2 = k2 >> 5u;
                float b0 = float(staged[local2]);
                float b1 = float(staged[local2 + 1u]);
                float b2 = float(staged[local2 + 2u]);
                float b3 = float(staged[local2 + 3u]);
                uint v0 = *(device const uint*)(rows + k2);
                uint v1 = *(device const uint*)(rows + inner + k2);
                uint v2 = *(device const uint*)(rows + inner * 2u + k2);
                uint v3 = *(device const uint*)(rows + inner * 3u + k2);
                acc2.x = fma(qwen4_fp8_dot4(v0, QWEN4_E8M0_LUT[row_scales[block2]], b0, b1, b2, b3), 1.0f, acc2.x);
                acc2.y = fma(qwen4_fp8_dot4(v1, QWEN4_E8M0_LUT[row_scales[blocks + block2]], b0, b1, b2, b3), 1.0f, acc2.y);
                acc2.z = fma(qwen4_fp8_dot4(v2, QWEN4_E8M0_LUT[row_scales[blocks * 2u + block2]], b0, b1, b2, b3), 1.0f, acc2.z);
                acc2.w = fma(qwen4_fp8_dot4(v3, QWEN4_E8M0_LUT[row_scales[blocks * 3u + block2]], b0, b1, b2, b3), 1.0f, acc2.w);
            }
            for (; i < slice_words; i += 32u) {
                uint k = base + (i << 2u);
                uint local = i << 2u;
                uint block = k >> 5u;
                float a0 = float(staged[local]);
                float a1 = float(staged[local + 1u]);
                float a2 = float(staged[local + 2u]);
                float a3 = float(staged[local + 3u]);
                uint w0 = *(device const uint*)(rows + k);
                uint w1 = *(device const uint*)(rows + inner + k);
                uint w2 = *(device const uint*)(rows + inner * 2u + k);
                uint w3 = *(device const uint*)(rows + inner * 3u + k);
                acc.x = fma(qwen4_fp8_dot4(w0, QWEN4_E8M0_LUT[row_scales[block]], a0, a1, a2, a3), 1.0f, acc.x);
                acc.y = fma(qwen4_fp8_dot4(w1, QWEN4_E8M0_LUT[row_scales[blocks + block]], a0, a1, a2, a3), 1.0f, acc.y);
                acc.z = fma(qwen4_fp8_dot4(w2, QWEN4_E8M0_LUT[row_scales[blocks * 2u + block]], a0, a1, a2, a3), 1.0f, acc.z);
                acc.w = fma(qwen4_fp8_dot4(w3, QWEN4_E8M0_LUT[row_scales[blocks * 3u + block]], a0, a1, a2, a3), 1.0f, acc.w);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (live) {
        acc += acc2;
        acc.x = simd_sum(acc.x);
        acc.y = simd_sum(acc.y);
        acc.z = simd_sum(acc.z);
        acc.w = simd_sum(acc.w);
        if (lane < 4u) {
            destination[row0 + lane] = half(acc[lane]);
        }
    }
}

// One grid for several projections. Each threadgroup owns four rows of one fp8 matrix.
kernel void gemv_gdn_in(
    device const half* activation [[buffer(0)]],
    device const uchar* resident [[buffer(1)]],
    device half* qkv_out [[buffer(2)]],
    device half* z_out [[buffer(3)]],
    device half* a_out [[buffer(4)]],
    device half* b_out [[buffer(5)]],
    constant uint* table [[buffer(6)]],
    constant uint& nslots [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint group [[threadgroup_position_in_grid]])
{
    uint cursor = 0u;
    uint slot = 0u;
    uint tile = group;
    for (uint s = 0u; s < nslots; ++s) {
        uint tiles = table[s * 8u + 7u];
        if (group < cursor + tiles) {
            slot = s;
            tile = group - cursor;
            break;
        }
        cursor += tiles;
    }
    constant uint* item = table + slot * 8u;
    uint code = item[0];
    uint scale = item[1];
    uint inner = item[3];
    uint which = item[6];
    uint row0 = tile * 4u;
    device half* destination = qkv_out;
    if (which == 1u) {
        destination = z_out;
    } else if (which == 2u) {
        destination = a_out;
    } else if (which == 3u) {
        destination = b_out;
    }
    device const uchar* rows = resident + code + (ulong)row0 * inner;
    float4 acc = float4(0.0f);
    uint blocks = inner >> 5u;
    device const uchar* row_scales = resident + scale + (ulong)row0 * blocks;
    float4 acc2 = float4(0.0f);
    uint words = inner >> 2u;
    uint i = lane;
    for (; i + 32u < words; i += 64u) {
        uint k = i << 2u;
        uint block = k >> 5u;
        half4 loaded = *(device const half4*)(activation + k);
        float4 a = float4(loaded);
        acc.x = fma(qwen4_fp8_dot4(*(device const uint*)(rows + k), QWEN4_E8M0_LUT[row_scales[block]], a.x, a.y, a.z, a.w), 1.0f, acc.x);
        acc.y = fma(qwen4_fp8_dot4(*(device const uint*)(rows + inner + k), QWEN4_E8M0_LUT[row_scales[blocks + block]], a.x, a.y, a.z, a.w), 1.0f, acc.y);
        acc.z = fma(qwen4_fp8_dot4(*(device const uint*)(rows + inner * 2u + k), QWEN4_E8M0_LUT[row_scales[blocks * 2u + block]], a.x, a.y, a.z, a.w), 1.0f, acc.z);
        acc.w = fma(qwen4_fp8_dot4(*(device const uint*)(rows + inner * 3u + k), QWEN4_E8M0_LUT[row_scales[blocks * 3u + block]], a.x, a.y, a.z, a.w), 1.0f, acc.w);
        uint k2 = k + 128u;
        uint block2 = k2 >> 5u;
        half4 loaded2 = *(device const half4*)(activation + k2);
        float4 b = float4(loaded2);
        acc2.x = fma(qwen4_fp8_dot4(*(device const uint*)(rows + k2), QWEN4_E8M0_LUT[row_scales[block2]], b.x, b.y, b.z, b.w), 1.0f, acc2.x);
        acc2.y = fma(qwen4_fp8_dot4(*(device const uint*)(rows + inner + k2), QWEN4_E8M0_LUT[row_scales[blocks + block2]], b.x, b.y, b.z, b.w), 1.0f, acc2.y);
        acc2.z = fma(qwen4_fp8_dot4(*(device const uint*)(rows + inner * 2u + k2), QWEN4_E8M0_LUT[row_scales[blocks * 2u + block2]], b.x, b.y, b.z, b.w), 1.0f, acc2.z);
        acc2.w = fma(qwen4_fp8_dot4(*(device const uint*)(rows + inner * 3u + k2), QWEN4_E8M0_LUT[row_scales[blocks * 3u + block2]], b.x, b.y, b.z, b.w), 1.0f, acc2.w);
    }
    for (; i < words; i += 32u) {
        uint k = i << 2u;
        uint block = k >> 5u;
        half4 loaded = *(device const half4*)(activation + k);
        float4 a = float4(loaded);
        acc.x = fma(qwen4_fp8_dot4(*(device const uint*)(rows + k), QWEN4_E8M0_LUT[row_scales[block]], a.x, a.y, a.z, a.w), 1.0f, acc.x);
        acc.y = fma(qwen4_fp8_dot4(*(device const uint*)(rows + inner + k), QWEN4_E8M0_LUT[row_scales[blocks + block]], a.x, a.y, a.z, a.w), 1.0f, acc.y);
        acc.z = fma(qwen4_fp8_dot4(*(device const uint*)(rows + inner * 2u + k), QWEN4_E8M0_LUT[row_scales[blocks * 2u + block]], a.x, a.y, a.z, a.w), 1.0f, acc.z);
        acc.w = fma(qwen4_fp8_dot4(*(device const uint*)(rows + inner * 3u + k), QWEN4_E8M0_LUT[row_scales[blocks * 3u + block]], a.x, a.y, a.z, a.w), 1.0f, acc.w);
    }
    acc += acc2;
    acc.x = simd_sum(acc.x);
    acc.y = simd_sum(acc.y);
    acc.z = simd_sum(acc.z);
    acc.w = simd_sum(acc.w);
    if (lane < 4u) {
        destination[row0 + lane] = half(acc[lane]);
    }
}

kernel void gemv_fp8_part(
    device const half* activation [[buffer(0)]],
    device const uchar* codes [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device float* partial [[buffer(3)]],
    constant uint2& plan [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    uint inner = plan.x;
    uint parts = plan.y;
    uint row0 = tgid.x * 4u;
    uint part = tgid.y;
    uint slice = inner / parts;
    uint k0 = part * slice;
    uint blocks = inner >> 5u;
    device const uchar* rows = codes + (ulong)row0 * inner + k0;
    device const uchar* row_scales = scales + (ulong)row0 * blocks;
    float4 acc = float4(0.0f);
    float4 acc2 = float4(0.0f);
    uint words = slice >> 2u;
    uint i = lane;
    for (; i + 32u < words; i += 64u) {
        uint k = k0 + (i << 2u);
        uint block = k >> 5u;
        half4 loaded = *(device const half4*)(activation + k);
        float4 a = float4(loaded);
        acc.x = fma(qwen4_fp8_dot4(*(device const uint*)(rows + (i << 2u)), QWEN4_E8M0_LUT[row_scales[block]], a.x, a.y, a.z, a.w), 1.0f, acc.x);
        acc.y = fma(qwen4_fp8_dot4(*(device const uint*)(rows + inner + (i << 2u)), QWEN4_E8M0_LUT[row_scales[blocks + block]], a.x, a.y, a.z, a.w), 1.0f, acc.y);
        acc.z = fma(qwen4_fp8_dot4(*(device const uint*)(rows + inner * 2u + (i << 2u)), QWEN4_E8M0_LUT[row_scales[blocks * 2u + block]], a.x, a.y, a.z, a.w), 1.0f, acc.z);
        acc.w = fma(qwen4_fp8_dot4(*(device const uint*)(rows + inner * 3u + (i << 2u)), QWEN4_E8M0_LUT[row_scales[blocks * 3u + block]], a.x, a.y, a.z, a.w), 1.0f, acc.w);
        uint i2 = i + 32u;
        uint k2 = k0 + (i2 << 2u);
        uint block2 = k2 >> 5u;
        half4 loaded2 = *(device const half4*)(activation + k2);
        float4 b = float4(loaded2);
        acc2.x = fma(qwen4_fp8_dot4(*(device const uint*)(rows + (i2 << 2u)), QWEN4_E8M0_LUT[row_scales[block2]], b.x, b.y, b.z, b.w), 1.0f, acc2.x);
        acc2.y = fma(qwen4_fp8_dot4(*(device const uint*)(rows + inner + (i2 << 2u)), QWEN4_E8M0_LUT[row_scales[blocks + block2]], b.x, b.y, b.z, b.w), 1.0f, acc2.y);
        acc2.z = fma(qwen4_fp8_dot4(*(device const uint*)(rows + inner * 2u + (i2 << 2u)), QWEN4_E8M0_LUT[row_scales[blocks * 2u + block2]], b.x, b.y, b.z, b.w), 1.0f, acc2.z);
        acc2.w = fma(qwen4_fp8_dot4(*(device const uint*)(rows + inner * 3u + (i2 << 2u)), QWEN4_E8M0_LUT[row_scales[blocks * 3u + block2]], b.x, b.y, b.z, b.w), 1.0f, acc2.w);
    }
    for (; i < words; i += 32u) {
        uint k = k0 + (i << 2u);
        uint block = k >> 5u;
        half4 loaded = *(device const half4*)(activation + k);
        float4 a = float4(loaded);
        acc.x = fma(qwen4_fp8_dot4(*(device const uint*)(rows + (i << 2u)), QWEN4_E8M0_LUT[row_scales[block]], a.x, a.y, a.z, a.w), 1.0f, acc.x);
        acc.y = fma(qwen4_fp8_dot4(*(device const uint*)(rows + inner + (i << 2u)), QWEN4_E8M0_LUT[row_scales[blocks + block]], a.x, a.y, a.z, a.w), 1.0f, acc.y);
        acc.z = fma(qwen4_fp8_dot4(*(device const uint*)(rows + inner * 2u + (i << 2u)), QWEN4_E8M0_LUT[row_scales[blocks * 2u + block]], a.x, a.y, a.z, a.w), 1.0f, acc.z);
        acc.w = fma(qwen4_fp8_dot4(*(device const uint*)(rows + inner * 3u + (i << 2u)), QWEN4_E8M0_LUT[row_scales[blocks * 3u + block]], a.x, a.y, a.z, a.w), 1.0f, acc.w);
    }
    acc += acc2;
    acc.x = simd_sum(acc.x);
    acc.y = simd_sum(acc.y);
    acc.z = simd_sum(acc.z);
    acc.w = simd_sum(acc.w);
    if (lane < 4u) {
        partial[((ulong)row0 + lane) * parts + part] = acc[lane];
    }
}

kernel void gemv_fp8_reduce(
    device const float* partial [[buffer(0)]],
    device half* destination [[buffer(1)]],
    constant uint& parts [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    float acc = 0.0f;
    uint count = parts;
    for (uint part = 0u; part < count; ++part) {
        acc += partial[(ulong)gid * count + part];
    }
    destination[gid] = half(acc);
}

kernel void gemv_fp8_short(
    device const half* activation [[buffer(0)]],
    device const uchar* codes [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device half* destination [[buffer(3)]],
    constant uint& inner [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint group [[threadgroup_position_in_grid]])
{
    uint row0 = group * 4u;
    uint blocks = inner >> 5u;
    device const uchar* rows = codes + (ulong)row0 * inner;
    device const uchar* row_scales = scales + (ulong)row0 * blocks;
    float4 acc = float4(0.0f);
    float4 acc2 = float4(0.0f);
    uint words = inner >> 2u;
    uint i = lane;
    for (; i + 32u < words; i += 64u) {
        uint k = i << 2u;
        uint block = k >> 5u;
        half4 loaded = *(device const half4*)(activation + k);
        float4 a = float4(loaded);
        acc.x = fma(qwen4_fp8_dot4(*(device const uint*)(rows + k), QWEN4_E8M0_LUT[row_scales[block]], a.x, a.y, a.z, a.w), 1.0f, acc.x);
        acc.y = fma(qwen4_fp8_dot4(*(device const uint*)(rows + inner + k), QWEN4_E8M0_LUT[row_scales[blocks + block]], a.x, a.y, a.z, a.w), 1.0f, acc.y);
        acc.z = fma(qwen4_fp8_dot4(*(device const uint*)(rows + inner * 2u + k), QWEN4_E8M0_LUT[row_scales[blocks * 2u + block]], a.x, a.y, a.z, a.w), 1.0f, acc.z);
        acc.w = fma(qwen4_fp8_dot4(*(device const uint*)(rows + inner * 3u + k), QWEN4_E8M0_LUT[row_scales[blocks * 3u + block]], a.x, a.y, a.z, a.w), 1.0f, acc.w);
        uint k2 = k + 128u;
        uint block2 = k2 >> 5u;
        half4 loaded2 = *(device const half4*)(activation + k2);
        float4 b = float4(loaded2);
        acc2.x = fma(qwen4_fp8_dot4(*(device const uint*)(rows + k2), QWEN4_E8M0_LUT[row_scales[block2]], b.x, b.y, b.z, b.w), 1.0f, acc2.x);
        acc2.y = fma(qwen4_fp8_dot4(*(device const uint*)(rows + inner + k2), QWEN4_E8M0_LUT[row_scales[blocks + block2]], b.x, b.y, b.z, b.w), 1.0f, acc2.y);
        acc2.z = fma(qwen4_fp8_dot4(*(device const uint*)(rows + inner * 2u + k2), QWEN4_E8M0_LUT[row_scales[blocks * 2u + block2]], b.x, b.y, b.z, b.w), 1.0f, acc2.z);
        acc2.w = fma(qwen4_fp8_dot4(*(device const uint*)(rows + inner * 3u + k2), QWEN4_E8M0_LUT[row_scales[blocks * 3u + block2]], b.x, b.y, b.z, b.w), 1.0f, acc2.w);
    }
    for (; i < words; i += 32u) {
        uint k = i << 2u;
        uint block = k >> 5u;
        half4 loaded = *(device const half4*)(activation + k);
        float4 a = float4(loaded);
        acc.x = fma(qwen4_fp8_dot4(*(device const uint*)(rows + k), QWEN4_E8M0_LUT[row_scales[block]], a.x, a.y, a.z, a.w), 1.0f, acc.x);
        acc.y = fma(qwen4_fp8_dot4(*(device const uint*)(rows + inner + k), QWEN4_E8M0_LUT[row_scales[blocks + block]], a.x, a.y, a.z, a.w), 1.0f, acc.y);
        acc.z = fma(qwen4_fp8_dot4(*(device const uint*)(rows + inner * 2u + k), QWEN4_E8M0_LUT[row_scales[blocks * 2u + block]], a.x, a.y, a.z, a.w), 1.0f, acc.z);
        acc.w = fma(qwen4_fp8_dot4(*(device const uint*)(rows + inner * 3u + k), QWEN4_E8M0_LUT[row_scales[blocks * 3u + block]], a.x, a.y, a.z, a.w), 1.0f, acc.w);
    }
    acc += acc2;
    acc.x = simd_sum(acc.x);
    acc.y = simd_sum(acc.y);
    acc.z = simd_sum(acc.z);
    acc.w = simd_sum(acc.w);
    if (lane < 4u) {
        destination[row0 + lane] = half(acc[lane]);
    }
}

kernel void gemv_fp8_f32(
    device const half* activation [[buffer(0)]],
    device const uchar* codes [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device float* destination [[buffer(3)]],
    constant uint& inner [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint group [[threadgroup_position_in_grid]])
{
    uint row0 = group * 4u;
    uint blocks = inner >> 5u;
    device const uchar* rows = codes + (ulong)row0 * inner;
    device const uchar* row_scales = scales + (ulong)row0 * blocks;
    float4 acc = float4(0.0f);
    uint words = inner >> 2u;
    for (uint i = lane; i < words; i += 32u) {
        uint k = i << 2u;
        uint block = k >> 5u;
        float a0 = float(activation[k]);
        float a1 = float(activation[k + 1u]);
        float a2 = float(activation[k + 2u]);
        float a3 = float(activation[k + 3u]);
        uint w0 = *(device const uint*)(rows + k);
        uint w1 = *(device const uint*)(rows + inner + k);
        uint w2 = *(device const uint*)(rows + inner * 2u + k);
        uint w3 = *(device const uint*)(rows + inner * 3u + k);
        acc.x = fma(qwen4_fp8_dot4(w0, QWEN4_E8M0_LUT[row_scales[block]], a0, a1, a2, a3), 1.0f, acc.x);
        acc.y = fma(qwen4_fp8_dot4(w1, QWEN4_E8M0_LUT[row_scales[blocks + block]], a0, a1, a2, a3), 1.0f, acc.y);
        acc.z = fma(qwen4_fp8_dot4(w2, QWEN4_E8M0_LUT[row_scales[blocks * 2u + block]], a0, a1, a2, a3), 1.0f, acc.z);
        acc.w = fma(qwen4_fp8_dot4(w3, QWEN4_E8M0_LUT[row_scales[blocks * 3u + block]], a0, a1, a2, a3), 1.0f, acc.w);
    }
    acc.x = simd_sum(acc.x);
    acc.y = simd_sum(acc.y);
    acc.z = simd_sum(acc.z);
    acc.w = simd_sum(acc.w);
    if (lane < 4u) {
        destination[row0 + lane] = acc[lane];
    }
}

// One key/value head, eight query heads, a slice of the cache. The key is loaded once.
kernel void attend_split(
    device const half* query [[buffer(0)]],
    device const half* cache [[buffer(1)]],
    device float* partial [[buffer(2)]],
    constant uint& tokens [[buffer(3)]],
    constant uint& slot [[buffer(4)]],
    constant uint& ctx [[buffer(5)]],
    constant uint& span [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sim [[simdgroup_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    uint split = tgid.x;
    uint kv = tgid.y;
    uint head = kv * 8u + sim;
    uint begin = split * span;
    threadgroup half shared_k[2][8][256];
    threadgroup half shared_v[2][8][256];
    if (begin >= tokens) {
        if (lane == 0u) {
            device float* row = partial + (split * 16u + head) * 258u;
            row[0] = -INFINITY;
            row[1] = 0.0f;
        }
        return;
    }
    device const half* q = query + head * 256u;
    float qreg[8];
    uint qbase = lane * 8u;
    for (uint i = 0u; i < 8u; ++i) {
        qreg[i] = float(q[qbase + i]);
    }
    float running_max = -INFINITY;
    float running_sum = 0.0f;
    float outv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint key_slot = (slot * 4u + kv) * ctx;
    uint value_slot = (slot * 4u + 2u + kv) * ctx;
    uint end = min(tokens, begin + span);
    uint step = begin;
    uint phase = 0u;
    uint held = min(8u, end - step);
    if (sim < held) {
        device const half* ks = cache + (key_slot + step + sim) * 256u;
        device const half* vs = cache + (value_slot + step + sim) * 256u;
        *(threadgroup half4*)(shared_k[0][sim] + qbase) = *(device const half4*)(ks + qbase);
        *(threadgroup half4*)(shared_k[0][sim] + qbase + 4u) = *(device const half4*)(ks + qbase + 4u);
        *(threadgroup half4*)(shared_v[0][sim] + qbase) = *(device const half4*)(vs + qbase);
        *(threadgroup half4*)(shared_v[0][sim] + qbase + 4u) = *(device const half4*)(vs + qbase + 4u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    step += held;
    while (held > 0u) {
        uint next = 0u;
        if (step < end) {
            next = min(8u, end - step);
            if (sim < next) {
                uint dest = phase ^ 1u;
                device const half* ks = cache + (key_slot + step + sim) * 256u;
                device const half* vs = cache + (value_slot + step + sim) * 256u;
                *(threadgroup half4*)(shared_k[dest][sim] + qbase) = *(device const half4*)(ks + qbase);
                *(threadgroup half4*)(shared_k[dest][sim] + qbase + 4u) = *(device const half4*)(ks + qbase + 4u);
                *(threadgroup half4*)(shared_v[dest][sim] + qbase) = *(device const half4*)(vs + qbase);
                *(threadgroup half4*)(shared_v[dest][sim] + qbase + 4u) = *(device const half4*)(vs + qbase + 4u);
            }
        }
        for (uint t = 0u; t < held; ++t) {
            half4 key0 = *(threadgroup half4*)(shared_k[phase][t] + qbase);
            half4 key1 = *(threadgroup half4*)(shared_k[phase][t] + qbase + 4u);
            float partial_dot = qreg[0] * float(key0[0]) + qreg[1] * float(key0[1]);
            partial_dot += qreg[2] * float(key0[2]) + qreg[3] * float(key0[3]);
            partial_dot += qreg[4] * float(key1[0]) + qreg[5] * float(key1[1]);
            partial_dot += qreg[6] * float(key1[2]) + qreg[7] * float(key1[3]);
            float score = simd_sum(partial_dot) * 0.0625f;
            float next_max = max(running_max, score);
            float rescale = exp(running_max - next_max);
            float prob = exp(score - next_max);
            running_sum = running_sum * rescale + prob;
            half4 value0 = *(threadgroup half4*)(shared_v[phase][t] + qbase);
            half4 value1 = *(threadgroup half4*)(shared_v[phase][t] + qbase + 4u);
            outv[0] = outv[0] * rescale + prob * float(value0[0]);
            outv[1] = outv[1] * rescale + prob * float(value0[1]);
            outv[2] = outv[2] * rescale + prob * float(value0[2]);
            outv[3] = outv[3] * rescale + prob * float(value0[3]);
            outv[4] = outv[4] * rescale + prob * float(value1[0]);
            outv[5] = outv[5] * rescale + prob * float(value1[1]);
            outv[6] = outv[6] * rescale + prob * float(value1[2]);
            outv[7] = outv[7] * rescale + prob * float(value1[3]);
            running_max = next_max;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (next == 0u) {
            break;
        }
        phase ^= 1u;
        step += next;
        held = next;
    }
    device float* row = partial + (split * 16u + head) * 258u;
    if (lane == 0u) {
        row[0] = running_max;
        row[1] = running_sum;
    }
    for (uint i = 0u; i < 8u; ++i) {
        row[2u + lane * 8u + i] = outv[i];
    }
}

static inline uchar encode_e4m3(float value) {
    uint sign = value < 0.0f ? 0x80u : 0u;
    float magnitude = fabs(value);
    if (!(magnitude > 0.0f) || !isfinite(magnitude)) {
        return uchar(sign);
    }
    if (magnitude >= 448.0f) {
        return uchar(sign | 0x7eu);
    }
    uchar best = uchar(sign);
    float error = magnitude;
    for (uint field = 0u; field < 16u; ++field) {
        uint last = field == 15u ? 6u : 7u;
        for (uint mant = 0u; mant <= last; ++mant) {
            uchar code = uchar((field << 3u) | mant);
            float gap = fabs(qwen4_e4m3(code) - magnitude);
            if (gap < error) {
                error = gap;
                best = uchar(sign | code);
            }
        }
    }
    return best;
}

static inline void load_fp8_lanes(
    device const uchar* codes,
    device const uchar* scales,
    threadgroup float* dest,
    uint base)
{
    uint block = base >> 5u;
    float scale = QWEN4_E8M0_LUT[scales[block]];
    uint packed0 = *(device const uint*)(codes + base);
    uint packed1 = *(device const uint*)(codes + base + 4u);
    dest[base] = QWEN4_E4M3_LUT[packed0 & 255u] * scale;
    dest[base + 1u] = QWEN4_E4M3_LUT[(packed0 >> 8u) & 255u] * scale;
    dest[base + 2u] = QWEN4_E4M3_LUT[(packed0 >> 16u) & 255u] * scale;
    dest[base + 3u] = QWEN4_E4M3_LUT[packed0 >> 24u] * scale;
    dest[base + 4u] = QWEN4_E4M3_LUT[packed1 & 255u] * scale;
    dest[base + 5u] = QWEN4_E4M3_LUT[(packed1 >> 8u) & 255u] * scale;
    dest[base + 6u] = QWEN4_E4M3_LUT[(packed1 >> 16u) & 255u] * scale;
    dest[base + 7u] = QWEN4_E4M3_LUT[packed1 >> 24u] * scale;
}

// One threadgroup quantizes 32 lanes of one head. Codes for the plane are
// contiguous, and the eight scales for each token follow that code plane.
kernel void store_kv_fp8(
    device const half* src [[buffer(0)]],
    device uchar* cache [[buffer(1)]],
    constant uint& slot [[buffer(2)]],
    constant uint& kind [[buffer(3)]],
    constant uint& pos0 [[buffer(4)]],
    constant uint& count [[buffer(5)]],
    constant uint& ctx [[buffer(6)]],
    uint lane [[thread_index_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]])
{
    uint token = group >> 4u;
    uint local = group & 15u;
    uint head = local >> 3u;
    uint block = local & 7u;
    if (token >= count || lane >= 32u) {
        return;
    }
    float value = float(src[((token * 2u + head) * 256u) + block * 32u + lane]);
    float peak = simd_max(fabs(value));
    int exponent = 0;
    float scale = 0.0f;
    if (peak > 0.0f && isfinite(peak)) {
        exponent = int(ceil(log2(peak / 448.0f))) + 127;
        exponent = clamp(exponent, 1, 254);
        scale = exp2(float(exponent - 127));
        if (peak > 448.0f * scale && exponent < 254) {
            exponent += 1;
            scale *= 2.0f;
        }
        float half_scale = scale * 0.5f;
        while (exponent > 1 && peak <= 448.0f * half_scale) {
            exponent -= 1;
            scale = half_scale;
            half_scale *= 0.5f;
        }
    }
    ulong base = ((ulong)(slot * 2u + kind) * 2u + head) * ctx * 264u;
    ulong at = pos0 + token;
    cache[base + at * 256u + block * 32u + lane] = scale == 0.0f ? uchar(0) : encode_e4m3(value / scale);
    if (lane == 0u) {
        cache[base + (ulong)ctx * 256u + at * 8u + block] = uchar(exponent);
    }
}

// Expand one fp8 value window into half rows. Padded rows stay zero.
kernel void dequant_rows(
    device const uchar* codes [[buffer(0)]],
    device const uchar* scales [[buffer(1)]],
    device half* dst [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& padded [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    uint row = gid >> 8u;
    uint lane = gid & 255u;
    if (row >= padded) {
        return;
    }
    if (row >= rows) {
        dst[gid] = half(0.0);
        return;
    }
    uint block = lane >> 5u;
    float scale = decode_e8m0(scales[row * 8u + block]);
    dst[gid] = half(qwen4_e4m3(codes[row * 256u + lane]) * scale);
}

// Same expansion as dequant_rows, stored as [256, rows] for the value matmul.
kernel void dequant_transposed(
    device const uchar* codes [[buffer(0)]],
    device const uchar* scales [[buffer(1)]],
    device half* dst [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& padded [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    uint token = gid >> 8u;
    uint lane = gid & 255u;
    if (token >= padded) {
        return;
    }
    ulong at = (ulong)lane * padded + token;
    if (token >= rows) {
        dst[at] = half(0.0);
        return;
    }
    uint block = lane >> 5u;
    float scale = decode_e8m0(scales[token * 8u + block]);
    dst[at] = half(qwen4_e4m3(codes[token * 256u + lane]) * scale);
}

// Copy one key window into a dense code plane and a dense scale plane.
// Columns past ``valid`` stay zero so the fp8 matmul tile can read them.
kernel void copy_fp8_window(
    device const uchar* codes [[buffer(0)]],
    device const uchar* scales [[buffer(1)]],
    device uchar* dst_codes [[buffer(2)]],
    device uchar* dst_scales [[buffer(3)]],
    constant uint& valid [[buffer(4)]],
    constant uint& padded [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    uint token = gid >> 8u;
    uint lane = gid & 255u;
    if (token >= padded) {
        return;
    }
    if (token < valid) {
        dst_codes[gid] = codes[token * 256u + lane];
        if (lane < 8u) {
            dst_scales[token * 8u + lane] = scales[token * 8u + lane];
        }
        return;
    }
    dst_codes[gid] = 0u;
    if (lane < 8u) {
        dst_scales[token * 8u + lane] = 0u;
    }
}

// Same split as attend_split. Each key and value is dequantized into the staged half rows.
kernel void attend_split_fp8(
    device const half* query [[buffer(0)]],
    device const uchar* cache [[buffer(1)]],
    device float* partial [[buffer(2)]],
    constant uint& tokens [[buffer(3)]],
    constant uint& slot [[buffer(4)]],
    constant uint& ctx [[buffer(5)]],
    constant uint& span [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sim [[simdgroup_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    uint split = tgid.x;
    uint kv = tgid.y;
    uint head = kv * 8u + sim;
    uint begin = split * span;
    threadgroup float shared_k[2][8][256];
    threadgroup float shared_v[2][8][256];
    if (begin >= tokens) {
        if (lane == 0u) {
            device float* row = partial + (split * 16u + head) * 258u;
            row[0] = -INFINITY;
            row[1] = 0.0f;
        }
        return;
    }
    device const half* q = query + head * 256u;
    float qreg[8];
    uint qbase = lane * 8u;
    for (uint i = 0u; i < 8u; ++i) {
        qreg[i] = float(q[qbase + i]);
    }
    float running_max = -INFINITY;
    float running_sum = 0.0f;
    float outv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    ulong key_base = (ulong)(slot * 4u + kv) * ctx * 264u;
    ulong value_base = (ulong)(slot * 4u + 2u + kv) * ctx * 264u;
    uint end = min(tokens, begin + span);
    uint step = begin;
    uint phase = 0u;
    uint held = min(8u, end - step);
    if (sim < held) {
        ulong tok = step + sim;
        load_fp8_lanes(cache + key_base + tok * 256u, cache + key_base + (ulong)ctx * 256u + tok * 8u, shared_k[0][sim], qbase);
        load_fp8_lanes(cache + value_base + tok * 256u, cache + value_base + (ulong)ctx * 256u + tok * 8u, shared_v[0][sim], qbase);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    step += held;
    while (held > 0u) {
        uint next = 0u;
        if (step < end) {
            next = min(8u, end - step);
            if (sim < next) {
                uint dest = phase ^ 1u;
                ulong tok = step + sim;
                load_fp8_lanes(cache + key_base + tok * 256u, cache + key_base + (ulong)ctx * 256u + tok * 8u, shared_k[dest][sim], qbase);
                load_fp8_lanes(cache + value_base + tok * 256u, cache + value_base + (ulong)ctx * 256u + tok * 8u, shared_v[dest][sim], qbase);
            }
        }
        for (uint t = 0u; t < held; ++t) {
            float4 key0 = *(threadgroup float4*)(shared_k[phase][t] + qbase);
            float4 key1 = *(threadgroup float4*)(shared_k[phase][t] + qbase + 4u);
            float partial_dot = qreg[0] * key0[0] + qreg[1] * key0[1];
            partial_dot += qreg[2] * key0[2] + qreg[3] * key0[3];
            partial_dot += qreg[4] * key1[0] + qreg[5] * key1[1];
            partial_dot += qreg[6] * key1[2] + qreg[7] * key1[3];
            float score = simd_sum(partial_dot) * 0.0625f;
            float next_max = max(running_max, score);
            float rescale = exp(running_max - next_max);
            float prob = exp(score - next_max);
            running_sum = running_sum * rescale + prob;
            float4 value0 = *(threadgroup float4*)(shared_v[phase][t] + qbase);
            float4 value1 = *(threadgroup float4*)(shared_v[phase][t] + qbase + 4u);
            outv[0] = outv[0] * rescale + prob * value0[0];
            outv[1] = outv[1] * rescale + prob * value0[1];
            outv[2] = outv[2] * rescale + prob * value0[2];
            outv[3] = outv[3] * rescale + prob * value0[3];
            outv[4] = outv[4] * rescale + prob * value1[0];
            outv[5] = outv[5] * rescale + prob * value1[1];
            outv[6] = outv[6] * rescale + prob * value1[2];
            outv[7] = outv[7] * rescale + prob * value1[3];
            running_max = next_max;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (next == 0u) {
            break;
        }
        phase ^= 1u;
        step += next;
        held = next;
    }
    device float* row = partial + (split * 16u + head) * 258u;
    if (lane == 0u) {
        row[0] = running_max;
        row[1] = running_sum;
    }
    for (uint i = 0u; i < 8u; ++i) {
        row[2u + lane * 8u + i] = outv[i];
    }
}

// CTRL repetition penalty, once per token that has already appeared.
// A positive logit is divided by the penalty. A negative logit is multiplied.
kernel void repetition_f32(
    device float* logits [[buffer(0)]],
    device const uint* seen [[buffer(1)]],
    constant float& penalty [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= count || seen[gid] == 0u || penalty == 1.0f || penalty <= 0.0f) {
        return;
    }
    float value = logits[gid];
    logits[gid] = value < 0.0f ? value * penalty : value / penalty;
}

// Subtract the presence penalty where the token has already been drawn.
kernel void presence_f32(
    device float* logits [[buffer(0)]],
    device const uint* counts [[buffer(1)]],
    constant float& presence [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= count || counts[gid] == 0u) {
        return;
    }
    logits[gid] -= presence;
}

// One blocked id leaves the draw. The sampler treats -inf as out of the max.
kernel void ban_logit(
    device float* logits [[buffer(0)]],
    constant uint& index [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid == 0u) {
        logits[index] = -INFINITY;
    }
}

// One pass over the vocabulary. Ties keep the smaller index.
kernel void argmax_partial(
    device const float* logits [[buffer(0)]],
    device float* best_v [[buffer(1)]],
    device uint* best_i [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint lane [[thread_index_in_threadgroup]],
    uint lanes [[threads_per_threadgroup]],
    uint group [[threadgroup_position_in_grid]],
    uint groups [[threadgroups_per_grid]])
{
    float best = -INFINITY;
    uint index = 0xffffffffu;
    uint step = lanes * groups;
    for (uint i = group * lanes + lane; i < count; i += step) {
        float value = logits[i];
        if (value > best || (value == best && i < index)) {
            best = value;
            index = i;
        }
    }
    threadgroup float values[256];
    threadgroup uint ids[256];
    values[lane] = best;
    ids[lane] = index;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint span = lanes >> 1u; span > 0u; span >>= 1u) {
        if (lane < span) {
            uint other = lane + span;
            bool better = values[other] > values[lane]
                || (values[other] == values[lane] && ids[other] < ids[lane]);
            if (better) {
                values[lane] = values[other];
                ids[lane] = ids[other];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0u) {
        best_v[group] = values[0];
        best_i[group] = ids[0];
    }
}

kernel void argmax_final(
    device const float* best_v [[buffer(0)]],
    device const uint* best_i [[buffer(1)]],
    device uint* chosen [[buffer(2)]],
    constant uint& groups [[buffer(3)]],
    uint lane [[thread_index_in_threadgroup]],
    uint lanes [[threads_per_threadgroup]])
{
    float best = -INFINITY;
    uint index = 0xffffffffu;
    for (uint i = lane; i < groups; i += lanes) {
        float value = best_v[i];
        uint ident = best_i[i];
        if (value > best || (value == best && ident < index)) {
            best = value;
            index = ident;
        }
    }
    threadgroup float values[256];
    threadgroup uint ids[256];
    values[lane] = best;
    ids[lane] = index;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint span = lanes >> 1u; span > 0u; span >>= 1u) {
        if (lane < span) {
            uint other = lane + span;
            bool better = values[other] > values[lane]
                || (values[other] == values[lane] && ids[other] < ids[lane]);
            if (better) {
                values[lane] = values[other];
                ids[lane] = ids[other];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0u) {
        chosen[0] = ids[0];
    }
}

// Top-k, then nucleus, then one weighted draw. The vocabulary row is consumed.
kernel void sample_nucleus(
    device float* logits [[buffer(0)]],
    device uint* chosen [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    constant uint& k [[buffer(3)]],
    constant float& temperature [[buffer(4)]],
    constant float& top_p [[buffer(5)]],
    constant uint& seed [[buffer(6)]],
    constant float& min_p [[buffer(7)]],
    uint lane [[thread_index_in_threadgroup]],
    uint lanes [[threads_per_threadgroup]])
{
    uint keep = k < 32u ? k : 32u;
    threadgroup float values[256];
    threadgroup uint found[256];
    threadgroup float vals[32];
    threadgroup uint ids[32];
    for (uint pick = 0u; pick < keep; ++pick) {
        float best = -INFINITY;
        uint index = 0xffffffffu;
        for (uint i = lane; i < count; i += lanes) {
            float value = logits[i];
            if (value > best || (value == best && i < index)) {
                best = value;
                index = i;
            }
        }
        values[lane] = best;
        found[lane] = index;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint span = lanes >> 1u; span > 0u; span >>= 1u) {
            if (lane < span) {
                uint other = lane + span;
                bool better = values[other] > values[lane]
                    || (values[other] == values[lane] && found[other] < found[lane]);
                if (better) {
                    values[lane] = values[other];
                    found[lane] = found[other];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (lane == 0u) {
            vals[pick] = values[0];
            ids[pick] = found[0];
            if (found[0] < count) {
                logits[found[0]] = -INFINITY;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane != 0u) {
        return;
    }
    float peak = vals[0];
    for (uint i = 1u; i < keep; ++i) {
        peak = max(peak, vals[i]);
    }
    float probs[32];
    float sum = 0.0f;
    float inv = 1.0f / temperature;
    for (uint i = 0u; i < keep; ++i) {
        float prob = exp((vals[i] - peak) * inv);
        probs[i] = prob;
        sum += prob;
    }
    uint order[32];
    for (uint i = 0u; i < keep; ++i) {
        order[i] = i;
    }
    for (uint i = 1u; i < keep; ++i) {
        uint key = order[i];
        uint slot = i;
        while (slot > 0u) {
            uint prev = order[slot - 1u];
            bool higher = probs[key] > probs[prev]
                || (probs[key] == probs[prev] && ids[key] < ids[prev]);
            if (!higher) {
                break;
            }
            order[slot] = prev;
            slot -= 1u;
        }
        order[slot] = key;
    }
    float mass = 0.0f;
    float kept_p[32];
    uint kept_i[32];
    uint kept = 0u;
    for (uint i = 0u; i < keep; ++i) {
        uint at = order[i];
        float share = sum > 0.0f ? probs[at] / sum : 0.0f;
        kept_p[kept] = share;
        kept_i[kept] = ids[at];
        mass += share;
        kept += 1u;
        if (mass >= top_p) {
            break;
        }
    }
    // Min-p after top-p. The floor is that fraction of the top share. Equality stays.
    if (min_p > 0.0f && kept > 1u) {
        float floor = min_p * kept_p[0];
        uint next = 1u;
        for (uint i = 1u; i < kept; ++i) {
            if (kept_p[i] >= floor) {
                kept_p[next] = kept_p[i];
                kept_i[next] = kept_i[i];
                next += 1u;
            }
        }
        if (next < kept) {
            kept = next;
            mass = 0.0f;
            for (uint i = 0u; i < kept; ++i) {
                mass += kept_p[i];
            }
        }
    }
    uint state = seed == 0u ? 1u : seed;
    state ^= state << 13u;
    state ^= state >> 17u;
    state ^= state << 5u;
    float unit = float(state >> 8u) * (1.0f / 16777216.0f);
    float cursor = 0.0f;
    uint pick = kept_i[kept - 1u];
    for (uint i = 0u; i < kept; ++i) {
        cursor += mass > 0.0f ? kept_p[i] / mass : 0.0f;
        if (unit < cursor) {
            pick = kept_i[i];
            break;
        }
    }
    chosen[0] = pick;
}

kernel void zero_u32(
    device uint* dst [[buffer(0)]],
    uint gid [[thread_position_in_grid]])
{
    dst[gid] = 0u;
}

// Each expert counts the tokens that selected it. The route record is 8 ids then 8 floats.
kernel void route_count(
    device const uchar* route [[buffer(0)]],
    device uint* counts [[buffer(1)]],
    constant uint& tokens [[buffer(2)]],
    uint expert [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    if (lane != 0u || expert >= 256u) {
        return;
    }
    uint found = 0u;
    for (uint token = 0u; token < tokens; ++token) {
        device const uint* ids = (device const uint*)(route + token * 64u);
        for (uint slot = 0u; slot < 8u; ++slot) {
            found += ids[slot] == expert ? 1u : 0u;
        }
    }
    counts[expert] = found;
}

// Exclusive padded bases, packed gather rows, and first-seen expert order.
kernel void route_bases(
    device const uchar* route [[buffer(0)]],
    device const uint* counts [[buffer(1)]],
    device uint* packed [[buffer(2)]],
    device const uchar* widths [[buffer(3)]],
    constant uint& tokens [[buffer(4)]],
    constant uint& tile [[buffer(5)]],
    constant uint& layer [[buffer(6)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid != 0u) {
        return;
    }
    uint cursor = 0u;
    uint gather = 0u;
    device uint* bases = packed;
    device uint* rows = packed + 256u;
    device uint* order = packed + 512u;
    for (uint expert = 0u; expert < 256u; ++expert) {
        uint n = counts[expert];
        uint width = widths[layer * 256u + expert] == 8u ? 32u : tile;
        uint mask = width - 1u;
        bases[expert] = cursor;
        rows[expert] = gather;
        if (n > 0u) {
            cursor += (n + mask) & ~mask;
            gather += n;
        }
    }
    uchar seen[256];
    for (uint expert = 0u; expert < 256u; ++expert) {
        seen[expert] = 0u;
    }
    uint nused = 0u;
    for (uint token = 0u; token < tokens; ++token) {
        device const uint* ids = (device const uint*)(route + token * 64u);
        for (uint slot = 0u; slot < 8u; ++slot) {
            uint expert = ids[slot];
            if (expert < 256u && seen[expert] == 0u) {
                seen[expert] = 1u;
                order[nused] = expert;
                nused += 1u;
            }
        }
    }
    packed[768] = nused;
}

// One record per 32-row tile: expert, tile, padded base, gather row.
kernel void route_tiles(
    device const uint* counts [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device uint* jobs [[buffer(2)]],
    device const uchar* widths [[buffer(3)]],
    constant uint& tile [[buffer(4)]],
    constant uint& layer [[buffer(5)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid != 0u) {
        return;
    }
    uint nused = packed[768];
    uint written = 0u;
    for (uint step = 0u; step < nused && written < 760u; ++step) {
        uint expert = packed[512u + step];
        uint count = counts[expert];
        uint width = widths[layer * 256u + expert] == 8u ? 32u : tile;
        uint mask = width - 1u;
        uint shift = width == 64u ? 6u : 5u;
        uint tiles = ((count + mask) & ~mask) >> shift;
        uint base = packed[expert];
        uint gather = packed[256u + expert];
        for (uint row_tile = 0u; row_tile < tiles && written < 760u; ++row_tile) {
            uint at = 1u + written * 4u;
            jobs[at] = expert;
            jobs[at + 1u] = row_tile;
            jobs[at + 2u] = base;
            jobs[at + 3u] = gather;
            written += 1u;
        }
    }
    jobs[0] = written;
}

// Token order inside an expert matches a forward scan, so the float sum stays stable.
kernel void route_fill(
    device const uchar* route [[buffer(0)]],
    device const uint* counts [[buffer(1)]],
    device const uint* bases [[buffer(2)]],
    device uint* index [[buffer(3)]],
    device float* scale [[buffer(4)]],
    constant uint& tokens [[buffer(5)]],
    uint expert [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    if (lane != 0u || expert >= 256u || counts[expert] == 0u) {
        return;
    }
    uint dest = bases[expert];
    uint found = 0u;
    for (uint token = 0u; token < tokens; ++token) {
        device const uint* ids = (device const uint*)(route + token * 64u);
        device const float* weights = (device const float*)(route + token * 64u + 32u);
        for (uint slot = 0u; slot < 8u; ++slot) {
            if (ids[slot] != expert) {
                continue;
            }
            index[dest + found] = token;
            scale[dest + found] = weights[slot];
            found += 1u;
        }
    }
}

static void routed_fp8(
    device half* activation,
    device uchar* weights,
    device uchar* scales,
    device float* destination,
    uint rows,
    uint cols,
    uint inner,
    uint col,
    uint tile)
{
    tensor<device half, dextents<int, 2>, tensor_inline> left(
        activation, dextents<int, 2>(int(inner), int(rows)), array<int, 2>{1, int(inner)});
    tensor<device metal_fp8_e4m3_format, dextents<int, 2>, tensor_inline, scales_plane> right(
        weights,
        dextents<int, 2>(int(inner), int(cols)),
        array<int, 2>{1, int(inner)},
        scales_plane(scales));
    tensor<device float, dextents<int, 2>, tensor_inline> out(
        destination, dextents<int, 2>(int(cols), int(rows)), array<int, 2>{1, int(cols)});
    constexpr auto desc = matmul2d_descriptor(
        32, 128, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tile_left = left.slice(0, int(tile) * 32);
    auto tile_right = right.slice(0, int(col));
    auto tile_out = out.slice(int(col), int(tile) * 32);
    op.run(tile_left, tile_right, tile_out);
}

static void routed_fp4(
    device half* activation,
    device uchar* weights,
    device uchar* scales,
    device float* destination,
    uint rows,
    uint cols,
    uint inner,
    uint col,
    uint tile)
{
    tensor<device half, dextents<int, 2>, tensor_inline> left(
        activation, dextents<int, 2>(int(inner), int(rows)), array<int, 2>{1, int(inner)});
    tensor<device metal_fp4_e2m1_format, dextents<int, 2>, tensor_inline, scales_plane> right(
        weights,
        dextents<int, 2>(int(inner), int(cols)),
        array<int, 2>{1, int(inner)},
        scales_plane(scales));
    tensor<device float, dextents<int, 2>, tensor_inline> out(
        destination, dextents<int, 2>(int(cols), int(rows)), array<int, 2>{1, int(cols)});
    constexpr auto desc = matmul2d_descriptor(
        32, 128, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tile_left = left.slice(0, int(tile) * 32);
    auto tile_right = right.slice(0, int(col));
    auto tile_out = out.slice(int(col), int(tile) * 32);
    op.run(tile_left, tile_right, tile_out);
}

static void routed_fp4_wide(
    device half* activation,
    device uchar* weights,
    device uchar* scales,
    device float* destination,
    uint rows,
    uint cols,
    uint inner,
    uint col,
    uint tile)
{
    tensor<device half, dextents<int, 2>, tensor_inline> left(
        activation, dextents<int, 2>(int(inner), int(rows)), array<int, 2>{1, int(inner)});
    tensor<device metal_fp4_e2m1_format, dextents<int, 2>, tensor_inline, scales_plane> right(
        weights,
        dextents<int, 2>(int(inner), int(cols)),
        array<int, 2>{1, int(inner)},
        scales_plane(scales));
    tensor<device float, dextents<int, 2>, tensor_inline> out(
        destination, dextents<int, 2>(int(cols), int(rows)), array<int, 2>{1, int(cols)});
    constexpr auto desc = matmul2d_descriptor(
        64, 64, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tile_left = left.slice(0, int(tile) * 64);
    auto tile_right = right.slice(0, int(col));
    auto tile_out = out.slice(int(col), int(tile) * 64);
    op.run(tile_left, tile_right, tile_out);
}

kernel void gather_routed(
    device const half* hidden [[buffer(0)]],
    device const uint* index [[buffer(1)]],
    device half* gather [[buffer(2)]],
    device const uint* packed [[buffer(3)]],
    device const uint* counts [[buffer(4)]],
    uint expert [[threadgroup_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]],
    uint lanes [[threads_per_threadgroup]])
{
    if (expert >= 256u) {
        return;
    }
    uint rows = counts[expert];
    uint src = packed[256u + expert];
    uint at = packed[expert];
    for (uint row = 0u; row < rows; ++row) {
        uint token = index[at + row];
        for (uint col = lane; col < 2048u; col += lanes) {
            gather[(src + row) * 2048u + col] = hidden[token * 2048u + col];
        }
    }
}

// One threadgroup is one 32 by 128 tile. Column groups cover the 1024-wide gate.
kernel void routed_gate(
    device const half* gather [[buffer(0)]],
    device uchar* images [[buffer(1)]],
    device const ulong* bases [[buffer(2)]],
    device const uchar* bits [[buffer(3)]],
    device const uint* counts [[buffer(4)]],
    device const uint* jobs [[buffer(5)]],
    device float* expert_out [[buffer(6)]],
    constant uint& layer [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    uint ntiles = jobs[0];
    uint job = tgid.y;
    if (job >= ntiles) {
        return;
    }
    uint at = 1u + job * 4u;
    uint expert = jobs[at];
    uint row_tile = jobs[at + 1u];
    uint out_row = jobs[at + 2u];
    uint src = jobs[at + 3u];
    uint count = counts[expert];
    ulong image = bases[layer * 256u + expert];
    bool fp8 = bits[layer * 256u + expert] == 8u;
    uint gate_span = fp8 ? 2097152u : 1048576u;
    device uchar* gate = images + image;
    device half* act = (device half*)(gather + src * 2048u);
    device float* gated = expert_out + out_row * 1024u;
    if (fp8) {
        if (tgid.x >= 8u) {
            return;
        }
        uint rows = (count + 31u) & ~31u;
        uint col = tgid.x * 128u;
        routed_fp8(act, gate, gate + gate_span, gated, rows, 1024u, 2048u, col, row_tile);
    } else {
        uint rows = (count + 63u) & ~63u;
        uint col = tgid.x * 64u;
        routed_fp4_wide(act, gate, gate + gate_span, gated, rows, 1024u, 2048u, col, row_tile);
    }
}

// One threadgroup is one 32 by 128 tile of the down projection.
kernel void routed_down(
    device uchar* images [[buffer(0)]],
    device const ulong* bases [[buffer(1)]],
    device const uchar* bits [[buffer(2)]],
    device const uint* counts [[buffer(3)]],
    device const uint* jobs [[buffer(4)]],
    device float* expert_out [[buffer(5)]],
    device const half* mid [[buffer(6)]],
    constant uint& layer [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    uint ntiles = jobs[0];
    uint job = tgid.y;
    if (job >= ntiles) {
        return;
    }
    uint at = 1u + job * 4u;
    uint expert = jobs[at];
    uint row_tile = jobs[at + 1u];
    uint out_row = jobs[at + 2u];
    uint count = counts[expert];
    ulong image = bases[layer * 256u + expert];
    bool fp8 = bits[layer * 256u + expert] == 8u;
    uint gate_span = fp8 ? 2097152u : 1048576u;
    uint down_span = fp8 ? 1048576u : 524288u;
    device uchar* down = images + image + gate_span + 65536u;
    device half* mid_rows = (device half*)(mid + out_row * 512u);
    device float* down_rows = expert_out + out_row * 2048u;
    if (fp8) {
        if (tgid.x >= 16u) {
            return;
        }
        uint rows = (count + 31u) & ~31u;
        uint col = tgid.x * 128u;
        routed_fp8(mid_rows, down, down + down_span, down_rows, rows, 2048u, 512u, col, row_tile);
    } else {
        uint rows = (count + 63u) & ~63u;
        uint col = tgid.x * 64u;
        routed_fp4_wide(mid_rows, down, down + down_span, down_rows, rows, 2048u, 512u, col, row_tile);
    }
}

// Pure-fp4 prefill. One threadgroup is one 64 by 64 tile.
kernel void routed_gate_fp4(
    device const half* gather [[buffer(0)]],
    device uchar* images [[buffer(1)]],
    device const ulong* bases [[buffer(2)]],
    device const uint* counts [[buffer(3)]],
    device const uint* jobs [[buffer(4)]],
    device float* expert_out [[buffer(5)]],
    constant uint& layer [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    uint ntiles = jobs[0];
    uint job = tgid.y;
    if (job >= ntiles) {
        return;
    }
    uint at = 1u + job * 4u;
    uint expert = jobs[at];
    uint row_tile = jobs[at + 1u];
    uint out_row = jobs[at + 2u];
    uint src = jobs[at + 3u];
    uint count = counts[expert];
    uint rows = (count + 63u) & ~63u;
    uint col = tgid.x * 64u;
    ulong image = bases[layer * 256u + expert];
    device uchar* gate = images + image;
    device half* act = (device half*)(gather + src * 2048u);
    device float* gated = expert_out + out_row * 1024u;
    routed_fp4_wide(act, gate, gate + 1048576u, gated, rows, 1024u, 2048u, col, row_tile);
}

kernel void routed_down_fp4(
    device uchar* images [[buffer(0)]],
    device const ulong* bases [[buffer(1)]],
    device const uint* counts [[buffer(2)]],
    device const uint* jobs [[buffer(3)]],
    device float* expert_out [[buffer(4)]],
    device const half* mid [[buffer(5)]],
    constant uint& layer [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    uint ntiles = jobs[0];
    uint job = tgid.y;
    if (job >= ntiles) {
        return;
    }
    uint at = 1u + job * 4u;
    uint expert = jobs[at];
    uint row_tile = jobs[at + 1u];
    uint out_row = jobs[at + 2u];
    uint count = counts[expert];
    uint rows = (count + 63u) & ~63u;
    uint col = tgid.x * 64u;
    ulong image = bases[layer * 256u + expert];
    device uchar* down = images + image + 1048576u + 65536u;
    device half* mid_rows = (device half*)(mid + out_row * 512u);
    device float* down_rows = expert_out + out_row * 2048u;
    routed_fp4_wide(mid_rows, down, down + 524288u, down_rows, rows, 2048u, 512u, col, row_tile);
}

// One token adds its eight experts in first-seen order. That is the same sum as
// walking experts serially, and the columns of one token stay coalesced.
kernel void routed_scatter(
    device const float* expert_out [[buffer(0)]],
    device float* acc [[buffer(1)]],
    device const uchar* route [[buffer(2)]],
    device const uint* index [[buffer(3)]],
    device const float* route_scale [[buffer(4)]],
    device const uint* packed [[buffer(5)]],
    device const uint* counts [[buffer(6)]],
    constant uint& tokens [[buffer(7)]],
    uint lane [[thread_index_in_threadgroup]],
    uint lanes [[threads_per_threadgroup]],
    uint token [[threadgroup_position_in_grid]])
{
    threadgroup uint rows[8];
    threadgroup float weights[8];
    if (token >= tokens) {
        return;
    }
    if (lane == 0u) {
        uint nused = packed[768];
        device const uint* order = packed + 512u;
        device const uint* ids = (device const uint*)(route + token * 64u);
        uint ranked[8];
        uint found_rows[8];
        float found_w[8];
        for (uint slot = 0u; slot < 8u; ++slot) {
            uint expert = ids[slot];
            uint rank = nused;
            for (uint step = 0u; step < nused; ++step) {
                if (order[step] == expert) {
                    rank = step;
                    break;
                }
            }
            uint base = packed[expert];
            uint n = counts[expert];
            uint lo = 0u;
            uint hi = n;
            while (lo < hi) {
                uint mid = (lo + hi) >> 1u;
                if (index[base + mid] < token) {
                    lo = mid + 1u;
                } else {
                    hi = mid;
                }
            }
            ranked[slot] = rank;
            found_rows[slot] = base + lo;
            found_w[slot] = 0.0f;
            if (lo < n && index[base + lo] == token) {
                found_w[slot] = route_scale[base + lo];
            }
        }
        for (uint i = 1u; i < 8u; ++i) {
            uint rank = ranked[i];
            uint row = found_rows[i];
            float weight = found_w[i];
            uint j = i;
            while (j > 0u && ranked[j - 1u] > rank) {
                ranked[j] = ranked[j - 1u];
                found_rows[j] = found_rows[j - 1u];
                found_w[j] = found_w[j - 1u];
                j -= 1u;
            }
            ranked[j] = rank;
            found_rows[j] = row;
            found_w[j] = weight;
        }
        for (uint slot = 0u; slot < 8u; ++slot) {
            rows[slot] = found_rows[slot];
            weights[slot] = found_w[slot];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float* dst = acc + token * 2048u;
    for (uint slot = 0u; slot < 8u; ++slot) {
        device const float* src = expert_out + (ulong)rows[slot] * 2048u;
        float weight = weights[slot];
        for (uint col = lane * 4u; col < 2048u; col += lanes * 4u) {
            float4 got = *(device const float4*)(src + col);
            device float4* out4 = (device float4*)(dst + col);
            *out4 = *out4 + weight * got;
        }
    }
}

kernel void attend_combine(
    device const float* partial [[buffer(0)]],
    device half* destination [[buffer(1)]],
    constant uint& splits [[buffer(2)]],
    uint lane [[thread_index_in_simdgroup]],
    uint head [[threadgroup_position_in_grid]])
{
    float outv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float running_max = -INFINITY;
    float running_sum = 0.0f;
    for (uint split = 0u; split < splits; ++split) {
        device const float* row = partial + (split * 16u + head) * 258u;
        float part_sum = row[1];
        if (!(part_sum > 0.0f)) {
            continue;
        }
        float part_max = row[0];
        float next = max(running_max, part_max);
        float rescale = exp(running_max - next);
        float bring = exp(part_max - next);
        running_sum = running_sum * rescale + part_sum * bring;
        for (uint i = 0u; i < 8u; ++i) {
            outv[i] = outv[i] * rescale + row[2u + lane * 8u + i] * bring;
        }
        running_max = next;
    }
    float inv = running_sum == 0.0f ? 0.0f : 1.0f / running_sum;
    device half* dest = destination + head * 256u;
    for (uint i = 0u; i < 8u; ++i) {
        dest[lane * 8u + i] = half(outv[i] * inv);
    }
}

// One row of the vision tower. Width is 1152.
kernel void vision_layernorm(
    device const float* rows [[buffer(0)]],
    device const half* gain [[buffer(1)]],
    device const half* shift [[buffer(2)]],
    device float* dest [[buffer(3)]],
    constant uint& width [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    uint lane [[thread_index_in_threadgroup]],
    uint token [[threadgroup_position_in_grid]])
{
    float sum = 0.0f;
    float sumsq = 0.0f;
    for (uint i = lane; i < width; i += 256u) {
        float value = rows[token * width + i];
        sum += value;
        sumsq += value * value;
    }
    threadgroup float sums[256];
    threadgroup float squares[256];
    sums[lane] = sum;
    squares[lane] = sumsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint span = 128u; span > 0u; span >>= 1u) {
        if (lane < span) {
            sums[lane] += sums[lane + span];
            squares[lane] += squares[lane + span];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mean = sums[0] / float(width);
    float var = squares[0] / float(width) - mean * mean;
    float inv = rsqrt(var + eps);
    for (uint i = lane; i < width; i += 256u) {
        float value = (rows[token * width + i] - mean) * inv;
        dest[token * width + i] = value * float(gain[i]) + float(shift[i]);
    }
}

kernel void vision_residual(
    device float* left [[buffer(0)]],
    device const float* right [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    left[gid] += right[gid];
}

// Abramowitz and Stegun 7.1.26. This Metal dialect has no erf builtin.
static float vision_erf(float x) {
    float sign = x < 0.0f ? -1.0f : 1.0f;
    float ax = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = 1.061405429f;
    poly = poly * t - 1.453152027f;
    poly = poly * t + 1.421413741f;
    poly = poly * t - 0.284496736f;
    poly = poly * t + 0.254829592f;
    poly = poly * t;
    return sign * (1.0f - poly * exp(-ax * ax));
}

kernel void vision_gelu_erf(
    device float* values [[buffer(0)]],
    uint gid [[thread_position_in_grid]])
{
    float value = values[gid];
    values[gid] = 0.5f * value * (1.0f + vision_erf(value * 0.7071067811865476f));
}

kernel void vision_gelu_tanh(
    device float* values [[buffer(0)]],
    uint gid [[thread_position_in_grid]])
{
    float value = values[gid];
    float cube = value + 0.044715f * value * value * value;
    float inner = 0.7978845608028654f * cube;
    // tanh overflows to NaN once exp(2x) leaves float32. The tails are saturated.
    float saturated = clamp(inner, -10.0f, 10.0f);
    values[gid] = 0.5f * value * (1.0f + tanh(saturated));
}

// Pack real rows into a 64-row-padded half matrix. The pad rows stay zero.
kernel void vision_cast_half(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint& rows [[buffer(2)]],
    constant uint& pad_rows [[buffer(3)]],
    constant uint& inner [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    uint span = pad_rows * inner;
    if (gid >= span) {
        return;
    }
    uint row = gid / inner;
    uint col = gid - row * inner;
    dst[gid] = row < rows ? half(src[row * inner + col]) : half(0.0);
}

kernel void vision_add_bias(
    device const float* src [[buffer(0)]],
    device const half* bias [[buffer(1)]],
    device float* dest [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& cols [[buffer(4)]],
    constant uint& src_stride [[buffer(5)]],
    constant uint& copy_cols [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.y >= rows || gid.x >= copy_cols) {
        return;
    }
    float value = src[gid.y * src_stride + gid.x] + float(bias[gid.x]);
    dest[gid.y * cols + gid.x] = value;
}

// Columns past the 64-wide matmul tile. One thread owns one output.
kernel void vision_tail_f16(
    device const half* activation [[buffer(0)]],
    device const half* weight [[buffer(1)]],
    device const half* bias [[buffer(2)]],
    device float* dest [[buffer(3)]],
    constant uint& rows [[buffer(4)]],
    constant uint& tail [[buffer(5)]],
    constant uint& inner [[buffer(6)]],
    constant uint& aligned [[buffer(7)]],
    constant uint& cols [[buffer(8)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.y >= rows || gid.x >= tail) {
        return;
    }
    device const half* act = activation + gid.y * inner;
    device const half* row = weight + gid.x * inner;
    float sum = float(bias[aligned + gid.x]);
    for (uint k = 0u; k < inner; ++k) {
        sum = fma(float(act[k]), float(row[k]), sum);
    }
    dest[gid.y * cols + aligned + gid.x] = sum;
}

kernel void vision_split_qkv(
    device const float* qkv [[buffer(0)]],
    device float* q [[buffer(1)]],
    device float* k [[buffer(2)]],
    device float* v [[buffer(3)]],
    constant uint& tokens [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint channel = gid.x;
    uint token = gid.y;
    if (token >= tokens || channel >= 1152u) {
        return;
    }
    uint base = token * 3456u + channel;
    uint out = token * 1152u + channel;
    q[out] = qkv[base];
    k[out] = qkv[base + 1152u];
    v[out] = qkv[base + 2304u];
}

kernel void vision_rope72(
    device float* values [[buffer(0)]],
    device const float* cosv [[buffer(1)]],
    device const float* sinv [[buffer(2)]],
    constant uint& tokens [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint token [[threadgroup_position_in_grid]])
{
    if (token >= tokens) {
        return;
    }
    for (uint index = tid; index < 576u; index += 256u) {
        uint head = index / 36u;
        uint pair = index - head * 36u;
        device float* row = values + (token * 16u + head) * 72u;
        float c = cosv[token * 72u + pair];
        float s = sinv[token * 72u + pair];
        float x0 = row[pair];
        float x1 = row[36u + pair];
        row[pair] = x0 * c - x1 * s;
        row[36u + pair] = x1 * c + x0 * s;
    }
}

// One query head. The grid is heads by tokens, 96 threads.
kernel void vision_attend72(
    device const float* query [[buffer(0)]],
    device const float* key [[buffer(1)]],
    device const float* value [[buffer(2)]],
    device float* destination [[buffer(3)]],
    constant uint& tokens [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    uint head = tgid.x;
    uint qindex = tgid.y;
    device const float* qrow = query + (qindex * 16u + head) * 72u;
    threadgroup float red[3];
    float running_max = -INFINITY;
    float running_sum = 0.0f;
    for (uint token = 0u; token < tokens; ++token) {
        device const float* krow = key + (token * 16u + head) * 72u;
        float mine = tid < 72u ? qrow[tid] * krow[tid] : 0.0f;
        float part = simd_sum(mine);
        if (lane == 0u) {
            red[simd] = part;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float score = (red[0] + red[1] + red[2]) * 0.11785113019775793f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float next = max(running_max, score);
        running_sum = running_sum * exp(running_max - next) + exp(score - next);
        running_max = next;
    }
    float acc = 0.0f;
    for (uint token = 0u; token < tokens; ++token) {
        device const float* krow = key + (token * 16u + head) * 72u;
        device const float* vrow = value + (token * 16u + head) * 72u;
        float mine = tid < 72u ? qrow[tid] * krow[tid] : 0.0f;
        float part = simd_sum(mine);
        if (lane == 0u) {
            red[simd] = part;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float score = (red[0] + red[1] + red[2]) * 0.11785113019775793f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float weight = exp(score - running_max) / running_sum;
        if (tid < 72u) {
            acc += weight * vrow[tid];
        }
    }
    if (tid < 72u) {
        destination[(qindex * 16u + head) * 72u + tid] = acc;
    }
}

// Bilinear sample of the 48 by 48 table, written in 2 by 2 merge order.
kernel void vision_pos(
    device const half* table [[buffer(0)]],
    device float* dest [[buffer(1)]],
    constant uint& grid_h [[buffer(2)]],
    constant uint& grid_w [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint patches = grid_h * grid_w;
    if (gid >= patches * 1152u) {
        return;
    }
    uint token = gid / 1152u;
    uint col = gid - token * 1152u;
    uint block = token >> 2u;
    uint local = token & 3u;
    uint blocks_w = grid_w >> 1u;
    uint h = (block / blocks_w) * 2u + (local >> 1u);
    uint w = (block - (block / blocks_w) * blocks_w) * 2u + (local & 1u);
    float h_idx = grid_h == 1u ? 0.0f : float(h) * 47.0f / float(grid_h - 1u);
    float w_idx = grid_w == 1u ? 0.0f : float(w) * 47.0f / float(grid_w - 1u);
    uint h0 = uint(h_idx);
    uint w0 = uint(w_idx);
    uint h1 = min(h0 + 1u, 47u);
    uint w1 = min(w0 + 1u, 47u);
    float dh = h_idx - float(h0);
    float dw = w_idx - float(w0);
    float w11 = dh * dw;
    float w10 = dh - w11;
    float w01 = dw - w11;
    float w00 = 1.0f - dh - w01;
    float acc = float(table[(h0 * 48u + w0) * 1152u + col]) * w00;
    acc += float(table[(h0 * 48u + w1) * 1152u + col]) * w01;
    acc += float(table[(h1 * 48u + w0) * 1152u + col]) * w10;
    acc += float(table[(h1 * 48u + w1) * 1152u + col]) * w11;
    dest[gid] = acc;
}

// Copy ``cols`` rows and zero the pad so the next matmul can read a 64-wide tile.
kernel void vision_pad_weight(
    device const half* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint& cols [[buffer(2)]],
    constant uint& pad_cols [[buffer(3)]],
    constant uint& inner [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= pad_cols * inner) {
        return;
    }
    uint row = gid / inner;
    dst[gid] = row < cols ? src[gid] : half(0.0);
}

// One head, 72 lanes padded to 128. Extra rows stay zero for the matmul tile.
kernel void vision_pack_head(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint& tokens [[buffer(2)]],
    constant uint& pad_rows [[buffer(3)]],
    constant uint& head [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= pad_rows * 128u) {
        return;
    }
    uint row = gid >> 7u;
    uint lane = gid & 127u;
    half value = half(0.0);
    if (row < tokens && lane < 72u) {
        value = half(src[(row * 16u + head) * 72u + lane]);
    }
    dst[gid] = value;
}

kernel void vision_copy_win(
    device const half* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint& start [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& padded [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    uint row = gid >> 7u;
    uint lane = gid & 127u;
    if (row >= padded) {
        return;
    }
    dst[gid] = row < rows ? src[(start + row) * 128u + lane] : half(0.0);
}

kernel void vision_attend_clear(
    device float* row_max [[buffer(0)]],
    device float* row_sum [[buffer(1)]],
    device float* row_out [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < rows * 128u) {
        row_out[gid] = 0.0f;
    }
    if (gid < rows) {
        row_max[gid] = -INFINITY;
        row_sum[gid] = 0.0f;
    }
}

// Fold one key window. Scale is 1/sqrt(72). Padded columns stay zero.
kernel void vision_attend_window(
    device const float* scores [[buffer(0)]],
    device half* probs [[buffer(1)]],
    device float* row_max [[buffer(2)]],
    device float* row_sum [[buffer(3)]],
    device float* row_out [[buffer(4)]],
    constant uint& rows [[buffer(5)]],
    constant uint& valid [[buffer(6)]],
    constant uint& padded [[buffer(7)]],
    constant uint& stride [[buffer(8)]],
    uint row [[thread_position_in_grid]])
{
    if (row >= rows) {
        return;
    }
    float window_max = -INFINITY;
    for (uint col = 0u; col < valid; ++col) {
        window_max = max(window_max, scores[row * stride + col] * 0.11785113019775793f);
    }
    float previous = row_max[row];
    float next = max(previous, window_max);
    float scale = exp(previous - next);
    float sum = row_sum[row] * scale;
    for (uint col = 0u; col < padded; ++col) {
        half stored = half(0.0);
        if (col < valid) {
            stored = half(exp(scores[row * stride + col] * 0.11785113019775793f - next));
            sum += float(stored);
        }
        probs[row * padded + col] = stored;
    }
    for (uint lane = 0u; lane < 128u; ++lane) {
        row_out[row * 128u + lane] *= scale;
    }
    row_max[row] = next;
    row_sum[row] = sum;
}

kernel void vision_transpose_128(
    device const half* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint& rows [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint col = gid >> 7u;
    uint lane = gid & 127u;
    if (col >= rows) {
        return;
    }
    dst[lane * rows + col] = src[col * 128u + lane];
}

kernel void vision_attend_add(
    device float* row_out [[buffer(0)]],
    device const float* contrib [[buffer(1)]],
    constant uint& rows [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= rows * 128u) {
        return;
    }
    row_out[gid] += contrib[gid];
}

kernel void vision_attend_store(
    device const float* row_sum [[buffer(0)]],
    device const float* row_out [[buffer(1)]],
    device float* destination [[buffer(2)]],
    constant uint& tokens [[buffer(3)]],
    constant uint& head [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    uint token = gid / 72u;
    uint lane = gid - token * 72u;
    if (token >= tokens) {
        return;
    }
    float inv = row_sum[token] == 0.0f ? 0.0f : 1.0f / row_sum[token];
    destination[(token * 16u + head) * 72u + lane] = row_out[token * 128u + lane] * inv;
}

// Add one layer's router ids. Groups of ``width`` ids are ``stride`` uints apart.
kernel void count_routes(
    device const uint* ids [[buffer(0)]],
    device atomic_uint* hist [[buffer(1)]],
    device atomic_uint* tokens_out [[buffer(2)]],
    constant uint& tokens [[buffer(3)]],
    constant uint& stride [[buffer(4)]],
    constant uint& width [[buffer(5)]],
    constant uint& add_tokens [[buffer(6)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid == 0u && add_tokens != 0u) {
        atomic_fetch_add_explicit(tokens_out, tokens, memory_order_relaxed);
    }
    uint n = tokens * width;
    if (gid >= n) {
        return;
    }
    uint token = gid / width;
    uint slot = gid - token * width;
    uint expert = ids[token * stride + slot];
    if (expert >= 256u) {
        return;
    }
    atomic_fetch_add_explicit(hist + expert, 1u, memory_order_relaxed);
}

