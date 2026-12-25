// Wan2.2 TI2V-5B CUDA step. Stored tensors are fp16.
// An int4 code is multiplied by its fp16 row scale and the product enters
// mma.sync.aligned.m16n8k16, which accumulates in fp32 registers. The store is fp16.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>

#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif

static cudaStream_t g_stream = nullptr;

static int check(cudaError_t status) {
    if (status == cudaSuccess) {
        return 0;
    }
    std::fprintf(stderr, "cuda: %s\n", cudaGetErrorString(status));
    return 1;
}

extern "C" API int engine_open() {
    if (g_stream != nullptr) {
        return 0;
    }
    int device = 0;
    if (check(cudaGetDevice(&device))) {
        return 2;
    }
    cudaDeviceProp prop{};
    if (check(cudaGetDeviceProperties(&prop, device))) {
        return 2;
    }
    if (prop.major < 8) {
        std::fprintf(stderr, "compute capability %d.%d is below 8.0\n", prop.major, prop.minor);
        return 3;
    }
    return check(cudaStreamCreate(&g_stream));
}

extern "C" API void engine_close() {
    if (g_stream != nullptr) {
        cudaStreamDestroy(g_stream);
        g_stream = nullptr;
    }
}

extern "C" API void* engine_alloc(size_t nbytes) {
    void* pointer = nullptr;
    if (cudaMalloc(&pointer, nbytes == 0 ? 1 : nbytes) != cudaSuccess) {
        return nullptr;
    }
    return pointer;
}

extern "C" API void engine_free(void* pointer) {
    if (pointer != nullptr) {
        cudaFree(pointer);
    }
}

extern "C" API int engine_h2d(void* destination, const void* source, size_t nbytes) {
    return check(cudaMemcpyAsync(destination, source, nbytes, cudaMemcpyHostToDevice, g_stream));
}

extern "C" API int engine_d2h(void* destination, const void* source, size_t nbytes) {
    int status = check(cudaMemcpyAsync(destination, source, nbytes, cudaMemcpyDeviceToHost, g_stream));
    if (status) {
        return status;
    }
    return check(cudaStreamSynchronize(g_stream));
}

extern "C" API int engine_sync() {
    return check(cudaStreamSynchronize(g_stream));
}

__device__ __forceinline__ unsigned pack_half(__half low, __half high) {
    unsigned out;
    asm volatile("mov.b32 %0, {%1, %2};" : "=r"(out) : "h"(__half_as_ushort(low)), "h"(__half_as_ushort(high)));
    return out;
}

__device__ __forceinline__ void mma_f16(
    float& d0, float& d1, float& d2, float& d3, unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(d0), "f"(d1), "f"(d2), "f"(d3));
}

__device__ __forceinline__ float code_at(const uint8_t* codes, const __half* scales, int row, int col, int inner) {
    unsigned byte = codes[(static_cast<long long>(row) * inner + col) >> 1];
    unsigned nibble = (col & 1) ? (byte >> 4) : (byte & 0xF);
    int code = static_cast<int>(nibble);
    if (code >= 8) {
        code -= 16;
    }
    return static_cast<float>(code) * __half2float(scales[row]);
}

__global__ void gemv_kernel(
    const uint8_t* codes, const __half* scales, const __half* source, __half* destination, int rows, int inner) {
    int row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    float acc = 0.0f;
    for (int col = threadIdx.x; col < inner; col += blockDim.x) {
        acc += code_at(codes, scales, row, col, inner) * __half2float(source[col]);
    }
    unsigned mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_xor_sync(mask, acc, offset);
    }
    __shared__ float warp[4];
    if (threadIdx.x < 4) {
        warp[threadIdx.x] = 0.0f;
    }
    __syncthreads();
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    if (lane == 0) {
        warp[warp_id] = acc;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float sum = warp[0] + warp[1] + warp[2] + warp[3];
        destination[row] = __float2half(sum);
    }
}

__global__ void gemm_kernel(
    const uint8_t* codes, const __half* scales, const __half* source, __half* destination, int rows, int inner,
    int tokens) {
    int tile_n = blockIdx.x;
    int tile_m = blockIdx.y;
    int lane = threadIdx.x & 31;
    int group = lane >> 2;
    int in_group = lane & 3;
    int row0 = tile_n * 8;
    int token0 = tile_m * 16;
    float d0 = 0.0f;
    float d1 = 0.0f;
    float d2 = 0.0f;
    float d3 = 0.0f;
    for (int k0 = 0; k0 < inner; k0 += 16) {
        __half a[8];
        __half b[4];
        for (int i = 0; i < 8; ++i) {
            int row = (i < 2 || (i >= 4 && i < 6)) ? group : group + 8;
            int col = (in_group * 2) + (i & 1);
            if (i >= 4) {
                col += 8;
            }
            int token = token0 + row;
            int k = k0 + col;
            float value = 0.0f;
            if (token < tokens && k < inner) {
                value = __half2float(source[static_cast<long long>(token) * inner + k]);
            }
            a[i] = __float2half(value);
        }
        for (int i = 0; i < 4; ++i) {
            int k_local = (in_group * 2) + (i & 1);
            if (i >= 2) {
                k_local += 8;
            }
            int n = row0 + group;
            int k = k0 + k_local;
            float value = 0.0f;
            if (n < rows && k < inner) {
                value = code_at(codes, scales, n, k, inner);
            }
            b[i] = __float2half(value);
        }
        mma_f16(
            d0, d1, d2, d3, pack_half(a[0], a[1]), pack_half(a[2], a[3]), pack_half(a[4], a[5]),
            pack_half(a[6], a[7]), pack_half(b[0], b[1]), pack_half(b[2], b[3]));
    }
    float out[4] = {d0, d1, d2, d3};
    for (int i = 0; i < 4; ++i) {
        int row = i < 2 ? group : group + 8;
        int col = (in_group * 2) + (i & 1);
        int token = token0 + row;
        int n = row0 + col;
        if (token < tokens && n < rows) {
            destination[static_cast<long long>(token) * rows + n] = __float2half(out[i]);
        }
    }
}

__device__ __forceinline__ float code_at_i8(const int8_t* codes, const __half* scales, int row, int col, int inner) {
    return static_cast<float>(codes[static_cast<long long>(row) * inner + col]) * __half2float(scales[row]);
}

__global__ void gemv_i8_kernel(
    const int8_t* codes, const __half* scales, const __half* source, __half* destination, int rows, int inner) {
    int row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    float acc = 0.0f;
    for (int col = threadIdx.x; col < inner; col += blockDim.x) {
        acc += code_at_i8(codes, scales, row, col, inner) * __half2float(source[col]);
    }
    unsigned mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_xor_sync(mask, acc, offset);
    }
    __shared__ float warp[4];
    if (threadIdx.x < 4) {
        warp[threadIdx.x] = 0.0f;
    }
    __syncthreads();
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    if (lane == 0) {
        warp[warp_id] = acc;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        destination[row] = __float2half(warp[0] + warp[1] + warp[2] + warp[3]);
    }
}

__global__ void gemm_i8_kernel(
    const int8_t* codes, const __half* scales, const __half* source, __half* destination, int rows, int inner,
    int tokens) {
    int tile_n = blockIdx.x;
    int tile_m = blockIdx.y;
    int lane = threadIdx.x & 31;
    int group = lane >> 2;
    int in_group = lane & 3;
    int row0 = tile_n * 8;
    int token0 = tile_m * 16;
    float d0 = 0.0f;
    float d1 = 0.0f;
    float d2 = 0.0f;
    float d3 = 0.0f;
    for (int k0 = 0; k0 < inner; k0 += 16) {
        __half a[8];
        __half b[4];
        for (int i = 0; i < 8; ++i) {
            int row = (i < 2 || (i >= 4 && i < 6)) ? group : group + 8;
            int col = (in_group * 2) + (i & 1);
            if (i >= 4) {
                col += 8;
            }
            int token = token0 + row;
            int k = k0 + col;
            float value = 0.0f;
            if (token < tokens && k < inner) {
                value = __half2float(source[static_cast<long long>(token) * inner + k]);
            }
            a[i] = __float2half(value);
        }
        for (int i = 0; i < 4; ++i) {
            int k_local = (in_group * 2) + (i & 1);
            if (i >= 2) {
                k_local += 8;
            }
            int n = row0 + group;
            int k = k0 + k_local;
            float value = 0.0f;
            if (n < rows && k < inner) {
                value = code_at_i8(codes, scales, n, k, inner);
            }
            b[i] = __float2half(value);
        }
        mma_f16(
            d0, d1, d2, d3, pack_half(a[0], a[1]), pack_half(a[2], a[3]), pack_half(a[4], a[5]),
            pack_half(a[6], a[7]), pack_half(b[0], b[1]), pack_half(b[2], b[3]));
    }
    float out[4] = {d0, d1, d2, d3};
    for (int i = 0; i < 4; ++i) {
        int row = i < 2 ? group : group + 8;
        int col = (in_group * 2) + (i & 1);
        int token = token0 + row;
        int n = row0 + col;
        if (token < tokens && n < rows) {
            destination[static_cast<long long>(token) * rows + n] = __float2half(out[i]);
        }
    }
}

extern "C" API int engine_linear(
    const void* codes, const void* scales, const void* source, void* destination, int rows, int inner, int tokens) {
    if (tokens < 1 || rows < 1 || inner < 1 || (inner & 1)) {
        return 1;
    }
    if (tokens == 1) {
        gemv_kernel<<<rows, 128, 0, g_stream>>>(
            static_cast<const uint8_t*>(codes), static_cast<const __half*>(scales), static_cast<const __half*>(source),
            static_cast<__half*>(destination), rows, inner);
        return check(cudaGetLastError());
    }
    dim3 grid((rows + 7) / 8, (tokens + 15) / 16);
    gemm_kernel<<<grid, 32, 0, g_stream>>>(
        static_cast<const uint8_t*>(codes), static_cast<const __half*>(scales), static_cast<const __half*>(source),
        static_cast<__half*>(destination), rows, inner, tokens);
    return check(cudaGetLastError());
}

extern "C" API int engine_linear_i8(
    const void* codes, const void* scales, const void* source, void* destination, int rows, int inner, int tokens) {
    if (tokens < 1 || rows < 1 || inner < 1) {
        return 1;
    }
    if (tokens == 1) {
        gemv_i8_kernel<<<rows, 128, 0, g_stream>>>(
            static_cast<const int8_t*>(codes), static_cast<const __half*>(scales), static_cast<const __half*>(source),
            static_cast<__half*>(destination), rows, inner);
        return check(cudaGetLastError());
    }
    dim3 grid((rows + 7) / 8, (tokens + 15) / 16);
    gemm_i8_kernel<<<grid, 32, 0, g_stream>>>(
        static_cast<const int8_t*>(codes), static_cast<const __half*>(scales), static_cast<const __half*>(source),
        static_cast<__half*>(destination), rows, inner, tokens);
    return check(cudaGetLastError());
}

__global__ void layernorm_kernel(const __half* source, __half* destination, int width) {
    float peak = 0.0f;
    float mean = 0.0f;
    float square = 0.0f;
    for (int col = threadIdx.x; col < width; col += blockDim.x) {
        peak = fmaxf(peak, fabsf(__half2float(source[col])));
    }
    unsigned mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        peak = fmaxf(peak, __shfl_xor_sync(mask, peak, offset));
    }
    float denom = peak > 0.0f ? peak : 1.0f;
    for (int col = threadIdx.x; col < width; col += blockDim.x) {
        float scaled = __half2float(__float2half(__half2float(source[col]) / denom));
        mean += scaled;
        square += scaled * scaled;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        mean += __shfl_xor_sync(mask, mean, offset);
        square += __shfl_xor_sync(mask, square, offset);
    }
    float inv = 1.0f / static_cast<float>(width);
    float center = mean * inv;
    float var = square * inv - center * center;
    float scale = rsqrtf(var + 1.0e-6f / (denom * denom));
    for (int col = threadIdx.x; col < width; col += blockDim.x) {
        float scaled = __half2float(source[col]) / denom;
        destination[col] = __float2half((scaled - center) * scale);
    }
}

__global__ void attend_kernel(
    const __half* query, const __half* key, const __half* value, __half* destination, int keys, int dim) {
    float max_score = -1.0e30f;
    for (int index = 0; index < keys; ++index) {
        float dot = 0.0f;
        for (int col = 0; col < dim; ++col) {
            dot += __half2float(query[col]) * __half2float(key[index * dim + col]);
        }
        max_score = fmaxf(max_score, dot);
    }
    float sum = 0.0f;
    for (int index = 0; index < keys; ++index) {
        float dot = 0.0f;
        for (int col = 0; col < dim; ++col) {
            dot += __half2float(query[col]) * __half2float(key[index * dim + col]);
        }
        sum += __expf(dot - max_score);
    }
    for (int col = 0; col < dim; ++col) {
        float mixed = 0.0f;
        for (int index = 0; index < keys; ++index) {
            float dot = 0.0f;
            for (int inner = 0; inner < dim; ++inner) {
                dot += __half2float(query[inner]) * __half2float(key[index * dim + inner]);
            }
            float weight = __expf(dot - max_score) / sum;
            mixed += weight * __half2float(value[index * dim + col]);
        }
        destination[col] = __float2half(mixed);
    }
}

static bool near(float got, float want, float tol) {
    float gap = got - want;
    if (gap < 0.0f) {
        gap = -gap;
    }
    return gap <= tol;
}

extern "C" API int engine_selfcheck() {
    constexpr int kTokens = 16;
    constexpr int kRows = 8;
    constexpr int kInner = 16;
    uint8_t codes[kRows * (kInner / 2)] = {};
    __half scales[kRows];
    __half act[kTokens * kInner];
    for (int row = 0; row < kRows; ++row) {
        codes[row * (kInner / 2)] = 0x01;
        scales[row] = __float2half(1.0f);
    }
    for (int token = 0; token < kTokens; ++token) {
        for (int col = 0; col < kInner; ++col) {
            act[token * kInner + col] = __float2half(col == 0 ? 1.0f : 0.0f);
        }
    }
    uint8_t* device_codes = static_cast<uint8_t*>(engine_alloc(sizeof(codes)));
    __half* device_scales = static_cast<__half*>(engine_alloc(sizeof(scales)));
    __half* device_act = static_cast<__half*>(engine_alloc(sizeof(act)));
    __half* device_out = static_cast<__half*>(engine_alloc(kTokens * kRows * sizeof(__half)));
    if (device_codes == nullptr || device_scales == nullptr || device_act == nullptr || device_out == nullptr) {
        return 4;
    }
    engine_h2d(device_codes, codes, sizeof(codes));
    engine_h2d(device_scales, scales, sizeof(scales));
    engine_h2d(device_act, act, sizeof(act));
    if (engine_linear(device_codes, device_scales, device_act, device_out, kRows, kInner, kTokens)) {
        return 5;
    }
    __half host[kTokens * kRows];
    if (engine_d2h(host, device_out, sizeof(host))) {
        return 6;
    }
    for (int index = 0; index < kTokens * kRows; ++index) {
        float value = __half2float(host[index]);
        if (!near(value, 1.0f, 0.02f)) {
            std::fprintf(stderr, "fp16 mma %d was %f\n", index, value);
            return 7;
        }
    }
    uint8_t nibble = 0x21;
    __half one = __float2half(1.0f);
    __half pair[2] = {__float2half(1.0f), __float2half(1.0f)};
    uint8_t* device_nibble = static_cast<uint8_t*>(engine_alloc(1));
    __half* device_one = static_cast<__half*>(engine_alloc(sizeof(one)));
    __half* device_pair = static_cast<__half*>(engine_alloc(sizeof(pair)));
    __half* device_dot = static_cast<__half*>(engine_alloc(sizeof(__half)));
    engine_h2d(device_nibble, &nibble, 1);
    engine_h2d(device_one, &one, sizeof(one));
    engine_h2d(device_pair, pair, sizeof(pair));
    if (engine_linear(device_nibble, device_one, device_pair, device_dot, 1, 2, 1)) {
        return 8;
    }
    __half dot{};
    if (engine_d2h(&dot, device_dot, sizeof(dot))) {
        return 8;
    }
    if (!near(__half2float(dot), 3.0f, 0.02f)) {
        std::fprintf(stderr, "int4 nibble dot was %f\n", __half2float(dot));
        return 9;
    }
    __half row[4] = {__float2half(0.0f), __float2half(0.0f), __float2half(0.0f), __float2half(2.0f)};
    __half* device_row = static_cast<__half*>(engine_alloc(sizeof(row)));
    __half* device_norm = static_cast<__half*>(engine_alloc(sizeof(row)));
    engine_h2d(device_row, row, sizeof(row));
    layernorm_kernel<<<1, 32, 0, g_stream>>>(device_row, device_norm, 4);
    if (check(cudaGetLastError())) {
        return 10;
    }
    __half norm[4];
    if (engine_d2h(norm, device_norm, sizeof(norm))) {
        return 10;
    }
    float inv = rsqrtf(0.75f + 1.0e-6f);
    if (!near(__half2float(norm[0]), -0.5f * inv, 0.05f) || !near(__half2float(norm[3]), 1.5f * inv, 0.05f)) {
        std::fprintf(stderr, "layernorm was %f %f\n", __half2float(norm[0]), __half2float(norm[3]));
        return 11;
    }
    __half query[4] = {__float2half(1.0f), __float2half(0.0f), __float2half(0.0f), __float2half(0.0f)};
    __half key[8];
    __half value[8];
    for (int index = 0; index < 8; ++index) {
        key[index] = __float2half(index % 4 == 0 ? 1.0f : 0.0f);
        value[index] = __float2half(0.0f);
    }
    value[0] = __float2half(2.0f);
    value[4] = __float2half(4.0f);
    __half* device_q = static_cast<__half*>(engine_alloc(sizeof(query)));
    __half* device_k = static_cast<__half*>(engine_alloc(sizeof(key)));
    __half* device_v = static_cast<__half*>(engine_alloc(sizeof(value)));
    __half* device_mix = static_cast<__half*>(engine_alloc(sizeof(query)));
    engine_h2d(device_q, query, sizeof(query));
    engine_h2d(device_k, key, sizeof(key));
    engine_h2d(device_v, value, sizeof(value));
    attend_kernel<<<1, 1, 0, g_stream>>>(device_q, device_k, device_v, device_mix, 2, 4);
    if (check(cudaGetLastError())) {
        return 12;
    }
    __half mix[4];
    if (engine_d2h(mix, device_mix, sizeof(mix))) {
        return 12;
    }
    if (!near(__half2float(mix[0]), 3.0f, 0.02f)) {
        std::fprintf(stderr, "attention was %f\n", __half2float(mix[0]));
        return 13;
    }
    engine_free(device_codes);
    engine_free(device_scales);
    engine_free(device_act);
    engine_free(device_out);
    engine_free(device_nibble);
    engine_free(device_one);
    engine_free(device_pair);
    engine_free(device_dot);
    engine_free(device_row);
    engine_free(device_norm);
    engine_free(device_q);
    engine_free(device_k);
    engine_free(device_v);
    engine_free(device_mix);
    return 0;
}

__global__ void gemm_f16_kernel(
    const __half* weight, const __half* source, __half* destination, int rows, int inner, int tokens) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int group = lane >> 2;
    int in_group = lane & 3;
    int token0 = blockIdx.y * 64 + warp * 16;
    int row_base = blockIdx.x * 32;
    float acc[4][4];
    for (int tile = 0; tile < 4; ++tile) {
        acc[tile][0] = 0.0f;
        acc[tile][1] = 0.0f;
        acc[tile][2] = 0.0f;
        acc[tile][3] = 0.0f;
    }
    __shared__ __half tile_a[64][16];
    __shared__ __half tile_b[32][16];
    for (int k0 = 0; k0 < inner; k0 += 16) {
        for (int i = threadIdx.x; i < 64 * 16; i += 128) {
            int token = blockIdx.y * 64 + (i >> 4);
            int k = k0 + (i & 15);
            tile_a[i >> 4][i & 15] = (token < tokens && k < inner)
                ? source[static_cast<long long>(token) * inner + k]
                : __float2half(0.0f);
        }
        for (int i = threadIdx.x; i < 32 * 16; i += 128) {
            int n = row_base + (i >> 4);
            int k = k0 + (i & 15);
            tile_b[i >> 4][i & 15] = (n < rows && k < inner)
                ? weight[static_cast<long long>(n) * inner + k]
                : __float2half(0.0f);
        }
        __syncthreads();
        __half a[8];
        for (int i = 0; i < 8; ++i) {
            int row = (i < 2 || (i >= 4 && i < 6)) ? group : group + 8;
            int col = (in_group * 2) + (i & 1);
            if (i >= 4) {
                col += 8;
            }
            a[i] = tile_a[warp * 16 + row][col];
        }
        for (int tile = 0; tile < 4; ++tile) {
            __half b[4];
            for (int i = 0; i < 4; ++i) {
                int k_local = (in_group * 2) + (i & 1);
                if (i >= 2) {
                    k_local += 8;
                }
                b[i] = tile_b[tile * 8 + group][k_local];
            }
            mma_f16(
                acc[tile][0], acc[tile][1], acc[tile][2], acc[tile][3], pack_half(a[0], a[1]), pack_half(a[2], a[3]),
                pack_half(a[4], a[5]), pack_half(a[6], a[7]), pack_half(b[0], b[1]), pack_half(b[2], b[3]));
        }
        __syncthreads();
    }
    for (int tile = 0; tile < 4; ++tile) {
        for (int i = 0; i < 4; ++i) {
            int row = i < 2 ? group : group + 8;
            int col = (in_group * 2) + (i & 1);
            int token = token0 + row;
            int n = row_base + tile * 8 + col;
            if (token < tokens && n < rows) {
                destination[static_cast<long long>(token) * rows + n] = __float2half(acc[tile][i]);
            }
        }
    }
}

__global__ void gemv_f16_kernel(
    const __half* weight, const __half* source, __half* destination, int rows, int inner) {
    int row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    float acc = 0.0f;
    for (int col = threadIdx.x; col < inner; col += blockDim.x) {
        acc += __half2float(weight[static_cast<long long>(row) * inner + col]) * __half2float(source[col]);
    }
    unsigned mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_xor_sync(mask, acc, offset);
    }
    __shared__ float warp[4];
    if (threadIdx.x < 4) {
        warp[threadIdx.x] = 0.0f;
    }
    __syncthreads();
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    if (lane == 0) {
        warp[warp_id] = acc;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        destination[row] = __float2half(warp[0] + warp[1] + warp[2] + warp[3]);
    }
}

extern "C" API int engine_linear_f16(
    const void* weight, const void* source, void* destination, int rows, int inner, int tokens) {
    if (tokens < 1 || rows < 1 || inner < 1) {
        return 1;
    }
    if (tokens == 1) {
        gemv_f16_kernel<<<rows, 128, 0, g_stream>>>(
            static_cast<const __half*>(weight), static_cast<const __half*>(source),
            static_cast<__half*>(destination), rows, inner);
        return check(cudaGetLastError());
    }
    dim3 grid((rows + 31) / 32, (tokens + 63) / 64);
    gemm_f16_kernel<<<grid, 128, 0, g_stream>>>(
        static_cast<const __half*>(weight), static_cast<const __half*>(source),
        static_cast<__half*>(destination), rows, inner, tokens);
    return check(cudaGetLastError());
}

__global__ void pack_head_kernel(
    const __half* source, __half* destination, int tokens, int width, int dim, int head) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int count = tokens * dim;
    if (index >= count) {
        return;
    }
    int token = index / dim;
    int col = index - token * dim;
    destination[index] = source[token * width + head * dim + col];
}

extern "C" API int engine_pack_head(
    const void* source, void* destination, int tokens, int width, int dim, int head) {
    int count = tokens * dim;
    pack_head_kernel<<<(count + 255) / 256, 256, 0, g_stream>>>(
        static_cast<const __half*>(source), static_cast<__half*>(destination), tokens, width, dim, head);
    return check(cudaGetLastError());
}

__global__ void unpack_head_kernel(
    const __half* source, __half* destination, int tokens, int width, int dim, int head) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int count = tokens * dim;
    if (index >= count) {
        return;
    }
    int token = index / dim;
    int col = index - token * dim;
    destination[token * width + head * dim + col] = source[index];
}

extern "C" API int engine_unpack_head(
    const void* source, void* destination, int tokens, int width, int dim, int head) {
    int count = tokens * dim;
    unpack_head_kernel<<<(count + 255) / 256, 256, 0, g_stream>>>(
        static_cast<const __half*>(source), static_cast<__half*>(destination), tokens, width, dim, head);
    return check(cudaGetLastError());
}

__global__ void transpose_f16_kernel(const __half* source, __half* destination, int rows, int cols) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int count = rows * cols;
    if (index >= count) {
        return;
    }
    int row = index / cols;
    int col = index - row * cols;
    destination[col * rows + row] = source[index];
}

extern "C" API int engine_transpose_f16(const void* source, void* destination, int rows, int cols) {
    int count = rows * cols;
    transpose_f16_kernel<<<(count + 255) / 256, 256, 0, g_stream>>>(
        static_cast<const __half*>(source), static_cast<__half*>(destination), rows, cols);
    return check(cudaGetLastError());
}

__global__ void softmax_rows_kernel(__half* values, int rows, int cols, float scale) {
    int row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    __half* line = values + static_cast<long long>(row) * cols;
    float peak = -1.0e30f;
    for (int col = threadIdx.x; col < cols; col += blockDim.x) {
        peak = fmaxf(peak, __half2float(line[col]) * scale);
    }
    unsigned mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        peak = fmaxf(peak, __shfl_xor_sync(mask, peak, offset));
    }
    __shared__ float warp_peak[8];
    if (threadIdx.x < 8) {
        warp_peak[threadIdx.x] = -1.0e30f;
    }
    __syncthreads();
    if ((threadIdx.x & 31) == 0) {
        warp_peak[threadIdx.x >> 5] = peak;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float shared = warp_peak[0];
        for (int i = 1; i < 8; ++i) {
            shared = fmaxf(shared, warp_peak[i]);
        }
        warp_peak[0] = shared;
    }
    __syncthreads();
    peak = warp_peak[0];
    float sum = 0.0f;
    for (int col = threadIdx.x; col < cols; col += blockDim.x) {
        sum += expf(__half2float(line[col]) * scale - peak);
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_xor_sync(mask, sum, offset);
    }
    __shared__ float warp_sum[8];
    if (threadIdx.x < 8) {
        warp_sum[threadIdx.x] = 0.0f;
    }
    __syncthreads();
    if ((threadIdx.x & 31) == 0) {
        warp_sum[threadIdx.x >> 5] = sum;
    }
    __syncthreads();
    __shared__ float shared_sum;
    if (threadIdx.x == 0) {
        float total = 0.0f;
        for (int i = 0; i < 8; ++i) {
            total += warp_sum[i];
        }
        shared_sum = total;
    }
    __syncthreads();
    for (int col = threadIdx.x; col < cols; col += blockDim.x) {
        line[col] = __float2half(expf(__half2float(line[col]) * scale - peak) / shared_sum);
    }
}

extern "C" API int engine_softmax_rows(void* values, int rows, int cols, float scale) {
    softmax_rows_kernel<<<rows, 128, 0, g_stream>>>(static_cast<__half*>(values), rows, cols, scale);
    return check(cudaGetLastError());
}

__global__ void bias_kernel(__half* values, const __half* bias, int tokens, int rows) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int count = tokens * rows;
    if (index >= count) {
        return;
    }
    int col = index % rows;
    values[index] = __float2half(__half2float(values[index]) + __half2float(bias[col]));
}

extern "C" API int engine_bias(void* values, const void* bias, int tokens, int rows) {
    int count = tokens * rows;
    bias_kernel<<<(count + 255) / 256, 256, 0, g_stream>>>(
        static_cast<__half*>(values), static_cast<const __half*>(bias), tokens, rows);
    return check(cudaGetLastError());
}

__global__ void layernorm_rows_kernel(
    const __half* source, const __half* weight, const __half* bias, __half* destination, int rows, int width,
    float eps) {
    int row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    const __half* src = source + static_cast<long long>(row) * width;
    __half* dst = destination + static_cast<long long>(row) * width;
    float mean = 0.0f;
    float square = 0.0f;
    for (int col = threadIdx.x; col < width; col += blockDim.x) {
        float value = __half2float(src[col]);
        mean += value;
        square += value * value;
    }
    unsigned mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        mean += __shfl_xor_sync(mask, mean, offset);
        square += __shfl_xor_sync(mask, square, offset);
    }
    __shared__ float warp_mean[8];
    __shared__ float warp_square[8];
    if (threadIdx.x < 8) {
        warp_mean[threadIdx.x] = 0.0f;
        warp_square[threadIdx.x] = 0.0f;
    }
    __syncthreads();
    if ((threadIdx.x & 31) == 0) {
        warp_mean[threadIdx.x >> 5] = mean;
        warp_square[threadIdx.x >> 5] = square;
    }
    __syncthreads();
    __shared__ float shared_mean;
    __shared__ float shared_inv;
    if (threadIdx.x == 0) {
        float total_mean = 0.0f;
        float total_square = 0.0f;
        for (int i = 0; i < 8; ++i) {
            total_mean += warp_mean[i];
            total_square += warp_square[i];
        }
        float inv = 1.0f / static_cast<float>(width);
        shared_mean = total_mean * inv;
        float var = total_square * inv - shared_mean * shared_mean;
        shared_inv = rsqrtf(var + eps);
    }
    __syncthreads();
    for (int col = threadIdx.x; col < width; col += blockDim.x) {
        float value = (__half2float(src[col]) - shared_mean) * shared_inv;
        if (weight != nullptr) {
            value *= __half2float(weight[col]);
        }
        if (bias != nullptr) {
            value += __half2float(bias[col]);
        }
        dst[col] = __float2half(value);
    }
}

extern "C" API int engine_layernorm(
    const void* source, const void* weight, const void* bias, void* destination, int rows, int width, float eps) {
    layernorm_rows_kernel<<<rows, 128, 0, g_stream>>>(
        static_cast<const __half*>(source), static_cast<const __half*>(weight), static_cast<const __half*>(bias),
        static_cast<__half*>(destination), rows, width, eps);
    return check(cudaGetLastError());
}

__global__ void rmsnorm_rows_kernel(
    const __half* source, const __half* weight, __half* destination, int rows, int width, float eps) {
    int row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    const __half* src = source + static_cast<long long>(row) * width;
    __half* dst = destination + static_cast<long long>(row) * width;
    float square = 0.0f;
    for (int col = threadIdx.x; col < width; col += blockDim.x) {
        float value = __half2float(src[col]);
        square += value * value;
    }
    unsigned mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        square += __shfl_xor_sync(mask, square, offset);
    }
    __shared__ float warp[8];
    if (threadIdx.x < 8) {
        warp[threadIdx.x] = 0.0f;
    }
    __syncthreads();
    if ((threadIdx.x & 31) == 0) {
        warp[threadIdx.x >> 5] = square;
    }
    __syncthreads();
    __shared__ float shared_inv;
    if (threadIdx.x == 0) {
        float sum = 0.0f;
        for (int i = 0; i < 8; ++i) {
            sum += warp[i];
        }
        shared_inv = rsqrtf(sum / static_cast<float>(width) + eps);
    }
    __syncthreads();
    for (int col = threadIdx.x; col < width; col += blockDim.x) {
        float value = __half2float(src[col]) * shared_inv;
        if (weight != nullptr) {
            value *= __half2float(weight[col]);
        }
        dst[col] = __float2half(value);
    }
}

extern "C" API int engine_rmsnorm(
    const void* source, const void* weight, void* destination, int rows, int width, float eps) {
    rmsnorm_rows_kernel<<<rows, 128, 0, g_stream>>>(
        static_cast<const __half*>(source), static_cast<const __half*>(weight), static_cast<__half*>(destination),
        rows, width, eps);
    return check(cudaGetLastError());
}

__global__ void gelu_kernel(const __half* source, __half* destination, int count) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) {
        return;
    }
    float value = __half2float(source[index]);
    float inner = 0.7978845608f * (value + 0.044715f * value * value * value);
    destination[index] = __float2half(0.5f * value * (1.0f + tanhf(inner)));
}

extern "C" API int engine_gelu(const void* source, void* destination, int count) {
    gelu_kernel<<<(count + 255) / 256, 256, 0, g_stream>>>(
        static_cast<const __half*>(source), static_cast<__half*>(destination), count);
    return check(cudaGetLastError());
}

__global__ void silu_kernel(const __half* source, __half* destination, int count) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) {
        return;
    }
    float value = __half2float(source[index]);
    destination[index] = __float2half(value / (1.0f + expf(-value)));
}

extern "C" API int engine_silu(const void* source, void* destination, int count) {
    silu_kernel<<<(count + 255) / 256, 256, 0, g_stream>>>(
        static_cast<const __half*>(source), static_cast<__half*>(destination), count);
    return check(cudaGetLastError());
}

__global__ void modulate_kernel(
    const __half* source, const __half* shift, const __half* scale, __half* destination, int tokens, int width) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int count = tokens * width;
    if (index >= count) {
        return;
    }
    int token = index / width;
    int col = index % width;
    float value = __half2float(source[index]);
    float s = __half2float(scale[static_cast<long long>(token) * width + col]);
    float b = __half2float(shift[static_cast<long long>(token) * width + col]);
    destination[index] = __float2half(value * (1.0f + s) + b);
}

extern "C" API int engine_modulate(
    const void* source, const void* shift, const void* scale, void* destination, int tokens, int width) {
    int count = tokens * width;
    modulate_kernel<<<(count + 255) / 256, 256, 0, g_stream>>>(
        static_cast<const __half*>(source), static_cast<const __half*>(shift), static_cast<const __half*>(scale),
        static_cast<__half*>(destination), tokens, width);
    return check(cudaGetLastError());
}

__global__ void add_kernel(const __half* left, const __half* right, __half* destination, int count) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) {
        return;
    }
    destination[index] = __float2half(__half2float(left[index]) + __half2float(right[index]));
}

extern "C" API int engine_add(const void* left, const void* right, void* destination, int count) {
    add_kernel<<<(count + 255) / 256, 256, 0, g_stream>>>(
        static_cast<const __half*>(left), static_cast<const __half*>(right), static_cast<__half*>(destination),
        count);
    return check(cudaGetLastError());
}

__global__ void gate_kernel(
    const __half* residual, const __half* update, const __half* gate, __half* destination, int tokens, int width) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int count = tokens * width;
    if (index >= count) {
        return;
    }
    int token = index / width;
    int col = index % width;
    float value = __half2float(residual[index]) +
        __half2float(update[index]) * __half2float(gate[static_cast<long long>(token) * width + col]);
    destination[index] = __float2half(value);
}

extern "C" API int engine_gate(
    const void* residual, const void* update, const void* gate, void* destination, int tokens, int width) {
    int count = tokens * width;
    gate_kernel<<<(count + 255) / 256, 256, 0, g_stream>>>(
        static_cast<const __half*>(residual), static_cast<const __half*>(update), static_cast<const __half*>(gate),
        static_cast<__half*>(destination), tokens, width);
    return check(cudaGetLastError());
}

__global__ void mul_kernel(const __half* left, const __half* right, __half* destination, int count) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) {
        return;
    }
    destination[index] = __float2half(__half2float(left[index]) * __half2float(right[index]));
}

extern "C" API int engine_mul(const void* left, const void* right, void* destination, int count) {
    mul_kernel<<<(count + 255) / 256, 256, 0, g_stream>>>(
        static_cast<const __half*>(left), static_cast<const __half*>(right), static_cast<__half*>(destination),
        count);
    return check(cudaGetLastError());
}

__global__ void rope_kernel(__half* rows, const float* tables, int tokens, int heads, int height, int width) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int pairs = 64;
    int count = tokens * heads * pairs;
    if (index >= count) {
        return;
    }
    int pair = index % pairs;
    int head = (index / pairs) % heads;
    int token = index / (pairs * heads);
    int spatial = height * width;
    int frame = token / spatial;
    int rem = token - frame * spatial;
    int y = rem / width;
    int x = rem - y * width;
    const float* table = tables;
    int axis = pair;
    int position = frame;
    if (pair >= 22 && pair < 43) {
        table = tables + 1024 * 44;
        axis = pair - 22;
        position = y;
    } else if (pair >= 43) {
        table = tables + 1024 * 44 + 1024 * 42;
        axis = pair - 43;
        position = x;
    }
    int width_axis = pair < 22 ? 22 : 21;
    float cosine = table[position * (width_axis * 2) + axis];
    float sine = table[position * (width_axis * 2) + width_axis + axis];
    int base = ((token * heads + head) * 64 + pair) * 2;
    float even = __half2float(rows[base]);
    float odd = __half2float(rows[base + 1]);
    rows[base] = __float2half(even * cosine - odd * sine);
    rows[base + 1] = __float2half(even * sine + odd * cosine);
}

extern "C" API int engine_rope(void* rows, const void* tables, int tokens, int heads, int height, int width) {
    int count = tokens * heads * 64;
    rope_kernel<<<(count + 255) / 256, 256, 0, g_stream>>>(
        static_cast<__half*>(rows), static_cast<const float*>(tables), tokens, heads, height, width);
    return check(cudaGetLastError());
}

__device__ float block_dot_f16(const __half* left, const __half* right, int dim) {
    float dot = 0.0f;
    for (int col = threadIdx.x; col < dim; col += blockDim.x) {
        dot += __half2float(left[col]) * __half2float(right[col]);
    }
    unsigned warp_mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        dot += __shfl_xor_sync(warp_mask, dot, offset);
    }
    __shared__ float warp[8];
    if (threadIdx.x < 8) {
        warp[threadIdx.x] = 0.0f;
    }
    __syncthreads();
    if ((threadIdx.x & 31) == 0) {
        warp[threadIdx.x >> 5] = dot;
    }
    __syncthreads();
    float sum = 0.0f;
    for (int i = 0; i < 8; ++i) {
        sum += warp[i];
    }
    return sum;
}

__global__ void attend_heads_kernel(
    const __half* query, const __half* key, const __half* value, const __half* bias, const unsigned char* mask,
    float* scores, __half* destination, int queries, int keys, int dim, int heads, float scale) {
    int q = blockIdx.x;
    int head = blockIdx.y;
    if (q >= queries || head >= heads) {
        return;
    }
    const __half* qrow = query + (static_cast<long long>(q) * heads + head) * dim;
    float* row = scores + (static_cast<long long>(q) * heads + head) * keys;
    float max_score = -1.0e30f;
    for (int k = 0; k < keys; ++k) {
        float score = -1.0e30f;
        if (mask == nullptr || mask[k] != 0) {
            const __half* krow = key + (static_cast<long long>(k) * heads + head) * dim;
            score = block_dot_f16(qrow, krow, dim) * scale;
            if (bias != nullptr) {
                score += __half2float(bias[(static_cast<long long>(head) * queries + q) * keys + k]);
            }
        }
        if (threadIdx.x == 0) {
            row[k] = score;
        }
        max_score = fmaxf(max_score, score);
        __syncthreads();
    }
    __shared__ float shared_max;
    __shared__ float shared_sum;
    if (threadIdx.x == 0) {
        shared_max = max_score;
        shared_sum = 0.0f;
        for (int k = 0; k < keys; ++k) {
            if (row[k] > -1.0e29f) {
                shared_sum += expf(row[k] - shared_max);
            }
        }
    }
    __syncthreads();
    for (int col = threadIdx.x; col < dim; col += blockDim.x) {
        float mixed = 0.0f;
        for (int k = 0; k < keys; ++k) {
            if (row[k] <= -1.0e29f) {
                continue;
            }
            mixed += expf(row[k] - shared_max) / shared_sum *
                __half2float(value[(static_cast<long long>(k) * heads + head) * dim + col]);
        }
        destination[(static_cast<long long>(q) * heads + head) * dim + col] = __float2half(mixed);
    }
}

extern "C" API int engine_attend(
    const void* query, const void* key, const void* value, const void* bias, const void* mask, void* destination,
    int queries, int keys, int dim, int heads, float scale) {
    float* scores = static_cast<float*>(engine_alloc(static_cast<size_t>(queries) * heads * keys * sizeof(float)));
    if (scores == nullptr) {
        return 1;
    }
    dim3 grid(queries, heads);
    attend_heads_kernel<<<grid, 128, 0, g_stream>>>(
        static_cast<const __half*>(query), static_cast<const __half*>(key), static_cast<const __half*>(value),
        static_cast<const __half*>(bias), static_cast<const unsigned char*>(mask), scores,
        static_cast<__half*>(destination), queries, keys, dim, heads, scale);
    int status = check(cudaGetLastError());
    if (status == 0) {
        status = engine_sync();
    }
    engine_free(scores);
    return status;
}

__global__ void im2col_kernel(
    const float* input, __half* columns, int ic, int frames, int height, int width, int kt, int kh, int kw, int ot,
    int oh, int ow, int st, int sh, int sw, int pt, int ph, int pw, int site0, int sites) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int taps = ic * kt * kh * kw;
    int count = sites * taps;
    if (index >= count) {
        return;
    }
    int tap = index % taps;
    int site = site0 + index / taps;
    int ow_i = site % ow;
    int oh_i = (site / ow) % oh;
    int ot_i = site / (ow * oh);
    int kw_i = tap % kw;
    int kh_i = (tap / kw) % kh;
    int kt_i = (tap / (kw * kh)) % kt;
    int ic_i = tap / (kw * kh * kt);
    int t = ot_i * st + kt_i - pt;
    int h = oh_i * sh + kh_i - ph;
    int w = ow_i * sw + kw_i - pw;
    float value = 0.0f;
    if (t >= 0 && t < frames && h >= 0 && h < height && w >= 0 && w < width) {
        value = input[((static_cast<long long>(ic_i) * frames + t) * height + h) * width + w];
    }
    columns[index] = __float2half(value);
}

extern "C" API int engine_im2col(
    const void* input, void* columns, int ic, int frames, int height, int width, int kt, int kh, int kw, int ot,
    int oh, int ow, int st, int sh, int sw, int pt, int ph, int pw, int site0, int sites) {
    int count = sites * ic * kt * kh * kw;
    im2col_kernel<<<(count + 255) / 256, 256, 0, g_stream>>>(
        static_cast<const float*>(input), static_cast<__half*>(columns), ic, frames, height, width, kt, kh, kw, ot,
        oh, ow, st, sh, sw, pt, ph, pw, site0, sites);
    return check(cudaGetLastError());
}

__global__ void scatter_conv_kernel(
    const __half* rows, const float* bias, float* output, int oc, int sites, int site0, int ot, int oh, int ow) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int count = sites * oc;
    if (index >= count) {
        return;
    }
    int channel = index % oc;
    int site = site0 + index / oc;
    float value = __half2float(rows[index]);
    if (bias != nullptr) {
        value += bias[channel];
    }
    int ow_i = site % ow;
    int oh_i = (site / ow) % oh;
    int ot_i = site / (ow * oh);
    output[((static_cast<long long>(channel) * ot + ot_i) * oh + oh_i) * ow + ow_i] = value;
}

extern "C" API int engine_scatter_conv(
    const void* rows, const void* bias, void* output, int oc, int sites, int site0, int ot, int oh, int ow) {
    int count = sites * oc;
    scatter_conv_kernel<<<(count + 255) / 256, 256, 0, g_stream>>>(
        static_cast<const __half*>(rows), static_cast<const float*>(bias), static_cast<float*>(output), oc, sites,
        site0, ot, oh, ow);
    return check(cudaGetLastError());
}

__global__ void channel_rms_kernel(const float* source, const float* gamma, float* destination, int channels, int sites) {
    int site = blockIdx.x;
    if (site >= sites) {
        return;
    }
    float square = 0.0f;
    for (int channel = threadIdx.x; channel < channels; channel += blockDim.x) {
        float value = source[static_cast<long long>(channel) * sites + site];
        square += value * value;
    }
    unsigned mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        square += __shfl_xor_sync(mask, square, offset);
    }
    __shared__ float warp[8];
    if (threadIdx.x < 8) {
        warp[threadIdx.x] = 0.0f;
    }
    __syncthreads();
    if ((threadIdx.x & 31) == 0) {
        warp[threadIdx.x >> 5] = square;
    }
    __syncthreads();
    __shared__ float inv;
    if (threadIdx.x == 0) {
        float sum = 0.0f;
        for (int i = 0; i < 8; ++i) {
            sum += warp[i];
        }
        inv = rsqrtf(sum / static_cast<float>(channels) + 1.0e-6f);
    }
    __syncthreads();
    for (int channel = threadIdx.x; channel < channels; channel += blockDim.x) {
        float value = source[static_cast<long long>(channel) * sites + site] * inv * gamma[channel];
        destination[static_cast<long long>(channel) * sites + site] = value;
    }
}

extern "C" API int engine_channel_rms(const void* source, const void* gamma, void* destination, int channels, int sites) {
    channel_rms_kernel<<<sites, 128, 0, g_stream>>>(
        static_cast<const float*>(source), static_cast<const float*>(gamma), static_cast<float*>(destination),
        channels, sites);
    return check(cudaGetLastError());
}

__global__ void silu_f32_kernel(const float* source, float* destination, int count) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) {
        return;
    }
    float value = source[index];
    destination[index] = value / (1.0f + expf(-value));
}

extern "C" API int engine_silu_f32(const void* source, void* destination, int count) {
    silu_f32_kernel<<<(count + 255) / 256, 256, 0, g_stream>>>(
        static_cast<const float*>(source), static_cast<float*>(destination), count);
    return check(cudaGetLastError());
}

__global__ void add_f32_kernel(const float* left, const float* right, float* destination, int count) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) {
        return;
    }
    destination[index] = left[index] + right[index];
}

extern "C" API int engine_add_f32(const void* left, const void* right, void* destination, int count) {
    add_f32_kernel<<<(count + 255) / 256, 256, 0, g_stream>>>(
        static_cast<const float*>(left), static_cast<const float*>(right), static_cast<float*>(destination), count);
    return check(cudaGetLastError());
}

__device__ __forceinline__ float code_at_f32(const uint8_t* codes, const float* scales, int row, int col, int inner) {
    unsigned byte = codes[(static_cast<long long>(row) * inner + col) >> 1];
    unsigned nibble = (col & 1) ? (byte >> 4) : (byte & 0xF);
    int code = static_cast<int>(nibble);
    if (code >= 8) {
        code -= 16;
    }
    return static_cast<float>(code) * scales[row];
}

__global__ void gemm_i4_f32_kernel(
    const uint8_t* codes, const float* scales, const float* source, float* destination, int rows, int inner, int tokens) {
    int token0 = blockIdx.y * 16;
    int row0 = blockIdx.x * 16;
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    float acc = 0.0f;
    __shared__ float tile_src[16][16];
    __shared__ float tile_weight[16][16];
    for (int k0 = 0; k0 < inner; k0 += 16) {
        int token = token0 + ty;
        int k = k0 + tx;
        tile_src[ty][tx] = (token < tokens && k < inner) ? source[static_cast<long long>(token) * inner + k] : 0.0f;
        int row = row0 + ty;
        tile_weight[ty][tx] = (row < rows && k < inner) ? code_at_f32(codes, scales, row, k, inner) : 0.0f;
        __syncthreads();
        for (int k = 0; k < 16; ++k) {
            acc += tile_src[ty][k] * tile_weight[tx][k];
        }
        __syncthreads();
    }
    int token = token0 + ty;
    int row = row0 + tx;
    if (token < tokens && row < rows) {
        destination[static_cast<long long>(token) * rows + row] = acc;
    }
}

extern "C" API int engine_linear_f32(
    const void* codes, const void* scales, const void* source, void* destination, int rows, int inner, int tokens) {
    dim3 block(16, 16);
    dim3 grid((rows + 15) / 16, (tokens + 15) / 16);
    gemm_i4_f32_kernel<<<grid, block, 0, g_stream>>>(
        static_cast<const uint8_t*>(codes), static_cast<const float*>(scales), static_cast<const float*>(source),
        static_cast<float*>(destination), rows, inner, tokens);
    return check(cudaGetLastError());
}

__device__ __forceinline__ float code_at_i8_f32(const int8_t* codes, const float* scales, int row, int col, int inner) {
    return static_cast<float>(codes[static_cast<long long>(row) * inner + col]) * scales[row];
}

__global__ void gemm_i8_f32_kernel(
    const int8_t* codes, const float* scales, const float* source, float* destination, int rows, int inner, int tokens) {
    int token0 = blockIdx.y * 16;
    int row0 = blockIdx.x * 16;
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    float acc = 0.0f;
    __shared__ float tile_src[16][16];
    __shared__ float tile_weight[16][16];
    for (int k0 = 0; k0 < inner; k0 += 16) {
        int token = token0 + ty;
        int k = k0 + tx;
        tile_src[ty][tx] = (token < tokens && k < inner) ? source[static_cast<long long>(token) * inner + k] : 0.0f;
        int row = row0 + ty;
        tile_weight[ty][tx] = (row < rows && k < inner) ? code_at_i8_f32(codes, scales, row, k, inner) : 0.0f;
        __syncthreads();
        for (int k = 0; k < 16; ++k) {
            acc += tile_src[ty][k] * tile_weight[tx][k];
        }
        __syncthreads();
    }
    int token = token0 + ty;
    int row = row0 + tx;
    if (token < tokens && row < rows) {
        destination[static_cast<long long>(token) * rows + row] = acc;
    }
}

extern "C" API int engine_linear_i8_f32(
    const void* codes, const void* scales, const void* source, void* destination, int rows, int inner, int tokens) {
    dim3 block(16, 16);
    dim3 grid((rows + 15) / 16, (tokens + 15) / 16);
    gemm_i8_f32_kernel<<<grid, block, 0, g_stream>>>(
        static_cast<const int8_t*>(codes), static_cast<const float*>(scales), static_cast<const float*>(source),
        static_cast<float*>(destination), rows, inner, tokens);
    return check(cudaGetLastError());
}

__global__ void rmsnorm_f32_kernel(const float* source, const float* weight, float* destination, int rows, int width, float eps) {
    int row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    const float* src = source + static_cast<long long>(row) * width;
    float* dst = destination + static_cast<long long>(row) * width;
    float square = 0.0f;
    for (int col = threadIdx.x; col < width; col += blockDim.x) {
        square += src[col] * src[col];
    }
    unsigned mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        square += __shfl_xor_sync(mask, square, offset);
    }
    __shared__ float warp[8];
    if (threadIdx.x < 8) {
        warp[threadIdx.x] = 0.0f;
    }
    __syncthreads();
    if ((threadIdx.x & 31) == 0) {
        warp[threadIdx.x >> 5] = square;
    }
    __syncthreads();
    __shared__ float inv;
    if (threadIdx.x == 0) {
        float sum = 0.0f;
        for (int i = 0; i < 8; ++i) {
            sum += warp[i];
        }
        inv = rsqrtf(sum / static_cast<float>(width) + eps);
    }
    __syncthreads();
    for (int col = threadIdx.x; col < width; col += blockDim.x) {
        float value = src[col] * inv;
        if (weight != nullptr) {
            value *= weight[col];
        }
        dst[col] = value;
    }
}

extern "C" API int engine_rmsnorm_f32(const void* source, const void* weight, void* destination, int rows, int width, float eps) {
    rmsnorm_f32_kernel<<<rows, 128, 0, g_stream>>>(
        static_cast<const float*>(source), static_cast<const float*>(weight), static_cast<float*>(destination), rows, width, eps);
    return check(cudaGetLastError());
}

__global__ void gelu_f32_kernel(const float* source, float* destination, int count) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) {
        return;
    }
    float value = source[index];
    float inner = 0.7978845608f * (value + 0.044715f * value * value * value);
    destination[index] = 0.5f * value * (1.0f + tanhf(inner));
}

extern "C" API int engine_gelu_f32(const void* source, void* destination, int count) {
    gelu_f32_kernel<<<(count + 255) / 256, 256, 0, g_stream>>>(
        static_cast<const float*>(source), static_cast<float*>(destination), count);
    return check(cudaGetLastError());
}

__global__ void mul_f32_kernel(const float* left, const float* right, float* destination, int count) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) {
        return;
    }
    destination[index] = left[index] * right[index];
}

extern "C" API int engine_mul_f32(const void* left, const void* right, void* destination, int count) {
    mul_f32_kernel<<<(count + 255) / 256, 256, 0, g_stream>>>(
        static_cast<const float*>(left), static_cast<const float*>(right), static_cast<float*>(destination), count);
    return check(cudaGetLastError());
}

__device__ float block_dot_f32(const float* left, const float* right, int dim) {
    float dot = 0.0f;
    for (int col = threadIdx.x; col < dim; col += blockDim.x) {
        dot += left[col] * right[col];
    }
    unsigned warp_mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        dot += __shfl_xor_sync(warp_mask, dot, offset);
    }
    __shared__ float warp[8];
    if (threadIdx.x < 8) {
        warp[threadIdx.x] = 0.0f;
    }
    __syncthreads();
    if ((threadIdx.x & 31) == 0) {
        warp[threadIdx.x >> 5] = dot;
    }
    __syncthreads();
    float sum = 0.0f;
    for (int i = 0; i < 8; ++i) {
        sum += warp[i];
    }
    return sum;
}

__global__ void attend_f32_kernel(
    const float* query, const float* key, const float* value, const float* bias, const unsigned char* mask,
    float* scores, float* destination, int queries, int keys, int dim, int heads, float scale) {
    int q = blockIdx.x;
    int head = blockIdx.y;
    if (q >= queries || head >= heads) {
        return;
    }
    const float* qrow = query + (static_cast<long long>(q) * heads + head) * dim;
    float* row = scores + (static_cast<long long>(q) * heads + head) * keys;
    float max_score = -1.0e30f;
    for (int k = 0; k < keys; ++k) {
        float score = -1.0e30f;
        if (mask == nullptr || mask[k] != 0) {
            const float* krow = key + (static_cast<long long>(k) * heads + head) * dim;
            score = block_dot_f32(qrow, krow, dim) * scale;
            if (bias != nullptr) {
                score += bias[(static_cast<long long>(head) * queries + q) * keys + k];
            }
        }
        if (threadIdx.x == 0) {
            row[k] = score;
        }
        max_score = fmaxf(max_score, score);
        __syncthreads();
    }
    __shared__ float shared_max;
    __shared__ float shared_sum;
    if (threadIdx.x == 0) {
        shared_max = max_score;
        shared_sum = 0.0f;
        for (int k = 0; k < keys; ++k) {
            if (row[k] > -1.0e29f) {
                shared_sum += expf(row[k] - shared_max);
            }
        }
    }
    __syncthreads();
    for (int col = threadIdx.x; col < dim; col += blockDim.x) {
        float mixed = 0.0f;
        for (int k = 0; k < keys; ++k) {
            if (row[k] <= -1.0e29f) {
                continue;
            }
            mixed += expf(row[k] - shared_max) / shared_sum *
                value[(static_cast<long long>(k) * heads + head) * dim + col];
        }
        destination[(static_cast<long long>(q) * heads + head) * dim + col] = mixed;
    }
}

extern "C" API int engine_attend_f32(
    const void* query, const void* key, const void* value, const void* bias, const void* mask, void* destination,
    int queries, int keys, int dim, int heads, float scale) {
    float* scores = static_cast<float*>(engine_alloc(static_cast<size_t>(queries) * heads * keys * sizeof(float)));
    if (scores == nullptr) {
        return 1;
    }
    dim3 grid(queries, heads);
    attend_f32_kernel<<<grid, 128, 0, g_stream>>>(
        static_cast<const float*>(query), static_cast<const float*>(key), static_cast<const float*>(value),
        static_cast<const float*>(bias), static_cast<const unsigned char*>(mask), scores,
        static_cast<float*>(destination), queries, keys, dim, heads, scale);
    int status = check(cudaGetLastError());
    if (status == 0) {
        status = engine_sync();
    }
    engine_free(scores);
    return status;
}
