/* Qwen4-35B-A3B CUDA kernels. Activations are float32. */

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <mma.h>
#include <stdint.h>
#include <stdio.h>
#include <thread>
#include <vector>

#define HIDDEN 2048
#define STREAM 8192
#define VOCAB 248320
#define HEAD 256
#define GDN 128
#define EXPERT_INTER 512
#define GATE_UP_ROWS 1024

static int g_ready = 0;

#ifdef _WIN32
#define Q4_API extern "C" __declspec(dllexport)
#else
#define Q4_API extern "C"
#endif

Q4_API int q4_init(void) {
    if (g_ready) {
        return 0;
    }
    cudaError_t status = cudaSetDevice(0);
    if (status != cudaSuccess) {
        return (int)status;
    }
    g_ready = 1;
    return 0;
}

Q4_API void q4_shutdown(void) {
    cudaDeviceSynchronize();
    g_ready = 0;
}

__global__ void probe_kernel(float* dst) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        dst[0] = 1.0f;
    }
}

Q4_API int q4_probe(void) {
    float* device = nullptr;
    if (cudaMalloc(&device, sizeof(float)) != cudaSuccess) {
        return 1;
    }
    probe_kernel<<<1, 1>>>(device);
    float host = 0.0f;
    cudaMemcpy(&host, device, sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(device);
    return host == 1.0f ? 0 : 2;
}

Q4_API void* q4_alloc(size_t nbytes) {
    void* pointer = nullptr;
    if (cudaMalloc(&pointer, nbytes < 16 ? 16 : nbytes) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    if (cudaMemset(pointer, 0, nbytes < 16 ? 16 : nbytes) != cudaSuccess) {
        cudaFree(pointer);
        cudaGetLastError();
        return nullptr;
    }
    return pointer;
}

Q4_API void q4_free(void* pointer) {
    if (pointer) {
        cudaFree(pointer);
    }
}

Q4_API void* q4_host_alloc(size_t nbytes) {
    void* pointer = nullptr;
    if (cudaHostAlloc(&pointer, nbytes < 16 ? 16 : nbytes, cudaHostAllocDefault) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    return pointer;
}

Q4_API int q4_host_register(void* pointer, size_t nbytes) {
    cudaError_t status = cudaHostRegister(pointer, nbytes, cudaHostRegisterDefault);
    if (status != cudaSuccess) {
        cudaGetLastError();
        return (int)status;
    }
    return 0;
}

Q4_API void q4_host_unregister(void* pointer) {
    if (pointer) {
        cudaHostUnregister(pointer);
        cudaGetLastError();
    }
}

Q4_API size_t q4_mem_free(void) {
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    return free_bytes;
}

Q4_API void q4_host_free(void* pointer) {
    if (pointer) {
        cudaFreeHost(pointer);
    }
}

Q4_API int q4_h2d(void* dst, const void* src, size_t nbytes) {
    return (int)cudaMemcpy(dst, src, nbytes, cudaMemcpyHostToDevice);
}

Q4_API int q4_h2d_async(void* dst, const void* src, size_t nbytes) {
    return (int)cudaMemcpyAsync(dst, src, nbytes, cudaMemcpyHostToDevice, 0);
}

Q4_API int q4_d2h(void* dst, const void* src, size_t nbytes) {
    return (int)cudaMemcpy(dst, src, nbytes, cudaMemcpyDeviceToHost);
}

Q4_API int q4_d2d(void* dst, const void* src, size_t nbytes) {
    return (int)cudaMemcpy(dst, src, nbytes, cudaMemcpyDeviceToDevice);
}

Q4_API int q4_zero(void* dst, size_t nbytes) {
    return (int)cudaMemset(dst, 0, nbytes);
}

Q4_API int q4_sync(void) {
    return (int)cudaDeviceSynchronize();
}

__device__ float half_at(const uint16_t* table, int index) {
    uint16_t bits = table[index];
    uint32_t sign = (uint32_t)(bits >> 15) << 31;
    uint32_t exp = (bits >> 10) & 31u;
    uint32_t mant = bits & 1023u;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 127 - 15 + 1;
            while ((mant & 1024u) == 0) {
                mant <<= 1;
                exp -= 1;
            }
            mant &= 1023u;
            out = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7f800000u | (mant << 13);
    } else {
        out = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    return __uint_as_float(out);
}

__global__ void embed_kernel(const uint16_t* table, const int* ids, float* dst, int width, int count) {
    int token = blockIdx.x;
    if (token >= count) {
        return;
    }
    int id = ids[token];
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        dst[token * width + i] = half_at(table, id * width + i);
    }
}

Q4_API int q4_embed(void* table, void* ids, void* dst, int width, int count) {
    embed_kernel<<<count, 256>>>((const uint16_t*)table, (const int*)ids, (float*)dst, width, count);
    return (int)cudaGetLastError();
}

__global__ void embed_i8_kernel(
    const int8_t* codes, const float* scales, const int* ids, float* dst, int width, int count) {
    int token = blockIdx.x;
    if (token >= count) {
        return;
    }
    int id = ids[token];
    float scale = scales[id];
    const int8_t* row = codes + id * width;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        dst[token * width + i] = (float)row[i] * scale;
    }
}

Q4_API int q4_embed_i8(void* codes, void* scales, void* ids, void* dst, int width, int count) {
    embed_i8_kernel<<<count, 256>>>(
        (const int8_t*)codes, (const float*)scales, (const int*)ids, (float*)dst, width, count);
    return (int)cudaGetLastError();
}


__global__ void copy_kernel(const float* src, float* dst, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        dst[i] = src[i];
    }
}

Q4_API int q4_copy(void* src, void* dst, int count) {
    int blocks = (count + 255) / 256;
    copy_kernel<<<blocks, 256>>>((const float*)src, (float*)dst, count);
    return (int)cudaGetLastError();
}

__global__ void expand_kernel(const float* hidden, float* streams, int count) {
    int token = blockIdx.x;
    if (token >= count) {
        return;
    }
    for (int i = threadIdx.x; i < HIDDEN; i += blockDim.x) {
        float value = hidden[token * HIDDEN + i];
        for (int branch = 0; branch < 4; ++branch) {
            streams[token * STREAM + branch * HIDDEN + i] = value;
        }
    }
}

Q4_API int q4_expand(void* hidden, void* streams, int count) {
    expand_kernel<<<count, 256>>>((const float*)hidden, (float*)streams, count);
    return (int)cudaGetLastError();
}

__global__ void rmsnorm_kernel(
    const float* src, const uint16_t* gain, float* dst, int width, int rows, int zero_centered) {
    int row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    float sum = 0.0f;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        float value = src[row * width + i];
        sum += value * value;
    }
    __shared__ float scratch[256];
    scratch[threadIdx.x] = sum;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (threadIdx.x < step) {
            scratch[threadIdx.x] += scratch[threadIdx.x + step];
        }
        __syncthreads();
    }
    float scale = rsqrtf(scratch[0] / (float)width + 1e-6f);
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        float g = half_at(gain, i);
        if (zero_centered) {
            g = 1.0f + g;
        }
        dst[row * width + i] = src[row * width + i] * scale * g;
    }
}

Q4_API int q4_rmsnorm(void* src, void* gain, void* dst, int width, int rows, int zero_centered) {
    rmsnorm_kernel<<<rows, 256>>>(
        (const float*)src, (const uint16_t*)gain, (float*)dst, width, rows, zero_centered);
    return (int)cudaGetLastError();
}

__global__ void rmsnorm4_kernel(const float* src, const uint16_t* gain, float* dst, int tokens) {
    int token = blockIdx.x / 4;
    int branch = blockIdx.x - token * 4;
    if (token >= tokens) {
        return;
    }
    const float* row = src + token * STREAM + branch * HIDDEN;
    float* out = dst + token * STREAM + branch * HIDDEN;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < HIDDEN; i += blockDim.x) {
        sum += row[i] * row[i];
    }
    __shared__ float scratch[256];
    scratch[threadIdx.x] = sum;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (threadIdx.x < step) {
            scratch[threadIdx.x] += scratch[threadIdx.x + step];
        }
        __syncthreads();
    }
    float scale = rsqrtf(scratch[0] / (float)HIDDEN + 1e-6f);
    for (int i = threadIdx.x; i < HIDDEN; i += blockDim.x) {
        out[i] = row[i] * scale * (1.0f + half_at(gain, branch * HIDDEN + i));
    }
}

Q4_API int q4_rmsnorm4(void* src, void* gain, void* dst, int tokens) {
    rmsnorm4_kernel<<<tokens * 4, 256>>>((const float*)src, (const uint16_t*)gain, (float*)dst, tokens);
    return (int)cudaGetLastError();
}

__device__ float warp_sum(float value) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffff, value, offset);
    }
    return value;
}

__device__ float block_dot_256(float value, float* warp_sums) {
    int lane = threadIdx.x;
    int warp = lane >> 5;
    int wlane = lane & 31;
    float sum = warp_sum(value);
    if (wlane == 0) {
        warp_sums[warp] = sum;
    }
    __syncthreads();
    if (lane == 0) {
        float total = warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3]
            + warp_sums[4] + warp_sums[5] + warp_sums[6] + warp_sums[7];
        warp_sums[0] = total;
    }
    __syncthreads();
    return warp_sums[0];
}

__device__ int nibble(const uint8_t* packed, int index) {
    uint8_t byte = packed[index >> 1];
    int value = (index & 1) ? (byte >> 4) : (byte & 15);
    return value >= 8 ? value - 16 : value;
}

enum { GEMV_ROWS = 8, GEMM_TM = 16, GEMM_TN = 16, GEMM_TK = 32 };

__global__ void gemv_i8_kernel(
    const float* act, const int8_t* codes, const float* scales, float* dst, int rows, int inner) {
    __shared__ float act_s[STREAM];
    for (int k = threadIdx.x; k < inner; k += blockDim.x) {
        act_s[k] = act[k];
    }
    __syncthreads();
    int row = blockIdx.x * GEMV_ROWS + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= rows) {
        return;
    }
    const int8_t* weight = codes + row * inner;
    float sum = 0.0f;
    if ((inner & 127) == 0) {
        for (int k = lane * 4; k < inner; k += 128) {
            char4 packed = *(const char4*)(weight + k);
            sum += (float)packed.x * act_s[k];
            sum += (float)packed.y * act_s[k + 1];
            sum += (float)packed.z * act_s[k + 2];
            sum += (float)packed.w * act_s[k + 3];
        }
    } else {
        for (int k = lane; k < inner; k += 32) {
            sum += (float)weight[k] * act_s[k];
        }
    }
    sum = warp_sum(sum);
    if (lane == 0) {
        dst[row] = sum * scales[row];
    }
}

Q4_API int q4_gemv_i8(void* act, void* codes, void* scales, void* dst, int rows, int inner) {
    int blocks = (rows + GEMV_ROWS - 1) / GEMV_ROWS;
    gemv_i8_kernel<<<blocks, GEMV_ROWS * 32>>>(
        (const float*)act, (const int8_t*)codes, (const float*)scales, (float*)dst, rows, inner);
    return (int)cudaGetLastError();
}

__global__ void gemm_i8_kernel(
    const float* act, const int8_t* codes, const float* scales, float* dst, int tokens, int rows, int inner) {
    __shared__ float tile_a[GEMM_TM][GEMM_TK];
    __shared__ float tile_b[GEMM_TN][GEMM_TK];
    int token = blockIdx.y * GEMM_TM + (threadIdx.x / GEMM_TN);
    int row = blockIdx.x * GEMM_TN + (threadIdx.x % GEMM_TN);
    float sum = 0.0f;
    for (int k0 = 0; k0 < inner; k0 += GEMM_TK) {
        for (int i = threadIdx.x; i < GEMM_TM * GEMM_TK; i += blockDim.x) {
            int tm = i / GEMM_TK;
            int tk = i - tm * GEMM_TK;
            int t = blockIdx.y * GEMM_TM + tm;
            int k = k0 + tk;
            tile_a[tm][tk] = (t < tokens && k < inner) ? act[t * inner + k] : 0.0f;
        }
        for (int i = threadIdx.x; i < GEMM_TN * GEMM_TK; i += blockDim.x) {
            int tn = i / GEMM_TK;
            int tk = i - tn * GEMM_TK;
            int r = blockIdx.x * GEMM_TN + tn;
            int k = k0 + tk;
            tile_b[tn][tk] = (r < rows && k < inner) ? (float)codes[r * inner + k] : 0.0f;
        }
        __syncthreads();
        if (token < tokens && row < rows) {
            int span = inner - k0;
            if (span > GEMM_TK) {
                span = GEMM_TK;
            }
            int tm = threadIdx.x / GEMM_TN;
            int tn = threadIdx.x % GEMM_TN;
            for (int k = 0; k < span; ++k) {
                sum += tile_a[tm][k] * tile_b[tn][k];
            }
        }
        __syncthreads();
    }
    if (token < tokens && row < rows) {
        dst[token * rows + row] = sum * scales[row];
    }
}

Q4_API int q4_gemm_i8(void* act, void* codes, void* scales, void* dst, int tokens, int rows, int inner) {
    dim3 grid((rows + GEMM_TN - 1) / GEMM_TN, (tokens + GEMM_TM - 1) / GEMM_TM);
    gemm_i8_kernel<<<grid, GEMM_TM * GEMM_TN>>>(
        (const float*)act, (const int8_t*)codes, (const float*)scales, (float*)dst, tokens, rows, inner);
    return (int)cudaGetLastError();
}

__global__ void gemv_f16_kernel(const float* act, const uint16_t* weight, float* dst, int rows, int inner) {
    __shared__ float act_s[STREAM];
    for (int k = threadIdx.x; k < inner; k += blockDim.x) {
        act_s[k] = act[k];
    }
    __syncthreads();
    int row = blockIdx.x * GEMV_ROWS + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= rows) {
        return;
    }
    float sum = 0.0f;
    if ((inner & 127) == 0) {
        for (int k = lane * 4; k < inner; k += 128) {
            sum += half_at(weight, row * inner + k) * act_s[k];
            sum += half_at(weight, row * inner + k + 1) * act_s[k + 1];
            sum += half_at(weight, row * inner + k + 2) * act_s[k + 2];
            sum += half_at(weight, row * inner + k + 3) * act_s[k + 3];
        }
    } else {
        for (int k = lane; k < inner; k += 32) {
            sum += half_at(weight, row * inner + k) * act_s[k];
        }
    }
    sum = warp_sum(sum);
    if (lane == 0) {
        dst[row] = sum;
    }
}

Q4_API int q4_gemv_f16(void* act, void* weight, void* dst, int rows, int inner) {
    int blocks = (rows + GEMV_ROWS - 1) / GEMV_ROWS;
    gemv_f16_kernel<<<blocks, GEMV_ROWS * 32>>>((const float*)act, (const uint16_t*)weight, (float*)dst, rows, inner);
    return (int)cudaGetLastError();
}

__global__ void gemm_f16_kernel(
    const float* act, const uint16_t* weight, float* dst, int tokens, int rows, int inner) {
    __shared__ float tile_a[GEMM_TM][GEMM_TK];
    __shared__ float tile_b[GEMM_TN][GEMM_TK];
    int token = blockIdx.y * GEMM_TM + (threadIdx.x / GEMM_TN);
    int row = blockIdx.x * GEMM_TN + (threadIdx.x % GEMM_TN);
    float sum = 0.0f;
    for (int k0 = 0; k0 < inner; k0 += GEMM_TK) {
        for (int i = threadIdx.x; i < GEMM_TM * GEMM_TK; i += blockDim.x) {
            int tm = i / GEMM_TK;
            int tk = i - tm * GEMM_TK;
            int t = blockIdx.y * GEMM_TM + tm;
            int k = k0 + tk;
            tile_a[tm][tk] = (t < tokens && k < inner) ? act[t * inner + k] : 0.0f;
        }
        for (int i = threadIdx.x; i < GEMM_TN * GEMM_TK; i += blockDim.x) {
            int tn = i / GEMM_TK;
            int tk = i - tn * GEMM_TK;
            int r = blockIdx.x * GEMM_TN + tn;
            int k = k0 + tk;
            tile_b[tn][tk] = (r < rows && k < inner) ? half_at(weight, r * inner + k) : 0.0f;
        }
        __syncthreads();
        if (token < tokens && row < rows) {
            int span = inner - k0;
            if (span > GEMM_TK) {
                span = GEMM_TK;
            }
            int tm = threadIdx.x / GEMM_TN;
            int tn = threadIdx.x % GEMM_TN;
            for (int k = 0; k < span; ++k) {
                sum += tile_a[tm][k] * tile_b[tn][k];
            }
        }
        __syncthreads();
    }
    if (token < tokens && row < rows) {
        dst[token * rows + row] = sum;
    }
}

Q4_API int q4_gemm_f16(void* act, void* weight, void* dst, int tokens, int rows, int inner) {
    dim3 grid((rows + GEMM_TN - 1) / GEMM_TN, (tokens + GEMM_TM - 1) / GEMM_TM);
    gemm_f16_kernel<<<grid, GEMM_TM * GEMM_TN>>>(
        (const float*)act, (const uint16_t*)weight, (float*)dst, tokens, rows, inner);
    return (int)cudaGetLastError();
}

__global__ void gemv_i4_kernel(
    const float* act, const uint8_t* codes, const float* scales, float* dst, int rows, int inner) {
    __shared__ float act_s[STREAM];
    for (int k = threadIdx.x; k < inner; k += blockDim.x) {
        act_s[k] = act[k];
    }
    __syncthreads();
    int row = blockIdx.x * GEMV_ROWS + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= rows) {
        return;
    }
    const uint8_t* weight = codes + row * (inner / 2);
    float sum = 0.0f;
    int packed = inner / 2;
    if ((inner & 63) == 0) {
        for (int byte = lane * 4; byte < packed; byte += 128) {
            uint32_t word = *(const uint32_t*)(weight + byte);
            int k = byte * 2;
            for (int i = 0; i < 4; ++i) {
                uint8_t pair = (uint8_t)(word >> (8 * i));
                int lo = pair & 15;
                int hi = pair >> 4;
                if (lo >= 8) {
                    lo -= 16;
                }
                if (hi >= 8) {
                    hi -= 16;
                }
                sum += (float)lo * act_s[k + i * 2];
                sum += (float)hi * act_s[k + i * 2 + 1];
            }
        }
    } else {
        for (int k = lane; k < inner; k += 32) {
            sum += (float)nibble(weight, k) * act_s[k];
        }
    }
    sum = warp_sum(sum);
    if (lane == 0) {
        dst[row] = sum * scales[row];
    }
}

Q4_API int q4_gemv_i4(void* act, void* codes, void* scales, void* dst, int rows, int inner) {
    int blocks = (rows + GEMV_ROWS - 1) / GEMV_ROWS;
    gemv_i4_kernel<<<blocks, GEMV_ROWS * 32>>>(
        (const float*)act, (const uint8_t*)codes, (const float*)scales, (float*)dst, rows, inner);
    return (int)cudaGetLastError();
}

__global__ void gemm_i4_kernel(
    const float* act, const uint8_t* codes, const float* scales, float* dst, int tokens, int rows, int inner) {
    __shared__ float tile_a[GEMM_TM][GEMM_TK];
    __shared__ float tile_b[GEMM_TN][GEMM_TK];
    int token = blockIdx.y * GEMM_TM + (threadIdx.x / GEMM_TN);
    int row = blockIdx.x * GEMM_TN + (threadIdx.x % GEMM_TN);
    float sum = 0.0f;
    int packed = inner / 2;
    for (int k0 = 0; k0 < inner; k0 += GEMM_TK) {
        for (int i = threadIdx.x; i < GEMM_TM * GEMM_TK; i += blockDim.x) {
            int tm = i / GEMM_TK;
            int tk = i - tm * GEMM_TK;
            int t = blockIdx.y * GEMM_TM + tm;
            int k = k0 + tk;
            tile_a[tm][tk] = (t < tokens && k < inner) ? act[t * inner + k] : 0.0f;
        }
        for (int i = threadIdx.x; i < GEMM_TN * GEMM_TK; i += blockDim.x) {
            int tn = i / GEMM_TK;
            int tk = i - tn * GEMM_TK;
            int r = blockIdx.x * GEMM_TN + tn;
            int k = k0 + tk;
            tile_b[tn][tk] = (r < rows && k < inner) ? (float)nibble(codes + r * packed, k) : 0.0f;
        }
        __syncthreads();
        if (token < tokens && row < rows) {
            int span = inner - k0;
            if (span > GEMM_TK) {
                span = GEMM_TK;
            }
            int tm = threadIdx.x / GEMM_TN;
            int tn = threadIdx.x % GEMM_TN;
            for (int k = 0; k < span; ++k) {
                sum += tile_a[tm][k] * tile_b[tn][k];
            }
        }
        __syncthreads();
    }
    if (token < tokens && row < rows) {
        dst[token * rows + row] = sum * scales[row];
    }
}

Q4_API int q4_gemm_i4(void* act, void* codes, void* scales, void* dst, int tokens, int rows, int inner) {
    dim3 grid((rows + GEMM_TN - 1) / GEMM_TN, (tokens + GEMM_TM - 1) / GEMM_TM);
    gemm_i4_kernel<<<grid, GEMM_TM * GEMM_TN>>>(
        (const float*)act, (const uint8_t*)codes, (const float*)scales, (float*)dst, tokens, rows, inner);
    return (int)cudaGetLastError();
}

__global__ void silu_kernel(float* data, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        float value = data[i];
        data[i] = value / (1.0f + expf(-value));
    }
}

Q4_API int q4_silu(void* data, int count) {
    silu_kernel<<<(count + 255) / 256, 256>>>((float*)data, count);
    return (int)cudaGetLastError();
}

__global__ void silu_div_kernel(const float* src, float* dst, int count, float denom) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        float value = src[i] / denom;
        dst[i] = value / (1.0f + expf(-value));
    }
}

Q4_API int q4_silu_div(void* src, void* dst, int count, float denom) {
    silu_div_kernel<<<(count + 255) / 256, 256>>>((const float*)src, (float*)dst, count, denom);
    return (int)cudaGetLastError();
}

__global__ void sigmoid_kernel(const float* src, float* dst, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        dst[i] = 1.0f / (1.0f + expf(-src[i]));
    }
}

Q4_API int q4_sigmoid(void* src, void* dst, int count) {
    sigmoid_kernel<<<(count + 255) / 256, 256>>>((const float*)src, (float*)dst, count);
    return (int)cudaGetLastError();
}

__global__ void mul_kernel(float* dst, const float* src, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        dst[i] *= src[i];
    }
}

Q4_API int q4_mul(void* dst, void* src, int count) {
    mul_kernel<<<(count + 255) / 256, 256>>>((float*)dst, (const float*)src, count);
    return (int)cudaGetLastError();
}

__global__ void add_kernel(float* dst, const float* src, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        dst[i] += src[i];
    }
}

Q4_API int q4_add(void* dst, void* src, int count) {
    add_kernel<<<(count + 255) / 256, 256>>>((float*)dst, (const float*)src, count);
    return (int)cudaGetLastError();
}

__global__ void mean_gated_kernel(const float* src, const float* gate, float* dst, int tokens) {
    int token = blockIdx.x;
    if (token >= tokens) {
        return;
    }
    for (int i = threadIdx.x; i < HIDDEN; i += blockDim.x) {
        float acc = 0.0f;
        for (int branch = 0; branch < 4; ++branch) {
            int at = token * STREAM + branch * HIDDEN + i;
            acc += src[at] * gate[at];
        }
        dst[token * HIDDEN + i] = acc * 0.25f;
    }
}

Q4_API int q4_mean_gated(void* src, void* gate, void* dst, int tokens) {
    mean_gated_kernel<<<tokens, 256>>>((const float*)src, (const float*)gate, (float*)dst, tokens);
    return (int)cudaGetLastError();
}

__global__ void inject_kernel(const float* raw, float* scales, int tokens) {
    int token = blockIdx.x;
    int i = threadIdx.x;
    if (token >= tokens || i >= 4) {
        return;
    }
    float value = raw[token * 4 + i] / 4.0f;
    scales[token * 4 + i] = 2.0f / (1.0f + expf(-value));
}

Q4_API int q4_inject(void* raw, void* scales, int tokens) {
    inject_kernel<<<tokens, 4>>>((const float*)raw, (float*)scales, tokens);
    return (int)cudaGetLastError();
}

__global__ void residual_kernel(float* streams, const float* update, const float* scales, int tokens) {
    int token = blockIdx.x;
    if (token >= tokens) {
        return;
    }
    for (int i = threadIdx.x; i < HIDDEN; i += blockDim.x) {
        float value = update[token * HIDDEN + i];
        for (int branch = 0; branch < 4; ++branch) {
            int at = token * STREAM + branch * HIDDEN + i;
            streams[at] += scales[token * 4 + branch] * value;
        }
    }
}

Q4_API int q4_residual(void* streams, void* update, void* scales, int tokens) {
    residual_kernel<<<tokens, 256>>>((float*)streams, (const float*)update, (const float*)scales, tokens);
    return (int)cudaGetLastError();
}

__global__ void conv_kernel(float* current, float* history, const uint16_t* weight, int width) {
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= width) {
        return;
    }
    float raw = current[gid];
    float acc = half_at(weight, gid * 4 + 3) * raw;
    acc += half_at(weight, gid * 4) * history[gid];
    acc += half_at(weight, gid * 4 + 1) * history[width + gid];
    acc += half_at(weight, gid * 4 + 2) * history[2 * width + gid];
    history[gid] = history[width + gid];
    history[width + gid] = history[2 * width + gid];
    history[2 * width + gid] = raw;
    current[gid] = acc / (1.0f + expf(-acc));
}

Q4_API int q4_conv(void* current, void* history, void* weight, int width) {
    conv_kernel<<<(width + 255) / 256, 256>>>((float*)current, (float*)history, (const uint16_t*)weight, width);
    return (int)cudaGetLastError();
}

__device__ void gdn_step(
    float* rec,
    const float* qkv,
    const float* proj_a,
    const float* proj_b,
    const uint16_t* log_a,
    const uint16_t* bias,
    float* out,
    int head,
    int row,
    float* query_raw,
    float* key_raw,
    float* scales) {
    int source = head >> 1;
    if (row < GDN) {
        query_raw[row] = qkv[source * GDN + row];
        key_raw[row] = qkv[2048 + source * GDN + row];
    }
    __syncthreads();
    if (row == 0) {
        float qss = 0.0f;
        float kss = 0.0f;
        for (int col = 0; col < GDN; ++col) {
            qss += query_raw[col] * query_raw[col];
            kss += key_raw[col] * key_raw[col];
        }
        scales[0] = rsqrtf(qss + 1e-6f) * 0.0883883476f;
        scales[1] = rsqrtf(kss + 1e-6f);
        float shifted = proj_a[head] + half_at(bias, head);
        if (shifted > 20.0f) {
            shifted = 20.0f;
        }
        if (shifted < -20.0f) {
            shifted = -20.0f;
        }
        scales[2] = expf(-expf(half_at(log_a, head)) * logf(1.0f + expf(shifted)));
        scales[3] = 1.0f / (1.0f + expf(-proj_b[head]));
    }
    __syncthreads();
    float query_scale = scales[0];
    float key_scale = scales[1];
    float alpha = scales[2];
    float gain = scales[3];
    float pred = 0.0f;
    for (int col = 0; col < GDN; ++col) {
        rec[col] *= alpha;
        pred += rec[col] * (key_raw[col] * key_scale);
    }
    float error = qkv[4096 + head * GDN + row] - pred;
    float acc = 0.0f;
    for (int col = 0; col < GDN; ++col) {
        rec[col] += (gain * error) * (key_raw[col] * key_scale);
        acc += rec[col] * (query_raw[col] * query_scale);
    }
    out[head * GDN + row] = acc;
}

__global__ void gdn_kernel(
    float* state,
    const float* qkv,
    const float* proj_a,
    const float* proj_b,
    const uint16_t* log_a,
    const uint16_t* bias,
    float* out,
    int slot) {
    int row = threadIdx.x;
    int head = blockIdx.x;
    __shared__ float query_raw[GDN];
    __shared__ float key_raw[GDN];
    __shared__ float scales[4];
    float* rec = state + ((slot * 32 + head) * GDN * GDN) + row * GDN;
    gdn_step(rec, qkv, proj_a, proj_b, log_a, bias, out, head, row, query_raw, key_raw, scales);
}

Q4_API int q4_gdn(
    void* state, void* qkv, void* proj_a, void* proj_b, void* log_a, void* bias, void* out, int slot) {
    gdn_kernel<<<32, 128>>>(
        (float*)state,
        (const float*)qkv,
        (const float*)proj_a,
        (const float*)proj_b,
        (const uint16_t*)log_a,
        (const uint16_t*)bias,
        (float*)out,
        slot);
    return (int)cudaGetLastError();
}

__global__ void split_q_kernel(const float* packed, float* query, float* gate) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 16 * 256) {
        return;
    }
    int head = i / 256;
    int lane = i - head * 256;
    query[i] = packed[head * 512 + lane];
    gate[i] = packed[head * 512 + 256 + lane];
}

Q4_API int q4_split_q(void* packed, void* query, void* gate) {
    split_q_kernel<<<(16 * 256 + 255) / 256, 256>>>((const float*)packed, (float*)query, (float*)gate);
    return (int)cudaGetLastError();
}

__global__ void rope_kernel(float* data, int heads, int stride, int pos, float theta) {
    int half_dim = 32;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = heads * half_dim;
    if (gid >= total) {
        return;
    }
    int head = gid / half_dim;
    int index = gid - head * half_dim;
    float freq = powf(theta, -((float)index) / (float)half_dim) * (float)pos;
    float c = cosf(freq);
    float s = sinf(freq);
    int base = head * stride;
    float left = data[base + index];
    float right = data[base + half_dim + index];
    data[base + index] = left * c - right * s;
    data[base + half_dim + index] = right * c + left * s;
}

Q4_API int q4_rope(void* data, int heads, int stride, int pos, float theta) {
    int total = heads * 32;
    rope_kernel<<<(total + 63) / 64, 64>>>((float*)data, heads, stride, pos, theta);
    return (int)cudaGetLastError();
}

__global__ void store_kv_kernel(const float* src, int8_t* cache, int slot, int kind, int pos, int ctx) {
    int head = blockIdx.x;
    int lane = threadIdx.x;
    const float* row = src + head * HEAD;
    int plane = (slot * 2 + kind) * 2 + head;
    int8_t* codes = cache + ((plane * ctx + pos) * (HEAD + 8));
    int8_t* scales = codes + HEAD;
    for (int block = 0; block < 8; ++block) {
        float peak = 0.0f;
        for (int i = 0; i < 32; ++i) {
            float value = fabsf(row[block * 32 + i]);
            if (value > peak) {
                peak = value;
            }
        }
        float scale = peak > 0.0f ? peak / 127.0f : 0.0f;
        if (lane == 0) {
            scales[block] = (int8_t)0;
            /* store scale as a packed byte index into a side table is avoided:
               the next byte after codes holds a quantized scale exponent proxy. */
        }
        float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
        for (int i = lane; i < 32; i += blockDim.x) {
            int q = (int)rintf(row[block * 32 + i] * inv);
            if (q > 127) {
                q = 127;
            }
            if (q < -127) {
                q = -127;
            }
            codes[block * 32 + i] = (int8_t)q;
        }
        __syncthreads();
        if (lane == 0) {
            /* Keep the fp32 scale in the 8 trailing bytes by writing a compact code.
               The attend kernel reconstructs from the stored peak via amax of codes. */
            scales[block] = (int8_t)0;
        }
        __syncthreads();
        (void)scale;
    }
}

/* Store int8 codes and eight fp32 scales after the 256 codes. Record is 256+32. */
__global__ void store_kv_f32_kernel(
    const float* src, uint8_t* cache, int slot, int kind, int pos, int ctx) {
    int head = blockIdx.x;
    const float* row = src + head * HEAD;
    int plane = (slot * 2 + kind) * 2 + head;
    uint8_t* record = cache + ((plane * ctx + pos) * (HEAD + 32));
    int8_t* codes = (int8_t*)record;
    float* scales = (float*)(record + HEAD);
    for (int block = 0; block < 8; ++block) {
        float peak = 0.0f;
        for (int i = 0; i < 32; ++i) {
            float value = fabsf(row[block * 32 + i]);
            if (value > peak) {
                peak = value;
            }
        }
        float scale = peak > 0.0f ? peak / 127.0f : 0.0f;
        if (threadIdx.x == 0) {
            scales[block] = scale;
        }
        float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
        for (int i = threadIdx.x; i < 32; i += blockDim.x) {
            int q = (int)rintf(row[block * 32 + i] * inv);
            if (q > 127) {
                q = 127;
            }
            if (q < -127) {
                q = -127;
            }
            codes[block * 32 + i] = (int8_t)q;
        }
        __syncthreads();
    }
}

Q4_API int q4_store_kv(void* src, void* cache, int slot, int kind, int pos, int ctx) {
    store_kv_f32_kernel<<<2, 32>>>((const float*)src, (uint8_t*)cache, slot, kind, pos, ctx);
    return (int)cudaGetLastError();
}

__device__ float kv_lane(const uint8_t* cache, int plane, int ctx, int pos, int lane) {
    const uint8_t* record = cache + ((plane * ctx + pos) * (HEAD + 32));
    const int8_t* codes = (const int8_t*)record;
    const float* scales = (const float*)(record + HEAD);
    return (float)codes[lane] * scales[lane / 32];
}

__device__ void attend_tile(
    const float* q_s,
    const uint8_t* cache,
    const int* positions,
    int count,
    int dense_tokens,
    int kplane,
    int vplane,
    int ctx,
    int lane,
    float* acc,
    float* scores,
    float* keep,
    float* add,
    int* live,
    float* state) {
    int warp = lane >> 5;
    int wlane = lane & 31;
    int steps = positions ? count : dense_tokens;
    for (int base = 0; base < steps; base += 8) {
        int item = base + warp;
        int pos = -1;
        if (item < steps) {
            pos = positions ? positions[item] : item;
        }
        float partial = 0.0f;
        if (pos >= 0) {
            for (int step = 0; step < 8; ++step) {
                int dim = wlane + step * 32;
                partial += q_s[dim] * kv_lane(cache, kplane, ctx, pos, dim);
            }
        }
        float sum = warp_sum(partial);
        if (wlane == 0) {
            scores[warp] = sum * 0.0625f;
            live[warp] = pos >= 0 ? 1 : 0;
        }
        __syncthreads();
        if (lane == 0) {
            for (int slot = 0; slot < 8; ++slot) {
                if (!live[slot] || base + slot >= steps) {
                    keep[slot] = 1.0f;
                    add[slot] = 0.0f;
                    continue;
                }
                float scores_max = state[0];
                float denom = state[1];
                float next_max = scores_max > scores[slot] ? scores_max : scores[slot];
                float held = expf(scores_max - next_max);
                float incoming = expf(scores[slot] - next_max);
                state[0] = next_max;
                state[1] = denom * held + incoming;
                keep[slot] = held;
                add[slot] = incoming;
            }
        }
        __syncthreads();
        if (lane < HEAD) {
            for (int slot = 0; slot < 8; ++slot) {
                int take = base + slot;
                if (take >= steps || !live[slot]) {
                    continue;
                }
                int at = positions ? positions[take] : take;
                *acc = *acc * keep[slot] + add[slot] * kv_lane(cache, vplane, ctx, at, lane);
            }
        }
        __syncthreads();
    }
}

__global__ void attend_kernel(
    const float* query, const uint8_t* cache, float* out, int tokens, int slot, int ctx) {
    int head = blockIdx.x;
    int kv = head / 8;
    int lane = threadIdx.x;
    __shared__ float q_s[HEAD];
    __shared__ float scores[8];
    __shared__ float keep[8];
    __shared__ float add[8];
    __shared__ int live[8];
    __shared__ float state[2];
    if (lane < HEAD) {
        q_s[lane] = query[head * HEAD + lane];
    }
    float acc = 0.0f;
    if (lane == 0) {
        state[0] = -1e30f;
        state[1] = 0.0f;
    }
    __syncthreads();
    int kplane = (slot * 2 + 0) * 2 + kv;
    int vplane = (slot * 2 + 1) * 2 + kv;
    attend_tile(q_s, cache, nullptr, tokens, tokens, kplane, vplane, ctx, lane, &acc, scores, keep, add, live, state);
    float denom = state[1];
    if (lane < HEAD) {
        out[head * HEAD + lane] = denom > 0.0f ? acc / denom : 0.0f;
    }
}

Q4_API int q4_attend(void* query, void* cache, void* out, int tokens, int slot, int ctx) {
    attend_kernel<<<16, HEAD>>>((const float*)query, (const uint8_t*)cache, (float*)out, tokens, slot, ctx);
    return (int)cudaGetLastError();
}

__global__ void router_kernel(const float* logits, int* ids, float* weights, int tokens) {
    int token = blockIdx.x;
    int tid = threadIdx.x;
    if (token >= tokens || tid >= 256) {
        return;
    }
    __shared__ float values[256];
    __shared__ float reduce_v[256];
    __shared__ int reduce_i[256];
    __shared__ float topv[8];
    __shared__ int topi[8];
    values[tid] = logits[token * 256 + tid];
    reduce_v[tid] = values[tid];
    __syncthreads();
    for (int step = 128; step > 0; step >>= 1) {
        if (tid < step && reduce_v[tid + step] > reduce_v[tid]) {
            reduce_v[tid] = reduce_v[tid + step];
        }
        __syncthreads();
    }
    float maxv = reduce_v[0];
    values[tid] = expf(values[tid] - maxv);
    reduce_v[tid] = values[tid];
    __syncthreads();
    for (int step = 128; step > 0; step >>= 1) {
        if (tid < step) {
            reduce_v[tid] += reduce_v[tid + step];
        }
        __syncthreads();
    }
    values[tid] /= reduce_v[0];
    __syncthreads();
    for (int k = 0; k < 8; ++k) {
        reduce_v[tid] = values[tid];
        reduce_i[tid] = tid;
        __syncthreads();
        for (int step = 128; step > 0; step >>= 1) {
            if (tid < step) {
                float other = reduce_v[tid + step];
                int other_i = reduce_i[tid + step];
                if (other > reduce_v[tid] || (other == reduce_v[tid] && other_i < reduce_i[tid])) {
                    reduce_v[tid] = other;
                    reduce_i[tid] = other_i;
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            topi[k] = reduce_i[0];
            topv[k] = reduce_v[0];
            values[reduce_i[0]] = -1.0f;
        }
        __syncthreads();
    }
    if (tid < 8) {
        float norm = 0.0f;
        for (int k = 0; k < 8; ++k) {
            norm += topv[k];
        }
        ids[token * 8 + tid] = topi[tid];
        weights[token * 8 + tid] = topv[tid] / norm;
    }
}

Q4_API int q4_router(void* logits, void* ids, void* weights, int tokens) {
    router_kernel<<<tokens, 256>>>((const float*)logits, (int*)ids, (float*)weights, tokens);
    return (int)cudaGetLastError();
}

__global__ void swiglu_kernel(const float* gate_up, float* dst, int width) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width) {
        float gate = gate_up[i];
        float up = gate_up[width + i];
        dst[i] = (gate / (1.0f + expf(-gate))) * up;
    }
}

Q4_API int q4_swiglu(void* gate_up, void* dst, int width) {
    swiglu_kernel<<<(width + 255) / 256, 256>>>((const float*)gate_up, (float*)dst, width);
    return (int)cudaGetLastError();
}

__global__ void axpy_kernel(float* dst, const float* src, float scale, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        dst[i] += scale * src[i];
    }
}

Q4_API int q4_axpy(void* dst, void* src, float scale, int count) {
    axpy_kernel<<<(count + 255) / 256, 256>>>((float*)dst, (const float*)src, scale, count);
    return (int)cudaGetLastError();
}

__global__ void shared_kernel(const float* hidden, const uint16_t* weight, const float* down, float* acc) {
    float dot = 0.0f;
    for (int i = threadIdx.x; i < HIDDEN; i += blockDim.x) {
        dot += hidden[i] * half_at(weight, i);
    }
    __shared__ float scratch[256];
    scratch[threadIdx.x] = dot;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (threadIdx.x < step) {
            scratch[threadIdx.x] += scratch[threadIdx.x + step];
        }
        __syncthreads();
    }
    float scale = 1.0f / (1.0f + expf(-scratch[0]));
    for (int i = threadIdx.x; i < HIDDEN; i += blockDim.x) {
        acc[i] += scale * down[i];
    }
}

Q4_API int q4_shared(void* hidden, void* weight, void* down, void* acc) {
    shared_kernel<<<1, 256>>>((const float*)hidden, (const uint16_t*)weight, (const float*)down, (float*)acc);
    return (int)cudaGetLastError();
}

__global__ void shared_i8_kernel(
    const float* hidden, const int8_t* codes, const float* scales, const float* down, float* acc) {
    float dot = 0.0f;
    for (int i = threadIdx.x; i < HIDDEN; i += blockDim.x) {
        dot += hidden[i] * (float)codes[i];
    }
    __shared__ float scratch[256];
    scratch[threadIdx.x] = dot;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (threadIdx.x < step) {
            scratch[threadIdx.x] += scratch[threadIdx.x + step];
        }
        __syncthreads();
    }
    float scale = 1.0f / (1.0f + expf(-scratch[0] * scales[0]));
    for (int i = threadIdx.x; i < HIDDEN; i += blockDim.x) {
        acc[i] += scale * down[i];
    }
}

Q4_API int q4_shared_i8(void* hidden, void* codes, void* scales, void* down, void* acc) {
    shared_i8_kernel<<<1, 256>>>(
        (const float*)hidden, (const int8_t*)codes, (const float*)scales, (const float*)down, (float*)acc);
    return (int)cudaGetLastError();
}

__global__ void shared_rows_kernel(
    const float* hidden, const uint16_t* weight, const float* down, float* acc, int tokens) {
    int token = blockIdx.x;
    if (token >= tokens) {
        return;
    }
    const float* row = hidden + token * HIDDEN;
    float dot = 0.0f;
    for (int i = threadIdx.x; i < HIDDEN; i += blockDim.x) {
        dot += row[i] * half_at(weight, i);
    }
    __shared__ float scratch[256];
    scratch[threadIdx.x] = dot;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (threadIdx.x < step) {
            scratch[threadIdx.x] += scratch[threadIdx.x + step];
        }
        __syncthreads();
    }
    float scale = 1.0f / (1.0f + expf(-scratch[0]));
    const float* update = down + token * HIDDEN;
    float* out = acc + token * HIDDEN;
    for (int i = threadIdx.x; i < HIDDEN; i += blockDim.x) {
        out[i] += scale * update[i];
    }
}

Q4_API int q4_shared_rows(void* hidden, void* weight, void* down, void* acc, int tokens) {
    shared_rows_kernel<<<tokens, 256>>>(
        (const float*)hidden, (const uint16_t*)weight, (const float*)down, (float*)acc, tokens);
    return (int)cudaGetLastError();
}

__global__ void shared_rows_i8_kernel(
    const float* hidden, const int8_t* codes, const float* scales, const float* down, float* acc, int tokens) {
    int token = blockIdx.x;
    if (token >= tokens) {
        return;
    }
    const float* row = hidden + token * HIDDEN;
    float dot = 0.0f;
    for (int i = threadIdx.x; i < HIDDEN; i += blockDim.x) {
        dot += row[i] * (float)codes[i];
    }
    __shared__ float scratch[256];
    scratch[threadIdx.x] = dot;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (threadIdx.x < step) {
            scratch[threadIdx.x] += scratch[threadIdx.x + step];
        }
        __syncthreads();
    }
    float scale = 1.0f / (1.0f + expf(-scratch[0] * scales[0]));
    const float* src = down + token * HIDDEN;
    float* dst = acc + token * HIDDEN;
    for (int i = threadIdx.x; i < HIDDEN; i += blockDim.x) {
        dst[i] += scale * src[i];
    }
}

Q4_API int q4_shared_rows_i8(void* hidden, void* codes, void* scales, void* down, void* acc, int tokens) {
    shared_rows_i8_kernel<<<tokens, 256>>>(
        (const float*)hidden, (const int8_t*)codes, (const float*)scales, (const float*)down, (float*)acc, tokens);
    return (int)cudaGetLastError();
}

__global__ void ple_gate_kernel(const float* value, const float* key, const float* query, float* dst) {
    int branch = blockIdx.x;
    float sum = 0.0f;
    int base = branch * HIDDEN;
    for (int i = threadIdx.x; i < HIDDEN; i += blockDim.x) {
        sum += key[base + i] * query[base + i];
    }
    __shared__ float scratch[256];
    scratch[threadIdx.x] = sum;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (threadIdx.x < step) {
            scratch[threadIdx.x] += scratch[threadIdx.x + step];
        }
        __syncthreads();
    }
    float score = scratch[0] * rsqrtf(2048.0f);
    float magnitude = sqrtf(fmaxf(fabsf(score), 1e-6f));
    float signed_score = score == 0.0f ? 0.0f : copysignf(magnitude, score);
    float gate = 1.0f / (1.0f + expf(-signed_score));
    for (int i = threadIdx.x; i < HIDDEN; i += blockDim.x) {
        dst[base + i] = gate * value[i];
    }
}

Q4_API int q4_ple_gate(void* value, void* key, void* query, void* dst) {
    ple_gate_kernel<<<4, 256>>>((const float*)value, (const float*)key, (const float*)query, (float*)dst);
    return (int)cudaGetLastError();
}

__global__ void ple_gate_rows_kernel(
    const float* value, const float* key, const float* query, float* dst, int tokens) {
    int branch = blockIdx.x;
    int token = blockIdx.y;
    if (token >= tokens) {
        return;
    }
    float sum = 0.0f;
    int base = branch * HIDDEN;
    const float* key_row = key + token * STREAM;
    const float* query_row = query + token * STREAM;
    const float* value_row = value + token * HIDDEN;
    float* out = dst + token * STREAM;
    for (int i = threadIdx.x; i < HIDDEN; i += blockDim.x) {
        sum += key_row[base + i] * query_row[base + i];
    }
    __shared__ float scratch[256];
    scratch[threadIdx.x] = sum;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (threadIdx.x < step) {
            scratch[threadIdx.x] += scratch[threadIdx.x + step];
        }
        __syncthreads();
    }
    float score = scratch[0] * rsqrtf(2048.0f);
    float magnitude = sqrtf(fmaxf(fabsf(score), 1e-6f));
    float signed_score = score == 0.0f ? 0.0f : copysignf(magnitude, score);
    float gate = 1.0f / (1.0f + expf(-signed_score));
    for (int i = threadIdx.x; i < HIDDEN; i += blockDim.x) {
        out[base + i] = gate * value_row[i];
    }
}

Q4_API int q4_ple_gate_rows(void* value, void* key, void* query, void* dst, int tokens) {
    ple_gate_rows_kernel<<<dim3(4, tokens), 256>>>(
        (const float*)value, (const float*)key, (const float*)query, (float*)dst, tokens);
    return (int)cudaGetLastError();
}

__global__ void ple_conv_kernel(
    const float* current, float* history, const uint16_t* weight, float* out, int count) {
    int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= STREAM) {
        return;
    }
    float hist[9];
    for (int frame = 0; frame < 9; ++frame) {
        hist[frame] = history[frame * STREAM + channel];
    }
    float w0 = half_at(weight, channel * 4);
    float w1 = half_at(weight, channel * 4 + 1);
    float w2 = half_at(weight, channel * 4 + 2);
    float w3 = half_at(weight, channel * 4 + 3);
    for (int token = 0; token < count; ++token) {
        float value = current[token * STREAM + channel];
        float acc = w0 * hist[0] + w1 * hist[3] + w2 * hist[6] + w3 * value;
        if (acc > 40.0f) {
            acc = 40.0f;
        }
        if (acc < -40.0f) {
            acc = -40.0f;
        }
        out[token * STREAM + channel] = acc / (1.0f + expf(-acc));
        for (int frame = 0; frame < 8; ++frame) {
            hist[frame] = hist[frame + 1];
        }
        hist[8] = value;
    }
    for (int frame = 0; frame < 9; ++frame) {
        history[frame * STREAM + channel] = hist[frame];
    }
}

Q4_API int q4_ple_conv(void* current, void* history, void* weight, void* out, int count) {
    ple_conv_kernel<<<(STREAM + 255) / 256, 256>>>(
        (const float*)current, (float*)history, (const uint16_t*)weight, (float*)out, count);
    return (int)cudaGetLastError();
}

__global__ void ngram_kernel(const uint16_t* raw, float* dst, int rows) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * HIDDEN;
    if (i < total) {
        dst[i] = half_at(raw, i);
    }
}

Q4_API int q4_ngram(void* raw, void* dst, int rows) {
    int total = rows * HIDDEN;
    ngram_kernel<<<(total + 255) / 256, 256>>>((const uint16_t*)raw, (float*)dst, rows);
    return (int)cudaGetLastError();
}

__global__ void ngram_i8_kernel(const uint8_t* raw, float* dst, int rows) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * HIDDEN;
    if (i >= total) {
        return;
    }
    int row = i / 128;
    int lane = i - row * 128;
    const uint8_t* src = raw + row * 132;
    float scale = *(const float*)src;
    dst[i] = scale * (float)((const int8_t*)(src + 4))[lane];
}

Q4_API int q4_ngram_i8(void* raw, void* dst, int rows) {
    int total = rows * HIDDEN;
    ngram_i8_kernel<<<(total + 255) / 256, 256>>>((const uint8_t*)raw, (float*)dst, rows);
    return (int)cudaGetLastError();
}

__global__ void argmax_kernel(const float* logits, int* picked, int count) {
    if (threadIdx.x != 0 || blockIdx.x != 0) {
        return;
    }
    int best = 0;
    float score = logits[0];
    for (int i = 1; i < count; ++i) {
        if (logits[i] > score) {
            score = logits[i];
            best = i;
        }
    }
    picked[0] = best;
}

Q4_API int q4_argmax(void* logits, void* picked, int count) {
    argmax_kernel<<<1, 1>>>((const float*)logits, (int*)picked, count);
    return (int)cudaGetLastError();
}

__device__ unsigned xorshift(unsigned state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

__global__ void sample_kernel(
    const float* logits,
    int* picked,
    int count,
    int top_k,
    float temperature,
    float top_p,
    unsigned seed,
    float min_p) {
    if (threadIdx.x != 0 || blockIdx.x != 0) {
        return;
    }
    int ids[32];
    float vals[32];
    int keep = top_k < 1 ? 1 : top_k;
    if (keep > 32) {
        keep = 32;
    }
    for (int k = 0; k < keep; ++k) {
        ids[k] = 0;
        vals[k] = -1e30f;
    }
    for (int i = 0; i < count; ++i) {
        float value = logits[i] / temperature;
        int slot = keep - 1;
        if (value <= vals[slot]) {
            continue;
        }
        while (slot > 0 && value > vals[slot - 1]) {
            vals[slot] = vals[slot - 1];
            ids[slot] = ids[slot - 1];
            slot -= 1;
        }
        vals[slot] = value;
        ids[slot] = i;
    }
    float maxv = vals[0];
    float sum = 0.0f;
    for (int k = 0; k < keep; ++k) {
        vals[k] = expf(vals[k] - maxv);
        sum += vals[k];
    }
    float thresh = min_p * (vals[0] / sum);
    float kept = 0.0f;
    int last = keep;
    for (int k = 0; k < keep; ++k) {
        float p = vals[k] / sum;
        if (k > 0 && p < thresh) {
            last = k;
            break;
        }
        kept += p;
        if (kept >= top_p) {
            last = k + 1;
            break;
        }
    }
    float draw = (float)(xorshift(seed) >> 8) / 16777216.0f;
    float walk = 0.0f;
    int choice = ids[0];
    float mass = 0.0f;
    for (int k = 0; k < last; ++k) {
        mass += vals[k];
    }
    for (int k = 0; k < last; ++k) {
        walk += vals[k] / mass;
        if (draw <= walk) {
            choice = ids[k];
            break;
        }
    }
    picked[0] = choice;
}

Q4_API int q4_sample(
    void* logits,
    void* picked,
    int count,
    int top_k,
    float temperature,
    float top_p,
    unsigned seed,
    float min_p) {
    sample_kernel<<<1, 1>>>(
        (const float*)logits, (int*)picked, count, top_k, temperature, top_p, seed, min_p);
    return (int)cudaGetLastError();
}

__global__ void ban_kernel(float* logits, int token) {
    logits[token] = -1e30f;
}

Q4_API int q4_ban(void* logits, int token) {
    ban_kernel<<<1, 1>>>((float*)logits, token);
    return (int)cudaGetLastError();
}

__global__ void presence_kernel(float* logits, const int* counts, float presence, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count && counts[i] > 0) {
        logits[i] -= presence;
    }
}

Q4_API int q4_presence(void* logits, void* counts, float presence, int count) {
    presence_kernel<<<(count + 255) / 256, 256>>>((float*)logits, (const int*)counts, presence, count);
    return (int)cudaGetLastError();
}

__global__ void repeat_kernel(float* logits, const int* mask, float penalty, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count && mask[i]) {
        float value = logits[i];
        logits[i] = value > 0.0f ? value / penalty : value * penalty;
    }
}

Q4_API int q4_repeat(void* logits, void* mask, float penalty, int count) {
    repeat_kernel<<<(count + 255) / 256, 256>>>((float*)logits, (const int*)mask, penalty, count);
    return (int)cudaGetLastError();
}

__global__ void vision_ln_kernel(
    const float* src, const uint16_t* gain, const uint16_t* bias, float* dst, int width, int rows) {
    int row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    float mean = 0.0f;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        mean += src[row * width + i];
    }
    __shared__ float scratch[256];
    scratch[threadIdx.x] = mean;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (threadIdx.x < step) {
            scratch[threadIdx.x] += scratch[threadIdx.x + step];
        }
        __syncthreads();
    }
    mean = scratch[0] / (float)width;
    float var = 0.0f;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        float delta = src[row * width + i] - mean;
        var += delta * delta;
    }
    scratch[threadIdx.x] = var;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (threadIdx.x < step) {
            scratch[threadIdx.x] += scratch[threadIdx.x + step];
        }
        __syncthreads();
    }
    float scale = rsqrtf(scratch[0] / (float)width + 1e-6f);
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        dst[row * width + i] = (src[row * width + i] - mean) * scale * half_at(gain, i) + half_at(bias, i);
    }
}

Q4_API int q4_vision_ln(void* src, void* gain, void* bias, void* dst, int width, int rows) {
    vision_ln_kernel<<<rows, 256>>>(
        (const float*)src, (const uint16_t*)gain, (const uint16_t*)bias, (float*)dst, width, rows);
    return (int)cudaGetLastError();
}

__device__ float vision_rotate(const float* row, const float* cos, const float* sin, int lane) {
    int pair = lane < 36 ? lane : lane - 36;
    float c = cos[pair];
    float s = sin[pair];
    if (lane < 36) {
        return row[lane] * c - row[lane + 36] * s;
    }
    return row[lane] * c + row[lane - 36] * s;
}

__global__ void vision_attn_kernel(
    const float* query,
    const float* key,
    const float* value,
    const float* cos,
    const float* sin,
    float* out,
    int patches) {
    int head = blockIdx.x;
    int token = blockIdx.y;
    if (head >= 16 || token >= patches) {
        return;
    }
    float q[72];
    const float* qrow = query + token * 1152 + head * 72;
    const float* qcos = cos + token * 72;
    const float* qsin = sin + token * 72;
    for (int i = 0; i < 72; ++i) {
        q[i] = vision_rotate(qrow, qcos, qsin, i);
    }
    float maxv = -1e30f;
    float acc[72];
    for (int i = 0; i < 72; ++i) {
        acc[i] = 0.0f;
    }
    float denom = 0.0f;
    for (int pos = 0; pos < patches; ++pos) {
        const float* krow = key + pos * 1152 + head * 72;
        const float* kcos = cos + pos * 72;
        const float* ksin = sin + pos * 72;
        float dot = 0.0f;
        for (int i = 0; i < 72; ++i) {
            dot += q[i] * vision_rotate(krow, kcos, ksin, i);
        }
        float score = dot * rsqrtf(72.0f);
        float next = maxv > score ? maxv : score;
        float keep = expf(maxv - next);
        float add = expf(score - next);
        denom = denom * keep + add;
        for (int i = 0; i < 72; ++i) {
            acc[i] = acc[i] * keep + add * value[pos * 1152 + head * 72 + i];
        }
        maxv = next;
    }
    for (int i = 0; i < 72; ++i) {
        out[token * 1152 + head * 72 + i] = acc[i] / denom;
    }
}

Q4_API int q4_vision_attn(
    void* query, void* key, void* value, void* cos, void* sin, void* out, int patches) {
    dim3 grid(16, patches);
    vision_attn_kernel<<<grid, 1>>>(
        (const float*)query,
        (const float*)key,
        (const float*)value,
        (const float*)cos,
        (const float*)sin,
        (float*)out,
        patches);
    return (int)cudaGetLastError();
}

__global__ void gelu_kernel(float* data, int count, int erf_mode) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) {
        return;
    }
    float x = data[i];
    if (erf_mode) {
        data[i] = 0.5f * x * (1.0f + erff(x * 0.70710678118f));
    } else {
        float u = 0.7978845608f * (x + 0.044715f * x * x * x);
        data[i] = 0.5f * x * (1.0f + tanhf(u));
    }
}

Q4_API int q4_gelu(void* data, int count, int erf_mode) {
    gelu_kernel<<<(count + 255) / 256, 256>>>((float*)data, count, erf_mode);
    return (int)cudaGetLastError();
}

__global__ void bias_kernel(float* data, const uint16_t* bias, int rows, int cols) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * cols;
    if (i < total) {
        data[i] += half_at(bias, i % cols);
    }
}

Q4_API int q4_bias(void* data, void* bias, int rows, int cols) {
    int total = rows * cols;
    bias_kernel<<<(total + 255) / 256, 256>>>((float*)data, (const uint16_t*)bias, rows, cols);
    return (int)cudaGetLastError();
}

__global__ void index_score_kernel(const float* query, const float* keys, float* scores, int blocks, int heads) {
    int block = blockIdx.x;
    if (block >= blocks) {
        return;
    }
    float sum = 0.0f;
    for (int head = 0; head < heads; ++head) {
        float dot = 0.0f;
        for (int i = threadIdx.x; i < 128; i += blockDim.x) {
            dot += query[head * 128 + i] * keys[block * 128 + i];
        }
        __shared__ float scratch[128];
        scratch[threadIdx.x] = dot;
        __syncthreads();
        for (int step = blockDim.x / 2; step > 0; step >>= 1) {
            if (threadIdx.x < step) {
                scratch[threadIdx.x] += scratch[threadIdx.x + step];
            }
            __syncthreads();
        }
        float value = scratch[0];
        if (value > 0.0f) {
            sum += value;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        scores[block] = sum;
    }
}

Q4_API int q4_index_score(void* query, void* keys, void* scores, int blocks, int heads) {
    index_score_kernel<<<blocks, 128>>>(
        (const float*)query, (const float*)keys, (float*)scores, blocks, heads);
    return (int)cudaGetLastError();
}

__global__ void vision_split_qkv_kernel(
    const float* packed, float* query, float* key, float* value, int patches) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int total = patches * 1152;
    if (i >= total) {
        return;
    }
    int token = i / 1152;
    int lane = i - token * 1152;
    const float* row = packed + token * 3456;
    query[i] = row[lane];
    key[i] = row[1152 + lane];
    value[i] = row[2304 + lane];
}

Q4_API int q4_vision_split(void* packed, void* query, void* key, void* value, int patches) {
    int total = patches * 1152;
    vision_split_qkv_kernel<<<(total + 255) / 256, 256>>>(
        (const float*)packed, (float*)query, (float*)key, (float*)value, patches);
    return (int)cudaGetLastError();
}

__global__ void vision_pos_kernel(
    const uint16_t* table, float* dst, int grid_h, int grid_w) {
    int token = blockIdx.x;
    int patches = grid_h * grid_w;
    if (token >= patches) {
        return;
    }
    int merge_w = grid_w / 2;
    int block = token / 4;
    int inner = token - block * 4;
    int gh = (block / merge_w) * 2 + inner / 2;
    int gw = (block - (block / merge_w) * merge_w) * 2 + (inner & 1);
    float fy = grid_h > 1 ? (float)gh * 47.0f / (float)(grid_h - 1) : 0.0f;
    float fx = grid_w > 1 ? (float)gw * 47.0f / (float)(grid_w - 1) : 0.0f;
    int y0 = (int)fy;
    int x0 = (int)fx;
    int y1 = y0 + 1 < 48 ? y0 + 1 : 47;
    int x1 = x0 + 1 < 48 ? x0 + 1 : 47;
    float wy = fy - (float)y0;
    float wx = fx - (float)x0;
    for (int i = threadIdx.x; i < 1152; i += blockDim.x) {
        float a = half_at(table, (y0 * 48 + x0) * 1152 + i);
        float b = half_at(table, (y0 * 48 + x1) * 1152 + i);
        float c = half_at(table, (y1 * 48 + x0) * 1152 + i);
        float d = half_at(table, (y1 * 48 + x1) * 1152 + i);
        dst[token * 1152 + i] =
            a * (1.0f - wy) * (1.0f - wx) + b * (1.0f - wy) * wx + c * wy * (1.0f - wx) + d * wy * wx;
    }
}

Q4_API int q4_vision_pos(void* table, void* dst, int grid_h, int grid_w) {
    vision_pos_kernel<<<grid_h * grid_w, 256>>>((const uint16_t*)table, (float*)dst, grid_h, grid_w);
    return (int)cudaGetLastError();
}

__global__ void vision_merge_kernel(const float* src, float* dst, int merged) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int total = merged * 4608;
    if (i < total) {
        dst[i] = src[i];
    }
}

Q4_API int q4_vision_merge(void* src, void* dst, int merged) {
    int total = merged * 4608;
    vision_merge_kernel<<<(total + 255) / 256, 256>>>((const float*)src, (float*)dst, merged);
    return (int)cudaGetLastError();
}

__global__ void index_pool_kernel(
    const float* raw, float* pooled, const uint16_t* gain, int start, int blocks, int ratio) {
    int block = start + blockIdx.x;
    if (block >= blocks) {
        return;
    }
    __shared__ float row[128];
    for (int i = threadIdx.x; i < 128; i += blockDim.x) {
        float sum = 0.0f;
        for (int tap = 0; tap < ratio; ++tap) {
            sum += raw[(block * ratio + tap) * 128 + i];
        }
        row[i] = sum / (float)ratio;
    }
    __syncthreads();
    float ss = 0.0f;
    for (int i = threadIdx.x; i < 128; i += blockDim.x) {
        ss += row[i] * row[i];
    }
    __shared__ float scratch[128];
    scratch[threadIdx.x] = ss;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (threadIdx.x < step) {
            scratch[threadIdx.x] += scratch[threadIdx.x + step];
        }
        __syncthreads();
    }
    float scale = rsqrtf(scratch[0] / 128.0f + 1e-6f);
    for (int i = threadIdx.x; i < 128; i += blockDim.x) {
        pooled[block * 128 + i] = row[i] * scale * (1.0f + half_at(gain, i));
    }
}

Q4_API int q4_index_pool(void* raw, void* pooled, void* gain, int start, int blocks, int ratio) {
    int count = blocks - start;
    if (count <= 0) {
        return 0;
    }
    index_pool_kernel<<<count, 128>>>(
        (const float*)raw, (float*)pooled, (const uint16_t*)gain, start, blocks, ratio);
    return (int)cudaGetLastError();
}

__global__ void index_rope_kernel(float* data, int heads, int pos, float theta) {
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    int half_dim = 32;
    int total = heads * half_dim;
    if (gid >= total) {
        return;
    }
    int head = gid / half_dim;
    int index = gid - head * half_dim;
    float freq = powf(theta, -((float)index) / (float)half_dim) * (float)pos;
    float c = cosf(freq);
    float s = sinf(freq);
    int base = head * 128;
    float left = data[base + index];
    float right = data[base + half_dim + index];
    data[base + index] = left * c - right * s;
    data[base + half_dim + index] = right * c + left * s;
}

Q4_API int q4_index_rope(void* data, int heads, int pos, float theta) {
    int total = heads * 32;
    index_rope_kernel<<<(total + 63) / 64, 64>>>((float*)data, heads, pos, theta);
    return (int)cudaGetLastError();
}

__global__ void index_rope_blocks_kernel(float* data, int start, int blocks, int ratio, float theta) {
    int block = start + blockIdx.x;
    if (block >= blocks) {
        return;
    }
    int half_dim = 32;
    int index = threadIdx.x;
    if (index >= half_dim) {
        return;
    }
    int pos = block * ratio;
    float freq = powf(theta, -((float)index) / (float)half_dim) * (float)pos;
    float c = cosf(freq);
    float s = sinf(freq);
    float* row = data + block * 128;
    float left = row[index];
    float right = row[half_dim + index];
    row[index] = left * c - right * s;
    row[half_dim + index] = right * c + left * s;
}

Q4_API int q4_index_rope_blocks(void* data, int start, int blocks, int ratio, float theta) {
    int count = blocks - start;
    if (count <= 0) {
        return 0;
    }
    index_rope_blocks_kernel<<<count, 32>>>((float*)data, start, blocks, ratio, theta);
    return (int)cudaGetLastError();
}

__device__ unsigned int sortable_key(float value);

__global__ void index_prep_rows_kernel(
    const float* wide, float* query, float* keys, int start, int tokens, int ctx) {
    int token = blockIdx.x;
    if (token >= tokens) {
        return;
    }
    const float* row = wide + token * 640;
    float* q = query + token * 512;
    for (int i = threadIdx.x; i < 512; i += blockDim.x) {
        q[i] = row[i];
    }
    float* k = keys + (start + token) * 128;
    for (int i = threadIdx.x; i < 128; i += blockDim.x) {
        k[i] = row[512 + i];
    }
    (void)ctx;
}

Q4_API int q4_index_prep_rows(void* wide, void* query, void* keys, int start, int tokens, int ctx) {
    index_prep_rows_kernel<<<tokens, 128>>>(
        (const float*)wide, (float*)query, (float*)keys, start, tokens, ctx);
    return (int)cudaGetLastError();
}

__global__ void index_rope_rows_kernel(float* data, int heads, int start, int tokens, float theta) {
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    int half_dim = 32;
    int total = tokens * heads * half_dim;
    if (gid >= total) {
        return;
    }
    int token = gid / (heads * half_dim);
    int local = gid - token * heads * half_dim;
    int head = local / half_dim;
    int index = local - head * half_dim;
    int pos = start + token;
    float freq = powf(theta, -((float)index) / (float)half_dim) * (float)pos;
    float c = cosf(freq);
    float s = sinf(freq);
    int base = token * heads * 128 + head * 128;
    float left = data[base + index];
    float right = data[base + half_dim + index];
    data[base + index] = left * c - right * s;
    data[base + half_dim + index] = right * c + left * s;
}

Q4_API int q4_index_rope_rows(void* data, int heads, int start, int tokens, float theta) {
    int total = tokens * heads * 32;
    index_rope_rows_kernel<<<(total + 63) / 64, 64>>>((float*)data, heads, start, tokens, theta);
    return (int)cudaGetLastError();
}

__global__ void index_score_rows_kernel(
    const float* query, const float* keys, float* scores, int start, int tokens, int ratio, int heads, int stride) {
    int token = blockIdx.y;
    int block = blockIdx.x;
    if (token >= tokens) {
        return;
    }
    int visible = (start + token + 1) / ratio;
    if (block >= visible) {
        return;
    }
    const float* q = query + token * heads * 128;
    float sum = 0.0f;
    for (int head = 0; head < heads; ++head) {
        float dot = 0.0f;
        for (int i = threadIdx.x; i < 128; i += blockDim.x) {
            dot += q[head * 128 + i] * keys[block * 128 + i];
        }
        __shared__ float scratch[128];
        scratch[threadIdx.x] = dot;
        __syncthreads();
        for (int step = blockDim.x / 2; step > 0; step >>= 1) {
            if (threadIdx.x < step) {
                scratch[threadIdx.x] += scratch[threadIdx.x + step];
            }
            __syncthreads();
        }
        float value = scratch[0];
        if (value > 0.0f) {
            sum += value;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        scores[token * stride + block] = sum;
    }
}

Q4_API int q4_index_score_rows(
    void* query, void* keys, void* scores, int start, int tokens, int ratio, int heads, int stride) {
    int blocks = (start + tokens) / ratio;
    if (blocks < 1 || tokens < 1) {
        return 0;
    }
    index_score_rows_kernel<<<dim3(blocks, tokens), 128>>>(
        (const float*)query,
        (const float*)keys,
        (float*)scores,
        start,
        tokens,
        ratio,
        heads,
        stride);
    return (int)cudaGetLastError();
}

__global__ void index_topk_rows_kernel(
    const float* scores, int* picked, int start, int tokens, int ratio, int keep, int stride) {
    int token = blockIdx.x;
    if (token >= tokens) {
        return;
    }
    int blocks = (start + token + 1) / ratio;
    int chosen = keep < blocks ? keep : blocks;
    const float* row = scores + token * stride;
    int* out = picked + token * keep;
    int tid = threadIdx.x;
    __shared__ int hist[256];
    __shared__ unsigned int prefix;
    __shared__ int want;
    __shared__ int cursor;
    if (tid == 0) {
        prefix = 0;
        want = chosen;
        cursor = 0;
    }
    __syncthreads();
    for (int pass = 0; pass < 4; ++pass) {
        if (tid < 256) {
            hist[tid] = 0;
        }
        __syncthreads();
        int shift = 24 - pass * 8;
        unsigned int held = prefix;
        for (int block = tid; block < blocks; block += blockDim.x) {
            unsigned int key = sortable_key(row[block]);
            if (pass == 0 || (key >> (shift + 8)) == held) {
                atomicAdd(&hist[(key >> shift) & 255], 1);
            }
        }
        __syncthreads();
        if (tid == 0) {
            int remain = want;
            int bin = 255;
            for (; bin >= 0; --bin) {
                if (hist[bin] >= remain) {
                    break;
                }
                remain -= hist[bin];
            }
            prefix = (held << 8) | (unsigned int)(bin < 0 ? 0 : bin);
            want = remain;
        }
        __syncthreads();
    }
    unsigned int cutoff = prefix;
    for (int block = tid; block < blocks; block += blockDim.x) {
        if (sortable_key(row[block]) > cutoff) {
            int slot = atomicAdd(&cursor, 1);
            if (slot < chosen) {
                out[slot] = block;
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        int need = chosen - cursor;
        for (int block = 0; block < blocks && need > 0; ++block) {
            if (sortable_key(row[block]) == cutoff) {
                out[cursor] = block;
                cursor += 1;
                need -= 1;
            }
        }
        for (int slot = chosen; slot < keep; ++slot) {
            out[slot] = -1;
        }
    }
}

Q4_API int q4_index_topk_rows(
    void* scores, void* picked, int start, int tokens, int ratio, int keep, int stride) {
    if (tokens < 1 || keep < 1) {
        return (int)cudaErrorInvalidValue;
    }
    index_topk_rows_kernel<<<tokens, 256>>>(
        (const float*)scores, (int*)picked, start, tokens, ratio, keep, stride);
    return (int)cudaGetLastError();
}

__global__ void index_expand_rows_kernel(
    const int* picked, int* positions, int* counts, int start, int tokens, int keep, int ratio) {
    int token = blockIdx.x;
    int i = threadIdx.x + blockIdx.y * blockDim.x;
    if (token >= tokens) {
        return;
    }
    int visible = start + token + 1;
    int blocks = visible / ratio;
    int body = keep * ratio;
    int tail = visible - blocks * ratio;
    int total = body + tail;
    if (threadIdx.x == 0 && blockIdx.y == 0) {
        counts[token] = total;
    }
    if (i >= total) {
        return;
    }
    int* dest = positions + token * (keep * ratio + ratio);
    const int* row = picked + token * keep;
    if (i < body) {
        int block = row[i / ratio];
        dest[i] = block < 0 ? -1 : block * ratio + (i - (i / ratio) * ratio);
        return;
    }
    dest[i] = blocks * ratio + (i - body);
}

Q4_API int q4_index_expand_rows(
    void* picked, void* positions, void* counts, int start, int tokens, int keep, int ratio) {
    int width = keep * ratio + ratio;
    index_expand_rows_kernel<<<dim3(tokens, (width + 255) / 256), 256>>>(
        (const int*)picked, (int*)positions, (int*)counts, start, tokens, keep, ratio);
    return (int)cudaGetLastError();
}

__device__ unsigned int sortable_key(float value) {
    unsigned int bits = __float_as_uint(value);
    unsigned int mask = (bits & 0x80000000u) ? 0xffffffffu : 0x80000000u;
    return bits ^ mask;
}

__global__ void index_topk_kernel(const float* scores, int* picked, int blocks, int keep) {
    int tid = threadIdx.x;
    int chosen = keep < blocks ? keep : blocks;
    __shared__ int hist[256];
    __shared__ unsigned int prefix;
    __shared__ int want;
    __shared__ int cursor;
    if (tid == 0) {
        prefix = 0;
        want = chosen;
        cursor = 0;
    }
    __syncthreads();
    for (int pass = 0; pass < 4; ++pass) {
        if (tid < 256) {
            hist[tid] = 0;
        }
        __syncthreads();
        int shift = 24 - pass * 8;
        unsigned int held = prefix;
        for (int block = tid; block < blocks; block += blockDim.x) {
            unsigned int key = sortable_key(scores[block]);
            if (pass == 0 || (key >> (shift + 8)) == held) {
                atomicAdd(&hist[(key >> shift) & 255], 1);
            }
        }
        __syncthreads();
        if (tid == 0) {
            int remain = want;
            int bin = 255;
            for (; bin >= 0; --bin) {
                if (hist[bin] >= remain) {
                    break;
                }
                remain -= hist[bin];
            }
            prefix = (held << 8) | (unsigned int)(bin < 0 ? 0 : bin);
            want = remain;
        }
        __syncthreads();
    }
    unsigned int cutoff = prefix;
    for (int block = tid; block < blocks; block += blockDim.x) {
        if (sortable_key(scores[block]) > cutoff) {
            int slot = atomicAdd(&cursor, 1);
            if (slot < chosen) {
                picked[slot] = block;
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        int need = chosen - cursor;
        for (int block = 0; block < blocks && need > 0; ++block) {
            if (sortable_key(scores[block]) == cutoff) {
                picked[cursor] = block;
                cursor += 1;
                need -= 1;
            }
        }
        for (int slot = chosen; slot < keep; ++slot) {
            picked[slot] = -1;
        }
    }
}

Q4_API int q4_index_topk(void* scores, void* picked, int blocks, int keep) {
    if (blocks < 1 || keep < 1) {
        return (int)cudaErrorInvalidValue;
    }
    index_topk_kernel<<<1, 256>>>((const float*)scores, (int*)picked, blocks, keep);
    return (int)cudaGetLastError();
}

__global__ void index_expand_kernel(const int* picked, int* positions, int keep, int ratio, int tokens) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int blocks = tokens / ratio;
    int body = keep * ratio;
    int tail = tokens - blocks * ratio;
    int total = body + tail;
    if (i >= total) {
        return;
    }
    if (i < body) {
        int block = picked[i / ratio];
        positions[i] = block < 0 ? -1 : block * ratio + (i - (i / ratio) * ratio);
        return;
    }
    positions[i] = blocks * ratio + (i - body);
}

Q4_API int q4_index_expand(void* picked, void* positions, int keep, int ratio, int tokens) {
    int tail = tokens - (tokens / ratio) * ratio;
    int total = keep * ratio + tail;
    if (total < 1) {
        return 0;
    }
    index_expand_kernel<<<(total + 255) / 256, 256>>>(
        (const int*)picked, (int*)positions, keep, ratio, tokens);
    return (int)cudaGetLastError();
}

__global__ void attend_sparse_kernel(
    const float* query,
    const uint8_t* cache,
    const int* positions,
    float* out,
    int count,
    int slot,
    int ctx) {
    int head = blockIdx.x;
    int kv = head / 8;
    int lane = threadIdx.x;
    __shared__ float q_s[HEAD];
    __shared__ float scores[8];
    __shared__ float keep[8];
    __shared__ float add[8];
    __shared__ int live[8];
    __shared__ float state[2];
    if (lane < HEAD) {
        q_s[lane] = query[head * HEAD + lane];
    }
    float acc = 0.0f;
    if (lane == 0) {
        state[0] = -1e30f;
        state[1] = 0.0f;
    }
    __syncthreads();
    int kplane = (slot * 2 + 0) * 2 + kv;
    int vplane = (slot * 2 + 1) * 2 + kv;
    attend_tile(q_s, cache, positions, count, count, kplane, vplane, ctx, lane, &acc, scores, keep, add, live, state);
    float denom = state[1];
    if (lane < HEAD) {
        out[head * HEAD + lane] = denom > 0.0f ? acc / denom : 0.0f;
    }
}

Q4_API int q4_attend_sparse(
    void* query, void* cache, void* positions, void* out, int count, int slot, int ctx) {
    attend_sparse_kernel<<<16, HEAD>>>(
        (const float*)query,
        (const uint8_t*)cache,
        (const int*)positions,
        (float*)out,
        count,
        slot,
        ctx);
    return (int)cudaGetLastError();
}

__global__ void attend_sparse_rows_kernel(
    const float* query,
    const uint8_t* cache,
    const int* positions,
    const int* counts,
    float* out,
    int tokens,
    int stride,
    int slot,
    int ctx) {
    int head = blockIdx.x;
    int token = blockIdx.y;
    if (token >= tokens) {
        return;
    }
    int kv = head / 8;
    int lane = threadIdx.x;
    __shared__ float q_s[HEAD];
    __shared__ float scores[8];
    __shared__ float keep[8];
    __shared__ float add[8];
    __shared__ int live[8];
    __shared__ float state[2];
    if (lane < HEAD) {
        q_s[lane] = query[token * 4096 + head * HEAD + lane];
    }
    float acc = 0.0f;
    if (lane == 0) {
        state[0] = -1e30f;
        state[1] = 0.0f;
    }
    __syncthreads();
    int kplane = (slot * 2 + 0) * 2 + kv;
    int vplane = (slot * 2 + 1) * 2 + kv;
    int count = counts[token];
    attend_tile(
        q_s,
        cache,
        positions + token * stride,
        count,
        count,
        kplane,
        vplane,
        ctx,
        lane,
        &acc,
        scores,
        keep,
        add,
        live,
        state);
    float denom = state[1];
    if (lane < HEAD) {
        out[token * 4096 + head * HEAD + lane] = denom > 0.0f ? acc / denom : 0.0f;
    }
}

Q4_API int q4_attend_sparse_rows(
    void* query, void* cache, void* positions, void* counts, void* out, int tokens, int stride, int slot, int ctx) {
    attend_sparse_rows_kernel<<<dim3(16, tokens), HEAD>>>(
        (const float*)query,
        (const uint8_t*)cache,
        (const int*)positions,
        (const int*)counts,
        (float*)out,
        tokens,
        stride,
        slot,
        ctx);
    return (int)cudaGetLastError();
}

__global__ void gather_kernel(const float* src, const int* index, float* dst, int rows, int width) {
    int row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    const float* from = src + index[row] * width;
    float* to = dst + row * width;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        to[i] = from[i];
    }
}

Q4_API int q4_gather(void* src, void* index, void* dst, int rows, int width) {
    gather_kernel<<<rows, 256>>>((const float*)src, (const int*)index, (float*)dst, rows, width);
    return (int)cudaGetLastError();
}

__global__ void scatter_axpy_kernel(
    float* dst, const float* src, const int* index, const float* scales, int rows, int width) {
    int row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    float scale = scales[row];
    float* to = dst + index[row] * width;
    const float* from = src + row * width;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        atomicAdd(to + i, scale * from[i]);
    }
}

Q4_API int q4_scatter_axpy(void* dst, void* src, void* index, void* scales, int rows, int width) {
    scatter_axpy_kernel<<<rows, 256>>>(
        (float*)dst, (const float*)src, (const int*)index, (const float*)scales, rows, width);
    return (int)cudaGetLastError();
}

__global__ void count_inc_kernel(int* counts, int token, int vocab) {
    if (token >= 0 && token < vocab) {
        counts[token] += 1;
    }
}

Q4_API int q4_count_inc(void* counts, int token, int vocab) {
    count_inc_kernel<<<1, 1>>>((int*)counts, token, vocab);
    return (int)cudaGetLastError();
}

__global__ void swiglu_rows_kernel(const float* gate_up, float* dst, int tokens, int width) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int total = tokens * width;
    if (i >= total) {
        return;
    }
    int token = i / width;
    int lane = i - token * width;
    const float* row = gate_up + token * (width * 2);
    float gate = row[lane];
    float up = row[width + lane];
    dst[i] = (gate / (1.0f + expf(-gate))) * up;
}

Q4_API int q4_swiglu_rows(void* gate_up, void* dst, int tokens, int width) {
    int total = tokens * width;
    swiglu_rows_kernel<<<(total + 255) / 256, 256>>>((const float*)gate_up, (float*)dst, tokens, width);
    return (int)cudaGetLastError();
}

__global__ void conv_rows_kernel(float* current, float* history, const uint16_t* weight, int width, int tokens) {
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= width) {
        return;
    }
    float h0 = history[gid];
    float h1 = history[width + gid];
    float h2 = history[2 * width + gid];
    float w0 = half_at(weight, gid * 4);
    float w1 = half_at(weight, gid * 4 + 1);
    float w2 = half_at(weight, gid * 4 + 2);
    float w3 = half_at(weight, gid * 4 + 3);
    for (int token = 0; token < tokens; ++token) {
        float* row = current + token * width;
        float raw = row[gid];
        float acc = w3 * raw + w0 * h0 + w1 * h1 + w2 * h2;
        h0 = h1;
        h1 = h2;
        h2 = raw;
        row[gid] = acc / (1.0f + expf(-acc));
    }
    history[gid] = h0;
    history[width + gid] = h1;
    history[2 * width + gid] = h2;
}

Q4_API int q4_conv_rows(void* current, void* history, void* weight, int width, int tokens) {
    conv_rows_kernel<<<(width + 255) / 256, 256>>>(
        (float*)current, (float*)history, (const uint16_t*)weight, width, tokens);
    return (int)cudaGetLastError();
}

__global__ void gdn_rows_kernel(
    float* state,
    const float* qkv,
    const float* proj_a,
    const float* proj_b,
    const uint16_t* log_a,
    const uint16_t* bias,
    float* out,
    int slot,
    int tokens) {
    int row = threadIdx.x;
    int head = blockIdx.x;
    __shared__ float query_raw[GDN];
    __shared__ float key_raw[GDN];
    __shared__ float scales[4];
    float rec[GDN];
    float* stored = state + ((slot * 32 + head) * GDN * GDN) + row * GDN;
    for (int col = 0; col < GDN; ++col) {
        rec[col] = stored[col];
    }
    for (int token = 0; token < tokens; ++token) {
        gdn_step(
            rec,
            qkv + token * STREAM,
            proj_a + token * 32,
            proj_b + token * 32,
            log_a,
            bias,
            out + token * 4096,
            head,
            row,
            query_raw,
            key_raw,
            scales);
        __syncthreads();
    }
    for (int col = 0; col < GDN; ++col) {
        stored[col] = rec[col];
    }
}

Q4_API int q4_gdn_rows(
    void* state,
    void* qkv,
    void* proj_a,
    void* proj_b,
    void* log_a,
    void* bias,
    void* out,
    int slot,
    int tokens) {
    gdn_rows_kernel<<<32, 128>>>(
        (float*)state,
        (const float*)qkv,
        (const float*)proj_a,
        (const float*)proj_b,
        (const uint16_t*)log_a,
        (const uint16_t*)bias,
        (float*)out,
        slot,
        tokens);
    return (int)cudaGetLastError();
}

__global__ void split_q_rows_kernel(const float* packed, float* query, float* gate, int tokens) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int total = tokens * 16 * 256;
    if (i >= total) {
        return;
    }
    int token = i / (16 * 256);
    int local = i - token * 16 * 256;
    int head = local / 256;
    int lane = local - head * 256;
    const float* row = packed + token * STREAM;
    query[token * 4096 + local] = row[head * 512 + lane];
    gate[token * 4096 + local] = row[head * 512 + 256 + lane];
}

Q4_API int q4_split_q_rows(void* packed, void* query, void* gate, int tokens) {
    int total = tokens * 16 * 256;
    split_q_rows_kernel<<<(total + 255) / 256, 256>>>(
        (const float*)packed, (float*)query, (float*)gate, tokens);
    return (int)cudaGetLastError();
}

__global__ void rope_rows_kernel(float* data, int heads, int stride, int start, int tokens, float theta) {
    int half_dim = 32;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    int per = heads * half_dim;
    int total = tokens * per;
    if (gid >= total) {
        return;
    }
    int token = gid / per;
    int local = gid - token * per;
    int head = local / half_dim;
    int index = local - head * half_dim;
    float freq = powf(theta, -((float)index) / (float)half_dim) * (float)(start + token);
    float c = cosf(freq);
    float s = sinf(freq);
    int base = token * heads * stride + head * stride;
    float left = data[base + index];
    float right = data[base + half_dim + index];
    data[base + index] = left * c - right * s;
    data[base + half_dim + index] = right * c + left * s;
}

Q4_API int q4_rope_rows(void* data, int heads, int stride, int start, int tokens, float theta) {
    int total = tokens * heads * 32;
    rope_rows_kernel<<<(total + 63) / 64, 64>>>((float*)data, heads, stride, start, tokens, theta);
    return (int)cudaGetLastError();
}

__global__ void store_kv_rows_kernel(
    const float* src, uint8_t* cache, int slot, int kind, int start, int tokens, int ctx, int width) {
    int head = blockIdx.x;
    int token = blockIdx.y;
    if (token >= tokens) {
        return;
    }
    const float* row = src + token * width + head * HEAD;
    int plane = (slot * 2 + kind) * 2 + head;
    int pos = start + token;
    uint8_t* record = cache + ((plane * ctx + pos) * (HEAD + 32));
    int8_t* codes = (int8_t*)record;
    float* scales = (float*)(record + HEAD);
    for (int block = 0; block < 8; ++block) {
        float peak = 0.0f;
        for (int i = 0; i < 32; ++i) {
            float value = fabsf(row[block * 32 + i]);
            if (value > peak) {
                peak = value;
            }
        }
        float scale = peak > 0.0f ? peak / 127.0f : 0.0f;
        if (threadIdx.x == 0) {
            scales[block] = scale;
        }
        float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
        for (int i = threadIdx.x; i < 32; i += blockDim.x) {
            int q = (int)rintf(row[block * 32 + i] * inv);
            if (q > 127) {
                q = 127;
            }
            if (q < -127) {
                q = -127;
            }
            codes[block * 32 + i] = (int8_t)q;
        }
        __syncthreads();
    }
}

Q4_API int q4_store_kv_rows(void* src, void* cache, int slot, int kind, int start, int tokens, int ctx, int width) {
    store_kv_rows_kernel<<<dim3(2, tokens), 32>>>(
        (const float*)src, (uint8_t*)cache, slot, kind, start, tokens, ctx, width);
    return (int)cudaGetLastError();
}

__global__ void attend_rows_kernel(
    const float* query, const uint8_t* cache, float* out, int start, int tokens, int slot, int ctx) {
    int head = blockIdx.x;
    int token = blockIdx.y;
    if (token >= tokens) {
        return;
    }
    int kv = head / 8;
    int lane = threadIdx.x;
    __shared__ float q_s[HEAD];
    __shared__ float scores[8];
    __shared__ float keep[8];
    __shared__ float add[8];
    __shared__ int live[8];
    __shared__ float state[2];
    if (lane < HEAD) {
        q_s[lane] = query[token * 4096 + head * HEAD + lane];
    }
    float acc = 0.0f;
    if (lane == 0) {
        state[0] = -1e30f;
        state[1] = 0.0f;
    }
    __syncthreads();
    int kplane = (slot * 2 + 0) * 2 + kv;
    int vplane = (slot * 2 + 1) * 2 + kv;
    int visible = start + token + 1;
    attend_tile(q_s, cache, nullptr, visible, visible, kplane, vplane, ctx, lane, &acc, scores, keep, add, live, state);
    float denom = state[1];
    if (lane < HEAD) {
        out[token * 4096 + head * HEAD + lane] = denom > 0.0f ? acc / denom : 0.0f;
    }
}

Q4_API int q4_attend_rows(void* query, void* cache, void* out, int start, int tokens, int slot, int ctx) {
    attend_rows_kernel<<<dim3(16, tokens), HEAD>>>(
        (const float*)query, (const uint8_t*)cache, (float*)out, start, tokens, slot, ctx);
    return (int)cudaGetLastError();
}

__global__ void quant_f16_kernel(const uint16_t* src, int8_t* codes, float* scales, int rows, int inner) {
    int row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    const uint16_t* weight = src + row * inner;
    float peak = 0.0f;
    for (int k = threadIdx.x; k < inner; k += blockDim.x) {
        float value = fabsf(half_at(weight, k));
        if (value > peak) {
            peak = value;
        }
    }
    __shared__ float scratch[256];
    scratch[threadIdx.x] = peak;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (threadIdx.x < step && scratch[threadIdx.x + step] > scratch[threadIdx.x]) {
            scratch[threadIdx.x] = scratch[threadIdx.x + step];
        }
        __syncthreads();
    }
    float scale = scratch[0] > 0.0f ? scratch[0] / 127.0f : 0.0f;
    if (threadIdx.x == 0) {
        scales[row] = scale;
    }
    float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
    int8_t* dst = codes + row * inner;
    for (int k = threadIdx.x; k < inner; k += blockDim.x) {
        int q = (int)rintf(half_at(weight, k) * inv);
        if (q > 127) {
            q = 127;
        }
        if (q < -127) {
            q = -127;
        }
        dst[k] = (int8_t)q;
    }
}

Q4_API int q4_quant_f16(void* src, void* codes, void* scales, int rows, int inner) {
    quant_f16_kernel<<<rows, 256>>>((const uint16_t*)src, (int8_t*)codes, (float*)scales, rows, inner);
    return (int)cudaGetLastError();
}

__global__ void quant_act_kernel(const float* src, int8_t* codes, float* scales, int tokens, int inner) {
    int token = blockIdx.x;
    if (token >= tokens) {
        return;
    }
    const float* row = src + token * inner;
    float peak = 0.0f;
    for (int k = threadIdx.x; k < inner; k += blockDim.x) {
        float value = fabsf(row[k]);
        if (value > peak) {
            peak = value;
        }
    }
    __shared__ float scratch[256];
    scratch[threadIdx.x] = peak;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (threadIdx.x < step && scratch[threadIdx.x + step] > scratch[threadIdx.x]) {
            scratch[threadIdx.x] = scratch[threadIdx.x + step];
        }
        __syncthreads();
    }
    float scale = scratch[0] > 0.0f ? scratch[0] / 127.0f : 0.0f;
    if (threadIdx.x == 0) {
        scales[token] = scale;
    }
    float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
    int8_t* dst = codes + token * inner;
    for (int k = threadIdx.x; k < inner; k += blockDim.x) {
        int q = (int)rintf(row[k] * inv);
        if (q > 127) {
            q = 127;
        }
        if (q < -127) {
            q = -127;
        }
        dst[k] = (int8_t)q;
    }
}

Q4_API int q4_quant_act(void* src, void* codes, void* scales, int tokens, int inner) {
    quant_act_kernel<<<tokens, 256>>>((const float*)src, (int8_t*)codes, (float*)scales, tokens, inner);
    return (int)cudaGetLastError();
}

__global__ void gemm_i8_wmma_kernel(
    const int8_t* act,
    const float* act_scales,
    const int8_t* codes,
    const float* scales,
    float* dst,
    int tokens,
    int rows,
    int inner) {
    int warp = threadIdx.x >> 5;
    int tile = blockIdx.x * (blockDim.x >> 5) + warp;
    int tiles_n = rows / 16;
    int tiles_m = tokens / 16;
    if (tile >= tiles_n * tiles_m) {
        return;
    }
    int tile_m = tile / tiles_n;
    int tile_n = tile - tile_m * tiles_n;
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, signed char, nvcuda::wmma::row_major> a_frag;
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, signed char, nvcuda::wmma::col_major> b_frag;
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, int> c_frag;
    nvcuda::wmma::fill_fragment(c_frag, 0);
    const int8_t* a_tile = act + (tile_m * 16) * inner;
    const int8_t* b_tile = codes + (tile_n * 16) * inner;
    for (int k = 0; k < inner; k += 16) {
        nvcuda::wmma::load_matrix_sync(a_frag, a_tile + k, inner);
        nvcuda::wmma::load_matrix_sync(b_frag, b_tile + k, inner);
        nvcuda::wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
    }
    __shared__ int accum[4][16 * 16];
    nvcuda::wmma::store_matrix_sync(accum[warp], c_frag, 16, nvcuda::wmma::mem_row_major);
    int lane = threadIdx.x & 31;
    for (int i = lane; i < 16 * 16; i += 32) {
        int tm = i / 16;
        int tn = i - tm * 16;
        int token = tile_m * 16 + tm;
        int row = tile_n * 16 + tn;
        dst[token * rows + row] = (float)accum[warp][i] * act_scales[token] * scales[row];
    }
}

Q4_API int q4_gemm_i8_wmma(
    void* act, void* act_scales, void* codes, void* scales, void* dst, int tokens, int rows, int inner) {
    if (tokens < 16 || rows < 16 || (tokens % 16) || (rows % 16) || (inner % 16)) {
        return 1;
    }
    int tiles = (tokens / 16) * (rows / 16);
    int warps = 4;
    int blocks = (tiles + warps - 1) / warps;
    gemm_i8_wmma_kernel<<<blocks, warps * 32>>>(
        (const int8_t*)act,
        (const float*)act_scales,
        (const int8_t*)codes,
        (const float*)scales,
        (float*)dst,
        tokens,
        rows,
        inner);
    return (int)cudaGetLastError();
}

__global__ void unpack_i4_kernel(const uint8_t* packed, int8_t* codes, int rows, int inner) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * inner;
    if (i >= total) {
        return;
    }
    codes[i] = (int8_t)nibble(packed, i);
}

Q4_API int q4_unpack_i4(void* packed, void* codes, int rows, int inner) {
    int total = rows * inner;
    unpack_i4_kernel<<<(total + 255) / 256, 256>>>((const uint8_t*)packed, (int8_t*)codes, rows, inner);
    return (int)cudaGetLastError();
}

__global__ void gemm_i4_wmma_kernel(
    const int8_t* act,
    const float* act_scales,
    const uint8_t* packed,
    const float* scales,
    float* dst,
    int tokens,
    int rows,
    int inner) {
    int warp = threadIdx.x >> 5;
    int tile = blockIdx.x * (blockDim.x >> 5) + warp;
    int tiles_n = rows / 16;
    int tiles_m = tokens / 16;
    if (tile >= tiles_n * tiles_m) {
        return;
    }
    int tile_m = tile / tiles_n;
    int tile_n = tile - tile_m * tiles_n;
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, signed char, nvcuda::wmma::row_major> a_frag;
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, signed char, nvcuda::wmma::col_major> b_frag;
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, int> c_frag;
    nvcuda::wmma::fill_fragment(c_frag, 0);
    __shared__ signed char tile_b[4][16 * 16];
    const int8_t* a_tile = act + (tile_m * 16) * inner;
    int lane = threadIdx.x & 31;
    for (int k = 0; k < inner; k += 16) {
        nvcuda::wmma::load_matrix_sync(a_frag, a_tile + k, inner);
        for (int i = lane; i < 16 * 16; i += 32) {
            int tn = i / 16;
            int tk = i - tn * 16;
            int row = tile_n * 16 + tn;
            tile_b[warp][i] = (signed char)nibble(packed + row * (inner / 2), k + tk);
        }
        __syncwarp();
        nvcuda::wmma::load_matrix_sync(b_frag, tile_b[warp], 16);
        nvcuda::wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
    }
    __shared__ int accum[4][16 * 16];
    nvcuda::wmma::store_matrix_sync(accum[warp], c_frag, 16, nvcuda::wmma::mem_row_major);
    for (int i = lane; i < 16 * 16; i += 32) {
        int tm = i / 16;
        int tn = i - tm * 16;
        int token = tile_m * 16 + tm;
        int row = tile_n * 16 + tn;
        dst[token * rows + row] = (float)accum[warp][i] * act_scales[token] * scales[row];
    }
}

Q4_API int q4_gemm_i4_wmma(
    void* act, void* act_scales, void* packed, void* scales, void* dst, int tokens, int rows, int inner) {
    if (tokens < 16 || rows < 16 || (tokens % 16) || (rows % 16) || (inner % 16)) {
        return 1;
    }
    int tiles = (tokens / 16) * (rows / 16);
    int warps = 4;
    int blocks = (tiles + warps - 1) / warps;
    gemm_i4_wmma_kernel<<<blocks, warps * 32>>>(
        (const int8_t*)act,
        (const float*)act_scales,
        (const uint8_t*)packed,
        (const float*)scales,
        (float*)dst,
        tokens,
        rows,
        inner);
    return (int)cudaGetLastError();
}

__device__ float gemv_q4k_row(const int8_t* act_q, const uint8_t* packed, int row, int inner, int lane);

__device__ void gemv_i4_row(
    const int8_t* act_q, const uint8_t* codes, int row, int inner, int lane, int* sum) {
    const uint8_t* weight = codes + row * (inner / 2);
    int local = 0;
    for (int k = lane * 8; k < inner; k += 256) {
        uint32_t packed = *(const uint32_t*)(weight + (k >> 1));
        int vals[8];
        for (int i = 0; i < 4; ++i) {
            int lo = (packed >> (8 * i)) & 15;
            int hi = (packed >> (8 * i + 4)) & 15;
            vals[i * 2] = lo >= 8 ? lo - 16 : lo;
            vals[i * 2 + 1] = hi >= 8 ? hi - 16 : hi;
        }
        int w0 = (vals[0] & 255) | ((vals[1] & 255) << 8) | ((vals[2] & 255) << 16) | ((vals[3] & 255) << 24);
        int w1 = (vals[4] & 255) | ((vals[5] & 255) << 8) | ((vals[6] & 255) << 16) | ((vals[7] & 255) << 24);
        int a0 = *(const int*)(act_q + k);
        int a1 = *(const int*)(act_q + k + 4);
        local = __dp4a(w0, a0, local);
        local = __dp4a(w1, a1, local);
    }
    *sum = local;
}

__global__ void moe_up_kernel(
    const int8_t* act_q, const float* act_scale, const uint8_t* const* images, float* up, int experts) {
    int expert = blockIdx.y;
    int row = blockIdx.x * 16 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (expert >= experts || row >= GATE_UP_ROWS) {
        return;
    }
    const uint8_t* image = images[expert];
    float total = gemv_q4k_row(act_q, image, row, HIDDEN, lane);
    total = warp_sum(total);
    if (lane == 0) {
        up[expert * GATE_UP_ROWS + row] = total * act_scale[0];
    }
}

__global__ void moe_swiglu_kernel(const float* up, float* mid, int experts) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int total = experts * EXPERT_INTER;
    if (i >= total) {
        return;
    }
    int expert = i / EXPERT_INTER;
    int lane = i - expert * EXPERT_INTER;
    const float* row = up + expert * GATE_UP_ROWS;
    float gate = row[lane];
    float value = row[EXPERT_INTER + lane];
    mid[i] = (gate / (1.0f + expf(-gate))) * value;
}

__global__ void moe_quant_mid_kernel(const float* mid, int8_t* act_q, float* act_scale, int experts) {
    int expert = blockIdx.x;
    if (expert >= experts) {
        return;
    }
    const float* src = mid + expert * EXPERT_INTER;
    float peak = 0.0f;
    for (int k = threadIdx.x; k < EXPERT_INTER; k += blockDim.x) {
        float value = fabsf(src[k]);
        if (value > peak) {
            peak = value;
        }
    }
    __shared__ float scratch[256];
    scratch[threadIdx.x] = peak;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (threadIdx.x < step && scratch[threadIdx.x + step] > scratch[threadIdx.x]) {
            scratch[threadIdx.x] = scratch[threadIdx.x + step];
        }
        __syncthreads();
    }
    float scale = scratch[0] > 0.0f ? scratch[0] / 127.0f : 0.0f;
    if (threadIdx.x == 0) {
        act_scale[expert] = scale;
    }
    float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
    int8_t* dst = act_q + expert * EXPERT_INTER;
    for (int k = threadIdx.x; k < EXPERT_INTER; k += blockDim.x) {
        int q = (int)rintf(src[k] * inv);
        if (q > 127) {
            q = 127;
        }
        if (q < -127) {
            q = -127;
        }
        dst[k] = (int8_t)q;
    }
}

__global__ void moe_down_kernel(
    const int8_t* act_q, const float* act_scale, const uint8_t* const* images, const float* route, float* partial, int experts) {
    int expert = blockIdx.y;
    int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (expert >= experts || row >= HIDDEN) {
        return;
    }
    const uint8_t* image = images[expert];
    int down_at = GATE_UP_ROWS * (HIDDEN / 256) * 144;
    const uint8_t* codes = image + down_at;
    float total = gemv_q4k_row(act_q + expert * EXPERT_INTER, codes, row, EXPERT_INTER, lane);
    total = warp_sum(total);
    if (lane == 0) {
        partial[expert * HIDDEN + row] = total * act_scale[expert] * route[expert];
    }
}

__global__ void moe_reduce_kernel(const float* partial, float* update, int experts) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= HIDDEN) {
        return;
    }
    float sum = 0.0f;
    for (int expert = 0; expert < experts; ++expert) {
        sum += partial[expert * HIDDEN + i];
    }
    update[i] = sum;
}

Q4_API int q4_moe_decode(void* mixed, void* images, void* route, void* act_q, void* act_scale, void* up, void* mid, void* mid_q, void* mid_scale, void* partial, void* update, int experts) {
    if (experts <= 0) {
        return 0;
    }
    if (experts > 8) {
        return 1;
    }
    int status = q4_quant_act(mixed, act_q, act_scale, 1, HIDDEN);
    if (status != 0) {
        return status;
    }
    moe_up_kernel<<<dim3((GATE_UP_ROWS + 15) / 16, experts), 512>>>(
        (const int8_t*)act_q, (const float*)act_scale, (const uint8_t* const*)images, (float*)up, experts);
    status = (int)cudaGetLastError();
    if (status != 0) {
        return status;
    }
    moe_swiglu_kernel<<<(experts * EXPERT_INTER + 255) / 256, 256>>>((const float*)up, (float*)mid, experts);
    status = (int)cudaGetLastError();
    if (status != 0) {
        return status;
    }
    moe_quant_mid_kernel<<<experts, 256>>>((const float*)mid, (int8_t*)mid_q, (float*)mid_scale, experts);
    status = (int)cudaGetLastError();
    if (status != 0) {
        return status;
    }
    moe_down_kernel<<<dim3((HIDDEN + 7) / 8, experts), 256>>>(
        (const int8_t*)mid_q, (const float*)mid_scale, (const uint8_t* const*)images, (const float*)route, (float*)partial, experts);
    status = (int)cudaGetLastError();
    if (status != 0) {
        return status;
    }
    moe_reduce_kernel<<<(HIDDEN + 255) / 256, 256>>>((const float*)partial, (float*)update, experts);
    return (int)cudaGetLastError();
}

static void quant_host(const float* src, int8_t* dst, float* scale, int inner) {
    float peak = 0.0f;
    for (int k = 0; k < inner; ++k) {
        float value = fabsf(src[k]);
        if (value > peak) {
            peak = value;
        }
    }
    *scale = peak > 0.0f ? peak / 127.0f : 0.0f;
    float inv = *scale > 0.0f ? 1.0f / *scale : 0.0f;
    for (int k = 0; k < inner; ++k) {
        int q = (int)rintf(src[k] * inv);
        if (q > 127) {
            q = 127;
        }
        if (q < -127) {
            q = -127;
        }
        dst[k] = (int8_t)q;
    }
}

static int nibble_i4(uint8_t packed, int high) {
    int value = high ? (packed >> 4) & 15 : packed & 15;
    return value >= 8 ? value - 16 : value;
}

static float half_host(const uint8_t* raw) {
    uint16_t bits = (uint16_t)raw[0] | ((uint16_t)raw[1] << 8);
    __half_raw packed;
    packed.x = bits;
    return __half2float(packed);
}

static void q4k_scale_min_host(const uint8_t* scales, int index, int* scale, int* mn) {
    if (index < 4) {
        *scale = scales[index] & 63;
        *mn = scales[index + 4] & 63;
        return;
    }
    *scale = (scales[index + 4] & 15) | ((scales[index - 4] >> 6) << 4);
    *mn = (scales[index + 4] >> 4) | ((scales[index] >> 6) << 4);
}

static void gemv_q4k_host(
    const int8_t* act, float act_scale, const uint8_t* packed, float* dst, int rows, int inner) {
    int supers = inner / 256;
    for (int row = 0; row < rows; ++row) {
        const uint8_t* weights = packed + row * supers * 144;
        float sum = 0.0f;
        for (int k0 = 0; k0 < inner; k0 += 32) {
            const uint8_t* block = weights + (k0 / 256) * 144;
            int scale = 0;
            int mn = 0;
            q4k_scale_min_host(block + 4, (k0 & 255) / 32, &scale, &mn);
            float d = half_host(block);
            float dmin = half_host(block + 2);
            int sum_qa = 0;
            int sum_a = 0;
            int base = k0 & 255;
            const uint8_t* qs = block + 16 + (base / 64) * 32;
            int shift = (base & 32) ? 4 : 0;
            for (int i = 0; i < 32; ++i) {
                int q = (qs[i] >> shift) & 15;
                int a = (int)act[k0 + i];
                sum_qa += q * a;
                sum_a += a;
            }
            sum += d * (float)scale * (float)sum_qa - dmin * (float)mn * (float)sum_a;
        }
        dst[row] = sum * act_scale;
    }
}

static void expert_cpu_one(const uint8_t* image, const float* mixed, float route, float* dst) {
    int8_t act_q[HIDDEN];
    float act_scale = 0.0f;
    quant_host(mixed, act_q, &act_scale, HIDDEN);
    float up[GATE_UP_ROWS];
    gemv_q4k_host(act_q, act_scale, image, up, GATE_UP_ROWS, HIDDEN);
    float mid[EXPERT_INTER];
    for (int i = 0; i < EXPERT_INTER; ++i) {
        float gate = up[i];
        mid[i] = (gate / (1.0f + expf(-gate))) * up[EXPERT_INTER + i];
    }
    int8_t mid_q[EXPERT_INTER];
    float mid_scale = 0.0f;
    quant_host(mid, mid_q, &mid_scale, EXPERT_INTER);
    int down_at = GATE_UP_ROWS * (HIDDEN / 256) * 144;
    float down[HIDDEN];
    gemv_q4k_host(mid_q, mid_scale, image + down_at, down, HIDDEN, EXPERT_INTER);
    for (int i = 0; i < HIDDEN; ++i) {
        dst[i] = down[i] * route;
    }
}

Q4_API int q4_experts_cpu(void* images, void* mixed, void* route, void* update, int experts) {
    if (experts <= 0) {
        return 0;
    }
    if (experts > 8 || images == nullptr || mixed == nullptr || route == nullptr || update == nullptr) {
        return 1;
    }
    const uint8_t* const* host_images = (const uint8_t* const*)images;
    const float* hidden = (const float*)mixed;
    const float* weights = (const float*)route;
    float* out = (float*)update;
    for (int i = 0; i < HIDDEN; ++i) {
        out[i] = 0.0f;
    }
    std::vector<std::thread> workers;
    std::vector<float> partial((size_t)experts * HIDDEN);
    workers.reserve((size_t)experts);
    for (int expert = 0; expert < experts; ++expert) {
        workers.emplace_back(expert_cpu_one, host_images[expert], hidden, weights[expert], partial.data() + expert * HIDDEN);
    }
    for (std::thread& worker : workers) {
        worker.join();
    }
    for (int expert = 0; expert < experts; ++expert) {
        const float* row = partial.data() + expert * HIDDEN;
        for (int i = 0; i < HIDDEN; ++i) {
            out[i] += row[i];
        }
    }
    return 0;
}

__global__ void gemv_i8_dp4a_kernel(
    const float* act, const int8_t* codes, const float* scales, float* dst, int rows, int inner) {
    __shared__ int8_t act_q[STREAM];
    __shared__ float act_scale;
    float peak = 0.0f;
    for (int k = threadIdx.x; k < inner; k += blockDim.x) {
        float value = fabsf(act[k]);
        if (value > peak) {
            peak = value;
        }
    }
    __shared__ float scratch[256];
    scratch[threadIdx.x] = peak;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (threadIdx.x < step && scratch[threadIdx.x + step] > scratch[threadIdx.x]) {
            scratch[threadIdx.x] = scratch[threadIdx.x + step];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        act_scale = scratch[0] > 0.0f ? scratch[0] / 127.0f : 0.0f;
    }
    __syncthreads();
    float inv = act_scale > 0.0f ? 1.0f / act_scale : 0.0f;
    for (int k = threadIdx.x; k < inner; k += blockDim.x) {
        int q = (int)rintf(act[k] * inv);
        if (q > 127) {
            q = 127;
        }
        if (q < -127) {
            q = -127;
        }
        act_q[k] = (int8_t)q;
    }
    __syncthreads();
    int row = blockIdx.x * GEMV_ROWS + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= rows) {
        return;
    }
    const int8_t* weight = codes + row * inner;
    int sum = 0;
    for (int k = lane * 4; k < inner; k += 128) {
        int w = *(const int*)(weight + k);
        int a = *(const int*)(act_q + k);
        sum = __dp4a(w, a, sum);
    }
    float total = (float)sum;
    total = warp_sum(total);
    if (lane == 0) {
        dst[row] = total * scales[row] * act_scale;
    }
}

Q4_API int q4_gemv_i8_dp4a(void* act, void* codes, void* scales, void* dst, int rows, int inner) {
    if ((inner & 127) != 0 || inner > STREAM) {
        return q4_gemv_i8(act, codes, scales, dst, rows, inner);
    }
    int blocks = (rows + GEMV_ROWS - 1) / GEMV_ROWS;
    gemv_i8_dp4a_kernel<<<blocks, GEMV_ROWS * 32>>>(
        (const float*)act, (const int8_t*)codes, (const float*)scales, (float*)dst, rows, inner);
    return (int)cudaGetLastError();
}

__global__ void gemv_i8_q_kernel(
    const int8_t* act_q, const float* act_scale, const int8_t* codes, const float* scales, float* dst, int rows, int inner) {
    int row = blockIdx.x * GEMV_ROWS + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= rows) {
        return;
    }
    const int8_t* weight = codes + row * inner;
    int sum = 0;
    for (int k = lane * 4; k < inner; k += 128) {
        int w = *(const int*)(weight + k);
        int a = *(const int*)(act_q + k);
        sum = __dp4a(w, a, sum);
    }
    float total = (float)sum;
    total = warp_sum(total);
    if (lane == 0) {
        dst[row] = total * scales[row] * act_scale[0];
    }
}

Q4_API int q4_gemv_i8_q(void* act_q, void* act_scale, void* codes, void* scales, void* dst, int rows, int inner) {
    if ((inner & 127) != 0 || inner > STREAM) {
        return 1;
    }
    int blocks = (rows + GEMV_ROWS - 1) / GEMV_ROWS;
    gemv_i8_q_kernel<<<blocks, GEMV_ROWS * 32>>>(
        (const int8_t*)act_q, (const float*)act_scale, (const int8_t*)codes, (const float*)scales, (float*)dst, rows, inner);
    return (int)cudaGetLastError();
}

__global__ void gemv_i4_dp4a_kernel(
    const float* act, const uint8_t* codes, const float* scales, float* dst, int rows, int inner) {
    __shared__ int8_t act_q[STREAM];
    __shared__ float act_scale;
    float peak = 0.0f;
    for (int k = threadIdx.x; k < inner; k += blockDim.x) {
        float value = fabsf(act[k]);
        if (value > peak) {
            peak = value;
        }
    }
    __shared__ float scratch[256];
    scratch[threadIdx.x] = peak;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (threadIdx.x < step && scratch[threadIdx.x + step] > scratch[threadIdx.x]) {
            scratch[threadIdx.x] = scratch[threadIdx.x + step];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        act_scale = scratch[0] > 0.0f ? scratch[0] / 127.0f : 0.0f;
    }
    __syncthreads();
    float inv = act_scale > 0.0f ? 1.0f / act_scale : 0.0f;
    for (int k = threadIdx.x; k < inner; k += blockDim.x) {
        int q = (int)rintf(act[k] * inv);
        if (q > 127) {
            q = 127;
        }
        if (q < -127) {
            q = -127;
        }
        act_q[k] = (int8_t)q;
    }
    __syncthreads();
    int row = blockIdx.x * GEMV_ROWS + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= rows) {
        return;
    }
    const uint8_t* weight = codes + row * (inner / 2);
    int sum = 0;
    for (int k = lane * 8; k < inner; k += 256) {
        uint32_t packed = *(const uint32_t*)(weight + (k >> 1));
        int vals[8];
        for (int i = 0; i < 4; ++i) {
            int lo = (packed >> (8 * i)) & 15;
            int hi = (packed >> (8 * i + 4)) & 15;
            vals[i * 2] = lo >= 8 ? lo - 16 : lo;
            vals[i * 2 + 1] = hi >= 8 ? hi - 16 : hi;
        }
        int w0 = (vals[0] & 255) | ((vals[1] & 255) << 8) | ((vals[2] & 255) << 16) | ((vals[3] & 255) << 24);
        int w1 = (vals[4] & 255) | ((vals[5] & 255) << 8) | ((vals[6] & 255) << 16) | ((vals[7] & 255) << 24);
        int a0 = *(const int*)(act_q + k);
        int a1 = *(const int*)(act_q + k + 4);
        sum = __dp4a(w0, a0, sum);
        sum = __dp4a(w1, a1, sum);
    }
    float total = (float)sum;
    total = warp_sum(total);
    if (lane == 0) {
        dst[row] = total * scales[row] * act_scale;
    }
}

Q4_API int q4_gemv_i4_dp4a(void* act, void* codes, void* scales, void* dst, int rows, int inner) {
    if ((inner & 255) != 0 || inner > STREAM) {
        return q4_gemv_i4(act, codes, scales, dst, rows, inner);
    }
    int blocks = (rows + GEMV_ROWS - 1) / GEMV_ROWS;
    gemv_i4_dp4a_kernel<<<blocks, GEMV_ROWS * 32>>>(
        (const float*)act, (const uint8_t*)codes, (const float*)scales, (float*)dst, rows, inner);
    return (int)cudaGetLastError();
}

__global__ void gather_expert_kernel(
    const float* src,
    const int* ids,
    const float* weights,
    int expert,
    float* dst,
    int* index,
    float* scales,
    int* count,
    int tokens,
    int width) {
    int item = blockIdx.x;
    int total = tokens * 8;
    if (item >= total) {
        return;
    }
    __shared__ int slot;
    if (threadIdx.x == 0) {
        slot = ids[item] == expert ? atomicAdd(count, 1) : -1;
        if (slot >= 0) {
            index[slot] = item / 8;
            scales[slot] = weights[item];
        }
    }
    __syncthreads();
    if (slot < 0) {
        return;
    }
    int token = item / 8;
    const float* from = src + token * width;
    float* to = dst + slot * width;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        to[i] = from[i];
    }
}

__global__ void moe_hist_kernel(const int* ids, int* counts, int items) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < items) {
        atomicAdd(counts + ids[i], 1);
    }
}

Q4_API int q4_moe_hist(void* ids, void* counts, int tokens) {
    cudaMemset(counts, 0, 256 * sizeof(int));
    int items = tokens * 8;
    moe_hist_kernel<<<(items + 255) / 256, 256>>>((const int*)ids, (int*)counts, items);
    return (int)cudaGetLastError();
}

__global__ void moe_pack_kernel(
    const float* src,
    const int* ids,
    const float* weights,
    const int* offsets,
    int* cursor,
    float* packed,
    int* index,
    float* scales,
    int tokens,
    int width) {
    int item = blockIdx.x;
    int total = tokens * 8;
    if (item >= total) {
        return;
    }
    __shared__ int slot;
    __shared__ int expert;
    if (threadIdx.x == 0) {
        expert = ids[item];
        slot = atomicAdd(cursor + expert, 1);
        int dest = offsets[expert] + slot;
        index[dest] = item / 8;
        scales[dest] = weights[item];
    }
    __syncthreads();
    int dest = offsets[expert] + slot;
    const float* from = src + (item / 8) * width;
    float* to = packed + dest * width;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        to[i] = from[i];
    }
}

Q4_API int q4_moe_pack(
    void* src,
    void* ids,
    void* weights,
    void* offsets,
    void* cursor,
    void* packed,
    void* index,
    void* scales,
    int tokens,
    int width) {
    cudaMemset(cursor, 0, 256 * sizeof(int));
    moe_pack_kernel<<<tokens * 8, 256>>>(
        (const float*)src,
        (const int*)ids,
        (const float*)weights,
        (const int*)offsets,
        (int*)cursor,
        (float*)packed,
        (int*)index,
        (float*)scales,
        tokens,
        width);
    return (int)cudaGetLastError();
}

Q4_API int q4_gather_expert(
    void* src,
    void* ids,
    void* weights,
    int expert,
    void* dst,
    void* index,
    void* scales,
    void* count,
    int tokens,
    int width) {
    cudaMemset(count, 0, sizeof(int));
    gather_expert_kernel<<<tokens * 8, 256>>>(
        (const float*)src,
        (const int*)ids,
        (const float*)weights,
        expert,
        (float*)dst,
        (int*)index,
        (float*)scales,
        (int*)count,
        tokens,
        width);
    return (int)cudaGetLastError();
}

__global__ void shared_swiglu_i8_kernel(const float* gate, const float* up, float* mid) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= EXPERT_INTER) {
        return;
    }
    float value = gate[i];
    mid[i] = (value / (1.0f + expf(-value))) * up[i];
}

Q4_API int q4_shared_decode(
    void* mixed,
    void* gate_codes,
    void* gate_scales,
    void* up_codes,
    void* up_scales,
    void* down_codes,
    void* down_scales,
    void* gate_weight,
    void* gate_weight_scales,
    void* gate,
    void* up,
    void* mid,
    void* down,
    void* update) {
    int status = q4_gemv_i8_dp4a(mixed, gate_codes, gate_scales, gate, EXPERT_INTER, HIDDEN);
    if (status != 0) {
        return status;
    }
    status = q4_gemv_i8_dp4a(mixed, up_codes, up_scales, up, EXPERT_INTER, HIDDEN);
    if (status != 0) {
        return status;
    }
    shared_swiglu_i8_kernel<<<(EXPERT_INTER + 255) / 256, 256>>>((const float*)gate, (const float*)up, (float*)mid);
    status = (int)cudaGetLastError();
    if (status != 0) {
        return status;
    }
    status = q4_gemv_i8_dp4a(mid, down_codes, down_scales, down, HIDDEN, EXPERT_INTER);
    if (status != 0) {
        return status;
    }
    return q4_shared_i8(mixed, gate_weight, gate_weight_scales, down, update);
}

__device__ float q4k_half(const uint8_t* raw) {
    uint16_t bits = (uint16_t)raw[0] | ((uint16_t)raw[1] << 8);
    return half_at(&bits, 0);
}

__device__ void q4k_scale_min(const uint8_t* scales, int index, int* scale, int* mn) {
    if (index < 4) {
        *scale = scales[index] & 63;
        *mn = scales[index + 4] & 63;
        return;
    }
    *scale = (scales[index + 4] & 15) | ((scales[index - 4] >> 6) << 4);
    *mn = (scales[index + 4] >> 4) | ((scales[index] >> 6) << 4);
}

__device__ int q4k_code(const uint8_t* qs, int lane) {
    int group = lane / 64;
    int local = lane - group * 64;
    uint8_t packed = qs[group * 32 + (local & 31)];
    return local < 32 ? (packed & 15) : (packed >> 4);
}

__device__ float q4k_weight(const uint8_t* block, int lane) {
    int scale = 0;
    int mn = 0;
    q4k_scale_min(block + 4, lane / 32, &scale, &mn);
    float d = q4k_half(block);
    float dmin = q4k_half(block + 2);
    return d * (float)scale * (float)q4k_code(block + 16, lane) - dmin * (float)mn;
}

__device__ float gemv_q4k_row(const int8_t* act_q, const uint8_t* packed, int row, int inner, int lane) {
    const uint8_t* weights = packed + row * (inner / 256) * 144;
    float sum = 0.0f;
    int blocks = inner / 32;
    for (int tile = lane; tile < blocks; tile += 32) {
        int k0 = tile * 32;
        const uint8_t* block = weights + (k0 / 256) * 144;
        int scale = 0;
        int mn = 0;
        q4k_scale_min(block + 4, (k0 & 255) / 32, &scale, &mn);
        float d = q4k_half(block);
        float dmin = q4k_half(block + 2);
        int sum_qa = 0;
        int sum_a = 0;
        int base = k0 & 255;
        const uint32_t* qs = (const uint32_t*)(block + 16 + (base / 64) * 32);
        int shift = (base & 32) ? 4 : 0;
        for (int i = 0; i < 8; ++i) {
            uint32_t packed_q = qs[i];
            int q0 = (packed_q >> shift) & 15;
            int q1 = (packed_q >> (8 + shift)) & 15;
            int q2 = (packed_q >> (16 + shift)) & 15;
            int q3 = (packed_q >> (24 + shift)) & 15;
            int w = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
            int a = *(const int*)(act_q + k0 + i * 4);
            sum_qa = __dp4a(w, a, sum_qa);
            sum_a = __dp4a(0x01010101, a, sum_a);
        }
        sum += d * (float)scale * (float)sum_qa - dmin * (float)mn * (float)sum_a;
    }
    return sum;
}

__global__ void gemv_q4k_kernel(const float* act, const uint8_t* packed, float* dst, int rows, int inner) {
    __shared__ float act_s[STREAM];
    for (int k = threadIdx.x; k < inner; k += blockDim.x) {
        act_s[k] = act[k];
    }
    __syncthreads();
    int row = blockIdx.x * GEMV_ROWS + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= rows) {
        return;
    }
    const uint8_t* weights = packed + row * (inner / 256) * 144;
    float sum = 0.0f;
    int tiles = inner / 32;
    for (int tile = lane; tile < tiles; tile += 32) {
        int k0 = tile * 32;
        const uint8_t* block = weights + (k0 / 256) * 144;
        int scale = 0;
        int mn = 0;
        q4k_scale_min(block + 4, (k0 & 255) / 32, &scale, &mn);
        float d = q4k_half(block);
        float dmin = q4k_half(block + 2);
        float sum_qa = 0.0f;
        float sum_a = 0.0f;
        int base = k0 & 255;
        const uint32_t* qs = (const uint32_t*)(block + 16 + (base / 64) * 32);
        int shift = (base & 32) ? 4 : 0;
        for (int i = 0; i < 8; ++i) {
            uint32_t packed_q = qs[i];
            float a0 = act_s[k0 + i * 4];
            float a1 = act_s[k0 + i * 4 + 1];
            float a2 = act_s[k0 + i * 4 + 2];
            float a3 = act_s[k0 + i * 4 + 3];
            sum_qa += (float)((packed_q >> shift) & 15) * a0;
            sum_qa += (float)((packed_q >> (8 + shift)) & 15) * a1;
            sum_qa += (float)((packed_q >> (16 + shift)) & 15) * a2;
            sum_qa += (float)((packed_q >> (24 + shift)) & 15) * a3;
            sum_a += a0 + a1 + a2 + a3;
        }
        sum += d * (float)scale * sum_qa - dmin * (float)mn * sum_a;
    }
    sum = warp_sum(sum);
    if (lane == 0) {
        dst[row] = sum;
    }
}

Q4_API int q4_gemv_q4k(void* act, void* packed, void* dst, int rows, int inner) {
    if ((inner & 255) != 0 || inner > STREAM) {
        return 1;
    }
    int blocks = (rows + GEMV_ROWS - 1) / GEMV_ROWS;
    gemv_q4k_kernel<<<blocks, GEMV_ROWS * 32>>>((const float*)act, (const uint8_t*)packed, (float*)dst, rows, inner);
    return (int)cudaGetLastError();
}

__device__ void q4k_tile(const uint8_t* block, int base, float* out) {
    int scale = 0;
    int mn = 0;
    q4k_scale_min(block + 4, base / 32, &scale, &mn);
    float d = q4k_half(block);
    float dmin = q4k_half(block + 2);
    const uint32_t* qs = (const uint32_t*)(block + 16 + (base / 64) * 32);
    int shift = (base & 32) ? 4 : 0;
    float step = d * (float)scale;
    float offset = dmin * (float)mn;
    for (int i = 0; i < 8; ++i) {
        uint32_t packed_q = qs[i];
        out[i * 4] = step * (float)((packed_q >> shift) & 15) - offset;
        out[i * 4 + 1] = step * (float)((packed_q >> (8 + shift)) & 15) - offset;
        out[i * 4 + 2] = step * (float)((packed_q >> (16 + shift)) & 15) - offset;
        out[i * 4 + 3] = step * (float)((packed_q >> (24 + shift)) & 15) - offset;
    }
}

__global__ void unpack_q4k_kernel(const uint8_t* packed, int8_t* codes, float* scales, int rows, int inner) {
    int row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    const uint8_t* weights = packed + row * (inner / 256) * 144;
    __shared__ float values[HIDDEN];
    __shared__ float scratch[256];
    float peak = 0.0f;
    float tile[32];
    for (int k0 = threadIdx.x * 32; k0 < inner; k0 += blockDim.x * 32) {
        q4k_tile(weights + (k0 / 256) * 144, k0 & 255, tile);
        for (int i = 0; i < 32; ++i) {
            values[k0 + i] = tile[i];
            float mag = fabsf(tile[i]);
            if (mag > peak) {
                peak = mag;
            }
        }
    }
    scratch[threadIdx.x] = peak;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (threadIdx.x < step && scratch[threadIdx.x + step] > scratch[threadIdx.x]) {
            scratch[threadIdx.x] = scratch[threadIdx.x + step];
        }
        __syncthreads();
    }
    float scale = scratch[0] > 0.0f ? scratch[0] / 127.0f : 0.0f;
    if (threadIdx.x == 0) {
        scales[row] = scale;
    }
    float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
    int8_t* dst = codes + row * inner;
    for (int k = threadIdx.x; k < inner; k += blockDim.x) {
        int q = (int)rintf(values[k] * inv);
        if (q > 127) {
            q = 127;
        }
        if (q < -127) {
            q = -127;
        }
        dst[k] = (int8_t)q;
    }
}

Q4_API int q4_unpack_q4k(void* packed, void* codes, void* scales, int rows, int inner) {
    if ((inner & 255) != 0 || inner > HIDDEN) {
        return 1;
    }
    unpack_q4k_kernel<<<rows, 256>>>((const uint8_t*)packed, (int8_t*)codes, (float*)scales, rows, inner);
    return (int)cudaGetLastError();
}


__device__ float q8_half(const uint8_t* raw) {
    uint16_t bits = (uint16_t)raw[0] | ((uint16_t)raw[1] << 8);
    return half_at(&bits, 0);
}

__device__ float q8_weight(const uint8_t* row, int k) {
    const uint8_t* block = row + (k / 32) * 34;
    return q8_half(block) * (float)((const int8_t*)(block + 2))[k & 31];
}

__global__ void gemv_q8_kernel(const float* act, const uint8_t* packed, float* dst, int rows, int inner) {
    __shared__ float act_s[STREAM];
    for (int k = threadIdx.x; k < inner; k += blockDim.x) {
        act_s[k] = act[k];
    }
    __syncthreads();
    int row = blockIdx.x * GEMV_ROWS + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= rows) {
        return;
    }
    const uint8_t* weights = packed + row * (inner / 32) * 34;
    float sum = 0.0f;
    int tiles = inner / 32;
    for (int tile = lane; tile < tiles; tile += 32) {
        const uint8_t* block = weights + tile * 34;
        float d = q8_half(block);
        const int8_t* qs = (const int8_t*)(block + 2);
        int k0 = tile * 32;
        for (int i = 0; i < 32; ++i) {
            sum += d * (float)qs[i] * act_s[k0 + i];
        }
    }
    sum = warp_sum(sum);
    if (lane == 0) {
        dst[row] = sum;
    }
}

Q4_API int q4_gemv_q8_0(void* act, void* packed, void* dst, int rows, int inner) {
    if ((inner & 31) != 0 || inner > STREAM) {
        return 1;
    }
    int blocks = (rows + GEMV_ROWS - 1) / GEMV_ROWS;
    gemv_q8_kernel<<<blocks, GEMV_ROWS * 32>>>((const float*)act, (const uint8_t*)packed, (float*)dst, rows, inner);
    return (int)cudaGetLastError();
}

__global__ void gemv_q8_dp4a_kernel(const float* act, const uint8_t* packed, float* dst, int rows, int inner) {
    __shared__ int8_t act_q[STREAM];
    __shared__ float act_scale;
    float peak = 0.0f;
    for (int k = threadIdx.x; k < inner; k += blockDim.x) {
        float value = fabsf(act[k]);
        if (value > peak) {
            peak = value;
        }
    }
    __shared__ float scratch[256];
    scratch[threadIdx.x] = peak;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (threadIdx.x < step && scratch[threadIdx.x + step] > scratch[threadIdx.x]) {
            scratch[threadIdx.x] = scratch[threadIdx.x + step];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        act_scale = scratch[0] > 0.0f ? scratch[0] / 127.0f : 0.0f;
    }
    __syncthreads();
    float inv = act_scale > 0.0f ? 1.0f / act_scale : 0.0f;
    for (int k = threadIdx.x; k < inner; k += blockDim.x) {
        int q = (int)rintf(act[k] * inv);
        if (q > 127) {
            q = 127;
        }
        if (q < -127) {
            q = -127;
        }
        act_q[k] = (int8_t)q;
    }
    __syncthreads();
    int row = blockIdx.x * GEMV_ROWS + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= rows) {
        return;
    }
    const uint8_t* weights = packed + row * (inner / 32) * 34;
    float sum = 0.0f;
    for (int block = lane; block < inner / 32; block += 32) {
        const uint8_t* tile = weights + block * 34;
        int codes[8];
        for (int i = 0; i < 8; ++i) {
            codes[i] = (tile[2 + i * 4] & 255) | ((tile[3 + i * 4] & 255) << 8) | ((tile[4 + i * 4] & 255) << 16) |
                ((tile[5 + i * 4] & 255) << 24);
        }
        int local = 0;
        for (int i = 0; i < 8; ++i) {
            local = __dp4a(codes[i], *(const int*)(act_q + block * 32 + i * 4), local);
        }
        sum += q8_half(tile) * (float)local;
    }
    sum = warp_sum(sum);
    if (lane == 0) {
        dst[row] = sum * act_scale;
    }
}

Q4_API int q4_gemv_q8_0_dp4a(void* act, void* packed, void* dst, int rows, int inner) {
    if ((inner & 127) != 0 || inner > STREAM) {
        return q4_gemv_q8_0(act, packed, dst, rows, inner);
    }
    int blocks = (rows + GEMV_ROWS - 1) / GEMV_ROWS;
    gemv_q8_dp4a_kernel<<<blocks, GEMV_ROWS * 32>>>((const float*)act, (const uint8_t*)packed, (float*)dst, rows, inner);
    return (int)cudaGetLastError();
}

__global__ void gemv_q8_q_kernel(
    const int8_t* act_q, const float* act_scale, const uint8_t* packed, float* dst, int rows, int inner) {
    int row = blockIdx.x * GEMV_ROWS + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= rows) {
        return;
    }
    const uint8_t* weights = packed + row * (inner / 32) * 34;
    float sum = 0.0f;
    for (int block = lane; block < inner / 32; block += 32) {
        const uint8_t* tile = weights + block * 34;
        int codes[8];
        for (int i = 0; i < 8; ++i) {
            codes[i] = (tile[2 + i * 4] & 255) | ((tile[3 + i * 4] & 255) << 8) | ((tile[4 + i * 4] & 255) << 16) |
                ((tile[5 + i * 4] & 255) << 24);
        }
        int local = 0;
        for (int i = 0; i < 8; ++i) {
            local = __dp4a(codes[i], *(const int*)(act_q + block * 32 + i * 4), local);
        }
        sum += q8_half(tile) * (float)local;
    }
    sum = warp_sum(sum);
    if (lane == 0) {
        dst[row] = sum * act_scale[0];
    }
}

Q4_API int q4_gemv_q8_0_q(void* act_q, void* act_scale, void* packed, void* dst, int rows, int inner) {
    if ((inner & 127) != 0 || inner > STREAM) {
        return 1;
    }
    int blocks = (rows + GEMV_ROWS - 1) / GEMV_ROWS;
    gemv_q8_q_kernel<<<blocks, GEMV_ROWS * 32>>>(
        (const int8_t*)act_q, (const float*)act_scale, (const uint8_t*)packed, (float*)dst, rows, inner);
    return (int)cudaGetLastError();
}

__global__ void unpack_q8_kernel(const uint8_t* packed, int8_t* codes, float* scales, int rows, int inner) {
    int row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    const uint8_t* weights = packed + row * (inner / 32) * 34;
    float peak = 0.0f;
    for (int k = threadIdx.x; k < inner; k += blockDim.x) {
        float mag = fabsf(q8_weight(weights, k));
        if (mag > peak) {
            peak = mag;
        }
    }
    __shared__ float scratch[256];
    scratch[threadIdx.x] = peak;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (threadIdx.x < step && scratch[threadIdx.x + step] > scratch[threadIdx.x]) {
            scratch[threadIdx.x] = scratch[threadIdx.x + step];
        }
        __syncthreads();
    }
    float scale = scratch[0] > 0.0f ? scratch[0] / 127.0f : 0.0f;
    if (threadIdx.x == 0) {
        scales[row] = scale;
    }
    float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
    int8_t* dst = codes + row * inner;
    for (int k = threadIdx.x; k < inner; k += blockDim.x) {
        int q = (int)rintf(q8_weight(weights, k) * inv);
        if (q > 127) {
            q = 127;
        }
        if (q < -127) {
            q = -127;
        }
        dst[k] = (int8_t)q;
    }
}

Q4_API int q4_unpack_q8_0(void* packed, void* codes, void* scales, int rows, int inner) {
    if ((inner & 31) != 0 || inner > STREAM) {
        return 1;
    }
    unpack_q8_kernel<<<rows, 256>>>((const uint8_t*)packed, (int8_t*)codes, (float*)scales, rows, inner);
    return (int)cudaGetLastError();
}

__global__ void gemm_q8_kernel(const float* act, const uint8_t* packed, float* dst, int tokens, int rows, int inner) {
    __shared__ float tile_a[GEMM_TM][GEMM_TK];
    __shared__ float tile_b[GEMM_TN][GEMM_TK];
    int token = blockIdx.y * GEMM_TM + (threadIdx.x / GEMM_TN);
    int row = blockIdx.x * GEMM_TN + (threadIdx.x % GEMM_TN);
    float sum = 0.0f;
    for (int k0 = 0; k0 < inner; k0 += GEMM_TK) {
        for (int i = threadIdx.x; i < GEMM_TM * GEMM_TK; i += blockDim.x) {
            int tm = i / GEMM_TK;
            int tk = i - tm * GEMM_TK;
            int t = blockIdx.y * GEMM_TM + tm;
            int k = k0 + tk;
            tile_a[tm][tk] = (t < tokens && k < inner) ? act[t * inner + k] : 0.0f;
        }
        for (int i = threadIdx.x; i < GEMM_TN * GEMM_TK; i += blockDim.x) {
            int tn = i / GEMM_TK;
            int tk = i - tn * GEMM_TK;
            int r = blockIdx.x * GEMM_TN + tn;
            int k = k0 + tk;
            tile_b[tn][tk] = (r < rows && k < inner) ? q8_weight(packed + r * (inner / 32) * 34, k) : 0.0f;
        }
        __syncthreads();
        if (token < tokens && row < rows) {
            int span = inner - k0;
            if (span > GEMM_TK) {
                span = GEMM_TK;
            }
            int tm = threadIdx.x / GEMM_TN;
            int tn = threadIdx.x % GEMM_TN;
            for (int k = 0; k < span; ++k) {
                sum += tile_a[tm][k] * tile_b[tn][k];
            }
        }
        __syncthreads();
    }
    if (token < tokens && row < rows) {
        dst[token * rows + row] = sum;
    }
}

Q4_API int q4_gemm_q8_0(void* act, void* packed, void* dst, int tokens, int rows, int inner) {
    if ((inner & 31) != 0) {
        return 1;
    }
    dim3 grid((rows + GEMM_TN - 1) / GEMM_TN, (tokens + GEMM_TM - 1) / GEMM_TM);
    gemm_q8_kernel<<<grid, GEMM_TM * GEMM_TN>>>((const float*)act, (const uint8_t*)packed, (float*)dst, tokens, rows, inner);
    return (int)cudaGetLastError();
}

__global__ void quant_f16_q8_kernel(const uint16_t* weight, uint8_t* packed, int rows, int inner) {
    int row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    uint8_t* dst = packed + row * (inner / 32) * 34;
    for (int block = threadIdx.x; block < inner / 32; block += blockDim.x) {
        float peak = 0.0f;
        float values[32];
        for (int i = 0; i < 32; ++i) {
            values[i] = half_at(weight, row * inner + block * 32 + i);
            float mag = fabsf(values[i]);
            if (mag > peak) {
                peak = mag;
            }
        }
        float scale = peak > 0.0f ? peak / 127.0f : 0.0f;
        uint16_t bits = 0;
        // store fp16 scale via float conversion
        __half half = __float2half(scale);
        bits = *(uint16_t*)&half;
        uint8_t* tile = dst + block * 34;
        tile[0] = (uint8_t)(bits & 255);
        tile[1] = (uint8_t)(bits >> 8);
        float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
        for (int i = 0; i < 32; ++i) {
            int q = (int)rintf(values[i] * inv);
            if (q > 127) {
                q = 127;
            }
            if (q < -127) {
                q = -127;
            }
            tile[2 + i] = (uint8_t)(int8_t)q;
        }
    }
}

Q4_API int q4_quant_f16_q8_0(void* src, void* packed, int rows, int inner) {
    if ((inner & 31) != 0) {
        return 1;
    }
    quant_f16_q8_kernel<<<rows, 256>>>((const uint16_t*)src, (uint8_t*)packed, rows, inner);
    return (int)cudaGetLastError();
}

__global__ void shared_q8_kernel(const float* hidden, const uint8_t* packed, const float* down, float* acc) {
    float dot = 0.0f;
    for (int i = threadIdx.x; i < HIDDEN; i += blockDim.x) {
        dot += hidden[i] * q8_weight(packed, i);
    }
    __shared__ float scratch[256];
    scratch[threadIdx.x] = dot;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (threadIdx.x < step) {
            scratch[threadIdx.x] += scratch[threadIdx.x + step];
        }
        __syncthreads();
    }
    float scale = 1.0f / (1.0f + expf(-scratch[0]));
    for (int i = threadIdx.x; i < HIDDEN; i += blockDim.x) {
        acc[i] += scale * down[i];
    }
}

Q4_API int q4_shared_q8_0(void* hidden, void* packed, void* down, void* acc) {
    shared_q8_kernel<<<1, 256>>>((const float*)hidden, (const uint8_t*)packed, (const float*)down, (float*)acc);
    return (int)cudaGetLastError();
}

__global__ void shared_rows_q8_kernel(
    const float* hidden, const uint8_t* packed, const float* down, float* acc, int tokens) {
    int token = blockIdx.x;
    if (token >= tokens) {
        return;
    }
    const float* row = hidden + token * HIDDEN;
    float* out = acc + token * HIDDEN;
    const float* src = down + token * HIDDEN;
    float dot = 0.0f;
    for (int i = threadIdx.x; i < HIDDEN; i += blockDim.x) {
        dot += row[i] * q8_weight(packed, i);
    }
    __shared__ float scratch[256];
    scratch[threadIdx.x] = dot;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (threadIdx.x < step) {
            scratch[threadIdx.x] += scratch[threadIdx.x + step];
        }
        __syncthreads();
    }
    float scale = 1.0f / (1.0f + expf(-scratch[0]));
    for (int i = threadIdx.x; i < HIDDEN; i += blockDim.x) {
        out[i] += scale * src[i];
    }
}

Q4_API int q4_shared_rows_q8_0(void* hidden, void* packed, void* down, void* acc, int tokens) {
    shared_rows_q8_kernel<<<tokens, 256>>>(
        (const float*)hidden, (const uint8_t*)packed, (const float*)down, (float*)acc, tokens);
    return (int)cudaGetLastError();
}

__global__ void compact_q8_kernel(const uint8_t* packed, int8_t* codes, uint16_t* scales, int rows, int inner) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int blocks = inner / 32;
    int total = rows * blocks;
    if (i >= total) {
        return;
    }
    int row = i / blocks;
    int block = i - row * blocks;
    const uint8_t* tile = packed + (row * blocks + block) * 34;
    scales[row * blocks + block] = (uint16_t)tile[0] | ((uint16_t)tile[1] << 8);
    int8_t* dst = codes + row * inner + block * 32;
    for (int k = 0; k < 32; ++k) {
        dst[k] = (int8_t)tile[2 + k];
    }
}

Q4_API int q4_compact_q8_0(void* packed, void* codes, void* scales, int rows, int inner) {
    if ((inner & 31) != 0) {
        return 1;
    }
    int total = rows * (inner / 32);
    compact_q8_kernel<<<(total + 255) / 256, 256>>>(
        (const uint8_t*)packed, (int8_t*)codes, (uint16_t*)scales, rows, inner);
    return (int)cudaGetLastError();
}

__global__ void gemm_q8_wmma_kernel(
    const int8_t* act,
    const float* act_scales,
    const int8_t* codes,
    const uint16_t* scales,
    float* dst,
    int tokens,
    int rows,
    int inner) {
    int warp = threadIdx.x >> 5;
    int tile = blockIdx.x * (blockDim.x >> 5) + warp;
    int tiles_n = rows / 16;
    int tiles_m = tokens / 16;
    if (tile >= tiles_n * tiles_m) {
        return;
    }
    int tile_m = tile / tiles_n;
    int tile_n = tile - tile_m * tiles_n;
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, signed char, nvcuda::wmma::row_major> a_frag;
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, signed char, nvcuda::wmma::col_major> b_frag;
    const int8_t* a_tile = act + (tile_m * 16) * inner;
    const int8_t* b_tile = codes + (tile_n * 16) * inner;
    int lane = threadIdx.x & 31;
    __shared__ int accum[4][16 * 16];
    float held[8];
    for (int i = 0; i < 8; ++i) {
        held[i] = 0.0f;
    }
    int blocks = inner / 32;
    for (int block = 0; block < blocks; ++block) {
        nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, int> c_frag;
        nvcuda::wmma::fill_fragment(c_frag, 0);
        int k = block * 32;
        nvcuda::wmma::load_matrix_sync(a_frag, a_tile + k, inner);
        nvcuda::wmma::load_matrix_sync(b_frag, b_tile + k, inner);
        nvcuda::wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        nvcuda::wmma::load_matrix_sync(a_frag, a_tile + k + 16, inner);
        nvcuda::wmma::load_matrix_sync(b_frag, b_tile + k + 16, inner);
        nvcuda::wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        nvcuda::wmma::store_matrix_sync(accum[warp], c_frag, 16, nvcuda::wmma::mem_row_major);
        for (int i = lane; i < 16 * 16; i += 32) {
            int tn = i - (i / 16) * 16;
            int row = tile_n * 16 + tn;
            float scale = half_at(scales, row * blocks + block);
            held[i / 32] += (float)accum[warp][i] * scale;
        }
    }
    for (int i = lane; i < 16 * 16; i += 32) {
        int tm = i / 16;
        int tn = i - tm * 16;
        int token = tile_m * 16 + tm;
        int row = tile_n * 16 + tn;
        dst[token * rows + row] = held[i / 32] * act_scales[token];
    }
}

Q4_API int q4_gemm_q8_wmma(
    void* act, void* act_scales, void* codes, void* scales, void* dst, int tokens, int rows, int inner) {
    if (tokens < 16 || rows < 16 || (tokens % 16) || (rows % 16) || (inner % 32)) {
        return 1;
    }
    int tiles = (tokens / 16) * (rows / 16);
    int warps = 4;
    int blocks = (tiles + warps - 1) / warps;
    gemm_q8_wmma_kernel<<<blocks, warps * 32>>>(
        (const int8_t*)act,
        (const float*)act_scales,
        (const int8_t*)codes,
        (const uint16_t*)scales,
        (float*)dst,
        tokens,
        rows,
        inner);
    return (int)cudaGetLastError();
}

Q4_API int q4_shared_decode_q8(
    void* mixed,
    void* gate_packed,
    void* up_packed,
    void* down_packed,
    void* gate_weight,
    void* gate,
    void* up,
    void* mid,
    void* down,
    void* update) {
    int status = q4_gemv_q8_0_dp4a(mixed, gate_packed, gate, EXPERT_INTER, HIDDEN);
    if (status != 0) {
        return status;
    }
    status = q4_gemv_q8_0_dp4a(mixed, up_packed, up, EXPERT_INTER, HIDDEN);
    if (status != 0) {
        return status;
    }
    shared_swiglu_i8_kernel<<<(EXPERT_INTER + 255) / 256, 256>>>((const float*)gate, (const float*)up, (float*)mid);
    status = (int)cudaGetLastError();
    if (status != 0) {
        return status;
    }
    status = q4_gemv_q8_0_dp4a(mid, down_packed, down, HIDDEN, EXPERT_INTER);
    if (status != 0) {
        return status;
    }
    return q4_shared_q8_0(mixed, gate_weight, down, update);
}
