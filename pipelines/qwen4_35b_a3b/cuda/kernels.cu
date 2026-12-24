/* Qwen4-35B-A3B CUDA kernels. Activations are float32. */

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>

#define HIDDEN 2048
#define STREAM 8192
#define VOCAB 248320
#define HEAD 256
#define GDN 128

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

Q4_API int q4_d2h(void* dst, const void* src, size_t nbytes) {
    return (int)cudaMemcpy(dst, src, nbytes, cudaMemcpyDeviceToHost);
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

enum { GEMV_ROWS = 4, GEMM_TM = 8, GEMM_TN = 16, GEMM_TK = 32 };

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
    for (int k = lane; k < inner; k += 32) {
        sum += (float)weight[k] * act_s[k];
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
    for (int k = lane; k < inner; k += 32) {
        sum += half_at(weight, row * inner + k) * act_s[k];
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
    for (int k = lane; k < inner; k += 32) {
        sum += (float)nibble(weight, k) * act_s[k];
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
    int source = head >> 1;
    float query_raw[GDN];
    float key_raw[GDN];
    float qss = 0.0f;
    float kss = 0.0f;
    for (int col = 0; col < GDN; ++col) {
        query_raw[col] = qkv[source * GDN + col];
        key_raw[col] = qkv[2048 + source * GDN + col];
        qss += query_raw[col] * query_raw[col];
        kss += key_raw[col] * key_raw[col];
    }
    float query_scale = rsqrtf(qss + 1e-6f) * 0.0883883476f;
    float key_scale = rsqrtf(kss + 1e-6f);
    float shifted = proj_a[head] + half_at(bias, head);
    if (shifted > 20.0f) {
        shifted = 20.0f;
    }
    if (shifted < -20.0f) {
        shifted = -20.0f;
    }
    float alpha = expf(-expf(half_at(log_a, head)) * logf(1.0f + expf(shifted)));
    float gain = 1.0f / (1.0f + expf(-proj_b[head]));
    float* rec = state + ((slot * 32 + head) * GDN * GDN) + row * GDN;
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

__global__ void attend_kernel(
    const float* query, const uint8_t* cache, float* out, int tokens, int slot, int ctx) {
    int head = blockIdx.x;
    int kv = head / 8;
    int lane = threadIdx.x;
    __shared__ float q_s[HEAD];
    __shared__ float red[HEAD];
    __shared__ float state[4];
    q_s[lane] = query[head * HEAD + lane];
    float acc = 0.0f;
    if (lane == 0) {
        state[0] = -1e30f;
        state[1] = 0.0f;
        state[2] = 1.0f;
        state[3] = 0.0f;
    }
    __syncthreads();
    int kplane = (slot * 2 + 0) * 2 + kv;
    int vplane = (slot * 2 + 1) * 2 + kv;
    for (int pos = 0; pos < tokens; ++pos) {
        float score = block_dot_256(q_s[lane] * kv_lane(cache, kplane, ctx, pos, lane), red) * 0.0625f;
        if (lane == 0) {
            float scores_max = state[0];
            float denom = state[1];
            float next_max = scores_max > score ? scores_max : score;
            float keep = expf(scores_max - next_max);
            float add = expf(score - next_max);
            state[0] = next_max;
            state[1] = denom * keep + add;
            state[2] = keep;
            state[3] = add;
        }
        __syncthreads();
        acc = acc * state[2] + state[3] * kv_lane(cache, vplane, ctx, pos, lane);
    }
    float denom = state[1];
    out[head * HEAD + lane] = denom > 0.0f ? acc / denom : 0.0f;
}

Q4_API int q4_attend(void* query, void* cache, void* out, int tokens, int slot, int ctx) {
    attend_kernel<<<16, HEAD>>>((const float*)query, (const uint8_t*)cache, (float*)out, tokens, slot, ctx);
    return (int)cudaGetLastError();
}

__global__ void router_kernel(const float* logits, int* ids, float* weights, int tokens) {
    int token = blockIdx.x;
    if (threadIdx.x != 0 || token >= tokens) {
        return;
    }
    const float* row = logits + token * 256;
    float values[256];
    float topv[8];
    int topi[8];
    float maxv = row[0];
    for (int i = 0; i < 256; ++i) {
        values[i] = row[i];
        if (values[i] > maxv) {
            maxv = values[i];
        }
    }
    float sum = 0.0f;
    for (int i = 0; i < 256; ++i) {
        values[i] = expf(values[i] - maxv);
        sum += values[i];
    }
    for (int i = 0; i < 256; ++i) {
        values[i] /= sum;
    }
    for (int k = 0; k < 8; ++k) {
        int best = 0;
        float score = -1.0f;
        for (int i = 0; i < 256; ++i) {
            if (values[i] > score) {
                score = values[i];
                best = i;
            }
        }
        topi[k] = best;
        topv[k] = score;
        values[best] = -1.0f;
    }
    float norm = 0.0f;
    for (int k = 0; k < 8; ++k) {
        norm += topv[k];
    }
    for (int k = 0; k < 8; ++k) {
        ids[token * 8 + k] = topi[k];
        weights[token * 8 + k] = topv[k] / norm;
    }
}

Q4_API int q4_router(void* logits, void* ids, void* weights, int tokens) {
    router_kernel<<<tokens, 1>>>((const float*)logits, (int*)ids, (float*)weights, tokens);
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
    const float* raw, float* pooled, const uint16_t* gain, int blocks, int ratio) {
    int block = blockIdx.x;
    if (block >= blocks) {
        return;
    }
    float row[128];
    for (int i = 0; i < 128; ++i) {
        float sum = 0.0f;
        for (int tap = 0; tap < ratio; ++tap) {
            sum += raw[(block * ratio + tap) * 128 + i];
        }
        row[i] = sum / (float)ratio;
    }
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

Q4_API int q4_index_pool(void* raw, void* pooled, void* gain, int blocks, int ratio) {
    index_pool_kernel<<<blocks, 128>>>(
        (const float*)raw, (float*)pooled, (const uint16_t*)gain, blocks, ratio);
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

__global__ void index_rope_blocks_kernel(float* data, int blocks, int ratio, float theta) {
    int block = blockIdx.x;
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

Q4_API int q4_index_rope_blocks(void* data, int blocks, int ratio, float theta) {
    index_rope_blocks_kernel<<<blocks, 32>>>((float*)data, blocks, ratio, theta);
    return (int)cudaGetLastError();
}

__global__ void index_topk_kernel(const float* scores, int* picked, int blocks, int keep) {
    int tid = threadIdx.x;
    int chosen = keep < blocks ? keep : blocks;
    extern __shared__ unsigned char used[];
    __shared__ int best_i[256];
    __shared__ float best_v[256];
    for (int block = tid; block < blocks; block += blockDim.x) {
        used[block] = 0;
    }
    __syncthreads();
    for (int slot = 0; slot < chosen; ++slot) {
        int best = -1;
        float bestv = -1e30f;
        for (int block = tid; block < blocks; block += blockDim.x) {
            if (used[block]) {
                continue;
            }
            float value = scores[block];
            if (best < 0 || value > bestv || (value == bestv && block < best)) {
                best = block;
                bestv = value;
            }
        }
        best_i[tid] = best;
        best_v[tid] = bestv;
        __syncthreads();
        for (int step = blockDim.x / 2; step > 0; step >>= 1) {
            if (tid < step) {
                int other = best_i[tid + step];
                float otherv = best_v[tid + step];
                if (other >= 0 && (best_i[tid] < 0 || otherv > best_v[tid] || (otherv == best_v[tid] && other < best_i[tid]))) {
                    best_i[tid] = other;
                    best_v[tid] = otherv;
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            int pick = best_i[0];
            picked[slot] = pick;
            if (pick >= 0) {
                used[pick] = 1;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        for (int slot = chosen; slot < keep; ++slot) {
            picked[slot] = -1;
        }
    }
}

Q4_API int q4_index_topk(void* scores, void* picked, int blocks, int keep) {
    if (blocks < 1 || keep < 1) {
        return (int)cudaErrorInvalidValue;
    }
    index_topk_kernel<<<1, 256, (size_t)blocks>>>((const float*)scores, (int*)picked, blocks, keep);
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
    __shared__ float red[HEAD];
    __shared__ float state[4];
    q_s[lane] = query[head * HEAD + lane];
    float acc = 0.0f;
    if (lane == 0) {
        state[0] = -1e30f;
        state[1] = 0.0f;
        state[2] = 1.0f;
        state[3] = 0.0f;
    }
    __syncthreads();
    int kplane = (slot * 2 + 0) * 2 + kv;
    int vplane = (slot * 2 + 1) * 2 + kv;
    for (int item = 0; item < count; ++item) {
        int pos = positions[item];
        if (pos < 0) {
            continue;
        }
        float score = block_dot_256(q_s[lane] * kv_lane(cache, kplane, ctx, pos, lane), red) * 0.0625f;
        if (lane == 0) {
            float scores_max = state[0];
            float denom = state[1];
            float next_max = scores_max > score ? scores_max : score;
            float keep = expf(scores_max - next_max);
            float add = expf(score - next_max);
            state[0] = next_max;
            state[1] = denom * keep + add;
            state[2] = keep;
            state[3] = add;
        }
        __syncthreads();
        acc = acc * state[2] + state[3] * kv_lane(cache, vplane, ctx, pos, lane);
    }
    float denom = state[1];
    out[head * HEAD + lane] = denom > 0.0f ? acc / denom : 0.0f;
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
