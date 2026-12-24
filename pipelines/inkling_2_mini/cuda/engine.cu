// Inkling 2 Mini CUDA step.
// BF16 checkpoint rows are FP16 on this device. NVFP4 and MXFP8 stay packed.
// Expert products read those packed bytes. They do not write a dequantized matrix.

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif

cudaStream_t g_stream = nullptr;
cublasHandle_t g_blas = nullptr;

static int check(cudaError_t err) { return err == cudaSuccess ? 0 : static_cast<int>(err); }

extern "C" {

API int engine_open() {
    if (g_stream != nullptr) return 0;
    cudaError_t err = cudaStreamCreate(&g_stream);
    if (err != cudaSuccess) return static_cast<int>(err);
    cublasStatus_t st = cublasCreate(&g_blas);
    if (st != CUBLAS_STATUS_SUCCESS) return static_cast<int>(st);
    cublasSetStream(g_blas, g_stream);
    cublasSetMathMode(g_blas, CUBLAS_TENSOR_OP_MATH);
    return 0;
}

API void engine_close() {
    if (g_blas != nullptr) {
        cublasDestroy(g_blas);
        g_blas = nullptr;
    }
    if (g_stream != nullptr) {
        cudaStreamDestroy(g_stream);
        g_stream = nullptr;
    }
}

API int engine_sync() { return check(cudaStreamSynchronize(g_stream)); }

API void* engine_alloc(size_t bytes) {
    void* ptr = nullptr;
    if (cudaMalloc(&ptr, bytes) != cudaSuccess) return nullptr;
    return ptr;
}

API void engine_free(void* ptr) {
    if (ptr != nullptr) cudaFree(ptr);
}

API void* engine_host(size_t bytes) {
    void* ptr = nullptr;
    if (cudaHostAlloc(&ptr, bytes, cudaHostAllocWriteCombined) != cudaSuccess) return nullptr;
    return ptr;
}

API void engine_host_free(void* ptr) {
    if (ptr != nullptr) cudaFreeHost(ptr);
}

API int engine_h2d(void* dst, const void* src, size_t bytes) {
    return check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, g_stream));
}

API int engine_d2h(void* dst, const void* src, size_t bytes) {
    return check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, g_stream));
}

API int engine_zero(void* dst, size_t bytes) {
    return check(cudaMemsetAsync(dst, 0, bytes, g_stream));
}

}  // extern "C"

__device__ float e4m3(unsigned byte) {
    unsigned sign = (byte >> 7) & 1u;
    unsigned exp = (byte >> 3) & 0xfu;
    unsigned man = byte & 7u;
    float mag;
    if (exp == 0u) mag = static_cast<float>(man) * 0.001953125f;
    else if (exp == 15u) mag = (man == 7u) ? nanf("") : (1.0f + static_cast<float>(man) * 0.125f) * 256.0f;
    else mag = (1.0f + static_cast<float>(man) * 0.125f) * exp2f(static_cast<float>(static_cast<int>(exp) - 7));
    return sign ? -mag : mag;
}

__device__ float e2m1(unsigned nibble) {
    constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float mag = kMag[nibble & 7u];
    return (nibble & 8u) ? -mag : mag;
}

__global__ void dequant_nvfp4_kernel(
    const uint8_t* packed, const uint8_t* scales, float global_scale, __half* out, int rows, int cols
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n = rows * cols;
    if (idx >= n) return;
    int col = idx % cols;
    int row = idx / cols;
    uint8_t byte = packed[row * (cols / 2) + (col / 2)];
    unsigned nibble = (col & 1) ? (byte >> 4) : (byte & 0x0f);
    float scale = e4m3(scales[row * (cols / 16) + (col / 16)]);
    out[idx] = __float2half(e2m1(nibble) * scale * global_scale);
}

__global__ void dequant_mxfp8_kernel(
    const uint8_t* codes, const uint8_t* scales, __half* out, int rows, int cols
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n = rows * cols;
    if (idx >= n) return;
    int col = idx % cols;
    int row = idx / cols;
    float scale = exp2f(static_cast<float>(static_cast<int>(scales[row * (cols / 32) + (col / 32)]) - 127));
    out[idx] = __float2half(e4m3(codes[idx]) * scale);
}

__global__ void rmsnorm_kernel(const __half* x, const float* gamma, __half* y, int tokens, int width, float eps) {
    int token = blockIdx.x;
    if (token >= tokens) return;
    const __half* row = x + static_cast<long long>(token) * width;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        float v = __half2float(row[i]);
        sum += v * v;
    }
    __shared__ float scratch[32];
    unsigned mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) sum += __shfl_down_sync(mask, sum, offset);
    if ((threadIdx.x & 31) == 0) scratch[threadIdx.x >> 5] = sum;
    __syncthreads();
    if (threadIdx.x < 32) {
        sum = (threadIdx.x < (blockDim.x >> 5)) ? scratch[threadIdx.x] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) sum += __shfl_down_sync(mask, sum, offset);
        if (threadIdx.x == 0) scratch[0] = rsqrtf(sum / static_cast<float>(width) + eps);
    }
    __syncthreads();
    float inv = scratch[0];
    __half* dst = y + static_cast<long long>(token) * width;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        float g = gamma != nullptr ? gamma[i] : 1.0f;
        dst[i] = __float2half(__half2float(row[i]) * inv * g);
    }
}

// Y[m, n] = sum_k X[m, k] * W[n, k]. W and X are row-major FP16.
// ldc is the row stride of Y. A band writes n columns into a wider row.
static int gemm(const void* x, const void* w, void* y, int m, int n, int k, int ldc, cudaDataType_t out) {
    float alpha = 1.0f;
    float beta = 0.0f;
    cublasStatus_t st = cublasGemmEx(
        g_blas,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        n,
        m,
        k,
        &alpha,
        w,
        CUDA_R_16F,
        k,
        x,
        CUDA_R_16F,
        k,
        &beta,
        y,
        out,
        ldc,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
    return st == CUBLAS_STATUS_SUCCESS ? 0 : static_cast<int>(st);
}

extern "C" API int engine_gemm(const void* x, const void* w, void* y, int m, int n, int k) {
    return gemm(x, w, y, m, n, k, n, CUDA_R_16F);
}

extern "C" API int engine_gemm32(
    const void* x, const void* w, void* y, int m, int n, int k, int ldc
) {
    return gemm(x, w, y, m, n, k, ldc, CUDA_R_32F);
}

// Eight experts, one token. Y[b, n] = X[b, k] * W[b, n, k].
extern "C" API int engine_gemm32_batched(
    const void* x, const void* w, void* y, int batch, int m, int n, int k
) {
    float alpha = 1.0f;
    float beta = 0.0f;
    long long stride_w = static_cast<long long>(n) * k;
    long long stride_x = static_cast<long long>(m) * k;
    long long stride_y = static_cast<long long>(m) * n;
    cublasStatus_t st = cublasGemmStridedBatchedEx(
        g_blas,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        n,
        m,
        k,
        &alpha,
        w,
        CUDA_R_16F,
        k,
        stride_w,
        x,
        CUDA_R_16F,
        k,
        stride_x,
        &beta,
        y,
        CUDA_R_32F,
        n,
        stride_y,
        batch,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
    return st == CUBLAS_STATUS_SUCCESS ? 0 : static_cast<int>(st);
}

__device__ float warp_add(float value) {
    unsigned mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) value += __shfl_xor_sync(mask, value, offset);
    return value;
}

__global__ void gemm_nvfp4_kernel(
    const uint8_t* packed, const uint8_t* scales, float global_scale,
    const float* act, float* destination, int tokens, int rows, int cols
) {
    int row = blockIdx.x;
    int token = blockIdx.y;
    if (row >= rows || token >= tokens) return;
    const uint8_t* prow = packed + static_cast<long long>(row) * (cols / 2);
    const uint8_t* srow = scales + static_cast<long long>(row) * (cols / 16);
    const float* x = act + static_cast<long long>(token) * cols;
    int groups = cols >> 4;
    float acc = 0.0f;
    for (int group = threadIdx.x; group < groups; group += 32) {
        float scale = e4m3(srow[group]) * global_scale;
        int base = group << 4;
        const uint8_t* bytes = prow + (base >> 1);
        float part = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            unsigned byte = bytes[i];
            part += e2m1(byte & 0x0fu) * x[base + 2 * i];
            part += e2m1(byte >> 4) * x[base + 2 * i + 1];
        }
        acc += part * scale;
    }
    acc = warp_add(acc);
    if (threadIdx.x == 0) destination[static_cast<long long>(token) * rows + row] = acc;
}

__global__ void gemm_mxfp8_kernel(
    const uint8_t* codes, const uint8_t* scales, const float* act, float* destination,
    int tokens, int rows, int cols
) {
    int row = blockIdx.x;
    int token = blockIdx.y;
    if (row >= rows || token >= tokens) return;
    const uint8_t* prow = codes + static_cast<long long>(row) * cols;
    const uint8_t* srow = scales + static_cast<long long>(row) * (cols / 32);
    const float* x = act + static_cast<long long>(token) * cols;
    int groups = cols >> 5;
    float acc = 0.0f;
    for (int group = threadIdx.x; group < groups; group += 32) {
        float scale = exp2f(static_cast<float>(static_cast<int>(srow[group]) - 127));
        int base = group << 5;
        float part = 0.0f;
        for (int i = 0; i < 32; ++i) part += e4m3(prow[base + i]) * x[base + i];
        acc += part * scale;
    }
    acc = warp_add(acc);
    if (threadIdx.x == 0) destination[static_cast<long long>(token) * rows + row] = acc;
}

extern "C" API int engine_gemm_nvfp4(
    const void* packed, const void* scales, float global_scale, const void* act, void* destination,
    int tokens, int rows, int cols
) {
    dim3 grid(rows, tokens);
    gemm_nvfp4_kernel<<<grid, 32, 0, g_stream>>>(
        static_cast<const uint8_t*>(packed), static_cast<const uint8_t*>(scales), global_scale,
        static_cast<const float*>(act), static_cast<float*>(destination), tokens, rows, cols);
    return check(cudaGetLastError());
}

extern "C" API int engine_gemm_mxfp8(
    const void* codes, const void* scales, const void* act, void* destination,
    int tokens, int rows, int cols
) {
    dim3 grid(rows, tokens);
    gemm_mxfp8_kernel<<<grid, 32, 0, g_stream>>>(
        static_cast<const uint8_t*>(codes), static_cast<const uint8_t*>(scales),
        static_cast<const float*>(act), static_cast<float*>(destination), tokens, rows, cols);
    return check(cudaGetLastError());
}

extern "C" API int engine_d2d(void* dst, const void* src, size_t bytes) {
    return check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, g_stream));
}

extern "C" API int engine_dequant_nvfp4(
    const void* packed, const void* scales, float global_scale, void* out, int rows, int cols
) {
    int n = rows * cols;
    int threads = 256;
    dequant_nvfp4_kernel<<<(n + threads - 1) / threads, threads, 0, g_stream>>>(
        static_cast<const uint8_t*>(packed),
        static_cast<const uint8_t*>(scales),
        global_scale,
        static_cast<__half*>(out),
        rows,
        cols
    );
    return check(cudaGetLastError());
}

extern "C" API int engine_dequant_mxfp8(
    const void* codes, const void* scales, void* out, int rows, int cols
) {
    int n = rows * cols;
    int threads = 256;
    dequant_mxfp8_kernel<<<(n + threads - 1) / threads, threads, 0, g_stream>>>(
        static_cast<const uint8_t*>(codes),
        static_cast<const uint8_t*>(scales),
        static_cast<__half*>(out),
        rows,
        cols
    );
    return check(cudaGetLastError());
}

extern "C" API int engine_rmsnorm(
    const void* x, const void* gamma, void* y, int tokens, int width, float eps
) {
    rmsnorm_kernel<<<tokens, 256, 0, g_stream>>>(
        static_cast<const __half*>(x),
        static_cast<const float*>(gamma),
        static_cast<__half*>(y),
        tokens,
        width,
        eps
    );
    return check(cudaGetLastError());
}
