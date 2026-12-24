// Inkling 2 Mini language kernels. Sizes match cuda/layout.py.
// Keys and values are int8 with one E8M0 scale per 32 channels.
// Output projections are int8 rows. Their activations are int8 per 32 channels.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif

extern cudaStream_t g_stream;

static constexpr int kHidden = 2304;
static constexpr int kHeads = 24;
static constexpr int kKvHeads = 8;
static constexpr int kHeadDim = 128;
static constexpr int kRel = 16;
static constexpr int kRelExtent = 1024;
static constexpr int kQDim = kHeads * kHeadDim;
static constexpr int kKvDim = kKvHeads * kHeadDim;
static constexpr int kKvRecord = kKvDim + kKvDim / 32;
static constexpr int kRelDim = kHeads * kRel;
static constexpr int kRowRel = kQDim;
static constexpr int kRowGate = kQDim + kRelDim;
static constexpr int kAttnRows = kRowGate + kQDim + kKvDim + kKvDim;
static constexpr float kQkScale = 0.08838834764831845f;
static constexpr float kInvSqrt5 = 0.4472135955f;
static constexpr float kClipEps = 1.0e-6f;
static constexpr float kGateCap = 4.0f;
static constexpr float kUpCap = 25.0f;
static constexpr int kExperts = 128;
static constexpr int kTop = 8;

static int check(cudaError_t err) { return err == cudaSuccess ? 0 : static_cast<int>(err); }

__device__ int e8m0_of(float scale) {
    if (!(scale > 0.0f)) return 0;
    int exponent = static_cast<int>(ceilf(log2f(scale)));
    exponent = max(-127, min(127, exponent));
    return exponent + 127;
}

__device__ float dequant_kv(const int8_t* record, int col) {
    int biased = reinterpret_cast<const unsigned char*>(record)[kKvDim + (col >> 5)];
    float unit = biased == 0 ? 0.0f : exp2f(static_cast<float>(biased - 127));
    return static_cast<float>(record[col]) * unit;
}

__device__ int dot16(int4 left, int4 right) {
    int acc = __dp4a(left.x, right.x, 0);
    acc = __dp4a(left.y, right.y, acc);
    acc = __dp4a(left.z, right.z, acc);
    return __dp4a(left.w, right.w, acc);
}

__device__ float warp_sum(float value) {
    unsigned mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_xor_sync(mask, value, offset);
    }
    return value;
}

__device__ float block_sum(float value, float* scratch) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    value = warp_sum(value);
    if (lane == 0) scratch[warp] = value;
    __syncthreads();
    if (warp == 0) {
        value = lane < (blockDim.x >> 5) ? scratch[lane] : 0.0f;
        value = warp_sum(value);
        if (lane == 0) scratch[0] = value;
    }
    __syncthreads();
    return scratch[0];
}

__device__ float conv_at(const float* raw, const float* state, int token, int lag, int channel, int channels, int stride) {
    int at = token - lag;
    if (at >= 0) return raw[static_cast<long long>(at) * stride + channel];
    return state[static_cast<long long>(3 + at) * channels + channel];
}

__global__ void cast_f16_kernel(const float* src, __half* dst, int tokens, int cols) {
    long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    long long n = static_cast<long long>(tokens) * cols;
    if (idx >= n) return;
    dst[idx] = __float2half(src[idx]);
}

__global__ void rmsnorm_f32_kernel(
    const float* source, const float* gamma, float* destination,
    int tokens, int hidden, int src_ys, int dst_ys, int gamma_ys, float eps
) {
    int row = blockIdx.x;
    int band = blockIdx.y;
    if (row >= tokens) return;
    __shared__ float scratch[8];
    const float* in = source + static_cast<long long>(band) * src_ys + static_cast<long long>(row) * hidden;
    float* out = destination + static_cast<long long>(band) * dst_ys + static_cast<long long>(row) * hidden;
    const float* scale = gamma + static_cast<long long>(band) * gamma_ys;
    float total = 0.0f;
    for (int col = threadIdx.x; col < hidden; col += blockDim.x) {
        float value = in[col];
        total += value * value;
    }
    total = block_sum(total, scratch);
    float inv = rsqrtf(total / static_cast<float>(hidden) + eps);
    for (int col = threadIdx.x; col < hidden; col += blockDim.x) {
        out[col] = in[col] * inv * scale[col];
    }
}

__global__ void mix_kernel(
    const float* query,
    const float* v0, const float* v1, const float* v2, const float* v3, const float* v4, const float* v5,
    float* destination, const unsigned* rows, const float* gamma,
    int tokens, int hidden, int count, float eps, float q_scale, int dst_ys, int copies, int gamma_ys
) {
    int token = blockIdx.x;
    int query_row = blockIdx.y;
    if (token >= tokens || count <= 0) return;
    __shared__ float red[6][8];
    __shared__ float red2[6][8];
    const float* blocks[6] = {v0, v1, v2, v3, v4, v5};
    const float* qv = query + static_cast<long long>(rows[query_row]) * hidden;
    float sq[6] = {0, 0, 0, 0, 0, 0};
    float dq[6] = {0, 0, 0, 0, 0, 0};
    for (int col = threadIdx.x; col < hidden; col += blockDim.x) {
        float q = qv[col];
        for (int b = 0; b < count; ++b) {
            float value = blocks[b][static_cast<long long>(token) * hidden + col];
            sq[b] += value * value;
            dq[b] += q * value;
        }
    }
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    for (int b = 0; b < 6; ++b) {
        float s = warp_sum(b < count ? sq[b] : 0.0f);
        float d = warp_sum(b < count ? dq[b] : 0.0f);
        if (lane == 0) {
            red[b][warp] = s;
            red2[b][warp] = d;
        }
    }
    __syncthreads();
    float inv[6];
    float score[6];
    float peak = -1.0e30f;
    for (int b = 0; b < 6; ++b) {
        if (b < count) {
            float s = 0.0f;
            float d = 0.0f;
            for (int k = 0; k < 8; ++k) {
                s += red[b][k];
                d += red2[b][k];
            }
            inv[b] = rsqrtf(s / static_cast<float>(hidden) + eps);
            score[b] = d * inv[b] * q_scale;
            peak = fmaxf(peak, score[b]);
        } else {
            inv[b] = 0.0f;
            score[b] = 0.0f;
        }
    }
    float normal = 0.0f;
    for (int b = 0; b < 6; ++b) {
        if (b < count) {
            score[b] = expf(score[b] - peak);
            normal += score[b];
        }
    }
    float weight[6];
    for (int b = 0; b < 6; ++b) {
        weight[b] = b < count ? score[b] * inv[b] / normal : 0.0f;
    }
    float* out = destination + static_cast<long long>(query_row) * dst_ys + static_cast<long long>(token) * hidden;
    float energy = 0.0f;
    for (int col = threadIdx.x; col < hidden; col += blockDim.x) {
        float mixed = 0.0f;
        for (int b = 0; b < count; ++b) mixed += weight[b] * blocks[b][static_cast<long long>(token) * hidden + col];
        out[col] = mixed;
        energy += mixed * mixed;
    }
    if (copies == 0) return;
    energy = block_sum(energy, &red[0][0]);
    float scale = rsqrtf(energy / static_cast<float>(hidden) + eps);
    for (int col = threadIdx.x; col < hidden; col += blockDim.x) {
        float value = out[col] * scale;
        for (int c = copies; c > 0; --c) {
            int at = query_row + c - 1;
            destination[static_cast<long long>(at) * dst_ys + static_cast<long long>(token) * hidden + col] =
                value * gamma[static_cast<long long>(at) * gamma_ys + col];
        }
    }
}

__global__ void pair_kernel(const float* stream, const float* message, __half* pair, int tokens, int padded, int hidden, float eps) {
    int row = blockIdx.x;
    __half* out = pair + static_cast<long long>(row) * hidden * 2;
    if (row >= tokens) {
        for (int col = threadIdx.x; col < hidden * 2; col += blockDim.x) out[col] = __float2half(0.0f);
        return;
    }
    __shared__ float red[2][8];
    const float* s = stream + static_cast<long long>(row) * hidden;
    const float* m = message + static_cast<long long>(row) * hidden;
    float ss = 0.0f;
    float mm = 0.0f;
    for (int col = threadIdx.x; col < hidden; col += blockDim.x) {
        ss += s[col] * s[col];
        mm += m[col] * m[col];
    }
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    ss = warp_sum(ss);
    mm = warp_sum(mm);
    if (lane == 0) {
        red[0][warp] = ss;
        red[1][warp] = mm;
    }
    __syncthreads();
    float st = 0.0f;
    float mt = 0.0f;
    for (int k = 0; k < 8; ++k) {
        st += red[0][k];
        mt += red[1][k];
    }
    float inv_s = rsqrtf(st / static_cast<float>(hidden) + eps);
    float inv_m = rsqrtf(mt / static_cast<float>(hidden) + eps);
    for (int col = threadIdx.x; col < hidden; col += blockDim.x) {
        out[col] = __float2half(s[col] * inv_s);
        out[hidden + col] = __float2half(m[col] * inv_m);
    }
}

__global__ void blend_kernel(const float* stream, const float* message, const float* fg, float* destination, int count, int hidden) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= count) return;
    int row = tid / hidden;
    int col = tid - row * hidden;
    float forget = fg[(static_cast<long long>(row) * hidden * 2) + col];
    float gain = fg[(static_cast<long long>(row) * hidden * 2) + hidden + col];
    destination[tid] = (1.0f - tanhf(forget)) * stream[tid] + tanhf(gain) * message[tid];
}

__device__ float log_tau(int pos, int full) {
    if (full == 0 || pos + 1 <= 8192) return 1.0f;
    return 1.0f + 0.1f * logf(static_cast<float>(pos + 1) / 8192.0f);
}

__global__ void attn_prep_kernel(
    float* proj, const float* k_raw, const float* v_raw,
    const float* q_scale, const float* rel_scale,
    const float* k_w, const float* v_w, const float* k_taps, const float* v_taps,
    float* k_state, float* v_state, int8_t* k_cache, int8_t* v_cache,
    int tokens, int pos0, int full, int slot_mask, float eps, float q_clip, float rel_clip
) {
    int token = blockIdx.x;
    int band = blockIdx.y;
    int tid = threadIdx.x;
    if (token >= tokens) return;
    __shared__ float red[4];
    int pos = pos0 + token;
    int lane = tid & 31;
    int warp = tid >> 5;
    if (band < kHeads) {
        float* q = proj + static_cast<long long>(token) * kAttnRows + band * kHeadDim;
        float value = q[tid] * q_scale[band * kHeadDim + tid];
        float part = warp_sum(value * value);
        if (lane == 0) red[warp] = part;
        __syncthreads();
        float norm = sqrtf(red[0] + red[1] + red[2] + red[3]);
        float tau = log_tau(pos, full);
        q[tid] = value * fminf(1.0f, q_clip / (norm + kClipEps)) * tau;
        if (warp == 0) {
            float* rel = proj + static_cast<long long>(token) * kAttnRows + kRowRel + band * kRel;
            float rv = lane < kRel ? rel[lane] * rel_scale[band * kRel + lane] : 0.0f;
            float rn = sqrtf(warp_sum(rv * rv));
            if (lane < kRel) rel[lane] = rv * fminf(1.0f, rel_clip / (rn + kClipEps)) * tau;
        }
        return;
    }
    bool is_k = band < 32;
    int head = is_k ? band - 24 : band - 32;
    int channel = head * kHeadDim + tid;
    const float* raw = is_k ? k_raw : v_raw;
    float* state = is_k ? k_state : v_state;
    const float* weight = is_k ? k_w : v_w;
    float x0 = raw[static_cast<long long>(token) * kAttnRows + channel];
    float x1 = conv_at(raw, state, token, 1, channel, kKvDim, kAttnRows);
    float x2 = conv_at(raw, state, token, 2, channel, kKvDim, kAttnRows);
    float x3 = conv_at(raw, state, token, 3, channel, kKvDim, kAttnRows);
    if (tokens == 1) {
        state[channel] = x2;
        state[kKvDim + channel] = x1;
        state[2 * kKvDim + channel] = x0;
    }
    float mixed;
    if (full) {
        const float* taps = (is_k ? k_taps : v_taps) + static_cast<long long>(token) * 32 + head * 4;
        mixed = (x0 + (weight[channel] + taps[0]) * x0 + (weight[kKvDim + channel] + taps[1]) * x1 +
                 (weight[2 * kKvDim + channel] + taps[2]) * x2 + (weight[3 * kKvDim + channel] + taps[3]) * x3) /
                3.0f;
    } else {
        const float* wt = weight + channel * 4;
        mixed = (x0 + wt[3] * x0 + wt[2] * x1 + wt[1] * x2 + wt[0] * x3) * kInvSqrt5;
    }
    float part = warp_sum(mixed * mixed);
    if (lane == 0) red[warp] = part;
    __syncthreads();
    float sq = red[0] + red[1] + red[2] + red[3];
    int slot = slot_mask == 0 ? pos : (pos & slot_mask);
    float stored = is_k ? mixed * fminf(1.0f, q_clip / (sqrtf(sq) + kClipEps))
                        : mixed * rsqrtf(sq / 128.0f + eps);
    float peak = fabsf(stored);
    for (int off = 16; off > 0; off >>= 1) {
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, off));
    }
    int8_t* record = (is_k ? k_cache : v_cache) + static_cast<long long>(slot) * kKvRecord;
    int group = channel >> 5;
    if (lane == 0) {
        float unit = peak > 0.0f ? peak / 127.0f : 0.0f;
        reinterpret_cast<unsigned char*>(record)[kKvDim + group] = static_cast<unsigned char>(e8m0_of(unit));
    }
    __syncwarp();
    int biased = reinterpret_cast<unsigned char*>(record)[kKvDim + group];
    float unit = biased == 0 ? 0.0f : exp2f(static_cast<float>(biased - 127));
    float inv = unit == 0.0f ? 0.0f : 1.0f / unit;
    int code = static_cast<int>(rintf(stored * inv));
    record[channel] = static_cast<int8_t>(max(-127, min(127, code)));
}

__global__ void attend_kernel(
    const float* proj, const int8_t* k_cache, const int8_t* v_cache,
    const float* table, const float* sink, float* destination,
    int tokens, int pos0, int window, int slot_mask
) {
    int head = blockIdx.x;
    int token = blockIdx.y;
    if (head >= kHeads || token >= tokens) return;
    int lane = threadIdx.x;
    int pos = pos0 + token;
    int end = pos + 1;
    int start = 0;
    if (window > 0 && end > window) start = end - window;
    int kv = head / 3;
    const float* q = proj + static_cast<long long>(token) * kAttnRows + head * kHeadDim;
    float qv[4];
    for (int i = 0; i < 4; ++i) qv[i] = q[lane + i * 32];
    const float* rel = proj + static_cast<long long>(token) * kAttnRows + kRowRel + head * kRel;
    float m = sink[static_cast<long long>(token) * kHeads + head];
    float denom = 1.0f;
    float acc[4] = {0, 0, 0, 0};
    for (int key = start; key < end; ++key) {
        int slot = slot_mask == 0 ? key : (key & slot_mask);
        const int8_t* k_record = k_cache + static_cast<long long>(slot) * kKvRecord;
        float partial = 0.0f;
        for (int i = 0; i < 4; ++i) {
            partial += qv[i] * dequant_kv(k_record, kv * kHeadDim + lane + i * 32);
        }
        partial = warp_sum(partial);
        int dist = pos - key;
        float bias = 0.0f;
        if (dist < kRelExtent) {
            float mine = lane < kRel ? rel[lane] * table[lane * kRelExtent + dist] : 0.0f;
            bias = warp_sum(mine);
        }
        float score = partial * kQkScale + bias;
        float next = fmaxf(m, score);
        float alpha = expf(m - next);
        float prob = expf(score - next);
        m = next;
        denom = denom * alpha + prob;
        const int8_t* v_record = v_cache + static_cast<long long>(slot) * kKvRecord;
        for (int i = 0; i < 4; ++i) {
            acc[i] = acc[i] * alpha + prob * dequant_kv(v_record, kv * kHeadDim + lane + i * 32);
        }
    }
    const float* gate = proj + static_cast<long long>(token) * kAttnRows + kRowGate + head * kHeadDim;
    float* dst = destination + static_cast<long long>(token) * kQDim + head * kHeadDim;
    float inv = 1.0f / denom;
    for (int i = 0; i < 4; ++i) {
        int channel = lane + i * 32;
        float s = 1.0f / (1.0f + expf(-gate[channel]));
        dst[channel] = acc[i] * inv * s;
    }
}

__global__ void conv_add_kernel(const float* raw, const float* weight, float* state, float* sum, int tokens, int channels) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int n = tokens * channels;
    if (tid >= n) return;
    int token = tid / channels;
    int channel = tid - token * channels;
    float x0 = raw[tid];
    float x1 = conv_at(raw, state, token, 1, channel, channels, channels);
    float x2 = conv_at(raw, state, token, 2, channel, channels, channels);
    float x3 = conv_at(raw, state, token, 3, channel, channels, channels);
    const float* wt = weight + channel * 4;
    sum[tid] += (x0 + wt[3] * x0 + wt[2] * x1 + wt[1] * x2 + wt[0] * x3) * kInvSqrt5;
    if (tokens == 1) {
        state[channel] = x2;
        state[channels + channel] = x1;
        state[2 * channels + channel] = x0;
    }
}

__global__ void conv_tail_kernel(const float* raw, float* state, int tokens, int channels, int stride) {
    int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= channels) return;
    float older = state[channel];
    float middle = state[channels + channel];
    float newer = state[2 * channels + channel];
    float olds[3] = {older, middle, newer};
    for (int k = 0; k < 3; ++k) {
        int at = tokens - 3 + k;
        float value = at >= 0 ? raw[static_cast<long long>(at) * stride + channel] : olds[3 + at];
        state[k * channels + channel] = value;
    }
}

__global__ void route_kernel(const float* logits, const float* bias, unsigned* ids, float* weights, int tokens) {
    int token = blockIdx.x;
    int tid = threadIdx.x;
    if (token >= tokens || tid >= kExperts) return;
    __shared__ float part_v[4];
    __shared__ unsigned part_i[4];
    __shared__ unsigned chosen[kTop];
    __shared__ float picked[kTop];
    float s = 1.0f / (1.0f + expf(-logits[token * kExperts + tid]));
    float key = s + bias[tid];
    int lane = tid & 31;
    int warp = tid >> 5;
    for (int pass = 0; pass < kTop; ++pass) {
        float value = key;
        unsigned ident = static_cast<unsigned>(tid);
        unsigned mask = 0xffffffffu;
        for (int offset = 16; offset > 0; offset >>= 1) {
            float other_v = __shfl_xor_sync(mask, value, offset);
            unsigned other_i = __shfl_xor_sync(mask, ident, offset);
            if (other_v > value || (other_v == value && other_i < ident)) {
                value = other_v;
                ident = other_i;
            }
        }
        if (lane == 0) {
            part_v[warp] = value;
            part_i[warp] = ident;
        }
        __syncthreads();
        float best = part_v[0];
        unsigned best_i = part_i[0];
        for (int g = 1; g < 4; ++g) {
            if (part_v[g] > best || (part_v[g] == best && part_i[g] < best_i)) {
                best = part_v[g];
                best_i = part_i[g];
            }
        }
        if (tid == 0) chosen[pass] = best_i;
        if (static_cast<unsigned>(tid) == best_i) key = -1.0e30f;
        __syncthreads();
    }
    for (int k = 0; k < kTop; ++k) {
        if (static_cast<unsigned>(tid) == chosen[k]) picked[k] = s;
    }
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
        for (int k = 0; k < kTop; ++k) total += picked[k];
        float scale = 8.0f / (total + 1.0e-20f);
        for (int k = 0; k < kTop; ++k) {
            ids[token * kTop + k] = chosen[k];
            weights[token * kTop + k] = picked[k] * scale;
        }
    }
}

__global__ void swiglu_kernel(const float* source, float* destination, int rows, int inner) {
    long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    long long n = static_cast<long long>(rows) * inner;
    if (idx >= n) return;
    int col = static_cast<int>(idx % inner);
    int row = static_cast<int>(idx / inner);
    const float* src = source + static_cast<long long>(row) * inner * 2;
    float gate = src[col * 2];
    float up = src[col * 2 + 1];
    destination[idx] = kGateCap * tanhf(gate / kGateCap) * (1.0f / (1.0f + expf(-gate))) * kUpCap * tanhf(up / kUpCap);
}

__global__ void gather_kernel(const float* source, const int* index, float* destination, int rows, int hidden) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int src = index[row];
    for (int col = threadIdx.x; col < hidden; col += blockDim.x) {
        destination[static_cast<long long>(row) * hidden + col] = source[static_cast<long long>(src) * hidden + col];
    }
}

__global__ void scatter_kernel(
    float* destination, const float* source, const int* index, const float* weight, int rows, int hidden
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int dst = index[row];
    float scale = weight[row];
    for (int col = threadIdx.x; col < hidden; col += blockDim.x) {
        atomicAdd(destination + static_cast<long long>(dst) * hidden + col, source[static_cast<long long>(row) * hidden + col] * scale);
    }
}

__global__ void softcap_kernel(float* logits, int rows, int valid, float cap) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    logits[row] = row < valid ? cap * tanhf(logits[row] / cap) : -INFINITY;
}

extern "C" {

API int engine_cast_f16(const void* src, void* dst, int tokens, int cols) {
    long long n = static_cast<long long>(tokens) * cols;
    int threads = 256;
    cast_f16_kernel<<<static_cast<int>((n + threads - 1) / threads), threads, 0, g_stream>>>(
        static_cast<const float*>(src), static_cast<__half*>(dst), tokens, cols);
    return check(cudaGetLastError());
}

API int engine_rmsnorm_f32(
    const void* source, const void* gamma, void* destination,
    int tokens, int bands, int hidden, int src_ys, int dst_ys, int gamma_ys, float eps
) {
    dim3 grid(tokens, bands);
    rmsnorm_f32_kernel<<<grid, 256, 0, g_stream>>>(
        static_cast<const float*>(source), static_cast<const float*>(gamma), static_cast<float*>(destination),
        tokens, hidden, src_ys, dst_ys, gamma_ys, eps);
    return check(cudaGetLastError());
}

API int engine_mix(
    const void* query, const void* v0, const void* v1, const void* v2, const void* v3, const void* v4, const void* v5,
    void* destination, const void* rows, const void* gamma,
    int tokens, int queries, int hidden, int count, float eps, float q_scale, int dst_ys, int copies, int gamma_ys
) {
    dim3 grid(tokens, queries);
    mix_kernel<<<grid, 256, 0, g_stream>>>(
        static_cast<const float*>(query),
        static_cast<const float*>(v0), static_cast<const float*>(v1), static_cast<const float*>(v2),
        static_cast<const float*>(v3), static_cast<const float*>(v4), static_cast<const float*>(v5),
        static_cast<float*>(destination), static_cast<const unsigned*>(rows), static_cast<const float*>(gamma),
        tokens, hidden, count, eps, q_scale, dst_ys, copies, gamma_ys);
    return check(cudaGetLastError());
}

API int engine_pair(const void* stream, const void* message, void* pair, int tokens, int padded, int hidden, float eps) {
    pair_kernel<<<padded, 256, 0, g_stream>>>(
        static_cast<const float*>(stream), static_cast<const float*>(message), static_cast<__half*>(pair),
        tokens, padded, hidden, eps);
    return check(cudaGetLastError());
}

API int engine_blend(const void* stream, const void* message, const void* fg, void* destination, int count, int hidden) {
    int threads = 256;
    blend_kernel<<<(count + threads - 1) / threads, threads, 0, g_stream>>>(
        static_cast<const float*>(stream), static_cast<const float*>(message), static_cast<const float*>(fg),
        static_cast<float*>(destination), count, hidden);
    return check(cudaGetLastError());
}

API int engine_attn_prep(
    void* proj, const void* k_raw, const void* v_raw,
    const void* q_scale, const void* rel_scale,
    const void* k_w, const void* v_w, const void* k_taps, const void* v_taps,
    void* k_state, void* v_state, void* k_cache, void* v_cache,
    int tokens, int pos0, int full, int slot_mask, float eps, float q_clip, float rel_clip
) {
    dim3 grid(tokens, 40);
    attn_prep_kernel<<<grid, 128, 0, g_stream>>>(
        static_cast<float*>(proj), static_cast<const float*>(k_raw), static_cast<const float*>(v_raw),
        static_cast<const float*>(q_scale), static_cast<const float*>(rel_scale),
        static_cast<const float*>(k_w), static_cast<const float*>(v_w),
        static_cast<const float*>(k_taps), static_cast<const float*>(v_taps),
        static_cast<float*>(k_state), static_cast<float*>(v_state),
        static_cast<int8_t*>(k_cache), static_cast<int8_t*>(v_cache),
        tokens, pos0, full, slot_mask, eps, q_clip, rel_clip);
    return check(cudaGetLastError());
}

API int engine_attend(
    const void* proj, const void* k_cache, const void* v_cache, const void* table, const void* sink, void* destination,
    int tokens, int pos0, int window, int slot_mask
) {
    dim3 grid(kHeads, tokens);
    attend_kernel<<<grid, 32, 0, g_stream>>>(
        static_cast<const float*>(proj), static_cast<const int8_t*>(k_cache), static_cast<const int8_t*>(v_cache),
        static_cast<const float*>(table), static_cast<const float*>(sink), static_cast<float*>(destination),
        tokens, pos0, window, slot_mask);
    return check(cudaGetLastError());
}

API int engine_conv_add(const void* raw, const void* weight, void* state, void* sum, int tokens, int channels) {
    int n = tokens * channels;
    int threads = 256;
    conv_add_kernel<<<(n + threads - 1) / threads, threads, 0, g_stream>>>(
        static_cast<const float*>(raw), static_cast<const float*>(weight), static_cast<float*>(state),
        static_cast<float*>(sum), tokens, channels);
    return check(cudaGetLastError());
}

API int engine_conv_tail(const void* raw, void* state, int tokens, int channels, int stride) {
    int threads = 256;
    conv_tail_kernel<<<(channels + threads - 1) / threads, threads, 0, g_stream>>>(
        static_cast<const float*>(raw), static_cast<float*>(state), tokens, channels, stride);
    return check(cudaGetLastError());
}

API int engine_route(const void* logits, const void* bias, void* ids, void* weights, int tokens) {
    route_kernel<<<tokens, kExperts, 0, g_stream>>>(
        static_cast<const float*>(logits), static_cast<const float*>(bias),
        static_cast<unsigned*>(ids), static_cast<float*>(weights), tokens);
    return check(cudaGetLastError());
}

API int engine_swiglu(const void* source, void* destination, int rows, int inner) {
    long long n = static_cast<long long>(rows) * inner;
    int threads = 256;
    swiglu_kernel<<<static_cast<int>((n + threads - 1) / threads), threads, 0, g_stream>>>(
        static_cast<const float*>(source), static_cast<float*>(destination), rows, inner);
    return check(cudaGetLastError());
}

API int engine_gather(const void* source, const void* index, void* destination, int rows, int hidden) {
    gather_kernel<<<rows, 256, 0, g_stream>>>(
        static_cast<const float*>(source), static_cast<const int*>(index), static_cast<float*>(destination), rows, hidden);
    return check(cudaGetLastError());
}

API int engine_scatter(
    void* destination, const void* source, const void* index, const void* weight, int rows, int hidden
) {
    scatter_kernel<<<rows, 256, 0, g_stream>>>(
        static_cast<float*>(destination), static_cast<const float*>(source), static_cast<const int*>(index),
        static_cast<const float*>(weight), rows, hidden);
    return check(cudaGetLastError());
}

__global__ void quant_f32_kernel(const float* source, int8_t* codes, float* scales, int tokens, int inner) {
    int blocks = inner >> 5;
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    int total = tokens * blocks;
    if (id >= total) return;
    int token = id / blocks;
    int block = id - token * blocks;
    const float* row = source + (static_cast<long long>(token) * inner) + block * 32;
    float peak = 0.0f;
    for (int i = 0; i < 32; ++i) peak = fmaxf(peak, fabsf(row[i]));
    float scale = peak > 0.0f ? peak / 127.0f : 0.0f;
    scales[id] = scale;
    float inv = scale == 0.0f ? 0.0f : 1.0f / scale;
    int8_t* out = codes + (static_cast<long long>(token) * inner) + block * 32;
    for (int i = 0; i < 32; ++i) {
        int code = static_cast<int>(rintf(row[i] * inv));
        out[i] = static_cast<int8_t>(max(-127, min(127, code)));
    }
}

__global__ void quant_f16_rows_kernel(const __half* source, int8_t* codes, float* row_scale, int rows, int inner) {
    int row = blockIdx.x;
    if (row >= rows) return;
    __shared__ float scratch[8];
    const __half* src = source + static_cast<long long>(row) * inner;
    float peak = 0.0f;
    for (int col = threadIdx.x; col < inner; col += blockDim.x) {
        peak = fmaxf(peak, fabsf(__half2float(src[col])));
    }
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, off));
    if (lane == 0) scratch[warp] = peak;
    __syncthreads();
    if (warp == 0) {
        float mine = lane < (blockDim.x >> 5) ? scratch[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) mine = fmaxf(mine, __shfl_xor_sync(0xffffffffu, mine, off));
        if (lane == 0) scratch[0] = mine;
    }
    __syncthreads();
    float scale = scratch[0] > 0.0f ? scratch[0] / 127.0f : 0.0f;
    if (threadIdx.x == 0) row_scale[row] = scale;
    float inv = scale == 0.0f ? 0.0f : 1.0f / scale;
    int8_t* dst = codes + static_cast<long long>(row) * inner;
    for (int col = threadIdx.x; col < inner; col += blockDim.x) {
        int code = static_cast<int>(rintf(__half2float(src[col]) * inv));
        dst[col] = static_cast<int8_t>(max(-127, min(127, code)));
    }
}

__global__ void gemv_i8_kernel(
    const int8_t* weight, const float* scale, const int8_t* codes, const float* code_scale, float* destination,
    int tokens, int rows, int inner
) {
    int row = blockIdx.x;
    int token = blockIdx.y;
    if (row >= rows || token >= tokens) return;
    const int4* line = reinterpret_cast<const int4*>(weight + static_cast<long long>(row) * inner);
    const int4* act = reinterpret_cast<const int4*>(codes + static_cast<long long>(token) * inner);
    int vecs = inner >> 4;
    int blocks = inner >> 5;
    float acc = 0.0f;
    for (int vec = threadIdx.x; vec < vecs; vec += 32) {
        acc += static_cast<float>(dot16(line[vec], act[vec])) *
               code_scale[static_cast<long long>(token) * blocks + (vec >> 1)];
    }
    acc = warp_sum(acc);
    if (threadIdx.x == 0) destination[static_cast<long long>(token) * rows + row] = acc * scale[row];
}

API int engine_quant_f32(const void* source, void* codes, void* scales, int tokens, int inner) {
    int blocks = inner >> 5;
    int total = tokens * blocks;
    int threads = 128;
    quant_f32_kernel<<<(total + threads - 1) / threads, threads, 0, g_stream>>>(
        static_cast<const float*>(source), static_cast<int8_t*>(codes), static_cast<float*>(scales), tokens, inner);
    return check(cudaGetLastError());
}

API int engine_quant_f16_rows(const void* source, void* codes, void* scales, int rows, int inner) {
    quant_f16_rows_kernel<<<rows, 256, 0, g_stream>>>(
        static_cast<const __half*>(source), static_cast<int8_t*>(codes), static_cast<float*>(scales), rows, inner);
    return check(cudaGetLastError());
}

API int engine_gemv_i8(
    const void* weight, const void* scale, const void* codes, const void* code_scale, void* destination,
    int tokens, int rows, int inner
) {
    dim3 grid(rows, tokens);
    gemv_i8_kernel<<<grid, 32, 0, g_stream>>>(
        static_cast<const int8_t*>(weight), static_cast<const float*>(scale),
        static_cast<const int8_t*>(codes), static_cast<const float*>(code_scale),
        static_cast<float*>(destination), tokens, rows, inner);
    return check(cudaGetLastError());
}

API int engine_softcap(void* logits, int rows, int valid, float cap) {
    int threads = 256;
    softcap_kernel<<<(rows + threads - 1) / threads, threads, 0, g_stream>>>(
        static_cast<float*>(logits), rows, valid, cap);
    return check(cudaGetLastError());
}

}  // extern "C"
