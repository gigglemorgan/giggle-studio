#include "giggle_cuda_common.cuh"
#include "giggle_arch.cuh"
#include "gemv_dot_row.cuh"

#define QK_K 256

struct block_q6_K {
    uint8_t ql[QK_K / 2];
    uint8_t qh[QK_K / 4];
    int8_t  scales[QK_K / 16];
    half    d;
};

__device__ __forceinline__ float q6_k_block_dot_lane(
    const block_q6_K& blk,
    const half* __restrict__ x_blk,
    int lane
) {
    float d = __half2float(blk.d);
    const uint8_t* ql_base = blk.ql;
    const uint8_t* qh_base = blk.qh;
    const int8_t*  sc_base = blk.scales;
    int is = lane >> 4;
    float blk_acc = 0.0f;

    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        const uint8_t* ql = ql_base + n * 64;
        const uint8_t* qh = qh_base + n * 32;
        const int8_t*  sc = sc_base + n * 8;
        int x_offset = n * 128;

        uint8_t ql_a = ql[lane + 0];
        uint8_t ql_b = ql[lane + 32];
        uint8_t qh_v = qh[lane];

        int8_t q1 = (int8_t)((ql_a & 0xF) | (((qh_v >> 0) & 3) << 4)) - 32;
        int8_t q2 = (int8_t)((ql_b & 0xF) | (((qh_v >> 2) & 3) << 4)) - 32;
        int8_t q3 = (int8_t)((ql_a  >> 4) | (((qh_v >> 4) & 3) << 4)) - 32;
        int8_t q4 = (int8_t)((ql_b  >> 4) | (((qh_v >> 6) & 3) << 4)) - 32;

        float x1 = __half2float(x_blk[x_offset + lane +  0]);
        float x2 = __half2float(x_blk[x_offset + lane + 32]);
        float x3 = __half2float(x_blk[x_offset + lane + 64]);
        float x4 = __half2float(x_blk[x_offset + lane + 96]);

        blk_acc += (float)sc[is + 0] * (float)q1 * x1
                 + (float)sc[is + 2] * (float)q2 * x2
                 + (float)sc[is + 4] * (float)q3 * x3
                 + (float)sc[is + 6] * (float)q4 * x4;
    }

    return d * blk_acc;
}

// 1 warp per output row
template <int ArchPath>
__global__ void gemv_q6_k_kernel(
    const void* __restrict__ W_blocks,
    const half* __restrict__ x,
    const half* __restrict__ bias,
    const half* __restrict__ residual,
    half* __restrict__ y,
    int M,
    int K
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
    int lane = threadIdx.x % WARP_SIZE;
    if (warp_id >= M) return;

    int num_blocks = K / QK_K;
    const block_q6_K* row_blocks = ((const block_q6_K*)W_blocks) + (size_t)warp_id * num_blocks;

    float acc = 0.0f;
    for (int b = 0; b < num_blocks; ++b) {
        acc += q6_k_block_dot_lane(row_blocks[b], x + b * QK_K, lane);
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (bias) acc += __half2float(bias[warp_id]);
        if (residual) acc += __half2float(residual[warp_id]);
        y[warp_id] = __float2half(acc);
    }
}

// Multi-warp per output row (1 block per row for smaller M)
template <int ArchPath>
__global__ void gemv_q6_k_multirow_block_kernel(
    const void* __restrict__ W_blocks,
    const half* __restrict__ x,
    const half* __restrict__ bias,
    const half* __restrict__ residual,
    half* __restrict__ y,
    int M,
    int K
) {
    int row = blockIdx.x;
    if (row >= M) return;

    int num_blocks = K / QK_K;
    const block_q6_K* row_blocks = ((const block_q6_K*)W_blocks) + (size_t)row * num_blocks;

    constexpr int num_warps = GiggleArchTraits<ArchPath>::gemv_threads_per_block / WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;
    int lane = threadIdx.x % WARP_SIZE;

    float acc = 0.0f;
    for (int b = wid; b < num_blocks; b += num_warps) {
        acc += q6_k_block_dot_lane(row_blocks[b], x + b * QK_K, lane);
    }

    acc = warp_reduce_sum(acc);
    __shared__ float smem[8];
    if (lane == 0) {
        smem[wid] = acc;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int w = 0; w < num_warps; ++w) {
            total += smem[w];
        }
        if (bias) total += __half2float(bias[row]);
        if (residual) total += __half2float(residual[row]);
        y[row] = __float2half(total);
    }
}

// GEMV for Q6_K weights writing directly to FP32 logits (untied LM head)
template <int ArchPath>
__global__ void gemv_q6_k_f32_kernel(
    const void* __restrict__ W_blocks,
    const half* __restrict__ x,
    float* __restrict__ y,
    int M,
    int K
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
    int lane = threadIdx.x % WARP_SIZE;
    if (warp_id >= M) return;

    int num_blocks = K / QK_K;
    const block_q6_K* row_blocks = ((const block_q6_K*)W_blocks) + (size_t)warp_id * num_blocks;

    float acc = 0.0f;
    for (int b = 0; b < num_blocks; ++b) {
        acc += q6_k_block_dot_lane(row_blocks[b], x + b * QK_K, lane);
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        y[warp_id] = acc;
    }
}

template <int ArchPath>
__global__ void gemv_q6_k_q8_1_kernel(
    const void* __restrict__ W_blocks,
    const giggle_block_q8_1* __restrict__ x_q8,
    const half* __restrict__ bias,
    const half* __restrict__ residual,
    half* __restrict__ y,
    int M,
    int K
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
    int lane = threadIdx.x % WARP_SIZE;
    if (warp_id >= M) return;

    int num_blocks = K / QK_K;
    const giggle_block_q6_K* row_blocks = ((const giggle_block_q6_K*)W_blocks) + (size_t)warp_id * num_blocks;

    float acc = 0.0f;
    for (int b = 0; b < num_blocks; ++b) {
        acc += q6_k_block_dot_q8_1_warp(row_blocks[b], x_q8 + b * 8, lane);
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (bias) acc += __half2float(bias[warp_id]);
        if (residual) acc += __half2float(residual[warp_id]);
        y[warp_id] = __float2half(acc);
    }
}

template <int ArchPath>
__global__ void gemv_q6_k_q8_1_multirow_block_kernel(
    const void* __restrict__ W_blocks,
    const giggle_block_q8_1* __restrict__ x_q8,
    const half* __restrict__ bias,
    const half* __restrict__ residual,
    half* __restrict__ y,
    int M,
    int K
) {
    int row = blockIdx.x;
    if (row >= M) return;

    int num_blocks = K / QK_K;
    const giggle_block_q6_K* row_blocks = ((const giggle_block_q6_K*)W_blocks) + (size_t)row * num_blocks;

    constexpr int num_warps = GiggleArchTraits<ArchPath>::gemv_threads_per_block / WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;
    int lane = threadIdx.x % WARP_SIZE;

    float acc = 0.0f;
    for (int b = wid; b < num_blocks; b += num_warps) {
        acc += q6_k_block_dot_q8_1_warp(row_blocks[b], x_q8 + b * 8, lane);
    }

    acc = warp_reduce_sum(acc);
    __shared__ float smem[8];
    if (lane == 0) smem[wid] = acc;
    __syncthreads();

    if (threadIdx.x == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int w = 0; w < num_warps; ++w) total += smem[w];
        if (bias) total += __half2float(bias[row]);
        if (residual) total += __half2float(residual[row]);
        y[row] = __float2half(total);
    }
}

template <int ArchPath>
static inline void launch_gemv_q6_k_q8_1_arch(
    const void* W_blocks,
    const void* x_q8,
    const half* bias,
    const half* residual,
    half* y,
    int M,
    int K,
    cudaStream_t stream
) {
    constexpr int threads_per_block = GiggleArchTraits<ArchPath>::gemv_threads_per_block;
    constexpr int warps_per_block = threads_per_block / WARP_SIZE;

    if (M <= 1024 && (K / QK_K) >= warps_per_block) {
        gemv_q6_k_q8_1_multirow_block_kernel<ArchPath><<<M, threads_per_block, 0, stream>>>(
            W_blocks, (const giggle_block_q8_1*)x_q8, bias, residual, y, M, K
        );
    } else {
        int num_blocks = (M + warps_per_block - 1) / warps_per_block;
        gemv_q6_k_q8_1_kernel<ArchPath><<<num_blocks, threads_per_block, 0, stream>>>(
            W_blocks, (const giggle_block_q8_1*)x_q8, bias, residual, y, M, K
        );
    }
}

template <int ArchPath>
__global__ void gemv_q6_k_repacked_q8_1_kernel(
    const void* __restrict__ W_repacked,
    const giggle_block_q8_1* __restrict__ x_q8,
    const half* __restrict__ bias,
    const half* __restrict__ residual,
    half* __restrict__ y,
    int M,
    int K
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
    int lane = threadIdx.x % WARP_SIZE;
    if (warp_id >= M) return;

    float acc = dot_row_q6_k_repacked_q8_1(W_repacked, warp_id, M, x_q8, K, lane);
    if (lane == 0) {
        if (bias) acc += __half2float(bias[warp_id]);
        if (residual) acc += __half2float(residual[warp_id]);
        y[warp_id] = __float2half(acc);
    }
}

template <int ArchPath>
__global__ void gemv_q6_k_repacked_q8_1_multirow_block_kernel(
    const void* __restrict__ W_repacked,
    const giggle_block_q8_1* __restrict__ x_q8,
    const half* __restrict__ bias,
    const half* __restrict__ residual,
    half* __restrict__ y,
    int M,
    int K
) {
    int row = blockIdx.x;
    if (row >= M) return;

    int num_blocks = K / QK_K;
    const auto* bodies = (const giggle_block_q6_K_body208*)W_repacked;
    const half* ds = (const half*)(((const uint8_t*)W_repacked) + (size_t)M * num_blocks * sizeof(giggle_block_q6_K_body208));
    const auto* row_bodies = bodies + (size_t)row * num_blocks;
    const half* row_ds = ds + (size_t)row * num_blocks;

    constexpr int num_warps = GiggleArchTraits<ArchPath>::gemv_threads_per_block / WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;
    int lane = threadIdx.x % WARP_SIZE;

    float acc = 0.0f;
    for (int b = wid * 8; b < num_blocks; b += num_warps * 8) {
        acc += q6_k_repacked_oct_dot_q8_1_lane(row_bodies, row_ds, x_q8, b, num_blocks, lane);
    }

    acc = warp_reduce_sum(acc);
    __shared__ float smem[8];
    if (lane == 0) smem[wid] = acc;
    __syncthreads();

    if (threadIdx.x == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int w = 0; w < num_warps; ++w) total += smem[w];
        if (bias) total += __half2float(bias[row]);
        if (residual) total += __half2float(residual[row]);
        y[row] = __float2half(total);
    }
}

template <int ArchPath>
__global__ void gemv_q6_k_repacked_f32_kernel(
    const void* __restrict__ W_repacked,
    const half* __restrict__ x,
    float* __restrict__ y,
    int M,
    int K
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
    int lane = threadIdx.x % WARP_SIZE;
    if (warp_id >= M) return;

    int num_blocks = K / QK_K;
    const auto* bodies = (const giggle_block_q6_K_body208*)W_repacked;
    const half* ds = (const half*)(((const uint8_t*)W_repacked) + (size_t)M * num_blocks * sizeof(giggle_block_q6_K_body208));
    const auto* row_bodies = bodies + (size_t)warp_id * num_blocks;
    const half* row_ds = ds + (size_t)warp_id * num_blocks;

    float acc = 0.0f;
    for (int b = 0; b < num_blocks; ++b) {
        float d = __half2float(row_ds[b]);
        const auto& body = row_bodies[b];
        int is = lane >> 4;
        float blk_acc = 0.0f;
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            const uint8_t* ql = body.ql + n * 64;
            const uint8_t* qh = body.qh + n * 32;
            const int8_t* sc = body.scales + n * 8;
            int x_off = b * QK_K + n * 128;
            uint8_t ql_a = ql[lane + 0];
            uint8_t ql_b = ql[lane + 32];
            uint8_t qh_v = qh[lane];
            int8_t q1 = (int8_t)((ql_a & 0xF) | (((qh_v >> 0) & 3) << 4)) - 32;
            int8_t q2 = (int8_t)((ql_b & 0xF) | (((qh_v >> 2) & 3) << 4)) - 32;
            int8_t q3 = (int8_t)((ql_a >> 4) | (((qh_v >> 4) & 3) << 4)) - 32;
            int8_t q4 = (int8_t)((ql_b >> 4) | (((qh_v >> 6) & 3) << 4)) - 32;
            blk_acc += (float)sc[is + 0] * (float)q1 * __half2float(x[x_off + lane + 0])
                     + (float)sc[is + 2] * (float)q2 * __half2float(x[x_off + lane + 32])
                     + (float)sc[is + 4] * (float)q3 * __half2float(x[x_off + lane + 64])
                     + (float)sc[is + 6] * (float)q4 * __half2float(x[x_off + lane + 96]);
        }
        acc += d * blk_acc;
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[warp_id] = acc;
}

template <int ArchPath>
static inline void launch_gemv_q6_k_repacked_q8_1_arch(
    const void* W_repacked,
    const void* x_q8,
    const half* bias,
    const half* residual,
    half* y,
    int M,
    int K,
    cudaStream_t stream
) {
    constexpr int threads_per_block = GiggleArchTraits<ArchPath>::gemv_threads_per_block;
    constexpr int warps_per_block = threads_per_block / WARP_SIZE;
    int num_octs = (K / QK_K + 7) / 8;

    if (M <= 1024 && num_octs >= warps_per_block) {
        gemv_q6_k_repacked_q8_1_multirow_block_kernel<ArchPath><<<M, threads_per_block, 0, stream>>>(
            W_repacked, (const giggle_block_q8_1*)x_q8, bias, residual, y, M, K
        );
    } else {
        int num_blocks = (M + warps_per_block - 1) / warps_per_block;
        gemv_q6_k_repacked_q8_1_kernel<ArchPath><<<num_blocks, threads_per_block, 0, stream>>>(
            W_repacked, (const giggle_block_q8_1*)x_q8, bias, residual, y, M, K
        );
    }
}

template <int ArchPath>
static inline void launch_gemv_q6_k_arch(
    const void* W_blocks,
    const half* x,
    const half* bias,
    const half* residual,
    half* y,
    int M,
    int K,
    cudaStream_t stream
) {
    constexpr int threads_per_block = GiggleArchTraits<ArchPath>::gemv_threads_per_block;
    constexpr int warps_per_block = threads_per_block / WARP_SIZE;

    if (M <= 1024 && (K / QK_K) >= warps_per_block) {
        gemv_q6_k_multirow_block_kernel<ArchPath><<<M, threads_per_block, 0, stream>>>(
            W_blocks, x, bias, residual, y, M, K
        );
    } else {
        int num_blocks = (M + warps_per_block - 1) / warps_per_block;
        gemv_q6_k_kernel<ArchPath><<<num_blocks, threads_per_block, 0, stream>>>(
            W_blocks, x, bias, residual, y, M, K
        );
    }
}

template <int ArchPath>
static inline void launch_gemv_q6_k_f32_arch(
    const void* W_blocks,
    const half* x,
    float* y,
    int M,
    int K,
    cudaStream_t stream
) {
    constexpr int threads_per_block = GiggleArchTraits<ArchPath>::gemv_threads_per_block;
    constexpr int warps_per_block = threads_per_block / WARP_SIZE;
    int num_blocks = (M + warps_per_block - 1) / warps_per_block;

    gemv_q6_k_f32_kernel<ArchPath><<<num_blocks, threads_per_block, 0, stream>>>(
        W_blocks, x, y, M, K
    );
}

extern "C" {

void launch_gemv_q6_k(
    const void* W_blocks,
    const half* x,
    const half* bias,
    const half* residual,
    half* y,
    int M,
    int K,
    cudaStream_t stream
) {
    int path = giggle_active_arch_path();
    if (path == 75) {
        launch_gemv_q6_k_arch<75>(W_blocks, x, bias, residual, y, M, K, stream);
    } else if (path == 80) {
        launch_gemv_q6_k_arch<80>(W_blocks, x, bias, residual, y, M, K, stream);
    } else if (path == 89) {
        launch_gemv_q6_k_arch<89>(W_blocks, x, bias, residual, y, M, K, stream);
    } else {
        launch_gemv_q6_k_arch<120>(W_blocks, x, bias, residual, y, M, K, stream);
    }
}

void launch_gemv_q6_k_q8_1(
    const void* W_blocks,
    const void* x_q8,
    const half* bias,
    const half* residual,
    half* y,
    int M,
    int K,
    cudaStream_t stream
) {
    int path = giggle_active_arch_path();
    if (path == 75) {
        launch_gemv_q6_k_q8_1_arch<75>(W_blocks, x_q8, bias, residual, y, M, K, stream);
    } else if (path == 80) {
        launch_gemv_q6_k_q8_1_arch<80>(W_blocks, x_q8, bias, residual, y, M, K, stream);
    } else if (path == 89) {
        launch_gemv_q6_k_q8_1_arch<89>(W_blocks, x_q8, bias, residual, y, M, K, stream);
    } else {
        launch_gemv_q6_k_q8_1_arch<120>(W_blocks, x_q8, bias, residual, y, M, K, stream);
    }
}

void launch_gemv_q6_k_repacked_q8_1(
    const void* W_repacked,
    const void* x_q8,
    const half* bias,
    const half* residual,
    half* y,
    int M,
    int K,
    cudaStream_t stream
) {
    int path = giggle_active_arch_path();
    if (path == 75) {
        launch_gemv_q6_k_repacked_q8_1_arch<75>(W_repacked, x_q8, bias, residual, y, M, K, stream);
    } else if (path == 80) {
        launch_gemv_q6_k_repacked_q8_1_arch<80>(W_repacked, x_q8, bias, residual, y, M, K, stream);
    } else if (path == 89) {
        launch_gemv_q6_k_repacked_q8_1_arch<89>(W_repacked, x_q8, bias, residual, y, M, K, stream);
    } else {
        launch_gemv_q6_k_repacked_q8_1_arch<120>(W_repacked, x_q8, bias, residual, y, M, K, stream);
    }
}

void launch_gemv_q6_k_repacked_f32(
    const void* W_repacked,
    const half* x,
    float* y,
    int M,
    int K,
    cudaStream_t stream
) {
    int threads_per_block = 256;
    int warps_per_block = threads_per_block / WARP_SIZE;
    int num_blocks = (M + warps_per_block - 1) / warps_per_block;
    gemv_q6_k_repacked_f32_kernel<120><<<num_blocks, threads_per_block, 0, stream>>>(
        W_repacked, x, y, M, K
    );
}

void launch_gemv_q6_k_f32(
    const void* W_blocks,
    const half* x,
    float* y,
    int M,
    int K,
    cudaStream_t stream
) {
    int path = giggle_active_arch_path();
    if (path == 75) {
        launch_gemv_q6_k_f32_arch<75>(W_blocks, x, y, M, K, stream);
    } else if (path == 80) {
        launch_gemv_q6_k_f32_arch<80>(W_blocks, x, y, M, K, stream);
    } else if (path == 89) {
        launch_gemv_q6_k_f32_arch<89>(W_blocks, x, y, M, K, stream);
    } else {
        launch_gemv_q6_k_f32_arch<120>(W_blocks, x, y, M, K, stream);
    }
}

} // extern "C"
