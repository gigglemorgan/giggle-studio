#include "giggle_cuda_common.cuh"
#include "giggle_arch.cuh"
#include "giggle_q8_1.cuh"

#define QK8_0 32

struct block_q8_0 {
    half d;
    int8_t qs[QK8_0];
};

__device__ __forceinline__ float q8_0_pair_dot_lane(
    const block_q8_0* __restrict__ row_blocks,
    const half* __restrict__ x,
    int b,
    int num_blocks,
    int lane
) {
    int b_idx = b + (lane >> 4);
    int j = lane & 15;
    if (b_idx >= num_blocks) return 0.0f;

    const block_q8_0& blk = row_blocks[b_idx];
    float d = __half2float(blk.d);
    uint16_t q2 = *reinterpret_cast<const uint16_t*>(blk.qs + 2 * j);
    int8_t q0 = (int8_t)(q2 & 0xFF);
    int8_t q1 = (int8_t)(q2 >> 8);
    half2 xv = *reinterpret_cast<const half2*>(x + b_idx * QK8_0 + 2 * j);
    return d * ((float)q0 * __half2float(__low2half(xv))
              + (float)q1 * __half2float(__high2half(xv)));
}

// 1 warp per output row
template <int ArchPath>
__global__ void gemv_q8_0_kernel(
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

    int num_blocks = K / QK8_0;
    const block_q8_0* row_blocks = ((const block_q8_0*)W_blocks) + (size_t)warp_id * num_blocks;

    float acc = 0.0f;
    for (int b = 0; b < num_blocks; b += 2) {
        acc += q8_0_pair_dot_lane(row_blocks, x, b, num_blocks, lane);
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
__global__ void gemv_q8_0_multirow_block_kernel(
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

    int num_blocks = K / QK8_0;
    const block_q8_0* row_blocks = ((const block_q8_0*)W_blocks) + (size_t)row * num_blocks;

    constexpr int num_warps = GiggleArchTraits<ArchPath>::gemv_threads_per_block / WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;
    int lane = threadIdx.x % WARP_SIZE;

    float acc = 0.0f;
    for (int b = wid * 2; b < num_blocks; b += num_warps * 2) {
        acc += q8_0_pair_dot_lane(row_blocks, x, b, num_blocks, lane);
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

// GEMV for Q8_0 weights writing directly to FP32 logits
template <int ArchPath>
__global__ void gemv_q8_0_f32_kernel(
    const void* __restrict__ W_blocks,
    const half* __restrict__ x,
    float* __restrict__ y,
    int M,
    int K
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
    int lane = threadIdx.x % WARP_SIZE;
    if (warp_id >= M) return;

    int num_blocks = K / QK8_0;
    const block_q8_0* row_blocks = ((const block_q8_0*)W_blocks) + (size_t)warp_id * num_blocks;

    float acc = 0.0f;
    for (int b = 0; b < num_blocks; b += 2) {
        acc += q8_0_pair_dot_lane(row_blocks, x, b, num_blocks, lane);
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        y[warp_id] = acc;
    }
}

__device__ __forceinline__ float q8_0_quad_dot_q8_1_lane(
    const block_q8_0* __restrict__ row_blocks,
    const giggle_block_q8_1* __restrict__ x_q8,
    int b,
    int num_blocks,
    int lane
) {
    // 8 lanes per block_q8_0 -> 4 blocks per warp
    int b_idx = b + (lane >> 3);
    int sub = lane & 7;
    if (b_idx >= num_blocks) return 0.0f;

    const block_q8_0& blk = row_blocks[b_idx];
    int w4;
    memcpy(&w4, blk.qs + sub * 4, sizeof(int));
    int x4 = *reinterpret_cast<const int*>(x_q8[b_idx].qs + sub * 4);
    int dot_i = __dp4a(w4, x4, 0);
    return (__half2float(blk.d) * x_q8[b_idx].d) * (float)dot_i;
}

template <int ArchPath>
__global__ void gemv_q8_0_q8_1_kernel(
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

    int num_blocks = K / QK8_0;
    const block_q8_0* row_blocks = ((const block_q8_0*)W_blocks) + (size_t)warp_id * num_blocks;

    float acc = 0.0f;
    for (int b = 0; b < num_blocks; b += 4) {
        acc += q8_0_quad_dot_q8_1_lane(row_blocks, x_q8, b, num_blocks, lane);
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (bias) acc += __half2float(bias[warp_id]);
        if (residual) acc += __half2float(residual[warp_id]);
        y[warp_id] = __float2half(acc);
    }
}

template <int ArchPath>
__global__ void gemv_q8_0_q8_1_multirow_block_kernel(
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

    int num_blocks = K / QK8_0;
    const block_q8_0* row_blocks = ((const block_q8_0*)W_blocks) + (size_t)row * num_blocks;

    constexpr int num_warps = GiggleArchTraits<ArchPath>::gemv_threads_per_block / WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;
    int lane = threadIdx.x % WARP_SIZE;

    float acc = 0.0f;
    for (int b = wid * 4; b < num_blocks; b += num_warps * 4) {
        acc += q8_0_quad_dot_q8_1_lane(row_blocks, x_q8, b, num_blocks, lane);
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
static inline void launch_gemv_q8_0_q8_1_arch(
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
    int num_quads = (K / QK8_0 + 3) / 4;

    if (M <= 1024 && num_quads >= warps_per_block) {
        gemv_q8_0_q8_1_multirow_block_kernel<ArchPath><<<M, threads_per_block, 0, stream>>>(
            W_blocks, (const giggle_block_q8_1*)x_q8, bias, residual, y, M, K
        );
    } else {
        int num_blocks = (M + warps_per_block - 1) / warps_per_block;
        gemv_q8_0_q8_1_kernel<ArchPath><<<num_blocks, threads_per_block, 0, stream>>>(
            W_blocks, (const giggle_block_q8_1*)x_q8, bias, residual, y, M, K
        );
    }
}

template <int ArchPath>
static inline void launch_gemv_q8_0_arch(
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
    int num_pairs = (K / QK8_0 + 1) / 2;

    if (M <= 1024 && num_pairs >= warps_per_block) {
        gemv_q8_0_multirow_block_kernel<ArchPath><<<M, threads_per_block, 0, stream>>>(
            W_blocks, x, bias, residual, y, M, K
        );
    } else {
        int num_blocks = (M + warps_per_block - 1) / warps_per_block;
        gemv_q8_0_kernel<ArchPath><<<num_blocks, threads_per_block, 0, stream>>>(
            W_blocks, x, bias, residual, y, M, K
        );
    }
}

extern "C" {

void launch_gemv_q8_0(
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
        launch_gemv_q8_0_arch<75>(W_blocks, x, bias, residual, y, M, K, stream);
    } else if (path == 80) {
        launch_gemv_q8_0_arch<80>(W_blocks, x, bias, residual, y, M, K, stream);
    } else if (path == 89) {
        launch_gemv_q8_0_arch<89>(W_blocks, x, bias, residual, y, M, K, stream);
    } else {
        launch_gemv_q8_0_arch<120>(W_blocks, x, bias, residual, y, M, K, stream);
    }
}

void launch_gemv_q8_0_q8_1(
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
        launch_gemv_q8_0_q8_1_arch<75>(W_blocks, x_q8, bias, residual, y, M, K, stream);
    } else if (path == 80) {
        launch_gemv_q8_0_q8_1_arch<80>(W_blocks, x_q8, bias, residual, y, M, K, stream);
    } else if (path == 89) {
        launch_gemv_q8_0_q8_1_arch<89>(W_blocks, x_q8, bias, residual, y, M, K, stream);
    } else {
        launch_gemv_q8_0_q8_1_arch<120>(W_blocks, x_q8, bias, residual, y, M, K, stream);
    }
}

void launch_gemv_q8_0_f32(
    const void* W_blocks,
    const half* x,
    float* y,
    int M,
    int K,
    cudaStream_t stream
) {
    int threads_per_block = 256;
    int warps_per_block = threads_per_block / WARP_SIZE;
    int num_blocks = (M + warps_per_block - 1) / warps_per_block;

    gemv_q8_0_f32_kernel<120><<<num_blocks, threads_per_block, 0, stream>>>(
        W_blocks, x, y, M, K
    );
}

} // extern "C"
