#include "giggle_cuda_common.cuh"
#include "giggle_arch.cuh"
#include "giggle_q8_1.cuh"

#define QK5_0 32

struct __align__(2) block_q5_0 {
    half d;
    uint8_t qh[4];
    uint8_t qs[QK5_0 / 2];
};

__device__ __forceinline__ float q5_0_pair_dot_lane(
    const block_q5_0* __restrict__ row_blocks,
    const half* __restrict__ x,
    int b,
    int num_blocks,
    int lane
) {
    int b_idx = b + (lane >> 4);
    int j = lane & 15;
    if (b_idx >= num_blocks) return 0.0f;

    float d = __half2float(row_blocks[b_idx].d);
    uint32_t qh;
    memcpy(&qh, row_blocks[b_idx].qh, sizeof(uint32_t));

    uint8_t xh_0 = ((qh >> (j + 0)) << 4) & 0x10;
    uint8_t xh_1 = ((qh >> (j + 12))) & 0x10;

    uint8_t q_byte = row_blocks[b_idx].qs[j];
    int32_t x0 = ((q_byte & 0x0F) | xh_0) - 16;
    int32_t x1 = ((q_byte >> 4) | xh_1) - 16;

    float x0_val = __half2float(x[b_idx * QK5_0 + j]);
    float x1_val = __half2float(x[b_idx * QK5_0 + j + 16]);
    return d * ((float)x0 * x0_val + (float)x1 * x1_val);
}

// 1 warp per output row
template <int ArchPath>
__global__ void gemv_q5_0_kernel(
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

    int num_blocks = K / QK5_0;
    const block_q5_0* row_blocks = ((const block_q5_0*)W_blocks) + (size_t)warp_id * num_blocks;

    float acc = 0.0f;
    for (int b = 0; b < num_blocks; b += 2) {
        acc += q5_0_pair_dot_lane(row_blocks, x, b, num_blocks, lane);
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
__global__ void gemv_q5_0_multirow_block_kernel(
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

    int num_blocks = K / QK5_0;
    const block_q5_0* row_blocks = ((const block_q5_0*)W_blocks) + (size_t)row * num_blocks;

    constexpr int num_warps = GiggleArchTraits<ArchPath>::gemv_threads_per_block / WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;
    int lane = threadIdx.x % WARP_SIZE;

    float acc = 0.0f;
    for (int b = wid * 2; b < num_blocks; b += num_warps * 2) {
        acc += q5_0_pair_dot_lane(row_blocks, x, b, num_blocks, lane);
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

// GEMV for Q5_0 weights writing directly to FP32 logits
template <int ArchPath>
__global__ void gemv_q5_0_f32_kernel(
    const void* __restrict__ W_blocks,
    const half* __restrict__ x,
    float* __restrict__ y,
    int M,
    int K
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
    int lane = threadIdx.x % WARP_SIZE;
    if (warp_id >= M) return;

    int num_blocks = K / QK5_0;
    const block_q5_0* row_blocks = ((const block_q5_0*)W_blocks) + (size_t)warp_id * num_blocks;

    float acc = 0.0f;
    for (int b = 0; b < num_blocks; b += 2) {
        acc += q5_0_pair_dot_lane(row_blocks, x, b, num_blocks, lane);
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        y[warp_id] = acc;
    }
}

__device__ __forceinline__ float q5_0_sub_dot_with_x(
    const block_q5_0& blk,
    const giggle_block_q8_1& xb,
    int x_lo,
    int x_hi,
    int sub
) {
    float d = __half2float(blk.d);
    int j = sub * 4;

    uint32_t qh;
    memcpy(&qh, blk.qh, sizeof(uint32_t));
    uint32_t qs4;
    memcpy(&qs4, blk.qs + j, sizeof(uint32_t));

    uint32_t hlo_bits = (qh >> j) & 0xFu;
    uint32_t hhi_bits = (qh >> (j + 16)) & 0xFu;
    uint32_t hlo_4 = ((hlo_bits & 1u) << 4) | ((hlo_bits & 2u) << 11)
                   | ((hlo_bits & 4u) << 18) | ((hlo_bits & 8u) << 25);
    uint32_t hhi_4 = ((hhi_bits & 1u) << 4) | ((hhi_bits & 2u) << 11)
                   | ((hhi_bits & 4u) << 18) | ((hhi_bits & 8u) << 25);

    int w_lo = (int)((qs4 & 0x0F0F0F0Fu) | hlo_4);
    int w_hi = (int)(((qs4 >> 4) & 0x0F0F0F0Fu) | hhi_4);

    int dot_u = __dp4a(w_lo, x_lo, 0) + __dp4a(w_hi, x_hi, 0);
    float acc = (d * xb.d) * (float)dot_u;
    if (sub == 0) {
        acc -= 16.0f * d * xb.s;
    }
    return acc;
}

__device__ __forceinline__ float q5_0_oct_dot_q8_1_lane(
    const block_q5_0* __restrict__ row_blocks,
    const giggle_block_q8_1* __restrict__ x_q8,
    int b,
    int num_blocks,
    int lane
) {
    // 4 lanes per block_q5_0 -> 8 blocks per warp
    int b_idx = b + (lane >> 2);
    int sub = lane & 3;
    if (b_idx >= num_blocks) return 0.0f;

    int j = sub * 4;
    const giggle_block_q8_1& xb = x_q8[b_idx];
    int x_lo = *reinterpret_cast<const int*>(xb.qs + j);
    int x_hi = *reinterpret_cast<const int*>(xb.qs + j + 16);
    return q5_0_sub_dot_with_x(row_blocks[b_idx], xb, x_lo, x_hi, sub);
}

template <int ArchPath>
__global__ void gemv_gate_up_swiglu_q5_0_q8_1_kernel(
    const void* __restrict__ W_gate,
    const void* __restrict__ W_up,
    const giggle_block_q8_1* __restrict__ x_q8,
    half* __restrict__ y,
    int M,
    int K
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
    int lane = threadIdx.x % WARP_SIZE;
    if (warp_id >= M) return;

    int num_blocks = K / QK5_0;
    const block_q5_0* row_g = ((const block_q5_0*)W_gate) + (size_t)warp_id * num_blocks;
    const block_q5_0* row_u = ((const block_q5_0*)W_up) + (size_t)warp_id * num_blocks;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    int sub = lane & 3;
    int j = sub * 4;
    for (int b = 0; b < num_blocks; b += 8) {
        int b_idx = b + (lane >> 2);
        if (b_idx < num_blocks) {
            const giggle_block_q8_1& xb = x_q8[b_idx];
            int x_lo = *reinterpret_cast<const int*>(xb.qs + j);
            int x_hi = *reinterpret_cast<const int*>(xb.qs + j + 16);
            acc_g += q5_0_sub_dot_with_x(row_g[b_idx], xb, x_lo, x_hi, sub);
            acc_u += q5_0_sub_dot_with_x(row_u[b_idx], xb, x_lo, x_hi, sub);
        }
    }

    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);
    if (lane == 0) {
        float silu_g = acc_g / (1.0f + expf(-acc_g));
        y[warp_id] = __float2half(silu_g * acc_u);
    }
}

template <int ArchPath>
__global__ void gemv_q5_0_q8_1_kernel(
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

    int num_blocks = K / QK5_0;
    const block_q5_0* row_blocks = ((const block_q5_0*)W_blocks) + (size_t)warp_id * num_blocks;

    float acc = 0.0f;
    for (int b = 0; b < num_blocks; b += 8) {
        acc += q5_0_oct_dot_q8_1_lane(row_blocks, x_q8, b, num_blocks, lane);
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (bias) acc += __half2float(bias[warp_id]);
        if (residual) acc += __half2float(residual[warp_id]);
        y[warp_id] = __float2half(acc);
    }
}

template <int ArchPath>
__global__ void gemv_q5_0_q8_1_multirow_block_kernel(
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

    int num_blocks = K / QK5_0;
    const block_q5_0* row_blocks = ((const block_q5_0*)W_blocks) + (size_t)row * num_blocks;

    constexpr int num_warps = GiggleArchTraits<ArchPath>::gemv_threads_per_block / WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;
    int lane = threadIdx.x % WARP_SIZE;

    float acc = 0.0f;
    for (int b = wid * 8; b < num_blocks; b += num_warps * 8) {
        acc += q5_0_oct_dot_q8_1_lane(row_blocks, x_q8, b, num_blocks, lane);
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
static inline void launch_gemv_q5_0_q8_1_arch(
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
    int num_octs = (K / QK5_0 + 7) / 8;

    if (M <= 1024 && num_octs >= warps_per_block) {
        gemv_q5_0_q8_1_multirow_block_kernel<ArchPath><<<M, threads_per_block, 0, stream>>>(
            W_blocks, (const giggle_block_q8_1*)x_q8, bias, residual, y, M, K
        );
    } else {
        int num_blocks = (M + warps_per_block - 1) / warps_per_block;
        gemv_q5_0_q8_1_kernel<ArchPath><<<num_blocks, threads_per_block, 0, stream>>>(
            W_blocks, (const giggle_block_q8_1*)x_q8, bias, residual, y, M, K
        );
    }
}

template <int ArchPath>
static inline void launch_gemv_q5_0_arch(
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
    int num_pairs = (K / QK5_0 + 1) / 2;

    if (M <= 1024 && num_pairs >= warps_per_block) {
        gemv_q5_0_multirow_block_kernel<ArchPath><<<M, threads_per_block, 0, stream>>>(
            W_blocks, x, bias, residual, y, M, K
        );
    } else {
        int num_blocks = (M + warps_per_block - 1) / warps_per_block;
        gemv_q5_0_kernel<ArchPath><<<num_blocks, threads_per_block, 0, stream>>>(
            W_blocks, x, bias, residual, y, M, K
        );
    }
}

extern "C" {

void launch_gemv_q5_0(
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
        launch_gemv_q5_0_arch<75>(W_blocks, x, bias, residual, y, M, K, stream);
    } else if (path == 80) {
        launch_gemv_q5_0_arch<80>(W_blocks, x, bias, residual, y, M, K, stream);
    } else if (path == 89) {
        launch_gemv_q5_0_arch<89>(W_blocks, x, bias, residual, y, M, K, stream);
    } else {
        launch_gemv_q5_0_arch<120>(W_blocks, x, bias, residual, y, M, K, stream);
    }
}

void launch_gemv_q5_0_q8_1(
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
        launch_gemv_q5_0_q8_1_arch<75>(W_blocks, x_q8, bias, residual, y, M, K, stream);
    } else if (path == 80) {
        launch_gemv_q5_0_q8_1_arch<80>(W_blocks, x_q8, bias, residual, y, M, K, stream);
    } else if (path == 89) {
        launch_gemv_q5_0_q8_1_arch<89>(W_blocks, x_q8, bias, residual, y, M, K, stream);
    } else {
        launch_gemv_q5_0_q8_1_arch<120>(W_blocks, x_q8, bias, residual, y, M, K, stream);
    }
}

void launch_gemv_gate_up_swiglu_q5_0_q8_1(
    const void* W_gate,
    const void* W_up,
    const void* x_q8,
    half* y,
    int M,
    int K,
    cudaStream_t stream
) {
    int path = giggle_active_arch_path();
    int threads_per_block = (path == 75) ? 128 : 256;
    int warps_per_block = threads_per_block / WARP_SIZE;
    int num_blocks = (M + warps_per_block - 1) / warps_per_block;
    if (path == 75) {
        gemv_gate_up_swiglu_q5_0_q8_1_kernel<75><<<num_blocks, threads_per_block, 0, stream>>>(
            W_gate, W_up, (const giggle_block_q8_1*)x_q8, y, M, K
        );
    } else {
        gemv_gate_up_swiglu_q5_0_q8_1_kernel<120><<<num_blocks, threads_per_block, 0, stream>>>(
            W_gate, W_up, (const giggle_block_q8_1*)x_q8, y, M, K
        );
    }
}

void launch_gemv_q5_0_f32(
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

    gemv_q5_0_f32_kernel<120><<<num_blocks, threads_per_block, 0, stream>>>(
        W_blocks, x, y, M, K
    );
}

} // extern "C"
