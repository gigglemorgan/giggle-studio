#include "giggle_cuda_common.cuh"
#include "giggle_arch.cuh"
#include "giggle_q8_1.cuh"

#define QK_K 256

struct block_q4_K {
    half d;
    half dmin;
    uint8_t scales[12];
    uint8_t qs[QK_K / 2];
};

// Extract packed 6-bit scale and min for sub-block is (0..7) directly from 3 uint32 words of scales[12].
__device__ __forceinline__ void get_scale_min_k4_u32(
    int is,
    uint32_t s0,
    uint32_t s1,
    uint32_t s2,
    uint8_t& sc,
    uint8_t& m
) {
    if (is < 4) {
        int shift = is * 8;
        sc = (s0 >> shift) & 63;
        m = (s1 >> shift) & 63;
    } else {
        int shift4 = (is - 4) * 8;
        int shift2 = shift4 + 6;
        uint32_t q_byte = (s2 >> shift4) & 0xFF;
        sc = (uint8_t)((q_byte & 0x0F) | (((s0 >> shift2) & 0x03) << 4));
        m = (uint8_t)((q_byte >> 4) | (((s1 >> shift2) & 0x03) << 4));
    }
}

// Compute dot contribution of a single block_q4_K using all 32 warp lanes (lane reads 1x uint32_t = 4 bytes of qs).
__device__ __forceinline__ float q4_k_block_dot_warp(
    const block_q4_K& blk,
    const half* __restrict__ x_blk,
    int lane
) {
    const uint4* hdr_ptr = (const uint4*)(&blk);
    uint4 hdr = *hdr_ptr;
    half2 d_dmin = *reinterpret_cast<const half2*>(&hdr.x);
    float d = __half2float(__low2half(d_dmin));
    float dmin = __half2float(__high2half(d_dmin));

    int j = lane >> 3;        // 0..3
    int k_in_j = (lane & 7) * 4; // 0, 4, ..., 28

    int is = j * 2;
    uint8_t sc1, m1, sc2, m2;
    get_scale_min_k4_u32(is + 0, hdr.y, hdr.z, hdr.w, sc1, m1);
    get_scale_min_k4_u32(is + 1, hdr.y, hdr.z, hdr.w, sc2, m2);

    float d1 = d * (float)sc1;
    float min1 = dmin * (float)m1;
    float d2 = d * (float)sc2;
    float min2 = dmin * (float)m2;

    uint32_t q4 = *((const uint32_t*)(blk.qs + lane * 4));

    int x_off = j * 64 + k_in_j;
    const half2* x_lo_ptr = (const half2*)(x_blk + x_off);
    const half2* x_hi_ptr = (const half2*)(x_blk + x_off + 32);
    half2 xl0 = x_lo_ptr[0];
    half2 xl1 = x_lo_ptr[1];
    half2 xh0 = x_hi_ptr[0];
    half2 xh1 = x_hi_ptr[1];

    float xl_a = __half2float(__low2half(xl0));
    float xl_b = __half2float(__high2half(xl0));
    float xl_c = __half2float(__low2half(xl1));
    float xl_d = __half2float(__high2half(xl1));

    float xh_a = __half2float(__low2half(xh0));
    float xh_b = __half2float(__high2half(xh0));
    float xh_c = __half2float(__low2half(xh1));
    float xh_d = __half2float(__high2half(xh1));

    uint32_t b0 = (q4 >> 0) & 0xFF;
    uint32_t b1 = (q4 >> 8) & 0xFF;
    uint32_t b2 = (q4 >> 16) & 0xFF;
    uint32_t b3 = (q4 >> 24) & 0xFF;

    float dot_lo =
        (float)(b0 & 0x0F) * xl_a +
        (float)(b1 & 0x0F) * xl_b +
        (float)(b2 & 0x0F) * xl_c +
        (float)(b3 & 0x0F) * xl_d;
    float sum_lo = xl_a + xl_b + xl_c + xl_d;

    float dot_hi =
        (float)(b0 >> 4) * xh_a +
        (float)(b1 >> 4) * xh_b +
        (float)(b2 >> 4) * xh_c +
        (float)(b3 >> 4) * xh_d;
    float sum_hi = xh_a + xh_b + xh_c + xh_d;

    return (d1 * dot_lo - min1 * sum_lo) + (d2 * dot_hi - min2 * sum_hi);
}

// 1 warp per output row (for larger M)
template <int ArchPath>
__global__ void gemv_q4_k_kernel(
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
    const block_q4_K* row_blocks = ((const block_q4_K*)W_blocks) + (size_t)warp_id * num_blocks;

    float acc = 0.0f;
    for (int b = 0; b < num_blocks; ++b) {
        acc += q4_k_block_dot_warp(row_blocks[b], x + b * QK_K, lane);
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (bias) acc += __half2float(bias[warp_id]);
        if (residual) acc += __half2float(residual[warp_id]);
        y[warp_id] = __float2half(acc);
    }
}

// Multi-warp per output row (1 block per row, for smaller M to saturate 48 SMs)
template <int ArchPath>
__global__ void gemv_q4_k_multirow_block_kernel(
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
    const block_q4_K* row_blocks = ((const block_q4_K*)W_blocks) + (size_t)row * num_blocks;

    constexpr int num_warps = GiggleArchTraits<ArchPath>::gemv_threads_per_block / WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;
    int lane = threadIdx.x % WARP_SIZE;

    float acc = 0.0f;
    for (int b = wid; b < num_blocks; b += num_warps) {
        acc += q4_k_block_dot_warp(row_blocks[b], x + b * QK_K, lane);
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

// GEMV for Q4_K_M weights writing directly to FP32 logits
template <int ArchPath>
__global__ void gemv_q4_k_f32_kernel(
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
    const block_q4_K* row_blocks = ((const block_q4_K*)W_blocks) + (size_t)warp_id * num_blocks;

    float acc = 0.0f;
    for (int b = 0; b < num_blocks; ++b) {
        acc += q4_k_block_dot_warp(row_blocks[b], x + b * QK_K, lane);
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        y[warp_id] = acc;
    }
}

__device__ __forceinline__ float q4_k_block_dot_q8_1_warp(
    const block_q4_K& blk,
    const giggle_block_q8_1* __restrict__ x_q8_blk,
    int lane
) {
    uint4 hdr = *((const uint4*)(&blk));
    half2 d_dmin = *reinterpret_cast<const half2*>(&hdr.x);
    float d = __half2float(__low2half(d_dmin));
    float dmin = __half2float(__high2half(d_dmin));

    int j = lane >> 3;
    int k_in_j = (lane & 7) * 4;

    int is = j * 2;
    uint8_t sc1, m1, sc2, m2;
    get_scale_min_k4_u32(is + 0, hdr.y, hdr.z, hdr.w, sc1, m1);
    get_scale_min_k4_u32(is + 1, hdr.y, hdr.z, hdr.w, sc2, m2);

    uint32_t q4 = *((const uint32_t*)(blk.qs + lane * 4));
    int w_lo = (int)(q4 & 0x0F0F0F0Fu);
    int w_hi = (int)((q4 >> 4) & 0x0F0F0F0Fu);

    const giggle_block_q8_1& x0 = x_q8_blk[j * 2 + 0];
    const giggle_block_q8_1& x1 = x_q8_blk[j * 2 + 1];
    int x_lo = *reinterpret_cast<const int*>(x0.qs + k_in_j);
    int x_hi = *reinterpret_cast<const int*>(x1.qs + k_in_j);

    int dot_lo = __dp4a(w_lo, x_lo, 0);
    int dot_hi = __dp4a(w_hi, x_hi, 0);

    float acc = (d * (float)sc1 * x0.d) * (float)dot_lo
              + (d * (float)sc2 * x1.d) * (float)dot_hi;
    if ((lane & 7) == 0) {
        acc -= dmin * ((float)m1 * x0.s + (float)m2 * x1.s);
    }
    return acc;
}

__device__ __forceinline__ float q4_k_sub_dot_with_x(
    const block_q4_K& blk,
    const giggle_block_q8_1& x0,
    const giggle_block_q8_1& x1,
    uint4 x_lo,
    uint4 x_hi,
    int j,
    int sub
) {
    uint4 hdr = *reinterpret_cast<const uint4*>(&blk);
    half2 d_dmin = *reinterpret_cast<const half2*>(&hdr.x);
    float d = __half2float(__low2half(d_dmin));
    float dmin = __half2float(__high2half(d_dmin));

    uint8_t sc1, m1, sc2, m2;
    get_scale_min_k4_u32(j * 2 + 0, hdr.y, hdr.z, hdr.w, sc1, m1);
    get_scale_min_k4_u32(j * 2 + 1, hdr.y, hdr.z, hdr.w, sc2, m2);

    uint4 q16 = *reinterpret_cast<const uint4*>(blk.qs + sub * 16);

    int dot_lo = __dp4a((int)(q16.x & 0x0F0F0F0Fu), (int)x_lo.x, 0);
    dot_lo     = __dp4a((int)(q16.y & 0x0F0F0F0Fu), (int)x_lo.y, dot_lo);
    dot_lo     = __dp4a((int)(q16.z & 0x0F0F0F0Fu), (int)x_lo.z, dot_lo);
    dot_lo     = __dp4a((int)(q16.w & 0x0F0F0F0Fu), (int)x_lo.w, dot_lo);

    int dot_hi = __dp4a((int)((q16.x >> 4) & 0x0F0F0F0Fu), (int)x_hi.x, 0);
    dot_hi     = __dp4a((int)((q16.y >> 4) & 0x0F0F0F0Fu), (int)x_hi.y, dot_hi);
    dot_hi     = __dp4a((int)((q16.z >> 4) & 0x0F0F0F0Fu), (int)x_hi.z, dot_hi);
    dot_hi     = __dp4a((int)((q16.w >> 4) & 0x0F0F0F0Fu), (int)x_hi.w, dot_hi);

    float acc = (d * (float)sc1 * x0.d) * (float)dot_lo
              + (d * (float)sc2 * x1.d) * (float)dot_hi;
    if ((sub & 1) == 0) {
        acc -= dmin * ((float)m1 * x0.s + (float)m2 * x1.s);
    }
    return acc;
}

__device__ __forceinline__ float q4_k_quad_dot_q8_1_lane(
    const block_q4_K* __restrict__ row_blocks,
    const giggle_block_q8_1* __restrict__ x_q8,
    int b,
    int num_blocks,
    int lane
) {
    // 8 lanes per block_q4_K -> 4 blocks processed in parallel per warp with 128-bit uint4 loads
    int b_idx = b + (lane >> 3);
    if (b_idx >= num_blocks) return 0.0f;

    int sub = lane & 7;         // 0..7 (16B slice of qs[128])
    int j = sub >> 1;           // 0..3
    int h_off = (sub & 1) * 16; // 0 or 16

    const giggle_block_q8_1* x_blk = x_q8 + b_idx * 8;
    const giggle_block_q8_1& x0 = x_blk[j * 2 + 0];
    const giggle_block_q8_1& x1 = x_blk[j * 2 + 1];

    uint4 x_lo = *reinterpret_cast<const uint4*>(x0.qs + h_off);
    uint4 x_hi = *reinterpret_cast<const uint4*>(x1.qs + h_off);

    return q4_k_sub_dot_with_x(row_blocks[b_idx], x0, x1, x_lo, x_hi, j, sub);
}

template <int ArchPath>
__global__ void gemv_gate_up_swiglu_q4_k_q8_1_kernel(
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

    int num_blocks = K / QK_K;
    const block_q4_K* row_g = ((const block_q4_K*)W_gate) + (size_t)warp_id * num_blocks;
    const block_q4_K* row_u = ((const block_q4_K*)W_up) + (size_t)warp_id * num_blocks;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    int sub = lane & 7;
    int j = sub >> 1;
    int h_off = (sub & 1) * 16;

    for (int b = 0; b < num_blocks; b += 4) {
        int b_idx = b + (lane >> 3);
        if (b_idx < num_blocks) {
            const giggle_block_q8_1* x_blk = x_q8 + b_idx * 8;
            const giggle_block_q8_1& x0 = x_blk[j * 2 + 0];
            const giggle_block_q8_1& x1 = x_blk[j * 2 + 1];
            uint4 x_lo = *reinterpret_cast<const uint4*>(x0.qs + h_off);
            uint4 x_hi = *reinterpret_cast<const uint4*>(x1.qs + h_off);
            acc_g += q4_k_sub_dot_with_x(row_g[b_idx], x0, x1, x_lo, x_hi, j, sub);
            acc_u += q4_k_sub_dot_with_x(row_u[b_idx], x0, x1, x_lo, x_hi, j, sub);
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
__global__ void gemv_q4_k_q8_1_kernel(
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
    const block_q4_K* row_blocks = ((const block_q4_K*)W_blocks) + (size_t)warp_id * num_blocks;

    float acc = 0.0f;
    for (int b = 0; b < num_blocks; b += 4) {
        acc += q4_k_quad_dot_q8_1_lane(row_blocks, x_q8, b, num_blocks, lane);
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (bias) acc += __half2float(bias[warp_id]);
        if (residual) acc += __half2float(residual[warp_id]);
        y[warp_id] = __float2half(acc);
    }
}

template <int ArchPath>
__global__ void gemv_q4_k_q8_1_multirow_block_kernel(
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
    const block_q4_K* row_blocks = ((const block_q4_K*)W_blocks) + (size_t)row * num_blocks;

    constexpr int num_warps = GiggleArchTraits<ArchPath>::gemv_threads_per_block / WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;
    int lane = threadIdx.x % WARP_SIZE;

    float acc = 0.0f;
    for (int b = wid; b < num_blocks; b += num_warps) {
        acc += q4_k_block_dot_q8_1_warp(row_blocks[b], x_q8 + b * 8, lane);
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

template <int ArchPath>
static inline void launch_gemv_q4_k_q8_1_arch(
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
        gemv_q4_k_q8_1_multirow_block_kernel<ArchPath><<<M, threads_per_block, 0, stream>>>(
            W_blocks, (const giggle_block_q8_1*)x_q8, bias, residual, y, M, K
        );
    } else {
        int num_blocks = (M + warps_per_block - 1) / warps_per_block;
        gemv_q4_k_q8_1_kernel<ArchPath><<<num_blocks, threads_per_block, 0, stream>>>(
            W_blocks, (const giggle_block_q8_1*)x_q8, bias, residual, y, M, K
        );
    }
}

template <int ArchPath>
static inline void launch_gemv_q4_k_arch(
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
        gemv_q4_k_multirow_block_kernel<ArchPath><<<M, threads_per_block, 0, stream>>>(
            W_blocks, x, bias, residual, y, M, K
        );
    } else {
        int num_blocks = (M + warps_per_block - 1) / warps_per_block;
        gemv_q4_k_kernel<ArchPath><<<num_blocks, threads_per_block, 0, stream>>>(
            W_blocks, x, bias, residual, y, M, K
        );
    }
}

template <int ArchPath>
static inline void launch_gemv_q4_k_f32_arch(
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

    gemv_q4_k_f32_kernel<ArchPath><<<num_blocks, threads_per_block, 0, stream>>>(
        W_blocks, x, y, M, K
    );
}

extern "C" {

void launch_gemv_q4_k(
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
        launch_gemv_q4_k_arch<75>(W_blocks, x, bias, residual, y, M, K, stream);
    } else if (path == 80) {
        launch_gemv_q4_k_arch<80>(W_blocks, x, bias, residual, y, M, K, stream);
    } else if (path == 89) {
        launch_gemv_q4_k_arch<89>(W_blocks, x, bias, residual, y, M, K, stream);
    } else {
        launch_gemv_q4_k_arch<120>(W_blocks, x, bias, residual, y, M, K, stream);
    }
}

void launch_gemv_q4_k_q8_1(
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
        launch_gemv_q4_k_q8_1_arch<75>(W_blocks, x_q8, bias, residual, y, M, K, stream);
    } else if (path == 80) {
        launch_gemv_q4_k_q8_1_arch<80>(W_blocks, x_q8, bias, residual, y, M, K, stream);
    } else if (path == 89) {
        launch_gemv_q4_k_q8_1_arch<89>(W_blocks, x_q8, bias, residual, y, M, K, stream);
    } else {
        launch_gemv_q4_k_q8_1_arch<120>(W_blocks, x_q8, bias, residual, y, M, K, stream);
    }
}

void launch_gemv_gate_up_swiglu_q4_k_q8_1(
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
        gemv_gate_up_swiglu_q4_k_q8_1_kernel<75><<<num_blocks, threads_per_block, 0, stream>>>(
            W_gate, W_up, (const giggle_block_q8_1*)x_q8, y, M, K
        );
    } else {
        gemv_gate_up_swiglu_q4_k_q8_1_kernel<120><<<num_blocks, threads_per_block, 0, stream>>>(
            W_gate, W_up, (const giggle_block_q8_1*)x_q8, y, M, K
        );
    }
}

void launch_gemv_q4_k_f32(
    const void* W_blocks,
    const half* x,
    float* y,
    int M,
    int K,
    cudaStream_t stream
) {
    int path = giggle_active_arch_path();
    if (path == 75) {
        launch_gemv_q4_k_f32_arch<75>(W_blocks, x, y, M, K, stream);
    } else if (path == 80) {
        launch_gemv_q4_k_f32_arch<80>(W_blocks, x, y, M, K, stream);
    } else if (path == 89) {
        launch_gemv_q4_k_f32_arch<89>(W_blocks, x, y, M, K, stream);
    } else {
        launch_gemv_q4_k_f32_arch<120>(W_blocks, x, y, M, K, stream);
    }
}

} // extern "C"
