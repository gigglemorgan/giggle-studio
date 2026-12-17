#include "gemv_dot_row.cuh"

namespace {

struct FusedArgMaxPair {
    float val;
    int idx;
};

__device__ __forceinline__ FusedArgMaxPair warp_reduce_fused_argmax(FusedArgMaxPair p) {
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        float other_val = __shfl_down_sync(0xffffffff, p.val, offset);
        int other_idx = __shfl_down_sync(0xffffffff, p.idx, offset);
        if (other_val > p.val || (other_val == p.val && other_idx < p.idx)) {
            p.val = other_val;
            p.idx = other_idx;
        }
    }
    return p;
}

template <int W_TYPE>
__device__ __forceinline__ float dispatch_dot_row(
    const void* __restrict__ W,
    int row,
    const half* __restrict__ x,
    int K,
    int lane
) {
    if constexpr (W_TYPE == 1) {
        return dot_row_f16(((const half*)W) + (size_t)row * K, x, K, lane);
    } else if constexpr (W_TYPE == 6) {
        size_t row_bytes = (size_t)(K / 32) * sizeof(giggle_block_q5_0);
        return dot_row_q5_0(((const uint8_t*)W) + (size_t)row * row_bytes, x, K, lane);
    } else if constexpr (W_TYPE == 8) {
        size_t row_bytes = (size_t)(K / 32) * sizeof(giggle_block_q8_0);
        return dot_row_q8_0(((const uint8_t*)W) + (size_t)row * row_bytes, x, K, lane);
    } else if constexpr (W_TYPE == 12) {
        size_t row_bytes = (size_t)(K / 256) * sizeof(giggle_block_q4_K);
        return dot_row_q4_k(((const uint8_t*)W) + (size_t)row * row_bytes, x, K, lane);
    } else {
        size_t row_bytes = (size_t)(K / 256) * sizeof(giggle_block_q6_K);
        return dot_row_q6_k(((const uint8_t*)W) + (size_t)row * row_bytes, x, K, lane);
    }
}

template <int W_TYPE>
__global__ void fused_lm_head_argmax_stage1_kernel(
    const void* __restrict__ W,
    const half* __restrict__ x,
    int M,
    int K,
    float* __restrict__ partial_vals,
    int32_t* __restrict__ partial_ids
) {
    int warps_per_block = blockDim.x >> 5;
    int warp_in_block = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int global_warp = blockIdx.x * warps_per_block + warp_in_block;
    int total_warps = gridDim.x * warps_per_block;

    FusedArgMaxPair best = {-3.4e38f, 0};
    for (int row = global_warp; row < M; row += total_warps) {
        float val = dispatch_dot_row<W_TYPE>(W, row, x, K, lane);
        if (lane == 0 && (val > best.val || (val == best.val && row < best.idx))) {
            best.val = val;
            best.idx = row;
        }
    }

    __shared__ FusedArgMaxPair s_warp_best[32];
    if (lane == 0) {
        s_warp_best[warp_in_block] = best;
    }
    __syncthreads();

    if (warp_in_block == 0) {
        FusedArgMaxPair blk_best = (lane < warps_per_block) ? s_warp_best[lane] : FusedArgMaxPair{-3.4e38f, 0};
        blk_best = warp_reduce_fused_argmax(blk_best);
        if (lane == 0) {
            partial_vals[blockIdx.x] = blk_best.val;
            partial_ids[blockIdx.x] = blk_best.idx;
        }
    }
}

template <int W_TYPE>
__device__ __forceinline__ float dispatch_dot_row_q8_1(
    const void* __restrict__ W,
    int row,
    int M,
    const giggle_block_q8_1* __restrict__ x_q8,
    int K,
    int lane
) {
    if constexpr (W_TYPE == 6) {
        size_t row_bytes = (size_t)(K / 32) * sizeof(giggle_block_q5_0);
        return dot_row_q5_0_q8_1(((const uint8_t*)W) + (size_t)row * row_bytes, x_q8, K, lane);
    } else if constexpr (W_TYPE == 8) {
        size_t row_bytes = (size_t)(K / 32) * sizeof(giggle_block_q8_0);
        return dot_row_q8_0_q8_1(((const uint8_t*)W) + (size_t)row * row_bytes, x_q8, K, lane);
    } else if constexpr (W_TYPE == 12) {
        size_t row_bytes = (size_t)(K / 256) * sizeof(giggle_block_q4_K);
        return dot_row_q4_k_q8_1(((const uint8_t*)W) + (size_t)row * row_bytes, x_q8, K, lane);
    } else if constexpr (W_TYPE == 114) {
        return dot_row_q6_k_repacked_q8_1(W, row, M, x_q8, K, lane);
    } else {
        size_t row_bytes = (size_t)(K / 256) * sizeof(giggle_block_q6_K);
        return dot_row_q6_k_q8_1(((const uint8_t*)W) + (size_t)row * row_bytes, x_q8, K, lane);
    }
}

template <int W_TYPE>
__global__ void fused_lm_head_argmax_q8_1_stage1_kernel(
    const void* __restrict__ W,
    const giggle_block_q8_1* __restrict__ x_q8,
    int M,
    int K,
    float* __restrict__ partial_vals,
    int32_t* __restrict__ partial_ids
) {
    int warps_per_block = blockDim.x >> 5;
    int warp_in_block = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int global_warp = blockIdx.x * warps_per_block + warp_in_block;
    int total_warps = gridDim.x * warps_per_block;

    FusedArgMaxPair best = {-3.4e38f, 0};
    for (int row = global_warp; row < M; row += total_warps) {
        float val = dispatch_dot_row_q8_1<W_TYPE>(W, row, M, x_q8, K, lane);
        if (lane == 0 && (val > best.val || (val == best.val && row < best.idx))) {
            best.val = val;
            best.idx = row;
        }
    }

    __shared__ FusedArgMaxPair s_warp_best[32];
    if (lane == 0) s_warp_best[warp_in_block] = best;
    __syncthreads();

    if (warp_in_block == 0) {
        FusedArgMaxPair blk_best = (lane < warps_per_block) ? s_warp_best[lane] : FusedArgMaxPair{-3.4e38f, 0};
        blk_best = warp_reduce_fused_argmax(blk_best);
        if (lane == 0) {
            partial_vals[blockIdx.x] = blk_best.val;
            partial_ids[blockIdx.x] = blk_best.idx;
        }
    }
}

__global__ void fused_lm_head_argmax_stage2_kernel(
    const float* __restrict__ partial_vals,
    const int32_t* __restrict__ partial_ids,
    int count,
    int32_t* __restrict__ out_token
) {
    FusedArgMaxPair best = {-3.4e38f, 0};
    for (int i = threadIdx.x; i < count; i += blockDim.x) {
        float v = partial_vals[i];
        int id = partial_ids[i];
        if (v > best.val || (v == best.val && id < best.idx)) {
            best.val = v;
            best.idx = id;
        }
    }
    best = warp_reduce_fused_argmax(best);

    __shared__ FusedArgMaxPair s_mem[32];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) s_mem[wid] = best;
    __syncthreads();

    if (wid == 0) {
        int num_warps = blockDim.x >> 5;
        FusedArgMaxPair final_best = (lane < num_warps) ? s_mem[lane] : FusedArgMaxPair{-3.4e38f, 0};
        final_best = warp_reduce_fused_argmax(final_best);
        if (lane == 0) {
            *out_token = final_best.idx;
        }
    }
}

} // namespace

extern "C" {

int launch_lm_head_argmax(
    const void* W,
    int32_t w_type,
    const half* x,
    int M,
    int K,
    float* d_partial_vals,
    int32_t* d_partial_ids,
    int32_t* d_out_token,
    cudaStream_t stream
) {
    const int threads = 256;
    const int warps_per_block = threads / 32;
    int max_blocks = (M + warps_per_block - 1) / warps_per_block;
    int grid_blocks = max_blocks < 256 ? max_blocks : 256;
    if (grid_blocks < 1) grid_blocks = 1;

    if (w_type == 1) {
        fused_lm_head_argmax_stage1_kernel<1><<<grid_blocks, threads, 0, stream>>>(
            W, x, M, K, d_partial_vals, d_partial_ids
        );
    } else if (w_type == 6) {
        fused_lm_head_argmax_stage1_kernel<6><<<grid_blocks, threads, 0, stream>>>(
            W, x, M, K, d_partial_vals, d_partial_ids
        );
    } else if (w_type == 8) {
        fused_lm_head_argmax_stage1_kernel<8><<<grid_blocks, threads, 0, stream>>>(
            W, x, M, K, d_partial_vals, d_partial_ids
        );
    } else if (w_type == 12) {
        fused_lm_head_argmax_stage1_kernel<12><<<grid_blocks, threads, 0, stream>>>(
            W, x, M, K, d_partial_vals, d_partial_ids
        );
    } else if (w_type == 14) {
        fused_lm_head_argmax_stage1_kernel<14><<<grid_blocks, threads, 0, stream>>>(
            W, x, M, K, d_partial_vals, d_partial_ids
        );
    } else {
        return 0;
    }

    fused_lm_head_argmax_stage2_kernel<<<1, 256, 0, stream>>>(
        d_partial_vals, d_partial_ids, grid_blocks, d_out_token
    );

    int h_token = 0;
    CUDA_CHECK(cudaMemcpyAsync(&h_token, d_out_token, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return h_token;
}

int launch_lm_head_argmax_q8_1(
    const void* W,
    int32_t w_type,
    const void* x_q8,
    int M,
    int K,
    float* d_partial_vals,
    int32_t* d_partial_ids,
    int32_t* d_out_token,
    cudaStream_t stream
) {
    const int threads = 256;
    const int warps_per_block = threads / 32;
    int max_blocks = (M + warps_per_block - 1) / warps_per_block;
    int grid_blocks = max_blocks < 256 ? max_blocks : 256;
    if (grid_blocks < 1) grid_blocks = 1;

    const auto* xq = (const giggle_block_q8_1*)x_q8;
    if (w_type == 6) {
        fused_lm_head_argmax_q8_1_stage1_kernel<6><<<grid_blocks, threads, 0, stream>>>(
            W, xq, M, K, d_partial_vals, d_partial_ids
        );
    } else if (w_type == 8) {
        fused_lm_head_argmax_q8_1_stage1_kernel<8><<<grid_blocks, threads, 0, stream>>>(
            W, xq, M, K, d_partial_vals, d_partial_ids
        );
    } else if (w_type == 12) {
        fused_lm_head_argmax_q8_1_stage1_kernel<12><<<grid_blocks, threads, 0, stream>>>(
            W, xq, M, K, d_partial_vals, d_partial_ids
        );
    } else if (w_type == 14) {
        fused_lm_head_argmax_q8_1_stage1_kernel<14><<<grid_blocks, threads, 0, stream>>>(
            W, xq, M, K, d_partial_vals, d_partial_ids
        );
    } else if (w_type == 114) {
        fused_lm_head_argmax_q8_1_stage1_kernel<114><<<grid_blocks, threads, 0, stream>>>(
            W, xq, M, K, d_partial_vals, d_partial_ids
        );
    } else {
        return 0;
    }

    fused_lm_head_argmax_stage2_kernel<<<1, 256, 0, stream>>>(
        d_partial_vals, d_partial_ids, grid_blocks, d_out_token
    );

    int h_token = 0;
    CUDA_CHECK(cudaMemcpyAsync(&h_token, d_out_token, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return h_token;
}

} // extern "C"
