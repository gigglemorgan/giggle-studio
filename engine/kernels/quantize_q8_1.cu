#include "giggle_cuda_common.cuh"
#include "giggle_q8_1.cuh"

__device__ __forceinline__ int warp_reduce_sum_int(int val) {
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__global__ void quantize_row_q8_1_kernel(
    const half* __restrict__ x,
    giggle_block_q8_1* __restrict__ y,
    int num_blocks
) {
    int block_id = (blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
    int lane = threadIdx.x & (WARP_SIZE - 1);
    if (block_id >= num_blocks) return;

    float v = __half2float(x[block_id * QK8_1 + lane]);
    float amax = warp_reduce_max(fabsf(v));
    amax = __shfl_sync(0xffffffff, amax, 0);

    float d = amax / 127.0f;
    float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * inv_d);
    if (q > 127) q = 127;
    if (q < -127) q = -127;

    y[block_id].qs[lane] = (int8_t)q;
    int sum_q = warp_reduce_sum_int(q);
    if (lane == 0) {
        y[block_id].d = d;
        y[block_id].s = d * (float)sum_q;
    }
}

extern "C" {

void launch_quantize_q8_1(
    const half* x,
    void* y_q8_1,
    int K,
    cudaStream_t stream
) {
    int num_blocks = K / QK8_1;
    if (num_blocks <= 0) return;
    int threads_per_block = 256;
    int warps_per_block = threads_per_block / WARP_SIZE;
    int grid = (num_blocks + warps_per_block - 1) / warps_per_block;
    quantize_row_q8_1_kernel<<<grid, threads_per_block, 0, stream>>>(
        x, (giggle_block_q8_1*)y_q8_1, num_blocks
    );
}

} // extern "C"
