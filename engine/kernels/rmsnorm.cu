#include "giggle_cuda_common.cuh"
#include "giggle_q8_1.cuh"

__device__ __forceinline__ int rms_warp_reduce_sum_int(int val) {
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

// RMSNorm kernel: handles FP16 activations and FP16 weights
__global__ void rmsnorm_fp16_kernel(
    const half* __restrict__ input,
    const half* __restrict__ weight,
    half* __restrict__ output,
    int hidden_size,
    float eps
) {
    int row = blockIdx.x;
    const half* row_in = input + (size_t)row * hidden_size;
    half* row_out = output + (size_t)row * hidden_size;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
        float val = __half2float(row_in[i]);
        sum_sq += val * val;
    }

    __shared__ float s_warp_sums[32];
    float total_sum = block_reduce_sum(sum_sq, s_warp_sums);

    __shared__ float rsqrt_scale;
    if (threadIdx.x == 0) {
        rsqrt_scale = rsqrtf((total_sum / (float)hidden_size) + eps);
    }
    __syncthreads();

    float r = rsqrt_scale;
    for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
        float val = __half2float(row_in[i]);
        float w = __half2float(weight[i]);
        row_out[i] = __float2half(val * r * w);
    }
}

// Fused RMSNorm + Q8_1 quantization kernel (optional FP16 output if output_fp16 != nullptr).
__global__ void rmsnorm_q8_1_kernel(
    const half* __restrict__ input,
    const half* __restrict__ weight,
    half* __restrict__ output_fp16,
    giggle_block_q8_1* __restrict__ output_q8,
    int hidden_size,
    float eps
) {
    int n_half2 = hidden_size >> 1;
    const half2* in2 = reinterpret_cast<const half2*>(input);
    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < n_half2; i += blockDim.x) {
        float2 fv = __half22float2(in2[i]);
        sum_sq += fv.x * fv.x + fv.y * fv.y;
    }

    __shared__ float s_warp_sums[32];
    float total_sum = block_reduce_sum(sum_sq, s_warp_sums);

    __shared__ float rsqrt_scale;
    if (threadIdx.x == 0) {
        rsqrt_scale = rsqrtf((total_sum / (float)hidden_size) + eps);
    }
    __syncthreads();

    float r = rsqrt_scale;
    int num_blocks = hidden_size / QK8_1;
    int num_warps = blockDim.x >> 5;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    for (int b = wid; b < num_blocks; b += num_warps) {
        int idx = b * QK8_1 + lane;
        float norm_val = __half2float(input[idx]) * r * __half2float(weight[idx]);
        if (output_fp16) {
            output_fp16[idx] = __float2half(norm_val);
        }

        float amax = warp_reduce_max(fabsf(norm_val));
        amax = __shfl_sync(0xffffffff, amax, 0);

        float d = amax / 127.0f;
        float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(norm_val * inv_d);
        if (q > 127) q = 127;
        if (q < -127) q = -127;

        output_q8[b].qs[lane] = (int8_t)q;
        int sum_q = rms_warp_reduce_sum_int(q);
        if (lane == 0) {
            output_q8[b].d = d;
            output_q8[b].s = d * (float)sum_q;
        }
    }
}

extern "C" {

void launch_rmsnorm_fp16(
    const half* input,
    const half* weight,
    half* output,
    int batch_size,
    int hidden_size,
    float eps,
    cudaStream_t stream
) {
    int threads = 256;
    if (hidden_size > 2048) threads = 512;
    rmsnorm_fp16_kernel<<<batch_size, threads, 0, stream>>>(
        input, weight, output, hidden_size, eps
    );
}

void launch_rmsnorm_q8_1(
    const half* input,
    const half* weight,
    half* output_fp16,
    void* output_q8,
    int hidden_size,
    float eps,
    cudaStream_t stream
) {
    int threads = 256;
    if (hidden_size > 2048) threads = 512;
    rmsnorm_q8_1_kernel<<<1, threads, 0, stream>>>(
        input, weight, output_fp16, (giggle_block_q8_1*)output_q8, hidden_size, eps
    );
}

} // extern "C"
