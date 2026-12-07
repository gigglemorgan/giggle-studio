#include "giggle_cuda_common.cuh"

// Rotary Positional Embedding kernel supporting both:
//   rope_type == 0 (NORM): consecutive interleaved pairs (2i, 2i+1), e.g., Llama
//   rope_type == 2 (NEOX): split-half pairs (i, i + head_dim/2), e.g., Qwen2
// Optional freq_factors [head_dim/2] divisor supports Llama 3.1 rope_freqs.weight.
// Writes rotated K and unrotated V directly into the KV cache.
__global__ void rope_kernel(
    half* __restrict__ q,
    half* __restrict__ k,
    const half* __restrict__ v,
    half* __restrict__ k_cache,
    half* __restrict__ v_cache,
    int pos,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    float freq_base,
    int rope_type,
    const float* __restrict__ freq_factors
) {
    int half_dim = head_dim / 2;
    int head_idx = blockIdx.y;
    int i = threadIdx.x; // pair index in 0..half_dim-1

    if (i >= half_dim) return;

    float freq_factor = freq_factors ? freq_factors[i] : 1.0f;
    float theta = (float)pos * __expf(-((float)(2 * i) / (float)head_dim) * __logf(freq_base)) / freq_factor;
    float cos_th = __cosf(theta);
    float sin_th = __sinf(theta);

    int idx1 = (rope_type == 0) ? (2 * i) : i;
    int idx2 = (rope_type == 0) ? (2 * i + 1) : (i + half_dim);

    // Apply to Q heads
    if (head_idx < num_q_heads) {
        int q_offset = head_idx * head_dim;
        float x1 = __half2float(q[q_offset + idx1]);
        float x2 = __half2float(q[q_offset + idx2]);

        q[q_offset + idx1] = __float2half(x1 * cos_th - x2 * sin_th);
        q[q_offset + idx2] = __float2half(x1 * sin_th + x2 * cos_th);
    }

    // Apply to K heads and write K/V into KV cache
    if (head_idx < num_kv_heads) {
        int k_offset = head_idx * head_dim;
        float x1 = __half2float(k[k_offset + idx1]);
        float x2 = __half2float(k[k_offset + idx2]);

        half rot1 = __float2half(x1 * cos_th - x2 * sin_th);
        half rot2 = __float2half(x1 * sin_th + x2 * cos_th);

        k[k_offset + idx1] = rot1;
        k[k_offset + idx2] = rot2;

        if (k_cache) {
            int cache_offset = (pos * num_kv_heads + head_idx) * head_dim;
            k_cache[cache_offset + idx1] = rot1;
            k_cache[cache_offset + idx2] = rot2;
        }

        if (v && v_cache) {
            int cache_offset = (pos * num_kv_heads + head_idx) * head_dim;
            v_cache[cache_offset + idx1] = v[k_offset + idx1];
            v_cache[cache_offset + idx2] = v[k_offset + idx2];
        }
    }
}

extern "C" {

void launch_rope_ex(
    half* q,
    half* k,
    const half* v,
    half* k_cache,
    half* v_cache,
    int pos,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    float freq_base,
    int rope_type,
    const float* freq_factors,
    cudaStream_t stream
) {
    dim3 grid(1, max(num_q_heads, num_kv_heads));
    int half_dim = head_dim / 2;
    int threads = ((half_dim + 31) / 32) * 32;

    rope_kernel<<<grid, threads, 0, stream>>>(
        q, k, v, k_cache, v_cache, pos, num_q_heads, num_kv_heads, head_dim,
        freq_base, rope_type, freq_factors
    );
}

void launch_rope(
    half* q,
    half* k,
    const half* v,
    half* k_cache,
    half* v_cache,
    int pos,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    float freq_base,
    cudaStream_t stream
) {
    launch_rope_ex(
        q, k, v, k_cache, v_cache, pos, num_q_heads, num_kv_heads, head_dim,
        freq_base, 2, nullptr, stream
    );
}

} // extern "C"
