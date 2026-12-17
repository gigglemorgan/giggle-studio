#include "giggle_cuda_common.cuh"
#include "giggle_engine.h"

static __device__ __forceinline__ size_t kv_vec_bytes_dev(int kv_type, int head_dim) {
    if (kv_type == GIGGLE_KV_TYPE_Q8_0) {
        return (size_t)head_dim + (size_t)(head_dim / 32) * sizeof(half);
    }
    if (kv_type == GIGGLE_KV_TYPE_Q4_0) {
        return (size_t)(head_dim / 2) + (size_t)(head_dim / 32) * sizeof(half);
    }
    return (size_t)head_dim * sizeof(half);
}

static __device__ __forceinline__ void write_kv_vec_quantized(
    const float* __restrict__ s_vec,
    uint8_t* __restrict__ dst_vec,
    int kv_type,
    int head_dim,
    int tid,
    int n_threads
) {
    if (kv_type == GIGGLE_KV_TYPE_F16) {
        half* dst_h = (half*)dst_vec;
        for (int d = tid; d < head_dim; d += n_threads) {
            dst_h[d] = __float2half(s_vec[d]);
        }
        return;
    }

    int num_blocks = head_dim / 32;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int num_warps = n_threads >> 5;

    if (kv_type == GIGGLE_KV_TYPE_Q8_0) {
        int8_t* qs = (int8_t*)dst_vec;
        half* scales = (half*)(dst_vec + head_dim);
        for (int b = warp_id; b < num_blocks; b += num_warps) {
            float x = s_vec[b * 32 + lane];
            float amax = fabsf(x);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
            }
            float d = amax / 127.0f;
            float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(x * inv_d);
            q = max(-127, min(127, q));
            qs[b * 32 + lane] = (int8_t)q;
            if (lane == 0) {
                scales[b] = __float2half(d);
            }
        }
        return;
    }

    if (kv_type == GIGGLE_KV_TYPE_Q4_0) {
        uint8_t* qs = dst_vec;
        half* scales = (half*)(dst_vec + head_dim / 2);
        for (int b = warp_id; b < num_blocks; b += num_warps) {
            float x = s_vec[b * 32 + lane];
            // Find signed value with largest magnitude across the 32-element block
            float max_signed = x;
            float max_abs = fabsf(x);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float other_signed = __shfl_xor_sync(0xffffffff, max_signed, off);
                float other_abs = fabsf(other_signed);
                if (other_abs > max_abs) {
                    max_abs = other_abs;
                    max_signed = other_signed;
                }
            }
            float d = max_signed / -8.0f;
            float inv_d = (d != 0.0f) ? (1.0f / d) : 0.0f;
            int q = __float2int_rn(x * inv_d) + 8;
            q = max(0, min(15, q));
            int q_hi = __shfl_down_sync(0xffffffff, q, 16);
            if (lane < 16) {
                qs[b * 16 + lane] = (uint8_t)((q & 0xF) | ((q_hi & 0xF) << 4));
            }
            if (lane == 0) {
                scales[b] = __float2half(d);
            }
        }
    }
}

// Rotary Positional Embedding kernel (contiguous F16 KV cache, kept for compatibility)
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
    int i = threadIdx.x;

    if (i >= half_dim) return;

    float freq_factor = freq_factors ? freq_factors[i] : 1.0f;
    float theta = (float)pos * __expf(-((float)(2 * i) / (float)head_dim) * __logf(freq_base)) / freq_factor;
    float cos_th = __cosf(theta);
    float sin_th = __sinf(theta);

    int idx1 = (rope_type == 0) ? (2 * i) : i;
    int idx2 = (rope_type == 0) ? (2 * i + 1) : (i + half_dim);

    if (head_idx < num_q_heads) {
        int q_offset = head_idx * head_dim;
        float x1 = __half2float(q[q_offset + idx1]);
        float x2 = __half2float(q[q_offset + idx2]);
        q[q_offset + idx1] = __float2half(x1 * cos_th - x2 * sin_th);
        q[q_offset + idx2] = __float2half(x1 * sin_th + x2 * cos_th);
    }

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

static __device__ __forceinline__ float rademacher_sign(int i) {
    uint32_t h = (uint32_t)i * 0x9e3779b1u;
    h ^= h >> 16;
    return (h & 1u) ? -1.0f : 1.0f;
}

// In-place orthogonal randomized Walsh-Hadamard transform: y = (1/sqrt(N)) * H_N * D * x.
// For Q/K: (Q * D * H)(K * D * H)^T = Q * K^T (exact inner product preservation).
static __device__ __forceinline__ void fwht_rademacher_shared(
    float* s_vec,
    int N,
    int tid,
    int n_threads
) {
    if ((N & (N - 1)) != 0 || N <= 1) return;
    for (int i = tid; i < N; i += n_threads) {
        s_vec[i] *= rademacher_sign(i);
    }
    __syncthreads();
    for (int stride = 1; stride < N; stride <<= 1) {
        for (int idx = tid; idx < N / 2; idx += n_threads) {
            int block = idx / stride;
            int off = idx % stride;
            int i0 = block * (stride * 2) + off;
            int i1 = i0 + stride;
            float a = s_vec[i0];
            float b = s_vec[i1];
            s_vec[i0] = a + b;
            s_vec[i1] = a - b;
        }
        __syncthreads();
    }
    float inv_sqrt = rsqrtf((float)N);
    for (int i = tid; i < N; i += n_threads) {
        s_vec[i] *= inv_sqrt;
    }
    __syncthreads();
}

// RoPE + Quantized Paged KV Write kernel
__global__ void rope_paged_kernel(
    half* __restrict__ q,
    half* __restrict__ k,
    const half* __restrict__ v,
    void* const* __restrict__ k_pages,
    void* const* __restrict__ v_pages,
    int layer_idx,
    int pos,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    float freq_base,
    int rope_type,
    const float* __restrict__ freq_factors,
    int kv_type_k,
    int kv_type_v
) {
    int half_dim = head_dim / 2;
    int head_idx = blockIdx.y;
    int tid = threadIdx.x;

    __shared__ float s_q[256];
    __shared__ float s_k[256];
    __shared__ float s_v[256];

    bool is_pow2 = (head_dim > 1) && ((head_dim & (head_dim - 1)) == 0) && (head_dim <= 256);
    bool rotate_k = is_pow2 && (kv_type_k != GIGGLE_KV_TYPE_F16);
    bool rotate_v = is_pow2 && (kv_type_v != GIGGLE_KV_TYPE_F16);

    if (tid < half_dim) {
        float freq_factor = freq_factors ? freq_factors[tid] : 1.0f;
        float theta = (float)pos * __expf(-((float)(2 * tid) / (float)head_dim) * __logf(freq_base)) / freq_factor;
        float cos_th = __cosf(theta);
        float sin_th = __sinf(theta);

        int idx1 = (rope_type == 0) ? (2 * tid) : tid;
        int idx2 = (rope_type == 0) ? (2 * tid + 1) : (tid + half_dim);

        if (head_idx < num_q_heads) {
            int q_offset = head_idx * head_dim;
            float x1 = __half2float(q[q_offset + idx1]);
            float x2 = __half2float(q[q_offset + idx2]);
            float q_r1 = x1 * cos_th - x2 * sin_th;
            float q_r2 = x1 * sin_th + x2 * cos_th;
            if (rotate_k) {
                s_q[idx1] = q_r1;
                s_q[idx2] = q_r2;
            } else {
                q[q_offset + idx1] = __float2half(q_r1);
                q[q_offset + idx2] = __float2half(q_r2);
            }
        }

        if (head_idx < num_kv_heads) {
            int k_offset = head_idx * head_dim;
            float x1 = __half2float(k[k_offset + idx1]);
            float x2 = __half2float(k[k_offset + idx2]);
            float rot1 = x1 * cos_th - x2 * sin_th;
            float rot2 = x1 * sin_th + x2 * cos_th;
            k[k_offset + idx1] = __float2half(rot1);
            k[k_offset + idx2] = __float2half(rot2);
            s_k[idx1] = rot1;
            s_k[idx2] = rot2;
            if (v) {
                s_v[idx1] = __half2float(v[k_offset + idx1]);
                s_v[idx2] = __half2float(v[k_offset + idx2]);
            }
        }
    }
    __syncthreads();

    if (rotate_k && head_idx < num_q_heads) {
        fwht_rademacher_shared(s_q, head_dim, tid, blockDim.x);
        int q_offset = head_idx * head_dim;
        for (int d = tid; d < head_dim; d += blockDim.x) {
            q[q_offset + d] = __float2half(s_q[d]);
        }
    }

    if (head_idx < num_kv_heads) {
        if (rotate_k && k_pages) {
            fwht_rademacher_shared(s_k, head_dim, tid, blockDim.x);
        }
        if (rotate_v && v && v_pages) {
            fwht_rademacher_shared(s_v, head_dim, tid, blockDim.x);
        }

        int page_id = pos / GIGGLE_KV_BLOCK_TOKENS;
        int t_in_page = pos % GIGGLE_KV_BLOCK_TOKENS;

        if (k_pages) {
            size_t k_vec_b = kv_vec_bytes_dev(kv_type_k, head_dim);
            size_t k_layer_stride = (size_t)num_kv_heads * GIGGLE_KV_BLOCK_TOKENS * k_vec_b;
            uint8_t* k_page = (uint8_t*)k_pages[page_id] + (size_t)layer_idx * k_layer_stride;
            uint8_t* k_dst = k_page + ((size_t)head_idx * GIGGLE_KV_BLOCK_TOKENS + t_in_page) * k_vec_b;
            write_kv_vec_quantized(s_k, k_dst, kv_type_k, head_dim, tid, blockDim.x);
        }

        if (v && v_pages) {
            size_t v_vec_b = kv_vec_bytes_dev(kv_type_v, head_dim);
            size_t v_layer_stride = (size_t)num_kv_heads * GIGGLE_KV_BLOCK_TOKENS * v_vec_b;
            uint8_t* v_page = (uint8_t*)v_pages[page_id] + (size_t)layer_idx * v_layer_stride;
            uint8_t* v_dst = v_page + ((size_t)head_idx * GIGGLE_KV_BLOCK_TOKENS + t_in_page) * v_vec_b;
            write_kv_vec_quantized(s_v, v_dst, kv_type_v, head_dim, tid, blockDim.x);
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

void launch_rope_paged(
    half* q,
    half* k,
    const half* v,
    void* const* k_pages,
    void* const* v_pages,
    int layer_idx,
    int pos,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    float freq_base,
    int rope_type,
    const float* freq_factors,
    int kv_type_k,
    int kv_type_v,
    cudaStream_t stream
) {
    dim3 grid(1, max(num_q_heads, num_kv_heads));
    int half_dim = head_dim / 2;
    int threads = ((half_dim + 31) / 32) * 32;
    if (threads < 32) threads = 32;
    rope_paged_kernel<<<grid, threads, 0, stream>>>(
        q, k, v, k_pages, v_pages, layer_idx, pos, num_q_heads, num_kv_heads, head_dim,
        freq_base, rope_type, freq_factors, kv_type_k, kv_type_v
    );
}

} // extern "C"
