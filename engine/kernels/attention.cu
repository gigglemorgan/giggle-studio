#include "giggle_cuda_common.cuh"
#include "giggle_engine.h"

static __device__ __forceinline__ size_t attn_kv_vec_bytes(int kv_type, int head_dim) {
    if (kv_type == GIGGLE_KV_TYPE_Q8_0) {
        return (size_t)head_dim + (size_t)(head_dim / 32) * sizeof(half);
    }
    if (kv_type == GIGGLE_KV_TYPE_Q4_0) {
        return (size_t)(head_dim / 2) + (size_t)(head_dim / 32) * sizeof(half);
    }
    return (size_t)head_dim * sizeof(half);
}

static __device__ __forceinline__ float load_kv_qblock_elem(
    const uint8_t* __restrict__ vec_ptr,
    int kv_type,
    int head_dim,
    int b,
    int lane
) {
    if (kv_type == GIGGLE_KV_TYPE_F16) {
        const half* h_ptr = (const half*)vec_ptr;
        return __half2float(h_ptr[b * 32 + lane]);
    }
    if (kv_type == GIGGLE_KV_TYPE_Q8_0) {
        const int8_t* qs = (const int8_t*)vec_ptr;
        const half* scales = (const half*)(vec_ptr + head_dim);
        return __half2float(scales[b]) * (float)qs[b * 32 + lane];
    }
    // GIGGLE_KV_TYPE_Q4_0
    const uint8_t* qs = vec_ptr;
    const half* scales = (const half*)(vec_ptr + head_dim / 2);
    uint8_t packed = qs[b * 16 + (lane & 15)];
    int nib = (lane < 16) ? (packed & 0xF) : (packed >> 4);
    return __half2float(scales[b]) * (float)(nib - 8);
}

static __device__ __forceinline__ float attn_rademacher_sign(int i) {
    uint32_t h = (uint32_t)i * 0x9e3779b1u;
    h ^= h >> 16;
    return (h & 1u) ? -1.0f : 1.0f;
}

// Inverse of (1/sqrt(N)) * H_N * D is D * (1/sqrt(N)) * H_N
static __device__ __forceinline__ void inv_fwht_rademacher_shared(
    float* s_vec,
    int N,
    int tid,
    int n_threads
) {
    if ((N & (N - 1)) != 0 || N <= 1) return;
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
        s_vec[i] *= inv_sqrt * attn_rademacher_sign(i);
    }
    __syncthreads();
}

// Legacy contiguous decode attention (kept for compatibility)
__global__ void decode_attention_kernel(
    const half* __restrict__ q,
    const half* __restrict__ k_cache,
    const half* __restrict__ v_cache,
    half* __restrict__ out,
    int cur_seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int max_ctx
) {
    (void)max_ctx;
    int q_head = blockIdx.x;
    if (q_head >= num_q_heads) return;

    int gqa_ratio = num_q_heads / num_kv_heads;
    int kv_head = q_head / gqa_ratio;
    float scale = rsqrtf((float)head_dim);

    const half* q_vec = q + q_head * head_dim;

    extern __shared__ float s_mem[];
    float* scores = s_mem;
    float* s_warp_buf = s_mem + cur_seq_len;

    for (int t = threadIdx.x; t < cur_seq_len; t += blockDim.x) {
        const half* k_vec = k_cache + ((size_t)t * num_kv_heads + kv_head) * head_dim;
        float dot = 0.0f;
        for (int d = 0; d < head_dim; ++d) {
            dot += __half2float(q_vec[d]) * __half2float(k_vec[d]);
        }
        scores[t] = dot * scale;
    }
    __syncthreads();

    float thread_max = -1e30f;
    for (int t = threadIdx.x; t < cur_seq_len; t += blockDim.x) {
        thread_max = fmaxf(thread_max, scores[t]);
    }
    float block_max = block_reduce_max(thread_max, s_warp_buf);

    __shared__ float s_max_val;
    if (threadIdx.x == 0) s_max_val = block_max;
    __syncthreads();
    block_max = s_max_val;

    float thread_sum = 0.0f;
    for (int t = threadIdx.x; t < cur_seq_len; t += blockDim.x) {
        float exp_val = __expf(scores[t] - block_max);
        scores[t] = exp_val;
        thread_sum += exp_val;
    }
    float block_sum = block_reduce_sum(thread_sum, s_warp_buf);

    __shared__ float s_inv_sum;
    if (threadIdx.x == 0) s_inv_sum = 1.0f / (block_sum + 1e-12f);
    __syncthreads();
    float inv_sum = s_inv_sum;

    half* out_head = out + q_head * head_dim;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float weighted_v = 0.0f;
        for (int t = 0; t < cur_seq_len; ++t) {
            const half* v_vec = v_cache + ((size_t)t * num_kv_heads + kv_head) * head_dim;
            weighted_v += (scores[t] * inv_sum) * __half2float(v_vec[d]);
        }
        out_head[d] = __float2half(weighted_v);
    }
}

// Paged decode attention with online softmax and fused K/V dequantization (O(1) shared memory)
__global__ void decode_attention_paged_kernel(
    const half* __restrict__ q,
    void* const* __restrict__ k_pages,
    void* const* __restrict__ v_pages,
    half* __restrict__ out,
    int layer_idx,
    int cur_seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int kv_type_k,
    int kv_type_v
) {
    int q_head = blockIdx.x;
    if (q_head >= num_q_heads || cur_seq_len <= 0) return;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int num_warps = blockDim.x >> 5;

    int gqa_ratio = num_q_heads / num_kv_heads;
    int kv_head = q_head / gqa_ratio;
    float scale = rsqrtf((float)head_dim);

    __shared__ float s_q[256];
    __shared__ float s_scores[GIGGLE_KV_BLOCK_TOKENS];
    __shared__ float s_m;
    __shared__ float s_l;
    __shared__ float s_alpha;

    const half* q_vec = q + q_head * head_dim;
    if (tid < head_dim) {
        s_q[tid] = __half2float(q_vec[tid]);
    }
    if (tid == 0) {
        s_m = -1e30f;
        s_l = 0.0f;
        s_alpha = 0.0f;
    }
    __syncthreads();

    size_t k_vec_b = attn_kv_vec_bytes(kv_type_k, head_dim);
    size_t v_vec_b = attn_kv_vec_bytes(kv_type_v, head_dim);
    size_t k_layer_stride = (size_t)num_kv_heads * GIGGLE_KV_BLOCK_TOKENS * k_vec_b;
    size_t v_layer_stride = (size_t)num_kv_heads * GIGGLE_KV_BLOCK_TOKENS * v_vec_b;

    int num_pages = (cur_seq_len + GIGGLE_KV_BLOCK_TOKENS - 1) / GIGGLE_KV_BLOCK_TOKENS;
    int num_qblocks = head_dim / 32;

    float o_acc = 0.0f;
    int d_block = tid >> 5;
    int d_lane = tid & 31;

    for (int p = 0; p < num_pages; ++p) {
        int page_len = cur_seq_len - p * GIGGLE_KV_BLOCK_TOKENS;
        if (page_len > GIGGLE_KV_BLOCK_TOKENS) {
            page_len = GIGGLE_KV_BLOCK_TOKENS;
        }

        const uint8_t* k_page_head = (const uint8_t*)k_pages[p]
            + (size_t)layer_idx * k_layer_stride
            + (size_t)kv_head * GIGGLE_KV_BLOCK_TOKENS * k_vec_b;

        for (int t = warp_id; t < page_len; t += num_warps) {
            const uint8_t* k_vec = k_page_head + (size_t)t * k_vec_b;
            float dot = 0.0f;
            for (int b = 0; b < num_qblocks; ++b) {
                float q_val = s_q[b * 32 + lane];
                float k_val = load_kv_qblock_elem(k_vec, kv_type_k, head_dim, b, lane);
                dot += q_val * k_val;
            }
            dot = warp_reduce_sum(dot);
            if (lane == 0) {
                s_scores[t] = dot * scale;
            }
        }
        __syncthreads();

        if (warp_id == 0) {
            float val = (lane < page_len) ? s_scores[lane] : -1e30f;
            float m_page = warp_reduce_max(val);
            m_page = __shfl_sync(0xffffffff, m_page, 0);
            float m_new = fmaxf(s_m, m_page);
            float alpha = (s_l == 0.0f) ? 0.0f : __expf(s_m - m_new);
            float p_t = (lane < page_len) ? __expf(val - m_new) : 0.0f;
            if (lane < page_len) {
                s_scores[lane] = p_t;
            }
            float l_page = warp_reduce_sum(p_t);
            if (lane == 0) {
                s_alpha = alpha;
                s_m = m_new;
                s_l = s_l * alpha + l_page;
            }
        }
        __syncthreads();

        if (tid < head_dim) {
            o_acc *= s_alpha;
            const uint8_t* v_page_head = (const uint8_t*)v_pages[p]
                + (size_t)layer_idx * v_layer_stride
                + (size_t)kv_head * GIGGLE_KV_BLOCK_TOKENS * v_vec_b;
            for (int t = 0; t < page_len; ++t) {
                const uint8_t* v_vec = v_page_head + (size_t)t * v_vec_b;
                float v_val = load_kv_qblock_elem(v_vec, kv_type_v, head_dim, d_block, d_lane);
                o_acc += s_scores[t] * v_val;
            }
        }
        __syncthreads();
    }

    if (kv_type_v != GIGGLE_KV_TYPE_F16 && (head_dim > 1) && ((head_dim & (head_dim - 1)) == 0) &&
        head_dim <= 256) {
        if (tid < head_dim) {
            s_q[tid] = o_acc / (s_l + 1e-12f);
        }
        __syncthreads();
        inv_fwht_rademacher_shared(s_q, head_dim, tid, blockDim.x);
        if (tid < head_dim) {
            out[q_head * head_dim + tid] = __float2half(s_q[tid]);
        }
    } else if (tid < head_dim) {
        out[q_head * head_dim + tid] = __float2half(o_acc / (s_l + 1e-12f));
    }
}

extern "C" {

void launch_decode_attention(
    const half* q,
    const half* k_cache,
    const half* v_cache,
    half* out,
    int cur_seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int max_ctx,
    cudaStream_t stream
) {
    int threads = 256;
    size_t shmem_bytes = (cur_seq_len + 32) * sizeof(float);
    decode_attention_kernel<<<num_q_heads, threads, shmem_bytes, stream>>>(
        q, k_cache, v_cache, out, cur_seq_len, num_q_heads, num_kv_heads, head_dim, max_ctx
    );
}

void launch_decode_attention_paged(
    const half* q,
    void* const* k_pages,
    void* const* v_pages,
    half* out,
    int layer_idx,
    int cur_seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int kv_type_k,
    int kv_type_v,
    cudaStream_t stream
) {
    int threads = 256;
    decode_attention_paged_kernel<<<num_q_heads, threads, 0, stream>>>(
        q, k_pages, v_pages, out, layer_idx, cur_seq_len, num_q_heads, num_kv_heads, head_dim,
        kv_type_k, kv_type_v
    );
}

} // extern "C"
