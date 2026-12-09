#include "giggle_cuda_common.cuh"
#include <cstring>

#define QK5_0 32
#define QK8_0 32
#define QK_K 256

struct __align__(2) embd_block_q5_0 {
    half d;
    uint8_t qh[4];
    uint8_t qs[QK5_0 / 2];
};
static_assert(sizeof(embd_block_q5_0) == 22, "block_q5_0 must be 22 bytes");

struct __align__(2) embd_block_q8_0 {
    half d;
    int8_t qs[QK8_0];
};
static_assert(sizeof(embd_block_q8_0) == 34, "block_q8_0 must be 34 bytes");

struct __align__(2) embd_block_q4_K {
    half d;
    half dmin;
    uint8_t scales[12];
    uint8_t qs[QK_K / 2];
};
static_assert(sizeof(embd_block_q4_K) == 144, "block_q4_K must be 144 bytes");

struct __align__(2) embd_block_q6_K {
    uint8_t ql[QK_K / 2];
    uint8_t qh[QK_K / 4];
    int8_t scales[QK_K / 16];
    half d;
};
static_assert(sizeof(embd_block_q6_K) == 210, "block_q6_K must be 210 bytes");

__device__ __forceinline__ void embd_get_scale_min_k4(
    int j,
    const uint8_t* q,
    uint8_t* d,
    uint8_t* m
) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

__global__ void embed_row_f32_kernel(
    const float* __restrict__ table,
    int32_t token_id,
    half* __restrict__ out,
    int hidden_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= hidden_size) return;
    out[idx] = __float2half(table[(size_t)token_id * hidden_size + idx]);
}

__global__ void embed_row_f16_kernel(
    const half* __restrict__ table,
    int32_t token_id,
    half* __restrict__ out,
    int hidden_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= hidden_size) return;
    out[idx] = table[(size_t)token_id * hidden_size + idx];
}

__global__ void embed_row_q5_0_kernel(
    const void* __restrict__ table,
    int32_t token_id,
    half* __restrict__ out,
    int hidden_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= hidden_size) return;

    int num_blocks = hidden_size / QK5_0;
    const embd_block_q5_0* row = ((const embd_block_q5_0*)table) + (size_t)token_id * num_blocks;

    int b = idx / QK5_0;
    int pos = idx % QK5_0;
    int j = pos & 15;
    int hi = pos >> 4; // 0 for [0..15], 1 for [16..31]

    float d = __half2float(row[b].d);
    uint32_t qh;
    memcpy(&qh, row[b].qh, sizeof(uint32_t));

    int32_t q_val;
    if (hi == 0) {
        uint8_t xh_0 = ((qh >> j) << 4) & 0x10;
        q_val = ((row[b].qs[j] & 0x0F) | xh_0) - 16;
    } else {
        uint8_t xh_1 = (qh >> (j + 12)) & 0x10;
        q_val = ((row[b].qs[j] >> 4) | xh_1) - 16;
    }
    out[idx] = __float2half(d * (float)q_val);
}

__global__ void embed_row_q8_0_kernel(
    const void* __restrict__ table,
    int32_t token_id,
    half* __restrict__ out,
    int hidden_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= hidden_size) return;

    int num_blocks = hidden_size / QK8_0;
    const embd_block_q8_0* row = ((const embd_block_q8_0*)table) + (size_t)token_id * num_blocks;

    int b = idx / QK8_0;
    int j = idx % QK8_0;
    float d = __half2float(row[b].d);
    out[idx] = __float2half(d * (float)row[b].qs[j]);
}

__global__ void embed_row_q4_k_kernel(
    const void* __restrict__ table,
    int32_t token_id,
    half* __restrict__ out,
    int hidden_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= hidden_size) return;

    int num_blocks = hidden_size / QK_K;
    const embd_block_q4_K* row = ((const embd_block_q4_K*)table) + (size_t)token_id * num_blocks;

    int b = idx / QK_K;
    int in_blk = idx % QK_K;
    int j = in_blk / 64;        // 0..3
    int rem = in_blk % 64;      // 0..63
    int hi = rem >> 5;          // 0 or 1
    int l = rem & 31;           // 0..31

    float d = __half2float(row[b].d);
    float dmin = __half2float(row[b].dmin);
    uint8_t sc, m;
    embd_get_scale_min_k4(j * 2 + hi, row[b].scales, &sc, &m);

    uint8_t q_byte = row[b].qs[j * 32 + l];
    int q_nib = (hi == 0) ? (q_byte & 0x0F) : (q_byte >> 4);
    float val = (d * (float)sc) * (float)q_nib - (dmin * (float)m);
    out[idx] = __float2half(val);
}

__global__ void embed_row_q6_k_kernel(
    const void* __restrict__ table,
    int32_t token_id,
    half* __restrict__ out,
    int hidden_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= hidden_size) return;

    int num_blocks = hidden_size / QK_K;
    const embd_block_q6_K* row = ((const embd_block_q6_K*)table) + (size_t)token_id * num_blocks;

    int b = idx / QK_K;
    int in_blk = idx % QK_K;
    int n = in_blk / 128;       // 0..1
    int rem = in_blk % 128;     // 0..127
    int q_group = rem / 32;     // 0..3
    int l = rem % 32;           // 0..31
    int is = l / 16;            // 0..1

    const uint8_t* ql = row[b].ql + n * 64;
    const uint8_t* qh = row[b].qh + n * 32;
    const int8_t* sc = row[b].scales + n * 8;
    float d = __half2float(row[b].d);

    int ql_idx = l + ((q_group & 1) ? 32 : 0);
    uint8_t ql_byte = ql[ql_idx];
    uint8_t low4 = (q_group < 2) ? (ql_byte & 0x0F) : (ql_byte >> 4);
    uint8_t high2 = (qh[l] >> (q_group * 2)) & 0x03;
    int8_t q = (int8_t)(low4 | (high2 << 4)) - 32;
    int sc_val = (int)sc[is + q_group * 2];

    out[idx] = __float2half(d * (float)sc_val * (float)q);
}

extern "C" {

void launch_embed_row_dequant(
    const void* W_embd,
    int32_t tensor_type,
    int32_t token_id,
    half* out,
    int hidden_size,
    cudaStream_t stream
) {
    if (!W_embd || !out || hidden_size <= 0 || token_id < 0) return;
    int threads = 256;
    int blocks = (hidden_size + threads - 1) / threads;

    if (tensor_type == 0) {
        embed_row_f32_kernel<<<blocks, threads, 0, stream>>>((const float*)W_embd, token_id, out, hidden_size);
    } else if (tensor_type == 1) {
        embed_row_f16_kernel<<<blocks, threads, 0, stream>>>((const half*)W_embd, token_id, out, hidden_size);
    } else if (tensor_type == 6) {
        embed_row_q5_0_kernel<<<blocks, threads, 0, stream>>>(W_embd, token_id, out, hidden_size);
    } else if (tensor_type == 8) {
        embed_row_q8_0_kernel<<<blocks, threads, 0, stream>>>(W_embd, token_id, out, hidden_size);
    } else if (tensor_type == 12) {
        embed_row_q4_k_kernel<<<blocks, threads, 0, stream>>>(W_embd, token_id, out, hidden_size);
    } else if (tensor_type == 14) {
        embed_row_q6_k_kernel<<<blocks, threads, 0, stream>>>(W_embd, token_id, out, hidden_size);
    } else {
        fprintf(stderr, "[giggle-engine] Unsupported embedding tensor_type=%d\n", tensor_type);
    }
}

} // extern "C"
