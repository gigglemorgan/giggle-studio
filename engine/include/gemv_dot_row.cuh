#pragma once

#include "giggle_cuda_common.cuh"

// Shared warp-level dot-product helpers for F16, Q5_0, Q8_0, Q4_K, and Q6_K rows.
// Caller invokes with all 32 lanes of a warp; return value on lane 0 is the row dot product.

struct alignas(2) giggle_block_q5_0 {
    half d;
    uint8_t qh[4];
    uint8_t qs[16];
};

struct giggle_block_q8_0 {
    half d;
    int8_t qs[32];
};

struct giggle_block_q4_K {
    half d;
    half dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};

struct giggle_block_q6_K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    half d;
};

__device__ __forceinline__ float dot_row_f16(
    const half* __restrict__ row,
    const half* __restrict__ x,
    int K,
    int lane
) {
    float acc = 0.0f;
    for (int k = lane; k < K; k += WARP_SIZE) {
        acc += __half2float(row[k]) * __half2float(x[k]);
    }
    return warp_reduce_sum(acc);
}

__device__ __forceinline__ float dot_row_q5_0(
    const void* __restrict__ row_ptr,
    const half* __restrict__ x,
    int K,
    int lane
) {
    int num_blocks = K / 32;
    const giggle_block_q5_0* row_blocks = (const giggle_block_q5_0*)row_ptr;
    float acc = 0.0f;
    for (int b = 0; b < num_blocks; b += 2) {
        int b_idx = b + (lane >> 4);
        int j = lane & 15;
        if (b_idx < num_blocks) {
            float d = __half2float(row_blocks[b_idx].d);
            uint32_t qh;
            memcpy(&qh, row_blocks[b_idx].qh, sizeof(uint32_t));
            uint8_t xh_0 = ((qh >> (j + 0)) << 4) & 0x10;
            uint8_t xh_1 = ((qh >> (j + 12))) & 0x10;
            uint8_t q_byte = row_blocks[b_idx].qs[j];
            int32_t x0 = ((q_byte & 0x0F) | xh_0) - 16;
            int32_t x1 = ((q_byte >> 4) | xh_1) - 16;
            float x0_val = __half2float(x[b_idx * 32 + j]);
            float x1_val = __half2float(x[b_idx * 32 + j + 16]);
            acc += d * ((float)x0 * x0_val + (float)x1 * x1_val);
        }
    }
    return warp_reduce_sum(acc);
}

__device__ __forceinline__ float dot_row_q8_0(
    const void* __restrict__ row_ptr,
    const half* __restrict__ x,
    int K,
    int lane
) {
    int num_blocks = K / 32;
    const giggle_block_q8_0* row_blocks = (const giggle_block_q8_0*)row_ptr;
    float acc = 0.0f;
    for (int b = 0; b < num_blocks; b += 2) {
        int b_idx = b + (lane >> 4);
        int j = lane & 15;
        if (b_idx < num_blocks) {
            const giggle_block_q8_0& blk = row_blocks[b_idx];
            float d = __half2float(blk.d);
            uint16_t q2 = *reinterpret_cast<const uint16_t*>(blk.qs + 2 * j);
            int8_t q0 = (int8_t)(q2 & 0xFF);
            int8_t q1 = (int8_t)(q2 >> 8);
            half2 xv = *reinterpret_cast<const half2*>(x + b_idx * 32 + 2 * j);
            acc += d * ((float)q0 * __half2float(__low2half(xv))
                      + (float)q1 * __half2float(__high2half(xv)));
        }
    }
    return warp_reduce_sum(acc);
}

__device__ __forceinline__ float dot_row_q4_k(
    const void* __restrict__ row_ptr,
    const half* __restrict__ x,
    int K,
    int lane
) {
    int num_blocks = K / 256;
    const giggle_block_q4_K* row_blocks = (const giggle_block_q4_K*)row_ptr;
    float acc = 0.0f;
    for (int b = 0; b < num_blocks; ++b) {
        float d = __half2float(row_blocks[b].d);
        float dmin = __half2float(row_blocks[b].dmin);
        const uint8_t* scales = row_blocks[b].scales;
        const uint8_t* q_base = row_blocks[b].qs;
        int block_x_offset = b * 256;

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int is = j * 2;
            uint8_t sc1, m1, sc2, m2;
            if (is < 4) {
                sc1 = scales[is] & 63;
                m1 = scales[is + 4] & 63;
            } else {
                sc1 = (scales[is + 4] & 0xF) | ((scales[is - 4] >> 6) << 4);
                m1 = (scales[is + 4] >> 4) | ((scales[is] >> 6) << 4);
            }
            int is2 = is + 1;
            if (is2 < 4) {
                sc2 = scales[is2] & 63;
                m2 = scales[is2 + 4] & 63;
            } else {
                sc2 = (scales[is2 + 4] & 0xF) | ((scales[is2 - 4] >> 6) << 4);
                m2 = (scales[is2 + 4] >> 4) | ((scales[is2] >> 6) << 4);
            }

            float d1 = d * (float)sc1;
            float min1 = dmin * (float)m1;
            float d2 = d * (float)sc2;
            float min2 = dmin * (float)m2;

            const uint8_t* q = q_base + j * 32;
            int x_offset = block_x_offset + j * 64;
            uint8_t q_byte = q[lane];
            float w1 = d1 * (float)(q_byte & 0x0F) - min1;
            float w2 = d2 * (float)(q_byte >> 4) - min2;
            float x1 = __half2float(x[x_offset + lane]);
            float x2 = __half2float(x[x_offset + 32 + lane]);
            float prod = warp_reduce_sum(w1 * x1 + w2 * x2);
            if (lane == 0) {
                acc += prod;
            }
        }
    }
    return acc;
}

__device__ __forceinline__ float dot_row_q6_k(
    const void* __restrict__ row_ptr,
    const half* __restrict__ x,
    int K,
    int lane
) {
    int num_blocks = K / 256;
    const giggle_block_q6_K* row_blocks = (const giggle_block_q6_K*)row_ptr;
    float acc = 0.0f;
    for (int b = 0; b < num_blocks; ++b) {
        float d = __half2float(row_blocks[b].d);
        const uint8_t* ql_base = row_blocks[b].ql;
        const uint8_t* qh_base = row_blocks[b].qh;
        const int8_t* sc_base = row_blocks[b].scales;
        int block_x_offset = b * 256;
        float blk_acc = 0.0f;

        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            const uint8_t* ql = ql_base + n * 64;
            const uint8_t* qh = qh_base + n * 32;
            const int8_t* sc = sc_base + n * 8;
            int x_offset = block_x_offset + n * 128;

            int is = lane >> 4;
            uint8_t ql_a = ql[lane + 0];
            uint8_t ql_b = ql[lane + 32];
            uint8_t qh_v = qh[lane];

            int8_t q1 = (int8_t)((ql_a & 0xF) | (((qh_v >> 0) & 3) << 4)) - 32;
            int8_t q2 = (int8_t)((ql_b & 0xF) | (((qh_v >> 2) & 3) << 4)) - 32;
            int8_t q3 = (int8_t)((ql_a >> 4) | (((qh_v >> 4) & 3) << 4)) - 32;
            int8_t q4 = (int8_t)((ql_b >> 4) | (((qh_v >> 6) & 3) << 4)) - 32;

            float x1 = __half2float(x[x_offset + lane + 0]);
            float x2 = __half2float(x[x_offset + lane + 32]);
            float x3 = __half2float(x[x_offset + lane + 64]);
            float x4 = __half2float(x[x_offset + lane + 96]);

            blk_acc += (float)sc[is + 0] * (float)q1 * x1
                     + (float)sc[is + 2] * (float)q2 * x2
                     + (float)sc[is + 4] * (float)q3 * x3
                     + (float)sc[is + 6] * (float)q4 * x4;
        }
        acc += d * blk_acc;
    }
    return warp_reduce_sum(acc);
}
