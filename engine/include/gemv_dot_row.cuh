#pragma once

#include "giggle_cuda_common.cuh"
#include "giggle_q8_1.cuh"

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

// 208-byte (13 x 16B) repacked Q6_K body stored contiguously per tensor, followed by half d[total_blocks].
struct __align__(16) giggle_block_q6_K_body208 {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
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

__device__ __forceinline__ float dot_row_q8_0_q8_1(
    const void* __restrict__ row_ptr,
    const giggle_block_q8_1* __restrict__ x_q8,
    int K,
    int lane
) {
    int num_blocks = K / 32;
    const giggle_block_q8_0* row_blocks = (const giggle_block_q8_0*)row_ptr;
    float acc = 0.0f;
    for (int b = 0; b < num_blocks; b += 4) {
        int b_idx = b + (lane >> 3);
        int sub = lane & 7;
        if (b_idx < num_blocks) {
            const giggle_block_q8_0& blk = row_blocks[b_idx];
            int w4;
            memcpy(&w4, blk.qs + sub * 4, sizeof(int));
            int x4 = *reinterpret_cast<const int*>(x_q8[b_idx].qs + sub * 4);
            acc += (__half2float(blk.d) * x_q8[b_idx].d) * (float)__dp4a(w4, x4, 0);
        }
    }
    return warp_reduce_sum(acc);
}

__device__ __forceinline__ float dot_row_q5_0_q8_1(
    const void* __restrict__ row_ptr,
    const giggle_block_q8_1* __restrict__ x_q8,
    int K,
    int lane
) {
    int num_blocks = K / 32;
    const giggle_block_q5_0* row_blocks = (const giggle_block_q5_0*)row_ptr;
    float acc = 0.0f;
    for (int b = 0; b < num_blocks; b += 8) {
        int b_idx = b + (lane >> 2);
        int sub = lane & 3;
        if (b_idx < num_blocks) {
            const giggle_block_q5_0& blk = row_blocks[b_idx];
            float d = __half2float(blk.d);
            int j = sub * 4;
            uint32_t qh, qs4;
            memcpy(&qh, blk.qh, sizeof(uint32_t));
            memcpy(&qs4, blk.qs + j, sizeof(uint32_t));
            uint32_t hlo_bits = (qh >> j) & 0xFu;
            uint32_t hhi_bits = (qh >> (j + 16)) & 0xFu;
            uint32_t hlo_4 = ((hlo_bits & 1u) << 4) | ((hlo_bits & 2u) << 11)
                           | ((hlo_bits & 4u) << 18) | ((hlo_bits & 8u) << 25);
            uint32_t hhi_4 = ((hhi_bits & 1u) << 4) | ((hhi_bits & 2u) << 11)
                           | ((hhi_bits & 4u) << 18) | ((hhi_bits & 8u) << 25);
            int w_lo = (int)((qs4 & 0x0F0F0F0Fu) | hlo_4);
            int w_hi = (int)(((qs4 >> 4) & 0x0F0F0F0Fu) | hhi_4);
            const giggle_block_q8_1& xb = x_q8[b_idx];
            int x_lo = *reinterpret_cast<const int*>(xb.qs + j);
            int x_hi = *reinterpret_cast<const int*>(xb.qs + j + 16);
            int dot_u = __dp4a(w_lo, x_lo, 0) + __dp4a(w_hi, x_hi, 0);
            acc += (d * xb.d) * (float)dot_u;
            if (sub == 0) acc -= 16.0f * d * xb.s;
        }
    }
    return warp_reduce_sum(acc);
}

__device__ __forceinline__ float q6_k_block_dot_q8_1_warp(
    const giggle_block_q6_K& blk,
    const giggle_block_q8_1* __restrict__ x_q8_blk,
    int lane
) {
    float d = __half2float(blk.d);
    int grp = lane >> 3;
    int k = (lane & 7) * 4;
    int is = (lane >> 2) & 1;
    int ql_off = (grp & 1) * 32 + k;
    int qh_shift = grp * 2;
    int ql_shift = (grp & 2) ? 4 : 0;
    float blk_acc = 0.0f;

    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        uint32_t ql4, qh4;
        memcpy(&ql4, blk.ql + n * 64 + ql_off, sizeof(uint32_t));
        memcpy(&qh4, blk.qh + n * 32 + k, sizeof(uint32_t));
        uint32_t nib = (ql4 >> ql_shift) & 0x0F0F0F0Fu;
        uint32_t hi2 = ((qh4 >> qh_shift) & 0x03030303u) << 4;
        uint32_t w_u = nib | hi2;

        const giggle_block_q8_1& xsub = x_q8_blk[n * 4 + grp];
        int x4 = *reinterpret_cast<const int*>(xsub.qs + k);
        int dot_i = __dp4a((int)w_u, x4, 0) - 32 * __dp4a(0x01010101, x4, 0);
        int8_t sc = blk.scales[n * 8 + grp * 2 + is];
        blk_acc += ((float)sc * xsub.d) * (float)dot_i;
    }
    return d * blk_acc;
}

__device__ __forceinline__ float dot_row_q4_k_q8_1(
    const void* __restrict__ row_ptr,
    const giggle_block_q8_1* __restrict__ x_q8,
    int K,
    int lane
) {
    int num_blocks = K / 256;
    const giggle_block_q4_K* row_blocks = (const giggle_block_q4_K*)row_ptr;
    float acc = 0.0f;
    for (int b = 0; b < num_blocks; ++b) {
        uint4 hdr = *((const uint4*)(&row_blocks[b]));
        half2 d_dmin = *reinterpret_cast<const half2*>(&hdr.x);
        float d = __half2float(__low2half(d_dmin));
        float dmin = __half2float(__high2half(d_dmin));
        int j = lane >> 3;
        int k_in_j = (lane & 7) * 4;
        int is = j * 2;
        uint8_t sc1, m1, sc2, m2;
        if (is < 4) {
            sc1 = (hdr.y >> (is * 8)) & 63;
            m1 = (hdr.z >> (is * 8)) & 63;
        } else {
            int s4 = (is - 4) * 8;
            uint32_t qb = (hdr.w >> s4) & 0xFF;
            sc1 = (uint8_t)((qb & 0xF) | (((hdr.y >> (s4 + 6)) & 3) << 4));
            m1 = (uint8_t)((qb >> 4) | (((hdr.z >> (s4 + 6)) & 3) << 4));
        }
        int is2 = is + 1;
        if (is2 < 4) {
            sc2 = (hdr.y >> (is2 * 8)) & 63;
            m2 = (hdr.z >> (is2 * 8)) & 63;
        } else {
            int s4 = (is2 - 4) * 8;
            uint32_t qb = (hdr.w >> s4) & 0xFF;
            sc2 = (uint8_t)((qb & 0xF) | (((hdr.y >> (s4 + 6)) & 3) << 4));
            m2 = (uint8_t)((qb >> 4) | (((hdr.z >> (s4 + 6)) & 3) << 4));
        }
        uint32_t q4 = *((const uint32_t*)(row_blocks[b].qs + lane * 4));
        const giggle_block_q8_1& x0 = x_q8[b * 8 + j * 2 + 0];
        const giggle_block_q8_1& x1 = x_q8[b * 8 + j * 2 + 1];
        int x_lo = *reinterpret_cast<const int*>(x0.qs + k_in_j);
        int x_hi = *reinterpret_cast<const int*>(x1.qs + k_in_j);
        int dot_lo = __dp4a((int)(q4 & 0x0F0F0F0Fu), x_lo, 0);
        int dot_hi = __dp4a((int)((q4 >> 4) & 0x0F0F0F0Fu), x_hi, 0);
        acc += (d * (float)sc1 * x0.d) * (float)dot_lo
             + (d * (float)sc2 * x1.d) * (float)dot_hi;
        if ((lane & 7) == 0) {
            acc -= dmin * ((float)m1 * x0.s + (float)m2 * x1.s);
        }
    }
    return warp_reduce_sum(acc);
}

__device__ __forceinline__ float dot_row_q6_k_q8_1(
    const void* __restrict__ row_ptr,
    const giggle_block_q8_1* __restrict__ x_q8,
    int K,
    int lane
) {
    int num_blocks = K / 256;
    const giggle_block_q6_K* row_blocks = (const giggle_block_q6_K*)row_ptr;
    float acc = 0.0f;
    for (int b = 0; b < num_blocks; ++b) {
        acc += q6_k_block_dot_q8_1_warp(row_blocks[b], x_q8 + b * 8, lane);
    }
    return warp_reduce_sum(acc);
}

__device__ __forceinline__ int q6k_dp4a_sub16(
    uint4 ql_v,
    uint4 qh_v,
    uint4 x_v,
    int ql_shift,
    int qh_shift
) {
    int d_u = __dp4a((int)(((ql_v.x >> ql_shift) & 0x0F0F0F0Fu) | (((qh_v.x >> qh_shift) & 0x03030303u) << 4)), (int)x_v.x, 0);
    d_u     = __dp4a((int)(((ql_v.y >> ql_shift) & 0x0F0F0F0Fu) | (((qh_v.y >> qh_shift) & 0x03030303u) << 4)), (int)x_v.y, d_u);
    d_u     = __dp4a((int)(((ql_v.z >> ql_shift) & 0x0F0F0F0Fu) | (((qh_v.z >> qh_shift) & 0x03030303u) << 4)), (int)x_v.z, d_u);
    d_u     = __dp4a((int)(((ql_v.w >> ql_shift) & 0x0F0F0F0Fu) | (((qh_v.w >> qh_shift) & 0x03030303u) << 4)), (int)x_v.w, d_u);

    int sx = __dp4a(0x01010101, (int)x_v.x, 0);
    sx     = __dp4a(0x01010101, (int)x_v.y, sx);
    sx     = __dp4a(0x01010101, (int)x_v.z, sx);
    sx     = __dp4a(0x01010101, (int)x_v.w, sx);
    return d_u - 32 * sx;
}

__device__ __forceinline__ float q6_k_repacked_oct_dot_q8_1_lane(
    const giggle_block_q6_K_body208* __restrict__ row_bodies,
    const half* __restrict__ row_ds,
    const giggle_block_q8_1* __restrict__ x_q8,
    int b,
    int num_blocks,
    int lane
) {
    // 4 lanes per block -> 8 blocks per warp with 128-bit aligned uint4 loads
    int b_idx = b + (lane >> 2);
    if (b_idx >= num_blocks) return 0.0f;

    int sub = lane & 3;
    int n = sub >> 1;
    int k_half = (sub & 1) * 16;
    int is = sub & 1;

    const giggle_block_q6_K_body208& body = row_bodies[b_idx];
    float d = __half2float(row_ds[b_idx]);

    uint4 ql_a = *reinterpret_cast<const uint4*>(body.ql + n * 64 + k_half);
    uint4 ql_b = *reinterpret_cast<const uint4*>(body.ql + n * 64 + 32 + k_half);
    uint4 qh16 = *reinterpret_cast<const uint4*>(body.qh + n * 32 + k_half);

    const giggle_block_q8_1* x_blk = x_q8 + b_idx * 8 + n * 4;
    uint4 x0 = *reinterpret_cast<const uint4*>(x_blk[0].qs + k_half);
    uint4 x1 = *reinterpret_cast<const uint4*>(x_blk[1].qs + k_half);
    uint4 x2 = *reinterpret_cast<const uint4*>(x_blk[2].qs + k_half);
    uint4 x3 = *reinterpret_cast<const uint4*>(x_blk[3].qs + k_half);

    int d0 = q6k_dp4a_sub16(ql_a, qh16, x0, 0, 0);
    int d1 = q6k_dp4a_sub16(ql_b, qh16, x1, 0, 2);
    int d2 = q6k_dp4a_sub16(ql_a, qh16, x2, 4, 4);
    int d3 = q6k_dp4a_sub16(ql_b, qh16, x3, 4, 6);

    float sc0 = (float)body.scales[n * 8 + 0 + is];
    float sc2 = (float)body.scales[n * 8 + 2 + is];
    float sc4 = (float)body.scales[n * 8 + 4 + is];
    float sc6 = (float)body.scales[n * 8 + 6 + is];

    return d * (
        sc0 * x_blk[0].d * (float)d0 +
        sc2 * x_blk[1].d * (float)d1 +
        sc4 * x_blk[2].d * (float)d2 +
        sc6 * x_blk[3].d * (float)d3
    );
}

__device__ __forceinline__ float dot_row_q6_k_repacked_q8_1(
    const void* __restrict__ W_repacked,
    int row,
    int M,
    const giggle_block_q8_1* __restrict__ x_q8,
    int K,
    int lane
) {
    int num_blocks = K / 256;
    const auto* bodies = (const giggle_block_q6_K_body208*)W_repacked;
    const half* ds = (const half*)(((const uint8_t*)W_repacked) + (size_t)M * num_blocks * sizeof(giggle_block_q6_K_body208));
    const auto* row_bodies = bodies + (size_t)row * num_blocks;
    const half* row_ds = ds + (size_t)row * num_blocks;

    float acc = 0.0f;
    for (int b = 0; b < num_blocks; b += 8) {
        acc += q6_k_repacked_oct_dot_q8_1_lane(row_bodies, row_ds, x_q8, b, num_blocks, lane);
    }
    return warp_reduce_sum(acc);
}
