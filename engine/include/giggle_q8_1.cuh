#pragma once

#include <cuda_fp16.h>
#include <cstdint>

#define QK8_1 32

// 40-byte Q8_1 block: FP32 scale d and precomputed weighted sum s = d * sum(qs[0..31]).
// 4-byte aligned for all blocks so int32_t / __dp4a loads on qs are always aligned.
struct __align__(4) giggle_block_q8_1 {
    float d;
    float s;
    int8_t qs[QK8_1];
};
