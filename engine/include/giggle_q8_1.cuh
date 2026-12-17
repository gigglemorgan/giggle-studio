#pragma once

#include <cuda_fp16.h>
#include <cstdint>

#define QK8_1 32

// 48-byte Q8_1 block: 16-byte aligned header + 32 x int8_t qs so uint4 loads on qs are always 16-byte aligned.
struct __align__(16) giggle_block_q8_1 {
    float d;
    float s;
    float _pad0;
    float _pad1;
    int8_t qs[QK8_1];
};
