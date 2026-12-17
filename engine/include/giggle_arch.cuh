#pragma once

#include <cuda_runtime.h>
#include <cstdlib>
#include <cstring>

// Compile-time architecture capability traits for dispatch and kernel tuning.
// Minimum supported compute capability is Turing sm_75.
template <int Arch>
struct GiggleArchTraits {
    static constexpr int arch = Arch;
    static constexpr size_t default_shared_mem_bytes = 49152;
    static constexpr size_t optin_shared_mem_bytes =
        (Arch >= 90) ? 232448 :
        (Arch >= 86) ? 101376 :
        (Arch >= 80) ? 167936 : 65536;
    static constexpr bool has_cp_async = (Arch >= 80);
    static constexpr bool has_native_bf16 = (Arch >= 80);
    static constexpr bool has_dp4a = (Arch >= 61);
    static constexpr bool has_fp8_tc = (Arch >= 89);
    static constexpr bool has_fp4_tc = (Arch >= 100);
    // Use 4 warps/block on Turing sm_75 (smaller SM register/shared footprint), 8 warps/block on >= sm_80
    static constexpr int gemv_threads_per_block = (Arch < 80) ? 128 : 256;
};

// Parse GIGGLE_FORCE_PATH ("", "native", "sm75", "sm80", "sm89", "sm120").
// Returns 0 for native/unset, positive SM code if forced, or -1 if invalid.
inline int giggle_parse_force_path_env(const char* raw) {
    if (!raw || raw[0] == '\0' || std::strcmp(raw, "native") == 0) {
        return 0;
    }
    if (std::strcmp(raw, "sm75") == 0) return 75;
    if (std::strcmp(raw, "sm80") == 0) return 80;
    if (std::strcmp(raw, "sm89") == 0) return 89;
    if (std::strcmp(raw, "sm120") == 0) return 120;
    return -1;
}

// Bucket any hardware compute capability (>= 75) to the four primary dispatch paths:
// 75 (Turing), 80 (Ampere), 89 (Ada/Hopper baseline), 120 (Blackwell).
inline int giggle_bucket_arch_path(int cc) {
    if (cc >= 120) return 120;
    if (cc >= 89) return 89;
    if (cc >= 80) return 80;
    return 75;
}

// Resolve the active runtime dispatch path (75/80/89/120), honoring GIGGLE_FORCE_PATH.
// Uses a lightweight process cache after querying cudaGetDeviceProperties once.
inline int giggle_active_arch_path() {
    static int cached_hw_cc = 0;
    if (cached_hw_cc == 0) {
        int dev = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
            cached_hw_cc = prop.major * 10 + prop.minor;
        } else {
            cached_hw_cc = 75;
        }
    }
    int forced = giggle_parse_force_path_env(std::getenv("GIGGLE_FORCE_PATH"));
    if (forced > 0 && forced <= cached_hw_cc) {
        return forced;
    }
    return giggle_bucket_arch_path(cached_hw_cc);
}
