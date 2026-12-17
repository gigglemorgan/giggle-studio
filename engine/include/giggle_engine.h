#pragma once

#ifdef __cplusplus
extern "C" {
#endif

#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>

// RoPE pair layouts matching GGUF weight conventions:
// 0 = NORM (interleaved consecutive pairs (2i, 2i+1), e.g., Llama)
// 2 = NEOX (split-half pairs (i, i + head_dim/2), e.g., Qwen2)
#define GIGGLE_ROPE_TYPE_NORM 0
#define GIGGLE_ROPE_TYPE_NEOX 2

// KV cache element types (matching GGML tensor type IDs)
#define GIGGLE_KV_TYPE_F16 1
#define GIGGLE_KV_TYPE_Q4_0 2
#define GIGGLE_KV_TYPE_Q8_0 8
#define GIGGLE_KV_BLOCK_TOKENS 16

typedef struct {
    char architecture[32];
    int32_t hidden_size;
    int32_t intermediate_size;
    int32_t num_attention_heads;
    int32_t num_key_value_heads;
    int32_t head_dim;
    int32_t num_hidden_layers;
    int32_t vocab_size;
    float rms_norm_eps;
    float rope_freq_base;
    int32_t max_seq_len;
    bool has_qkv_bias;
    char quant_type[16]; // "F16", "Q8_0", "Q4_K_M", "NATIVE"
    int32_t rope_type;   // GIGGLE_ROPE_TYPE_NORM (0) or GIGGLE_ROPE_TYPE_NEOX (2)
    float rope_freq_scale;
    int32_t kv_type_k;   // GIGGLE_KV_TYPE_F16 (1), Q8_0 (8), Q4_0 (2); 0 defaults to F16
    int32_t kv_type_v;   // GIGGLE_KV_TYPE_F16 (1), Q8_0 (8), Q4_0 (2); 0 defaults to F16
    int32_t prefill_chunk_size; // Chunk size for prefill (0 defaults to 256)
} giggle_config_t;

typedef void* giggle_model_handle_t;

/**
 * Create a new model instance with configuration and allocate KV cache and scratch buffers.
 */
giggle_model_handle_t giggle_create_model(
    const giggle_config_t* config,
    int32_t max_seq_len
);

/**
 * Pre-reserve contiguous weight slabs per tag (coalesces hundreds of small cudaMalloc calls into 1-3 slabs).
 */
bool giggle_reserve_weight_arena(
    giggle_model_handle_t handle,
    size_t embd_bytes,
    size_t layer_bytes,
    size_t output_bytes
);

/**
 * Register a tensor weight or bias from host memory into GPU memory pool.
 * tensor_type: 0=F32, 1=F16, 6=Q5_0, 8=Q8_0, 12=Q4_K, 14=Q6_K
 */
bool giggle_set_tensor(
    giggle_model_handle_t handle,
    const char* tensor_name,
    int32_t tensor_type,
    const void* host_data,
    size_t data_bytes,
    const int64_t* shape,
    int32_t n_dims
);

/**
 * Register a tensor kept in host memory (e.g., mmap input embedding table for untied models).
 * Only the active rows are staged into VRAM on demand.
 */
bool giggle_set_host_tensor(
    giggle_model_handle_t handle,
    const char* tensor_name,
    int32_t tensor_type,
    const void* host_data,
    size_t data_bytes,
    const int64_t* shape,
    int32_t n_dims
);

/**
 * Finalize model setup, bind tied weights if needed, and verify readiness.
 */
bool giggle_finalize_model(giggle_model_handle_t handle);

/**
 * Free GPU memory pool, KV cache, and model weights.
 */
void giggle_free_model(giggle_model_handle_t handle);

/**
 * Query model configuration.
 */
bool giggle_get_config(giggle_model_handle_t handle, giggle_config_t* out_config);

/**
 * Reset KV cache to position 0 (keeps allocated KV pages for fast reuse).
 */
void giggle_reset_kv_cache(giggle_model_handle_t handle);

/**
 * Reset KV cache to position 0 and release all lazily allocated KV slabs back to CUDA.
 */
void giggle_release_kv_cache(giggle_model_handle_t handle);

/**
 * Prefill pass: evaluates prompt tokens and populates KV cache.
 * If out_logits is non-NULL, writes last token FP32 logits [vocab_size].
 */
bool giggle_prefill(
    giggle_model_handle_t handle,
    const int32_t* tokens,
    int32_t n_tokens,
    float* out_logits
);

/**
 * Prefill pass returning the greedy first token sampled from the last prompt token.
 * If out_logits is non-NULL, writes last token FP32 logits [vocab_size].
 */
int32_t giggle_prefill_sample(
    giggle_model_handle_t handle,
    const int32_t* tokens,
    int32_t n_tokens,
    float* out_logits
);

/**
 * Decode step: single token autoregressive step (batch=1).
 * If out_logits is non-NULL, writes output FP32 logits [vocab_size].
 * Returns predicted greedy token ID.
 */
int32_t giggle_decode_step(
    giggle_model_handle_t handle,
    int32_t token_id,
    int32_t pos,
    float* out_logits
);

/**
 * Get current GPU memory allocation in bytes for this model.
 */
size_t giggle_get_vram_usage(giggle_model_handle_t handle);

typedef enum {
    GIGGLE_VRAM_TAG_WEIGHTS_EMBD = 0,
    GIGGLE_VRAM_TAG_WEIGHTS_LAYER = 1,
    GIGGLE_VRAM_TAG_WEIGHTS_OUTPUT = 2,
    GIGGLE_VRAM_TAG_KV = 3,
    GIGGLE_VRAM_TAG_SCRATCH = 4,
    GIGGLE_VRAM_TAG_OTHER = 5,
    GIGGLE_VRAM_TAG_COUNT = 6
} giggle_vram_tag_t;

typedef struct {
    uint64_t weights_embd_bytes;
    uint64_t weights_layer_bytes;
    uint64_t weights_output_bytes;
    uint64_t kv_bytes;
    uint64_t scratch_bytes;
    uint64_t other_bytes;
    uint64_t total_pool_bytes;
    uint64_t peak_pool_bytes;
    uint64_t pre_model_cuda_used_bytes;
    uint64_t cuda_free_bytes;
    uint64_t cuda_total_bytes;
    uint32_t alloc_counts[6];
} giggle_vram_breakdown_t;

/**
 * Get detailed tagged VRAM pool accounting breakdown for this model.
 */
bool giggle_get_vram_breakdown(
    giggle_model_handle_t handle,
    giggle_vram_breakdown_t* out_breakdown
);

/**
 * Initialize the primary CUDA context explicitly (useful for measuring empty context baseline).
 */
bool giggle_cuda_init_context(void);

/**
 * Query CUDA device free and total VRAM via cudaMemGetInfo.
 */
bool giggle_get_cuda_mem_info(size_t* out_free_bytes, size_t* out_total_bytes);

typedef struct {
    char device_name[256];
    int32_t device_index;
    int32_t cc_major;
    int32_t cc_minor;
    int32_t hw_cc;
    int32_t active_path_cc;
    int32_t cuda_driver_version;
    int32_t cuda_runtime_version;
    int32_t multi_processor_count;
    uint64_t total_global_mem_bytes;
    uint64_t free_global_mem_bytes;
    uint64_t shared_mem_per_block;
    uint64_t shared_mem_per_block_optin;
    bool emulated;
    bool has_cp_async;
    bool has_native_bf16;
    bool has_dp4a;
    bool has_fp8_tc;
    bool has_fp4_tc;
    char active_path_name[16];
    char force_path_env[32];
} giggle_runtime_arch_info_t;

/**
 * Inspect GPU compute capability, driver/toolkit versions, and active dispatch path
 * (respecting GIGGLE_FORCE_PATH=sm75|sm80|sm89|sm120). Returns false if CC < sm_75 or invalid override.
 */
bool giggle_get_runtime_arch_info(giggle_runtime_arch_info_t* out_info);

/**
 * Measure achievable GPU device-to-device bandwidth using a vectorized uint4 copy kernel
 * and cudaMemcpyAsync D2D across buffer_bytes over iters iterations.
 */
bool giggle_measure_d2d_bandwidth(
    size_t buffer_bytes,
    int32_t iters,
    double* out_kernel_gbps,
    double* out_memcpy_gbps
);

#define GIGGLE_PROF_CAT_COUNT 13

typedef struct {
    double avg_ms[GIGGLE_PROF_CAT_COUNT];
    uint64_t bytes_per_token[GIGGLE_PROF_CAT_COUNT];
    uint32_t calls_per_token[GIGGLE_PROF_CAT_COUNT];
    uint32_t quant_mask[GIGGLE_PROF_CAT_COUNT];
    double total_gpu_ms_per_tok;
    double wall_ms_per_tok;
    int32_t profiled_tokens;
} giggle_decode_profile_t;

/**
 * Profile per-kernel GPU time and bytes/token over profile_tokens decode steps.
 */
bool giggle_profile_decode(
    giggle_model_handle_t handle,
    int32_t prompt_len,
    int32_t profile_tokens,
    giggle_decode_profile_t* out_profile
);

#ifdef __cplusplus
}
#endif
