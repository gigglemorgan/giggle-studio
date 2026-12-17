#include "giggle_engine.h"
#include "giggle_cuda_common.cuh"
#include "giggle_arch.cuh"
#include "giggle_q8_1.cuh"
#include <vector>
#include <string>
#include <cstring>
#include <cstdio>
#include <iostream>
#include <chrono>

// Kernel declarations
extern "C" {
void launch_rmsnorm_fp16(const half* input, const half* weight, half* output, int batch_size, int hidden_size, float eps, cudaStream_t stream);
void launch_rmsnorm_q8_1(const half* input, const half* weight, half* output_fp16, void* output_q8, int hidden_size, float eps, cudaStream_t stream);
void launch_rope_ex(half* q, half* k, const half* v, half* k_cache, half* v_cache, int pos, int num_q_heads, int num_kv_heads, int head_dim, float freq_base, int rope_type, const float* freq_factors, cudaStream_t stream);
void launch_rope_paged(half* q, half* k, const half* v, void* const* k_pages, void* const* v_pages, int layer_idx, int pos, int num_q_heads, int num_kv_heads, int head_dim, float freq_base, int rope_type, const float* freq_factors, int kv_type_k, int kv_type_v, cudaStream_t stream);
void launch_swiglu(const half* gate, const half* up, half* output, int total_elements, cudaStream_t stream);

void launch_gemv_f16(const half* W, const half* x, const half* bias, const half* residual, half* y, int M, int K, cudaStream_t stream);
void launch_gemv_f16_f32(const half* W, const half* x, float* y, int M, int K, cudaStream_t stream);

void launch_gemv_q5_0(const void* W_blocks, const half* x, const half* bias, const half* residual, half* y, int M, int K, cudaStream_t stream);
void launch_gemv_q5_0_q8_1(const void* W_blocks, const void* x_q8, const half* bias, const half* residual, half* y, int M, int K, cudaStream_t stream);
void launch_gemv_gate_up_swiglu_q5_0_q8_1(const void* W_gate, const void* W_up, const void* x_q8, half* y, int M, int K, cudaStream_t stream);
void launch_gemv_q5_0_f32(const void* W_blocks, const half* x, float* y, int M, int K, cudaStream_t stream);

void launch_gemv_q8_0(const void* W_blocks, const half* x, const half* bias, const half* residual, half* y, int M, int K, cudaStream_t stream);
void launch_gemv_q8_0_q8_1(const void* W_blocks, const void* x_q8, const half* bias, const half* residual, half* y, int M, int K, cudaStream_t stream);
void launch_gemv_q8_0_f32(const void* W_blocks, const half* x, float* y, int M, int K, cudaStream_t stream);

void launch_gemv_q4_k(const void* W_blocks, const half* x, const half* bias, const half* residual, half* y, int M, int K, cudaStream_t stream);
void launch_gemv_q4_k_q8_1(const void* W_blocks, const void* x_q8, const half* bias, const half* residual, half* y, int M, int K, cudaStream_t stream);
void launch_gemv_gate_up_swiglu_q4_k_q8_1(const void* W_gate, const void* W_up, const void* x_q8, half* y, int M, int K, cudaStream_t stream);
void launch_gemv_q4_k_f32(const void* W_blocks, const half* x, float* y, int M, int K, cudaStream_t stream);
void launch_quantize_q8_1(const half* x, void* y_q8_1, int K, cudaStream_t stream);

void launch_gemv_q6_k(const void* W_blocks, const half* x, const half* bias, const half* residual, half* y, int M, int K, cudaStream_t stream);
void launch_gemv_q6_k_q8_1(const void* W_blocks, const void* x_q8, const half* bias, const half* residual, half* y, int M, int K, cudaStream_t stream);
void launch_gemv_q6_k_repacked_q8_1(const void* W_repacked, const void* x_q8, const half* bias, const half* residual, half* y, int M, int K, cudaStream_t stream);
void launch_gemv_q6_k_repacked_f32(const void* W_repacked, const half* x, float* y, int M, int K, cudaStream_t stream);
void launch_gemv_q6_k_f32(const void* W_blocks, const half* x, float* y, int M, int K, cudaStream_t stream);

void launch_decode_attention(const half* q, const half* k_cache, const half* v_cache, half* out, int cur_seq_len, int num_q_heads, int num_kv_heads, int head_dim, int max_ctx, cudaStream_t stream);
void launch_decode_attention_paged(const half* q, void* const* k_pages, void* const* v_pages, half* out, int layer_idx, int cur_seq_len, int num_q_heads, int num_kv_heads, int head_dim, int kv_type_k, int kv_type_v, cudaStream_t stream);
int launch_greedy_sample(const float* d_logits, int* d_out_token, int vocab_size, cudaStream_t stream);
int launch_lm_head_argmax(const void* W, int32_t w_type, const half* x, int M, int K, float* d_partial_vals, int32_t* d_partial_ids, int32_t* d_out_token, cudaStream_t stream);
int launch_lm_head_argmax_q8_1(const void* W, int32_t w_type, const void* x_q8, int M, int K, float* d_partial_vals, int32_t* d_partial_ids, int32_t* d_out_token, cudaStream_t stream);
void launch_embed_row_dequant(const void* W_embd, int32_t tensor_type, int32_t token_id, half* out, int hidden_size, cudaStream_t stream);
}

struct TensorWeight {
    void* d_ptr = nullptr;
    int32_t type = 1; // 1 = F16, 6 = Q5_0, 8 = Q8_0, 12 = Q4_K, 14 = Q6_K
    int32_t M = 0;
    int32_t K = 0;
    size_t bytes = 0;
    bool repacked = false;
};

struct LayerWeights {
    half* d_attn_norm = nullptr;
    TensorWeight q_weight;
    half* d_q_bias = nullptr;
    TensorWeight k_weight;
    half* d_k_bias = nullptr;
    TensorWeight v_weight;
    half* d_v_bias = nullptr;
    TensorWeight o_weight;

    half* d_ffn_norm = nullptr;
    TensorWeight gate_weight;
    TensorWeight up_weight;
    TensorWeight down_weight;
};

struct PoolAllocation {
    void* ptr = nullptr;
    giggle_vram_tag_t tag = GIGGLE_VRAM_TAG_OTHER;
    size_t bytes = 0;
};

struct GiggleModel {
    giggle_config_t config;
    cudaStream_t stream = nullptr;

    // Lazy paged KV cache (page tables + on-demand physical slabs)
    void** d_k_pages = nullptr;
    void** d_v_pages = nullptr;
    std::vector<void*> h_k_pages;
    std::vector<void*> h_v_pages;
    int32_t kv_max_pages = 0;
    int32_t kv_allocated_pages = 0;
    int32_t kv_used_tokens = 0;
    size_t kv_k_page_bytes = 0;
    size_t kv_v_page_bytes = 0;

    // Activations (static liveness arena: non-overlapping buffers share d_work_arena)
    uint8_t* d_scratch_arena = nullptr;
    uint8_t* d_work_arena = nullptr;
    size_t work_arena_bytes = 0;
    half* d_act_x = nullptr;
    half* d_act_norm = nullptr;
    void* d_act_q8_1 = nullptr;
    half* d_act_q = nullptr;
    half* d_act_k = nullptr;
    half* d_act_v = nullptr;
    half* d_act_attn_out = nullptr;
    half* d_act_gate = nullptr;
    half* d_act_up = nullptr;
    float* d_partial_vals = nullptr;
    int32_t* d_partial_ids = nullptr;
    int* d_sample_out = nullptr;
    float* d_logits = nullptr; // Lazily allocated only if out_logits != nullptr

    // Coalesced weight arenas per tag (1 cudaMalloc per tag instead of ~330)
    struct TagArena {
        uint8_t* base = nullptr;
        size_t cap = 0;
        size_t off = 0;
    };
    TagArena weight_arenas[GIGGLE_VRAM_TAG_COUNT];

    // Weights
    TensorWeight token_embd;
    bool token_embd_on_host = false;
    const uint8_t* h_token_embd = nullptr;
    size_t token_embd_row_bytes = 0;
    void* h_embd_row_staging = nullptr;
    void* d_embd_row_staging = nullptr;
    half* d_output_norm = nullptr;
    float* d_rope_freqs = nullptr;
    TensorWeight output_weight;
    std::vector<LayerWeights> layers;

    std::vector<PoolAllocation> pool_allocs;
    uint64_t tag_bytes[GIGGLE_VRAM_TAG_COUNT] = {0};
    uint32_t alloc_counts[GIGGLE_VRAM_TAG_COUNT] = {0};
    size_t total_vram = 0;
    size_t peak_vram = 0;
    uint64_t pre_model_cuda_used_bytes = 0;
};

static inline size_t align_up_256(size_t n) {
    return (n + 255) & ~(size_t)255;
}

static void* pool_alloc(GiggleModel* model, giggle_vram_tag_t tag, size_t bytes) {
    if (!model || bytes == 0) return nullptr;
    void* ptr = nullptr;
    CUDA_CHECK(cudaMalloc(&ptr, bytes));
    int idx = (int)tag;
    if (idx < 0 || idx >= GIGGLE_VRAM_TAG_COUNT) {
        idx = (int)GIGGLE_VRAM_TAG_OTHER;
    }
    model->pool_allocs.push_back(PoolAllocation{ptr, (giggle_vram_tag_t)idx, bytes});
    model->tag_bytes[idx] += (uint64_t)bytes;
    model->alloc_counts[idx] += 1;
    model->total_vram += bytes;
    if (model->total_vram > model->peak_vram) {
        model->peak_vram = model->total_vram;
    }
    return ptr;
}

static void* arena_alloc_weight(GiggleModel* model, giggle_vram_tag_t tag, size_t bytes) {
    if (!model || bytes == 0) return nullptr;
    int idx = (int)tag;
    if (idx >= 0 && idx < GIGGLE_VRAM_TAG_COUNT) {
        auto& a = model->weight_arenas[idx];
        size_t aligned = align_up_256(bytes);
        if (a.base && a.off + aligned <= a.cap) {
            void* ptr = a.base + a.off;
            a.off += aligned;
            return ptr;
        }
    }
    return pool_alloc(model, tag, bytes);
}

static void pool_free_all(GiggleModel* model) {
    if (!model) return;
    for (const auto& alloc : model->pool_allocs) {
        if (alloc.ptr) {
            cudaFree(alloc.ptr);
        }
    }
    model->pool_allocs.clear();
    for (int i = 0; i < GIGGLE_VRAM_TAG_COUNT; ++i) {
        model->tag_bytes[i] = 0;
        model->alloc_counts[i] = 0;
    }
    model->total_vram = 0;
}

static void pool_free_tag(GiggleModel* model, giggle_vram_tag_t tag) {
    if (!model) return;
    std::vector<PoolAllocation> kept;
    kept.reserve(model->pool_allocs.size());
    size_t new_total = 0;
    for (const auto& alloc : model->pool_allocs) {
        if (alloc.tag == tag) {
            if (alloc.ptr) {
                cudaFree(alloc.ptr);
            }
        } else {
            kept.push_back(alloc);
            new_total += alloc.bytes;
        }
    }
    model->pool_allocs.swap(kept);
    model->tag_bytes[(int)tag] = 0;
    model->alloc_counts[(int)tag] = 0;
    model->total_vram = new_total;
}

static size_t kv_vec_bytes_host(int32_t kv_type, int32_t head_dim) {
    if (kv_type == GIGGLE_KV_TYPE_Q8_0) {
        return (size_t)head_dim + (size_t)(head_dim / 32) * sizeof(half);
    }
    if (kv_type == GIGGLE_KV_TYPE_Q4_0) {
        return (size_t)(head_dim / 2) + (size_t)(head_dim / 32) * sizeof(half);
    }
    return (size_t)head_dim * sizeof(half);
}

static bool ensure_kv_pages_for_pos(GiggleModel* model, int32_t pos) {
    if (!model || pos < 0 || pos >= model->config.max_seq_len) {
        return false;
    }
    if (model->config.num_hidden_layers <= 0 || model->kv_k_page_bytes == 0 || model->kv_v_page_bytes == 0) {
        return true;
    }
    int32_t needed_pages = (pos / GIGGLE_KV_BLOCK_TOKENS) + 1;
    if (needed_pages <= model->kv_allocated_pages) {
        return true;
    }

    int32_t start_page = model->kv_allocated_pages;
    while (model->kv_allocated_pages < needed_pages) {
        int32_t rem = model->kv_max_pages - model->kv_allocated_pages;
        if (rem <= 0) return false;
        // 4 pages (64 tokens) per slab up to 256 tokens, then 16 pages (256 tokens) per slab
        int32_t step = (model->kv_allocated_pages < 16) ? 4 : 16;
        int32_t slab_pages = (rem < step) ? rem : step;

        void* k_slab = pool_alloc(model, GIGGLE_VRAM_TAG_KV, (size_t)slab_pages * model->kv_k_page_bytes);
        void* v_slab = pool_alloc(model, GIGGLE_VRAM_TAG_KV, (size_t)slab_pages * model->kv_v_page_bytes);
        if (!k_slab || !v_slab) return false;

        for (int32_t j = 0; j < slab_pages; ++j) {
            int32_t pid = model->kv_allocated_pages + j;
            model->h_k_pages[pid] = (uint8_t*)k_slab + (size_t)j * model->kv_k_page_bytes;
            model->h_v_pages[pid] = (uint8_t*)v_slab + (size_t)j * model->kv_v_page_bytes;
        }
        model->kv_allocated_pages += slab_pages;
    }

    int32_t added = model->kv_allocated_pages - start_page;
    CUDA_CHECK(cudaMemcpyAsync(
        model->d_k_pages + start_page,
        model->h_k_pages.data() + start_page,
        (size_t)added * sizeof(void*),
        cudaMemcpyHostToDevice,
        model->stream
    ));
    CUDA_CHECK(cudaMemcpyAsync(
        model->d_v_pages + start_page,
        model->h_v_pages.data() + start_page,
        (size_t)added * sizeof(void*),
        cudaMemcpyHostToDevice,
        model->stream
    ));
    return true;
}

static inline bool is_q8_1_quant_supported(int32_t w_type) {
    return w_type == 6 || w_type == 8 || w_type == 12 || w_type == 14;
}

static void dispatch_gemv(
    const TensorWeight& w,
    const half* x,
    const void* x_q8,
    const half* bias,
    const half* residual,
    half* y,
    cudaStream_t stream
) {
    if (!w.d_ptr) return;
    if (w.type == 1) { // F16
        launch_gemv_f16((const half*)w.d_ptr, x, bias, residual, y, w.M, w.K, stream);
    } else if (w.type == 6) { // Q5_0
        if (x_q8) {
            launch_gemv_q5_0_q8_1(w.d_ptr, x_q8, bias, residual, y, w.M, w.K, stream);
        } else {
            launch_gemv_q5_0(w.d_ptr, x, bias, residual, y, w.M, w.K, stream);
        }
    } else if (w.type == 8) { // Q8_0
        if (x_q8) {
            launch_gemv_q8_0_q8_1(w.d_ptr, x_q8, bias, residual, y, w.M, w.K, stream);
        } else {
            launch_gemv_q8_0(w.d_ptr, x, bias, residual, y, w.M, w.K, stream);
        }
    } else if (w.type == 12) { // Q4_K
        if (x_q8) {
            launch_gemv_q4_k_q8_1(w.d_ptr, x_q8, bias, residual, y, w.M, w.K, stream);
        } else {
            launch_gemv_q4_k(w.d_ptr, x, bias, residual, y, w.M, w.K, stream);
        }
    } else if (w.type == 14) { // Q6_K
        if (x_q8 && w.repacked) {
            launch_gemv_q6_k_repacked_q8_1(w.d_ptr, x_q8, bias, residual, y, w.M, w.K, stream);
        } else if (x_q8) {
            launch_gemv_q6_k_q8_1(w.d_ptr, x_q8, bias, residual, y, w.M, w.K, stream);
        } else {
            launch_gemv_q6_k(w.d_ptr, x, bias, residual, y, w.M, w.K, stream);
        }
    } else {
        fprintf(stderr, "[giggle-engine] Unsupported tensor type %d in dispatch_gemv\n", w.type);
    }
}

static void dispatch_gemv_f32(
    const TensorWeight& w,
    const half* x,
    float* y,
    cudaStream_t stream
) {
    if (!w.d_ptr) return;
    if (w.type == 1) {
        launch_gemv_f16_f32((const half*)w.d_ptr, x, y, w.M, w.K, stream);
    } else if (w.type == 6) {
        launch_gemv_q5_0_f32(w.d_ptr, x, y, w.M, w.K, stream);
    } else if (w.type == 8) {
        launch_gemv_q8_0_f32(w.d_ptr, x, y, w.M, w.K, stream);
    } else if (w.type == 12) {
        launch_gemv_q4_k_f32(w.d_ptr, x, y, w.M, w.K, stream);
    } else if (w.type == 14) {
        if (w.repacked) {
            launch_gemv_q6_k_repacked_f32(w.d_ptr, x, y, w.M, w.K, stream);
        } else {
            launch_gemv_q6_k_f32(w.d_ptr, x, y, w.M, w.K, stream);
        }
    } else {
        fprintf(stderr, "[giggle-engine] Unsupported LM head tensor type %d in dispatch_gemv_f32\n", w.type);
    }
}

template <int Arch>
static void fill_arch_trait_flags(giggle_runtime_arch_info_t* out) {
    out->has_cp_async = GiggleArchTraits<Arch>::has_cp_async;
    out->has_native_bf16 = GiggleArchTraits<Arch>::has_native_bf16;
    out->has_dp4a = GiggleArchTraits<Arch>::has_dp4a;
    out->has_fp8_tc = GiggleArchTraits<Arch>::has_fp8_tc;
    out->has_fp4_tc = GiggleArchTraits<Arch>::has_fp4_tc;
    out->shared_mem_per_block = GiggleArchTraits<Arch>::default_shared_mem_bytes;
}

extern "C" {

giggle_model_handle_t giggle_create_model(
    const giggle_config_t* config,
    int32_t max_seq_len
) {
    if (!config) return nullptr;

    giggle_runtime_arch_info_t arch_info{};
    if (!giggle_get_runtime_arch_info(&arch_info)) {
        fprintf(
            stderr,
            "[giggle-engine] Unsupported GPU compute capability or invalid GIGGLE_FORCE_PATH (%s, sm_%d%d)\n",
            arch_info.force_path_env,
            arch_info.cc_major,
            arch_info.cc_minor
        );
        return nullptr;
    }

    auto* model = new GiggleModel();
    model->config = *config;
    if (max_seq_len > 0) {
        model->config.max_seq_len = max_seq_len;
    }

    // Ensure primary CUDA context exists and capture pre-allocation VRAM used
    CUDA_CHECK(cudaFree(0));
    size_t init_free = 0, init_total = 0;
    if (cudaMemGetInfo(&init_free, &init_total) == cudaSuccess) {
        model->pre_model_cuda_used_bytes = (uint64_t)(init_total - init_free);
    }

    CUDA_CHECK(cudaStreamCreate(&model->stream));

    int hidden = model->config.hidden_size;
    int inter = model->config.intermediate_size;
    int max_ctx = model->config.max_seq_len;
    int num_q_heads = model->config.num_attention_heads;
    int num_kv_heads = model->config.num_key_value_heads;
    int head_dim = model->config.head_dim;
    int layers = model->config.num_hidden_layers;

    if (model->config.kv_type_k == 0) model->config.kv_type_k = GIGGLE_KV_TYPE_F16;
    if (model->config.kv_type_v == 0) model->config.kv_type_v = GIGGLE_KV_TYPE_F16;

    // 1. Lazy paged KV setup + 2. Static liveness scratch arena (single cudaMalloc)
    model->kv_k_page_bytes = (size_t)layers * num_kv_heads * GIGGLE_KV_BLOCK_TOKENS *
        kv_vec_bytes_host(model->config.kv_type_k, head_dim);
    model->kv_v_page_bytes = (size_t)layers * num_kv_heads * GIGGLE_KV_BLOCK_TOKENS *
        kv_vec_bytes_host(model->config.kv_type_v, head_dim);
    model->kv_max_pages = (max_ctx + GIGGLE_KV_BLOCK_TOKENS - 1) / GIGGLE_KV_BLOCK_TOKENS;
    model->kv_allocated_pages = 0;
    model->kv_used_tokens = 0;
    model->h_k_pages.assign((size_t)model->kv_max_pages, nullptr);
    model->h_v_pages.assign((size_t)model->kv_max_pages, nullptr);

    size_t sz_x = align_up_256((size_t)hidden * sizeof(half));
    size_t sz_norm = align_up_256((size_t)hidden * sizeof(half));
    int max_q8_k = (hidden > inter ? hidden : inter);
    if (num_q_heads * head_dim > max_q8_k) max_q8_k = num_q_heads * head_dim;
    size_t sz_q8_1 = align_up_256((size_t)((max_q8_k + QK8_1 - 1) / QK8_1) * sizeof(giggle_block_q8_1));
    size_t sz_q = align_up_256((size_t)num_q_heads * head_dim * sizeof(half));
    size_t sz_kv = align_up_256((size_t)num_kv_heads * head_dim * sizeof(half));
    size_t sz_attn = sz_q + 2 * sz_kv + sz_q; // q, k, v, attn_out
    size_t sz_mlp = 2 * align_up_256((size_t)inter * sizeof(half)); // gate (in-place mlp_out), up
    size_t sz_pvals = align_up_256(256 * sizeof(float));
    size_t sz_pids = align_up_256(256 * sizeof(int32_t));
    size_t sz_sout = align_up_256(sizeof(int32_t));
    size_t sz_arg = sz_pvals + sz_pids + sz_sout;
    size_t sz_work = sz_attn > sz_mlp ? sz_attn : sz_mlp;
    if (sz_arg > sz_work) sz_work = sz_arg;
    size_t sz_page_tbl = align_up_256((size_t)model->kv_max_pages * sizeof(void*));
    size_t total_scratch = sz_x + sz_norm + sz_q8_1 + sz_work + 2 * sz_page_tbl;

    model->d_scratch_arena = (uint8_t*)pool_alloc(model, GIGGLE_VRAM_TAG_SCRATCH, total_scratch);
    CUDA_CHECK(cudaMemsetAsync(model->d_scratch_arena, 0, total_scratch, model->stream));

    uint8_t* ptr = model->d_scratch_arena;
    model->d_act_x = (half*)ptr; ptr += sz_x;
    model->d_act_norm = (half*)ptr; ptr += sz_norm;
    model->d_act_q8_1 = ptr; ptr += sz_q8_1;
    model->d_work_arena = ptr;
    model->work_arena_bytes = sz_work;

    // Attention phase aliases
    model->d_act_q = (half*)(model->d_work_arena);
    model->d_act_k = (half*)(model->d_work_arena + sz_q);
    model->d_act_v = (half*)(model->d_work_arena + sz_q + sz_kv);
    model->d_act_attn_out = (half*)(model->d_work_arena + sz_q + 2 * sz_kv);

    // MLP phase aliases (non-overlapping with attention & sampling)
    size_t sz_inter = align_up_256((size_t)inter * sizeof(half));
    model->d_act_gate = (half*)(model->d_work_arena);
    model->d_act_up = (half*)(model->d_work_arena + sz_inter);

    // Sampling phase aliases (non-overlapping with attention & MLP)
    model->d_partial_vals = (float*)(model->d_work_arena);
    model->d_partial_ids = (int32_t*)(model->d_work_arena + sz_pvals);
    model->d_sample_out = (int*)(model->d_work_arena + sz_pvals + sz_pids);

    ptr += sz_work;
    model->d_k_pages = (void**)ptr; ptr += sz_page_tbl;
    model->d_v_pages = (void**)ptr;
    model->d_logits = nullptr;

    // 3. Initialize layers
    model->layers.resize(layers);

    CUDA_CHECK(cudaStreamSynchronize(model->stream));
    return (giggle_model_handle_t)model;
}

bool giggle_reserve_weight_arena(
    giggle_model_handle_t handle,
    size_t embd_bytes,
    size_t layer_bytes,
    size_t output_bytes
) {
    if (!handle) return false;
    auto* model = (GiggleModel*)handle;
    struct { giggle_vram_tag_t tag; size_t sz; } reqs[3] = {
        {GIGGLE_VRAM_TAG_WEIGHTS_EMBD, embd_bytes},
        {GIGGLE_VRAM_TAG_WEIGHTS_LAYER, layer_bytes},
        {GIGGLE_VRAM_TAG_WEIGHTS_OUTPUT, output_bytes},
    };
    for (const auto& r : reqs) {
        if (r.sz == 0) continue;
        int idx = (int)r.tag;
        if (!model->weight_arenas[idx].base) {
            model->weight_arenas[idx].base = (uint8_t*)pool_alloc(model, r.tag, r.sz);
            model->weight_arenas[idx].cap = r.sz;
            model->weight_arenas[idx].off = 0;
        }
    }
    return true;
}

static void* upload_tensor_to_device(
    GiggleModel* model,
    giggle_vram_tag_t tag,
    int32_t tensor_type,
    const void* host_data,
    size_t data_bytes,
    size_t num_elements,
    bool force_f16 = false
) {
    if (!host_data) return nullptr;

    void* d_ptr = nullptr;
    if (force_f16 && tensor_type == 0) { // Host is F32, convert to F16
        size_t f16_bytes = num_elements * sizeof(half);
        std::vector<half> temp(num_elements);
        const float* src = (const float*)host_data;
        for (size_t i = 0; i < num_elements; ++i) {
            temp[i] = __float2half(src[i]);
        }
        d_ptr = arena_alloc_weight(model, tag, f16_bytes);
        CUDA_CHECK(cudaMemcpyAsync(d_ptr, temp.data(), f16_bytes, cudaMemcpyHostToDevice, model->stream));
    } else {
        d_ptr = arena_alloc_weight(model, tag, data_bytes);
        CUDA_CHECK(cudaMemcpyAsync(d_ptr, host_data, data_bytes, cudaMemcpyHostToDevice, model->stream));
    }
    return d_ptr;
}

static void upload_matrix_weight(
    GiggleModel* model,
    giggle_vram_tag_t tag,
    TensorWeight& w,
    int32_t tensor_type,
    const void* host_data,
    size_t data_bytes,
    int32_t M,
    int32_t K,
    size_t num_elements
) {
    w.type = tensor_type;
    w.M = M;
    w.K = K;
    w.bytes = data_bytes;
    w.repacked = false;

    if (tensor_type == 14 && K >= 256 && (K % 256 == 0)) {
        size_t total_blocks = (size_t)M * (size_t)(K / 256);
        if (data_bytes == total_blocks * 210) {
            std::vector<uint8_t> repacked(data_bytes);
            uint8_t* bodies = repacked.data();
            uint8_t* ds = repacked.data() + total_blocks * 208;
            const uint8_t* src = (const uint8_t*)host_data;
            for (size_t i = 0; i < total_blocks; ++i) {
                std::memcpy(bodies + i * 208, src + i * 210, 208);
                std::memcpy(ds + i * 2, src + i * 210 + 208, 2);
            }
            w.d_ptr = arena_alloc_weight(model, tag, data_bytes);
            CUDA_CHECK(cudaMemcpy(w.d_ptr, repacked.data(), data_bytes, cudaMemcpyHostToDevice));
            w.repacked = true;
            return;
        }
    }

    w.d_ptr = upload_tensor_to_device(model, tag, tensor_type, host_data, data_bytes, num_elements, false);
}

bool giggle_set_tensor(
    giggle_model_handle_t handle,
    const char* tensor_name,
    int32_t tensor_type,
    const void* host_data,
    size_t data_bytes,
    const int64_t* shape,
    int32_t n_dims
) {
    if (!handle || !tensor_name || !host_data) return false;
    auto* model = (GiggleModel*)handle;

    std::string name(tensor_name);

    // Compute dimensions
    int32_t M = 1, K = 1;
    size_t num_elements = 1;
    for (int i = 0; i < n_dims; ++i) {
        num_elements *= (size_t)shape[i];
    }
    if (n_dims >= 2) {
        // GGUF stores 2D matrix shape as [K, M] in metadata, which corresponds to [M, K] in memory
        K = (int32_t)shape[0];
        M = (int32_t)shape[1];
    } else if (n_dims == 1) {
        M = (int32_t)shape[0];
        K = 1;
    }

    if (name == "token_embd.weight") {
        bool convert_f32_to_f16 = (tensor_type == 0);
        model->token_embd.d_ptr = upload_tensor_to_device(
            model, GIGGLE_VRAM_TAG_WEIGHTS_EMBD, tensor_type, host_data, data_bytes, num_elements, convert_f32_to_f16
        );
        model->token_embd.type = convert_f32_to_f16 ? 1 : tensor_type;
        model->token_embd.M = M;
        model->token_embd.K = K;
        model->token_embd.bytes = convert_f32_to_f16 ? (num_elements * sizeof(half)) : data_bytes;
        model->token_embd_on_host = false;
        return true;
    }
    if (name == "output_norm.weight") {
        model->d_output_norm = (half*)upload_tensor_to_device(
            model, GIGGLE_VRAM_TAG_WEIGHTS_OUTPUT, tensor_type, host_data, data_bytes, num_elements, true
        );
        return true;
    }
    if (name == "rope_freqs.weight") {
        // Keep FP32 frequency divisors for Llama-3 RoPE scaling
        model->d_rope_freqs = (float*)upload_tensor_to_device(
            model, GIGGLE_VRAM_TAG_WEIGHTS_OUTPUT, tensor_type, host_data, data_bytes, num_elements, false
        );
        return true;
    }
    if (name == "output.weight") {
        upload_matrix_weight(model, GIGGLE_VRAM_TAG_WEIGHTS_OUTPUT, model->output_weight, tensor_type, host_data, data_bytes, M, K, num_elements);
        return true;
    }

    // Check layer tensors: "blk.{L}.{subname}"
    if (name.rfind("blk.", 0) == 0) {
        size_t dot1 = 4;
        size_t dot2 = name.find('.', dot1);
        if (dot2 != std::string::npos) {
            int layer_idx = std::stoi(name.substr(dot1, dot2 - dot1));
            if (layer_idx < 0 || layer_idx >= (int)model->layers.size()) return false;

            std::string sub = name.substr(dot2 + 1);
            auto& l = model->layers[layer_idx];

            if (sub == "attn_norm.weight") {
                l.d_attn_norm = (half*)upload_tensor_to_device(model, GIGGLE_VRAM_TAG_WEIGHTS_LAYER, tensor_type, host_data, data_bytes, num_elements, true);
                return true;
            }
            if (sub == "attn_q.weight") {
                upload_matrix_weight(model, GIGGLE_VRAM_TAG_WEIGHTS_LAYER, l.q_weight, tensor_type, host_data, data_bytes, M, K, num_elements);
                return true;
            }
            if (sub == "attn_q.bias") {
                l.d_q_bias = (half*)upload_tensor_to_device(model, GIGGLE_VRAM_TAG_WEIGHTS_LAYER, tensor_type, host_data, data_bytes, num_elements, true);
                return true;
            }
            if (sub == "attn_k.weight") {
                upload_matrix_weight(model, GIGGLE_VRAM_TAG_WEIGHTS_LAYER, l.k_weight, tensor_type, host_data, data_bytes, M, K, num_elements);
                return true;
            }
            if (sub == "attn_k.bias") {
                l.d_k_bias = (half*)upload_tensor_to_device(model, GIGGLE_VRAM_TAG_WEIGHTS_LAYER, tensor_type, host_data, data_bytes, num_elements, true);
                return true;
            }
            if (sub == "attn_v.weight") {
                upload_matrix_weight(model, GIGGLE_VRAM_TAG_WEIGHTS_LAYER, l.v_weight, tensor_type, host_data, data_bytes, M, K, num_elements);
                return true;
            }
            if (sub == "attn_v.bias") {
                l.d_v_bias = (half*)upload_tensor_to_device(model, GIGGLE_VRAM_TAG_WEIGHTS_LAYER, tensor_type, host_data, data_bytes, num_elements, true);
                return true;
            }
            if (sub == "attn_output.weight") {
                upload_matrix_weight(model, GIGGLE_VRAM_TAG_WEIGHTS_LAYER, l.o_weight, tensor_type, host_data, data_bytes, M, K, num_elements);
                return true;
            }
            if (sub == "ffn_norm.weight") {
                l.d_ffn_norm = (half*)upload_tensor_to_device(model, GIGGLE_VRAM_TAG_WEIGHTS_LAYER, tensor_type, host_data, data_bytes, num_elements, true);
                return true;
            }
            if (sub == "ffn_gate.weight") {
                upload_matrix_weight(model, GIGGLE_VRAM_TAG_WEIGHTS_LAYER, l.gate_weight, tensor_type, host_data, data_bytes, M, K, num_elements);
                return true;
            }
            if (sub == "ffn_up.weight") {
                upload_matrix_weight(model, GIGGLE_VRAM_TAG_WEIGHTS_LAYER, l.up_weight, tensor_type, host_data, data_bytes, M, K, num_elements);
                return true;
            }
            if (sub == "ffn_down.weight") {
                upload_matrix_weight(model, GIGGLE_VRAM_TAG_WEIGHTS_LAYER, l.down_weight, tensor_type, host_data, data_bytes, M, K, num_elements);
                return true;
            }
        }
    }

    return false;
}

bool giggle_set_host_tensor(
    giggle_model_handle_t handle,
    const char* tensor_name,
    int32_t tensor_type,
    const void* host_data,
    size_t data_bytes,
    const int64_t* shape,
    int32_t n_dims
) {
    if (!handle || !tensor_name || !host_data || data_bytes == 0) return false;
    auto* model = (GiggleModel*)handle;
    std::string name(tensor_name);
    if (name != "token_embd.weight") {
        return false;
    }
    if (tensor_type != 0 && tensor_type != 1 && tensor_type != 6 &&
        tensor_type != 8 && tensor_type != 12 && tensor_type != 14) {
        fprintf(stderr, "[giggle-engine] Unsupported host embedding tensor_type=%d\n", tensor_type);
        return false;
    }

    int32_t M = 1, K = 1;
    if (n_dims >= 2) {
        K = (int32_t)shape[0];
        M = (int32_t)shape[1];
    } else if (n_dims == 1) {
        M = (int32_t)shape[0];
        K = 1;
    }
    if (M <= 0 || data_bytes % (size_t)M != 0) {
        fprintf(stderr, "[giggle-engine] Invalid host embedding shape M=%d bytes=%zu\n", M, data_bytes);
        return false;
    }

    size_t row_bytes = data_bytes / (size_t)M;
    if (model->h_embd_row_staging) {
        cudaFreeHost(model->h_embd_row_staging);
        model->h_embd_row_staging = nullptr;
    }
    CUDA_CHECK(cudaMallocHost(&model->h_embd_row_staging, row_bytes));
    if (row_bytes <= model->work_arena_bytes && model->d_work_arena) {
        model->d_embd_row_staging = model->d_work_arena;
    } else {
        model->d_embd_row_staging = pool_alloc(model, GIGGLE_VRAM_TAG_SCRATCH, row_bytes);
    }

    model->token_embd_on_host = true;
    model->h_token_embd = (const uint8_t*)host_data;
    model->token_embd_row_bytes = row_bytes;
    model->token_embd.d_ptr = nullptr;
    model->token_embd.type = tensor_type;
    model->token_embd.M = M;
    model->token_embd.K = K;
    model->token_embd.bytes = data_bytes;
    return true;
}

bool giggle_finalize_model(giggle_model_handle_t handle) {
    if (!handle) return false;
    auto* model = (GiggleModel*)handle;

    // Handle tied output weight (if output.weight is not provided, share quantized token_embd)
    if (!model->output_weight.d_ptr) {
        if (model->token_embd_on_host) {
            fprintf(stderr, "[giggle-engine] Tied output.weight requires token_embd.weight in VRAM\n");
            return false;
        }
        if (model->token_embd.d_ptr) {
            model->output_weight = model->token_embd;
        }
    }

    CUDA_CHECK(cudaStreamSynchronize(model->stream));
    return true;
}

void giggle_reset_kv_cache(giggle_model_handle_t handle) {
    if (!handle) return;
    auto* model = (GiggleModel*)handle;
    model->kv_used_tokens = 0;
}

void giggle_release_kv_cache(giggle_model_handle_t handle) {
    if (!handle) return;
    auto* model = (GiggleModel*)handle;
    if (model->stream) {
        cudaStreamSynchronize(model->stream);
    }
    pool_free_tag(model, GIGGLE_VRAM_TAG_KV);
    std::fill(model->h_k_pages.begin(), model->h_k_pages.end(), nullptr);
    std::fill(model->h_v_pages.begin(), model->h_v_pages.end(), nullptr);
    if (model->d_k_pages && model->kv_max_pages > 0) {
        CUDA_CHECK(cudaMemsetAsync(model->d_k_pages, 0, (size_t)model->kv_max_pages * sizeof(void*), model->stream));
        CUDA_CHECK(cudaMemsetAsync(model->d_v_pages, 0, (size_t)model->kv_max_pages * sizeof(void*), model->stream));
        CUDA_CHECK(cudaStreamSynchronize(model->stream));
    }
    model->kv_allocated_pages = 0;
    model->kv_used_tokens = 0;
}

void giggle_free_model(giggle_model_handle_t handle) {
    if (!handle) return;
    auto* model = (GiggleModel*)handle;

    if (model->stream) {
        cudaStreamSynchronize(model->stream);
    }

    pool_free_all(model);

    if (model->h_embd_row_staging) {
        cudaFreeHost(model->h_embd_row_staging);
        model->h_embd_row_staging = nullptr;
    }

    if (model->stream) {
        cudaStreamDestroy(model->stream);
        model->stream = nullptr;
    }

    delete model;
}

bool giggle_get_config(giggle_model_handle_t handle, giggle_config_t* out_config) {
    if (!handle || !out_config) return false;
    auto* model = (GiggleModel*)handle;
    *out_config = model->config;
    return true;
}

size_t giggle_get_vram_usage(giggle_model_handle_t handle) {
    if (!handle) return 0;
    auto* model = (GiggleModel*)handle;
    return model->total_vram;
}

bool giggle_get_vram_breakdown(
    giggle_model_handle_t handle,
    giggle_vram_breakdown_t* out_breakdown
) {
    if (!handle || !out_breakdown) return false;
    auto* model = (GiggleModel*)handle;
    std::memset(out_breakdown, 0, sizeof(*out_breakdown));
    out_breakdown->weights_embd_bytes = model->tag_bytes[GIGGLE_VRAM_TAG_WEIGHTS_EMBD];
    out_breakdown->weights_layer_bytes = model->tag_bytes[GIGGLE_VRAM_TAG_WEIGHTS_LAYER];
    out_breakdown->weights_output_bytes = model->tag_bytes[GIGGLE_VRAM_TAG_WEIGHTS_OUTPUT];
    out_breakdown->kv_bytes = model->tag_bytes[GIGGLE_VRAM_TAG_KV];
    out_breakdown->scratch_bytes = model->tag_bytes[GIGGLE_VRAM_TAG_SCRATCH];
    out_breakdown->other_bytes = model->tag_bytes[GIGGLE_VRAM_TAG_OTHER];
    out_breakdown->total_pool_bytes = (uint64_t)model->total_vram;
    out_breakdown->peak_pool_bytes = (uint64_t)model->peak_vram;
    out_breakdown->pre_model_cuda_used_bytes = model->pre_model_cuda_used_bytes;
    for (int i = 0; i < GIGGLE_VRAM_TAG_COUNT; ++i) {
        out_breakdown->alloc_counts[i] = model->alloc_counts[i];
    }
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        out_breakdown->cuda_free_bytes = (uint64_t)free_b;
        out_breakdown->cuda_total_bytes = (uint64_t)total_b;
    }
    return true;
}

bool giggle_cuda_init_context(void) {
    cudaError_t err = cudaFree(0);
    return err == cudaSuccess;
}

bool giggle_get_cuda_mem_info(size_t* out_free_bytes, size_t* out_total_bytes) {
    if (!out_free_bytes || !out_total_bytes) return false;
    cudaError_t err = cudaMemGetInfo(out_free_bytes, out_total_bytes);
    return err == cudaSuccess;
}

bool giggle_get_runtime_arch_info(giggle_runtime_arch_info_t* out_info) {
    if (!out_info) return false;
    std::memset(out_info, 0, sizeof(*out_info));

    const char* force_env = std::getenv("GIGGLE_FORCE_PATH");
    if (force_env && force_env[0] != '\0') {
        std::snprintf(out_info->force_path_env, sizeof(out_info->force_path_env), "%s", force_env);
    } else {
        std::snprintf(out_info->force_path_env, sizeof(out_info->force_path_env), "%s", "native");
    }

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        return false;
    }
    out_info->device_index = dev;

    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
        return false;
    }
    std::snprintf(out_info->device_name, sizeof(out_info->device_name), "%s", prop.name);
    out_info->cc_major = prop.major;
    out_info->cc_minor = prop.minor;
    out_info->hw_cc = prop.major * 10 + prop.minor;
    out_info->multi_processor_count = prop.multiProcessorCount;
    out_info->total_global_mem_bytes = (uint64_t)prop.totalGlobalMem;
    out_info->shared_mem_per_block_optin = (uint64_t)prop.sharedMemPerBlockOptin;

    int driver_ver = 0, runtime_ver = 0;
    if (cudaDriverGetVersion(&driver_ver) == cudaSuccess) {
        out_info->cuda_driver_version = driver_ver;
    }
    if (cudaRuntimeGetVersion(&runtime_ver) == cudaSuccess) {
        out_info->cuda_runtime_version = runtime_ver;
    }

    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        out_info->free_global_mem_bytes = (uint64_t)free_b;
    }

    if (out_info->hw_cc < 75) {
        return false;
    }

    int forced_cc = giggle_parse_force_path_env(force_env);
    if (forced_cc < 0) {
        return false;
    }
    if (forced_cc > 0 && forced_cc > out_info->hw_cc) {
        return false;
    }

    int hw_bucket = giggle_bucket_arch_path(out_info->hw_cc);
    int active_cc = (forced_cc > 0) ? forced_cc : hw_bucket;
    out_info->active_path_cc = active_cc;
    out_info->emulated = (forced_cc > 0 && forced_cc != out_info->hw_cc);
    std::snprintf(out_info->active_path_name, sizeof(out_info->active_path_name), "sm%d", active_cc);

    if (active_cc == 75) {
        fill_arch_trait_flags<75>(out_info);
    } else if (active_cc == 80) {
        fill_arch_trait_flags<80>(out_info);
    } else if (active_cc == 89) {
        fill_arch_trait_flags<89>(out_info);
    } else {
        fill_arch_trait_flags<120>(out_info);
    }

    // Clamp opt-in shared memory if emulating an older architecture path
    if (active_cc < 80 && out_info->shared_mem_per_block_optin > 65536) {
        out_info->shared_mem_per_block_optin = 65536;
    } else if (active_cc == 89 && out_info->shared_mem_per_block_optin > 101376) {
        out_info->shared_mem_per_block_optin = 101376;
    }
    return true;
}

int32_t giggle_prefill_sample(
    giggle_model_handle_t handle,
    const int32_t* tokens,
    int32_t n_tokens,
    float* out_logits
) {
    if (!handle || !tokens || n_tokens <= 0) return -1;
    auto* model = (GiggleModel*)handle;
    int32_t chunk = model->config.prefill_chunk_size > 0 ? model->config.prefill_chunk_size : 256;

    int32_t next_tok = 0;
    for (int32_t c0 = 0; c0 < n_tokens; c0 += chunk) {
        int32_t c1 = c0 + chunk;
        if (c1 > n_tokens) c1 = n_tokens;
        for (int32_t t = c0; t < c1; ++t) {
            next_tok = giggle_decode_step(handle, tokens[t], t, (t == n_tokens - 1) ? out_logits : nullptr);
        }
    }
    return next_tok;
}

bool giggle_prefill(
    giggle_model_handle_t handle,
    const int32_t* tokens,
    int32_t n_tokens,
    float* out_logits
) {
    return giggle_prefill_sample(handle, tokens, n_tokens, out_logits) >= 0;
}

int32_t giggle_decode_step(
    giggle_model_handle_t handle,
    int32_t token_id,
    int32_t pos,
    float* out_logits
) {
    if (!handle) return 0;
    auto* model = (GiggleModel*)handle;

    int hidden = model->config.hidden_size;
    int inter = model->config.intermediate_size;
    int num_q_heads = model->config.num_attention_heads;
    int num_kv_heads = model->config.num_key_value_heads;
    int head_dim = model->config.head_dim;
    float eps = model->config.rms_norm_eps;
    float rope_base = model->config.rope_freq_base;
    int rope_type = model->config.rope_type;
    int kv_type_k = model->config.kv_type_k;
    int kv_type_v = model->config.kv_type_v;
    cudaStream_t st = model->stream;

    if (!ensure_kv_pages_for_pos(model, pos)) {
        fprintf(stderr, "[giggle-engine] KV position %d exceeds max_seq_len=%d\n", pos, model->config.max_seq_len);
        return 0;
    }
    if (pos + 1 > model->kv_used_tokens) {
        model->kv_used_tokens = pos + 1;
    }

    // 1. Embedding lookup: x_0 = dequant(token_embd[token_id])
    if (token_id < 0 || token_id >= model->config.vocab_size) {
        token_id = 0;
    }
    if (model->token_embd_on_host && model->h_token_embd) {
        const uint8_t* src_row = model->h_token_embd + (size_t)token_id * model->token_embd_row_bytes;
        std::memcpy(model->h_embd_row_staging, src_row, model->token_embd_row_bytes);
        CUDA_CHECK(cudaMemcpyAsync(
            model->d_embd_row_staging,
            model->h_embd_row_staging,
            model->token_embd_row_bytes,
            cudaMemcpyHostToDevice,
            st
        ));
        launch_embed_row_dequant(
            model->d_embd_row_staging,
            model->token_embd.type,
            0,
            model->d_act_x,
            hidden,
            st
        );
    } else if (model->token_embd.d_ptr) {
        launch_embed_row_dequant(
            model->token_embd.d_ptr,
            model->token_embd.type,
            token_id,
            model->d_act_x,
            hidden,
            st
        );
    }

    // 2. Transformer layers
    for (int l = 0; l < model->config.num_hidden_layers; ++l) {
        auto& layer = model->layers[l];

        // 2a-b. Fused Pre-attention RMSNorm (+ Q8_1 quantization) and Q, K, V projections
        const bool qkv_uses_q8 = is_q8_1_quant_supported(layer.q_weight.type) ||
                                 is_q8_1_quant_supported(layer.k_weight.type) ||
                                 is_q8_1_quant_supported(layer.v_weight.type);
        const bool qkv_needs_fp16 = (layer.q_weight.type == 1 || layer.k_weight.type == 1 || layer.v_weight.type == 1);
        const void* qkv_q8 = nullptr;
        if (qkv_uses_q8 && (hidden % QK8_1 == 0)) {
            launch_rmsnorm_q8_1(
                model->d_act_x,
                layer.d_attn_norm,
                qkv_needs_fp16 ? model->d_act_norm : nullptr,
                model->d_act_q8_1,
                hidden,
                eps,
                st
            );
            qkv_q8 = model->d_act_q8_1;
        } else {
            launch_rmsnorm_fp16(
                model->d_act_x,
                layer.d_attn_norm,
                model->d_act_norm,
                1, hidden, eps, st
            );
        }
        dispatch_gemv(layer.q_weight, model->d_act_norm, qkv_q8, layer.d_q_bias, nullptr, model->d_act_q, st);
        dispatch_gemv(layer.k_weight, model->d_act_norm, qkv_q8, layer.d_k_bias, nullptr, model->d_act_k, st);
        dispatch_gemv(layer.v_weight, model->d_act_norm, qkv_q8, layer.d_v_bias, nullptr, model->d_act_v, st);

        // 2c. RoPE + write K and V into lazy paged KV cache
        launch_rope_paged(
            model->d_act_q,
            model->d_act_k,
            model->d_act_v,
            model->d_k_pages,
            model->d_v_pages,
            l,
            pos,
            num_q_heads,
            num_kv_heads,
            head_dim,
            rope_base,
            rope_type,
            model->d_rope_freqs,
            kv_type_k,
            kv_type_v,
            st
        );

        // 2d. Decode Attention (GQA, online softmax + fused KV dequant)
        launch_decode_attention_paged(
            model->d_act_q,
            model->d_k_pages,
            model->d_v_pages,
            model->d_act_attn_out,
            l,
            pos + 1,
            num_q_heads,
            num_kv_heads,
            head_dim,
            kv_type_k,
            kv_type_v,
            st
        );

        // 2e. Output projection + Residual addition: d_act_x += attn_out @ W_o
        const void* o_q8 = nullptr;
        if (is_q8_1_quant_supported(layer.o_weight.type) && (layer.o_weight.K % QK8_1 == 0)) {
            launch_quantize_q8_1(model->d_act_attn_out, model->d_act_q8_1, layer.o_weight.K, st);
            o_q8 = model->d_act_q8_1;
        }
        dispatch_gemv(layer.o_weight, model->d_act_attn_out, o_q8, nullptr, model->d_act_x, model->d_act_x, st);

        // 2f-g. Fused Pre-FFN RMSNorm (+ Q8_1 quantization) and Gate, Up projections
        const bool ffn_uses_q8 = is_q8_1_quant_supported(layer.gate_weight.type) ||
                                 is_q8_1_quant_supported(layer.up_weight.type);
        const bool ffn_needs_fp16 = (layer.gate_weight.type == 1 || layer.up_weight.type == 1);
        const void* ffn_q8 = nullptr;
        if (ffn_uses_q8 && (hidden % QK8_1 == 0)) {
            launch_rmsnorm_q8_1(
                model->d_act_x,
                layer.d_ffn_norm,
                ffn_needs_fp16 ? model->d_act_norm : nullptr,
                model->d_act_q8_1,
                hidden,
                eps,
                st
            );
            ffn_q8 = model->d_act_q8_1;
        } else {
            launch_rmsnorm_fp16(
                model->d_act_x,
                layer.d_ffn_norm,
                model->d_act_norm,
                1, hidden, eps, st
            );
        }
        if (ffn_q8 && layer.gate_weight.type == 12 && layer.up_weight.type == 12 &&
            layer.gate_weight.M == inter && layer.up_weight.M == inter) {
            launch_gemv_gate_up_swiglu_q4_k_q8_1(
                layer.gate_weight.d_ptr,
                layer.up_weight.d_ptr,
                ffn_q8,
                model->d_act_gate,
                inter,
                hidden,
                st
            );
        } else if (ffn_q8 && layer.gate_weight.type == 6 && layer.up_weight.type == 6 &&
                   layer.gate_weight.M == inter && layer.up_weight.M == inter) {
            launch_gemv_gate_up_swiglu_q5_0_q8_1(
                layer.gate_weight.d_ptr,
                layer.up_weight.d_ptr,
                ffn_q8,
                model->d_act_gate,
                inter,
                hidden,
                st
            );
        } else {
            dispatch_gemv(layer.gate_weight, model->d_act_norm, ffn_q8, nullptr, nullptr, model->d_act_gate, st);
            dispatch_gemv(layer.up_weight, model->d_act_norm, ffn_q8, nullptr, nullptr, model->d_act_up, st);

            // 2h. SwiGLU activation (in-place into d_act_gate)
            launch_swiglu(
                model->d_act_gate,
                model->d_act_up,
                model->d_act_gate,
                inter,
                st
            );
        }

        // 2i. Down projection + Residual addition: d_act_x += mlp_out @ W_down
        const void* down_q8 = nullptr;
        if (is_q8_1_quant_supported(layer.down_weight.type) && (inter % QK8_1 == 0)) {
            launch_quantize_q8_1(model->d_act_gate, model->d_act_q8_1, inter, st);
            down_q8 = model->d_act_q8_1;
        }
        dispatch_gemv(layer.down_weight, model->d_act_gate, down_q8, nullptr, model->d_act_x, model->d_act_x, st);
    }

    // 3-4. Final Output Norm (+ Q8_1) & LM Head + Greedy Sampling
    int next_token = 0;
    if (!out_logits) {
        if (is_q8_1_quant_supported(model->output_weight.type) && (hidden % QK8_1 == 0)) {
            launch_rmsnorm_q8_1(
                model->d_act_x,
                model->d_output_norm,
                nullptr,
                model->d_act_q8_1,
                hidden,
                eps,
                st
            );
            int32_t lm_wtype = (model->output_weight.type == 14 && model->output_weight.repacked) ? 114 : model->output_weight.type;
            next_token = launch_lm_head_argmax_q8_1(
                model->output_weight.d_ptr,
                lm_wtype,
                model->d_act_q8_1,
                model->output_weight.M,
                model->output_weight.K,
                model->d_partial_vals,
                model->d_partial_ids,
                model->d_sample_out,
                st
            );
        } else {
            launch_rmsnorm_fp16(
                model->d_act_x,
                model->d_output_norm,
                model->d_act_norm,
                1, hidden, eps, st
            );
            next_token = launch_lm_head_argmax(
                model->output_weight.d_ptr,
                model->output_weight.type,
                model->d_act_norm,
                model->output_weight.M,
                model->output_weight.K,
                model->d_partial_vals,
                model->d_partial_ids,
                model->d_sample_out,
                st
            );
        }
    } else {
        launch_rmsnorm_fp16(
            model->d_act_x,
            model->d_output_norm,
            model->d_act_norm,
            1, hidden, eps, st
        );
        if (!model->d_logits) {
            model->d_logits = (float*)pool_alloc(
                model, GIGGLE_VRAM_TAG_SCRATCH, (size_t)model->config.vocab_size * sizeof(float)
            );
        }
        dispatch_gemv_f32(
            model->output_weight,
            model->d_act_norm,
            model->d_logits,
            st
        );
        next_token = launch_greedy_sample(
            model->d_logits,
            model->d_sample_out,
            model->config.vocab_size,
            st
        );
        CUDA_CHECK(cudaMemcpyAsync(
            out_logits,
            model->d_logits,
            model->config.vocab_size * sizeof(float),
            cudaMemcpyDeviceToHost,
            st
        ));
        CUDA_CHECK(cudaStreamSynchronize(st));
    }

    return next_token;
}

__global__ void d2d_copy_uint4_kernel(
    const uint4* __restrict__ src,
    uint4* __restrict__ dst,
    size_t n_vec4
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n_vec4; i += stride) {
        dst[i] = src[i];
    }
}

bool giggle_measure_d2d_bandwidth(
    size_t buffer_bytes,
    int32_t iters,
    double* out_kernel_gbps,
    double* out_memcpy_gbps
) {
    if (!out_kernel_gbps || !out_memcpy_gbps || buffer_bytes < 1024 || iters <= 0) {
        return false;
    }
    size_t n_vec4 = buffer_bytes / sizeof(uint4);
    size_t aligned_bytes = n_vec4 * sizeof(uint4);
    void* d_src = nullptr;
    void* d_dst = nullptr;
    if (cudaMalloc(&d_src, aligned_bytes) != cudaSuccess) return false;
    if (cudaMalloc(&d_dst, aligned_bytes) != cudaSuccess) {
        cudaFree(d_src);
        return false;
    }
    CUDA_CHECK(cudaMemset(d_src, 0x5A, aligned_bytes));
    CUDA_CHECK(cudaMemset(d_dst, 0x00, aligned_bytes));

    cudaStream_t st = nullptr;
    CUDA_CHECK(cudaStreamCreate(&st));
    cudaEvent_t ev_start{}, ev_stop{};
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));

    int threads = 256;
    int blocks = 1024;
    // Warmup
    for (int i = 0; i < 5; ++i) {
        d2d_copy_uint4_kernel<<<blocks, threads, 0, st>>>((const uint4*)d_src, (uint4*)d_dst, n_vec4);
        CUDA_CHECK(cudaMemcpyAsync(d_dst, d_src, aligned_bytes, cudaMemcpyDeviceToDevice, st));
    }
    CUDA_CHECK(cudaStreamSynchronize(st));

    // Kernel copy (reads aligned_bytes + writes aligned_bytes = 2 * aligned_bytes per iter)
    CUDA_CHECK(cudaEventRecord(ev_start, st));
    for (int i = 0; i < iters; ++i) {
        d2d_copy_uint4_kernel<<<blocks, threads, 0, st>>>((const uint4*)d_src, (uint4*)d_dst, n_vec4);
    }
    CUDA_CHECK(cudaEventRecord(ev_stop, st));
    CUDA_CHECK(cudaEventSynchronize(ev_stop));
    float kern_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&kern_ms, ev_start, ev_stop));

    // cudaMemcpyAsync D2D
    CUDA_CHECK(cudaEventRecord(ev_start, st));
    for (int i = 0; i < iters; ++i) {
        CUDA_CHECK(cudaMemcpyAsync(d_dst, d_src, aligned_bytes, cudaMemcpyDeviceToDevice, st));
    }
    CUDA_CHECK(cudaEventRecord(ev_stop, st));
    CUDA_CHECK(cudaEventSynchronize(ev_stop));
    float memcpy_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&memcpy_ms, ev_start, ev_stop));

    double total_bytes_moved = 2.0 * (double)aligned_bytes * (double)iters;
    *out_kernel_gbps = (kern_ms > 0.0f) ? (total_bytes_moved / ((double)kern_ms * 1e6)) : 0.0;
    *out_memcpy_gbps = (memcpy_ms > 0.0f) ? (total_bytes_moved / ((double)memcpy_ms * 1e6)) : 0.0;

    cudaEventDestroy(ev_start);
    cudaEventDestroy(ev_stop);
    cudaStreamDestroy(st);
    cudaFree(d_src);
    cudaFree(d_dst);
    return true;
}

bool giggle_profile_decode(
    giggle_model_handle_t handle,
    int32_t prompt_len,
    int32_t profile_tokens,
    giggle_decode_profile_t* out_profile
) {
    if (!handle || !out_profile || profile_tokens <= 0) return false;
    std::memset(out_profile, 0, sizeof(*out_profile));
    auto* model = (GiggleModel*)handle;

    giggle_reset_kv_cache(handle);
    int cur_tok = 1;
    for (int p = 0; p < prompt_len; ++p) {
        cur_tok = giggle_decode_step(handle, (p % 100) + 1, p, nullptr);
    }

    int hidden = model->config.hidden_size;
    int inter = model->config.intermediate_size;
    int num_q_heads = model->config.num_attention_heads;
    int num_kv_heads = model->config.num_key_value_heads;
    int head_dim = model->config.head_dim;
    int layers = model->config.num_hidden_layers;
    float eps = model->config.rms_norm_eps;
    float rope_base = model->config.rope_freq_base;
    int rope_type = model->config.rope_type;
    int kv_type_k = model->config.kv_type_k;
    int kv_type_v = model->config.kv_type_v;
    cudaStream_t st = model->stream;

    // Categories:
    // 0: embd_lookup, 1: rmsnorm, 2: q_proj, 3: k_proj, 4: v_proj,
    // 5: rope_kv, 6: attention, 7: o_proj, 8: gate_proj, 9: up_proj,
    // 10: swiglu, 11: down_proj, 12: lm_head_argmax
    const int n_ops_per_step = 1 + layers * 12 + 2; // embd + 12/layer + final_norm + lm_head
    std::vector<cudaEvent_t> evs((size_t)n_ops_per_step + 1);
    std::vector<int> op_cat((size_t)n_ops_per_step);
    for (auto& e : evs) {
        CUDA_CHECK(cudaEventCreate(&e));
    }

    double sum_ms[GIGGLE_PROF_CAT_COUNT] = {0};
    double sum_bytes[GIGGLE_PROF_CAT_COUNT] = {0};
    double total_gpu_ms = 0.0;
    double total_wall_ms = 0.0;

    for (int step = 0; step < profile_tokens; ++step) {
        int pos = prompt_len + step;
        if (!ensure_kv_pages_for_pos(model, pos)) {
            for (auto& e : evs) cudaEventDestroy(e);
            return false;
        }
        if (pos + 1 > model->kv_used_tokens) {
            model->kv_used_tokens = pos + 1;
        }

        int op_idx = 0;
        auto t0 = std::chrono::steady_clock::now();
        CUDA_CHECK(cudaEventRecord(evs[0], st));

        // 0: embd_lookup
        int32_t tok = (cur_tok >= 0 && cur_tok < model->config.vocab_size) ? cur_tok : 0;
        if (model->token_embd_on_host && model->h_token_embd) {
            const uint8_t* src_row = model->h_token_embd + (size_t)tok * model->token_embd_row_bytes;
            std::memcpy(model->h_embd_row_staging, src_row, model->token_embd_row_bytes);
            CUDA_CHECK(cudaMemcpyAsync(model->d_embd_row_staging, model->h_embd_row_staging, model->token_embd_row_bytes, cudaMemcpyHostToDevice, st));
            launch_embed_row_dequant(model->d_embd_row_staging, model->token_embd.type, 0, model->d_act_x, hidden, st);
            sum_bytes[0] += (double)model->token_embd_row_bytes + (double)hidden * sizeof(half);
        } else if (model->token_embd.d_ptr) {
            launch_embed_row_dequant(model->token_embd.d_ptr, model->token_embd.type, tok, model->d_act_x, hidden, st);
            sum_bytes[0] += (double)model->token_embd_row_bytes + (double)hidden * sizeof(half);
        }
        if (step == 0) {
            out_profile->calls_per_token[0] += 1;
            out_profile->quant_mask[0] |= (1u << (uint32_t)model->token_embd.type);
        }
        op_cat[op_idx] = 0;
        CUDA_CHECK(cudaEventRecord(evs[++op_idx], st));

        for (int l = 0; l < layers; ++l) {
            auto& layer = model->layers[l];
            // rmsnorm (+ Q8_1 fused)
            const bool p_qkv_uses_q8 = is_q8_1_quant_supported(layer.q_weight.type) ||
                                       is_q8_1_quant_supported(layer.k_weight.type) ||
                                       is_q8_1_quant_supported(layer.v_weight.type);
            const bool p_qkv_fp16 = (layer.q_weight.type == 1 || layer.k_weight.type == 1 || layer.v_weight.type == 1);
            const void* qkv_q8 = nullptr;
            if (p_qkv_uses_q8 && (hidden % QK8_1 == 0)) {
                launch_rmsnorm_q8_1(model->d_act_x, layer.d_attn_norm, p_qkv_fp16 ? model->d_act_norm : nullptr, model->d_act_q8_1, hidden, eps, st);
                qkv_q8 = model->d_act_q8_1;
            } else {
                launch_rmsnorm_fp16(model->d_act_x, layer.d_attn_norm, model->d_act_norm, 1, hidden, eps, st);
            }
            sum_bytes[1] += 3.0 * (double)hidden * sizeof(half);
            op_cat[op_idx] = 1;
            CUDA_CHECK(cudaEventRecord(evs[++op_idx], st));

            dispatch_gemv(layer.q_weight, model->d_act_norm, qkv_q8, layer.d_q_bias, nullptr, model->d_act_q, st);
            sum_bytes[2] += (double)layer.q_weight.bytes + (double)(layer.q_weight.K + layer.q_weight.M) * sizeof(half);
            op_cat[op_idx] = 2;
            CUDA_CHECK(cudaEventRecord(evs[++op_idx], st));

            dispatch_gemv(layer.k_weight, model->d_act_norm, qkv_q8, layer.d_k_bias, nullptr, model->d_act_k, st);
            sum_bytes[3] += (double)layer.k_weight.bytes + (double)(layer.k_weight.K + layer.k_weight.M) * sizeof(half);
            op_cat[op_idx] = 3;
            CUDA_CHECK(cudaEventRecord(evs[++op_idx], st));

            dispatch_gemv(layer.v_weight, model->d_act_norm, qkv_q8, layer.d_v_bias, nullptr, model->d_act_v, st);
            sum_bytes[4] += (double)layer.v_weight.bytes + (double)(layer.v_weight.K + layer.v_weight.M) * sizeof(half);
            op_cat[op_idx] = 4;
            CUDA_CHECK(cudaEventRecord(evs[++op_idx], st));

            // rope + kv write
            launch_rope_paged(model->d_act_q, model->d_act_k, model->d_act_v, model->d_k_pages, model->d_v_pages, l, pos, num_q_heads, num_kv_heads, head_dim, rope_base, rope_type, model->d_rope_freqs, kv_type_k, kv_type_v, st);
            sum_bytes[5] += (double)(2 * num_q_heads * head_dim) * sizeof(half) + (double)num_kv_heads * (kv_vec_bytes_host(kv_type_k, head_dim) + kv_vec_bytes_host(kv_type_v, head_dim) + 2 * head_dim * sizeof(half));
            op_cat[op_idx] = 5;
            CUDA_CHECK(cudaEventRecord(evs[++op_idx], st));

            // attention
            launch_decode_attention_paged(model->d_act_q, model->d_k_pages, model->d_v_pages, model->d_act_attn_out, l, pos + 1, num_q_heads, num_kv_heads, head_dim, kv_type_k, kv_type_v, st);
            sum_bytes[6] += (double)(pos + 1) * num_kv_heads * (kv_vec_bytes_host(kv_type_k, head_dim) + kv_vec_bytes_host(kv_type_v, head_dim)) + (double)(2 * num_q_heads * head_dim) * sizeof(half);
            op_cat[op_idx] = 6;
            CUDA_CHECK(cudaEventRecord(evs[++op_idx], st));

            // o_proj
            const void* o_q8 = nullptr;
            if (is_q8_1_quant_supported(layer.o_weight.type)) {
                launch_quantize_q8_1(model->d_act_attn_out, model->d_act_q8_1, layer.o_weight.K, st);
                o_q8 = model->d_act_q8_1;
            }
            dispatch_gemv(layer.o_weight, model->d_act_attn_out, o_q8, nullptr, model->d_act_x, model->d_act_x, st);
            sum_bytes[7] += (double)layer.o_weight.bytes + (double)(layer.o_weight.K + 2 * layer.o_weight.M) * sizeof(half);
            op_cat[op_idx] = 7;
            CUDA_CHECK(cudaEventRecord(evs[++op_idx], st));

            // pre-ffn rmsnorm (+ Q8_1 fused)
            const bool p_ffn_uses_q8 = is_q8_1_quant_supported(layer.gate_weight.type) ||
                                       is_q8_1_quant_supported(layer.up_weight.type);
            const bool p_ffn_fp16 = (layer.gate_weight.type == 1 || layer.up_weight.type == 1);
            const void* ffn_q8 = nullptr;
            if (p_ffn_uses_q8 && (hidden % QK8_1 == 0)) {
                launch_rmsnorm_q8_1(model->d_act_x, layer.d_ffn_norm, p_ffn_fp16 ? model->d_act_norm : nullptr, model->d_act_q8_1, hidden, eps, st);
                ffn_q8 = model->d_act_q8_1;
            } else {
                launch_rmsnorm_fp16(model->d_act_x, layer.d_ffn_norm, model->d_act_norm, 1, hidden, eps, st);
            }
            sum_bytes[1] += 3.0 * (double)hidden * sizeof(half);
            op_cat[op_idx] = 1;
            CUDA_CHECK(cudaEventRecord(evs[++op_idx], st));

            dispatch_gemv(layer.gate_weight, model->d_act_norm, ffn_q8, nullptr, nullptr, model->d_act_gate, st);
            sum_bytes[8] += (double)layer.gate_weight.bytes + (double)(layer.gate_weight.K + layer.gate_weight.M) * sizeof(half);
            op_cat[op_idx] = 8;
            CUDA_CHECK(cudaEventRecord(evs[++op_idx], st));

            dispatch_gemv(layer.up_weight, model->d_act_norm, ffn_q8, nullptr, nullptr, model->d_act_up, st);
            sum_bytes[9] += (double)layer.up_weight.bytes + (double)(layer.up_weight.K + layer.up_weight.M) * sizeof(half);
            op_cat[op_idx] = 9;
            CUDA_CHECK(cudaEventRecord(evs[++op_idx], st));

            // swiglu
            launch_swiglu(model->d_act_gate, model->d_act_up, model->d_act_gate, inter, st);
            sum_bytes[10] += 3.0 * (double)inter * sizeof(half);
            op_cat[op_idx] = 10;
            CUDA_CHECK(cudaEventRecord(evs[++op_idx], st));

            // down
            const void* down_q8 = nullptr;
            if (is_q8_1_quant_supported(layer.down_weight.type)) {
                launch_quantize_q8_1(model->d_act_gate, model->d_act_q8_1, inter, st);
                down_q8 = model->d_act_q8_1;
            }
            dispatch_gemv(layer.down_weight, model->d_act_gate, down_q8, nullptr, model->d_act_x, model->d_act_x, st);
            sum_bytes[11] += (double)layer.down_weight.bytes + (double)(layer.down_weight.K + 2 * layer.down_weight.M) * sizeof(half);
            op_cat[op_idx] = 11;
            CUDA_CHECK(cudaEventRecord(evs[++op_idx], st));

            if (step == 0) {
                out_profile->calls_per_token[1] += 2;
                out_profile->calls_per_token[2] += 1; out_profile->quant_mask[2] |= (1u << (uint32_t)layer.q_weight.type);
                out_profile->calls_per_token[3] += 1; out_profile->quant_mask[3] |= (1u << (uint32_t)layer.k_weight.type);
                out_profile->calls_per_token[4] += 1; out_profile->quant_mask[4] |= (1u << (uint32_t)layer.v_weight.type);
                out_profile->calls_per_token[5] += 1;
                out_profile->calls_per_token[6] += 1;
                out_profile->calls_per_token[7] += 1; out_profile->quant_mask[7] |= (1u << (uint32_t)layer.o_weight.type);
                out_profile->calls_per_token[8] += 1; out_profile->quant_mask[8] |= (1u << (uint32_t)layer.gate_weight.type);
                out_profile->calls_per_token[9] += 1; out_profile->quant_mask[9] |= (1u << (uint32_t)layer.up_weight.type);
                out_profile->calls_per_token[10] += 1;
                out_profile->calls_per_token[11] += 1; out_profile->quant_mask[11] |= (1u << (uint32_t)layer.down_weight.type);
            }
        }

        // final norm + lm_head + argmax
        if (is_q8_1_quant_supported(model->output_weight.type) && (hidden % QK8_1 == 0)) {
            launch_rmsnorm_q8_1(model->d_act_x, model->d_output_norm, nullptr, model->d_act_q8_1, hidden, eps, st);
            sum_bytes[1] += 3.0 * (double)hidden * sizeof(half);
            op_cat[op_idx] = 1;
            CUDA_CHECK(cudaEventRecord(evs[++op_idx], st));
            int32_t lm_wtype = (model->output_weight.type == 14 && model->output_weight.repacked) ? 114 : model->output_weight.type;
            cur_tok = launch_lm_head_argmax_q8_1(model->output_weight.d_ptr, lm_wtype, model->d_act_q8_1, model->output_weight.M, model->output_weight.K, model->d_partial_vals, model->d_partial_ids, model->d_sample_out, st);
        } else {
            launch_rmsnorm_fp16(model->d_act_x, model->d_output_norm, model->d_act_norm, 1, hidden, eps, st);
            sum_bytes[1] += 3.0 * (double)hidden * sizeof(half);
            op_cat[op_idx] = 1;
            CUDA_CHECK(cudaEventRecord(evs[++op_idx], st));
            cur_tok = launch_lm_head_argmax(model->output_weight.d_ptr, model->output_weight.type, model->d_act_norm, model->output_weight.M, model->output_weight.K, model->d_partial_vals, model->d_partial_ids, model->d_sample_out, st);
        }
        sum_bytes[12] += (double)model->output_weight.bytes + (double)model->output_weight.K * sizeof(half);
        op_cat[op_idx] = 12;
        CUDA_CHECK(cudaEventRecord(evs[++op_idx], st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        auto t1 = std::chrono::steady_clock::now();

        if (step == 0) {
            out_profile->calls_per_token[1] += 1;
            out_profile->calls_per_token[12] += 1;
            out_profile->quant_mask[12] |= (1u << (uint32_t)model->output_weight.type);
        }

        for (int i = 0; i < n_ops_per_step; ++i) {
            float dt = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&dt, evs[i], evs[i + 1]));
            sum_ms[op_cat[i]] += (double)dt;
        }
        float step_gpu_dt = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&step_gpu_dt, evs[0], evs[n_ops_per_step]));
        total_gpu_ms += (double)step_gpu_dt;
        total_wall_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    for (int c = 0; c < GIGGLE_PROF_CAT_COUNT; ++c) {
        out_profile->avg_ms[c] = sum_ms[c] / (double)profile_tokens;
        out_profile->bytes_per_token[c] = (uint64_t)(sum_bytes[c] / (double)profile_tokens);
    }
    out_profile->total_gpu_ms_per_tok = total_gpu_ms / (double)profile_tokens;
    out_profile->wall_ms_per_tok = total_wall_ms / (double)profile_tokens;
    out_profile->profiled_tokens = profile_tokens;

    for (auto& e : evs) {
        cudaEventDestroy(e);
    }
    return true;
}

} // extern "C"
