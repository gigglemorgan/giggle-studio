// Probe & benchmark harness against source-built llama.cpp for M1b/parity/VRAM auditing.
// Uses llama.cpp's non-deprecated extended batch API (llama_batch_ext + llama_process).

#include "ggml-backend.h"
#include "llama.h"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

namespace {

static void null_log_callback(ggml_log_level level, const char * text, void * user_data) {
    (void) level;
    (void) text;
    (void) user_data;
}

static void err_log_callback(ggml_log_level level, const char * text, void * user_data) {
    (void) user_data;
    if (level >= GGML_LOG_LEVEL_ERROR) {
        fprintf(stderr, "%s", text);
    }
}

static ggml_type parse_kv_type(const std::string & val) {
    if (val == "q8_0" || val == "Q8_0") {
        return GGML_TYPE_Q8_0;
    }
    if (val == "q4_0" || val == "Q4_0") {
        return GGML_TYPE_Q4_0;
    }
    return GGML_TYPE_F16;
}

static llama_flash_attn_type parse_flash_attn(const std::string & val) {
    if (val == "on" || val == "1" || val == "true") {
        return LLAMA_FLASH_ATTN_TYPE_ENABLED;
    }
    if (val == "off" || val == "0" || val == "false") {
        return LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }
    return LLAMA_FLASH_ATTN_TYPE_AUTO;
}

static bool eval_tokens(
    llama_context * ctx,
    llama_batch_ext * batch,
    const std::vector<llama_token> & tokens,
    size_t offset,
    size_t count,
    llama_pos pos_start,
    bool output_all,
    bool output_last
) {
    llama_batch_ext_clear(batch);
    for (size_t i = 0; i < count; ++i) {
        int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[offset + i]);
        if (idx < 0) {
            fprintf(stderr, "llama_batch_ext_add_token failed (%d) at i=%zu\n", idx, i);
            return false;
        }
        llama_pos pos = pos_start + static_cast<llama_pos>(i);
        if (!llama_batch_ext_set_pos(batch, idx, &pos)) {
            fprintf(stderr, "llama_batch_ext_set_pos failed at idx=%d\n", idx);
            return false;
        }
        if (output_all || (output_last && i + 1 == count)) {
            if (!llama_batch_ext_set_output_logits(batch, idx, true)) {
                fprintf(stderr, "llama_batch_ext_set_output_logits failed at idx=%d\n", idx);
                return false;
            }
        }
    }
    int32_t rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
    if (rc != 0) {
        fprintf(stderr, "llama_process failed with rc=%d\n", rc);
        return false;
    }
    return true;
}

static bool eval_single_token(
    llama_context * ctx,
    llama_batch_ext * batch,
    llama_token tok,
    llama_pos pos,
    bool output_logits
) {
    llama_batch_ext_clear(batch);
    int32_t idx = llama_batch_ext_add_token(batch, 0, tok);
    if (idx < 0) {
        fprintf(stderr, "llama_batch_ext_add_token failed (%d)\n", idx);
        return false;
    }
    if (!llama_batch_ext_set_pos(batch, idx, &pos)) {
        fprintf(stderr, "llama_batch_ext_set_pos failed at idx=%d\n", idx);
        return false;
    }
    if (output_logits && !llama_batch_ext_set_output_logits(batch, idx, true)) {
        fprintf(stderr, "llama_batch_ext_set_output_logits failed at idx=%d\n", idx);
        return false;
    }
    int32_t rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
    if (rc != 0) {
        fprintf(stderr, "llama_process failed with rc=%d\n", rc);
        return false;
    }
    return true;
}

static bool eval_prompt_chunked(
    llama_context * ctx,
    llama_batch_ext * batch,
    const std::vector<llama_token> & prompt,
    uint32_t max_batch,
    llama_pos pos_start,
    bool output_last
) {
    size_t total = prompt.size();
    size_t offset = 0;
    while (offset < total) {
        size_t chunk = total - offset;
        if (chunk > max_batch) {
            chunk = max_batch;
        }
        bool is_final_chunk = (offset + chunk == total);
        if (!eval_tokens(
                ctx,
                batch,
                prompt,
                offset,
                chunk,
                pos_start + static_cast<llama_pos>(offset),
                false,
                output_last && is_final_chunk)) {
            return false;
        }
        offset += chunk;
    }
    return true;
}

static std::vector<int32_t> read_i32_bin(const std::string & path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        fprintf(stderr, "Failed to open binary token file: %s\n", path.c_str());
        std::exit(2);
    }
    std::streamsize sz = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    if (sz < 0 || (sz % static_cast<std::streamsize>(sizeof(int32_t))) != 0) {
        fprintf(stderr, "Invalid int32 binary size: %lld\n", static_cast<long long>(sz));
        std::exit(2);
    }
    std::vector<int32_t> data(static_cast<size_t>(sz) / sizeof(int32_t));
    if (!ifs.read(reinterpret_cast<char *>(data.data()), sz)) {
        fprintf(stderr, "Failed to read binary token file: %s\n", path.c_str());
        std::exit(2);
    }
    return data;
}

static void init_backends(const std::string & backend_dir, bool verbose) {
    llama_log_set(verbose ? err_log_callback : null_log_callback, nullptr);
    if (!backend_dir.empty()) {
        ggml_backend_load_all_from_path(backend_dir.c_str());
    } else {
        ggml_backend_load_all();
    }
    llama_backend_init();
}

struct CommonArgs {
    std::string subcmd;
    std::string model;
    std::string backend_dir;
    std::string tokens_bin;
    std::string short_tokens_bin;
    std::string out_dir;
    std::string flash_attn = "auto";
    std::string type_k = "f16";
    std::string type_v = "f16";
    uint32_t n_ctx = 4096;
    uint32_t n_batch = 2048;
    uint32_t n_ubatch = 512;
    int32_t n_gpu_layers = 99;
    int32_t n_threads = 6;
    int32_t prompt_len = 32;
    int32_t gen_len = 256;
    int32_t pp_len = 512;
    int32_t runs = 10;
    int32_t warmup = 3;
    int32_t chunk_size = 64;
    int32_t gen_tokens = 1000;
    bool verbose = false;
    bool curve = false;
};

static CommonArgs parse_args(int argc, char ** argv) {
    CommonArgs a;
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <vram|bench|logits> --model <path> [options]\n", argv[0]);
        std::exit(2);
    }
    a.subcmd = argv[1];
    unsigned hw = std::thread::hardware_concurrency();
    if (hw >= 2) {
        a.n_threads = static_cast<int32_t>(hw / 2);
    }

    for (int i = 2; i < argc; ++i) {
        std::string flag = argv[i];
        auto need_val = [&]() -> const char * {
            if (i + 1 >= argc) {
                fprintf(stderr, "Missing value for %s\n", flag.c_str());
                std::exit(2);
            }
            return argv[++i];
        };

        if (flag == "--model") {
            a.model = need_val();
        } else if (flag == "--backend-dir") {
            a.backend_dir = need_val();
        } else if (flag == "--tokens-bin") {
            a.tokens_bin = need_val();
        } else if (flag == "--short-tokens-bin") {
            a.short_tokens_bin = need_val();
        } else if (flag == "--out-dir") {
            a.out_dir = need_val();
        } else if (flag == "--flash-attn") {
            a.flash_attn = need_val();
        } else if (flag == "--type-k") {
            a.type_k = need_val();
        } else if (flag == "--type-v") {
            a.type_v = need_val();
        } else if (flag == "--curve") {
            a.curve = true;
        } else if (flag == "--n-ctx") {
            a.n_ctx = static_cast<uint32_t>(std::stoul(need_val()));
        } else if (flag == "--n-batch") {
            a.n_batch = static_cast<uint32_t>(std::stoul(need_val()));
        } else if (flag == "--n-ubatch") {
            a.n_ubatch = static_cast<uint32_t>(std::stoul(need_val()));
        } else if (flag == "--n-gpu-layers") {
            a.n_gpu_layers = std::stoi(need_val());
        } else if (flag == "--n-threads") {
            a.n_threads = std::stoi(need_val());
        } else if (flag == "--prompt-len") {
            a.prompt_len = std::stoi(need_val());
        } else if (flag == "--gen-len") {
            a.gen_len = std::stoi(need_val());
        } else if (flag == "--pp-len") {
            a.pp_len = std::stoi(need_val());
        } else if (flag == "--runs") {
            a.runs = std::stoi(need_val());
        } else if (flag == "--warmup") {
            a.warmup = std::stoi(need_val());
        } else if (flag == "--chunk-size") {
            a.chunk_size = std::stoi(need_val());
        } else if (flag == "--gen-tokens") {
            a.gen_tokens = std::stoi(need_val());
        } else if (flag == "--verbose") {
            a.verbose = true;
        } else {
            fprintf(stderr, "Unknown flag: %s\n", flag.c_str());
            std::exit(2);
        }
    }

    if (a.model.empty()) {
        fprintf(stderr, "--model is required\n");
        std::exit(2);
    }
    return a;
}

static int run_vram(const CommonArgs & a) {
    if (cudaFree(nullptr) != cudaSuccess) {
        fprintf(stderr, "cudaFree(0) failed\n");
        return 1;
    }
    size_t base_free = 0, total = 0;
    size_t after_load_free = 0, after_run_free = 0, after_unload_free = 0;
    cudaMemGetInfo(&base_free, &total);

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = a.n_gpu_layers;
    llama_model * model = llama_model_load_from_file(a.model.c_str(), mparams);
    if (!model) {
        fprintf(stderr, "Failed to load model: %s\n", a.model.c_str());
        return 1;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = a.n_ctx;
    cparams.n_batch = a.n_batch;
    cparams.n_ubatch = a.n_ubatch;
    cparams.n_threads = a.n_threads;
    cparams.n_threads_batch = a.n_threads;
    cparams.flash_attn_type = parse_flash_attn(a.flash_attn);
    cparams.type_k = parse_kv_type(a.type_k);
    cparams.type_v = parse_kv_type(a.type_v);
    cparams.no_perf = true;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        fprintf(stderr, "Failed to init context\n");
        llama_model_free(model);
        return 1;
    }

    cudaDeviceSynchronize();
    cudaMemGetInfo(&after_load_free, &total);

    if (a.curve) {
        auto emit_ckpt = [&](int32_t tokens, size_t cur_free) {
            long long delta = static_cast<long long>(base_free) - static_cast<long long>(cur_free);
            printf(
                "{\"event\": \"ckpt\", \"tokens\": %d, \"total_bytes\": %zu, "
                "\"baseline_free_bytes\": %zu, \"free_bytes\": %zu, \"cuda_delta_bytes\": %lld}\n",
                tokens, total, base_free, cur_free, delta
            );
            fflush(stdout);
            char buf[64];
            if (!fgets(buf, sizeof(buf), stdin)) {
                // ignore EOF
            }
        };
        emit_ckpt(0, after_load_free);

        llama_batch_ext * batch = llama_batch_ext_init(ctx);
        llama_sampler * smpl = llama_sampler_init_greedy();
        std::vector<llama_token> seed = { 100 };
        if (!eval_tokens(ctx, batch, seed, 0, 1, 0, false, true)) {
            return 1;
        }
        llama_token curr = llama_sampler_sample(smpl, ctx, -1);
        int32_t target_max = static_cast<int32_t>(a.n_ctx);
        for (int32_t pos = 1; pos < target_max; ++pos) {
            if (!eval_single_token(ctx, batch, curr, pos, true)) {
                return 1;
            }
            curr = llama_sampler_sample(smpl, ctx, -1);
            int32_t total_tok = pos + 1;
            if (total_tok == 256 || total_tok == 1024 || total_tok == target_max) {
                llama_synchronize(ctx);
                cudaDeviceSynchronize();
                size_t cur_free = 0;
                cudaMemGetInfo(&cur_free, &total);
                emit_ckpt(total_tok, cur_free);
            }
        }
        llama_synchronize(ctx);
        cudaDeviceSynchronize();
        cudaMemGetInfo(&after_run_free, &total);
        llama_batch_ext_free(batch);
        llama_free(ctx);
        llama_sampler_free(smpl);
        llama_model_free(model);
        cudaDeviceSynchronize();
        cudaMemGetInfo(&after_unload_free, &total);
        const long long load_delta = static_cast<long long>(base_free) - static_cast<long long>(after_load_free);
        const long long peak_delta = static_cast<long long>(base_free) - static_cast<long long>(after_run_free);
        const long long unload_res = static_cast<long long>(base_free) - static_cast<long long>(after_unload_free);
        printf(
            "{\"event\": \"done\", \"total_bytes\": %zu, \"baseline_free_bytes\": %zu, "
            "\"after_load_free_bytes\": %zu, \"after_run_free_bytes\": %zu, "
            "\"after_unload_free_bytes\": %zu, \"load_delta_bytes\": %lld, "
            "\"peak_delta_bytes\": %lld, \"unload_residual_bytes\": %lld}\n",
            total, base_free, after_load_free, after_run_free, after_unload_free,
            load_delta, peak_delta, unload_res
        );
        fflush(stdout);
        return 0;
    }

    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    llama_sampler * smpl = llama_sampler_init_greedy();

    std::vector<llama_token> prompt(static_cast<size_t>(a.prompt_len));
    for (int32_t i = 0; i < a.prompt_len; ++i) {
        prompt[static_cast<size_t>(i)] = 100 + (i * 7) % 1000;
    }

    if (!eval_prompt_chunked(ctx, batch, prompt, a.n_batch, 0, true)) {
        return 1;
    }
    llama_token curr = llama_sampler_sample(smpl, ctx, -1);
    llama_pos pos = a.prompt_len;

    for (int32_t s = 0; s < a.gen_len; ++s) {
        std::vector<llama_token> one = { curr };
        if (!eval_tokens(ctx, batch, one, 0, 1, pos++, false, true)) {
            return 1;
        }
        curr = llama_sampler_sample(smpl, ctx, -1);
    }

    llama_synchronize(ctx);
    cudaDeviceSynchronize();
    cudaMemGetInfo(&after_run_free, &total);

    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_sampler_free(smpl);
    llama_model_free(model);

    cudaDeviceSynchronize();
    cudaMemGetInfo(&after_unload_free, &total);

    const long long load_delta = static_cast<long long>(base_free) - static_cast<long long>(after_load_free);
    const long long peak_delta = static_cast<long long>(base_free) - static_cast<long long>(after_run_free);
    const long long unload_res = static_cast<long long>(base_free) - static_cast<long long>(after_unload_free);

    printf(
        "{\"total_bytes\": %zu, \"baseline_free_bytes\": %zu, "
        "\"after_load_free_bytes\": %zu, \"after_run_free_bytes\": %zu, "
        "\"after_unload_free_bytes\": %zu, \"load_delta_bytes\": %lld, "
        "\"peak_delta_bytes\": %lld, \"unload_residual_bytes\": %lld}\n",
        total,
        base_free,
        after_load_free,
        after_run_free,
        after_unload_free,
        load_delta,
        peak_delta,
        unload_res
    );
    return 0;
}

static int run_bench(const CommonArgs & a) {
    if (cudaFree(nullptr) != cudaSuccess) {
        fprintf(stderr, "cudaFree(0) failed\n");
        return 1;
    }

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = a.n_gpu_layers;
    llama_model * model = llama_model_load_from_file(a.model.c_str(), mparams);
    if (!model) {
        fprintf(stderr, "Failed to load model: %s\n", a.model.c_str());
        return 1;
    }

    llama_sampler_chain_params sparams = llama_sampler_chain_default_params();
    sparams.no_perf = true;
    llama_sampler * smpl = llama_sampler_chain_init(sparams);
    llama_sampler_chain_add(smpl, llama_sampler_init_greedy());
    llama_sampler_seq_config sampler_cfg = { 0, smpl };

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = a.n_ctx;
    cparams.n_batch = a.n_batch;
    cparams.n_ubatch = a.n_ubatch;
    cparams.n_threads = a.n_threads;
    cparams.n_threads_batch = a.n_threads;
    cparams.flash_attn_type = parse_flash_attn(a.flash_attn);
    cparams.type_k = parse_kv_type(a.type_k);
    cparams.type_v = parse_kv_type(a.type_v);
    cparams.no_perf = true;
    cparams.samplers = &sampler_cfg;
    cparams.n_samplers = 1;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        fprintf(stderr, "Failed to init context\n");
        llama_sampler_free(smpl);
        llama_model_free(model);
        return 1;
    }

    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    llama_memory_t mem = llama_get_memory(ctx);

    std::vector<llama_token> prompt(static_cast<size_t>(a.prompt_len));
    for (int32_t i = 0; i < a.prompt_len; ++i) {
        prompt[static_cast<size_t>(i)] = 100 + i * 7;
    }

    // Warm-up (fills caches & locks GPU boost clock before any timed section)
    for (int32_t w = 0; w < a.warmup; ++w) {
        llama_memory_clear(mem, true);
        if (!eval_prompt_chunked(ctx, batch, prompt, a.n_batch, 0, true)) {
            return 1;
        }
        llama_token tok = llama_sampler_sample(smpl, ctx, -1);
        for (int32_t s = 0; s < a.gen_len; ++s) {
            if (!eval_single_token(ctx, batch, tok, a.prompt_len + s, true)) {
                return 1;
            }
            tok = llama_sampler_sample(smpl, ctx, -1);
        }
        llama_synchronize(ctx);
        cudaDeviceSynchronize();
    }

    // 1. Pure decode tg{gen_len} & TTFT + e2e_decode_{gen_len} in separate uninterrupted passes
    std::vector<double> tg_tps;
    std::vector<double> e2e_tps;
    std::vector<double> ttft_ms;
    std::vector<double> pp_tps;

    using clock = std::chrono::steady_clock;

    for (int32_t r = 0; r < a.runs; ++r) {
        llama_memory_clear(mem, true);
        cudaDeviceSynchronize();

        auto t_prefill_start = clock::now();
        if (!eval_prompt_chunked(ctx, batch, prompt, a.n_batch, 0, true)) {
            return 1;
        }
        llama_token curr = llama_sampler_sample(smpl, ctx, -1);
        llama_synchronize(ctx);
        cudaDeviceSynchronize();
        auto t_prefill_done = clock::now();

        auto t_tg_start = clock::now();
        for (int32_t s = 0; s < a.gen_len; ++s) {
            if (!eval_single_token(ctx, batch, curr, a.prompt_len + s, true)) {
                return 1;
            }
            curr = llama_sampler_sample(smpl, ctx, -1);
        }
        llama_synchronize(ctx);
        cudaDeviceSynchronize();
        auto t_tg_done = clock::now();

        double ttft_s = std::chrono::duration<double>(t_prefill_done - t_prefill_start).count();
        double tg_s = std::chrono::duration<double>(t_tg_done - t_tg_start).count();
        ttft_ms.push_back(ttft_s * 1000.0);
        tg_tps.push_back(static_cast<double>(a.gen_len) / tg_s);

        // Separate uninterrupted e2e pass: 32 prompt prefill + (gen_len - 1) decode steps
        llama_memory_clear(mem, true);
        cudaDeviceSynchronize();
        auto t_e2e_start = clock::now();
        if (!eval_prompt_chunked(ctx, batch, prompt, a.n_batch, 0, true)) {
            return 1;
        }
        curr = llama_sampler_sample(smpl, ctx, -1);
        for (int32_t s = 0; s < a.gen_len - 1; ++s) {
            if (!eval_single_token(ctx, batch, curr, a.prompt_len + s, true)) {
                return 1;
            }
            curr = llama_sampler_sample(smpl, ctx, -1);
        }
        llama_synchronize(ctx);
        cudaDeviceSynchronize();
        auto t_e2e_done = clock::now();
        double e2e_s = std::chrono::duration<double>(t_e2e_done - t_e2e_start).count();
        e2e_tps.push_back(static_cast<double>(a.gen_len) / e2e_s);
    }

    if (a.pp_len > 0) {
        std::vector<llama_token> pp_prompt(static_cast<size_t>(a.pp_len));
        for (int32_t i = 0; i < a.pp_len; ++i) {
            pp_prompt[static_cast<size_t>(i)] = 100 + (i % 1000);
        }

        // Warm-up prompt prefill (stabilize SM clocks & cuBLAS workspace)
        for (int32_t w = 0; w < 3; ++w) {
            llama_memory_clear(mem, true);
            if (!eval_prompt_chunked(ctx, batch, pp_prompt, a.n_batch, 0, true)) {
                return 1;
            }
            llama_synchronize(ctx);
            cudaDeviceSynchronize();
        }

        for (int32_t r = 0; r < a.runs; ++r) {
            llama_memory_clear(mem, true);
            cudaDeviceSynchronize();
            auto t0 = clock::now();
            if (!eval_prompt_chunked(ctx, batch, pp_prompt, a.n_batch, 0, true)) {
                return 1;
            }
            llama_synchronize(ctx);
            cudaDeviceSynchronize();
            auto t1 = clock::now();
            double dur_s = std::chrono::duration<double>(t1 - t0).count();
            pp_tps.push_back(static_cast<double>(a.pp_len) / dur_s);
        }
    }

    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_sampler_free(smpl);
    llama_model_free(model);

    auto print_vec = [](const std::vector<double> & v) {
        printf("[");
        for (size_t i = 0; i < v.size(); ++i) {
            if (i > 0) {
                printf(", ");
            }
            printf("%.4f", v[i]);
        }
        printf("]");
    };

    printf("{\"n_ctx\": %u, \"n_batch\": %u, \"n_ubatch\": %u, \"flash_attn\": \"%s\", "
           "\"prompt_len\": %d, \"gen_len\": %d, \"pp_len\": %d, \"runs\": %d, "
           "\"tg_tps\": ",
           a.n_ctx, a.n_batch, a.n_ubatch, a.flash_attn.c_str(),
           a.prompt_len, a.gen_len, a.pp_len, a.runs);
    print_vec(tg_tps);
    printf(", \"e2e_tps\": ");
    print_vec(e2e_tps);
    printf(", \"ttft_ms\": ");
    print_vec(ttft_ms);
    printf(", \"pp_tps\": ");
    print_vec(pp_tps);
    printf("}\n");

    return 0;
}

static int run_logits(const CommonArgs & a) {
    if (a.tokens_bin.empty() || a.out_dir.empty()) {
        fprintf(stderr, "--tokens-bin and --out-dir are required for logits subcommand\n");
        return 2;
    }
    fs::create_directories(a.out_dir);

    std::vector<int32_t> tokens_i32 = read_i32_bin(a.tokens_bin);
    std::vector<llama_token> tokens(tokens_i32.begin(), tokens_i32.end());

    std::vector<llama_token> short_tokens;
    if (!a.short_tokens_bin.empty()) {
        std::vector<int32_t> s_i32 = read_i32_bin(a.short_tokens_bin);
        short_tokens.assign(s_i32.begin(), s_i32.end());
    }

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = a.n_gpu_layers;
    llama_model * model = llama_model_load_from_file(a.model.c_str(), mparams);
    if (!model) {
        fprintf(stderr, "Failed to load model: %s\n", a.model.c_str());
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = a.n_ctx;
    cparams.n_batch = static_cast<uint32_t>(a.chunk_size);
    cparams.n_ubatch = static_cast<uint32_t>(a.chunk_size);
    cparams.n_outputs_max = static_cast<uint32_t>(a.chunk_size);
    cparams.n_threads = a.n_threads;
    cparams.n_threads_batch = a.n_threads;
    cparams.flash_attn_type = parse_flash_attn(a.flash_attn);
    cparams.type_k = parse_kv_type(a.type_k);
    cparams.type_v = parse_kv_type(a.type_v);
    cparams.no_perf = true;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        fprintf(stderr, "Failed to init context\n");
        llama_model_free(model);
        return 1;
    }

    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    llama_memory_t mem = llama_get_memory(ctx);

    const size_t n_tokens = tokens.size();
    const size_t chunk_sz = static_cast<size_t>(a.chunk_size);
    int chunk_idx = 0;
    for (size_t start = 0; start < n_tokens; start += chunk_sz, ++chunk_idx) {
        size_t count = std::min(chunk_sz, n_tokens - start);
        if (!eval_tokens(ctx, batch, tokens, start, count, static_cast<llama_pos>(start), true, true)) {
            return 1;
        }
        llama_synchronize(ctx);

        char fname[64];
        snprintf(fname, sizeof(fname), "ref_%04d.bin", chunk_idx);
        fs::path out_file = fs::path(a.out_dir) / fname;
        std::ofstream ofs(out_file, std::ios::binary);
        if (!ofs) {
            fprintf(stderr, "Failed to open output chunk file: %s\n", out_file.c_str());
            return 1;
        }
        for (size_t i = 0; i < count; ++i) {
            const float * row = llama_get_logits_ith(ctx, static_cast<int32_t>(i));
            if (!row) {
                fprintf(stderr, "llama_get_logits_ith returned NULL for i=%zu\n", i);
                return 1;
            }
            ofs.write(reinterpret_cast<const char *>(row), static_cast<std::streamsize>(n_vocab) * sizeof(float));
        }
    }

    std::vector<int32_t> gen_ids;
    if (!short_tokens.empty() && a.gen_tokens > 0) {
        llama_memory_clear(mem, true);
        llama_sampler * smpl = llama_sampler_init_greedy();

        if (!eval_prompt_chunked(
                ctx,
                batch,
                short_tokens,
                static_cast<uint32_t>(a.chunk_size),
                0,
                true)) {
            llama_sampler_free(smpl);
            return 1;
        }

        llama_token curr = llama_sampler_sample(smpl, ctx, -1);
        gen_ids.push_back(curr);
        llama_pos pos = static_cast<llama_pos>(short_tokens.size());

        for (int32_t s = 1; s < a.gen_tokens; ++s) {
            std::vector<llama_token> one = { curr };
            if (!eval_tokens(ctx, batch, one, 0, 1, pos++, false, true)) {
                llama_sampler_free(smpl);
                return 1;
            }
            curr = llama_sampler_sample(smpl, ctx, -1);
            gen_ids.push_back(curr);
        }
        llama_sampler_free(smpl);
    }

    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);

    // Emit JSON summary to stdout & write gen_ids to ref_gen.json
    std::ostringstream oss;
    oss << "{\"vocab_size\": " << n_vocab
        << ", \"n_tokens\": " << n_tokens
        << ", \"chunk_size\": " << a.chunk_size
        << ", \"num_chunks\": " << chunk_idx
        << ", \"gen_tokens\": [";
    for (size_t i = 0; i < gen_ids.size(); ++i) {
        if (i > 0) {
            oss << ", ";
        }
        oss << gen_ids[i];
    }
    oss << "]}\n";
    std::string meta_json = oss.str();

    std::ofstream mfs(fs::path(a.out_dir) / "ref_meta.json");
    mfs << meta_json;
    printf("%s", meta_json.c_str());
    return 0;
}

} // namespace

int main(int argc, char ** argv) {
    CommonArgs args = parse_args(argc, argv);
    init_backends(args.backend_dir, args.verbose);

    int rc = 0;
    if (args.subcmd == "vram") {
        rc = run_vram(args);
    } else if (args.subcmd == "bench") {
        rc = run_bench(args);
    } else if (args.subcmd == "logits") {
        rc = run_logits(args);
    } else {
        fprintf(stderr, "Unknown subcommand: %s\n", args.subcmd.c_str());
        rc = 2;
    }
    llama_backend_free();
    return rc;
}
