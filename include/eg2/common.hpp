#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

#define EG2_CUDA_CHECK(expr)                                                               \
    do {                                                                                   \
        cudaError_t _eg2_err = (expr);                                                     \
        if (_eg2_err != cudaSuccess) {                                                     \
            char _eg2_buf[512];                                                            \
            std::snprintf(_eg2_buf, sizeof(_eg2_buf), "CUDA error %s (%d) at %s:%d: %s",   \
                          cudaGetErrorName(_eg2_err), static_cast<int>(_eg2_err),          \
                          __FILE__, __LINE__, cudaGetErrorString(_eg2_err));               \
            throw std::runtime_error(_eg2_buf);                                            \
        }                                                                                  \
    } while (0)

namespace eg2 {

using bf16 = __nv_bfloat16;

constexpr size_t kGpuAlignBytes = 256;

inline constexpr size_t align_up(size_t n, size_t align = kGpuAlignBytes) noexcept {
    return (n + align - 1) & ~(align - 1);
}

// Architectural dimensions for EmbeddingGemma 2 (Text + Vision + Audio)
struct ModelConfig {
    // Unified Text Backbone (gemma-embedding2, ~270M)
    int32_t vocab_size          = 262144;
    int32_t hidden_size         = 512;
    int32_t output_dim          = 768;
    int32_t num_layers          = 24;
    int32_t intermediate_dim    = 2048;
    int32_t ple_dim             = 256;     // Per-Layer Embedding projection width
    int32_t swa_num_heads       = 4;
    int32_t swa_num_kv_heads    = 2;
    int32_t swa_head_dim        = 256;
    int32_t global_num_heads    = 4;
    int32_t global_num_kv_heads = 1;
    int32_t global_head_dim     = 512;
    int32_t swa_window          = 512;     // Symmetric SWA: |i - j| <= swa_window / 2
    int32_t swa_pattern         = 6;       // 5 SWA + 1 Global (layers 5, 11, 17, 23 are Global)
    float   rope_theta_swa      = 10000.0f;
    float   rope_theta_global   = 1000000.0f;
    int32_t max_seq_len         = 8192;
    float   rms_norm_eps        = 1e-6f;

    bool is_swa_layer(int32_t layer_idx) const noexcept {
        return ((layer_idx + 1) % swa_pattern) != 0;
    }

    // Special boundary token IDs (configurable from model metadata)
    int32_t boi_token_id     = 255999; // <start_of_image>
    int32_t eoi_token_id     = 256000; // <end_of_image>
    int32_t boa_token_id     = 256001; // <start_of_audio>
    int32_t eoa_token_id     = 256002; // <end_of_audio>

    // Vision Tower (gemma4v)
    int32_t vision_hidden_size       = 768;
    int32_t vision_intermediate_dim  = 3072;
    int32_t vision_num_layers        = 12;
    int32_t vision_num_heads         = 12;
    int32_t vision_num_kv_heads      = 12;
    int32_t vision_head_dim          = 64;
    int32_t vision_patch_size        = 16;
    int32_t vision_pool_kernel       = 3;     // n_merge (2D AvgPool stride)
    int32_t vision_pos_table_size    = 1024;  // max pos_x / pos_y table entries
    float   vision_rope_theta        = 100.0f;
    float   vision_rms_norm_eps      = 1e-6f;

    // Audio Tower (gemma4a Conformer)
    int32_t audio_mel_bins          = 128;
    int32_t audio_conv_ch0          = 128;
    int32_t audio_conv_ch1          = 32;
    int32_t audio_hidden_size       = 1024;
    int32_t audio_intermediate_dim  = 4096;
    int32_t audio_out_proj_dim      = 1536;
    int32_t audio_num_layers        = 12;
    int32_t audio_num_heads         = 8;
    int32_t audio_head_dim          = 128;
    int32_t audio_chunk_size        = 12;
    int32_t audio_context_left      = 12; // P = 12 -> S = C + P = 24, R = 13
    int32_t audio_conv_kernel       = 5;
    float   audio_softcap           = 50.0f;
    float   audio_residual_weight   = 0.5f;
    float   audio_rms_norm_eps      = 1e-6f;

    // Helper: vision token count emitted by VisionTower after Patch + 2D AvgPool
    int32_t vision_output_tokens(int32_t height, int32_t width) const noexcept {
        const int32_t py = height / vision_patch_size;
        const int32_t px = width / vision_patch_size;
        const int32_t oy = py / vision_pool_kernel;
        const int32_t ox = px / vision_pool_kernel;
        return ox * oy;
    }

    // Helper: audio token count emitted by AudioTower after 2-stage stride-2 Conv2D
    int32_t audio_output_tokens(int32_t mel_frames) const noexcept {
        // Two stride-2 Conv2D stages (matching gemma4a.cpp subsampling)
        const int32_t t1 = (mel_frames + 1) / 2;
        const int32_t t2 = (t1 + 1) / 2;
        return t2;
    }
};

// Unified Frontend -> Backbone bus descriptor (Zero-Copy Packed Sequence)
struct PackedBatchView {
    bf16*         hidden_states = nullptr; // [total_tokens, hidden_size]
    const int32_t* cu_seqlens   = nullptr; // [batch_size + 1]
    const int32_t* pos_ids      = nullptr; // [total_tokens]
    int32_t       batch_size    = 0;
    int32_t       total_tokens  = 0;
    int32_t       max_seqlen    = 0;
};

} // namespace eg2
