#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) || defined(__CYGWIN__)
#  if defined(EG2_CUDA_BUILD_SHARED)
#    define EG2_API __declspec(dllexport)
#  else
#    define EG2_API __declspec(dllimport)
#  endif
#else
#  define EG2_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct eg2_engine_handle eg2_engine_t;

enum eg2_precision_t {
    EG2_PRECISION_BF16  = 0, // Full BF16
    EG2_PRECISION_FP8   = 1, // Per-Tensor FP8 E4M3
    EG2_PRECISION_MXFP8 = 2, // Blackwell Native Zero-Quant MXFP8 (Backbone+Vision) + FP8 (Audio)
};

enum eg2_chunk_kind_t {
    EG2_CHUNK_TEXT       = 0,
    EG2_CHUNK_IMAGE_RGB  = 1,
    EG2_CHUNK_AUDIO_MEL  = 2,
};

typedef struct eg2_create_options_t {
    int32_t precision;               // eg2_precision_t (default: EG2_PRECISION_MXFP8)
    int32_t enable_cuda_graph;       // 1 = auto CUDA Graph for T <= cuda_graph_max_tokens
    int32_t cuda_graph_max_tokens;   // default 512
    int32_t max_tokens_per_batch;    // default 8192
    int32_t max_requests_per_batch;  // default 128
    int32_t arena_mb;                // default 512
    int32_t ping_pong_slot_mb;       // default 32
} eg2_create_options_t;

typedef struct eg2_model_info_t {
    int32_t  hidden_size;
    int32_t  output_dim;
    int32_t  num_layers;
    int32_t  vocab_size;
    int32_t  has_vision;
    int32_t  has_audio;
    int32_t  vision_num_layers;
    int32_t  vision_patch_size;
    int32_t  vision_pool_kernel;
    int32_t  audio_num_layers;
    int32_t  audio_mel_bins;
    int32_t  boi_token_id;
    int32_t  eoi_token_id;
    int32_t  boa_token_id;
    int32_t  eoa_token_id;
    uint64_t vram_bytes;
} eg2_model_info_t;

typedef struct eg2_chunk_t {
    int32_t        kind;           // eg2_chunk_kind_t
    const int32_t* token_ids;      // EG2_CHUNK_TEXT
    int32_t        num_tokens;     // EG2_CHUNK_TEXT
    const uint8_t* rgb_data;       // EG2_CHUNK_IMAGE_RGB: packed [H, W, 3] uint8
    int32_t        height;         // EG2_CHUNK_IMAGE_RGB
    int32_t        width;          // EG2_CHUNK_IMAGE_RGB
    const float*   mel_data;       // EG2_CHUNK_AUDIO_MEL: [mel_frames, mel_bins] float32
    int32_t        mel_frames;     // EG2_CHUNK_AUDIO_MEL
    int32_t        mel_bins;       // EG2_CHUNK_AUDIO_MEL (128)
    int32_t        add_delimiters; // 1 = auto insert <|image>/<image|> or <|audio>/<audio|>
} eg2_chunk_t;

typedef struct eg2_request_t {
    const eg2_chunk_t* chunks;
    int32_t            num_chunks;
} eg2_request_t;

// Populate default options (MXFP8, CUDA Graph enabled, 8192 max tokens, 512 MB arena).
EG2_API void eg2_default_options(eg2_create_options_t* out_opts);

// Return the last error message on the calling thread (empty string if none).
EG2_API const char* eg2_last_error(void);

// Load backbone GGUF (+ optional mmproj GGUF, pass NULL or "" to omit) and initialize EG2Engine.
// Returns NULL on failure (inspect eg2_last_error()).
EG2_API eg2_engine_t* eg2_engine_create(
    const char*                 backbone_gguf_path,
    const char*                 mmproj_gguf_path,
    const eg2_create_options_t* opts);

// Release GPU memory and destroy engine.
EG2_API void eg2_engine_destroy(eg2_engine_t* engine);

// Query loaded model geometry and VRAM usage. Returns 0 on success, non-zero on error.
EG2_API int32_t eg2_engine_get_info(const eg2_engine_t* engine, eg2_model_info_t* out_info);

// Encode a single multimodal batch into L2-normalized FP32 embeddings [num_requests, mrl_dim].
// Returns 0 on success, non-zero on error.
EG2_API int32_t eg2_engine_encode_batch(
    eg2_engine_t*        engine,
    const eg2_request_t* requests,
    int32_t              num_requests,
    int32_t              mrl_dim,
    float*               out_embeddings);

// High-throughput 2-slot Ping-Pong pipelined encoder for large text corpora.
// `flat_token_ids` holds concatenated token IDs; `seq_offsets` has length `num_seqs + 1`.
// Automatically packs sequences into batches up to `max_batch_tokens` (<= max_tokens_per_batch)
// and writes L2-normalized FP32 embeddings [num_seqs, mrl_dim] into `out_embeddings`.
// Returns 0 on success, non-zero on error.
EG2_API int32_t eg2_engine_encode_texts_pipelined(
    eg2_engine_t*  engine,
    const int32_t* flat_token_ids,
    const int32_t* seq_offsets,
    int32_t        num_seqs,
    int32_t        max_batch_tokens,
    int32_t        mrl_dim,
    float*         out_embeddings);

#ifdef __cplusplus
} // extern "C"
#endif
