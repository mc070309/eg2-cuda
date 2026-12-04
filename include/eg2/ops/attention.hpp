#pragma once

#include "eg2/common.hpp"
#include "eg2/ops/fp8.hpp"
#include "eg2/ops/gemm.hpp"

namespace eg2 {

// 5-in-1 fused Vision QKV post-projection kernel:
// Reads merged `qkv[total_tokens, (num_heads + 2*num_kv_heads) * head_dim]`,
// applies optional ClippableLinear out_clamps, runs:
//   Q = 2D_NeoX_RoPE(RMSNorm(Q, q_norm), pos_x, pos_y)
//   K = 2D_NeoX_RoPE(RMSNorm(K, k_norm), pos_x, pos_y)
//   V = RMSNorm_no_weight(V)
// and writes packed [total_tokens, num_heads/num_kv_heads, head_dim].
void launch_qkv_norm_rope_2d(
    const bf16*    qkv,           // [total_tokens, (H_q + 2*H_kv) * head_dim]
    const bf16*    q_norm,        // [head_dim] or nullptr
    const bf16*    k_norm,        // [head_dim] or nullptr
    const int32_t* pos_x,         // [total_tokens]
    const int32_t* pos_y,         // [total_tokens]
    bf16*          q_out,         // [total_tokens, H_q, head_dim]
    bf16*          k_out,         // [total_tokens, H_kv, head_dim]
    bf16*          v_out,         // [total_tokens, H_kv, head_dim]
    int32_t        total_tokens,
    int32_t        num_heads,
    int32_t        num_kv_heads,
    int32_t        head_dim,
    float          rope_theta,
    float          eps,
    ClampRange     q_clamp,
    ClampRange     k_clamp,
    ClampRange     v_clamp,
    cudaStream_t   stream);

// 5-in-1 fused Backbone 1D QKV post-projection kernel:
// Reads merged `qkv[total_tokens, (num_heads + 2*num_kv_heads) * head_dim]`,
// runs Q = 1D_NeoX_RoPE(RMSNorm(Q, q_norm), pos_ids),
//      K = 1D_NeoX_RoPE(RMSNorm(K, k_norm), pos_ids),
//      V = RMSNorm_no_weight(V).
// Supports both SWA and Global heterogeneous (head_dim, num_kv_heads, rope_theta, n_rot).
void launch_qkv_norm_rope_1d(
    const bf16*    qkv,           // [total_tokens, (H_q + 2*H_kv) * head_dim]
    const bf16*    q_norm,        // [head_dim] or nullptr
    const bf16*    k_norm,        // [head_dim] or nullptr
    const int32_t* pos_ids,       // [total_tokens]
    bf16*          q_out,         // [total_tokens, H_q, head_dim]
    bf16*          k_out,         // [total_tokens, H_kv, head_dim]
    bf16*          v_out,         // [total_tokens, H_kv, head_dim]
    int32_t        total_tokens,
    int32_t        num_heads,
    int32_t        num_kv_heads,
    int32_t        head_dim,
    float          rope_theta,
    float          eps,
    cudaStream_t   stream,
    int32_t        n_rot = 0);    // 0 -> full head_dim rotary

// Variable-length Bidirectional Tiled Online-Softmax FlashAttention.
// Supports both Full Bidirectional Attention (`window_half < 0`) and
// Symmetric Sliding Window Attention (`|i - j| <= window_half`, `window_half >= 0`),
// GQA/MQA (`num_heads % num_kv_heads == 0`), and optional `out_clamp` for W_o ClippableLinear.
void launch_varlen_bidirectional_flash_attn(
    const bf16*    q,             // [total_tokens, num_heads, head_dim]
    const bf16*    k,             // [total_tokens, num_kv_heads, head_dim]
    const bf16*    v,             // [total_tokens, num_kv_heads, head_dim]
    const int32_t* cu_seqlens,    // [batch_size + 1]
    bf16*          out,           // [total_tokens, num_heads, head_dim]
    int32_t        batch_size,
    int32_t        max_seqlen,
    int32_t        num_heads,
    int32_t        num_kv_heads,
    int32_t        head_dim,
    float          attn_scale,    // 1.0f for Gemma4 Vision & EmbeddingGemma 2 Backbone
    int32_t        window_half,   // < 0 for full attention; >= 0 for |i-j| <= window_half
    ClampRange     out_clamp,
    cudaStream_t   stream);

// 6-in-1 fused Vision 2D QKV post-projection + Per-(Token,Head) FP8 E4M3 quantization.
void launch_qkv_norm_rope_2d_fp8(
    const bf16*    qkv,           // [total_tokens, (H_q + 2*H_kv) * head_dim]
    const bf16*    q_norm,        // [head_dim] or nullptr
    const bf16*    k_norm,        // [head_dim] or nullptr
    const int32_t* pos_x,         // [total_tokens]
    const int32_t* pos_y,         // [total_tokens]
    fp8_e4m3*      q_out,         // [total_tokens, H_q, head_dim]
    fp8_e4m3*      k_out,         // [total_tokens, H_kv, head_dim]
    fp8_e4m3*      v_out,         // [total_tokens, H_kv, head_dim]
    float*         q_scale,       // [total_tokens, H_q]
    float*         k_scale,       // [total_tokens, H_kv]
    float*         v_scale,       // [total_tokens, H_kv]
    int32_t        total_tokens,
    int32_t        num_heads,
    int32_t        num_kv_heads,
    int32_t        head_dim,
    float          rope_theta,
    float          eps,
    ClampRange     q_clamp,
    ClampRange     k_clamp,
    ClampRange     v_clamp,
    cudaStream_t   stream);

// 6-in-1 fused Backbone 1D QKV post-projection + Per-(Token,Head) FP8 E4M3 quantization:
// Zero extra kernel launch or HBM pass vs BF16 version; outputs FP8 Q/K/V + FP32 dequant scales.
void launch_qkv_norm_rope_1d_fp8(
    const bf16*    qkv,           // [total_tokens, (H_q + 2*H_kv) * head_dim]
    const bf16*    q_norm,        // [head_dim] or nullptr
    const bf16*    k_norm,        // [head_dim] or nullptr
    const int32_t* pos_ids,       // [total_tokens]
    fp8_e4m3*      q_out,         // [total_tokens, H_q, head_dim]
    fp8_e4m3*      k_out,         // [total_tokens, H_kv, head_dim]
    fp8_e4m3*      v_out,         // [total_tokens, H_kv, head_dim]
    float*         q_scale,       // [total_tokens, H_q]
    float*         k_scale,       // [total_tokens, H_kv]
    float*         v_scale,       // [total_tokens, H_kv]
    int32_t        total_tokens,
    int32_t        num_heads,
    int32_t        num_kv_heads,
    int32_t        head_dim,
    float          rope_theta,
    float          eps,
    cudaStream_t   stream,
    int32_t        n_rot = 0);

// Blackwell Native FP8 E4M3 Tensor Core (mma.m16n8k32.e4m3) Bidirectional FlashAttention:
// Uses per-(token,head) Q/K/V dynamic scales + online dual-rescaling (softmax m + v_scale)
// with FP32 accumulation and BF16 output. Supports d_head = 64, 128, 256, 512.
void launch_varlen_bidirectional_flash_attn_fp8(
    const fp8_e4m3* q,            // [total_tokens, num_heads, head_dim]
    const fp8_e4m3* k,            // [total_tokens, num_kv_heads, head_dim]
    const fp8_e4m3* v,            // [total_tokens, num_kv_heads, head_dim]
    const float*    q_scale,      // [total_tokens, num_heads]
    const float*    k_scale,      // [total_tokens, num_kv_heads]
    const float*    v_scale,      // [total_tokens, num_kv_heads]
    const int32_t*  cu_seqlens,   // [batch_size + 1]
    bf16*           out,          // [total_tokens, num_heads, head_dim]
    int32_t         batch_size,
    int32_t         max_seqlen,
    int32_t         num_heads,
    int32_t         num_kv_heads,
    int32_t         head_dim,
    float           attn_scale,
    int32_t         window_half,
    ClampRange      out_clamp,
    cudaStream_t    stream);

// Blackwell Native FP8 FlashAttention with Fused MXFP8 (VEC32_UE8M0) Output Epilogue!
// Writes Attention output directly as MXFP8 [total_tokens, H_q*head_dim] + swizzled UE8M0 scales
// for O-projection GEMM — ZERO BF16 d_attn_out buffer, ZERO standalone quantization kernel!
void launch_varlen_bidirectional_flash_attn_fp8_mxfp8_out(
    const fp8_e4m3* q,            // [total_tokens, num_heads, head_dim]
    const fp8_e4m3* k,            // [total_tokens, num_kv_heads, head_dim]
    const fp8_e4m3* v,            // [total_tokens, num_kv_heads, head_dim]
    const float*    q_scale,      // [total_tokens, num_heads]
    const float*    k_scale,      // [total_tokens, num_kv_heads]
    const float*    v_scale,      // [total_tokens, num_kv_heads]
    const int32_t*  cu_seqlens,   // [batch_size + 1]
    fp8_e4m3*       out_fp8,      // [padded_tokens, num_heads * head_dim]
    uint8_t*        out_sf,       // mxfp8_sf_bytes(padded_tokens, num_heads * head_dim)
    int32_t         batch_size,
    int32_t         total_tokens,
    int32_t         padded_tokens,
    int32_t         max_seqlen,
    int32_t         num_heads,
    int32_t         num_kv_heads,
    int32_t         head_dim,
    float           attn_scale,
    int32_t         window_half,
    cudaStream_t    stream,
    ClampRange      out_clamp = ClampRange::none());

} // namespace eg2
