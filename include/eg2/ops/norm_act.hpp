#pragma once

#include "eg2/common.hpp"
#include "eg2/ops/gemm.hpp"

namespace eg2 {

// RMSNorm(x, weight, eps) -> optional clamp -> out.
// If `weight == nullptr`, performs parameter-free RMSNorm.
void launch_rmsnorm_clamp(
    const bf16*  x,        // [rows, dim]
    const bf16*  weight,   // [dim] or nullptr
    bf16*        out,      // [rows, dim]
    int32_t      rows,
    int32_t      dim,
    float        eps,
    ClampRange   out_clamp,
    cudaStream_t stream);

// Cross-subblock fused kernel:
//   1) Optionally adds `bias` and clamps `subblock_out` (GEMM out_clamp) in registers
//   2) Computes Post-RMSNorm(subblock_out, w_post) if w_post != nullptr
//   3) Updates `residual[r] += res_scale * post_normed` in-place (res_scale=1.0 or 0.5 for Conformer)
//   4) Optionally applies `w_layer_out_norm` to `residual[r]` in-place (Conformer block output norm)
//   5) If `next_pre_out != nullptr`: computes Pre-RMSNorm(residual[r], w_next_pre)
//      + optional `next_in_clamp` and writes `next_pre_out[r]` in the SAME kernel!
void launch_postnorm_res_prenorm_clamp(
    const bf16*  subblock_out,    // [rows, dim]
    const bf16*  w_post,          // [dim] (nullable -> skips post-norm)
    bf16*        residual,        // [rows, dim] (in-place updated)
    const bf16*  w_next_pre,      // [dim] (nullable if next_pre_out == nullptr)
    bf16*        next_pre_out,    // [rows, dim] or nullptr (last subblock)
    int32_t      rows,
    int32_t      dim,
    float        eps,
    ClampRange   subblock_clamp,
    ClampRange   next_in_clamp,
    cudaStream_t stream,
    float        res_scale        = 1.0f,
    const bf16*  subblock_bias    = nullptr,
    const bf16*  w_layer_out_norm = nullptr,
    float        layer_out_scale  = 1.0f);

// Fused GeGLU after a merged Gate+Up GEMM:
//   Input `gate_up` is [rows, 2 * d_ff], where [0..d_ff) = gate and [d_ff..2*d_ff) = up.
//   Computes: out = clamp(GELU_tanh(clamp(gate)) * clamp(up), down_in_clamp).
void launch_fused_geglu_clamp(
    const bf16*  gate_up,      // [rows, 2 * d_ff]
    bf16*        out,          // [rows, d_ff]
    int32_t      rows,
    int32_t      d_ff,
    ClampRange   gate_clamp,
    ClampRange   up_clamp,
    ClampRange   out_clamp,
    cudaStream_t stream);

// Fused SiLU (+ optional in_clamp & out_clamp) for non-gated Conformer FFNs:
//   out = clamp(SiLU(clamp(x, in_clamp)), out_clamp)
void launch_fused_silu_clamp(
    const bf16*  x,            // [rows, dim]
    bf16*        out,          // [rows, dim]
    int32_t      rows,
    int32_t      dim,
    ClampRange   in_clamp,
    ClampRange   out_clamp,
    cudaStream_t stream);

// Fused Bias + Clamp + RMSNorm (+ optional out_clamp), used after linear projections with bias.
void launch_bias_rmsnorm_clamp(
    const bf16*  x,            // [rows, dim]
    const bf16*  bias,         // [dim] or nullptr
    const bf16*  weight,       // [dim] or nullptr
    bf16*        out,          // [rows, dim]
    int32_t      rows,
    int32_t      dim,
    float        eps,
    ClampRange   in_clamp,
    ClampRange   out_clamp,
    cudaStream_t stream);

// Register-resident vectorized Post-Norm + Residual Add + Layer Scale + Next Pre-Norm (or direct residual)
// writing Blackwell MXFP8 (VEC32_UE8M0) directly — ZERO BF16 normed write, ZERO standalone quantize kernel!
// If `w_next_pre == nullptr` and `next_fp8_out != nullptr`, quantizes updated `residual` directly (for PLE gate).
void launch_postnorm_res_prenorm_mxfp8(
    const bf16*  subblock_out,    // [rows, dim]
    const bf16*  w_post,          // [dim] (nullable)
    bf16*        residual,        // [rows, dim] (in-place updated)
    const bf16*  w_next_pre,      // [dim] or nullptr (nullptr -> quantize updated residual directly!)
    fp8_e4m3*    next_fp8_out,    // [padded_rows, dim] or nullptr (skip MXFP8 output)
    uint8_t*     next_sf_out,     // mxfp8_sf_bytes(padded_rows, dim) or nullptr
    int32_t      rows,
    int32_t      padded_rows,     // >= rows, multiple of 16
    int32_t      dim,             // multiple of 32 (fast 0-SMEM path for dim = 256, 512, 768, 1024)
    float        eps,
    cudaStream_t stream,
    float        layer_out_scale = 1.0f,
    ClampRange   sub_clamp       = ClampRange::none(),
    ClampRange   next_clamp      = ClampRange::none());

// Vectorized Fused GeGLU writing Blackwell MXFP8 (VEC32_UE8M0) directly — ZERO BF16 d_ffn_mid write!
void launch_fused_geglu_mxfp8(
    const bf16*  gate_up,         // [rows, 2 * d_ff]
    fp8_e4m3*    out_fp8,         // [padded_rows, d_ff]
    uint8_t*     out_sf,          // mxfp8_sf_bytes(padded_rows, d_ff)
    int32_t      rows,
    int32_t      padded_rows,     // >= rows, multiple of 16
    int32_t      d_ff,            // multiple of 32
    cudaStream_t stream,
    ClampRange   gate_clamp = ClampRange::none(),
    ClampRange   up_clamp   = ClampRange::none(),
    ClampRange   out_clamp  = ClampRange::none());

} // namespace eg2
