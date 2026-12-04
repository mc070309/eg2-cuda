#pragma once

#include "eg2/common.hpp"
#include "eg2/ops/fp8.hpp"
#include "eg2/ops/gemm.hpp"
#include "eg2/runtime/arena.hpp"

#include <vector>

namespace eg2 {

struct BackboneLayerWeights {
    // Sub-block 1: Bidirectional Self-Attention (SWA or Global)
    const bf16* attn_norm_w      = nullptr; // [D]
    const bf16* qkv_w            = nullptr; // [(H_q + 2*H_kv)*head_dim, D]
    const bf16* q_norm_w         = nullptr; // [head_dim]
    const bf16* k_norm_w         = nullptr; // [head_dim]
    const bf16* o_w              = nullptr; // [D, H_q*head_dim]
    const bf16* attn_post_norm_w = nullptr; // [D]

    // Sub-block 2: GeGLU FFN
    const bf16* ffn_norm_w       = nullptr; // [D]
    const bf16* gate_up_w        = nullptr; // [2 * D_ff, D]
    const bf16* down_w           = nullptr; // [D, D_ff]
    const bf16* ffn_post_norm_w  = nullptr; // [D]

    // Sub-block 3 + 4: PLE Per-Layer Bypass + Layer Output Scalar
    const bf16* ple_gate_w       = nullptr; // [d_ple, D]
    const bf16* ple_proj_w       = nullptr; // [D, d_ple]
    const bf16* ple_post_norm_w  = nullptr; // [D]
    float       out_scale        = 1.0f;    // scalar layer_scalar weight

    // Optional FP8 E4M3 quantized weights (per-tensor W8A8)
    Fp8Weight   qkv_fp8{};
    Fp8Weight   o_fp8{};
    Fp8Weight   gate_up_fp8{};
    Fp8Weight   down_fp8{};
    Fp8Weight   ple_gate_fp8{};
    Fp8Weight   ple_proj_fp8{};

    // Optional Blackwell Native MXFP8 (VEC32_UE8M0) weights -> ZERO-quantization fused pipeline!
    MxFp8Weight qkv_mxfp8{};
    MxFp8Weight o_mxfp8{};
    MxFp8Weight gate_up_mxfp8{};
    MxFp8Weight down_mxfp8{};
    MxFp8Weight ple_gate_mxfp8{};
    MxFp8Weight ple_proj_mxfp8{};
};

struct BackboneWeights {
    // Global PLE projection (run once before layer 0)
    const bf16* per_layer_model_proj_w = nullptr; // [num_layers * d_ple, D]
    const bf16* per_layer_proj_norm_w  = nullptr; // [d_ple]
    Fp8Weight   per_layer_model_proj_fp8{};
    MxFp8Weight per_layer_model_proj_mxfp8{};

    std::vector<BackboneLayerWeights> layers;

    // Output Head: output_norm -> Mean Pooling -> output_proj(D -> 768) -> L2 Norm (MRL)
    const bf16* output_norm_w = nullptr; // [D]
    const bf16* output_proj_w = nullptr; // [output_dim (768), D] (kept BF16 for max retrieval accuracy)

    bool has_fp8() const noexcept {
        return per_layer_model_proj_fp8.data != nullptr &&
               !layers.empty() && layers[0].qkv_fp8.data != nullptr;
    }

    bool has_mxfp8() const noexcept {
        return per_layer_model_proj_mxfp8.data != nullptr &&
               !layers.empty() && layers[0].qkv_mxfp8.data != nullptr;
    }
};

// Missing Op #1: Fused * (1/sqrt(D)) -> RMSNorm(d_ple) -> Transpose [T, L, d_ple] -> [L, T, d_ple]
void launch_ple_norm_transpose(
    const bf16*  ple_raw,          // [T, L * d_ple]
    const bf16*  ple_proj_norm_w,  // [d_ple]
    bf16*        inp_per_layer,    // [L, T, d_ple]
    int32_t      total_tokens,
    int32_t      num_layers,
    int32_t      ple_dim,
    float        inv_sqrt_d,       // 1.0f / sqrt(hidden_size)
    float        eps,
    cudaStream_t stream);

// Missing Op #3a: Fused GELU_tanh(ple_gate) * inp_per_layer[l]
void launch_fused_gelu_mul_ple(
    const bf16*  ple_gate,         // [T, d_ple]
    const bf16*  inp_this_layer,   // [T, d_ple]
    bf16*        out,              // [T, d_ple]
    int32_t      total_tokens,
    int32_t      ple_dim,
    cudaStream_t stream);

// Missing Op #4a: Fused per-token output_norm + per-request Mean Pooling [Total_T, D] -> [B, D]
void launch_output_norm_mean_pool(
    const bf16*    hidden,         // [Total_T, D]
    const bf16*    output_norm_w,  // [D]
    const int32_t* cu_seqlens,     // [B + 1]
    bf16*          pooled_out,     // [B, D]
    int32_t        batch_size,
    int32_t        dim,
    float          eps,
    cudaStream_t   stream);

// Missing Op #4b: Fused Matryoshka truncation + FP32 L2 Normalization [B, out_dim] -> [B, mrl_dim]
void launch_l2_norm_mrl(
    const bf16*  proj_out,         // [B, output_dim (768)]
    float*       emb_out,          // [B, mrl_dim] (FP32 unit vectors)
    int32_t      batch_size,
    int32_t      output_dim,
    int32_t      mrl_dim,          // 768, 512, 256, or 128
    cudaStream_t stream);

// 24-Layer Unified Bidirectional Backbone + Pooling & Output Projection Head.
// Zero runtime cudaMalloc, zero host sync, 100% CUDA Graph capture safe!
class Backbone {
public:
    Backbone(const ModelConfig& cfg, const BackboneWeights& weights, const CublasLtGemm& gemm) noexcept
        : cfg_(cfg), weights_(weights), gemm_(gemm) {}

    // BF16 Tensor Core path
    void forward(const PackedBatchView& batch,
                 float*                 emb_out,
                 int32_t                mrl_dim,
                 GpuArena&              workspace,
                 cudaStream_t           stream) const;

    // Blackwell native FP8 E4M3 (W8A8) Tensor Core path (dynamic per-tensor activation scaling,
    // static per-tensor weight scaling, 100% CUDA Graph capture safe).
    void forward_fp8(const PackedBatchView& batch,
                     float*                 emb_out,
                     int32_t                mrl_dim,
                     GpuArena&              workspace,
                     cudaStream_t           stream) const;

    // Blackwell native OCP MXFP8 (VEC32_UE8M0) ZERO-QUANTIZATION fused Tensor Core path!
    // Every producer kernel (RMSNorm / FlashAttn / GeGLU / PLE) writes MXFP8 directly from registers:
    // ZERO standalone quantization kernels inside all 24 layers + 2x smaller activation writes!
    void forward_mxfp8(const PackedBatchView& batch,
                       float*                 emb_out,
                       int32_t                mrl_dim,
                       GpuArena&              workspace,
                       cudaStream_t           stream) const;

private:
    ModelConfig          cfg_;
    BackboneWeights      weights_;
    const CublasLtGemm&  gemm_;
};

} // namespace eg2
