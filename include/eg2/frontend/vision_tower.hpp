#pragma once

#include "eg2/common.hpp"
#include "eg2/ops/gemm.hpp"
#include "eg2/planner/input_planner.hpp"
#include "eg2/runtime/arena.hpp"

#include <vector>

namespace eg2 {

struct VisionLayerWeights {
    const bf16* ln_1_w           = nullptr; // [D_vis]
    const bf16* qkv_w            = nullptr; // [(H_q + 2*H_kv)*head_dim, D_vis]
    const bf16* q_norm           = nullptr; // [head_dim]
    const bf16* k_norm           = nullptr; // [head_dim]
    const bf16* o_w              = nullptr; // [D_vis, H_q*head_dim]
    const bf16* attn_post_norm_w = nullptr; // [D_vis]

    const bf16* ln_2_w           = nullptr; // [D_vis]
    const bf16* gate_up_w        = nullptr; // [2 * D_ff, D_vis]
    const bf16* down_w           = nullptr; // [D_vis, D_ff]
    const bf16* ff_post_norm_w   = nullptr; // [D_vis]

    // Optional Gemma4ClippableLinear bounds (fused into adjacent kernels at zero cost)
    ClampRange qkv_in_clamp      = ClampRange::none();
    ClampRange q_out_clamp       = ClampRange::none();
    ClampRange k_out_clamp       = ClampRange::none();
    ClampRange v_out_clamp       = ClampRange::none();
    ClampRange o_in_clamp        = ClampRange::none();
    ClampRange o_out_clamp       = ClampRange::none();
    ClampRange gate_up_in_clamp  = ClampRange::none();
    ClampRange gate_out_clamp    = ClampRange::none();
    ClampRange up_out_clamp      = ClampRange::none();
    ClampRange down_in_clamp     = ClampRange::none();
    ClampRange down_out_clamp    = ClampRange::none();

    // Optional Blackwell FP8 E4M3 weights (Per-Tensor W8A8 Tensor Core path)
    Fp8Weight  qkv_fp8{};
    Fp8Weight  o_fp8{};
    Fp8Weight  gate_up_fp8{};
    Fp8Weight  down_fp8{};

    // Optional Blackwell Native MXFP8 (VEC32_UE8M0) weights (Zero-Quantization path!)
    MxFp8Weight qkv_mxfp8{};
    MxFp8Weight o_mxfp8{};
    MxFp8Weight gate_up_mxfp8{};
    MxFp8Weight down_mxfp8{};
};

struct VisionWeights {
    const bf16* patch_proj_w    = nullptr; // [D_vis, patch_size * patch_size * 3] (HWC patch layout)
    Fp8Weight   patch_proj_fp8{};
    MxFp8Weight patch_proj_mxfp8{};
    const bf16* pos_tbl_x       = nullptr; // [pos_table_size, D_vis]
    const bf16* pos_tbl_y       = nullptr; // [pos_table_size, D_vis]
    std::vector<VisionLayerWeights> layers;

    // Exit pooler & multimodal projector
    const bf16* std_bias        = nullptr; // [D_vis] (optional)
    const bf16* std_scale       = nullptr; // [D_vis] (optional)
    const bf16* mm_input_proj_w = nullptr; // [hidden_size (512), D_vis]
    ClampRange  mm_proj_in_clamp  = ClampRange::none();
    ClampRange  mm_proj_out_clamp = ClampRange::none();

    bool has_fp8() const noexcept {
        return patch_proj_w != nullptr &&
               !layers.empty() && layers[0].qkv_fp8.data != nullptr;
    }

    bool has_mxfp8() const noexcept {
        return patch_proj_w != nullptr &&
               !layers.empty() && layers[0].qkv_mxfp8.data != nullptr;
    }
};

// Standalone fused Vision entry/exit kernel launchers (also exposed for unit testing)
void launch_uint8_patch_extract(
    const uint8_t* dev_rgb,       // [H, W, 3]
    bf16*          patches_out,   // [n_patches, P*P*3]
    int32_t*       pos_x_out,     // [n_patches]
    int32_t*       pos_y_out,     // [n_patches]
    int32_t        height,
    int32_t        width,
    int32_t        patch_size,
    cudaStream_t   stream);

void launch_add_2d_pos_and_prenorm(
    bf16*          residual,      // [total_patches, D_vis] (in-place += pos_x + pos_y)
    const bf16*    pos_tbl_x,     // [pos_table_size, D_vis]
    const bf16*    pos_tbl_y,     // [pos_table_size, D_vis]
    const int32_t* pos_x,         // [total_patches]
    const int32_t* pos_y,         // [total_patches]
    const bf16*    ln_0_w,        // [D_vis]
    bf16*          normed_out,    // [total_patches, D_vis]
    int32_t        total_patches,
    int32_t        dim,
    float          eps,
    ClampRange     out_clamp,
    cudaStream_t   stream);

// 10-in-1 Vision exit kernel:
// 2D AvgPool(n_merge x n_merge) -> *sqrt(D_vis) -> (x - std_bias)*std_scale -> RMSNorm(no weight) -> clamp.
void launch_vision_pool_norm(
    const bf16*  vit_out,         // [n_patches_y * n_patches_x, D_vis] for one image
    const bf16*  std_bias,        // [D_vis] or nullptr
    const bf16*  std_scale,       // [D_vis] or nullptr
    bf16*        pooled_out,      // [out_y * out_x, D_vis]
    int32_t      n_patches_y,
    int32_t      n_patches_x,
    int32_t      pool_kernel,
    int32_t      dim,
    float        eps,
    ClampRange   out_clamp,
    cudaStream_t stream);

// Vision Tower (gemma4v, ~170M) frontend engine.
// Packs variable-resolution images into a single zero-padding sequence through all ViT layers,
// then pools & projects directly into `backbone_inp[item.dst_offset]` (Zero-Copy).
class VisionTower {
public:
    VisionTower(const ModelConfig& cfg, const VisionWeights& weights, const CublasLtGemm& gemm) noexcept
        : cfg_(cfg), weights_(weights), gemm_(gemm) {}

    void forward(const std::vector<VisionItemDesc>& items,
                 bf16*                              backbone_inp,
                 GpuArena&                          workspace,
                 cudaStream_t                       stream) const;

    // Full-Stack Blackwell FP8 E4M3 (Per-Tensor W8A8 GEMM + 2D RoPE FP8 + m16n8k32 FlashAttention) path
    void forward_fp8(const std::vector<VisionItemDesc>& items,
                     bf16*                              backbone_inp,
                     GpuArena&                          workspace,
                     cudaStream_t                       stream) const;

    // Blackwell Native Zero-Quantization MXFP8 (VEC32_UE8M0) ViT path:
    // 0 standalone quantize kernels inside all ViT layers + 32-element micro-scaling for outlier immunity!
    void forward_mxfp8(const std::vector<VisionItemDesc>& items,
                       bf16*                              backbone_inp,
                       GpuArena&                          workspace,
                       cudaStream_t                       stream) const;

private:
    ModelConfig         cfg_;
    VisionWeights       weights_;
    const CublasLtGemm& gemm_;
};

} // namespace eg2
