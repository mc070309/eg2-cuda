#pragma once

#include "eg2/common.hpp"
#include "eg2/ops/gemm.hpp"
#include "eg2/planner/input_planner.hpp"
#include "eg2/runtime/arena.hpp"

#include <vector>

namespace eg2 {

struct AudioLayerWeights {
    // Half-step FFN 1 (non-gated SiLU)
    const bf16* ff1_norm_w       = nullptr; // [D]
    const bf16* ff1_up_w         = nullptr; // [D_ff, D]
    const bf16* ff1_down_w       = nullptr; // [D, D_ff]
    const bf16* ff1_post_norm_w  = nullptr; // [D]

    // Chunked Local Self-Attention with constant-folded RPE
    const bf16* attn_pre_norm_w  = nullptr; // [D]
    const bf16* qkv_w            = nullptr; // [3 * D, D] (merged Q+K+V)
    const bf16* per_dim_q_scale  = nullptr; // [head_dim] (optional)
    const bf16* per_dim_k_scale  = nullptr; // [head_dim] (optional)
    const bf16* rpe_proj_tbl     = nullptr; // [num_heads, R (13), head_dim] (precomputed at load!)
    const bf16* o_w              = nullptr; // [D, D]
    const bf16* o_b              = nullptr; // [D] (optional)
    const bf16* attn_post_norm_w = nullptr; // [D]

    // Conformer Convolution Module
    const bf16* conv_pre_norm_w  = nullptr; // [D]
    const bf16* conv_pw1_w       = nullptr; // [2 * D, D]
    const bf16* conv_dw_w        = nullptr; // [D, conv_kernel (5)]
    const bf16* conv_dw_b        = nullptr; // [D] (optional)
    const bf16* conv_norm_w      = nullptr; // [D]
    const bf16* conv_pw2_w       = nullptr; // [D, D]

    // Half-step FFN 2 (non-gated SiLU)
    const bf16* ff2_norm_w       = nullptr; // [D]
    const bf16* ff2_up_w         = nullptr; // [D_ff, D]
    const bf16* ff2_down_w       = nullptr; // [D, D_ff]
    const bf16* ff2_post_norm_w  = nullptr; // [D]

    // Layer output norm
    const bf16* layer_out_norm_w = nullptr; // [D]

    // Optional Gemma4ClippableLinear bounds (fused into adjacent kernels)
    ClampRange ff1_up_in_clamp    = ClampRange::none();
    ClampRange ff1_up_out_clamp   = ClampRange::none();
    ClampRange ff1_down_in_clamp  = ClampRange::none();
    ClampRange ff1_down_out_clamp = ClampRange::none();

    ClampRange qkv_in_clamp       = ClampRange::none();
    ClampRange q_out_clamp        = ClampRange::none();
    ClampRange k_out_clamp        = ClampRange::none();
    ClampRange v_out_clamp        = ClampRange::none();
    ClampRange o_in_clamp         = ClampRange::none();
    ClampRange o_out_clamp        = ClampRange::none();

    ClampRange pw1_in_clamp       = ClampRange::none();
    ClampRange pw1_out_clamp      = ClampRange::none();
    ClampRange pw2_in_clamp       = ClampRange::none();
    ClampRange pw2_out_clamp      = ClampRange::none();

    ClampRange ff2_up_in_clamp    = ClampRange::none();
    ClampRange ff2_up_out_clamp   = ClampRange::none();
    ClampRange ff2_down_in_clamp  = ClampRange::none();
    ClampRange ff2_down_out_clamp = ClampRange::none();

    // Optional Blackwell FP8 E4M3 weights (W8A8 Tensor Core path)
    Fp8Weight  ff1_up_fp8{};
    Fp8Weight  ff1_down_fp8{};
    Fp8Weight  qkv_fp8{};
    Fp8Weight  o_fp8{};
    Fp8Weight  conv_pw1_fp8{};
    Fp8Weight  conv_pw2_fp8{};
    Fp8Weight  ff2_up_fp8{};
    Fp8Weight  ff2_down_fp8{};
};

struct AudioWeights {
    // 2-stage strided-2 3x3 Conv2D subsampling
    const bf16* sscp_conv0_w     = nullptr; // [C0 (128), 3, 3, 1]
    const bf16* sscp_conv0_b     = nullptr; // [C0] (optional)
    const bf16* sscp_norm0_w     = nullptr; // [C0]
    const bf16* sscp_conv1_w     = nullptr; // [C1 (32), 3, 3, C0 (128)]
    const bf16* sscp_conv1_b     = nullptr; // [C1] (optional)
    const bf16* sscp_norm1_w     = nullptr; // [C1]

    // Subsampling flattened projection: [D, C1 * F2] -> [1024, 1024]
    const bf16* sscp_inp_proj_w  = nullptr;
    Fp8Weight   sscp_inp_proj_fp8{};
    const bf16* sscp_inp_proj_b  = nullptr; // [D] (optional)
    ClampRange  sscp_proj_in_clamp  = ClampRange::none();
    ClampRange  sscp_proj_out_clamp = ClampRange::none();

    std::vector<AudioLayerWeights> layers;

    // Exit projections: D (1024) -> out_proj_dim (1536) -> RMSNorm*soft_emb -> hidden_size (512)
    const bf16* audio_out_proj_w  = nullptr; // [out_proj_dim, D]
    Fp8Weight   audio_out_proj_fp8{};
    const bf16* audio_out_proj_b  = nullptr; // [out_proj_dim] (optional)
    const bf16* mm_soft_emb_norm_w = nullptr; // [out_proj_dim] (optional)
    const bf16* mm_input_proj_w   = nullptr; // [hidden_size (512), out_proj_dim]
    ClampRange  out_proj_in_clamp  = ClampRange::none();
    ClampRange  out_proj_out_clamp = ClampRange::none();
    ClampRange  mm_proj_in_clamp   = ClampRange::none();
    ClampRange  mm_proj_out_clamp  = ClampRange::none();

    bool has_fp8() const noexcept {
        return !layers.empty() && layers[0].ff1_up_fp8.data != nullptr;
    }
};

// Host helper: build the exact Gemma 4 sinusoidal RPE basis [max_past + 1, D]
// for positions [max_past, max_past-1, ..., 0] so W_k_rel @ pos_emb can be constant-folded once.
std::vector<float> build_gemma4_audio_rpe_basis(int32_t max_past, int32_t hidden_size);

// Fused 3x3 Stride-2 Pad-1 Conv2D + Bias + Channel LayerNorm + ReLU (channels-last [T, F, C]).
void launch_audio_subsample_conv2d_f32_in(
    const float* inp,       // [T_in, F_in, 1]
    const bf16*  weight,    // [C_out, 3, 3, 1]
    const bf16*  bias,      // [C_out] or nullptr
    const bf16*  norm_w,    // [C_out] or nullptr
    bf16*        out,       // [T_out, F_out, C_out]
    int32_t      t_in,
    int32_t      f_in,
    int32_t      c_out,
    float        eps,
    cudaStream_t stream);

void launch_audio_subsample_conv2d_bf16_in(
    const bf16*  inp,       // [T_in, F_in, C_in]
    const bf16*  weight,    // [C_out, 3, 3, C_in]
    const bf16*  bias,      // [C_out] or nullptr
    const bf16*  norm_w,    // [C_out] or nullptr
    bf16*        out,       // [T_out, F_out, C_out]
    int32_t      t_in,
    int32_t      f_in,
    int32_t      c_in,
    int32_t      c_out,
    float        eps,
    ClampRange   out_clamp,
    cudaStream_t stream);

// Crown-Jewel 25-in-1 Fused Chunked Local Self-Attention with Constant-Folded RPE & Softcap=50.
// Entire [C=12, S=24, R=13, d_head=128] tile stays inside ~19.8 KB SMEM + registers.
// Uses distributive 1-pass Q*(K + RPE) dot product -> ZERO matrix_bd / shift / overlap copies!
void launch_audio_chunked_rpe_attn(
    const bf16*    qkv,             // [total_pos, 3 * D]
    const bf16*    per_dim_q_scale, // [head_dim] or nullptr
    const bf16*    per_dim_k_scale, // [head_dim] or nullptr
    const bf16*    rpe_proj_tbl,    // [num_heads, max_past + 1, head_dim]
    const int32_t* cu_pos,          // [batch_size + 1]
    bf16*          out,             // [total_pos, D]
    int32_t        batch_size,
    int32_t        max_pos,
    int32_t        num_heads,
    int32_t        head_dim,
    int32_t        chunk_size,
    int32_t        max_past,
    float          softcap,
    ClampRange     q_clamp,
    ClampRange     k_clamp,
    ClampRange     v_clamp,
    ClampRange     o_in_clamp,
    cudaStream_t   stream);

// 6-in-1 Fused Conformer Conv Module core:
// GLU(a * sigmoid(b)) -> Causal Depthwise Conv1D(k=5) + Bias -> RMSNorm -> SiLU (+ clamp).
void launch_audio_glu_dwconv1d_norm_silu(
    const bf16*    pw1_out,         // [total_pos, 2 * D]
    const bf16*    dw_w,            // [D, k_conv]
    const bf16*    dw_b,            // [D] or nullptr
    const bf16*    conv_norm_w,     // [D] or nullptr
    const int32_t* cu_pos,          // [batch_size + 1]
    bf16*          out,             // [total_pos, D]
    int32_t        batch_size,
    int32_t        max_pos,
    int32_t        dim,
    int32_t        k_conv,
    float          eps,
    ClampRange     pw1_out_clamp,
    ClampRange     pw2_in_clamp,
    cudaStream_t   stream);

// Audio Tower (gemma4a Conformer, ~300M) frontend engine.
// Packs variable-length audios into a single zero-padding sequence through all 12 Conformer layers,
// then projects directly into `backbone_inp[item.dst_offset]` (Zero-Copy).
class AudioTower {
public:
    AudioTower(const ModelConfig& cfg, const AudioWeights& weights, const CublasLtGemm& gemm) noexcept
        : cfg_(cfg), weights_(weights), gemm_(gemm) {}

    void forward(const std::vector<AudioItemDesc>& items,
                 bf16*                             backbone_inp,
                 GpuArena&                         workspace,
                 cudaStream_t                      stream) const;

    // Full-Stack Blackwell FP8 E4M3 W8A8 Conformer path (all 98 large GEMMs on FP8 Tensor Cores)!
    void forward_fp8(const std::vector<AudioItemDesc>& items,
                     bf16*                             backbone_inp,
                     GpuArena&                         workspace,
                     cudaStream_t                      stream) const;

private:
    ModelConfig         cfg_;
    AudioWeights        weights_;
    const CublasLtGemm& gemm_;
};

} // namespace eg2
