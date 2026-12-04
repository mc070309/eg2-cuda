#include "eg2/frontend/vision_tower.hpp"

#include "eg2/ops/attention.hpp"
#include "eg2/ops/norm_act.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace eg2 {

namespace {

__device__ __forceinline__ float clamp_if(float v, ClampRange r) {
    return r.enabled ? fminf(fmaxf(v, r.min_val), r.max_val) : v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

template <int kThreads>
__device__ __forceinline__ float block_reduce_sum(float v) {
    constexpr int kWarps = kThreads / 32;
    __shared__ float smem[kWarps];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;

    v = warp_reduce_sum(v);
    if (lane == 0) {
        smem[wid] = v;
    }
    __syncthreads();

    v = (threadIdx.x < kWarps) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) {
        v = warp_reduce_sum(v);
    }
    if (threadIdx.x == 0) {
        smem[0] = v;
    }
    __syncthreads();
    return smem[0];
}

// Fused uint8 RGB -> bf16 (2*x/255 - 1) + non-overlapping Patch extraction + (pos_x, pos_y).
// 1 Block = 1 Patch (256 threads cooperatively convert P*P*3 bytes).
__global__ void uint8_patch_extract_kernel(
    const uint8_t* __restrict__ dev_rgb,
    bf16*          __restrict__ patches_out,
    int32_t*       __restrict__ pos_x_out,
    int32_t*       __restrict__ pos_y_out,
    int32_t                     width,
    int32_t                     n_cols,
    int32_t                     patch_size) {

    const int patch_id = blockIdx.x;
    const int px       = patch_id % n_cols;
    const int py       = patch_id / n_cols;

    if (threadIdx.x == 0) {
        pos_x_out[patch_id] = px;
        pos_y_out[patch_id] = py;
    }

    const int patch_dim = patch_size * patch_size * 3;
    const int base_y    = py * patch_size;
    const int base_x    = px * patch_size;
    bf16*     dst_row   = patches_out + static_cast<int64_t>(patch_id) * patch_dim;

    constexpr float kScale = 2.0f / 255.0f;
    for (int idx = threadIdx.x; idx < patch_dim; idx += blockDim.x) {
        const int pix = idx / 3;
        const int c   = idx - pix * 3;
        const int ky  = pix / patch_size;
        const int kx  = pix - ky * patch_size;

        const int64_t src_off = (static_cast<int64_t>(base_y + ky) * width + (base_x + kx)) * 3 + c;
        const float   val     = fmaf(static_cast<float>(dev_rgb[src_off]), kScale, -1.0f);
        dst_row[idx]          = __float2bfloat16_rn(val);
    }
}

// Fused: residual[p] += tbl_x[pos_x[p]] + tbl_y[pos_y[p]], then Layer 0 Pre-RMSNorm + clamp.
template <int kThreads>
__global__ void add_2d_pos_and_prenorm_kernel(
    bf16*          __restrict__ residual,
    const bf16*    __restrict__ pos_tbl_x,
    const bf16*    __restrict__ pos_tbl_y,
    const int32_t* __restrict__ pos_x,
    const int32_t* __restrict__ pos_y,
    const bf16*    __restrict__ ln_0_w,
    bf16*          __restrict__ normed_out,
    int32_t                     dim,
    float                       eps,
    ClampRange                  out_clamp) {

    extern __shared__ float s_row[]; // [dim]
    const int p  = blockIdx.x;
    const int px = pos_x[p];
    const int py = pos_y[p];

    bf16*       res_row = residual  + static_cast<int64_t>(p)  * dim;
    const bf16* tx_row  = pos_tbl_x + static_cast<int64_t>(px) * dim;
    const bf16* ty_row  = pos_tbl_y + static_cast<int64_t>(py) * dim;

    float sq = 0.0f;
    for (int d = threadIdx.x; d < dim; d += kThreads) {
        float v = __bfloat162float(res_row[d])
                + __bfloat162float(tx_row[d])
                + __bfloat162float(ty_row[d]);
        bf16 vb = __float2bfloat16_rn(v);
        res_row[d] = vb;
        float vf = __bfloat162float(vb);
        s_row[d] = vf;
        sq += vf * vf;
    }

    const float sum_sq = block_reduce_sum<kThreads>(sq);
    const float rsqrt  = rsqrtf(sum_sq / static_cast<float>(dim) + eps);
    bf16*       out_r  = normed_out + static_cast<int64_t>(p) * dim;

    for (int d = threadIdx.x; d < dim; d += kThreads) {
        float v = s_row[d] * rsqrt;
        if (ln_0_w != nullptr) {
            v *= __bfloat162float(ln_0_w[d]);
        }
        out_r[d] = __float2bfloat16_rn(clamp_if(v, out_clamp));
    }
}

// 10-in-1 Vision exit kernel:
// 1 Block per output pooled token (oy, ox):
//   AvgPool(K x K) -> *sqrt(dim) -> (x - std_bias)*std_scale -> parameter-free RMSNorm -> clamp.
template <int kThreads>
__global__ void vision_pool_norm_kernel(
    const bf16* __restrict__ vit_out,
    const bf16* __restrict__ std_bias,
    const bf16* __restrict__ std_scale,
    bf16*       __restrict__ pooled_out,
    int32_t                  n_patches_x,
    int32_t                  out_x,
    int32_t                  pool_kernel,
    int32_t                  dim,
    float                    eps,
    ClampRange               out_clamp) {

    extern __shared__ float s_vec[]; // [dim]

    const int out_tok = blockIdx.x;
    const int oy      = out_tok / out_x;
    const int ox      = out_tok - oy * out_x;
    const int base_py = oy * pool_kernel;
    const int base_px = ox * pool_kernel;

    const float inv_area   = 1.0f / static_cast<float>(pool_kernel * pool_kernel);
    const float sqrt_dim   = sqrtf(static_cast<float>(dim));

    float sq = 0.0f;
    for (int d = threadIdx.x; d < dim; d += kThreads) {
        float sum = 0.0f;
        for (int ky = 0; ky < pool_kernel; ++ky) {
            const int py = base_py + ky;
            for (int kx = 0; kx < pool_kernel; ++kx) {
                const int px = base_px + kx;
                const int64_t p_idx = static_cast<int64_t>(py) * n_patches_x + px;
                sum += __bfloat162float(vit_out[p_idx * dim + d]);
            }
        }
        float v = (sum * inv_area) * sqrt_dim;
        if (std_bias != nullptr && std_scale != nullptr) {
            v = (v - __bfloat162float(std_bias[d])) * __bfloat162float(std_scale[d]);
        }
        s_vec[d] = v;
        sq += v * v;
    }

    const float sum_sq = block_reduce_sum<kThreads>(sq);
    const float rsqrt  = rsqrtf(sum_sq / static_cast<float>(dim) + eps);
    bf16*       dst    = pooled_out + static_cast<int64_t>(out_tok) * dim;

    for (int d = threadIdx.x; d < dim; d += kThreads) {
        dst[d] = __float2bfloat16_rn(clamp_if(s_vec[d] * rsqrt, out_clamp));
    }
}

__global__ void clamp_inplace_kernel(bf16* data, int64_t total, ClampRange r) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total) {
        data[idx] = __float2bfloat16_rn(clamp_if(__bfloat162float(data[idx]), r));
    }
}

} // namespace

void launch_uint8_patch_extract(
    const uint8_t* dev_rgb,
    bf16*          patches_out,
    int32_t*       pos_x_out,
    int32_t*       pos_y_out,
    int32_t        height,
    int32_t        width,
    int32_t        patch_size,
    cudaStream_t   stream) {
    const int32_t n_rows    = height / patch_size;
    const int32_t n_cols    = width  / patch_size;
    const int32_t n_patches = n_rows * n_cols;
    if (n_patches <= 0) {
        return;
    }
    uint8_patch_extract_kernel<<<n_patches, 256, 0, stream>>>(
        dev_rgb, patches_out, pos_x_out, pos_y_out, width, n_cols, patch_size);
    EG2_CUDA_CHECK(cudaGetLastError());
}

void launch_add_2d_pos_and_prenorm(
    bf16*          residual,
    const bf16*    pos_tbl_x,
    const bf16*    pos_tbl_y,
    const int32_t* pos_x,
    const int32_t* pos_y,
    const bf16*    ln_0_w,
    bf16*          normed_out,
    int32_t        total_patches,
    int32_t        dim,
    float          eps,
    ClampRange     out_clamp,
    cudaStream_t   stream) {
    if (total_patches <= 0) {
        return;
    }
    constexpr int kThreads = 256;
    const size_t  smem     = static_cast<size_t>(dim) * sizeof(float);
    add_2d_pos_and_prenorm_kernel<kThreads><<<total_patches, kThreads, smem, stream>>>(
        residual, pos_tbl_x, pos_tbl_y, pos_x, pos_y,
        ln_0_w, normed_out, dim, eps, out_clamp);
    EG2_CUDA_CHECK(cudaGetLastError());
}

void launch_vision_pool_norm(
    const bf16*  vit_out,
    const bf16*  std_bias,
    const bf16*  std_scale,
    bf16*        pooled_out,
    int32_t      n_patches_y,
    int32_t      n_patches_x,
    int32_t      pool_kernel,
    int32_t      dim,
    float        eps,
    ClampRange   out_clamp,
    cudaStream_t stream) {
    const int32_t out_y   = n_patches_y / pool_kernel;
    const int32_t out_x   = n_patches_x / pool_kernel;
    const int32_t out_tok = out_y * out_x;
    if (out_tok <= 0) {
        return;
    }
    constexpr int kThreads = 256;
    const size_t  smem     = static_cast<size_t>(dim) * sizeof(float);
    vision_pool_norm_kernel<kThreads><<<out_tok, kThreads, smem, stream>>>(
        vit_out, std_bias, std_scale, pooled_out,
        n_patches_x, out_x, pool_kernel, dim, eps, out_clamp);
    EG2_CUDA_CHECK(cudaGetLastError());
}

void VisionTower::forward(
    const std::vector<VisionItemDesc>& items,
    bf16*                              backbone_inp,
    GpuArena&                          workspace,
    cudaStream_t                       stream) const {
    if (items.empty()) {
        return;
    }

    const int32_t B          = static_cast<int32_t>(items.size());
    const int32_t P          = cfg_.vision_patch_size;
    const int32_t patch_dim  = P * P * 3;
    const int32_t D_vis      = cfg_.vision_hidden_size;
    const int32_t D_ff       = cfg_.vision_intermediate_dim;
    const int32_t H_q        = cfg_.vision_num_heads;
    const int32_t H_kv       = cfg_.vision_num_kv_heads;
    const int32_t head_dim   = cfg_.vision_head_dim;
    const int32_t qkv_dim    = (H_q + 2 * H_kv) * head_dim;
    const int32_t n_layers   = static_cast<int32_t>(weights_.layers.size());
    const int32_t pool_k     = cfg_.vision_pool_kernel;
    const int32_t H_backbone = cfg_.hidden_size;
    const float   eps        = cfg_.vision_rms_norm_eps;

    // 1. Compute packed patch boundaries across all variable-resolution images
    std::vector<int32_t> h_cu_patches(B + 1, 0);
    int32_t total_patches = 0;
    int32_t max_patches   = 0;
    int32_t total_pooled  = 0;
    for (int32_t b = 0; b < B; ++b) {
        const int32_t np = (items[b].height / P) * (items[b].width / P);
        total_patches       += np;
        max_patches          = std::max(max_patches, np);
        h_cu_patches[b + 1]  = total_patches;
        total_pooled        += items[b].num_out_tokens;
    }

    // Borrow all temporary tensors from the static GpuArena (zero runtime cudaMalloc)
    GpuArena::Scope scope(workspace);

    int32_t* d_cu_patches = workspace.alloc<int32_t>(B + 1);
    int32_t* d_pos_x      = workspace.alloc<int32_t>(total_patches);
    int32_t* d_pos_y      = workspace.alloc<int32_t>(total_patches);
    bf16*    d_patches    = workspace.alloc<bf16>(static_cast<size_t>(total_patches) * patch_dim);
    bf16*    d_residual   = workspace.alloc<bf16>(static_cast<size_t>(total_patches) * D_vis);
    bf16*    d_normed     = workspace.alloc<bf16>(static_cast<size_t>(total_patches) * D_vis);
    bf16*    d_qkv        = workspace.alloc<bf16>(static_cast<size_t>(total_patches) * qkv_dim);
    bf16*    d_q          = workspace.alloc<bf16>(static_cast<size_t>(total_patches) * H_q * head_dim);
    bf16*    d_k          = workspace.alloc<bf16>(static_cast<size_t>(total_patches) * H_kv * head_dim);
    bf16*    d_v          = workspace.alloc<bf16>(static_cast<size_t>(total_patches) * H_kv * head_dim);
    bf16*    d_attn_out   = workspace.alloc<bf16>(static_cast<size_t>(total_patches) * H_q * head_dim);
    bf16*    d_sub_out    = workspace.alloc<bf16>(static_cast<size_t>(total_patches) * D_vis);
    bf16*    d_gate_up    = workspace.alloc<bf16>(static_cast<size_t>(total_patches) * (2 * D_ff));
    bf16*    d_ffn_mid    = workspace.alloc<bf16>(static_cast<size_t>(total_patches) * D_ff);
    bf16*    d_pooled     = workspace.alloc<bf16>(static_cast<size_t>(total_pooled) * D_vis);

    EG2_CUDA_CHECK(cudaMemcpyAsync(d_cu_patches, h_cu_patches.data(),
                                   (B + 1) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    // 2. Entry: Fused uint8 -> bf16 (2x/255 - 1) + Patch extract for each image
    for (int32_t b = 0; b < B; ++b) {
        const int32_t p_off = h_cu_patches[b];
        launch_uint8_patch_extract(
            items[b].dev_rgb_ptr,
            d_patches + static_cast<size_t>(p_off) * patch_dim,
            d_pos_x + p_off,
            d_pos_y + p_off,
            items[b].height,
            items[b].width,
            P,
            stream);
    }

    // Patch projection GEMM: [total_patches, P*P*3] @ [D_vis, P*P*3]^T -> [total_patches, D_vis]
    gemm_.gemm_bf16_nt(d_patches, weights_.patch_proj_w, d_residual,
                       total_patches, D_vis, patch_dim, stream);

    // Add 2D lookup pos embeddings + fused Layer-0 Pre-RMSNorm (+ qkv_in_clamp)
    if (n_layers > 0) {
        launch_add_2d_pos_and_prenorm(
            d_residual,
            weights_.pos_tbl_x,
            weights_.pos_tbl_y,
            d_pos_x,
            d_pos_y,
            weights_.layers[0].ln_1_w,
            d_normed,
            total_patches,
            D_vis,
            eps,
            weights_.layers[0].qkv_in_clamp,
            stream);
    }

    // 3. ViT Layers (4 GEMMs + 4 Fused Kernels per layer)
    for (int32_t l = 0; l < n_layers; ++l) {
        const auto& lw = weights_.layers[l];

        // 3a. Merged QKV GEMM
        gemm_.gemm_bf16_nt(d_normed, lw.qkv_w, d_qkv,
                           total_patches, qkv_dim, D_vis, stream);

        // 3b. Fused 5-in-1: Clippable out_clamp + Q/K/V RMSNorm + 2D NeoX RoPE
        launch_qkv_norm_rope_2d(
            d_qkv, lw.q_norm, lw.k_norm, d_pos_x, d_pos_y,
            d_q, d_k, d_v,
            total_patches, H_q, H_kv, head_dim,
            cfg_.vision_rope_theta, eps,
            lw.q_out_clamp, lw.k_out_clamp, lw.v_out_clamp,
            stream);

        // 3c. Variable-length Bidirectional Full FlashAttention (kq_scale = 1.0, window_half = -1)
        launch_varlen_bidirectional_flash_attn(
            d_q, d_k, d_v, d_cu_patches, d_attn_out,
            B, max_patches, H_q, H_kv, head_dim,
            1.0f, -1, lw.o_in_clamp, stream);

        // 3d. Output projection GEMM
        gemm_.gemm_bf16_nt(d_attn_out, lw.o_w, d_sub_out,
                           total_patches, D_vis, H_q * head_dim, stream);

        // 3e. Fused: o_out_clamp + Post-RMSNorm + Residual Add + FFN Pre-RMSNorm + gate_up_in_clamp
        launch_postnorm_res_prenorm_clamp(
            d_sub_out, lw.attn_post_norm_w, d_residual,
            lw.ln_2_w, d_normed,
            total_patches, D_vis, eps,
            lw.o_out_clamp, lw.gate_up_in_clamp, stream);

        // 3f. Merged Gate+Up GEMM
        gemm_.gemm_bf16_nt(d_normed, lw.gate_up_w, d_gate_up,
                           total_patches, 2 * D_ff, D_vis, stream);

        // 3g. Fused GeGLU (+ gate/up out_clamp + down_in_clamp)
        launch_fused_geglu_clamp(
            d_gate_up, d_ffn_mid, total_patches, D_ff,
            lw.gate_out_clamp, lw.up_out_clamp, lw.down_in_clamp, stream);

        // 3h. FFN Down GEMM
        gemm_.gemm_bf16_nt(d_ffn_mid, lw.down_w, d_sub_out,
                           total_patches, D_vis, D_ff, stream);

        // 3i. Fused: down_out_clamp + Post-RMSNorm + Residual Add (+ next layer Pre-RMSNorm if l+1 < L)
        const bool has_next = (l + 1 < n_layers);
        launch_postnorm_res_prenorm_clamp(
            d_sub_out, lw.ff_post_norm_w, d_residual,
            has_next ? weights_.layers[l + 1].ln_1_w : nullptr,
            has_next ? d_normed : nullptr,
            total_patches, D_vis, eps,
            lw.down_out_clamp,
            has_next ? weights_.layers[l + 1].qkv_in_clamp : ClampRange::none(),
            stream);
    }

    // 4. Exit: 10-in-1 Fused 2D AvgPool + *sqrt(D_vis) + std_scale + RMSNorm -> direct Zero-Copy mm_input_proj GEMM
    int32_t pooled_cursor = 0;
    for (int32_t b = 0; b < B; ++b) {
        const int32_t p_off = h_cu_patches[b];
        const int32_t py    = items[b].height / P;
        const int32_t px    = items[b].width  / P;
        const int32_t n_out = items[b].num_out_tokens;

        bf16* img_pooled = d_pooled + static_cast<size_t>(pooled_cursor) * D_vis;
        launch_vision_pool_norm(
            d_residual + static_cast<size_t>(p_off) * D_vis,
            weights_.std_bias,
            weights_.std_scale,
            img_pooled,
            py, px, pool_k, D_vis, eps,
            weights_.mm_proj_in_clamp,
            stream);

        // Zero-Copy direct write into backbone_inp[item.dst_offset .. item.dst_offset + n_out)
        bf16* dst_ptr = backbone_inp + static_cast<size_t>(items[b].dst_offset) * H_backbone;
        gemm_.gemm_bf16_nt(img_pooled, weights_.mm_input_proj_w, dst_ptr,
                           n_out, H_backbone, D_vis, stream);

        if (weights_.mm_proj_out_clamp.enabled) {
            const int64_t tot = static_cast<int64_t>(n_out) * H_backbone;
            clamp_inplace_kernel<<<static_cast<int>((tot + 255) / 256), 256, 0, stream>>>(
                dst_ptr, tot, weights_.mm_proj_out_clamp);
            EG2_CUDA_CHECK(cudaGetLastError());
        }

        pooled_cursor += n_out;
    }
}

void VisionTower::forward_fp8(
    const std::vector<VisionItemDesc>& items,
    bf16*                              backbone_inp,
    GpuArena&                          workspace,
    cudaStream_t                       stream) const {
    if (items.empty()) {
        return;
    }

    const int32_t B          = static_cast<int32_t>(items.size());
    const int32_t P          = cfg_.vision_patch_size;
    const int32_t patch_dim  = P * P * 3;
    const int32_t D_vis      = cfg_.vision_hidden_size;
    const int32_t D_ff       = cfg_.vision_intermediate_dim;
    const int32_t H_q        = cfg_.vision_num_heads;
    const int32_t H_kv       = cfg_.vision_num_kv_heads;
    const int32_t head_dim   = cfg_.vision_head_dim;
    const int32_t qkv_dim    = (H_q + 2 * H_kv) * head_dim;
    const int32_t n_layers   = static_cast<int32_t>(weights_.layers.size());
    const int32_t pool_k     = cfg_.vision_pool_kernel;
    const int32_t H_backbone = cfg_.hidden_size;
    const float   eps        = cfg_.vision_rms_norm_eps;

    std::vector<int32_t> h_cu_patches(B + 1, 0);
    int32_t total_patches = 0;
    int32_t max_patches   = 0;
    int32_t total_pooled  = 0;
    for (int32_t b = 0; b < B; ++b) {
        const int32_t np = (items[b].height / P) * (items[b].width / P);
        total_patches       += np;
        max_patches          = std::max(max_patches, np);
        h_cu_patches[b + 1]  = total_patches;
        total_pooled        += items[b].num_out_tokens;
    }

    const int32_t T_pad     = static_cast<int32_t>(align_up(static_cast<size_t>(total_patches), 16));
    const int32_t max_k_dim = std::max({patch_dim, D_vis, H_q * head_dim, D_ff});

    GpuArena::Scope scope(workspace);

    int32_t*  d_cu_patches = workspace.alloc<int32_t>(B + 1);
    int32_t*  d_pos_x      = workspace.alloc<int32_t>(total_patches);
    int32_t*  d_pos_y      = workspace.alloc<int32_t>(total_patches);
    bf16*     d_patches    = workspace.alloc<bf16>(static_cast<size_t>(total_patches) * patch_dim);
    bf16*     d_residual   = workspace.alloc<bf16>(static_cast<size_t>(T_pad) * D_vis);
    bf16*     d_normed     = workspace.alloc<bf16>(static_cast<size_t>(total_patches) * D_vis);
    bf16*     d_qkv        = workspace.alloc<bf16>(static_cast<size_t>(T_pad) * qkv_dim);
    fp8_e4m3* d_q_fp8      = workspace.alloc<fp8_e4m3>(static_cast<size_t>(total_patches) * H_q * head_dim);
    fp8_e4m3* d_k_fp8      = workspace.alloc<fp8_e4m3>(static_cast<size_t>(total_patches) * H_kv * head_dim);
    fp8_e4m3* d_v_fp8      = workspace.alloc<fp8_e4m3>(static_cast<size_t>(total_patches) * H_kv * head_dim);
    float*    d_q_scale    = workspace.alloc<float>(static_cast<size_t>(total_patches) * H_q);
    float*    d_k_scale    = workspace.alloc<float>(static_cast<size_t>(total_patches) * H_kv);
    float*    d_v_scale    = workspace.alloc<float>(static_cast<size_t>(total_patches) * H_kv);
    bf16*     d_attn_out   = workspace.alloc<bf16>(static_cast<size_t>(total_patches) * H_q * head_dim);
    bf16*     d_sub_out    = workspace.alloc<bf16>(static_cast<size_t>(T_pad) * D_vis);
    bf16*     d_gate_up    = workspace.alloc<bf16>(static_cast<size_t>(T_pad) * (2 * D_ff));
    bf16*     d_ffn_mid    = workspace.alloc<bf16>(static_cast<size_t>(total_patches) * D_ff);
    bf16*     d_pooled     = workspace.alloc<bf16>(static_cast<size_t>(total_pooled) * D_vis);

    fp8_e4m3* d_act_fp8    = workspace.alloc<fp8_e4m3>(static_cast<size_t>(T_pad) * max_k_dim);
    float*    d_act_scale  = workspace.alloc<float>(1);
    float*    d_absmax_tmp = workspace.alloc<float>(kFp8AbsmaxScratchFloats);

    auto run_fp8_linear = [&](const bf16* A_bf16, const Fp8Weight& W, bf16* C_bf16,
                              int32_t N, int32_t K) {
        launch_quantize_bf16_to_fp8_dynamic(
            A_bf16, d_act_fp8, d_act_scale, d_absmax_tmp, total_patches, T_pad, K, stream);
        gemm_.gemm_fp8_nt(d_act_fp8, d_act_scale, W.data, W.scale, C_bf16, T_pad, N, K, stream);
    };

    EG2_CUDA_CHECK(cudaMemcpyAsync(d_cu_patches, h_cu_patches.data(),
                                   (B + 1) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    for (int32_t b = 0; b < B; ++b) {
        const int32_t p_off = h_cu_patches[b];
        launch_uint8_patch_extract(
            items[b].dev_rgb_ptr,
            d_patches + static_cast<size_t>(p_off) * patch_dim,
            d_pos_x + p_off,
            d_pos_y + p_off,
            items[b].height,
            items[b].width,
            P,
            stream);
    }

    if (weights_.patch_proj_fp8.data != nullptr && (patch_dim % 16) == 0) {
        run_fp8_linear(d_patches, weights_.patch_proj_fp8, d_residual, D_vis, patch_dim);
    } else {
        gemm_.gemm_bf16_nt(d_patches, weights_.patch_proj_w, d_residual,
                           total_patches, D_vis, patch_dim, stream);
    }

    if (n_layers > 0) {
        launch_add_2d_pos_and_prenorm(
            d_residual,
            weights_.pos_tbl_x,
            weights_.pos_tbl_y,
            d_pos_x,
            d_pos_y,
            weights_.layers[0].ln_1_w,
            d_normed,
            total_patches,
            D_vis,
            eps,
            weights_.layers[0].qkv_in_clamp,
            stream);
    }

    // Full Blackwell FP8 ViT Layers: FP8 W8A8 GEMMs + 2D RoPE FP8 + m16n8k32 FlashAttention!
    for (int32_t l = 0; l < n_layers; ++l) {
        const auto& lw = weights_.layers[l];

        run_fp8_linear(d_normed, lw.qkv_fp8, d_qkv, qkv_dim, D_vis);
        launch_qkv_norm_rope_2d_fp8(
            d_qkv, lw.q_norm, lw.k_norm, d_pos_x, d_pos_y,
            d_q_fp8, d_k_fp8, d_v_fp8, d_q_scale, d_k_scale, d_v_scale,
            total_patches, H_q, H_kv, head_dim,
            cfg_.vision_rope_theta, eps,
            lw.q_out_clamp, lw.k_out_clamp, lw.v_out_clamp,
            stream);
        launch_varlen_bidirectional_flash_attn_fp8(
            d_q_fp8, d_k_fp8, d_v_fp8, d_q_scale, d_k_scale, d_v_scale,
            d_cu_patches, d_attn_out,
            B, max_patches, H_q, H_kv, head_dim,
            1.0f, -1, lw.o_in_clamp, stream);
        run_fp8_linear(d_attn_out, lw.o_fp8, d_sub_out, D_vis, H_q * head_dim);
        launch_postnorm_res_prenorm_clamp(
            d_sub_out, lw.attn_post_norm_w, d_residual,
            lw.ln_2_w, d_normed,
            total_patches, D_vis, eps,
            lw.o_out_clamp, lw.gate_up_in_clamp, stream);

        run_fp8_linear(d_normed, lw.gate_up_fp8, d_gate_up, 2 * D_ff, D_vis);
        launch_fused_geglu_clamp(
            d_gate_up, d_ffn_mid, total_patches, D_ff,
            lw.gate_out_clamp, lw.up_out_clamp, lw.down_in_clamp, stream);
        run_fp8_linear(d_ffn_mid, lw.down_fp8, d_sub_out, D_vis, D_ff);

        const bool has_next = (l + 1 < n_layers);
        launch_postnorm_res_prenorm_clamp(
            d_sub_out, lw.ff_post_norm_w, d_residual,
            has_next ? weights_.layers[l + 1].ln_1_w : nullptr,
            has_next ? d_normed : nullptr,
            total_patches, D_vis, eps,
            lw.down_out_clamp,
            has_next ? weights_.layers[l + 1].qkv_in_clamp : ClampRange::none(),
            stream);
    }

    // Exit Pooler + Zero-Copy mm_input_proj (kept BF16 for maximal cross-modal alignment fidelity)
    int32_t pooled_cursor = 0;
    for (int32_t b = 0; b < B; ++b) {
        const int32_t p_off = h_cu_patches[b];
        const int32_t py    = items[b].height / P;
        const int32_t px    = items[b].width  / P;
        const int32_t n_out = items[b].num_out_tokens;

        bf16* img_pooled = d_pooled + static_cast<size_t>(pooled_cursor) * D_vis;
        launch_vision_pool_norm(
            d_residual + static_cast<size_t>(p_off) * D_vis,
            weights_.std_bias,
            weights_.std_scale,
            img_pooled,
            py, px, pool_k, D_vis, eps,
            weights_.mm_proj_in_clamp,
            stream);

        bf16* dst_ptr = backbone_inp + static_cast<size_t>(items[b].dst_offset) * H_backbone;
        gemm_.gemm_bf16_nt(img_pooled, weights_.mm_input_proj_w, dst_ptr,
                           n_out, H_backbone, D_vis, stream);

        if (weights_.mm_proj_out_clamp.enabled) {
            const int64_t tot = static_cast<int64_t>(n_out) * H_backbone;
            clamp_inplace_kernel<<<static_cast<int>((tot + 255) / 256), 256, 0, stream>>>(
                dst_ptr, tot, weights_.mm_proj_out_clamp);
            EG2_CUDA_CHECK(cudaGetLastError());
        }
        pooled_cursor += n_out;
    }
}

} // namespace eg2
