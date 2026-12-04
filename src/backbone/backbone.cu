#include "eg2/backbone/backbone.hpp"

#include "eg2/ops/attention.hpp"
#include "eg2/ops/norm_act.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace eg2 {

namespace {

__device__ __forceinline__ float gelu_tanh_approx(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff       = 0.044715f;
    return 0.5f * x * (1.0f + tanhf(kSqrt2OverPi * (x + kCoeff * x * x * x)));
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float group8_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    return v;
}

__device__ __forceinline__ uint32_t pack_f4_e4m3_u32(float f0, float f1, float f2, float f3) {
    __nv_fp8x2_e4m3 lo(make_float2(f0, f1));
    __nv_fp8x2_e4m3 hi(make_float2(f2, f3));
    return static_cast<uint32_t>(lo.__x) | (static_cast<uint32_t>(hi.__x) << 16);
}

template <int kThreads>
__device__ __forceinline__ float block_reduce_sum(float val) {
    constexpr int kWarps = kThreads / 32;
    __shared__ float smem[kWarps];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;

    val = warp_sum(val);
    if (lane == 0) smem[wid] = val;
    __syncthreads();

    val = (threadIdx.x < kWarps) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) val = warp_sum(val);
    if (threadIdx.x == 0) smem[0] = val;
    __syncthreads();
    return smem[0];
}

// Missing Op #1: Fused * (1/sqrt(D)) -> RMSNorm(d_ple) -> Transpose [T, L, d_ple] -> [L, T, d_ple].
// Grid: (T, L), Block: 32 threads (1 Warp per (token, layer)).
__global__ void ple_norm_transpose_kernel(
    const bf16* __restrict__ ple_raw,
    const bf16* __restrict__ norm_w,
    bf16*       __restrict__ inp_per_layer,
    int32_t                  total_tokens,
    int32_t                  num_layers,
    int32_t                  ple_dim,
    float                    inv_sqrt_d,
    float                    eps) {

    const int tok   = blockIdx.x;
    const int layer = blockIdx.y;
    const int lane  = threadIdx.x;

    const bf16* src = ple_raw + (static_cast<int64_t>(tok) * num_layers + layer) * ple_dim;
    bf16*       dst = inp_per_layer + (static_cast<int64_t>(layer) * total_tokens + tok) * ple_dim;

    float sq = 0.0f;
    for (int d = lane; d < ple_dim; d += 32) {
        float v = __bfloat162float(src[d]) * inv_sqrt_d;
        sq += v * v;
    }
    const float rsqrt = rsqrtf(warp_sum(sq) / static_cast<float>(ple_dim) + eps);

    for (int d = lane; d < ple_dim; d += 32) {
        float v = __bfloat162float(src[d]) * inv_sqrt_d * rsqrt;
        if (norm_w != nullptr) {
            v *= __bfloat162float(norm_w[d]);
        }
        dst[d] = __float2bfloat16_rn(v);
    }
}

// Copy batch.hidden_states -> residual AND compute Layer-0 Pre-RMSNorm in 1 single VRAM pass.
template <int kThreads>
__global__ void copy_and_prenorm_kernel(
    const bf16* __restrict__ inp,
    const bf16* __restrict__ w_pre,
    bf16*       __restrict__ residual_out,
    bf16*       __restrict__ normed_out,
    int32_t                  dim,
    float                    eps) {

    const int row = blockIdx.x;
    const bf16* s_row = inp + static_cast<int64_t>(row) * dim;
    bf16*       r_row = residual_out + static_cast<int64_t>(row) * dim;
    bf16*       n_row = normed_out + static_cast<int64_t>(row) * dim;

    float sq = 0.0f;
    for (int d = threadIdx.x; d < dim; d += kThreads) {
        bf16 vb = s_row[d];
        r_row[d] = vb;
        float v = __bfloat162float(vb);
        sq += v * v;
    }
    const float rsqrt = rsqrtf(block_reduce_sum<kThreads>(sq) / static_cast<float>(dim) + eps);

    for (int d = threadIdx.x; d < dim; d += kThreads) {
        float v = __bfloat162float(s_row[d]) * rsqrt;
        if (w_pre != nullptr) {
            v *= __bfloat162float(w_pre[d]);
        }
        n_row[d] = __float2bfloat16_rn(v);
    }
}

// Register-resident vectorized Copy -> Residual + Layer-0 Pre-RMSNorm -> MXFP8 (0-SMEM!).
template <int kThreads>
__global__ void copy_and_prenorm_mxfp8_vec4_kernel(
    const bf16* __restrict__ inp,
    const bf16* __restrict__ w_pre,
    bf16*       __restrict__ residual_out,
    fp8_e4m3*   __restrict__ fp8_out,
    uint8_t*    __restrict__ sf_out,
    int32_t                  rows,
    int32_t                  dim,
    int32_t                  k_tiles,
    float                    eps) {

    const int row = blockIdx.x;
    const int col = threadIdx.x * 4;
    const int kb  = threadIdx.x >> 3;
    const int t8  = threadIdx.x & 7;
    const int64_t off = static_cast<int64_t>(row) * dim + col;

    if (row >= rows) {
        *reinterpret_cast<uint32_t*>(fp8_out + off) = 0u;
        if (t8 == 0) sf_out[mxfp8_sf_offset(row, kb, k_tiles)] = 127u;
        return;
    }

    const uint2 raw = *reinterpret_cast<const uint2*>(inp + off);
    *reinterpret_cast<uint2*>(residual_out + off) = raw;

    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float2 f01 = __bfloat1622float2(p[0]);
    float2 f23 = __bfloat1622float2(p[1]);

    float sq = (f01.x * f01.x + f01.y * f01.y) + (f23.x * f23.x + f23.y * f23.y);
    const float rsqrt = rsqrtf(block_reduce_sum<kThreads>(sq) / static_cast<float>(dim) + eps);

    if (w_pre != nullptr) {
        const uint2 raw_w = *reinterpret_cast<const uint2*>(w_pre + col);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&raw_w);
        float2 w01 = __bfloat1622float2(wp[0]);
        float2 w23 = __bfloat1622float2(wp[1]);
        f01.x *= rsqrt * w01.x; f01.y *= rsqrt * w01.y;
        f23.x *= rsqrt * w23.x; f23.y *= rsqrt * w23.y;
    } else {
        f01.x *= rsqrt; f01.y *= rsqrt;
        f23.x *= rsqrt; f23.y *= rsqrt;
    }

    const float local_max = fmaxf(fmaxf(fabsf(f01.x), fabsf(f01.y)), fmaxf(fabsf(f23.x), fabsf(f23.y)));
    const uint8_t e       = mxfp8_amax_to_ue8m0(group8_max(local_max));
    const float   inv_s   = mxfp8_ue8m0_to_inv_scale(e);

    *reinterpret_cast<uint32_t*>(fp8_out + off) =
        pack_f4_e4m3_u32(f01.x * inv_s, f01.y * inv_s, f23.x * inv_s, f23.y * inv_s);
    if (t8 == 0) {
        sf_out[mxfp8_sf_offset(row, kb, k_tiles)] = e;
    }
}

// Vectorized 64-bit uint2 Fused GELU_tanh(ple_gate) * inp_this_layer -> Blackwell MXFP8!
__global__ void fused_gelu_mul_ple_mxfp8_vec4_kernel(
    const bf16* __restrict__ ple_gate,
    const bf16* __restrict__ inp_this_layer,
    fp8_e4m3*   __restrict__ out_fp8,
    uint8_t*    __restrict__ out_sf,
    int32_t                  rows,
    int32_t                  padded_rows,
    int32_t                  ple_dim,
    int32_t                  k_blks,
    int32_t                  k_tiles) {

    const int32_t g8_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 3;
    const int32_t t8        = threadIdx.x & 7;
    if (g8_global >= padded_rows * k_blks) return;

    const int32_t r   = g8_global / k_blks;
    const int32_t kb  = g8_global - r * k_blks;
    const int32_t col = kb * 32 + t8 * 4;
    const int64_t off = static_cast<int64_t>(r) * ple_dim + col;

    if (r >= rows) {
        *reinterpret_cast<uint32_t*>(out_fp8 + off) = 0u;
        if (t8 == 0) out_sf[mxfp8_sf_offset(r, kb, k_tiles)] = 127u;
        return;
    }

    const uint2 raw_g = *reinterpret_cast<const uint2*>(ple_gate + off);
    const uint2 raw_p = *reinterpret_cast<const uint2*>(inp_this_layer + off);
    const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&raw_g);
    const __nv_bfloat162* pp = reinterpret_cast<const __nv_bfloat162*>(&raw_p);
    const float2 g01 = __bfloat1622float2(gp[0]), g23 = __bfloat1622float2(gp[1]);
    const float2 p01 = __bfloat1622float2(pp[0]), p23 = __bfloat1622float2(pp[1]);

    const float y0 = gelu_tanh_approx(g01.x) * p01.x;
    const float y1 = gelu_tanh_approx(g01.y) * p01.y;
    const float y2 = gelu_tanh_approx(g23.x) * p23.x;
    const float y3 = gelu_tanh_approx(g23.y) * p23.y;

    const float local_max = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
    const uint8_t e       = mxfp8_amax_to_ue8m0(group8_max(local_max));
    const float   inv_s   = mxfp8_ue8m0_to_inv_scale(e);

    *reinterpret_cast<uint32_t*>(out_fp8 + off) =
        pack_f4_e4m3_u32(y0 * inv_s, y1 * inv_s, y2 * inv_s, y3 * inv_s);
    if (t8 == 0) {
        out_sf[mxfp8_sf_offset(r, kb, k_tiles)] = e;
    }
}

// Missing Op #3a: Fused GELU_tanh(ple_gate) * inp_this_layer.
__global__ void fused_gelu_mul_ple_kernel(
    const bf16* __restrict__ ple_gate,
    const bf16* __restrict__ inp_this_layer,
    bf16*       __restrict__ out,
    int64_t                  total) {

    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const float g = __bfloat162float(ple_gate[idx]);
    const float p = __bfloat162float(inp_this_layer[idx]);
    out[idx] = __float2bfloat16_rn(gelu_tanh_approx(g) * p);
}

// Missing Op #4a: Per-token output_norm + per-request Mean Pooling in 1 kernel (zero [T, D] norm write!).
// Grid: batch_size, Block: 256 threads.
template <int kThreads>
__global__ void output_norm_mean_pool_kernel(
    const bf16*    __restrict__ hidden,
    const bf16*    __restrict__ output_norm_w,
    const int32_t* __restrict__ cu_seqlens,
    bf16*          __restrict__ pooled_out,
    int32_t                     dim,
    float                       eps) {

    extern __shared__ float s_acc[]; // [dim] FP32 mean accumulator
    const int b = blockIdx.x;
    const int seq_start = cu_seqlens[b];
    const int seq_end   = cu_seqlens[b + 1];
    const int seq_len   = seq_end - seq_start;

    for (int d = threadIdx.x; d < dim; d += kThreads) {
        s_acc[d] = 0.0f;
    }
    __syncthreads();

    for (int t = seq_start; t < seq_end; ++t) {
        const bf16* row = hidden + static_cast<int64_t>(t) * dim;
        float sq = 0.0f;
        for (int d = threadIdx.x; d < dim; d += kThreads) {
            float v = __bfloat162float(row[d]);
            sq += v * v;
        }
        const float rsqrt = rsqrtf(block_reduce_sum<kThreads>(sq) / static_cast<float>(dim) + eps);
        for (int d = threadIdx.x; d < dim; d += kThreads) {
            float v = __bfloat162float(row[d]) * rsqrt;
            if (output_norm_w != nullptr) {
                v *= __bfloat162float(output_norm_w[d]);
            }
            s_acc[d] += v;
        }
        __syncthreads();
    }

    const float inv_len = (seq_len > 0) ? (1.0f / static_cast<float>(seq_len)) : 0.0f;
    bf16* dst = pooled_out + static_cast<int64_t>(b) * dim;
    for (int d = threadIdx.x; d < dim; d += kThreads) {
        dst[d] = __float2bfloat16_rn(s_acc[d] * inv_len);
    }
}

// Missing Op #4b: Matryoshka truncation + FP32 L2 Normalization.
template <int kThreads>
__global__ void l2_norm_mrl_kernel(
    const bf16* __restrict__ proj_out,
    float*      __restrict__ emb_out,
    int32_t                  output_dim,
    int32_t                  mrl_dim) {

    const int b = blockIdx.x;
    const bf16* src = proj_out + static_cast<int64_t>(b) * output_dim;
    float*      dst = emb_out  + static_cast<int64_t>(b) * mrl_dim;

    float sq = 0.0f;
    for (int d = threadIdx.x; d < mrl_dim; d += kThreads) {
        float v = __bfloat162float(src[d]);
        sq += v * v;
    }
    const float norm = sqrtf(block_reduce_sum<kThreads>(sq));
    const float inv  = 1.0f / fmaxf(norm, 1e-12f);

    for (int d = threadIdx.x; d < mrl_dim; d += kThreads) {
        dst[d] = __bfloat162float(src[d]) * inv;
    }
}

} // namespace

void launch_ple_norm_transpose(
    const bf16*  ple_raw,
    const bf16*  ple_proj_norm_w,
    bf16*        inp_per_layer,
    int32_t      total_tokens,
    int32_t      num_layers,
    int32_t      ple_dim,
    float        inv_sqrt_d,
    float        eps,
    cudaStream_t stream) {
    if (total_tokens <= 0 || num_layers <= 0 || ple_dim <= 0) return;
    dim3 grid(total_tokens, num_layers);
    ple_norm_transpose_kernel<<<grid, 32, 0, stream>>>(
        ple_raw, ple_proj_norm_w, inp_per_layer,
        total_tokens, num_layers, ple_dim, inv_sqrt_d, eps);
    EG2_CUDA_CHECK(cudaGetLastError());
}

void launch_fused_gelu_mul_ple(
    const bf16*  ple_gate,
    const bf16*  inp_this_layer,
    bf16*        out,
    int32_t      total_tokens,
    int32_t      ple_dim,
    cudaStream_t stream) {
    if (total_tokens <= 0 || ple_dim <= 0) return;
    const int64_t total  = static_cast<int64_t>(total_tokens) * ple_dim;
    constexpr int kBlock = 256;
    fused_gelu_mul_ple_kernel<<<static_cast<int>((total + kBlock - 1) / kBlock), kBlock, 0, stream>>>(
        ple_gate, inp_this_layer, out, total);
    EG2_CUDA_CHECK(cudaGetLastError());
}

void launch_output_norm_mean_pool(
    const bf16*    hidden,
    const bf16*    output_norm_w,
    const int32_t* cu_seqlens,
    bf16*          pooled_out,
    int32_t        batch_size,
    int32_t        dim,
    float          eps,
    cudaStream_t   stream) {
    if (batch_size <= 0 || dim <= 0) return;
    constexpr int kThreads = 256;
    const size_t  smem     = static_cast<size_t>(dim) * sizeof(float);
    output_norm_mean_pool_kernel<kThreads><<<batch_size, kThreads, smem, stream>>>(
        hidden, output_norm_w, cu_seqlens, pooled_out, dim, eps);
    EG2_CUDA_CHECK(cudaGetLastError());
}

void launch_l2_norm_mrl(
    const bf16*  proj_out,
    float*       emb_out,
    int32_t      batch_size,
    int32_t      output_dim,
    int32_t      mrl_dim,
    cudaStream_t stream) {
    if (batch_size <= 0 || mrl_dim <= 0) return;
    if (mrl_dim > output_dim) {
        throw std::invalid_argument("mrl_dim cannot exceed output_dim");
    }
    constexpr int kThreads = 256;
    l2_norm_mrl_kernel<kThreads><<<batch_size, kThreads, 0, stream>>>(
        proj_out, emb_out, output_dim, mrl_dim);
    EG2_CUDA_CHECK(cudaGetLastError());
}

void Backbone::forward(
    const PackedBatchView& batch,
    float*                 emb_out,
    int32_t                mrl_dim,
    GpuArena&              workspace,
    cudaStream_t           stream) const {
    if (batch.batch_size <= 0 || batch.total_tokens <= 0) {
        return;
    }

    const int32_t B          = batch.batch_size;
    const int32_t T          = batch.total_tokens;
    const int32_t D          = cfg_.hidden_size;
    const int32_t D_ff       = cfg_.intermediate_dim;
    const int32_t D_ple      = cfg_.ple_dim;
    const int32_t D_out      = cfg_.output_dim;
    const int32_t n_layers   = static_cast<int32_t>(weights_.layers.size());
    const float   eps        = cfg_.rms_norm_eps;
    const float   inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(D));

    const int32_t max_q_dim   = std::max(cfg_.swa_num_heads * cfg_.swa_head_dim,
                                         cfg_.global_num_heads * cfg_.global_head_dim);
    const int32_t max_kv_dim  = std::max(cfg_.swa_num_kv_heads * cfg_.swa_head_dim,
                                         cfg_.global_num_kv_heads * cfg_.global_head_dim);
    const int32_t max_qkv_dim = max_q_dim + 2 * max_kv_dim;

    GpuArena::Scope scope(workspace);

    bf16* d_ple_raw       = workspace.alloc<bf16>(static_cast<size_t>(T) * n_layers * D_ple);
    bf16* d_inp_per_layer = workspace.alloc<bf16>(static_cast<size_t>(n_layers) * T * D_ple);
    bf16* d_residual      = workspace.alloc<bf16>(static_cast<size_t>(T) * D);
    bf16* d_normed        = workspace.alloc<bf16>(static_cast<size_t>(T) * D);
    bf16* d_qkv           = workspace.alloc<bf16>(static_cast<size_t>(T) * max_qkv_dim);
    bf16* d_q             = workspace.alloc<bf16>(static_cast<size_t>(T) * max_q_dim);
    bf16* d_k             = workspace.alloc<bf16>(static_cast<size_t>(T) * max_kv_dim);
    bf16* d_v             = workspace.alloc<bf16>(static_cast<size_t>(T) * max_kv_dim);
    bf16* d_attn_out      = workspace.alloc<bf16>(static_cast<size_t>(T) * max_q_dim);
    bf16* d_sub_out       = workspace.alloc<bf16>(static_cast<size_t>(T) * D);
    bf16* d_gate_up       = workspace.alloc<bf16>(static_cast<size_t>(T) * (2 * D_ff));
    bf16* d_ffn_mid       = workspace.alloc<bf16>(static_cast<size_t>(T) * D_ff);
    bf16* d_ple_gate      = workspace.alloc<bf16>(static_cast<size_t>(T) * D_ple);
    bf16* d_pooled        = workspace.alloc<bf16>(static_cast<size_t>(B) * D);
    bf16* d_proj_out      = workspace.alloc<bf16>(static_cast<size_t>(B) * D_out);

    // 1. Global PLE Precompute (runs ONCE for all 24 layers!)
    gemm_.gemm_bf16_nt(batch.hidden_states, weights_.per_layer_model_proj_w, d_ple_raw,
                       T, n_layers * D_ple, D, stream);
    launch_ple_norm_transpose(d_ple_raw, weights_.per_layer_proj_norm_w, d_inp_per_layer,
                              T, n_layers, D_ple, inv_sqrt_d, eps, stream);

    // Copy input -> d_residual & compute Layer-0 Pre-RMSNorm in 1 pass (keeps batch.hidden_states immutable!)
    if (n_layers > 0) {
        constexpr int kThreads = 256;
        copy_and_prenorm_kernel<kThreads><<<T, kThreads, 0, stream>>>(
            batch.hidden_states, weights_.layers[0].attn_norm_w, d_residual, d_normed, D, eps);
        EG2_CUDA_CHECK(cudaGetLastError());
    }

    // 2. 24-Layer Bidirectional Backbone (5:1 Symmetric SWA + Global MQA + PLE + out_scale)
    for (int32_t l = 0; l < n_layers; ++l) {
        const auto& lw     = weights_.layers[l];
        const bool  is_swa = cfg_.is_swa_layer(l);

        const int32_t H_q      = is_swa ? cfg_.swa_num_heads    : cfg_.global_num_heads;
        const int32_t H_kv     = is_swa ? cfg_.swa_num_kv_heads : cfg_.global_num_kv_heads;
        const int32_t d_head   = is_swa ? cfg_.swa_head_dim     : cfg_.global_head_dim;
        const float   theta    = is_swa ? cfg_.rope_theta_swa   : cfg_.rope_theta_global;
        const int32_t win_half = is_swa ? (cfg_.swa_window / 2) : -1;
        const int32_t qkv_dim  = (H_q + 2 * H_kv) * d_head;

        // 2a. Bidirectional Self-Attention
        gemm_.gemm_bf16_nt(d_normed, lw.qkv_w, d_qkv, T, qkv_dim, D, stream);
        launch_qkv_norm_rope_1d(d_qkv, lw.q_norm_w, lw.k_norm_w, batch.pos_ids,
                                d_q, d_k, d_v, T, H_q, H_kv, d_head, theta, eps, stream);
        launch_varlen_bidirectional_flash_attn(
            d_q, d_k, d_v, batch.cu_seqlens, d_attn_out,
            B, batch.max_seqlen, H_q, H_kv, d_head,
            1.0f, win_half, ClampRange::none(), stream);
        gemm_.gemm_bf16_nt(d_attn_out, lw.o_w, d_sub_out, T, D, H_q * d_head, stream);
        launch_postnorm_res_prenorm_clamp(
            d_sub_out, lw.attn_post_norm_w, d_residual,
            lw.ffn_norm_w, d_normed,
            T, D, eps, ClampRange::none(), ClampRange::none(), stream);

        // 2b. GeGLU FFN (PLE reads residual directly -> next_pre_out = nullptr!)
        gemm_.gemm_bf16_nt(d_normed, lw.gate_up_w, d_gate_up, T, 2 * D_ff, D, stream);
        launch_fused_geglu_clamp(d_gate_up, d_ffn_mid, T, D_ff,
                                 ClampRange::none(), ClampRange::none(), ClampRange::none(), stream);
        gemm_.gemm_bf16_nt(d_ffn_mid, lw.down_w, d_sub_out, T, D, D_ff, stream);
        launch_postnorm_res_prenorm_clamp(
            d_sub_out, lw.ffn_post_norm_w, d_residual,
            nullptr, nullptr,
            T, D, eps, ClampRange::none(), ClampRange::none(), stream);

        // 2c + 2d. PLE Per-Layer Injection + Layer out_scale (+ Next Layer attn_norm in 1 kernel!)
        gemm_.gemm_bf16_nt(d_residual, lw.ple_gate_w, d_ple_gate, T, D_ple, D, stream);
        const bf16* inp_this_layer = d_inp_per_layer + static_cast<size_t>(l) * T * D_ple;
        launch_fused_gelu_mul_ple(d_ple_gate, inp_this_layer, d_ple_gate, T, D_ple, stream);
        gemm_.gemm_bf16_nt(d_ple_gate, lw.ple_proj_w, d_sub_out, T, D, D_ple, stream);

        const bool has_next = (l + 1 < n_layers);
        launch_postnorm_res_prenorm_clamp(
            d_sub_out, lw.ple_post_norm_w, d_residual,
            has_next ? weights_.layers[l + 1].attn_norm_w : nullptr,
            has_next ? d_normed : nullptr,
            T, D, eps, ClampRange::none(), ClampRange::none(), stream,
            1.0f, nullptr, nullptr, lw.out_scale);
    }

    // 3. Output Head: Fused OutputNorm + MeanPool ([T, 512] -> [B, 512]) -> OutputProj ([B, 768]) -> L2 Norm (MRL)
    launch_output_norm_mean_pool(d_residual, weights_.output_norm_w, batch.cu_seqlens,
                                 d_pooled, B, D, eps, stream);
    gemm_.gemm_bf16_nt(d_pooled, weights_.output_proj_w, d_proj_out, B, D_out, D, stream);
    launch_l2_norm_mrl(d_proj_out, emb_out, B, D_out, mrl_dim, stream);
}

void Backbone::forward_fp8(
    const PackedBatchView& batch,
    float*                 emb_out,
    int32_t                mrl_dim,
    GpuArena&              workspace,
    cudaStream_t           stream) const {
    if (batch.batch_size <= 0 || batch.total_tokens <= 0) {
        return;
    }

    const int32_t B          = batch.batch_size;
    const int32_t T          = batch.total_tokens;
    const int32_t T_pad      = static_cast<int32_t>(align_up(static_cast<size_t>(T), 16));
    const int32_t D          = cfg_.hidden_size;
    const int32_t D_ff       = cfg_.intermediate_dim;
    const int32_t D_ple      = cfg_.ple_dim;
    const int32_t D_out      = cfg_.output_dim;
    const int32_t n_layers   = static_cast<int32_t>(weights_.layers.size());
    const float   eps        = cfg_.rms_norm_eps;
    const float   inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(D));

    const int32_t max_q_dim   = std::max(cfg_.swa_num_heads * cfg_.swa_head_dim,
                                         cfg_.global_num_heads * cfg_.global_head_dim);
    const int32_t max_kv_dim  = std::max(cfg_.swa_num_kv_heads * cfg_.swa_head_dim,
                                         cfg_.global_num_kv_heads * cfg_.global_head_dim);
    const int32_t max_qkv_dim = max_q_dim + 2 * max_kv_dim;
    const int32_t max_k_dim   = std::max({D, max_q_dim, D_ff, D_ple});

    GpuArena::Scope scope(workspace);

    const int32_t max_q_heads  = std::max(cfg_.swa_num_heads, cfg_.global_num_heads);
    const int32_t max_kv_heads = std::max(cfg_.swa_num_kv_heads, cfg_.global_num_kv_heads);

    bf16*     d_ple_raw       = workspace.alloc<bf16>(static_cast<size_t>(T_pad) * n_layers * D_ple);
    bf16*     d_inp_per_layer = workspace.alloc<bf16>(static_cast<size_t>(n_layers) * T * D_ple);
    bf16*     d_residual      = workspace.alloc<bf16>(static_cast<size_t>(T) * D);
    bf16*     d_normed        = workspace.alloc<bf16>(static_cast<size_t>(T) * D);
    bf16*     d_qkv           = workspace.alloc<bf16>(static_cast<size_t>(T_pad) * max_qkv_dim);
    fp8_e4m3* d_q_fp8         = workspace.alloc<fp8_e4m3>(static_cast<size_t>(T) * max_q_dim);
    fp8_e4m3* d_k_fp8         = workspace.alloc<fp8_e4m3>(static_cast<size_t>(T) * max_kv_dim);
    fp8_e4m3* d_v_fp8         = workspace.alloc<fp8_e4m3>(static_cast<size_t>(T) * max_kv_dim);
    float*    d_q_scale       = workspace.alloc<float>(static_cast<size_t>(T) * max_q_heads);
    float*    d_k_scale       = workspace.alloc<float>(static_cast<size_t>(T) * max_kv_heads);
    float*    d_v_scale       = workspace.alloc<float>(static_cast<size_t>(T) * max_kv_heads);
    bf16*     d_attn_out      = workspace.alloc<bf16>(static_cast<size_t>(T) * max_q_dim);
    bf16*     d_sub_out       = workspace.alloc<bf16>(static_cast<size_t>(T_pad) * D);
    bf16*     d_gate_up       = workspace.alloc<bf16>(static_cast<size_t>(T_pad) * (2 * D_ff));
    bf16*     d_ffn_mid       = workspace.alloc<bf16>(static_cast<size_t>(T) * D_ff);
    bf16*     d_ple_gate      = workspace.alloc<bf16>(static_cast<size_t>(T_pad) * D_ple);
    bf16*     d_pooled        = workspace.alloc<bf16>(static_cast<size_t>(B) * D);
    bf16*     d_proj_out      = workspace.alloc<bf16>(static_cast<size_t>(B) * D_out);

    // Shared FP8 dynamic activation scratch (1 byte/elem!) + scale + 32-float partial absmax buffer
    fp8_e4m3* d_act_fp8       = workspace.alloc<fp8_e4m3>(static_cast<size_t>(T_pad) * max_k_dim);
    float*    d_act_scale     = workspace.alloc<float>(1);
    float*    d_absmax_tmp    = workspace.alloc<float>(kFp8AbsmaxScratchFloats);

    auto run_fp8_linear = [&](const bf16* A_bf16, const Fp8Weight& W, bf16* C_bf16,
                              int32_t N, int32_t K) {
        launch_quantize_bf16_to_fp8_dynamic(
            A_bf16, d_act_fp8, d_act_scale, d_absmax_tmp, T, T_pad, K, stream);
        gemm_.gemm_fp8_nt(d_act_fp8, d_act_scale, W.data, W.scale, C_bf16, T_pad, N, K, stream);
    };

    // 1. Global PLE Precompute in FP8
    run_fp8_linear(batch.hidden_states, weights_.per_layer_model_proj_fp8,
                   d_ple_raw, n_layers * D_ple, D);
    launch_ple_norm_transpose(d_ple_raw, weights_.per_layer_proj_norm_w, d_inp_per_layer,
                              T, n_layers, D_ple, inv_sqrt_d, eps, stream);

    if (n_layers > 0) {
        constexpr int kThreads = 256;
        copy_and_prenorm_kernel<kThreads><<<T, kThreads, 0, stream>>>(
            batch.hidden_states, weights_.layers[0].attn_norm_w, d_residual, d_normed, D, eps);
        EG2_CUDA_CHECK(cudaGetLastError());
    }

    // 2. 24-Layer Bidirectional Backbone (ALL 6 linear projections/layer on FP8 Tensor Cores!)
    for (int32_t l = 0; l < n_layers; ++l) {
        const auto& lw     = weights_.layers[l];
        const bool  is_swa = cfg_.is_swa_layer(l);

        const int32_t H_q      = is_swa ? cfg_.swa_num_heads    : cfg_.global_num_heads;
        const int32_t H_kv     = is_swa ? cfg_.swa_num_kv_heads : cfg_.global_num_kv_heads;
        const int32_t d_head   = is_swa ? cfg_.swa_head_dim     : cfg_.global_head_dim;
        const float   theta    = is_swa ? cfg_.rope_theta_swa   : cfg_.rope_theta_global;
        const int32_t win_half = is_swa ? (cfg_.swa_window / 2) : -1;
        const int32_t qkv_dim  = (H_q + 2 * H_kv) * d_head;

        // 2a. Bidirectional Self-Attention (100% Blackwell FP8 E4M3: QKV GEMM + QKV-Norm-RoPE-FP8 + m16n8k32 FlashAttn + O GEMM!)
        run_fp8_linear(d_normed, lw.qkv_fp8, d_qkv, qkv_dim, D);
        launch_qkv_norm_rope_1d_fp8(
            d_qkv, lw.q_norm_w, lw.k_norm_w, batch.pos_ids,
            d_q_fp8, d_k_fp8, d_v_fp8, d_q_scale, d_k_scale, d_v_scale,
            T, H_q, H_kv, d_head, theta, eps, stream);
        launch_varlen_bidirectional_flash_attn_fp8(
            d_q_fp8, d_k_fp8, d_v_fp8, d_q_scale, d_k_scale, d_v_scale,
            batch.cu_seqlens, d_attn_out,
            B, batch.max_seqlen, H_q, H_kv, d_head,
            1.0f, win_half, ClampRange::none(), stream);
        run_fp8_linear(d_attn_out, lw.o_fp8, d_sub_out, D, H_q * d_head);
        launch_postnorm_res_prenorm_clamp(
            d_sub_out, lw.attn_post_norm_w, d_residual,
            lw.ffn_norm_w, d_normed,
            T, D, eps, ClampRange::none(), ClampRange::none(), stream);

        // 2b. GeGLU FFN
        run_fp8_linear(d_normed, lw.gate_up_fp8, d_gate_up, 2 * D_ff, D);
        launch_fused_geglu_clamp(d_gate_up, d_ffn_mid, T, D_ff,
                                 ClampRange::none(), ClampRange::none(), ClampRange::none(), stream);
        run_fp8_linear(d_ffn_mid, lw.down_fp8, d_sub_out, D, D_ff);
        launch_postnorm_res_prenorm_clamp(
            d_sub_out, lw.ffn_post_norm_w, d_residual,
            nullptr, nullptr,
            T, D, eps, ClampRange::none(), ClampRange::none(), stream);

        // 2c + 2d. PLE Per-Layer Injection + Layer out_scale (+ Next Layer attn_norm)
        run_fp8_linear(d_residual, lw.ple_gate_fp8, d_ple_gate, D_ple, D);
        const bf16* inp_this_layer = d_inp_per_layer + static_cast<size_t>(l) * T * D_ple;
        launch_fused_gelu_mul_ple(d_ple_gate, inp_this_layer, d_ple_gate, T, D_ple, stream);
        run_fp8_linear(d_ple_gate, lw.ple_proj_fp8, d_sub_out, D, D_ple);

        const bool has_next = (l + 1 < n_layers);
        launch_postnorm_res_prenorm_clamp(
            d_sub_out, lw.ple_post_norm_w, d_residual,
            has_next ? weights_.layers[l + 1].attn_norm_w : nullptr,
            has_next ? d_normed : nullptr,
            T, D, eps, ClampRange::none(), ClampRange::none(), stream,
            1.0f, nullptr, nullptr, lw.out_scale);
    }

    // 3. Output Head (kept BF16 -> FP32 L2 Norm for maximal retrieval fidelity)
    launch_output_norm_mean_pool(d_residual, weights_.output_norm_w, batch.cu_seqlens,
                                 d_pooled, B, D, eps, stream);
    gemm_.gemm_bf16_nt(d_pooled, weights_.output_proj_w, d_proj_out, B, D_out, D, stream);
    launch_l2_norm_mrl(d_proj_out, emb_out, B, D_out, mrl_dim, stream);
}

void Backbone::forward_mxfp8(
    const PackedBatchView& batch,
    float*                 emb_out,
    int32_t                mrl_dim,
    GpuArena&              workspace,
    cudaStream_t           stream) const {
    if (batch.batch_size <= 0 || batch.total_tokens <= 0) {
        return;
    }

    const int32_t B          = batch.batch_size;
    const int32_t T          = batch.total_tokens;
    const int32_t T_pad      = static_cast<int32_t>(align_up(static_cast<size_t>(T), 16));
    const int32_t D          = cfg_.hidden_size;
    const int32_t D_ff       = cfg_.intermediate_dim;
    const int32_t D_ple      = cfg_.ple_dim;
    const int32_t D_out      = cfg_.output_dim;
    const int32_t n_layers   = static_cast<int32_t>(weights_.layers.size());
    const float   eps        = cfg_.rms_norm_eps;
    const float   inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(D));

    const int32_t max_q_dim    = std::max(cfg_.swa_num_heads * cfg_.swa_head_dim,
                                          cfg_.global_num_heads * cfg_.global_head_dim);
    const int32_t max_kv_dim   = std::max(cfg_.swa_num_kv_heads * cfg_.swa_head_dim,
                                          cfg_.global_num_kv_heads * cfg_.global_head_dim);
    const int32_t max_qkv_dim  = max_q_dim + 2 * max_kv_dim;
    const int32_t max_k_dim    = std::max({D, max_q_dim, D_ff, D_ple});
    const int32_t max_q_heads  = std::max(cfg_.swa_num_heads, cfg_.global_num_heads);
    const int32_t max_kv_heads = std::max(cfg_.swa_num_kv_heads, cfg_.global_num_kv_heads);
    const size_t  max_sf_bytes = mxfp8_sf_bytes(T_pad, max_k_dim);

    GpuArena::Scope scope(workspace);

    // Notice: ZERO BF16 d_normed, ZERO BF16 d_attn_out, ZERO BF16 d_ffn_mid!
    // Every producer kernel writes directly into shared (d_act_fp8, d_act_sf) in Blackwell MXFP8!
    bf16*     d_ple_raw       = workspace.alloc<bf16>(static_cast<size_t>(T_pad) * n_layers * D_ple);
    bf16*     d_inp_per_layer = workspace.alloc<bf16>(static_cast<size_t>(n_layers) * T * D_ple);
    bf16*     d_residual      = workspace.alloc<bf16>(static_cast<size_t>(T) * D);
    bf16*     d_qkv           = workspace.alloc<bf16>(static_cast<size_t>(T_pad) * max_qkv_dim);
    fp8_e4m3* d_q_fp8         = workspace.alloc<fp8_e4m3>(static_cast<size_t>(T) * max_q_dim);
    fp8_e4m3* d_k_fp8         = workspace.alloc<fp8_e4m3>(static_cast<size_t>(T) * max_kv_dim);
    fp8_e4m3* d_v_fp8         = workspace.alloc<fp8_e4m3>(static_cast<size_t>(T) * max_kv_dim);
    float*    d_q_scale       = workspace.alloc<float>(static_cast<size_t>(T) * max_q_heads);
    float*    d_k_scale       = workspace.alloc<float>(static_cast<size_t>(T) * max_kv_heads);
    float*    d_v_scale       = workspace.alloc<float>(static_cast<size_t>(T) * max_kv_heads);
    bf16*     d_sub_out       = workspace.alloc<bf16>(static_cast<size_t>(T_pad) * D);
    bf16*     d_gate_up       = workspace.alloc<bf16>(static_cast<size_t>(T_pad) * (2 * D_ff));
    bf16*     d_ple_gate      = workspace.alloc<bf16>(static_cast<size_t>(T_pad) * D_ple);
    bf16*     d_pooled        = workspace.alloc<bf16>(static_cast<size_t>(B) * D);
    bf16*     d_proj_out      = workspace.alloc<bf16>(static_cast<size_t>(B) * D_out);

    fp8_e4m3* d_act_fp8       = workspace.alloc<fp8_e4m3>(static_cast<size_t>(T_pad) * max_k_dim);
    uint8_t*  d_act_sf        = workspace.alloc<uint8_t>(max_sf_bytes);

    // One-time neutral fill (127 -> 2^0 = 1.0) so swizzled padding rows in [T_pad .. ceil(T_pad/128)*128) never hold NaN (0xFF)
    if ((T_pad % 128) != 0) {
        EG2_CUDA_CHECK(cudaMemsetAsync(d_act_sf, 127, max_sf_bytes, stream));
    }

    // 1. Global PLE Precompute (the ONLY standalone quantize in the entire 24L forward!)
    launch_quantize_bf16_to_mxfp8(batch.hidden_states, d_act_fp8, d_act_sf, T, T_pad, D, stream);
    gemm_.gemm_mxfp8_nt(d_act_fp8, d_act_sf,
                        weights_.per_layer_model_proj_mxfp8.data,
                        weights_.per_layer_model_proj_mxfp8.sf,
                        d_ple_raw, T_pad, n_layers * D_ple, D, stream);
    launch_ple_norm_transpose(d_ple_raw, weights_.per_layer_proj_norm_w, d_inp_per_layer,
                              T, n_layers, D_ple, inv_sqrt_d, eps, stream);

    // Copy hidden_states -> d_residual & produce Layer-0 Pre-RMSNorm MXFP8 directly in 1 vectorized pass!
    if (n_layers > 0) {
        const int32_t k_tiles_d = ((D / 32) + 3) / 4;
        if (D == 256) {
            copy_and_prenorm_mxfp8_vec4_kernel<64><<<T_pad, 64, 0, stream>>>(
                batch.hidden_states, weights_.layers[0].attn_norm_w, d_residual, d_act_fp8, d_act_sf,
                T, D, k_tiles_d, eps);
        } else if (D == 512) {
            copy_and_prenorm_mxfp8_vec4_kernel<128><<<T_pad, 128, 0, stream>>>(
                batch.hidden_states, weights_.layers[0].attn_norm_w, d_residual, d_act_fp8, d_act_sf,
                T, D, k_tiles_d, eps);
        } else {
            throw std::invalid_argument("forward_mxfp8 currently supports hidden_size in {256, 512}");
        }
        EG2_CUDA_CHECK(cudaGetLastError());
    }

    const int32_t ple_k_blks  = D_ple / 32;
    const int32_t ple_k_tiles = (ple_k_blks + 3) / 4;
    const int     ple_grid    = static_cast<int>((static_cast<int64_t>(T_pad) * ple_k_blks * 8 + 255) / 256);

    // 2. 24-Layer ZERO-QUANTIZATION Blackwell Native MXFP8 Bidirectional Backbone!
    for (int32_t l = 0; l < n_layers; ++l) {
        const auto& lw     = weights_.layers[l];
        const bool  is_swa = cfg_.is_swa_layer(l);

        const int32_t H_q      = is_swa ? cfg_.swa_num_heads    : cfg_.global_num_heads;
        const int32_t H_kv     = is_swa ? cfg_.swa_num_kv_heads : cfg_.global_num_kv_heads;
        const int32_t d_head   = is_swa ? cfg_.swa_head_dim     : cfg_.global_head_dim;
        const float   theta    = is_swa ? cfg_.rope_theta_swa   : cfg_.rope_theta_global;
        const int32_t win_half = is_swa ? (cfg_.swa_window / 2) : -1;
        const int32_t qkv_dim  = (H_q + 2 * H_kv) * d_head;

        // 2a. QKV MXFP8 GEMM -> QKV-Norm-RoPE-FP8 -> m16n8k32 FlashAttn (fused MXFP8 out!) -> O MXFP8 GEMM
        gemm_.gemm_mxfp8_nt(d_act_fp8, d_act_sf, lw.qkv_mxfp8.data, lw.qkv_mxfp8.sf, d_qkv, T_pad, qkv_dim, D, stream);
        launch_qkv_norm_rope_1d_fp8(
            d_qkv, lw.q_norm_w, lw.k_norm_w, batch.pos_ids,
            d_q_fp8, d_k_fp8, d_v_fp8, d_q_scale, d_k_scale, d_v_scale,
            T, H_q, H_kv, d_head, theta, eps, stream);
        launch_varlen_bidirectional_flash_attn_fp8_mxfp8_out(
            d_q_fp8, d_k_fp8, d_v_fp8, d_q_scale, d_k_scale, d_v_scale,
            batch.cu_seqlens, d_act_fp8, d_act_sf,
            B, T, T_pad, batch.max_seqlen, H_q, H_kv, d_head,
            1.0f, win_half, stream);
        gemm_.gemm_mxfp8_nt(d_act_fp8, d_act_sf, lw.o_mxfp8.data, lw.o_mxfp8.sf, d_sub_out, T_pad, D, H_q * d_head, stream);
        launch_postnorm_res_prenorm_mxfp8(
            d_sub_out, lw.attn_post_norm_w, d_residual,
            lw.ffn_norm_w, d_act_fp8, d_act_sf,
            T, T_pad, D, eps, stream);

        // 2b. GateUp MXFP8 GEMM -> Fused GeGLU (MXFP8 out!) -> Down MXFP8 GEMM -> PostNorm+Res (MXFP8 residual out!)
        gemm_.gemm_mxfp8_nt(d_act_fp8, d_act_sf, lw.gate_up_mxfp8.data, lw.gate_up_mxfp8.sf, d_gate_up, T_pad, 2 * D_ff, D, stream);
        launch_fused_geglu_mxfp8(d_gate_up, d_act_fp8, d_act_sf, T, T_pad, D_ff, stream);
        gemm_.gemm_mxfp8_nt(d_act_fp8, d_act_sf, lw.down_mxfp8.data, lw.down_mxfp8.sf, d_sub_out, T_pad, D, D_ff, stream);
        launch_postnorm_res_prenorm_mxfp8(
            d_sub_out, lw.ffn_post_norm_w, d_residual,
            nullptr, d_act_fp8, d_act_sf, // directly quantizes updated d_residual in registers for ple_gate!
            T, T_pad, D, eps, stream);

        // 2c + 2d. PLE Gate MXFP8 -> Fused GELU*PLE (MXFP8 out!) -> PLE Proj MXFP8 -> PostNorm+Res+out_scale+Next PreNorm MXFP8!
        gemm_.gemm_mxfp8_nt(d_act_fp8, d_act_sf, lw.ple_gate_mxfp8.data, lw.ple_gate_mxfp8.sf, d_ple_gate, T_pad, D_ple, D, stream);
        const bf16* inp_this_layer = d_inp_per_layer + static_cast<size_t>(l) * T * D_ple;
        fused_gelu_mul_ple_mxfp8_vec4_kernel<<<ple_grid, 256, 0, stream>>>(
            d_ple_gate, inp_this_layer, d_act_fp8, d_act_sf, T, T_pad, D_ple, ple_k_blks, ple_k_tiles);
        EG2_CUDA_CHECK(cudaGetLastError());
        gemm_.gemm_mxfp8_nt(d_act_fp8, d_act_sf, lw.ple_proj_mxfp8.data, lw.ple_proj_mxfp8.sf, d_sub_out, T_pad, D, D_ple, stream);

        const bool has_next = (l + 1 < n_layers);
        launch_postnorm_res_prenorm_mxfp8(
            d_sub_out, lw.ple_post_norm_w, d_residual,
            has_next ? weights_.layers[l + 1].attn_norm_w : nullptr,
            has_next ? d_act_fp8 : nullptr,
            has_next ? d_act_sf  : nullptr,
            T, T_pad, D, eps, stream, lw.out_scale);
    }

    // 3. Output Head (kept BF16 -> FP32 L2 Norm for maximal retrieval fidelity)
    launch_output_norm_mean_pool(d_residual, weights_.output_norm_w, batch.cu_seqlens,
                                 d_pooled, B, D, eps, stream);
    gemm_.gemm_bf16_nt(d_pooled, weights_.output_proj_w, d_proj_out, B, D_out, D, stream);
    launch_l2_norm_mrl(d_proj_out, emb_out, B, D_out, mrl_dim, stream);
}

} // namespace eg2
