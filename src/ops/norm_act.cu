#include "eg2/ops/norm_act.hpp"

#include <cmath>
#include <stdexcept>

namespace eg2 {

namespace {

__device__ __forceinline__ float clamp_if(float v, ClampRange r) {
    return r.enabled ? fminf(fmaxf(v, r.min_val), r.max_val) : v;
}

__device__ __forceinline__ float gelu_tanh_approx(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f; // sqrt(2 / pi)
    constexpr float kCoeff       = 0.044715f;
    float inner = kSqrt2OverPi * (x + kCoeff * x * x * x);
    return 0.5f * x * (1.0f + tanhf(inner));
}

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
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

__device__ __forceinline__ uint2 pack_f4_bf16_u2(float f0, float f1, float f2, float f3) {
    __nv_bfloat162 p0 = __floats2bfloat162_rn(f0, f1);
    __nv_bfloat162 p1 = __floats2bfloat162_rn(f2, f3);
    uint2 out;
    out.x = *reinterpret_cast<const uint32_t*>(&p0);
    out.y = *reinterpret_cast<const uint32_t*>(&p1);
    return out;
}

template <int kThreads>
__device__ __forceinline__ float block_reduce_sum(float val) {
    constexpr int kWarps = kThreads / 32;
    __shared__ float smem[kWarps];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;

    val = warp_reduce_sum(val);
    if (lane == 0) {
        smem[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < kWarps) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) {
        val = warp_reduce_sum(val);
    }
    if (threadIdx.x == 0) {
        smem[0] = val;
    }
    __syncthreads();
    return smem[0];
}

template <int kThreads>
__global__ void rmsnorm_clamp_kernel(
    const bf16* __restrict__ x,
    const bf16* __restrict__ bias,
    const bf16* __restrict__ weight,
    bf16*       __restrict__ out,
    int32_t                  dim,
    float                    eps,
    ClampRange               in_clamp,
    ClampRange               out_clamp) {

    const int row = blockIdx.x;
    const bf16* x_row = x + static_cast<int64_t>(row) * dim;
    bf16*       o_row = out + static_cast<int64_t>(row) * dim;

    float sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += kThreads) {
        float v = clamp_if(__bfloat162float(x_row[i]), in_clamp);
        if (bias != nullptr) {
            v += __bfloat162float(bias[i]);
        }
        sq += v * v;
    }
    const float sum_sq = block_reduce_sum<kThreads>(sq);
    const float rsqrt  = rsqrtf(sum_sq / static_cast<float>(dim) + eps);

    for (int i = threadIdx.x; i < dim; i += kThreads) {
        float v = clamp_if(__bfloat162float(x_row[i]), in_clamp);
        if (bias != nullptr) {
            v += __bfloat162float(bias[i]);
        }
        v *= rsqrt;
        if (weight != nullptr) {
            v *= __bfloat162float(weight[i]);
        }
        o_row[i] = __float2bfloat16_rn(clamp_if(v, out_clamp));
    }
}

// Holds row values in shared memory (max dim <= 4096 -> 16 KB) so we do
// Post-Norm + Scaled Residual Add (+ optional Layer Out Norm) + Next Pre-Norm in ONE pass!
template <int kThreads>
__global__ void postnorm_res_prenorm_clamp_kernel(
    const bf16* __restrict__ subblock_out,
    const bf16* __restrict__ subblock_bias,
    const bf16* __restrict__ w_post,
    bf16*       __restrict__ residual,
    const bf16* __restrict__ w_layer_out_norm,
    const bf16* __restrict__ w_next_pre,
    bf16*       __restrict__ next_pre_out,
    int32_t                  dim,
    float                    eps,
    float                    res_scale,
    float                    layer_out_scale,
    ClampRange               subblock_clamp,
    ClampRange               next_in_clamp) {

    extern __shared__ float s_buf[]; // [dim] FP32 staging in SMEM
    const int row = blockIdx.x;

    const bf16* sub_row = subblock_out + static_cast<int64_t>(row) * dim;
    bf16*       res_row = residual + static_cast<int64_t>(row) * dim;

    // Step 1: Load subblock_out, apply GEMM out_clamp (+ optional bias), compute sum of squares
    float sq_post = 0.0f;
    for (int i = threadIdx.x; i < dim; i += kThreads) {
        float v = clamp_if(__bfloat162float(sub_row[i]), subblock_clamp);
        if (subblock_bias != nullptr) {
            v += __bfloat162float(subblock_bias[i]);
        }
        s_buf[i] = v;
        sq_post += v * v;
    }

    float rsqrt_post = 1.0f;
    if (w_post != nullptr) {
        const float sum_sq = block_reduce_sum<kThreads>(sq_post);
        rsqrt_post = rsqrtf(sum_sq / static_cast<float>(dim) + eps);
    }

    // Step 2: Post-norm + scaled residual add (+ optional layer_out_scale for Gemma4/EG2 backbone)
    float sq_res = 0.0f;
    for (int i = threadIdx.x; i < dim; i += kThreads) {
        float v = s_buf[i];
        if (w_post != nullptr) {
            v = v * rsqrt_post * __bfloat162float(w_post[i]);
            v = __bfloat162float(__float2bfloat16_rn(v));
        }
        float updated = (__bfloat162float(res_row[i]) + res_scale * v) * layer_out_scale;
        bf16  updated_bf16 = __float2bfloat16_rn(updated);
        float uf = __bfloat162float(updated_bf16);
        s_buf[i] = uf;
        sq_res += uf * uf;
        if (w_layer_out_norm == nullptr) {
            res_row[i] = updated_bf16;
        }
    }

    // Optional Step 2.5: Conformer layer-end RMSNorm on residual itself
    if (w_layer_out_norm != nullptr) {
        const float sum_sq_lout = block_reduce_sum<kThreads>(sq_res);
        const float rsqrt_lout  = rsqrtf(sum_sq_lout / static_cast<float>(dim) + eps);
        sq_res = 0.0f;
        for (int i = threadIdx.x; i < dim; i += kThreads) {
            float v = s_buf[i] * rsqrt_lout * __bfloat162float(w_layer_out_norm[i]);
            bf16  vb = __float2bfloat16_rn(v);
            res_row[i] = vb;
            float vf = __bfloat162float(vb);
            s_buf[i] = vf;
            sq_res += vf * vf;
        }
    }

    if (next_pre_out == nullptr) {
        return;
    }

    // Step 3: Next subblock Pre-RMSNorm + next_in_clamp directly from SMEM
    const float sum_sq_next = block_reduce_sum<kThreads>(sq_res);
    const float rsqrt_next  = rsqrtf(sum_sq_next / static_cast<float>(dim) + eps);
    bf16*       pre_row     = next_pre_out + static_cast<int64_t>(row) * dim;

    for (int i = threadIdx.x; i < dim; i += kThreads) {
        float v = s_buf[i] * rsqrt_next;
        if (w_next_pre != nullptr) {
            v *= __bfloat162float(w_next_pre[i]);
        }
        pre_row[i] = __float2bfloat16_rn(clamp_if(v, next_in_clamp));
    }
}

__global__ void fused_geglu_clamp_kernel(
    const bf16* __restrict__ gate_up,
    bf16*       __restrict__ out,
    int32_t                  rows,
    int32_t                  d_ff,
    ClampRange               gate_clamp,
    ClampRange               up_clamp,
    ClampRange               out_clamp) {

    const int64_t idx   = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(rows) * d_ff;
    if (idx >= total) {
        return;
    }

    const int64_t r = idx / d_ff;
    const int64_t c = idx - r * d_ff;

    const bf16* row_ptr = gate_up + r * (2LL * d_ff);
    float g = clamp_if(__bfloat162float(row_ptr[c]), gate_clamp);
    float u = clamp_if(__bfloat162float(row_ptr[d_ff + c]), up_clamp);
    float y = gelu_tanh_approx(g) * u;
    out[idx] = __float2bfloat16_rn(clamp_if(y, out_clamp));
}

__global__ void fused_silu_clamp_kernel(
    const bf16* __restrict__ x,
    bf16*       __restrict__ out,
    int64_t                  total,
    ClampRange               in_clamp,
    ClampRange               out_clamp) {

    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    float v = clamp_if(__bfloat162float(x[idx]), in_clamp);
    out[idx] = __float2bfloat16_rn(clamp_if(silu_f(v), out_clamp));
}

} // namespace

void launch_rmsnorm_clamp(
    const bf16*  x,
    const bf16*  weight,
    bf16*        out,
    int32_t      rows,
    int32_t      dim,
    float        eps,
    ClampRange   out_clamp,
    cudaStream_t stream) {
    launch_bias_rmsnorm_clamp(x, nullptr, weight, out, rows, dim, eps, ClampRange::none(), out_clamp, stream);
}

void launch_bias_rmsnorm_clamp(
    const bf16*  x,
    const bf16*  bias,
    const bf16*  weight,
    bf16*        out,
    int32_t      rows,
    int32_t      dim,
    float        eps,
    ClampRange   in_clamp,
    ClampRange   out_clamp,
    cudaStream_t stream) {
    if (rows <= 0 || dim <= 0) {
        return;
    }
    constexpr int kThreads = 256;
    rmsnorm_clamp_kernel<kThreads><<<rows, kThreads, 0, stream>>>(
        x, bias, weight, out, dim, eps, in_clamp, out_clamp);
    EG2_CUDA_CHECK(cudaGetLastError());
}

void launch_postnorm_res_prenorm_clamp(
    const bf16*  subblock_out,
    const bf16*  w_post,
    bf16*        residual,
    const bf16*  w_next_pre,
    bf16*        next_pre_out,
    int32_t      rows,
    int32_t      dim,
    float        eps,
    ClampRange   subblock_clamp,
    ClampRange   next_in_clamp,
    cudaStream_t stream,
    float        res_scale,
    const bf16*  subblock_bias,
    const bf16*  w_layer_out_norm,
    float        layer_out_scale) {
    if (rows <= 0 || dim <= 0) {
        return;
    }
    constexpr int kThreads = 256;
    const size_t  smem     = static_cast<size_t>(dim) * sizeof(float);
    postnorm_res_prenorm_clamp_kernel<kThreads><<<rows, kThreads, smem, stream>>>(
        subblock_out, subblock_bias, w_post, residual, w_layer_out_norm,
        w_next_pre, next_pre_out, dim, eps, res_scale, layer_out_scale, subblock_clamp, next_in_clamp);
    EG2_CUDA_CHECK(cudaGetLastError());
}

void launch_fused_geglu_clamp(
    const bf16*  gate_up,
    bf16*        out,
    int32_t      rows,
    int32_t      d_ff,
    ClampRange   gate_clamp,
    ClampRange   up_clamp,
    ClampRange   out_clamp,
    cudaStream_t stream) {
    if (rows <= 0 || d_ff <= 0) {
        return;
    }
    const int64_t total  = static_cast<int64_t>(rows) * d_ff;
    constexpr int kBlock = 256;
    const int     grid   = static_cast<int>((total + kBlock - 1) / kBlock);
    fused_geglu_clamp_kernel<<<grid, kBlock, 0, stream>>>(
        gate_up, out, rows, d_ff, gate_clamp, up_clamp, out_clamp);
    EG2_CUDA_CHECK(cudaGetLastError());
}

void launch_fused_silu_clamp(
    const bf16*  x,
    bf16*        out,
    int32_t      rows,
    int32_t      dim,
    ClampRange   in_clamp,
    ClampRange   out_clamp,
    cudaStream_t stream) {
    if (rows <= 0 || dim <= 0) {
        return;
    }
    const int64_t total  = static_cast<int64_t>(rows) * dim;
    constexpr int kBlock = 256;
    const int     grid   = static_cast<int>((total + kBlock - 1) / kBlock);
    fused_silu_clamp_kernel<<<grid, kBlock, 0, stream>>>(x, out, total, in_clamp, out_clamp);
    EG2_CUDA_CHECK(cudaGetLastError());
}

namespace {

// 0-SMEM, 100% Register-Resident, 64-bit uint2 Vectorized Post-Norm + Residual + LayerScale +
// Next Pre-Norm (or direct residual) -> Blackwell MXFP8 (VEC32_UE8M0)!
// kThreads = dim / 4 (64 for D=256, 128 for D=512, 192 for D=768, 256 for D=1024).
template <int kThreads>
__global__ void postnorm_res_prenorm_mxfp8_vec4_kernel(
    const bf16* __restrict__ subblock_out,
    const bf16* __restrict__ w_post,
    bf16*       __restrict__ residual,
    const bf16* __restrict__ w_next_pre,
    fp8_e4m3*   __restrict__ next_fp8_out,
    uint8_t*    __restrict__ next_sf_out,
    int32_t                  rows,
    int32_t                  dim,
    int32_t                  k_tiles,
    float                    eps,
    float                    layer_out_scale,
    ClampRange               sub_clamp,
    ClampRange               next_clamp) {

    const int row = blockIdx.x;
    const int col = threadIdx.x * 4;
    const int kb  = threadIdx.x >> 3; // 8 threads x 4 elems = 32-elem MXFP8 block
    const int t8  = threadIdx.x & 7;

    if (row >= rows) {
        if (next_fp8_out != nullptr) {
            *reinterpret_cast<uint32_t*>(next_fp8_out + static_cast<int64_t>(row) * dim + col) = 0u;
            if (t8 == 0) {
                next_sf_out[mxfp8_sf_offset(row, kb, k_tiles)] = 127u;
            }
        }
        return;
    }

    const int64_t off = static_cast<int64_t>(row) * dim + col;
    const uint2 raw_sub = *reinterpret_cast<const uint2*>(subblock_out + off);
    const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&raw_sub);
    float2 s01 = __bfloat1622float2(sp[0]);
    float2 s23 = __bfloat1622float2(sp[1]);
    if (sub_clamp.enabled) {
        s01.x = clamp_if(s01.x, sub_clamp); s01.y = clamp_if(s01.y, sub_clamp);
        s23.x = clamp_if(s23.x, sub_clamp); s23.y = clamp_if(s23.y, sub_clamp);
    }

    if (w_post != nullptr) {
        float sq_post = (s01.x * s01.x + s01.y * s01.y) + (s23.x * s23.x + s23.y * s23.y);
        const float rsqrt_post = rsqrtf(block_reduce_sum<kThreads>(sq_post) / static_cast<float>(dim) + eps);
        const uint2 raw_wp = *reinterpret_cast<const uint2*>(w_post + col);
        const __nv_bfloat162* wpp = reinterpret_cast<const __nv_bfloat162*>(&raw_wp);
        float2 w01 = __bfloat1622float2(wpp[0]);
        float2 w23 = __bfloat1622float2(wpp[1]);
        s01.x *= rsqrt_post * w01.x; s01.y *= rsqrt_post * w01.y;
        s23.x *= rsqrt_post * w23.x; s23.y *= rsqrt_post * w23.y;
    }

    const uint2 raw_res = *reinterpret_cast<const uint2*>(residual + off);
    const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(&raw_res);
    float2 r01 = __bfloat1622float2(rp[0]);
    float2 r23 = __bfloat1622float2(rp[1]);

    float u0 = (r01.x + s01.x) * layer_out_scale;
    float u1 = (r01.y + s01.y) * layer_out_scale;
    float u2 = (r23.x + s23.x) * layer_out_scale;
    float u3 = (r23.y + s23.y) * layer_out_scale;

    *reinterpret_cast<uint2*>(residual + off) = pack_f4_bf16_u2(u0, u1, u2, u3);

    if (next_fp8_out == nullptr) {
        return;
    }

    if (w_next_pre != nullptr) {
        float sq_res = (u0 * u0 + u1 * u1) + (u2 * u2 + u3 * u3);
        const float rsqrt_next = rsqrtf(block_reduce_sum<kThreads>(sq_res) / static_cast<float>(dim) + eps);
        const uint2 raw_wn = *reinterpret_cast<const uint2*>(w_next_pre + col);
        const __nv_bfloat162* wnp = reinterpret_cast<const __nv_bfloat162*>(&raw_wn);
        float2 w01 = __bfloat1622float2(wnp[0]);
        float2 w23 = __bfloat1622float2(wnp[1]);
        u0 *= rsqrt_next * w01.x; u1 *= rsqrt_next * w01.y;
        u2 *= rsqrt_next * w23.x; u3 *= rsqrt_next * w23.y;
    }
    if (next_clamp.enabled) {
        u0 = clamp_if(u0, next_clamp); u1 = clamp_if(u1, next_clamp);
        u2 = clamp_if(u2, next_clamp); u3 = clamp_if(u3, next_clamp);
    }

    const float local_max = fmaxf(fmaxf(fabsf(u0), fabsf(u1)), fmaxf(fabsf(u2), fabsf(u3)));
    const uint8_t e       = mxfp8_amax_to_ue8m0(group8_max(local_max));
    const float   inv_s   = mxfp8_ue8m0_to_inv_scale(e);

    *reinterpret_cast<uint32_t*>(next_fp8_out + off) =
        pack_f4_e4m3_u32(u0 * inv_s, u1 * inv_s, u2 * inv_s, u3 * inv_s);
    if (t8 == 0) {
        next_sf_out[mxfp8_sf_offset(row, kb, k_tiles)] = e;
    }
}

// Vectorized 64-bit uint2 Fused GeGLU -> Blackwell MXFP8 (VEC32_UE8M0)!
// 8 threads per 32-element MXFP8 block; each thread handles 4 consecutive gate & up elements.
__global__ void fused_geglu_mxfp8_vec4_kernel(
    const bf16* __restrict__ gate_up,
    fp8_e4m3*   __restrict__ out_fp8,
    uint8_t*    __restrict__ out_sf,
    int32_t                  rows,
    int32_t                  padded_rows,
    int32_t                  d_ff,
    int32_t                  k_blks,
    int32_t                  k_tiles,
    ClampRange               gate_clamp,
    ClampRange               up_clamp,
    ClampRange               out_clamp) {

    const int32_t g8_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 3;
    const int32_t t8        = threadIdx.x & 7;
    if (g8_global >= padded_rows * k_blks) return;

    const int32_t r   = g8_global / k_blks;
    const int32_t kb  = g8_global - r * k_blks;
    const int32_t col = kb * 32 + t8 * 4;
    const int64_t out_off = static_cast<int64_t>(r) * d_ff + col;

    if (r >= rows) {
        *reinterpret_cast<uint32_t*>(out_fp8 + out_off) = 0u;
        if (t8 == 0) {
            out_sf[mxfp8_sf_offset(r, kb, k_tiles)] = 127u;
        }
        return;
    }

    const bf16* row_ptr = gate_up + static_cast<int64_t>(r) * (2LL * d_ff);
    const uint2 raw_g = *reinterpret_cast<const uint2*>(row_ptr + col);
    const uint2 raw_u = *reinterpret_cast<const uint2*>(row_ptr + d_ff + col);
    const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&raw_g);
    const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(&raw_u);
    float2 g01 = __bfloat1622float2(gp[0]), g23 = __bfloat1622float2(gp[1]);
    float2 u01 = __bfloat1622float2(up[0]), u23 = __bfloat1622float2(up[1]);

    if (gate_clamp.enabled) {
        g01.x = clamp_if(g01.x, gate_clamp); g01.y = clamp_if(g01.y, gate_clamp);
        g23.x = clamp_if(g23.x, gate_clamp); g23.y = clamp_if(g23.y, gate_clamp);
    }
    if (up_clamp.enabled) {
        u01.x = clamp_if(u01.x, up_clamp); u01.y = clamp_if(u01.y, up_clamp);
        u23.x = clamp_if(u23.x, up_clamp); u23.y = clamp_if(u23.y, up_clamp);
    }

    float y0 = gelu_tanh_approx(g01.x) * u01.x;
    float y1 = gelu_tanh_approx(g01.y) * u01.y;
    float y2 = gelu_tanh_approx(g23.x) * u23.x;
    float y3 = gelu_tanh_approx(g23.y) * u23.y;
    if (out_clamp.enabled) {
        y0 = clamp_if(y0, out_clamp); y1 = clamp_if(y1, out_clamp);
        y2 = clamp_if(y2, out_clamp); y3 = clamp_if(y3, out_clamp);
    }

    const float local_max = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
    const uint8_t e       = mxfp8_amax_to_ue8m0(group8_max(local_max));
    const float   inv_s   = mxfp8_ue8m0_to_inv_scale(e);

    *reinterpret_cast<uint32_t*>(out_fp8 + out_off) =
        pack_f4_e4m3_u32(y0 * inv_s, y1 * inv_s, y2 * inv_s, y3 * inv_s);
    if (t8 == 0) {
        out_sf[mxfp8_sf_offset(r, kb, k_tiles)] = e;
    }
}

} // namespace

void launch_postnorm_res_prenorm_mxfp8(
    const bf16*  subblock_out,
    const bf16*  w_post,
    bf16*        residual,
    const bf16*  w_next_pre,
    fp8_e4m3*    next_fp8_out,
    uint8_t*     next_sf_out,
    int32_t      rows,
    int32_t      padded_rows,
    int32_t      dim,
    float        eps,
    cudaStream_t stream,
    float        layer_out_scale,
    ClampRange   sub_clamp,
    ClampRange   next_clamp) {
    if (rows <= 0 || dim <= 0) return;
    const int32_t k_tiles = ((dim / 32) + 3) / 4;
    const int32_t grid    = (next_fp8_out != nullptr) ? padded_rows : rows;
    if (dim == 256) {
        postnorm_res_prenorm_mxfp8_vec4_kernel<64><<<grid, 64, 0, stream>>>(
            subblock_out, w_post, residual, w_next_pre, next_fp8_out, next_sf_out,
            rows, dim, k_tiles, eps, layer_out_scale, sub_clamp, next_clamp);
    } else if (dim == 512) {
        postnorm_res_prenorm_mxfp8_vec4_kernel<128><<<grid, 128, 0, stream>>>(
            subblock_out, w_post, residual, w_next_pre, next_fp8_out, next_sf_out,
            rows, dim, k_tiles, eps, layer_out_scale, sub_clamp, next_clamp);
    } else if (dim == 768) {
        postnorm_res_prenorm_mxfp8_vec4_kernel<192><<<grid, 192, 0, stream>>>(
            subblock_out, w_post, residual, w_next_pre, next_fp8_out, next_sf_out,
            rows, dim, k_tiles, eps, layer_out_scale, sub_clamp, next_clamp);
    } else if (dim == 1024) {
        postnorm_res_prenorm_mxfp8_vec4_kernel<256><<<grid, 256, 0, stream>>>(
            subblock_out, w_post, residual, w_next_pre, next_fp8_out, next_sf_out,
            rows, dim, k_tiles, eps, layer_out_scale, sub_clamp, next_clamp);
    } else {
        throw std::invalid_argument("launch_postnorm_res_prenorm_mxfp8 supports dim in {256, 512, 768, 1024}");
    }
    EG2_CUDA_CHECK(cudaGetLastError());
}

void launch_fused_geglu_mxfp8(
    const bf16*  gate_up,
    fp8_e4m3*    out_fp8,
    uint8_t*     out_sf,
    int32_t      rows,
    int32_t      padded_rows,
    int32_t      d_ff,
    cudaStream_t stream,
    ClampRange   gate_clamp,
    ClampRange   up_clamp,
    ClampRange   out_clamp) {
    if (rows <= 0 || d_ff <= 0) return;
    const int32_t k_blks  = d_ff / 32;
    const int32_t k_tiles = (k_blks + 3) / 4;
    const int64_t total_threads = static_cast<int64_t>(padded_rows) * k_blks * 8;
    constexpr int kBlock = 256;
    const int grid = static_cast<int>((total_threads + kBlock - 1) / kBlock);
    fused_geglu_mxfp8_vec4_kernel<<<grid, kBlock, 0, stream>>>(
        gate_up, out_fp8, out_sf, rows, padded_rows, d_ff, k_blks, k_tiles,
        gate_clamp, up_clamp, out_clamp);
    EG2_CUDA_CHECK(cudaGetLastError());
}

} // namespace eg2
