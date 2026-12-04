#include "eg2/ops/attention.hpp"

#include <cmath>
#include <stdexcept>

namespace eg2 {

namespace {

__device__ __forceinline__ float clamp_if(float v, ClampRange r) {
    return r.enabled ? fminf(fmaxf(v, r.min_val), r.max_val) : v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float group4_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    return v;
}

__device__ __forceinline__ float group4_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    return v;
}

__device__ __forceinline__ uint32_t pack_bf16_u32(bf16 lo, bf16 hi) {
    __nv_bfloat162 v = __halves2bfloat162(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ uint32_t pack_f2_bf16_u32(float f0, float f1) {
    __nv_bfloat162 v = __floats2bfloat162_rn(f0, f1);
    return *reinterpret_cast<const uint32_t*>(&v);
}

// Blackwell / Hopper / Ada / Ampere PTX Tensor Core MMA:
// D[16, 8] (fp32) = A[16, 16] (bf16, row-major) * B[16, 8] (bf16, col-major) + C[16, 8] (fp32)
__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

// Blackwell / Ada / Hopper Native FP8 E4M3 Tensor Core MMA (2x BF16 throughput, k=32!):
// D[16, 8] (fp32) = A[16, 32] (e4m3, row-major) * B[32, 8] (e4m3, col-major) + C[16, 8] (fp32)
__device__ __forceinline__ void mma_m16n8k32_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

// Hardware cvt.rn.satfinite.e4m3x2.f32 packing of 4 FP32 floats into 4 consecutive FP8 E4M3 bytes.
__device__ __forceinline__ uint32_t pack_f4_e4m3_u32(float f0, float f1, float f2, float f3) {
    __nv_fp8x2_e4m3 lo(make_float2(f0, f1));
    __nv_fp8x2_e4m3 hi(make_float2(f2, f3));
    return static_cast<uint32_t>(lo.__x) | (static_cast<uint32_t>(hi.__x) << 16);
}

__device__ __forceinline__ uint32_t pack_fp8x4_u32(
    fp8_e4m3 v0, fp8_e4m3 v1, fp8_e4m3 v2, fp8_e4m3 v3) {
    return static_cast<uint32_t>(v0.__x) |
           (static_cast<uint32_t>(v1.__x) << 8) |
           (static_cast<uint32_t>(v2.__x) << 16) |
           (static_cast<uint32_t>(v3.__x) << 24);
}

// 1 Warp (32 threads) per (token, head) across Q, K, and V (Vision 2D NeoX RoPE).
__global__ void qkv_norm_rope_2d_kernel(
    const bf16*    __restrict__ qkv,
    const bf16*    __restrict__ q_norm,
    const bf16*    __restrict__ k_norm,
    const int32_t* __restrict__ pos_x,
    const int32_t* __restrict__ pos_y,
    bf16*          __restrict__ q_out,
    bf16*          __restrict__ k_out,
    bf16*          __restrict__ v_out,
    int32_t                     num_heads,
    int32_t                     num_kv_heads,
    int32_t                     head_dim,
    float                       rope_theta,
    float                       eps,
    ClampRange                  q_clamp,
    ClampRange                  k_clamp,
    ClampRange                  v_clamp) {

    extern __shared__ float s_vec[]; // [head_dim]

    const int tok         = blockIdx.x;
    const int global_head = blockIdx.y;
    const int total_heads = num_heads + 2 * num_kv_heads;
    const int lane        = threadIdx.x;

    const bool is_q = (global_head < num_heads);
    const bool is_k = (!is_q && global_head < num_heads + num_kv_heads);

    const bf16* src = qkv + (static_cast<int64_t>(tok) * total_heads + global_head) * head_dim;
    const ClampRange c_range = is_q ? q_clamp : (is_k ? k_clamp : v_clamp);

    float sq = 0.0f;
    for (int i = lane; i < head_dim; i += 32) {
        float val = clamp_if(__bfloat162float(src[i]), c_range);
        s_vec[i] = val;
        sq += val * val;
    }
    const float sum_sq = warp_sum(sq);
    const float rsqrt  = rsqrtf(sum_sq / static_cast<float>(head_dim) + eps);

    const bf16* w_norm = is_q ? q_norm : (is_k ? k_norm : nullptr);
    for (int i = lane; i < head_dim; i += 32) {
        float val = s_vec[i] * rsqrt;
        if (w_norm != nullptr) {
            val *= __bfloat162float(w_norm[i]);
        }
        s_vec[i] = val;
    }
    __syncwarp();

    if (!is_q && !is_k) {
        const int v_head = global_head - num_heads - num_kv_heads;
        bf16* dst = v_out + (static_cast<int64_t>(tok) * num_kv_heads + v_head) * head_dim;
        for (int i = lane; i < head_dim; i += 32) {
            dst[i] = __float2bfloat16_rn(s_vec[i]);
        }
        return;
    }

    const int d_half  = head_dim >> 1;
    const int quarter = head_dim >> 2;
    const float px    = static_cast<float>(pos_x[tok]);
    const float py    = static_cast<float>(pos_y[tok]);

    bf16* dst = is_q
        ? (q_out + (static_cast<int64_t>(tok) * num_heads + global_head) * head_dim)
        : (k_out + (static_cast<int64_t>(tok) * num_kv_heads + (global_head - num_heads)) * head_dim);

    for (int i = lane; i < quarter; i += 32) {
        const float inv_freq = powf(rope_theta, -2.0f * static_cast<float>(i) / static_cast<float>(d_half));

        float sx, cx;
        __sincosf(px * inv_freq, &sx, &cx);
        const float x0 = s_vec[i];
        const float x1 = s_vec[i + quarter];
        dst[i]           = __float2bfloat16_rn(x0 * cx - x1 * sx);
        dst[i + quarter] = __float2bfloat16_rn(x0 * sx + x1 * cx);

        float sy, cy;
        __sincosf(py * inv_freq, &sy, &cy);
        const float y0 = s_vec[d_half + i];
        const float y1 = s_vec[d_half + i + quarter];
        dst[d_half + i]           = __float2bfloat16_rn(y0 * cy - y1 * sy);
        dst[d_half + i + quarter] = __float2bfloat16_rn(y0 * sy + y1 * cy);
    }
}

// 1 Warp (32 threads) per (token, head) for 1D NeoX RoPE + Q/K/V RMSNorm (Backbone).
__global__ void qkv_norm_rope_1d_kernel(
    const bf16*    __restrict__ qkv,
    const bf16*    __restrict__ q_norm,
    const bf16*    __restrict__ k_norm,
    const int32_t* __restrict__ pos_ids,
    bf16*          __restrict__ q_out,
    bf16*          __restrict__ k_out,
    bf16*          __restrict__ v_out,
    int32_t                     num_heads,
    int32_t                     num_kv_heads,
    int32_t                     head_dim,
    int32_t                     n_rot,
    float                       freq_step, // -2.0f * log(rope_theta) / n_rot (eliminates slow powf!)
    float                       eps) {

    extern __shared__ float s_vec[]; // [head_dim]

    const int tok         = blockIdx.x;
    const int global_head = blockIdx.y;
    const int total_heads = num_heads + 2 * num_kv_heads;
    const int lane        = threadIdx.x;

    const bool is_q = (global_head < num_heads);
    const bool is_k = (!is_q && global_head < num_heads + num_kv_heads);

    const bf16* src = qkv + (static_cast<int64_t>(tok) * total_heads + global_head) * head_dim;

    float sq = 0.0f;
    for (int i = lane; i < head_dim; i += 32) {
        float val = __bfloat162float(src[i]);
        s_vec[i] = val;
        sq += val * val;
    }
    const float sum_sq = warp_sum(sq);
    const float rsqrt  = rsqrtf(sum_sq / static_cast<float>(head_dim) + eps);

    const bf16* w_norm = is_q ? q_norm : (is_k ? k_norm : nullptr);
    for (int i = lane; i < head_dim; i += 32) {
        float val = s_vec[i] * rsqrt;
        if (w_norm != nullptr) {
            val *= __bfloat162float(w_norm[i]);
        }
        s_vec[i] = val;
    }
    __syncwarp();

    if (!is_q && !is_k) {
        const int v_head = global_head - num_heads - num_kv_heads;
        bf16* dst = v_out + (static_cast<int64_t>(tok) * num_kv_heads + v_head) * head_dim;
        for (int i = lane; i < head_dim; i += 32) {
            dst[i] = __float2bfloat16_rn(s_vec[i]);
        }
        return;
    }

    const int half_rot = n_rot >> 1;
    const float pos    = static_cast<float>(pos_ids[tok]);

    bf16* dst = is_q
        ? (q_out + (static_cast<int64_t>(tok) * num_heads + global_head) * head_dim)
        : (k_out + (static_cast<int64_t>(tok) * num_kv_heads + (global_head - num_heads)) * head_dim);

    for (int i = lane; i < half_rot; i += 32) {
        const float inv_freq = __expf(static_cast<float>(i) * freq_step);
        float s, c;
        __sincosf(pos * inv_freq, &s, &c);
        const float x0 = s_vec[i];
        const float x1 = s_vec[i + half_rot];
        dst[i]            = __float2bfloat16_rn(x0 * c - x1 * s);
        dst[i + half_rot] = __float2bfloat16_rn(x0 * s + x1 * c);
    }
    for (int i = n_rot + lane; i < head_dim; i += 32) {
        dst[i] = __float2bfloat16_rn(s_vec[i]);
    }
}

// -----------------------------------------------------------------------------
// Fast Path A (head_dim = 64, 128): Full-D Register-Resident Tensor Core FA2
// 4 Warps (128 threads), Br = 64 Q rows (16 rows/warp), Bc = 32.
// SMEM = 9.2 KB (d=64) / 17.4 KB (d=128).
// -----------------------------------------------------------------------------
template <int kHeadDim, int kBc = 32>
__global__ void varlen_flash_attn_tc_kernel(
    const bf16*    __restrict__ q,
    const bf16*    __restrict__ k,
    const bf16*    __restrict__ v,
    const int32_t* __restrict__ cu_seqlens,
    bf16*          __restrict__ out,
    int32_t                     num_heads,
    int32_t                     num_kv_heads,
    float                       attn_scale,
    int32_t                     window_half,
    ClampRange                  out_clamp) {

    constexpr int kWarps      = 4;
    constexpr int kThreads    = kWarps * 32;
    constexpr int kBr         = kWarps * 16;   // 64 Q rows per block
    constexpr int kDK16       = kHeadDim / 16;
    constexpr int kDN8        = kHeadDim / 8;
    constexpr int kKN8        = kBc / 8;
    constexpr int kKK16       = kBc / 16;
    constexpr int kSmemStride = kHeadDim + 8;

    __shared__ bf16 s_k[kBc * kSmemStride];
    __shared__ bf16 s_v[kBc * kSmemStride];

    const int q_tile_idx = blockIdx.x;
    const int head_q     = blockIdx.y;
    const int batch_id   = blockIdx.z;

    const int seq_start = cu_seqlens[batch_id];
    const int seq_end   = cu_seqlens[batch_id + 1];
    const int seq_len   = seq_end - seq_start;

    const int q_block_start = q_tile_idx * kBr;
    if (q_block_start >= seq_len) return;

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tid  = lane & 3;

    const int q_warp_start = q_block_start + wid * 16;
    const int r0_local     = q_warp_start + gid;
    const int r1_local     = q_warp_start + gid + 8;
    const bool r0_valid    = (r0_local < seq_len);
    const bool r1_valid    = (r1_local < seq_len);

    const int head_kv = head_q / (num_heads / num_kv_heads);

    uint32_t q_frag[kDK16][4];
    const int64_t q_r0_base = (static_cast<int64_t>(seq_start + r0_local) * num_heads + head_q) * kHeadDim;
    const int64_t q_r1_base = (static_cast<int64_t>(seq_start + r1_local) * num_heads + head_q) * kHeadDim;

    #pragma unroll
    for (int dk = 0; dk < kDK16; ++dk) {
        const int c0 = dk * 16 + tid * 2;
        const int c1 = c0 + 8;
        if (attn_scale == 1.0f) {
            q_frag[dk][0] = r0_valid ? *reinterpret_cast<const uint32_t*>(q + q_r0_base + c0) : 0u;
            q_frag[dk][1] = r1_valid ? *reinterpret_cast<const uint32_t*>(q + q_r1_base + c0) : 0u;
            q_frag[dk][2] = r0_valid ? *reinterpret_cast<const uint32_t*>(q + q_r0_base + c1) : 0u;
            q_frag[dk][3] = r1_valid ? *reinterpret_cast<const uint32_t*>(q + q_r1_base + c1) : 0u;
        } else {
            auto load_s = [&](bool valid, int64_t base, int col) -> uint32_t {
                if (!valid) return 0u;
                return pack_f2_bf16_u32(__bfloat162float(q[base + col]) * attn_scale,
                                        __bfloat162float(q[base + col + 1]) * attn_scale);
            };
            q_frag[dk][0] = load_s(r0_valid, q_r0_base, c0);
            q_frag[dk][1] = load_s(r1_valid, q_r1_base, c0);
            q_frag[dk][2] = load_s(r0_valid, q_r0_base, c1);
            q_frag[dk][3] = load_s(r1_valid, q_r1_base, c1);
        }
    }

    float o_frag[kDN8][4];
    #pragma unroll
    for (int dn = 0; dn < kDN8; ++dn) {
        o_frag[dn][0] = o_frag[dn][1] = o_frag[dn][2] = o_frag[dn][3] = 0.0f;
    }
    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;

    int kv_begin = 0, kv_end = seq_len;
    if (window_half >= 0) {
        const int q_block_last = min(seq_len - 1, q_block_start + kBr - 1);
        kv_begin = max(0, q_block_start - window_half);
        kv_end   = min(seq_len, q_block_last + window_half + 1);
    }

    constexpr int kVecPerRow = kHeadDim / 8;

    for (int k_base = kv_begin; k_base < kv_end; k_base += kBc) {
        const int tile_len = min(kBc, kv_end - k_base);
        const int total_vecs = kBc * kVecPerRow;
        for (int idx = threadIdx.x; idx < total_vecs; idx += kThreads) {
            const int r = idx / kVecPerRow;
            const int v_col = (idx - r * kVecPerRow) * 8;
            uint4* sk_dst = reinterpret_cast<uint4*>(s_k + r * kSmemStride + v_col);
            uint4* sv_dst = reinterpret_cast<uint4*>(s_v + r * kSmemStride + v_col);
            if (r < tile_len) {
                const int64_t kv_global = seq_start + k_base + r;
                const int64_t kv_off    = (kv_global * num_kv_heads + head_kv) * kHeadDim + v_col;
                *sk_dst = *reinterpret_cast<const uint4*>(k + kv_off);
                *sv_dst = *reinterpret_cast<const uint4*>(v + kv_off);
            } else {
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                *sk_dst = z;
                *sv_dst = z;
            }
        }
        __syncthreads();

        float s_frag[kKN8][4];
        #pragma unroll
        for (int kn = 0; kn < kKN8; ++kn) {
            s_frag[kn][0] = s_frag[kn][1] = s_frag[kn][2] = s_frag[kn][3] = 0.0f;
        }

        #pragma unroll
        for (int dk = 0; dk < kDK16; ++dk) {
            const int d0 = dk * 16 + tid * 2;
            const int d1 = d0 + 8;
            #pragma unroll
            for (int kn = 0; kn < kKN8; ++kn) {
                const bf16* kr = s_k + (kn * 8 + gid) * kSmemStride;
                mma_m16n8k16_bf16(
                    s_frag[kn][0], s_frag[kn][1], s_frag[kn][2], s_frag[kn][3],
                    q_frag[dk][0], q_frag[dk][1], q_frag[dk][2], q_frag[dk][3],
                    *reinterpret_cast<const uint32_t*>(kr + d0),
                    *reinterpret_cast<const uint32_t*>(kr + d1),
                    s_frag[kn][0], s_frag[kn][1], s_frag[kn][2], s_frag[kn][3]);
            }
        }

        float m0_tile = -1e30f, m1_tile = -1e30f;
        #pragma unroll
        for (int kn = 0; kn < kKN8; ++kn) {
            const int col0 = k_base + kn * 8 + tid * 2;
            const int col1 = col0 + 1;
            if (!((col0 < kv_end) && (window_half < 0 || abs(r0_local - col0) <= window_half))) s_frag[kn][0] = -1e30f;
            if (!((col1 < kv_end) && (window_half < 0 || abs(r0_local - col1) <= window_half))) s_frag[kn][1] = -1e30f;
            if (!((col0 < kv_end) && (window_half < 0 || abs(r1_local - col0) <= window_half))) s_frag[kn][2] = -1e30f;
            if (!((col1 < kv_end) && (window_half < 0 || abs(r1_local - col1) <= window_half))) s_frag[kn][3] = -1e30f;
            m0_tile = fmaxf(m0_tile, fmaxf(s_frag[kn][0], s_frag[kn][1]));
            m1_tile = fmaxf(m1_tile, fmaxf(s_frag[kn][2], s_frag[kn][3]));
        }
        m0_tile = group4_max(m0_tile);
        m1_tile = group4_max(m1_tile);

        const float m0_new = fmaxf(m0, m0_tile);
        const float m1_new = fmaxf(m1, m1_tile);
        const float alpha0 = (m0 > -1e29f && m0_new > -1e29f) ? expf(m0 - m0_new) : 1.0f;
        const float alpha1 = (m1 > -1e29f && m1_new > -1e29f) ? expf(m1 - m1_new) : 1.0f;

        l0 *= alpha0; l1 *= alpha1;
        #pragma unroll
        for (int dn = 0; dn < kDN8; ++dn) {
            o_frag[dn][0] *= alpha0; o_frag[dn][1] *= alpha0;
            o_frag[dn][2] *= alpha1; o_frag[dn][3] *= alpha1;
        }

        uint32_t p_frag[kKK16][4];
        float l0_tile = 0.0f, l1_tile = 0.0f;
        #pragma unroll
        for (int kk = 0; kk < kKK16; ++kk) {
            const int kn0 = kk * 2, kn1 = kn0 + 1;
            const float p00 = (s_frag[kn0][0] > -1e29f) ? expf(s_frag[kn0][0] - m0_new) : 0.0f;
            const float p01 = (s_frag[kn0][1] > -1e29f) ? expf(s_frag[kn0][1] - m0_new) : 0.0f;
            const float p10 = (s_frag[kn0][2] > -1e29f) ? expf(s_frag[kn0][2] - m1_new) : 0.0f;
            const float p11 = (s_frag[kn0][3] > -1e29f) ? expf(s_frag[kn0][3] - m1_new) : 0.0f;
            const float p02 = (s_frag[kn1][0] > -1e29f) ? expf(s_frag[kn1][0] - m0_new) : 0.0f;
            const float p03 = (s_frag[kn1][1] > -1e29f) ? expf(s_frag[kn1][1] - m0_new) : 0.0f;
            const float p12 = (s_frag[kn1][2] > -1e29f) ? expf(s_frag[kn1][2] - m1_new) : 0.0f;
            const float p13 = (s_frag[kn1][3] > -1e29f) ? expf(s_frag[kn1][3] - m1_new) : 0.0f;
            l0_tile += (p00 + p01) + (p02 + p03);
            l1_tile += (p10 + p11) + (p12 + p13);
            p_frag[kk][0] = pack_f2_bf16_u32(p00, p01);
            p_frag[kk][1] = pack_f2_bf16_u32(p10, p11);
            p_frag[kk][2] = pack_f2_bf16_u32(p02, p03);
            p_frag[kk][3] = pack_f2_bf16_u32(p12, p13);
        }
        l0 += group4_sum(l0_tile); l1 += group4_sum(l1_tile);
        m0 = m0_new; m1 = m1_new;

        #pragma unroll
        for (int kk = 0; kk < kKK16; ++kk) {
            const int k0 = kk * 16 + tid * 2, k1 = k0 + 8;
            #pragma unroll
            for (int dn = 0; dn < kDN8; ++dn) {
                const int d_col = dn * 8 + gid;
                mma_m16n8k16_bf16(
                    o_frag[dn][0], o_frag[dn][1], o_frag[dn][2], o_frag[dn][3],
                    p_frag[kk][0], p_frag[kk][1], p_frag[kk][2], p_frag[kk][3],
                    pack_bf16_u32(s_v[k0 * kSmemStride + d_col], s_v[(k0 + 1) * kSmemStride + d_col]),
                    pack_bf16_u32(s_v[k1 * kSmemStride + d_col], s_v[(k1 + 1) * kSmemStride + d_col]),
                    o_frag[dn][0], o_frag[dn][1], o_frag[dn][2], o_frag[dn][3]);
            }
        }
        __syncthreads();
    }

    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    const int64_t o_r0_base = (static_cast<int64_t>(seq_start + r0_local) * num_heads + head_q) * kHeadDim;
    const int64_t o_r1_base = (static_cast<int64_t>(seq_start + r1_local) * num_heads + head_q) * kHeadDim;

    #pragma unroll
    for (int dn = 0; dn < kDN8; ++dn) {
        const int col = dn * 8 + tid * 2;
        if (r0_valid) {
            *reinterpret_cast<uint32_t*>(out + o_r0_base + col) =
                pack_f2_bf16_u32(clamp_if(o_frag[dn][0] * inv_l0, out_clamp),
                                 clamp_if(o_frag[dn][1] * inv_l0, out_clamp));
        }
        if (r1_valid) {
            *reinterpret_cast<uint32_t*>(out + o_r1_base + col) =
                pack_f2_bf16_u32(clamp_if(o_frag[dn][2] * inv_l1, out_clamp),
                                 clamp_if(o_frag[dn][3] * inv_l1, out_clamp));
        }
    }
}

// -----------------------------------------------------------------------------
// Fast Path B (head_dim = 256, 512): Zero-Spill Split-D 4-Warp Tensor Core FA2!
// - 4 Warps (128 threads) cooperatively process Br = 16 Q rows, Bc = 32 K/V rows.
// - Each Warp owns D_slice = kHeadDim / 4 columns of Q and O (64d for 256, 128d for 512)
//   -> ZERO register spill (~75 regs for d=256, ~115 regs for d=512)!
// - SMEM reuses one s_kv[32, D+8] buffer for K then V, plus tiny s_scores[4, 16*32] = 8 KB:
//   Total SMEM = 24.9 KB (d=256) / 41.3 KB (d=512) -> High Blackwell occupancy!
// -----------------------------------------------------------------------------
template <int kHeadDim, int kBc = 32>
__global__ void varlen_flash_attn_tc_splitd_kernel(
    const bf16*    __restrict__ q,
    const bf16*    __restrict__ k,
    const bf16*    __restrict__ v,
    const int32_t* __restrict__ cu_seqlens,
    bf16*          __restrict__ out,
    int32_t                     num_heads,
    int32_t                     num_kv_heads,
    float                       attn_scale,
    int32_t                     window_half,
    ClampRange                  out_clamp) {

    constexpr int kWarps      = 4;
    constexpr int kThreads    = kWarps * 32;
    constexpr int kBr         = 16;                // 16 Q rows shared across 4 warps
    constexpr int kDSlice     = kHeadDim / kWarps; // 64 (for d=256) or 128 (for d=512)
    constexpr int kDK16       = kDSlice / 16;      // 4 or 8
    constexpr int kDN8        = kDSlice / 8;       // 8 or 16
    constexpr int kKN8        = kBc / 8;           // 4
    constexpr int kKK16       = kBc / 16;          // 2
    constexpr int kSmemStride = kHeadDim + 8;

    __shared__ bf16  s_kv[kBc * kSmemStride];      // 16.9 KB (d=256) or 33.3 KB (d=512)
    __shared__ float s_scores[kWarps][kBr * kBc];  // 8.0 KB

    const int q_tile_idx = blockIdx.x;
    const int head_q     = blockIdx.y;
    const int batch_id   = blockIdx.z;

    const int seq_start = cu_seqlens[batch_id];
    const int seq_end   = cu_seqlens[batch_id + 1];
    const int seq_len   = seq_end - seq_start;

    const int q_block_start = q_tile_idx * kBr;
    if (q_block_start >= seq_len) return;

    const int wid     = threadIdx.x >> 5;  // 0..3 -> owns dims [wid*kDSlice .. (wid+1)*kDSlice)
    const int lane    = threadIdx.x & 31;  // 0..31
    const int gid     = lane >> 2;         // 0..7
    const int tid     = lane & 3;          // 0..3
    const int d_start = wid * kDSlice;

    const int r0_local  = q_block_start + gid;
    const int r1_local  = q_block_start + gid + 8;
    const bool r0_valid = (r0_local < seq_len);
    const bool r1_valid = (r1_local < seq_len);

    const int head_kv = head_q / (num_heads / num_kv_heads);

    // 1. Load this warp's 16 x kDSlice Q slice ONCE into registers
    uint32_t q_frag[kDK16][4];
    const int64_t q_r0_base = (static_cast<int64_t>(seq_start + r0_local) * num_heads + head_q) * kHeadDim + d_start;
    const int64_t q_r1_base = (static_cast<int64_t>(seq_start + r1_local) * num_heads + head_q) * kHeadDim + d_start;

    #pragma unroll
    for (int dk = 0; dk < kDK16; ++dk) {
        const int c0 = dk * 16 + tid * 2;
        const int c1 = c0 + 8;
        if (attn_scale == 1.0f) {
            q_frag[dk][0] = r0_valid ? *reinterpret_cast<const uint32_t*>(q + q_r0_base + c0) : 0u;
            q_frag[dk][1] = r1_valid ? *reinterpret_cast<const uint32_t*>(q + q_r1_base + c0) : 0u;
            q_frag[dk][2] = r0_valid ? *reinterpret_cast<const uint32_t*>(q + q_r0_base + c1) : 0u;
            q_frag[dk][3] = r1_valid ? *reinterpret_cast<const uint32_t*>(q + q_r1_base + c1) : 0u;
        } else {
            auto load_s = [&](bool valid, int64_t base, int col) -> uint32_t {
                if (!valid) return 0u;
                return pack_f2_bf16_u32(__bfloat162float(q[base + col]) * attn_scale,
                                        __bfloat162float(q[base + col + 1]) * attn_scale);
            };
            q_frag[dk][0] = load_s(r0_valid, q_r0_base, c0);
            q_frag[dk][1] = load_s(r1_valid, q_r1_base, c0);
            q_frag[dk][2] = load_s(r0_valid, q_r0_base, c1);
            q_frag[dk][3] = load_s(r1_valid, q_r1_base, c1);
        }
    }

    // Output accumulator for this warp's kDSlice columns
    float o_frag[kDN8][4];
    #pragma unroll
    for (int dn = 0; dn < kDN8; ++dn) {
        o_frag[dn][0] = o_frag[dn][1] = o_frag[dn][2] = o_frag[dn][3] = 0.0f;
    }
    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;

    int kv_begin = 0, kv_end = seq_len;
    if (window_half >= 0) {
        const int q_block_last = min(seq_len - 1, q_block_start + kBr - 1);
        kv_begin = max(0, q_block_start - window_half);
        kv_end   = min(seq_len, q_block_last + window_half + 1);
    }

    constexpr int kVecPerRow = kHeadDim / 8;
    constexpr int kTotalVecs = kBc * kVecPerRow;

    for (int k_base = kv_begin; k_base < kv_end; k_base += kBc) {
        const int tile_len = min(kBc, kv_end - k_base);

        // 2. Cooperatively load K tile into s_kv using 128-bit vectorized loads
        for (int idx = threadIdx.x; idx < kTotalVecs; idx += kThreads) {
            const int r     = idx / kVecPerRow;
            const int v_col = (idx - r * kVecPerRow) * 8;
            uint4* dst = reinterpret_cast<uint4*>(s_kv + r * kSmemStride + v_col);
            if (r < tile_len) {
                const int64_t kv_global = seq_start + k_base + r;
                const int64_t kv_off    = (kv_global * num_kv_heads + head_kv) * kHeadDim + v_col;
                *dst = *reinterpret_cast<const uint4*>(k + kv_off);
            } else {
                *dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        // 3. Each warp computes its partial Q_slice @ K_slice^T via Tensor Core m16n8k16
        float s_part[kKN8][4];
        #pragma unroll
        for (int kn = 0; kn < kKN8; ++kn) {
            s_part[kn][0] = s_part[kn][1] = s_part[kn][2] = s_part[kn][3] = 0.0f;
        }

        #pragma unroll
        for (int dk = 0; dk < kDK16; ++dk) {
            const int d0 = d_start + dk * 16 + tid * 2;
            const int d1 = d0 + 8;
            #pragma unroll
            for (int kn = 0; kn < kKN8; ++kn) {
                const bf16* kr = s_kv + (kn * 8 + gid) * kSmemStride;
                mma_m16n8k16_bf16(
                    s_part[kn][0], s_part[kn][1], s_part[kn][2], s_part[kn][3],
                    q_frag[dk][0], q_frag[dk][1], q_frag[dk][2], q_frag[dk][3],
                    *reinterpret_cast<const uint32_t*>(kr + d0),
                    *reinterpret_cast<const uint32_t*>(kr + d1),
                    s_part[kn][0], s_part[kn][1], s_part[kn][2], s_part[kn][3]);
            }
        }

        // Write partial scores into s_scores[wid][16, 32]
        #pragma unroll
        for (int kn = 0; kn < kKN8; ++kn) {
            const int c0 = kn * 8 + tid * 2;
            s_scores[wid][gid * kBc + c0]           = s_part[kn][0];
            s_scores[wid][gid * kBc + c0 + 1]       = s_part[kn][1];
            s_scores[wid][(gid + 8) * kBc + c0]     = s_part[kn][2];
            s_scores[wid][(gid + 8) * kBc + c0 + 1] = s_part[kn][3];
        }
        __syncthreads(); // All warps done reading s_kv (K) AND done writing s_scores!

        // 4. Sum 4 partial scores + Mask + In-Register Online Softmax (all 4 warps compute identical P!)
        float s_frag[kKN8][4];
        float m0_tile = -1e30f, m1_tile = -1e30f;

        #pragma unroll
        for (int kn = 0; kn < kKN8; ++kn) {
            const int c0   = kn * 8 + tid * 2;
            const int col0 = k_base + c0;
            const int col1 = col0 + 1;

            const int i00 = gid * kBc + c0;
            const int i01 = i00 + 1;
            const int i10 = (gid + 8) * kBc + c0;
            const int i11 = i10 + 1;

            float v00 = s_scores[0][i00] + s_scores[1][i00] + s_scores[2][i00] + s_scores[3][i00];
            float v01 = s_scores[0][i01] + s_scores[1][i01] + s_scores[2][i01] + s_scores[3][i01];
            float v10 = s_scores[0][i10] + s_scores[1][i10] + s_scores[2][i10] + s_scores[3][i10];
            float v11 = s_scores[0][i11] + s_scores[1][i11] + s_scores[2][i11] + s_scores[3][i11];

            if (!((col0 < kv_end) && (window_half < 0 || abs(r0_local - col0) <= window_half))) v00 = -1e30f;
            if (!((col1 < kv_end) && (window_half < 0 || abs(r0_local - col1) <= window_half))) v01 = -1e30f;
            if (!((col0 < kv_end) && (window_half < 0 || abs(r1_local - col0) <= window_half))) v10 = -1e30f;
            if (!((col1 < kv_end) && (window_half < 0 || abs(r1_local - col1) <= window_half))) v11 = -1e30f;

            s_frag[kn][0] = v00;
            s_frag[kn][1] = v01;
            s_frag[kn][2] = v10;
            s_frag[kn][3] = v11;

            m0_tile = fmaxf(m0_tile, fmaxf(v00, v01));
            m1_tile = fmaxf(m1_tile, fmaxf(v10, v11));
        }

        m0_tile = group4_max(m0_tile);
        m1_tile = group4_max(m1_tile);

        const float m0_new = fmaxf(m0, m0_tile);
        const float m1_new = fmaxf(m1, m1_tile);
        const float alpha0 = (m0 > -1e29f && m0_new > -1e29f) ? expf(m0 - m0_new) : 1.0f;
        const float alpha1 = (m1 > -1e29f && m1_new > -1e29f) ? expf(m1 - m1_new) : 1.0f;

        l0 *= alpha0; l1 *= alpha1;
        #pragma unroll
        for (int dn = 0; dn < kDN8; ++dn) {
            o_frag[dn][0] *= alpha0; o_frag[dn][1] *= alpha0;
            o_frag[dn][2] *= alpha1; o_frag[dn][3] *= alpha1;
        }

        uint32_t p_frag[kKK16][4];
        float l0_tile = 0.0f, l1_tile = 0.0f;
        #pragma unroll
        for (int kk = 0; kk < kKK16; ++kk) {
            const int kn0 = kk * 2, kn1 = kn0 + 1;
            const float p00 = (s_frag[kn0][0] > -1e29f) ? expf(s_frag[kn0][0] - m0_new) : 0.0f;
            const float p01 = (s_frag[kn0][1] > -1e29f) ? expf(s_frag[kn0][1] - m0_new) : 0.0f;
            const float p10 = (s_frag[kn0][2] > -1e29f) ? expf(s_frag[kn0][2] - m1_new) : 0.0f;
            const float p11 = (s_frag[kn0][3] > -1e29f) ? expf(s_frag[kn0][3] - m1_new) : 0.0f;
            const float p02 = (s_frag[kn1][0] > -1e29f) ? expf(s_frag[kn1][0] - m0_new) : 0.0f;
            const float p03 = (s_frag[kn1][1] > -1e29f) ? expf(s_frag[kn1][1] - m0_new) : 0.0f;
            const float p12 = (s_frag[kn1][2] > -1e29f) ? expf(s_frag[kn1][2] - m1_new) : 0.0f;
            const float p13 = (s_frag[kn1][3] > -1e29f) ? expf(s_frag[kn1][3] - m1_new) : 0.0f;
            l0_tile += (p00 + p01) + (p02 + p03);
            l1_tile += (p10 + p11) + (p12 + p13);
            p_frag[kk][0] = pack_f2_bf16_u32(p00, p01);
            p_frag[kk][1] = pack_f2_bf16_u32(p10, p11);
            p_frag[kk][2] = pack_f2_bf16_u32(p02, p03);
            p_frag[kk][3] = pack_f2_bf16_u32(p12, p13);
        }
        l0 += group4_sum(l0_tile); l1 += group4_sum(l1_tile);
        m0 = m0_new; m1 = m1_new;

        // 5. Cooperatively load V tile into s_kv (reusing s_kv SMEM!)
        for (int idx = threadIdx.x; idx < kTotalVecs; idx += kThreads) {
            const int r     = idx / kVecPerRow;
            const int v_col = (idx - r * kVecPerRow) * 8;
            uint4* dst = reinterpret_cast<uint4*>(s_kv + r * kSmemStride + v_col);
            if (r < tile_len) {
                const int64_t kv_global = seq_start + k_base + r;
                const int64_t kv_off    = (kv_global * num_kv_heads + head_kv) * kHeadDim + v_col;
                *dst = *reinterpret_cast<const uint4*>(v + kv_off);
            } else {
                *dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        // 6. Tensor Core O_slice += P @ V_slice (completely independent per warp!)
        #pragma unroll
        for (int kk = 0; kk < kKK16; ++kk) {
            const int k0 = kk * 16 + tid * 2, k1 = k0 + 8;
            #pragma unroll
            for (int dn = 0; dn < kDN8; ++dn) {
                const int d_col = d_start + dn * 8 + gid;
                mma_m16n8k16_bf16(
                    o_frag[dn][0], o_frag[dn][1], o_frag[dn][2], o_frag[dn][3],
                    p_frag[kk][0], p_frag[kk][1], p_frag[kk][2], p_frag[kk][3],
                    pack_bf16_u32(s_kv[k0 * kSmemStride + d_col], s_kv[(k0 + 1) * kSmemStride + d_col]),
                    pack_bf16_u32(s_kv[k1 * kSmemStride + d_col], s_kv[(k1 + 1) * kSmemStride + d_col]),
                    o_frag[dn][0], o_frag[dn][1], o_frag[dn][2], o_frag[dn][3]);
            }
        }
        __syncthreads();
    }

    // 7. Each warp writes its own disjoint kDSlice columns to Out
    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    const int64_t o_r0_base = (static_cast<int64_t>(seq_start + r0_local) * num_heads + head_q) * kHeadDim + d_start;
    const int64_t o_r1_base = (static_cast<int64_t>(seq_start + r1_local) * num_heads + head_q) * kHeadDim + d_start;

    #pragma unroll
    for (int dn = 0; dn < kDN8; ++dn) {
        const int col = dn * 8 + tid * 2;
        if (r0_valid) {
            *reinterpret_cast<uint32_t*>(out + o_r0_base + col) =
                pack_f2_bf16_u32(clamp_if(o_frag[dn][0] * inv_l0, out_clamp),
                                 clamp_if(o_frag[dn][1] * inv_l0, out_clamp));
        }
        if (r1_valid) {
            *reinterpret_cast<uint32_t*>(out + o_r1_base + col) =
                pack_f2_bf16_u32(clamp_if(o_frag[dn][2] * inv_l1, out_clamp),
                                 clamp_if(o_frag[dn][3] * inv_l1, out_clamp));
        }
    }
}

// -----------------------------------------------------------------------------
// 6-in-1 Fused Vision 2D QKV Norm + 2D NeoX RoPE + Per-(Token,Head) FP8 E4M3 Quantization
// -----------------------------------------------------------------------------
__global__ void qkv_norm_rope_2d_fp8_kernel(
    const bf16*    __restrict__ qkv,
    const bf16*    __restrict__ q_norm,
    const bf16*    __restrict__ k_norm,
    const int32_t* __restrict__ pos_x,
    const int32_t* __restrict__ pos_y,
    fp8_e4m3*      __restrict__ q_out,
    fp8_e4m3*      __restrict__ k_out,
    fp8_e4m3*      __restrict__ v_out,
    float*         __restrict__ q_scale,
    float*         __restrict__ k_scale,
    float*         __restrict__ v_scale,
    int32_t                     num_heads,
    int32_t                     num_kv_heads,
    int32_t                     head_dim,
    float                       rope_theta,
    float                       eps,
    ClampRange                  q_clamp,
    ClampRange                  k_clamp,
    ClampRange                  v_clamp) {

    extern __shared__ float s_vec[]; // [head_dim]

    const int tok         = blockIdx.x;
    const int global_head = blockIdx.y;
    const int total_heads = num_heads + 2 * num_kv_heads;
    const int lane        = threadIdx.x;

    const bool is_q = (global_head < num_heads);
    const bool is_k = (!is_q && global_head < num_heads + num_kv_heads);

    const bf16* src = qkv + (static_cast<int64_t>(tok) * total_heads + global_head) * head_dim;
    const ClampRange c_range = is_q ? q_clamp : (is_k ? k_clamp : v_clamp);

    float sq = 0.0f;
    for (int i = lane; i < head_dim; i += 32) {
        float val = clamp_if(__bfloat162float(src[i]), c_range);
        s_vec[i] = val;
        sq += val * val;
    }
    const float sum_sq = warp_sum(sq);
    const float rsqrt  = rsqrtf(sum_sq / static_cast<float>(head_dim) + eps);

    if (!is_q && !is_k) {
        float local_max = 0.0f;
        for (int i = lane; i < head_dim; i += 32) {
            float val = s_vec[i] * rsqrt;
            s_vec[i] = val;
            local_max = fmaxf(local_max, fabsf(val));
        }
        const float amax  = warp_max(local_max);
        const float scale = fmaxf(amax / 448.0f, 1e-12f);
        const float inv_s = 1.0f / scale;

        const int v_head = global_head - num_heads - num_kv_heads;
        const int64_t head_idx = static_cast<int64_t>(tok) * num_kv_heads + v_head;
        if (lane == 0) v_scale[head_idx] = scale;
        fp8_e4m3* dst = v_out + head_idx * head_dim;
        for (int i = lane; i < head_dim; i += 32) {
            dst[i] = fp8_e4m3(fminf(fmaxf(s_vec[i] * inv_s, -448.0f), 448.0f));
        }
        return;
    }

    const bf16* w_norm = is_q ? q_norm : k_norm;
    for (int i = lane; i < head_dim; i += 32) {
        float val = s_vec[i] * rsqrt;
        if (w_norm != nullptr) val *= __bfloat162float(w_norm[i]);
        s_vec[i] = val;
    }
    __syncwarp();

    const int d_half  = head_dim >> 1;
    const int quarter = head_dim >> 2;
    const float px    = static_cast<float>(pos_x[tok]);
    const float py    = static_cast<float>(pos_y[tok]);

    float local_max = 0.0f;
    for (int i = lane; i < quarter; i += 32) {
        const float inv_freq = powf(rope_theta, -2.0f * static_cast<float>(i) / static_cast<float>(d_half));

        float sx, cx;
        __sincosf(px * inv_freq, &sx, &cx);
        const float x0 = s_vec[i], x1 = s_vec[i + quarter];
        const float rx0 = x0 * cx - x1 * sx;
        const float rx1 = x0 * sx + x1 * cx;
        s_vec[i]           = rx0;
        s_vec[i + quarter] = rx1;

        float sy, cy;
        __sincosf(py * inv_freq, &sy, &cy);
        const float y0 = s_vec[d_half + i], y1 = s_vec[d_half + i + quarter];
        const float ry0 = y0 * cy - y1 * sy;
        const float ry1 = y0 * sy + y1 * cy;
        s_vec[d_half + i]           = ry0;
        s_vec[d_half + i + quarter] = ry1;

        local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(rx0), fabsf(rx1)), fmaxf(fabsf(ry0), fabsf(ry1))));
    }
    __syncwarp();
    const float amax  = warp_max(local_max);
    const float scale = fmaxf(amax / 448.0f, 1e-12f);
    const float inv_s = 1.0f / scale;

    const int64_t head_idx = is_q
        ? (static_cast<int64_t>(tok) * num_heads + global_head)
        : (static_cast<int64_t>(tok) * num_kv_heads + (global_head - num_heads));
    if (lane == 0) {
        if (is_q) q_scale[head_idx] = scale;
        else      k_scale[head_idx] = scale;
    }
    fp8_e4m3* dst = (is_q ? q_out : k_out) + head_idx * head_dim;
    for (int i = lane; i < head_dim; i += 32) {
        dst[i] = fp8_e4m3(fminf(fmaxf(s_vec[i] * inv_s, -448.0f), 448.0f));
    }
}

// -----------------------------------------------------------------------------
// 6-in-1 Fused 1D QKV Norm + RoPE + Per-(Token,Head) FP8 E4M3 Quantization
// -----------------------------------------------------------------------------
__global__ void qkv_norm_rope_1d_fp8_kernel(
    const bf16*    __restrict__ qkv,
    const bf16*    __restrict__ q_norm,
    const bf16*    __restrict__ k_norm,
    const int32_t* __restrict__ pos_ids,
    fp8_e4m3*      __restrict__ q_out,
    fp8_e4m3*      __restrict__ k_out,
    fp8_e4m3*      __restrict__ v_out,
    float*         __restrict__ q_scale,
    float*         __restrict__ k_scale,
    float*         __restrict__ v_scale,
    int32_t                     num_heads,
    int32_t                     num_kv_heads,
    int32_t                     head_dim,
    int32_t                     n_rot,
    float                       freq_step, // -2.0f * log(rope_theta) / n_rot (eliminates slow powf!)
    float                       eps) {

    extern __shared__ float s_vec[]; // [head_dim]

    const int tok         = blockIdx.x;
    const int global_head = blockIdx.y;
    const int total_heads = num_heads + 2 * num_kv_heads;
    const int lane        = threadIdx.x;

    const bool is_q = (global_head < num_heads);
    const bool is_k = (!is_q && global_head < num_heads + num_kv_heads);

    const bf16* src = qkv + (static_cast<int64_t>(tok) * total_heads + global_head) * head_dim;

    float sq = 0.0f;
    for (int i = lane; i < head_dim; i += 32) {
        float val = __bfloat162float(src[i]);
        s_vec[i] = val;
        sq += val * val;
    }
    const float sum_sq = warp_sum(sq);
    const float rsqrt  = rsqrtf(sum_sq / static_cast<float>(head_dim) + eps);

    if (!is_q && !is_k) {
        // V: parameter-free RMSNorm + per-(token,head) FP8 E4M3 quantization
        float local_max = 0.0f;
        for (int i = lane; i < head_dim; i += 32) {
            float val = s_vec[i] * rsqrt;
            s_vec[i] = val;
            local_max = fmaxf(local_max, fabsf(val));
        }
        const float amax  = warp_max(local_max);
        const float scale = fmaxf(amax / 448.0f, 1e-12f);
        const float inv_s = 1.0f / scale;

        const int v_head = global_head - num_heads - num_kv_heads;
        const int64_t head_idx = static_cast<int64_t>(tok) * num_kv_heads + v_head;
        if (lane == 0) {
            v_scale[head_idx] = scale;
        }
        fp8_e4m3* dst = v_out + head_idx * head_dim;
        for (int i = lane; i < head_dim; i += 32) {
            float v = fminf(fmaxf(s_vec[i] * inv_s, -448.0f), 448.0f);
            dst[i] = fp8_e4m3(v);
        }
        return;
    }

    const bf16* w_norm = is_q ? q_norm : k_norm;
    for (int i = lane; i < head_dim; i += 32) {
        float val = s_vec[i] * rsqrt;
        if (w_norm != nullptr) {
            val *= __bfloat162float(w_norm[i]);
        }
        s_vec[i] = val;
    }
    __syncwarp();

    const int half_rot = n_rot >> 1;
    const float pos    = static_cast<float>(pos_ids[tok]);

    float local_max = 0.0f;
    for (int i = lane; i < half_rot; i += 32) {
        const float inv_freq = __expf(static_cast<float>(i) * freq_step);
        float s, c;
        __sincosf(pos * inv_freq, &s, &c);
        const float x0 = s_vec[i];
        const float x1 = s_vec[i + half_rot];
        const float r0 = x0 * c - x1 * s;
        const float r1 = x0 * s + x1 * c;
        s_vec[i]            = r0;
        s_vec[i + half_rot] = r1;
        local_max = fmaxf(local_max, fmaxf(fabsf(r0), fabsf(r1)));
    }
    for (int i = n_rot + lane; i < head_dim; i += 32) {
        local_max = fmaxf(local_max, fabsf(s_vec[i]));
    }
    __syncwarp();
    const float amax  = warp_max(local_max);
    const float scale = fmaxf(amax / 448.0f, 1e-12f);
    const float inv_s = 1.0f / scale;

    const int64_t head_idx = is_q
        ? (static_cast<int64_t>(tok) * num_heads + global_head)
        : (static_cast<int64_t>(tok) * num_kv_heads + (global_head - num_heads));
    if (lane == 0) {
        if (is_q) q_scale[head_idx] = scale;
        else      k_scale[head_idx] = scale;
    }
    fp8_e4m3* dst = (is_q ? q_out : k_out) + head_idx * head_dim;
    for (int i = lane; i < head_dim; i += 32) {
        float v = fminf(fmaxf(s_vec[i] * inv_s, -448.0f), 448.0f);
        dst[i] = fp8_e4m3(v);
    }
}

// -----------------------------------------------------------------------------
// Blackwell FP8 Fast Path A (head_dim = 64, 128): Full-D m16n8k32.e4m3 FA3-style
// 4 Warps (128 threads), Br = 64 Q rows (16 rows/warp), Bc = 64 (2x BF16 tile!).
// Zero SMEM bank conflicts (stride = D + 16), zero P-shuffle (V-row-matched gather).
// SMEM = 10.7 KB (d=64) / 18.9 KB (d=128).
// -----------------------------------------------------------------------------
template <int kHeadDim, int kBc = 64, bool kMxFp8Out = false>
__global__ void varlen_flash_attn_fp8_kernel(
    const fp8_e4m3* __restrict__ q,
    const fp8_e4m3* __restrict__ k,
    const fp8_e4m3* __restrict__ v,
    const float*    __restrict__ q_scale,
    const float*    __restrict__ k_scale,
    const float*    __restrict__ v_scale,
    const int32_t*  __restrict__ cu_seqlens,
    bf16*           __restrict__ out,
    fp8_e4m3*       __restrict__ out_fp8,
    uint8_t*        __restrict__ out_sf,
    int32_t                      num_heads,
    int32_t                      num_kv_heads,
    float                        attn_scale,
    int32_t                      window_half,
    ClampRange                   out_clamp) {

    constexpr int kWarps      = 4;
    constexpr int kThreads    = kWarps * 32;
    constexpr int kBr         = kWarps * 16;   // 64 Q rows
    constexpr int kDK32       = kHeadDim / 32; // 2 or 4
    constexpr int kDN8        = kHeadDim / 8;  // 8 or 16
    constexpr int kKN8        = kBc / 8;       // 8
    constexpr int kKK32       = kBc / 32;      // 2
    constexpr int kSmemStride = kHeadDim + 16; // 16B aligned + 100% conflict-free!

    __shared__ fp8_e4m3 s_k[kBc * kSmemStride];
    __shared__ fp8_e4m3 s_v[kBc * kSmemStride];
    __shared__ float    s_ks[kBc];
    __shared__ float    s_vs[kBc];

    const int q_tile_idx = blockIdx.x;
    const int head_q     = blockIdx.y;
    const int batch_id   = blockIdx.z;

    const int seq_start = cu_seqlens[batch_id];
    const int seq_end   = cu_seqlens[batch_id + 1];
    const int seq_len   = seq_end - seq_start;

    const int q_block_start = q_tile_idx * kBr;
    if (q_block_start >= seq_len) return;

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tid  = lane & 3;

    const int q_warp_start = q_block_start + wid * 16;
    const int r0_local     = q_warp_start + gid;
    const int r1_local     = q_warp_start + gid + 8;
    const bool r0_valid    = (r0_local < seq_len);
    const bool r1_valid    = (r1_local < seq_len);

    const int head_kv = head_q / (num_heads / num_kv_heads);

    const float sq0_attn = (r0_valid ? q_scale[static_cast<int64_t>(seq_start + r0_local) * num_heads + head_q] : 0.0f) * attn_scale;
    const float sq1_attn = (r1_valid ? q_scale[static_cast<int64_t>(seq_start + r1_local) * num_heads + head_q] : 0.0f) * attn_scale;

    uint32_t q_frag[kDK32][4];
    const int64_t q_r0_base = (static_cast<int64_t>(seq_start + r0_local) * num_heads + head_q) * kHeadDim;
    const int64_t q_r1_base = (static_cast<int64_t>(seq_start + r1_local) * num_heads + head_q) * kHeadDim;

    #pragma unroll
    for (int dk = 0; dk < kDK32; ++dk) {
        const int c0 = dk * 32 + tid * 4;
        const int c1 = c0 + 16;
        q_frag[dk][0] = r0_valid ? *reinterpret_cast<const uint32_t*>(q + q_r0_base + c0) : 0u;
        q_frag[dk][1] = r1_valid ? *reinterpret_cast<const uint32_t*>(q + q_r1_base + c0) : 0u;
        q_frag[dk][2] = r0_valid ? *reinterpret_cast<const uint32_t*>(q + q_r0_base + c1) : 0u;
        q_frag[dk][3] = r1_valid ? *reinterpret_cast<const uint32_t*>(q + q_r1_base + c1) : 0u;
    }

    float o_frag[kDN8][4];
    #pragma unroll
    for (int dn = 0; dn < kDN8; ++dn) {
        o_frag[dn][0] = o_frag[dn][1] = o_frag[dn][2] = o_frag[dn][3] = 0.0f;
    }
    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;
    float v_scale_run = 0.0f;

    int kv_begin = 0, kv_end = seq_len;
    if (window_half >= 0) {
        const int q_block_last = min(seq_len - 1, q_block_start + kBr - 1);
        kv_begin = max(0, q_block_start - window_half);
        kv_end   = min(seq_len, q_block_last + window_half + 1);
    }

    constexpr int kVecPerRow = kHeadDim / 16; // 16 x fp8 = 16 bytes = uint4
    constexpr int kTotalVecs = kBc * kVecPerRow;

    for (int k_base = kv_begin; k_base < kv_end; k_base += kBc) {
        const int tile_len = min(kBc, kv_end - k_base);
        for (int idx = threadIdx.x; idx < kTotalVecs; idx += kThreads) {
            const int r     = idx / kVecPerRow;
            const int v_col = (idx - r * kVecPerRow) * 16;
            uint4* sk_dst = reinterpret_cast<uint4*>(s_k + r * kSmemStride + v_col);
            uint4* sv_dst = reinterpret_cast<uint4*>(s_v + r * kSmemStride + v_col);
            if (r < tile_len) {
                const int64_t kv_global = seq_start + k_base + r;
                const int64_t kv_off    = (kv_global * num_kv_heads + head_kv) * kHeadDim + v_col;
                *sk_dst = *reinterpret_cast<const uint4*>(k + kv_off);
                *sv_dst = *reinterpret_cast<const uint4*>(v + kv_off);
            } else {
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                *sk_dst = z;
                *sv_dst = z;
            }
        }
        if (threadIdx.x < kBc) {
            const int r = threadIdx.x;
            if (r < tile_len) {
                const int64_t h_idx = static_cast<int64_t>(seq_start + k_base + r) * num_kv_heads + head_kv;
                s_ks[r] = k_scale[h_idx];
                s_vs[r] = v_scale[h_idx];
            } else {
                s_ks[r] = 0.0f;
                s_vs[r] = 0.0f;
            }
        }
        __syncthreads();

        float s_frag[kKN8][4];
        #pragma unroll
        for (int kn = 0; kn < kKN8; ++kn) {
            s_frag[kn][0] = s_frag[kn][1] = s_frag[kn][2] = s_frag[kn][3] = 0.0f;
        }

        #pragma unroll
        for (int dk = 0; dk < kDK32; ++dk) {
            const int d0 = dk * 32 + tid * 4;
            const int d1 = d0 + 16;
            #pragma unroll
            for (int kn = 0; kn < kKN8; ++kn) {
                const fp8_e4m3* kr = s_k + (kn * 8 + gid) * kSmemStride;
                mma_m16n8k32_e4m3(
                    s_frag[kn][0], s_frag[kn][1], s_frag[kn][2], s_frag[kn][3],
                    q_frag[dk][0], q_frag[dk][1], q_frag[dk][2], q_frag[dk][3],
                    *reinterpret_cast<const uint32_t*>(kr + d0),
                    *reinterpret_cast<const uint32_t*>(kr + d1),
                    s_frag[kn][0], s_frag[kn][1], s_frag[kn][2], s_frag[kn][3]);
            }
        }

        float m0_tile = -1e30f, m1_tile = -1e30f;
        #pragma unroll
        for (int kn = 0; kn < kKN8; ++kn) {
            const int c0   = kn * 8 + tid * 2;
            const int col0 = k_base + c0;
            const int col1 = col0 + 1;
            const float ks0 = s_ks[c0];
            const float ks1 = s_ks[c0 + 1];

            s_frag[kn][0] = ((col0 < kv_end) && (window_half < 0 || abs(r0_local - col0) <= window_half))
                ? (s_frag[kn][0] * sq0_attn * ks0) : -1e30f;
            s_frag[kn][1] = ((col1 < kv_end) && (window_half < 0 || abs(r0_local - col1) <= window_half))
                ? (s_frag[kn][1] * sq0_attn * ks1) : -1e30f;
            s_frag[kn][2] = ((col0 < kv_end) && (window_half < 0 || abs(r1_local - col0) <= window_half))
                ? (s_frag[kn][2] * sq1_attn * ks0) : -1e30f;
            s_frag[kn][3] = ((col1 < kv_end) && (window_half < 0 || abs(r1_local - col1) <= window_half))
                ? (s_frag[kn][3] * sq1_attn * ks1) : -1e30f;

            m0_tile = fmaxf(m0_tile, fmaxf(s_frag[kn][0], s_frag[kn][1]));
            m1_tile = fmaxf(m1_tile, fmaxf(s_frag[kn][2], s_frag[kn][3]));
        }
        m0_tile = group4_max(m0_tile);
        m1_tile = group4_max(m1_tile);

        float vs_local = 0.0f;
        #pragma unroll
        for (int r = lane; r < kBc; r += 32) vs_local = fmaxf(vs_local, s_vs[r]);
        const float v_scale_tile = fmaxf(warp_max(vs_local), 1e-12f);
        const float v_scale_new  = fmaxf(v_scale_run, v_scale_tile);
        const float v_ratio      = (v_scale_run > 0.0f) ? (v_scale_run / v_scale_new) : 0.0f;
        const float inv_vs_new   = 448.0f / v_scale_new;

        const float m0_new = fmaxf(m0, m0_tile);
        const float m1_new = fmaxf(m1, m1_tile);
        const float alpha0 = (m0 > -1e29f && m0_new > -1e29f) ? expf(m0 - m0_new) : 1.0f;
        const float alpha1 = (m1 > -1e29f && m1_new > -1e29f) ? expf(m1 - m1_new) : 1.0f;
        const float o_scale0 = alpha0 * v_ratio;
        const float o_scale1 = alpha1 * v_ratio;

        l0 *= alpha0; l1 *= alpha1;
        #pragma unroll
        for (int dn = 0; dn < kDN8; ++dn) {
            o_frag[dn][0] *= o_scale0; o_frag[dn][1] *= o_scale0;
            o_frag[dn][2] *= o_scale1; o_frag[dn][3] *= o_scale1;
        }

        uint32_t p_frag[kKK32][4];
        float l0_tile = 0.0f, l1_tile = 0.0f;
        #pragma unroll
        for (int kk = 0; kk < kKK32; ++kk) {
            const int kn0 = kk * 4, kn1 = kn0 + 1, kn2 = kn0 + 2, kn3 = kn0 + 3;
            const int c0  = kk * 32 + tid * 2;
            const float vs0 = s_vs[c0]      * inv_vs_new;
            const float vs1 = s_vs[c0 + 1]  * inv_vs_new;
            const float vs2 = s_vs[c0 + 8]  * inv_vs_new;
            const float vs3 = s_vs[c0 + 9]  * inv_vs_new;
            const float vs4 = s_vs[c0 + 16] * inv_vs_new;
            const float vs5 = s_vs[c0 + 17] * inv_vs_new;
            const float vs6 = s_vs[c0 + 24] * inv_vs_new;
            const float vs7 = s_vs[c0 + 25] * inv_vs_new;

            const float p00 = (s_frag[kn0][0] > -1e29f) ? expf(s_frag[kn0][0] - m0_new) : 0.0f;
            const float p01 = (s_frag[kn0][1] > -1e29f) ? expf(s_frag[kn0][1] - m0_new) : 0.0f;
            const float p02 = (s_frag[kn1][0] > -1e29f) ? expf(s_frag[kn1][0] - m0_new) : 0.0f;
            const float p03 = (s_frag[kn1][1] > -1e29f) ? expf(s_frag[kn1][1] - m0_new) : 0.0f;
            const float p04 = (s_frag[kn2][0] > -1e29f) ? expf(s_frag[kn2][0] - m0_new) : 0.0f;
            const float p05 = (s_frag[kn2][1] > -1e29f) ? expf(s_frag[kn2][1] - m0_new) : 0.0f;
            const float p06 = (s_frag[kn3][0] > -1e29f) ? expf(s_frag[kn3][0] - m0_new) : 0.0f;
            const float p07 = (s_frag[kn3][1] > -1e29f) ? expf(s_frag[kn3][1] - m0_new) : 0.0f;

            const float p10 = (s_frag[kn0][2] > -1e29f) ? expf(s_frag[kn0][2] - m1_new) : 0.0f;
            const float p11 = (s_frag[kn0][3] > -1e29f) ? expf(s_frag[kn0][3] - m1_new) : 0.0f;
            const float p12 = (s_frag[kn1][2] > -1e29f) ? expf(s_frag[kn1][2] - m1_new) : 0.0f;
            const float p13 = (s_frag[kn1][3] > -1e29f) ? expf(s_frag[kn1][3] - m1_new) : 0.0f;
            const float p14 = (s_frag[kn2][2] > -1e29f) ? expf(s_frag[kn2][2] - m1_new) : 0.0f;
            const float p15 = (s_frag[kn2][3] > -1e29f) ? expf(s_frag[kn2][3] - m1_new) : 0.0f;
            const float p16 = (s_frag[kn3][2] > -1e29f) ? expf(s_frag[kn3][2] - m1_new) : 0.0f;
            const float p17 = (s_frag[kn3][3] > -1e29f) ? expf(s_frag[kn3][3] - m1_new) : 0.0f;

            l0_tile += ((p00 + p01) + (p02 + p03)) + ((p04 + p05) + (p06 + p07));
            l1_tile += ((p10 + p11) + (p12 + p13)) + ((p14 + p15) + (p16 + p17));

            p_frag[kk][0] = pack_f4_e4m3_u32(p00 * vs0, p01 * vs1, p02 * vs2, p03 * vs3);
            p_frag[kk][1] = pack_f4_e4m3_u32(p10 * vs0, p11 * vs1, p12 * vs2, p13 * vs3);
            p_frag[kk][2] = pack_f4_e4m3_u32(p04 * vs4, p05 * vs5, p06 * vs6, p07 * vs7);
            p_frag[kk][3] = pack_f4_e4m3_u32(p14 * vs4, p15 * vs5, p16 * vs6, p17 * vs7);
        }
        l0 += group4_sum(l0_tile); l1 += group4_sum(l1_tile);
        m0 = m0_new; m1 = m1_new;
        v_scale_run = v_scale_new;

        #pragma unroll
        for (int kk = 0; kk < kKK32; ++kk) {
            const int k0 = kk * 32 + tid * 2;
            #pragma unroll
            for (int dn = 0; dn < kDN8; ++dn) {
                const int d_col = dn * 8 + gid;
                const uint32_t vb0 = pack_fp8x4_u32(
                    s_v[(k0 + 0)  * kSmemStride + d_col], s_v[(k0 + 1)  * kSmemStride + d_col],
                    s_v[(k0 + 8)  * kSmemStride + d_col], s_v[(k0 + 9)  * kSmemStride + d_col]);
                const uint32_t vb1 = pack_fp8x4_u32(
                    s_v[(k0 + 16) * kSmemStride + d_col], s_v[(k0 + 17) * kSmemStride + d_col],
                    s_v[(k0 + 24) * kSmemStride + d_col], s_v[(k0 + 25) * kSmemStride + d_col]);
                mma_m16n8k32_e4m3(
                    o_frag[dn][0], o_frag[dn][1], o_frag[dn][2], o_frag[dn][3],
                    p_frag[kk][0], p_frag[kk][1], p_frag[kk][2], p_frag[kk][3],
                    vb0, vb1,
                    o_frag[dn][0], o_frag[dn][1], o_frag[dn][2], o_frag[dn][3]);
            }
        }
        __syncthreads();
    }

    const float out_s0 = (l0 > 0.0f) ? (v_scale_run / (448.0f * l0)) : 0.0f;
    const float out_s1 = (l1 > 0.0f) ? (v_scale_run / (448.0f * l1)) : 0.0f;
    const int64_t o_r0_base = (static_cast<int64_t>(seq_start + r0_local) * num_heads + head_q) * kHeadDim;
    const int64_t o_r1_base = (static_cast<int64_t>(seq_start + r1_local) * num_heads + head_q) * kHeadDim;

    if constexpr (kMxFp8Out) {
        const int32_t k_tiles = ((num_heads * kHeadDim) / 32 + 3) / 4;
        const int32_t kb_head = (head_q * kHeadDim) / 32;
        #pragma unroll
        for (int kb_l = 0; kb_l < kDN8 / 4; ++kb_l) {
            const int dn0 = kb_l * 4;
            float v0[8], v1[8];
            float amax0 = 0.0f, amax1 = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                v0[2 * j]     = clamp_if(o_frag[dn0 + j][0] * out_s0, out_clamp);
                v0[2 * j + 1] = clamp_if(o_frag[dn0 + j][1] * out_s0, out_clamp);
                v1[2 * j]     = clamp_if(o_frag[dn0 + j][2] * out_s1, out_clamp);
                v1[2 * j + 1] = clamp_if(o_frag[dn0 + j][3] * out_s1, out_clamp);
                amax0 = fmaxf(amax0, fmaxf(fabsf(v0[2 * j]), fabsf(v0[2 * j + 1])));
                amax1 = fmaxf(amax1, fmaxf(fabsf(v1[2 * j]), fabsf(v1[2 * j + 1])));
            }
            const uint8_t e0 = mxfp8_amax_to_ue8m0(group4_max(amax0));
            const uint8_t e1 = mxfp8_amax_to_ue8m0(group4_max(amax1));
            const float inv0 = mxfp8_ue8m0_to_inv_scale(e0);
            const float inv1 = mxfp8_ue8m0_to_inv_scale(e1);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = (dn0 + j) * 8 + tid * 2;
                if (r0_valid) {
                    *reinterpret_cast<uint16_t*>(out_fp8 + o_r0_base + col) =
                        __nv_fp8x2_e4m3(make_float2(v0[2 * j] * inv0, v0[2 * j + 1] * inv0)).__x;
                }
                if (r1_valid) {
                    *reinterpret_cast<uint16_t*>(out_fp8 + o_r1_base + col) =
                        __nv_fp8x2_e4m3(make_float2(v1[2 * j] * inv1, v1[2 * j + 1] * inv1)).__x;
                }
            }
            if (tid == 0) {
                if (r0_valid) out_sf[mxfp8_sf_offset(seq_start + r0_local, kb_head + kb_l, k_tiles)] = e0;
                if (r1_valid) out_sf[mxfp8_sf_offset(seq_start + r1_local, kb_head + kb_l, k_tiles)] = e1;
            }
        }
    } else {
        #pragma unroll
        for (int dn = 0; dn < kDN8; ++dn) {
            const int col = dn * 8 + tid * 2;
            if (r0_valid) {
                *reinterpret_cast<uint32_t*>(out + o_r0_base + col) =
                    pack_f2_bf16_u32(clamp_if(o_frag[dn][0] * out_s0, out_clamp),
                                     clamp_if(o_frag[dn][1] * out_s0, out_clamp));
            }
            if (r1_valid) {
                *reinterpret_cast<uint32_t*>(out + o_r1_base + col) =
                    pack_f2_bf16_u32(clamp_if(o_frag[dn][2] * out_s1, out_clamp),
                                     clamp_if(o_frag[dn][3] * out_s1, out_clamp));
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Blackwell FP8 Fast Path B (head_dim = 256, 512): 2D-Tiled (QGroups x DSlices) m16n8k32.e4m3!
// - d=256: <256, 2, 2, 64> -> 4 Warps (128t), Br=32, Bc=64, 33.5 KB SMEM (2 blocks/SM!)
// - d=512: <512, 2, 4, 64> -> 8 Warps (256t), Br=32, Bc=64, 65.5 KB SMEM (2 warps/scheduler!)
// 4x less K/V HBM reads + 2x FP8 Tensor Core TFLOPS vs BF16 Br=16!
// -----------------------------------------------------------------------------
template <int kHeadDim, int kQGroups, int kDSlices, int kBc = 64, bool kMxFp8Out = false>
__global__ void varlen_flash_attn_fp8_splitd_kernel(
    const fp8_e4m3* __restrict__ q,
    const fp8_e4m3* __restrict__ k,
    const fp8_e4m3* __restrict__ v,
    const float*    __restrict__ q_scale,
    const float*    __restrict__ k_scale,
    const float*    __restrict__ v_scale,
    const int32_t*  __restrict__ cu_seqlens,
    bf16*           __restrict__ out,
    fp8_e4m3*       __restrict__ out_fp8,
    uint8_t*        __restrict__ out_sf,
    int32_t                      num_heads,
    int32_t                      num_kv_heads,
    float                        attn_scale,
    int32_t                      window_half,
    ClampRange                   out_clamp) {

    constexpr int kWarps      = kQGroups * kDSlices;
    constexpr int kThreads    = kWarps * 32;
    constexpr int kBr         = kQGroups * 16;     // 32 Q rows per block!
    constexpr int kDSlice     = kHeadDim / kDSlices; // 128 for both d=256 and d=512
    constexpr int kDK32       = kDSlice / 32;      // 4
    constexpr int kDN8        = kDSlice / 8;       // 16
    constexpr int kKN8        = kBc / 8;           // 8
    constexpr int kKK32       = kBc / 32;          // 2
    constexpr int kSmemStride = kHeadDim + 16;

    extern __shared__ char smem_raw[];
    fp8_e4m3* s_kv     = reinterpret_cast<fp8_e4m3*>(smem_raw);
    float*    s_scores = reinterpret_cast<float*>(smem_raw + kBc * kSmemStride);
    float*    s_ks     = s_scores + kQGroups * kDSlices * 16 * kBc;
    float*    s_vs     = s_ks + kBc;

    const int q_tile_idx = blockIdx.x;
    const int head_q     = blockIdx.y;
    const int batch_id   = blockIdx.z;

    const int seq_start = cu_seqlens[batch_id];
    const int seq_end   = cu_seqlens[batch_id + 1];
    const int seq_len   = seq_end - seq_start;

    const int q_block_start = q_tile_idx * kBr;
    if (q_block_start >= seq_len) return;

    const int wid     = threadIdx.x >> 5;
    const int q_grp   = wid / kDSlices;
    const int d_idx   = wid - q_grp * kDSlices;
    const int lane    = threadIdx.x & 31;
    const int gid     = lane >> 2;
    const int tid     = lane & 3;
    const int d_start = d_idx * kDSlice;

    const int r0_local  = q_block_start + q_grp * 16 + gid;
    const int r1_local  = r0_local + 8;
    const bool r0_valid = (r0_local < seq_len);
    const bool r1_valid = (r1_local < seq_len);

    const int head_kv = head_q / (num_heads / num_kv_heads);

    const float sq0_attn = (r0_valid ? q_scale[static_cast<int64_t>(seq_start + r0_local) * num_heads + head_q] : 0.0f) * attn_scale;
    const float sq1_attn = (r1_valid ? q_scale[static_cast<int64_t>(seq_start + r1_local) * num_heads + head_q] : 0.0f) * attn_scale;

    uint32_t q_frag[kDK32][4];
    const int64_t q_r0_base = (static_cast<int64_t>(seq_start + r0_local) * num_heads + head_q) * kHeadDim + d_start;
    const int64_t q_r1_base = (static_cast<int64_t>(seq_start + r1_local) * num_heads + head_q) * kHeadDim + d_start;

    #pragma unroll
    for (int dk = 0; dk < kDK32; ++dk) {
        const int c0 = dk * 32 + tid * 4;
        const int c1 = c0 + 16;
        q_frag[dk][0] = r0_valid ? *reinterpret_cast<const uint32_t*>(q + q_r0_base + c0) : 0u;
        q_frag[dk][1] = r1_valid ? *reinterpret_cast<const uint32_t*>(q + q_r1_base + c0) : 0u;
        q_frag[dk][2] = r0_valid ? *reinterpret_cast<const uint32_t*>(q + q_r0_base + c1) : 0u;
        q_frag[dk][3] = r1_valid ? *reinterpret_cast<const uint32_t*>(q + q_r1_base + c1) : 0u;
    }

    float o_frag[kDN8][4];
    #pragma unroll
    for (int dn = 0; dn < kDN8; ++dn) {
        o_frag[dn][0] = o_frag[dn][1] = o_frag[dn][2] = o_frag[dn][3] = 0.0f;
    }
    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;
    float v_scale_run = 0.0f;

    int kv_begin = 0, kv_end = seq_len;
    if (window_half >= 0) {
        const int q_block_last = min(seq_len - 1, q_block_start + kBr - 1);
        kv_begin = max(0, q_block_start - window_half);
        kv_end   = min(seq_len, q_block_last + window_half + 1);
    }

    constexpr int kVecPerRow = kHeadDim / 16;
    constexpr int kTotalVecs = kBc * kVecPerRow;

    for (int k_base = kv_begin; k_base < kv_end; k_base += kBc) {
        const int tile_len = min(kBc, kv_end - k_base);

        // 1. Cooperatively load K tile (128-bit uint4 = 16 x fp8/load) + K/V scales
        for (int idx = threadIdx.x; idx < kTotalVecs; idx += kThreads) {
            const int r     = idx / kVecPerRow;
            const int v_col = (idx - r * kVecPerRow) * 16;
            uint4* dst = reinterpret_cast<uint4*>(s_kv + r * kSmemStride + v_col);
            if (r < tile_len) {
                const int64_t kv_global = seq_start + k_base + r;
                const int64_t kv_off    = (kv_global * num_kv_heads + head_kv) * kHeadDim + v_col;
                *dst = *reinterpret_cast<const uint4*>(k + kv_off);
            } else {
                *dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (threadIdx.x < kBc) {
            const int r = threadIdx.x;
            if (r < tile_len) {
                const int64_t h_idx = static_cast<int64_t>(seq_start + k_base + r) * num_kv_heads + head_kv;
                s_ks[r] = k_scale[h_idx];
                s_vs[r] = v_scale[h_idx];
            } else {
                s_ks[r] = 0.0f;
                s_vs[r] = 0.0f;
            }
        }
        __syncthreads();

        // 2. Partial Q_slice @ K_slice^T via Blackwell FP8 m16n8k32
        float s_part[kKN8][4];
        #pragma unroll
        for (int kn = 0; kn < kKN8; ++kn) {
            s_part[kn][0] = s_part[kn][1] = s_part[kn][2] = s_part[kn][3] = 0.0f;
        }

        #pragma unroll
        for (int dk = 0; dk < kDK32; ++dk) {
            const int d0 = d_start + dk * 32 + tid * 4;
            const int d1 = d0 + 16;
            #pragma unroll
            for (int kn = 0; kn < kKN8; ++kn) {
                const fp8_e4m3* kr = s_kv + (kn * 8 + gid) * kSmemStride;
                mma_m16n8k32_e4m3(
                    s_part[kn][0], s_part[kn][1], s_part[kn][2], s_part[kn][3],
                    q_frag[dk][0], q_frag[dk][1], q_frag[dk][2], q_frag[dk][3],
                    *reinterpret_cast<const uint32_t*>(kr + d0),
                    *reinterpret_cast<const uint32_t*>(kr + d1),
                    s_part[kn][0], s_part[kn][1], s_part[kn][2], s_part[kn][3]);
            }
        }

        float* my_scores = s_scores + wid * (16 * kBc);
        #pragma unroll
        for (int kn = 0; kn < kKN8; ++kn) {
            const int c0 = kn * 8 + tid * 2;
            my_scores[gid * kBc + c0]           = s_part[kn][0];
            my_scores[gid * kBc + c0 + 1]       = s_part[kn][1];
            my_scores[(gid + 8) * kBc + c0]     = s_part[kn][2];
            my_scores[(gid + 8) * kBc + c0 + 1] = s_part[kn][3];
        }
        __syncthreads();

        // 3. Reduce kDSlices partials + dequantize Q/K scales + Mask + Online Dual-Rescaling Softmax
        float s_frag[kKN8][4];
        float m0_tile = -1e30f, m1_tile = -1e30f;

        #pragma unroll
        for (int kn = 0; kn < kKN8; ++kn) {
            const int c0   = kn * 8 + tid * 2;
            const int col0 = k_base + c0;
            const int col1 = col0 + 1;
            const int i00  = gid * kBc + c0;
            const int i10  = (gid + 8) * kBc + c0;

            float v00 = 0.0f, v01 = 0.0f, v10 = 0.0f, v11 = 0.0f;
            #pragma unroll
            for (int ds = 0; ds < kDSlices; ++ds) {
                const float* sc = s_scores + (q_grp * kDSlices + ds) * (16 * kBc);
                v00 += sc[i00];
                v01 += sc[i00 + 1];
                v10 += sc[i10];
                v11 += sc[i10 + 1];
            }

            const float ks0 = s_ks[c0];
            const float ks1 = s_ks[c0 + 1];
            v00 = ((col0 < kv_end) && (window_half < 0 || abs(r0_local - col0) <= window_half)) ? (v00 * sq0_attn * ks0) : -1e30f;
            v01 = ((col1 < kv_end) && (window_half < 0 || abs(r0_local - col1) <= window_half)) ? (v01 * sq0_attn * ks1) : -1e30f;
            v10 = ((col0 < kv_end) && (window_half < 0 || abs(r1_local - col0) <= window_half)) ? (v10 * sq1_attn * ks0) : -1e30f;
            v11 = ((col1 < kv_end) && (window_half < 0 || abs(r1_local - col1) <= window_half)) ? (v11 * sq1_attn * ks1) : -1e30f;

            s_frag[kn][0] = v00; s_frag[kn][1] = v01;
            s_frag[kn][2] = v10; s_frag[kn][3] = v11;
            m0_tile = fmaxf(m0_tile, fmaxf(v00, v01));
            m1_tile = fmaxf(m1_tile, fmaxf(v10, v11));
        }
        m0_tile = group4_max(m0_tile);
        m1_tile = group4_max(m1_tile);

        float vs_local = 0.0f;
        #pragma unroll
        for (int r = lane; r < kBc; r += 32) vs_local = fmaxf(vs_local, s_vs[r]);
        const float v_scale_tile = fmaxf(warp_max(vs_local), 1e-12f);
        const float v_scale_new  = fmaxf(v_scale_run, v_scale_tile);
        const float v_ratio      = (v_scale_run > 0.0f) ? (v_scale_run / v_scale_new) : 0.0f;
        const float inv_vs_new   = 448.0f / v_scale_new;

        const float m0_new   = fmaxf(m0, m0_tile);
        const float m1_new   = fmaxf(m1, m1_tile);
        const float alpha0   = (m0 > -1e29f && m0_new > -1e29f) ? expf(m0 - m0_new) : 1.0f;
        const float alpha1   = (m1 > -1e29f && m1_new > -1e29f) ? expf(m1 - m1_new) : 1.0f;
        const float o_scale0 = alpha0 * v_ratio;
        const float o_scale1 = alpha1 * v_ratio;

        l0 *= alpha0; l1 *= alpha1;
        #pragma unroll
        for (int dn = 0; dn < kDN8; ++dn) {
            o_frag[dn][0] *= o_scale0; o_frag[dn][1] *= o_scale0;
            o_frag[dn][2] *= o_scale1; o_frag[dn][3] *= o_scale1;
        }

        uint32_t p_frag[kKK32][4];
        float l0_tile = 0.0f, l1_tile = 0.0f;
        #pragma unroll
        for (int kk = 0; kk < kKK32; ++kk) {
            const int kn0 = kk * 4, kn1 = kn0 + 1, kn2 = kn0 + 2, kn3 = kn0 + 3;
            const int c0  = kk * 32 + tid * 2;
            const float vs0 = s_vs[c0]      * inv_vs_new;
            const float vs1 = s_vs[c0 + 1]  * inv_vs_new;
            const float vs2 = s_vs[c0 + 8]  * inv_vs_new;
            const float vs3 = s_vs[c0 + 9]  * inv_vs_new;
            const float vs4 = s_vs[c0 + 16] * inv_vs_new;
            const float vs5 = s_vs[c0 + 17] * inv_vs_new;
            const float vs6 = s_vs[c0 + 24] * inv_vs_new;
            const float vs7 = s_vs[c0 + 25] * inv_vs_new;

            const float p00 = (s_frag[kn0][0] > -1e29f) ? expf(s_frag[kn0][0] - m0_new) : 0.0f;
            const float p01 = (s_frag[kn0][1] > -1e29f) ? expf(s_frag[kn0][1] - m0_new) : 0.0f;
            const float p02 = (s_frag[kn1][0] > -1e29f) ? expf(s_frag[kn1][0] - m0_new) : 0.0f;
            const float p03 = (s_frag[kn1][1] > -1e29f) ? expf(s_frag[kn1][1] - m0_new) : 0.0f;
            const float p04 = (s_frag[kn2][0] > -1e29f) ? expf(s_frag[kn2][0] - m0_new) : 0.0f;
            const float p05 = (s_frag[kn2][1] > -1e29f) ? expf(s_frag[kn2][1] - m0_new) : 0.0f;
            const float p06 = (s_frag[kn3][0] > -1e29f) ? expf(s_frag[kn3][0] - m0_new) : 0.0f;
            const float p07 = (s_frag[kn3][1] > -1e29f) ? expf(s_frag[kn3][1] - m0_new) : 0.0f;

            const float p10 = (s_frag[kn0][2] > -1e29f) ? expf(s_frag[kn0][2] - m1_new) : 0.0f;
            const float p11 = (s_frag[kn0][3] > -1e29f) ? expf(s_frag[kn0][3] - m1_new) : 0.0f;
            const float p12 = (s_frag[kn1][2] > -1e29f) ? expf(s_frag[kn1][2] - m1_new) : 0.0f;
            const float p13 = (s_frag[kn1][3] > -1e29f) ? expf(s_frag[kn1][3] - m1_new) : 0.0f;
            const float p14 = (s_frag[kn2][2] > -1e29f) ? expf(s_frag[kn2][2] - m1_new) : 0.0f;
            const float p15 = (s_frag[kn2][3] > -1e29f) ? expf(s_frag[kn2][3] - m1_new) : 0.0f;
            const float p16 = (s_frag[kn3][2] > -1e29f) ? expf(s_frag[kn3][2] - m1_new) : 0.0f;
            const float p17 = (s_frag[kn3][3] > -1e29f) ? expf(s_frag[kn3][3] - m1_new) : 0.0f;

            l0_tile += ((p00 + p01) + (p02 + p03)) + ((p04 + p05) + (p06 + p07));
            l1_tile += ((p10 + p11) + (p12 + p13)) + ((p14 + p15) + (p16 + p17));

            p_frag[kk][0] = pack_f4_e4m3_u32(p00 * vs0, p01 * vs1, p02 * vs2, p03 * vs3);
            p_frag[kk][1] = pack_f4_e4m3_u32(p10 * vs0, p11 * vs1, p12 * vs2, p13 * vs3);
            p_frag[kk][2] = pack_f4_e4m3_u32(p04 * vs4, p05 * vs5, p06 * vs6, p07 * vs7);
            p_frag[kk][3] = pack_f4_e4m3_u32(p14 * vs4, p15 * vs5, p16 * vs6, p17 * vs7);
        }
        l0 += group4_sum(l0_tile); l1 += group4_sum(l1_tile);
        m0 = m0_new; m1 = m1_new;
        v_scale_run = v_scale_new;

        // 4. Cooperatively load V tile into s_kv (128-bit uint4 = 16 x fp8/load)
        for (int idx = threadIdx.x; idx < kTotalVecs; idx += kThreads) {
            const int r     = idx / kVecPerRow;
            const int v_col = (idx - r * kVecPerRow) * 16;
            uint4* dst = reinterpret_cast<uint4*>(s_kv + r * kSmemStride + v_col);
            if (r < tile_len) {
                const int64_t kv_global = seq_start + k_base + r;
                const int64_t kv_off    = (kv_global * num_kv_heads + head_kv) * kHeadDim + v_col;
                *dst = *reinterpret_cast<const uint4*>(v + kv_off);
            } else {
                *dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        // 5. Blackwell FP8 Tensor Core O_slice += P @ V_slice
        #pragma unroll
        for (int kk = 0; kk < kKK32; ++kk) {
            const int k0 = kk * 32 + tid * 2;
            #pragma unroll
            for (int dn = 0; dn < kDN8; ++dn) {
                const int d_col = d_start + dn * 8 + gid;
                const uint32_t vb0 = pack_fp8x4_u32(
                    s_kv[(k0 + 0)  * kSmemStride + d_col], s_kv[(k0 + 1)  * kSmemStride + d_col],
                    s_kv[(k0 + 8)  * kSmemStride + d_col], s_kv[(k0 + 9)  * kSmemStride + d_col]);
                const uint32_t vb1 = pack_fp8x4_u32(
                    s_kv[(k0 + 16) * kSmemStride + d_col], s_kv[(k0 + 17) * kSmemStride + d_col],
                    s_kv[(k0 + 24) * kSmemStride + d_col], s_kv[(k0 + 25) * kSmemStride + d_col]);
                mma_m16n8k32_e4m3(
                    o_frag[dn][0], o_frag[dn][1], o_frag[dn][2], o_frag[dn][3],
                    p_frag[kk][0], p_frag[kk][1], p_frag[kk][2], p_frag[kk][3],
                    vb0, vb1,
                    o_frag[dn][0], o_frag[dn][1], o_frag[dn][2], o_frag[dn][3]);
            }
        }
        __syncthreads();
    }

    // 6. Write disjoint (q_grp, d_idx) output slice to Out (BF16 or Fused Blackwell MXFP8!)
    const float out_s0 = (l0 > 0.0f) ? (v_scale_run / (448.0f * l0)) : 0.0f;
    const float out_s1 = (l1 > 0.0f) ? (v_scale_run / (448.0f * l1)) : 0.0f;
    const int64_t o_r0_base = (static_cast<int64_t>(seq_start + r0_local) * num_heads + head_q) * kHeadDim + d_start;
    const int64_t o_r1_base = (static_cast<int64_t>(seq_start + r1_local) * num_heads + head_q) * kHeadDim + d_start;

    if constexpr (kMxFp8Out) {
        const int32_t k_tiles  = ((num_heads * kHeadDim) / 32 + 3) / 4;
        const int32_t kb_slice = (head_q * kHeadDim + d_start) / 32;
        #pragma unroll
        for (int kb_l = 0; kb_l < kDN8 / 4; ++kb_l) {
            const int dn0 = kb_l * 4;
            float v0[8], v1[8];
            float amax0 = 0.0f, amax1 = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                v0[2 * j]     = clamp_if(o_frag[dn0 + j][0] * out_s0, out_clamp);
                v0[2 * j + 1] = clamp_if(o_frag[dn0 + j][1] * out_s0, out_clamp);
                v1[2 * j]     = clamp_if(o_frag[dn0 + j][2] * out_s1, out_clamp);
                v1[2 * j + 1] = clamp_if(o_frag[dn0 + j][3] * out_s1, out_clamp);
                amax0 = fmaxf(amax0, fmaxf(fabsf(v0[2 * j]), fabsf(v0[2 * j + 1])));
                amax1 = fmaxf(amax1, fmaxf(fabsf(v1[2 * j]), fabsf(v1[2 * j + 1])));
            }
            const uint8_t e0 = mxfp8_amax_to_ue8m0(group4_max(amax0));
            const uint8_t e1 = mxfp8_amax_to_ue8m0(group4_max(amax1));
            const float inv0 = mxfp8_ue8m0_to_inv_scale(e0);
            const float inv1 = mxfp8_ue8m0_to_inv_scale(e1);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = (dn0 + j) * 8 + tid * 2;
                if (r0_valid) {
                    *reinterpret_cast<uint16_t*>(out_fp8 + o_r0_base + col) =
                        __nv_fp8x2_e4m3(make_float2(v0[2 * j] * inv0, v0[2 * j + 1] * inv0)).__x;
                }
                if (r1_valid) {
                    *reinterpret_cast<uint16_t*>(out_fp8 + o_r1_base + col) =
                        __nv_fp8x2_e4m3(make_float2(v1[2 * j] * inv1, v1[2 * j + 1] * inv1)).__x;
                }
            }
            if (tid == 0) {
                if (r0_valid) out_sf[mxfp8_sf_offset(seq_start + r0_local, kb_slice + kb_l, k_tiles)] = e0;
                if (r1_valid) out_sf[mxfp8_sf_offset(seq_start + r1_local, kb_slice + kb_l, k_tiles)] = e1;
            }
        }
    } else {
        #pragma unroll
        for (int dn = 0; dn < kDN8; ++dn) {
            const int col = dn * 8 + tid * 2;
            if (r0_valid) {
                *reinterpret_cast<uint32_t*>(out + o_r0_base + col) =
                    pack_f2_bf16_u32(clamp_if(o_frag[dn][0] * out_s0, out_clamp),
                                     clamp_if(o_frag[dn][1] * out_s0, out_clamp));
            }
            if (r1_valid) {
                *reinterpret_cast<uint32_t*>(out + o_r1_base + col) =
                    pack_f2_bf16_u32(clamp_if(o_frag[dn][2] * out_s1, out_clamp),
                                     clamp_if(o_frag[dn][3] * out_s1, out_clamp));
            }
        }
    }
}

} // namespace

void launch_qkv_norm_rope_2d(
    const bf16*    qkv,
    const bf16*    q_norm,
    const bf16*    k_norm,
    const int32_t* pos_x,
    const int32_t* pos_y,
    bf16*          q_out,
    bf16*          k_out,
    bf16*          v_out,
    int32_t        total_tokens,
    int32_t        num_heads,
    int32_t        num_kv_heads,
    int32_t        head_dim,
    float          rope_theta,
    float          eps,
    ClampRange     q_clamp,
    ClampRange     k_clamp,
    ClampRange     v_clamp,
    cudaStream_t   stream) {
    if (total_tokens <= 0) return;
    if ((head_dim % 4) != 0) {
        throw std::invalid_argument("launch_qkv_norm_rope_2d requires head_dim % 4 == 0");
    }

    dim3 grid(total_tokens, num_heads + 2 * num_kv_heads);
    const size_t smem = static_cast<size_t>(head_dim) * sizeof(float);
    qkv_norm_rope_2d_kernel<<<grid, 32, smem, stream>>>(
        qkv, q_norm, k_norm, pos_x, pos_y,
        q_out, k_out, v_out,
        num_heads, num_kv_heads, head_dim,
        rope_theta, eps, q_clamp, k_clamp, v_clamp);
    EG2_CUDA_CHECK(cudaGetLastError());
}

void launch_qkv_norm_rope_1d(
    const bf16*    qkv,
    const bf16*    q_norm,
    const bf16*    k_norm,
    const int32_t* pos_ids,
    bf16*          q_out,
    bf16*          k_out,
    bf16*          v_out,
    int32_t        total_tokens,
    int32_t        num_heads,
    int32_t        num_kv_heads,
    int32_t        head_dim,
    float          rope_theta,
    float          eps,
    cudaStream_t   stream,
    int32_t        n_rot) {
    if (total_tokens <= 0) return;
    if (n_rot <= 0) n_rot = head_dim;
    if ((n_rot % 2) != 0 || n_rot > head_dim) {
        throw std::invalid_argument("launch_qkv_norm_rope_1d invalid n_rot");
    }

    const float freq_step = -2.0f * std::log(rope_theta) / static_cast<float>(n_rot);
    dim3 grid(total_tokens, num_heads + 2 * num_kv_heads);
    const size_t smem = static_cast<size_t>(head_dim) * sizeof(float);
    qkv_norm_rope_1d_kernel<<<grid, 32, smem, stream>>>(
        qkv, q_norm, k_norm, pos_ids,
        q_out, k_out, v_out,
        num_heads, num_kv_heads, head_dim, n_rot,
        freq_step, eps);
    EG2_CUDA_CHECK(cudaGetLastError());
}

void launch_varlen_bidirectional_flash_attn(
    const bf16*    q,
    const bf16*    k,
    const bf16*    v,
    const int32_t* cu_seqlens,
    bf16*          out,
    int32_t        batch_size,
    int32_t        max_seqlen,
    int32_t        num_heads,
    int32_t        num_kv_heads,
    int32_t        head_dim,
    float          attn_scale,
    int32_t        window_half,
    ClampRange     out_clamp,
    cudaStream_t   stream) {
    if (batch_size <= 0 || max_seqlen <= 0) return;

    constexpr int kThreads = 128; // 4 Warps

    if (head_dim == 64 || head_dim == 128) {
        constexpr int kBr = 64;
        dim3 grid((max_seqlen + kBr - 1) / kBr, num_heads, batch_size);
        if (head_dim == 64) {
            varlen_flash_attn_tc_kernel<64, 32><<<grid, kThreads, 0, stream>>>(
                q, k, v, cu_seqlens, out, num_heads, num_kv_heads, attn_scale, window_half, out_clamp);
        } else {
            varlen_flash_attn_tc_kernel<128, 32><<<grid, kThreads, 0, stream>>>(
                q, k, v, cu_seqlens, out, num_heads, num_kv_heads, attn_scale, window_half, out_clamp);
        }
    } else if (head_dim == 256 || head_dim == 512) {
        constexpr int kBr = 16;
        dim3 grid((max_seqlen + kBr - 1) / kBr, num_heads, batch_size);
        if (head_dim == 256) {
            varlen_flash_attn_tc_splitd_kernel<256, 32><<<grid, kThreads, 0, stream>>>(
                q, k, v, cu_seqlens, out, num_heads, num_kv_heads, attn_scale, window_half, out_clamp);
        } else {
            varlen_flash_attn_tc_splitd_kernel<512, 32><<<grid, kThreads, 0, stream>>>(
                q, k, v, cu_seqlens, out, num_heads, num_kv_heads, attn_scale, window_half, out_clamp);
        }
    } else {
        throw std::invalid_argument("Unsupported head_dim in varlen_bidirectional_flash_attn");
    }
    EG2_CUDA_CHECK(cudaGetLastError());
}

void launch_qkv_norm_rope_2d_fp8(
    const bf16*    qkv,
    const bf16*    q_norm,
    const bf16*    k_norm,
    const int32_t* pos_x,
    const int32_t* pos_y,
    fp8_e4m3*      q_out,
    fp8_e4m3*      k_out,
    fp8_e4m3*      v_out,
    float*         q_scale,
    float*         k_scale,
    float*         v_scale,
    int32_t        total_tokens,
    int32_t        num_heads,
    int32_t        num_kv_heads,
    int32_t        head_dim,
    float          rope_theta,
    float          eps,
    ClampRange     q_clamp,
    ClampRange     k_clamp,
    ClampRange     v_clamp,
    cudaStream_t   stream) {
    if (total_tokens <= 0) return;
    if ((head_dim % 4) != 0) {
        throw std::invalid_argument("launch_qkv_norm_rope_2d_fp8 requires head_dim % 4 == 0");
    }

    dim3 grid(total_tokens, num_heads + 2 * num_kv_heads);
    const size_t smem = static_cast<size_t>(head_dim) * sizeof(float);
    qkv_norm_rope_2d_fp8_kernel<<<grid, 32, smem, stream>>>(
        qkv, q_norm, k_norm, pos_x, pos_y,
        q_out, k_out, v_out, q_scale, k_scale, v_scale,
        num_heads, num_kv_heads, head_dim,
        rope_theta, eps, q_clamp, k_clamp, v_clamp);
    EG2_CUDA_CHECK(cudaGetLastError());
}

void launch_qkv_norm_rope_1d_fp8(
    const bf16*    qkv,
    const bf16*    q_norm,
    const bf16*    k_norm,
    const int32_t* pos_ids,
    fp8_e4m3*      q_out,
    fp8_e4m3*      k_out,
    fp8_e4m3*      v_out,
    float*         q_scale,
    float*         k_scale,
    float*         v_scale,
    int32_t        total_tokens,
    int32_t        num_heads,
    int32_t        num_kv_heads,
    int32_t        head_dim,
    float          rope_theta,
    float          eps,
    cudaStream_t   stream,
    int32_t        n_rot) {
    if (total_tokens <= 0) return;
    if (n_rot <= 0) n_rot = head_dim;
    if ((n_rot % 2) != 0 || n_rot > head_dim) {
        throw std::invalid_argument("launch_qkv_norm_rope_1d_fp8 invalid n_rot");
    }

    const float freq_step = -2.0f * std::log(rope_theta) / static_cast<float>(n_rot);
    dim3 grid(total_tokens, num_heads + 2 * num_kv_heads);
    const size_t smem = static_cast<size_t>(head_dim) * sizeof(float);
    qkv_norm_rope_1d_fp8_kernel<<<grid, 32, smem, stream>>>(
        qkv, q_norm, k_norm, pos_ids,
        q_out, k_out, v_out,
        q_scale, k_scale, v_scale,
        num_heads, num_kv_heads, head_dim, n_rot,
        freq_step, eps);
    EG2_CUDA_CHECK(cudaGetLastError());
}

void launch_varlen_bidirectional_flash_attn_fp8(
    const fp8_e4m3* q,
    const fp8_e4m3* k,
    const fp8_e4m3* v,
    const float*    q_scale,
    const float*    k_scale,
    const float*    v_scale,
    const int32_t*  cu_seqlens,
    bf16*           out,
    int32_t         batch_size,
    int32_t         max_seqlen,
    int32_t         num_heads,
    int32_t         num_kv_heads,
    int32_t         head_dim,
    float           attn_scale,
    int32_t         window_half,
    ClampRange      out_clamp,
    cudaStream_t    stream) {
    if (batch_size <= 0 || max_seqlen <= 0) return;

    if (head_dim == 64 || head_dim == 128) {
        constexpr int kBr = 64;
        constexpr int kThreads = 128;
        dim3 grid((max_seqlen + kBr - 1) / kBr, num_heads, batch_size);
        if (head_dim == 64) {
            varlen_flash_attn_fp8_kernel<64, 64, false><<<grid, kThreads, 0, stream>>>(
                q, k, v, q_scale, k_scale, v_scale, cu_seqlens, out, nullptr, nullptr,
                num_heads, num_kv_heads, attn_scale, window_half, out_clamp);
        } else {
            varlen_flash_attn_fp8_kernel<128, 64, false><<<grid, kThreads, 0, stream>>>(
                q, k, v, q_scale, k_scale, v_scale, cu_seqlens, out, nullptr, nullptr,
                num_heads, num_kv_heads, attn_scale, window_half, out_clamp);
        }
    } else if (head_dim == 256) {
        constexpr int kQGroups = 2, kDSlices = 2, kBc = 64;
        constexpr int kBr = kQGroups * 16;
        constexpr int kThreads = kQGroups * kDSlices * 32;
        constexpr size_t kSmem = kBc * (256 + 16) + (kQGroups * kDSlices * 16 * kBc + 2 * kBc) * sizeof(float);
        dim3 grid((max_seqlen + kBr - 1) / kBr, num_heads, batch_size);
        varlen_flash_attn_fp8_splitd_kernel<256, kQGroups, kDSlices, kBc, false><<<grid, kThreads, kSmem, stream>>>(
            q, k, v, q_scale, k_scale, v_scale, cu_seqlens, out, nullptr, nullptr,
            num_heads, num_kv_heads, attn_scale, window_half, out_clamp);
    } else if (head_dim == 512) {
        constexpr int kQGroups = 2, kDSlices = 4, kBc = 64;
        constexpr int kBr = kQGroups * 16;
        constexpr int kThreads = kQGroups * kDSlices * 32;
        constexpr size_t kSmem = kBc * (512 + 16) + (kQGroups * kDSlices * 16 * kBc + 2 * kBc) * sizeof(float);
        static bool configured = false;
        if (!configured) {
            EG2_CUDA_CHECK(cudaFuncSetAttribute(
                varlen_flash_attn_fp8_splitd_kernel<512, kQGroups, kDSlices, kBc, false>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(kSmem)));
            configured = true;
        }
        dim3 grid((max_seqlen + kBr - 1) / kBr, num_heads, batch_size);
        varlen_flash_attn_fp8_splitd_kernel<512, kQGroups, kDSlices, kBc, false><<<grid, kThreads, kSmem, stream>>>(
            q, k, v, q_scale, k_scale, v_scale, cu_seqlens, out, nullptr, nullptr,
            num_heads, num_kv_heads, attn_scale, window_half, out_clamp);
    } else {
        throw std::invalid_argument("Unsupported head_dim in varlen_bidirectional_flash_attn_fp8");
    }
    EG2_CUDA_CHECK(cudaGetLastError());
}

void launch_varlen_bidirectional_flash_attn_fp8_mxfp8_out(
    const fp8_e4m3* q,
    const fp8_e4m3* k,
    const fp8_e4m3* v,
    const float*    q_scale,
    const float*    k_scale,
    const float*    v_scale,
    const int32_t*  cu_seqlens,
    fp8_e4m3*       out_fp8,
    uint8_t*        out_sf,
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
    ClampRange      out_clamp) {
    if (batch_size <= 0 || max_seqlen <= 0) return;

    if (head_dim == 64 || head_dim == 128) {
        constexpr int kBr = 64;
        constexpr int kThreads = 128;
        dim3 grid((max_seqlen + kBr - 1) / kBr, num_heads, batch_size);
        if (head_dim == 64) {
            varlen_flash_attn_fp8_kernel<64, 64, true><<<grid, kThreads, 0, stream>>>(
                q, k, v, q_scale, k_scale, v_scale, cu_seqlens, nullptr, out_fp8, out_sf,
                num_heads, num_kv_heads, attn_scale, window_half, out_clamp);
        } else {
            varlen_flash_attn_fp8_kernel<128, 64, true><<<grid, kThreads, 0, stream>>>(
                q, k, v, q_scale, k_scale, v_scale, cu_seqlens, nullptr, out_fp8, out_sf,
                num_heads, num_kv_heads, attn_scale, window_half, out_clamp);
        }
    } else if (head_dim == 256) {
        if (max_seqlen <= 32) {
            constexpr int kQGroups = 1, kDSlices = 2, kBc = 32;
            constexpr int kBr = kQGroups * 16;
            constexpr int kThreads = kQGroups * kDSlices * 32;
            constexpr size_t kSmem = kBc * (256 + 16) + (kQGroups * kDSlices * 16 * kBc + 2 * kBc) * sizeof(float);
            dim3 grid((max_seqlen + kBr - 1) / kBr, num_heads, batch_size);
            varlen_flash_attn_fp8_splitd_kernel<256, kQGroups, kDSlices, kBc, true><<<grid, kThreads, kSmem, stream>>>(
                q, k, v, q_scale, k_scale, v_scale, cu_seqlens, nullptr, out_fp8, out_sf,
                num_heads, num_kv_heads, attn_scale, window_half, out_clamp);
        } else {
            constexpr int kQGroups = 2, kDSlices = 2, kBc = 64;
            constexpr int kBr = kQGroups * 16;
            constexpr int kThreads = kQGroups * kDSlices * 32;
            constexpr size_t kSmem = kBc * (256 + 16) + (kQGroups * kDSlices * 16 * kBc + 2 * kBc) * sizeof(float);
            dim3 grid((max_seqlen + kBr - 1) / kBr, num_heads, batch_size);
            varlen_flash_attn_fp8_splitd_kernel<256, kQGroups, kDSlices, kBc, true><<<grid, kThreads, kSmem, stream>>>(
                q, k, v, q_scale, k_scale, v_scale, cu_seqlens, nullptr, out_fp8, out_sf,
                num_heads, num_kv_heads, attn_scale, window_half, out_clamp);
        }
    } else if (head_dim == 512) {
        if (max_seqlen <= 32) {
            constexpr int kQGroups = 1, kDSlices = 4, kBc = 32;
            constexpr int kBr = kQGroups * 16;
            constexpr int kThreads = kQGroups * kDSlices * 32;
            constexpr size_t kSmem = kBc * (512 + 16) + (kQGroups * kDSlices * 16 * kBc + 2 * kBc) * sizeof(float);
            dim3 grid((max_seqlen + kBr - 1) / kBr, num_heads, batch_size);
            varlen_flash_attn_fp8_splitd_kernel<512, kQGroups, kDSlices, kBc, true><<<grid, kThreads, kSmem, stream>>>(
                q, k, v, q_scale, k_scale, v_scale, cu_seqlens, nullptr, out_fp8, out_sf,
                num_heads, num_kv_heads, attn_scale, window_half, out_clamp);
        } else {
            constexpr int kQGroups = 2, kDSlices = 4, kBc = 64;
            constexpr int kBr = kQGroups * 16;
            constexpr int kThreads = kQGroups * kDSlices * 32;
            constexpr size_t kSmem = kBc * (512 + 16) + (kQGroups * kDSlices * 16 * kBc + 2 * kBc) * sizeof(float);
            static bool configured = false;
            if (!configured) {
                EG2_CUDA_CHECK(cudaFuncSetAttribute(
                    varlen_flash_attn_fp8_splitd_kernel<512, kQGroups, kDSlices, kBc, true>,
                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                    static_cast<int>(kSmem)));
                configured = true;
            }
            dim3 grid((max_seqlen + kBr - 1) / kBr, num_heads, batch_size);
            varlen_flash_attn_fp8_splitd_kernel<512, kQGroups, kDSlices, kBc, true><<<grid, kThreads, kSmem, stream>>>(
                q, k, v, q_scale, k_scale, v_scale, cu_seqlens, nullptr, out_fp8, out_sf,
                num_heads, num_kv_heads, attn_scale, window_half, out_clamp);
        }
    } else {
        throw std::invalid_argument("Unsupported head_dim in varlen_bidirectional_flash_attn_fp8_mxfp8_out");
    }
    EG2_CUDA_CHECK(cudaGetLastError());

    if (padded_tokens > total_tokens) {
        launch_mxfp8_zero_pad_rows(out_fp8, out_sf, total_tokens, padded_tokens, num_heads * head_dim, stream);
    }
}

} // namespace eg2
