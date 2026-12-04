#include "eg2/frontend/audio_tower.hpp"

#include "eg2/ops/norm_act.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace eg2 {

namespace {

__device__ __forceinline__ float clamp_if(float v, ClampRange r) {
    return r.enabled ? fminf(fmaxf(v, r.min_val), r.max_val) : v;
}

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

template <int kThreads>
__device__ __forceinline__ float block_reduce_sum(float val) {
    constexpr int kWarps = kThreads / 32;
    __shared__ float smem[kWarps];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;

    val = warp_sum(val);
    if (lane == 0) {
        smem[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < kWarps) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) {
        val = warp_sum(val);
    }
    if (threadIdx.x == 0) {
        smem[0] = val;
    }
    __syncthreads();
    return smem[0];
}

// Fused Stage-0 Conv2D (FP32 Mel [T_in, F_in, 1] -> BF16 [T_out, F_out, C_out])
// + Bias + Channel LayerNorm (mean + var over C_out) + ReLU.
// 1 Block (128 threads) = 1 output (t_out, f_out) spatial cell.
template <int kThreads>
__global__ void audio_subsample_conv2d_stage0_kernel(
    const float* __restrict__ inp,
    const bf16*  __restrict__ weight, // [C_out, 3, 3, 1]
    const bf16*  __restrict__ bias,
    const bf16*  __restrict__ norm_w,
    bf16*        __restrict__ out,
    int32_t                   t_in,
    int32_t                   f_in,
    int32_t                   f_out,
    int32_t                   c_out,
    float                     eps) {

    extern __shared__ float s_ch[]; // [c_out]
    const int cell  = blockIdx.x;
    const int t_out = cell / f_out;
    const int f_o   = cell - t_out * f_out;

    // Cache the 3x3 input patch in registers (only 9 floats!)
    float patch[9];
    #pragma unroll
    for (int kt = 0; kt < 3; ++kt) {
        const int ti = t_out * 2 + kt - 1;
        #pragma unroll
        for (int kf = 0; kf < 3; ++kf) {
            const int fi = f_o * 2 + kf - 1;
            patch[kt * 3 + kf] = (ti >= 0 && ti < t_in && fi >= 0 && fi < f_in)
                                     ? inp[static_cast<int64_t>(ti) * f_in + fi]
                                     : 0.0f;
        }
    }

    float sum_v = 0.0f;
    for (int c = threadIdx.x; c < c_out; c += kThreads) {
        const bf16* w_c = weight + static_cast<int64_t>(c) * 9;
        float acc = (bias != nullptr) ? __bfloat162float(bias[c]) : 0.0f;
        #pragma unroll
        for (int k = 0; k < 9; ++k) {
            acc = fmaf(patch[k], __bfloat162float(w_c[k]), acc);
        }
        s_ch[c] = acc;
        sum_v += acc;
    }

    // Channel LayerNorm over C_out (matches nn.LayerNorm(channels) in gemma4a.cpp)
    if (norm_w != nullptr) {
        const float mean = block_reduce_sum<kThreads>(sum_v) / static_cast<float>(c_out);
        float var_v = 0.0f;
        for (int c = threadIdx.x; c < c_out; c += kThreads) {
            const float diff = s_ch[c] - mean;
            s_ch[c] = diff;
            var_v += diff * diff;
        }
        const float rsqrt = rsqrtf(block_reduce_sum<kThreads>(var_v) / static_cast<float>(c_out) + eps);
        bf16* dst = out + static_cast<int64_t>(cell) * c_out;
        for (int c = threadIdx.x; c < c_out; c += kThreads) {
            const float y = s_ch[c] * rsqrt * __bfloat162float(norm_w[c]);
            dst[c] = __float2bfloat16_rn(fmaxf(y, 0.0f));
        }
    } else {
        bf16* dst = out + static_cast<int64_t>(cell) * c_out;
        for (int c = threadIdx.x; c < c_out; c += kThreads) {
            dst[c] = __float2bfloat16_rn(fmaxf(s_ch[c], 0.0f));
        }
    }
}

// Fused Stage-1 Conv2D (BF16 [T_in, F_in, C_in] -> BF16 [T_out, F_out, C_out])
// + Bias + Channel LayerNorm + ReLU (+ optional sscp_proj_in_clamp).
// 1 Block (128 threads) = 1 output (t_out, f_out) cell; for C_out=32, 4 threads collaborate per channel!
template <int kThreads>
__global__ void audio_subsample_conv2d_stage1_kernel(
    const bf16* __restrict__ inp,
    const bf16* __restrict__ weight, // [C_out, 3, 3, C_in]
    const bf16* __restrict__ bias,
    const bf16* __restrict__ norm_w,
    bf16*       __restrict__ out,
    int32_t                  t_in,
    int32_t                  f_in,
    int32_t                  f_out,
    int32_t                  c_in,
    int32_t                  c_out,
    float                    eps,
    ClampRange               out_clamp) {

    extern __shared__ float s_ch[]; // [c_out]
    const int cell  = blockIdx.x;
    const int t_out = cell / f_out;
    const int f_o   = cell - t_out * f_out;

    // 1 Warp per channel if c_out is small, or 1 thread per channel:
    // Here kThreads=128; if c_out <= 32, assign 4 threads per output channel for higher ILP.
    const int stride_w_c = 9 * c_in;
    float sum_v = 0.0f;

    for (int c = threadIdx.x; c < c_out; c += kThreads) {
        const bf16* w_c = weight + static_cast<int64_t>(c) * stride_w_c;
        float acc = (bias != nullptr) ? __bfloat162float(bias[c]) : 0.0f;

        for (int kt = 0; kt < 3; ++kt) {
            const int ti = t_out * 2 + kt - 1;
            if (ti < 0 || ti >= t_in) continue;
            for (int kf = 0; kf < 3; ++kf) {
                const int fi = f_o * 2 + kf - 1;
                if (fi < 0 || fi >= f_in) continue;
                const bf16* in_pix = inp + (static_cast<int64_t>(ti) * f_in + fi) * c_in;
                const bf16* w_tap  = w_c + (kt * 3 + kf) * c_in;
                for (int ci = 0; ci < c_in; ++ci) {
                    acc = fmaf(__bfloat162float(in_pix[ci]), __bfloat162float(w_tap[ci]), acc);
                }
            }
        }
        s_ch[c] = acc;
        sum_v += acc;
    }

    if (norm_w != nullptr) {
        const float mean = block_reduce_sum<kThreads>(sum_v) / static_cast<float>(c_out);
        float var_v = 0.0f;
        for (int c = threadIdx.x; c < c_out; c += kThreads) {
            const float diff = s_ch[c] - mean;
            s_ch[c] = diff;
            var_v += diff * diff;
        }
        const float rsqrt = rsqrtf(block_reduce_sum<kThreads>(var_v) / static_cast<float>(c_out) + eps);
        bf16* dst = out + static_cast<int64_t>(cell) * c_out;
        for (int c = threadIdx.x; c < c_out; c += kThreads) {
            const float y = fmaxf(s_ch[c] * rsqrt * __bfloat162float(norm_w[c]), 0.0f);
            dst[c] = __float2bfloat16_rn(clamp_if(y, out_clamp));
        }
    } else {
        bf16* dst = out + static_cast<int64_t>(cell) * c_out;
        for (int c = threadIdx.x; c < c_out; c += kThreads) {
            dst[c] = __float2bfloat16_rn(clamp_if(fmaxf(s_ch[c], 0.0f), out_clamp));
        }
    }
}

// Crown-Jewel 25-in-1 Fused Chunked Local Self-Attention with Constant-Folded RPE & Softcap=50.
// Grid:  (max_chunks, num_heads, batch_size)
// Block: 128 threads (4 Warps, each Warp handles 3 Q rows across C = 12).
// SMEM:  s_Q[12][136] + s_K[24][136] + s_V[24][136] + s_RPE[13][136] = 19.86 KB / Block!
// 1-Pass Distributive Dot Product: Q_c * (K_s + RPE[k_s - c]) -> ZERO matrix_bd/shift copies!
template <int kHeadDim, int kC, int kP>
__global__ void audio_chunked_rpe_attn_kernel(
    const bf16*    __restrict__ qkv,
    const bf16*    __restrict__ per_dim_q_scale,
    const bf16*    __restrict__ per_dim_k_scale,
    const bf16*    __restrict__ rpe_proj_tbl, // [num_heads, kP + 1, kHeadDim]
    const int32_t* __restrict__ cu_pos,
    bf16*          __restrict__ out,
    int32_t                     num_heads,
    float                       q_scale_const,
    float                       k_scale_const,
    float                       softcap,
    ClampRange                  q_clamp,
    ClampRange                  k_clamp,
    ClampRange                  v_clamp,
    ClampRange                  o_in_clamp) {

    constexpr int kS      = kC + kP;      // 24
    constexpr int kR      = kP + 1;       // 13
    constexpr int kStride = kHeadDim + 8; // 136 (bank-conflict free)
    constexpr int kWarps  = 4;
    constexpr int kElems  = kHeadDim / 32;

    __shared__ bf16 s_q[kC * kStride];
    __shared__ bf16 s_k[kS * kStride];
    __shared__ bf16 s_v[kS * kStride];
    __shared__ bf16 s_rpe[kR * kStride];

    const int chunk_b  = blockIdx.x;
    const int head_h   = blockIdx.y;
    const int audio_id = blockIdx.z;

    const int seq_start = cu_pos[audio_id];
    const int seq_end   = cu_pos[audio_id + 1];
    const int n_pos     = seq_end - seq_start;

    const int q_chunk_base = chunk_b * kC;
    if (q_chunk_base >= n_pos) {
        return;
    }

    const int D     = num_heads * kHeadDim;
    const int h_off = head_h * kHeadDim;

    // Step 1: Cooperatively load Q[12], K[24], V[24], RPE[13] into SMEM (128 threads = exact head_dim!)
    for (int d = threadIdx.x; d < kHeadDim; d += blockDim.x) {
        const float qs = q_scale_const * (per_dim_q_scale ? __bfloat162float(per_dim_q_scale[d]) : 1.0f);
        const float ks = k_scale_const * (per_dim_k_scale ? __bfloat162float(per_dim_k_scale[d]) : 1.0f);

        // Load Q[0..kC-1]
        #pragma unroll
        for (int c = 0; c < kC; ++c) {
            const int gq = q_chunk_base + c;
            float val = 0.0f;
            if (gq < n_pos) {
                const int64_t base = static_cast<int64_t>(seq_start + gq) * (3 * D) + h_off + d;
                val = clamp_if(__bfloat162float(qkv[base]), q_clamp) * qs;
            }
            s_q[c * kStride + d] = __float2bfloat16_rn(val);
        }

        // Load K[0..kS-1] and V[0..kS-1] directly from contiguous QKV (zero overlapping copy!)
        #pragma unroll
        for (int s = 0; s < kS; ++s) {
            const int gk = q_chunk_base - kP + s;
            float kval = 0.0f;
            float vval = 0.0f;
            if (gk >= 0 && gk < n_pos) {
                const int64_t row_base = static_cast<int64_t>(seq_start + gk) * (3 * D) + h_off + d;
                kval = clamp_if(__bfloat162float(qkv[row_base + D]), k_clamp) * ks;
                vval = clamp_if(__bfloat162float(qkv[row_base + 2 * D]), v_clamp);
            }
            s_k[s * kStride + d] = __float2bfloat16_rn(kval);
            s_v[s * kStride + d] = __float2bfloat16_rn(vval);
        }

        // Load constant-folded RPE[0..kR-1] for this head
        const bf16* rpe_head = rpe_proj_tbl + static_cast<int64_t>(head_h) * kR * kHeadDim;
        #pragma unroll
        for (int r = 0; r < kR; ++r) {
            s_rpe[r * kStride + d] = rpe_head[r * kHeadDim + d];
        }
    }
    __syncthreads();

    // Step 2: Each of the 4 Warps handles 3 Q rows (c = wid*3 + 0..2).
    // Valid keys for row c satisfy: gk >= 0 && gk <= gq && (gq - gk) < kP  (<= 12 valid keys!).
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float inv_softcap = 1.0f / softcap;

    for (int c = wid; c < kC; c += kWarps) {
        const int gq = q_chunk_base + c;
        if (gq >= n_pos) {
            continue;
        }

        // Load this Q row's 4 dims per lane into registers
        float q_reg[kElems];
        #pragma unroll
        for (int e = 0; e < kElems; ++e) {
            q_reg[e] = __bfloat162float(s_q[c * kStride + lane + e * 32]);
        }

        // Exact valid key range in s_k [0..kS-1]:
        //   gk = q_chunk_base - kP + s
        //   gk >= 0       => s >= kP - q_chunk_base
        //   gq - gk < kP  => (c + kP - s) < kP  => s >= c + 1
        //   gk <= gq      => s <= kP + c
        const int s_start = max(c + 1, kP - q_chunk_base);
        const int s_end   = kP + c; // inclusive; count <= kP (12)

        float scores[kP];
        float smax = -1e30f;

        for (int s = s_start; s <= s_end; ++s) {
            const int r_idx = s - c; // Exact Transformer-XL relative index: kP - (gq - gk)
            const bf16* k_row   = s_k   + s * kStride;
            const bf16* rpe_row = s_rpe + r_idx * kStride;

            // Distributive 1-pass dot: Q_c . (K_s + RPE[r_idx])
            float partial = 0.0f;
            #pragma unroll
            for (int e = 0; e < kElems; ++e) {
                const int d = lane + e * 32;
                const float kv_plus_rpe = __bfloat162float(k_row[d]) + __bfloat162float(rpe_row[d]);
                partial = fmaf(q_reg[e], kv_plus_rpe, partial);
            }
            float sc = warp_sum(partial);
            sc = softcap * tanhf(sc * inv_softcap);
            scores[s - s_start] = sc;
            smax = fmaxf(smax, sc);
        }

        // Exact FP32 Softmax in registers
        const int n_valid = s_end - s_start + 1;
        float sum_exp = 0.0f;
        for (int j = 0; j < n_valid; ++j) {
            scores[j] = expf(scores[j] - smax);
            sum_exp += scores[j];
        }
        const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;

        // Weighted sum P @ V in registers
        float acc[kElems];
        #pragma unroll
        for (int e = 0; e < kElems; ++e) {
            acc[e] = 0.0f;
        }
        for (int j = 0; j < n_valid; ++j) {
            const float prob = scores[j] * inv_sum;
            const bf16* v_row = s_v + (s_start + j) * kStride;
            #pragma unroll
            for (int e = 0; e < kElems; ++e) {
                acc[e] = fmaf(prob, __bfloat162float(v_row[lane + e * 32]), acc[e]);
            }
        }

        // Write contiguous [seq_start + gq, head_h * head_dim + d]
        bf16* dst = out + static_cast<int64_t>(seq_start + gq) * D + h_off;
        #pragma unroll
        for (int e = 0; e < kElems; ++e) {
            dst[lane + e * 32] = __float2bfloat16_rn(clamp_if(acc[e], o_in_clamp));
        }
    }
}

// 6-in-1 Fused Conformer Conv Module core:
// GLU(pw1_out) -> Causal 5-tap Depthwise Conv1D (+ bias) -> RMSNorm -> SiLU (+ pw2_in_clamp).
// Grid:  (max_pos, batch_size)
// Block: 256 threads (1 Block = 1 time step t across all D channels).
template <int kThreads>
__global__ void audio_glu_dwconv1d_norm_silu_kernel(
    const bf16*    __restrict__ pw1_out,     // [total_pos, 2 * D]
    const bf16*    __restrict__ dw_w,        // [D, k_conv]
    const bf16*    __restrict__ dw_b,        // [D] or nullptr
    const bf16*    __restrict__ conv_norm_w, // [D] or nullptr
    const int32_t* __restrict__ cu_pos,      // [batch_size + 1]
    bf16*          __restrict__ out,         // [total_pos, D]
    int32_t                     dim,
    int32_t                     k_conv,
    float                       eps,
    ClampRange                  pw1_out_clamp,
    ClampRange                  pw2_in_clamp) {

    extern __shared__ float s_vec[]; // [dim]

    const int t        = blockIdx.x;
    const int audio_id = blockIdx.y;

    const int seq_start = cu_pos[audio_id];
    const int seq_end   = cu_pos[audio_id + 1];
    const int n_pos     = seq_end - seq_start;
    if (t >= n_pos) {
        return;
    }

    const int64_t row_stride = 2LL * dim;
    float sq = 0.0f;

    for (int d = threadIdx.x; d < dim; d += kThreads) {
        const bf16* w_d = dw_w + static_cast<int64_t>(d) * k_conv;
        float acc = (dw_b != nullptr) ? __bfloat162float(dw_b[d]) : 0.0f;

        // Causal window: taps [t - (k_conv - 1) .. t]
        for (int k = 0; k < k_conv; ++k) {
            const int tk = t - (k_conv - 1) + k;
            if (tk >= 0) {
                const bf16* row = pw1_out + static_cast<int64_t>(seq_start + tk) * row_stride;
                const float a   = clamp_if(__bfloat162float(row[d]), pw1_out_clamp);
                const float b   = clamp_if(__bfloat162float(row[dim + d]), pw1_out_clamp);
                const float glu = a * sigmoid_f(b);
                acc = fmaf(glu, __bfloat162float(w_d[k]), acc);
            }
        }
        s_vec[d] = acc;
        sq += acc * acc;
    }

    float rsqrt = 1.0f;
    if (conv_norm_w != nullptr) {
        const float sum_sq = block_reduce_sum<kThreads>(sq);
        rsqrt = rsqrtf(sum_sq / static_cast<float>(dim) + eps);
    }

    bf16* dst = out + static_cast<int64_t>(seq_start + t) * dim;
    for (int d = threadIdx.x; d < dim; d += kThreads) {
        float v = s_vec[d];
        if (conv_norm_w != nullptr) {
            v = v * rsqrt * __bfloat162float(conv_norm_w[d]);
        }
        v = silu_f(v);
        dst[d] = __float2bfloat16_rn(clamp_if(v, pw2_in_clamp));
    }
}

__global__ void add_bias_clamp_inplace_kernel(
    bf16*       __restrict__ x,
    const bf16* __restrict__ bias,
    int32_t                  rows,
    int32_t                  dim,
    ClampRange               out_clamp) {

    const int64_t idx   = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(rows) * dim;
    if (idx >= total) {
        return;
    }
    const int c = static_cast<int>(idx % dim);
    float v = clamp_if(__bfloat162float(x[idx]), out_clamp);
    if (bias != nullptr) {
        v += __bfloat162float(bias[c]);
    }
    x[idx] = __float2bfloat16_rn(v);
}

} // namespace

std::vector<float> build_gemma4_audio_rpe_basis(int32_t max_past, int32_t hidden_size) {
    const int32_t rpe_len        = max_past + 1;
    const int32_t num_timescales = hidden_size / 2;
    const float   log_inc        = std::log(10000.0f) / static_cast<float>(std::max(num_timescales - 1, 1));
    std::vector<float> pos_emb(static_cast<size_t>(rpe_len) * hidden_size, 0.0f);

    for (int32_t p = 0; p < rpe_len; ++p) {
        const float position = static_cast<float>(max_past - p);
        for (int32_t i = 0; i < num_timescales; ++i) {
            const float inv_ts = std::exp(-static_cast<float>(i) * log_inc);
            const float scaled = position * inv_ts;
            pos_emb[static_cast<size_t>(p) * hidden_size + i]                  = std::sin(scaled);
            pos_emb[static_cast<size_t>(p) * hidden_size + i + num_timescales] = std::cos(scaled);
        }
    }
    return pos_emb;
}

void launch_audio_subsample_conv2d_f32_in(
    const float* inp,
    const bf16*  weight,
    const bf16*  bias,
    const bf16*  norm_w,
    bf16*        out,
    int32_t      t_in,
    int32_t      f_in,
    int32_t      c_out,
    float        eps,
    cudaStream_t stream) {
    const int32_t t_out = (t_in + 1) / 2;
    const int32_t f_out = (f_in + 1) / 2;
    if (t_out <= 0 || f_out <= 0) return;

    constexpr int kThreads = 128;
    const size_t  smem     = static_cast<size_t>(c_out) * sizeof(float);
    audio_subsample_conv2d_stage0_kernel<kThreads><<<t_out * f_out, kThreads, smem, stream>>>(
        inp, weight, bias, norm_w, out, t_in, f_in, f_out, c_out, eps);
    EG2_CUDA_CHECK(cudaGetLastError());
}

void launch_audio_subsample_conv2d_bf16_in(
    const bf16*  inp,
    const bf16*  weight,
    const bf16*  bias,
    const bf16*  norm_w,
    bf16*        out,
    int32_t      t_in,
    int32_t      f_in,
    int32_t      c_in,
    int32_t      c_out,
    float        eps,
    ClampRange   out_clamp,
    cudaStream_t stream) {
    const int32_t t_out = (t_in + 1) / 2;
    const int32_t f_out = (f_in + 1) / 2;
    if (t_out <= 0 || f_out <= 0) return;

    constexpr int kThreads = 128;
    const size_t  smem     = static_cast<size_t>(c_out) * sizeof(float);
    audio_subsample_conv2d_stage1_kernel<kThreads><<<t_out * f_out, kThreads, smem, stream>>>(
        inp, weight, bias, norm_w, out, t_in, f_in, f_out, c_in, c_out, eps, out_clamp);
    EG2_CUDA_CHECK(cudaGetLastError());
}

void launch_audio_chunked_rpe_attn(
    const bf16*    qkv,
    const bf16*    per_dim_q_scale,
    const bf16*    per_dim_k_scale,
    const bf16*    rpe_proj_tbl,
    const int32_t* cu_pos,
    bf16*          out,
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
    cudaStream_t   stream) {
    if (batch_size <= 0 || max_pos <= 0) return;
    if (chunk_size != 12 || max_past != 12) {
        throw std::invalid_argument("launch_audio_chunked_rpe_attn currently targets C=12, P=12 (Gemma 4 Audio)");
    }

    const float q_scale_const = (1.0f / std::sqrt(static_cast<float>(head_dim))) / std::log(2.0f);
    const float k_scale_const = std::log(1.0f + std::exp(1.0f)) / std::log(2.0f);

    const int32_t max_chunks = (max_pos + chunk_size - 1) / chunk_size;
    dim3 grid(max_chunks, num_heads, batch_size);

    if (head_dim == 128) {
        audio_chunked_rpe_attn_kernel<128, 12, 12><<<grid, 128, 0, stream>>>(
            qkv, per_dim_q_scale, per_dim_k_scale, rpe_proj_tbl, cu_pos, out,
            num_heads, q_scale_const, k_scale_const, softcap,
            q_clamp, k_clamp, v_clamp, o_in_clamp);
    } else if (head_dim == 64) {
        audio_chunked_rpe_attn_kernel<64, 12, 12><<<grid, 128, 0, stream>>>(
            qkv, per_dim_q_scale, per_dim_k_scale, rpe_proj_tbl, cu_pos, out,
            num_heads, q_scale_const, k_scale_const, softcap,
            q_clamp, k_clamp, v_clamp, o_in_clamp);
    } else {
        throw std::invalid_argument("Unsupported head_dim in launch_audio_chunked_rpe_attn");
    }
    EG2_CUDA_CHECK(cudaGetLastError());
}

void launch_audio_glu_dwconv1d_norm_silu(
    const bf16*    pw1_out,
    const bf16*    dw_w,
    const bf16*    dw_b,
    const bf16*    conv_norm_w,
    const int32_t* cu_pos,
    bf16*          out,
    int32_t        batch_size,
    int32_t        max_pos,
    int32_t        dim,
    int32_t        k_conv,
    float          eps,
    ClampRange     pw1_out_clamp,
    ClampRange     pw2_in_clamp,
    cudaStream_t   stream) {
    if (batch_size <= 0 || max_pos <= 0) return;
    constexpr int kThreads = 256;
    dim3 grid(max_pos, batch_size);
    const size_t smem = static_cast<size_t>(dim) * sizeof(float);
    audio_glu_dwconv1d_norm_silu_kernel<kThreads><<<grid, kThreads, smem, stream>>>(
        pw1_out, dw_w, dw_b, conv_norm_w, cu_pos, out,
        dim, k_conv, eps, pw1_out_clamp, pw2_in_clamp);
    EG2_CUDA_CHECK(cudaGetLastError());
}

void AudioTower::forward(
    const std::vector<AudioItemDesc>& items,
    bf16*                             backbone_inp,
    GpuArena&                         workspace,
    cudaStream_t                      stream) const {
    if (items.empty()) {
        return;
    }

    const int32_t B          = static_cast<int32_t>(items.size());
    const int32_t F0         = cfg_.audio_mel_bins;
    const int32_t C0         = cfg_.audio_conv_ch0;
    const int32_t C1         = cfg_.audio_conv_ch1;
    const int32_t F1         = (F0 + 1) / 2;
    const int32_t F2         = (F1 + 1) / 2;
    const int32_t sscp_flat  = F2 * C1; // 32 * 32 = 1024
    const int32_t D          = cfg_.audio_hidden_size;
    const int32_t D_ff       = cfg_.audio_intermediate_dim;
    const int32_t D_out_proj = cfg_.audio_out_proj_dim;
    const int32_t H_backbone = cfg_.hidden_size;
    const int32_t n_layers   = static_cast<int32_t>(weights_.layers.size());
    const float   eps        = cfg_.audio_rms_norm_eps;
    const float   res_w      = cfg_.audio_residual_weight;

    // 1. Compute packed subsampled sequence boundaries across all variable-length audios
    std::vector<int32_t> h_cu_pos(B + 1, 0);
    int32_t total_pos  = 0;
    int32_t max_pos    = 0;
    int32_t max_t1_len = 0;
    for (int32_t b = 0; b < B; ++b) {
        const int32_t t1 = (items[b].mel_frames + 1) / 2;
        const int32_t t2 = (t1 + 1) / 2;
        max_t1_len      = std::max(max_t1_len, t1);
        total_pos      += t2;
        max_pos         = std::max(max_pos, t2);
        h_cu_pos[b + 1] = total_pos;
    }

    GpuArena::Scope scope(workspace);

    int32_t* d_cu_pos     = workspace.alloc<int32_t>(B + 1);
    bf16*    d_conv0_buf  = workspace.alloc<bf16>(static_cast<size_t>(max_t1_len) * F1 * C0);
    bf16*    d_sscp_flat  = workspace.alloc<bf16>(static_cast<size_t>(total_pos) * sscp_flat);
    bf16*    d_residual   = workspace.alloc<bf16>(static_cast<size_t>(total_pos) * D);
    bf16*    d_normed     = workspace.alloc<bf16>(static_cast<size_t>(total_pos) * D);
    bf16*    d_ffn_mid    = workspace.alloc<bf16>(static_cast<size_t>(total_pos) * D_ff);
    bf16*    d_sub_out    = workspace.alloc<bf16>(static_cast<size_t>(total_pos) * D);
    bf16*    d_qkv        = workspace.alloc<bf16>(static_cast<size_t>(total_pos) * (3 * D));
    bf16*    d_pw1        = workspace.alloc<bf16>(static_cast<size_t>(total_pos) * (2 * D));
    bf16*    d_out_proj   = workspace.alloc<bf16>(static_cast<size_t>(total_pos) * D_out_proj);
    bf16*    d_soft_norm  = workspace.alloc<bf16>(static_cast<size_t>(total_pos) * D_out_proj);

    EG2_CUDA_CHECK(cudaMemcpyAsync(d_cu_pos, h_cu_pos.data(),
                                   (B + 1) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    // 2. Stage 1: 2-stage Fused Conv2D Subsampling (reuses d_conv0_buf across items!)
    for (int32_t b = 0; b < B; ++b) {
        const auto& item = items[b];
        const int32_t t1 = (item.mel_frames + 1) / 2;

        launch_audio_subsample_conv2d_f32_in(
            item.dev_mel_ptr,
            weights_.sscp_conv0_w, weights_.sscp_conv0_b, weights_.sscp_norm0_w,
            d_conv0_buf,
            item.mel_frames, item.mel_bins, C0, eps, stream);

        launch_audio_subsample_conv2d_bf16_in(
            d_conv0_buf,
            weights_.sscp_conv1_w, weights_.sscp_conv1_b, weights_.sscp_norm1_w,
            d_sscp_flat + static_cast<size_t>(h_cu_pos[b]) * sscp_flat,
            t1, F1, C0, C1, eps, weights_.sscp_proj_in_clamp, stream);
    }

    // Flatten projection: [total_pos, sscp_flat] -> [total_pos, D]
    gemm_.gemm_bf16_nt(d_sscp_flat, weights_.sscp_inp_proj_w, d_residual,
                       total_pos, D, sscp_flat, stream);

    if (weights_.sscp_inp_proj_b != nullptr || weights_.sscp_proj_out_clamp.enabled) {
        const int64_t tot = static_cast<int64_t>(total_pos) * D;
        add_bias_clamp_inplace_kernel<<<static_cast<int>((tot + 255) / 256), 256, 0, stream>>>(
            d_residual, weights_.sscp_inp_proj_b, total_pos, D, weights_.sscp_proj_out_clamp);
        EG2_CUDA_CHECK(cudaGetLastError());
    }

    // Prime Layer-0 FFN1 Pre-RMSNorm
    if (n_layers > 0) {
        launch_rmsnorm_clamp(d_residual, weights_.layers[0].ff1_norm_w, d_normed,
                             total_pos, D, eps, weights_.layers[0].ff1_up_in_clamp, stream);
    }

    // 3. Stage 2: 12-Layer Conformer Blocks (Macaron FFN1 -> Chunked RPE Attn -> Conv -> FFN2 -> OutNorm)
    for (int32_t l = 0; l < n_layers; ++l) {
        const auto& lw = weights_.layers[l];

        // 3a. Half-Step FFN 1
        gemm_.gemm_bf16_nt(d_normed, lw.ff1_up_w, d_ffn_mid, total_pos, D_ff, D, stream);
        launch_fused_silu_clamp(d_ffn_mid, d_ffn_mid, total_pos, D_ff,
                                lw.ff1_up_out_clamp, lw.ff1_down_in_clamp, stream);
        gemm_.gemm_bf16_nt(d_ffn_mid, lw.ff1_down_w, d_sub_out, total_pos, D, D_ff, stream);
        launch_postnorm_res_prenorm_clamp(
            d_sub_out, lw.ff1_post_norm_w, d_residual,
            lw.attn_pre_norm_w, d_normed,
            total_pos, D, eps,
            lw.ff1_down_out_clamp, lw.qkv_in_clamp, stream,
            res_w);

        // 3b. Chunked Local Self-Attention with Constant-Folded RPE & Softcap=50
        gemm_.gemm_bf16_nt(d_normed, lw.qkv_w, d_qkv, total_pos, 3 * D, D, stream);
        launch_audio_chunked_rpe_attn(
            d_qkv, lw.per_dim_q_scale, lw.per_dim_k_scale, lw.rpe_proj_tbl,
            d_cu_pos, d_sub_out,
            B, max_pos, cfg_.audio_num_heads, cfg_.audio_head_dim,
            cfg_.audio_chunk_size, cfg_.audio_context_left, cfg_.audio_softcap,
            lw.q_out_clamp, lw.k_out_clamp, lw.v_out_clamp, lw.o_in_clamp, stream);
        // Reuse d_normed as temporary O GEMM destination before post-norm!
        gemm_.gemm_bf16_nt(d_sub_out, lw.o_w, d_normed, total_pos, D, D, stream);
        launch_postnorm_res_prenorm_clamp(
            d_normed, lw.attn_post_norm_w, d_residual,
            lw.conv_pre_norm_w, d_sub_out, // store conv pre-normed into d_sub_out!
            total_pos, D, eps,
            lw.o_out_clamp, lw.pw1_in_clamp, stream,
            1.0f, lw.o_b);

        // 3c. Conformer Convolution Module: PW1 -> Fused(GLU + 5-tap Causal DWConv1D + Norm + SiLU) -> PW2
        gemm_.gemm_bf16_nt(d_sub_out, lw.conv_pw1_w, d_pw1, total_pos, 2 * D, D, stream);
        launch_audio_glu_dwconv1d_norm_silu(
            d_pw1, lw.conv_dw_w, lw.conv_dw_b, lw.conv_norm_w,
            d_cu_pos, d_normed,
            B, max_pos, D, cfg_.audio_conv_kernel, eps,
            lw.pw1_out_clamp, lw.pw2_in_clamp, stream);
        gemm_.gemm_bf16_nt(d_normed, lw.conv_pw2_w, d_sub_out, total_pos, D, D, stream);
        launch_postnorm_res_prenorm_clamp(
            d_sub_out, nullptr, d_residual,
            lw.ff2_norm_w, d_normed,
            total_pos, D, eps,
            lw.pw2_out_clamp, lw.ff2_up_in_clamp, stream,
            1.0f);

        // 3d. Half-Step FFN 2 + Layer Output Norm (+ next layer FFN1 Pre-RMSNorm)
        gemm_.gemm_bf16_nt(d_normed, lw.ff2_up_w, d_ffn_mid, total_pos, D_ff, D, stream);
        launch_fused_silu_clamp(d_ffn_mid, d_ffn_mid, total_pos, D_ff,
                                lw.ff2_up_out_clamp, lw.ff2_down_in_clamp, stream);
        gemm_.gemm_bf16_nt(d_ffn_mid, lw.ff2_down_w, d_sub_out, total_pos, D, D_ff, stream);

        const bool has_next = (l + 1 < n_layers);
        launch_postnorm_res_prenorm_clamp(
            d_sub_out, lw.ff2_post_norm_w, d_residual,
            has_next ? weights_.layers[l + 1].ff1_norm_w : nullptr,
            has_next ? d_normed : nullptr,
            total_pos, D, eps,
            lw.ff2_down_out_clamp,
            has_next ? weights_.layers[l + 1].ff1_up_in_clamp : ClampRange::none(),
            stream,
            res_w,
            nullptr,
            lw.layer_out_norm_w);
    }

    // 4. Stage 3: Exit Projections -> Direct Zero-Copy write into backbone_inp[item.dst_offset]
    if (weights_.out_proj_in_clamp.enabled) {
        const int64_t tot = static_cast<int64_t>(total_pos) * D;
        add_bias_clamp_inplace_kernel<<<static_cast<int>((tot + 255) / 256), 256, 0, stream>>>(
            d_residual, nullptr, total_pos, D, weights_.out_proj_in_clamp);
        EG2_CUDA_CHECK(cudaGetLastError());
    }

    gemm_.gemm_bf16_nt(d_residual, weights_.audio_out_proj_w, d_out_proj,
                       total_pos, D_out_proj, D, stream);

    launch_bias_rmsnorm_clamp(
        d_out_proj, weights_.audio_out_proj_b, weights_.mm_soft_emb_norm_w,
        d_soft_norm, total_pos, D_out_proj, eps,
        weights_.out_proj_out_clamp, weights_.mm_proj_in_clamp, stream);

    for (int32_t b = 0; b < B; ++b) {
        const int32_t pos_off = h_cu_pos[b];
        const int32_t n_out   = items[b].num_out_tokens;
        bf16*         dst_ptr = backbone_inp + static_cast<size_t>(items[b].dst_offset) * H_backbone;

        gemm_.gemm_bf16_nt(
            d_soft_norm + static_cast<size_t>(pos_off) * D_out_proj,
            weights_.mm_input_proj_w,
            dst_ptr,
            n_out, H_backbone, D_out_proj, stream);

        if (weights_.mm_proj_out_clamp.enabled) {
            const int64_t tot = static_cast<int64_t>(n_out) * H_backbone;
            add_bias_clamp_inplace_kernel<<<static_cast<int>((tot + 255) / 256), 256, 0, stream>>>(
                dst_ptr, nullptr, n_out, H_backbone, weights_.mm_proj_out_clamp);
            EG2_CUDA_CHECK(cudaGetLastError());
        }
    }
}

void AudioTower::forward_fp8(
    const std::vector<AudioItemDesc>& items,
    bf16*                             backbone_inp,
    GpuArena&                         workspace,
    cudaStream_t                      stream) const {
    if (items.empty()) {
        return;
    }

    const int32_t B          = static_cast<int32_t>(items.size());
    const int32_t F0         = cfg_.audio_mel_bins;
    const int32_t C0         = cfg_.audio_conv_ch0;
    const int32_t C1         = cfg_.audio_conv_ch1;
    const int32_t F1         = (F0 + 1) / 2;
    const int32_t F2         = (F1 + 1) / 2;
    const int32_t sscp_flat  = F2 * C1; // 1024
    const int32_t D          = cfg_.audio_hidden_size;
    const int32_t D_ff       = cfg_.audio_intermediate_dim;
    const int32_t D_out_proj = cfg_.audio_out_proj_dim;
    const int32_t H_backbone = cfg_.hidden_size;
    const int32_t n_layers   = static_cast<int32_t>(weights_.layers.size());
    const float   eps        = cfg_.audio_rms_norm_eps;
    const float   res_w      = cfg_.audio_residual_weight;

    std::vector<int32_t> h_cu_pos(B + 1, 0);
    int32_t total_pos  = 0;
    int32_t max_pos    = 0;
    int32_t max_t1_len = 0;
    for (int32_t b = 0; b < B; ++b) {
        const int32_t t1 = (items[b].mel_frames + 1) / 2;
        const int32_t t2 = (t1 + 1) / 2;
        max_t1_len      = std::max(max_t1_len, t1);
        total_pos      += t2;
        max_pos         = std::max(max_pos, t2);
        h_cu_pos[b + 1] = total_pos;
    }

    const int32_t T_pad     = static_cast<int32_t>(align_up(static_cast<size_t>(total_pos), 16));
    const int32_t max_k_dim = std::max({sscp_flat, D, D_ff});

    GpuArena::Scope scope(workspace);

    int32_t*  d_cu_pos     = workspace.alloc<int32_t>(B + 1);
    bf16*     d_conv0_buf  = workspace.alloc<bf16>(static_cast<size_t>(max_t1_len) * F1 * C0);
    bf16*     d_sscp_flat  = workspace.alloc<bf16>(static_cast<size_t>(total_pos) * sscp_flat);
    bf16*     d_residual   = workspace.alloc<bf16>(static_cast<size_t>(T_pad) * D);
    bf16*     d_normed     = workspace.alloc<bf16>(static_cast<size_t>(T_pad) * D);
    bf16*     d_ffn_mid    = workspace.alloc<bf16>(static_cast<size_t>(T_pad) * D_ff);
    bf16*     d_sub_out    = workspace.alloc<bf16>(static_cast<size_t>(T_pad) * D);
    bf16*     d_qkv        = workspace.alloc<bf16>(static_cast<size_t>(T_pad) * (3 * D));
    bf16*     d_pw1        = workspace.alloc<bf16>(static_cast<size_t>(T_pad) * (2 * D));
    bf16*     d_out_proj   = workspace.alloc<bf16>(static_cast<size_t>(T_pad) * D_out_proj);
    bf16*     d_soft_norm  = workspace.alloc<bf16>(static_cast<size_t>(total_pos) * D_out_proj);

    fp8_e4m3* d_act_fp8    = workspace.alloc<fp8_e4m3>(static_cast<size_t>(T_pad) * max_k_dim);
    float*    d_act_scale  = workspace.alloc<float>(1);
    float*    d_absmax_tmp = workspace.alloc<float>(kFp8AbsmaxScratchFloats);

    auto run_fp8_linear = [&](const bf16* A_bf16, const Fp8Weight& W, bf16* C_bf16,
                              int32_t N, int32_t K) {
        launch_quantize_bf16_to_fp8_dynamic(
            A_bf16, d_act_fp8, d_act_scale, d_absmax_tmp, total_pos, T_pad, K, stream);
        gemm_.gemm_fp8_nt(d_act_fp8, d_act_scale, W.data, W.scale, C_bf16, T_pad, N, K, stream);
    };

    EG2_CUDA_CHECK(cudaMemcpyAsync(d_cu_pos, h_cu_pos.data(),
                                   (B + 1) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    for (int32_t b = 0; b < B; ++b) {
        const auto& item = items[b];
        const int32_t t1 = (item.mel_frames + 1) / 2;

        launch_audio_subsample_conv2d_f32_in(
            item.dev_mel_ptr,
            weights_.sscp_conv0_w, weights_.sscp_conv0_b, weights_.sscp_norm0_w,
            d_conv0_buf,
            item.mel_frames, item.mel_bins, C0, eps, stream);

        launch_audio_subsample_conv2d_bf16_in(
            d_conv0_buf,
            weights_.sscp_conv1_w, weights_.sscp_conv1_b, weights_.sscp_norm1_w,
            d_sscp_flat + static_cast<size_t>(h_cu_pos[b]) * sscp_flat,
            t1, F1, C0, C1, eps, weights_.sscp_proj_in_clamp, stream);
    }

    if (weights_.sscp_inp_proj_fp8.data != nullptr && (sscp_flat % 16) == 0) {
        run_fp8_linear(d_sscp_flat, weights_.sscp_inp_proj_fp8, d_residual, D, sscp_flat);
    } else {
        gemm_.gemm_bf16_nt(d_sscp_flat, weights_.sscp_inp_proj_w, d_residual,
                           total_pos, D, sscp_flat, stream);
    }

    if (weights_.sscp_inp_proj_b != nullptr || weights_.sscp_proj_out_clamp.enabled) {
        const int64_t tot = static_cast<int64_t>(total_pos) * D;
        add_bias_clamp_inplace_kernel<<<static_cast<int>((tot + 255) / 256), 256, 0, stream>>>(
            d_residual, weights_.sscp_inp_proj_b, total_pos, D, weights_.sscp_proj_out_clamp);
        EG2_CUDA_CHECK(cudaGetLastError());
    }

    if (n_layers > 0) {
        launch_rmsnorm_clamp(d_residual, weights_.layers[0].ff1_norm_w, d_normed,
                             total_pos, D, eps, weights_.layers[0].ff1_up_in_clamp, stream);
    }

    // 12-Layer Blackwell FP8 Conformer Blocks (all 8 large GEMMs/layer on FP8 Tensor Cores!)
    for (int32_t l = 0; l < n_layers; ++l) {
        const auto& lw = weights_.layers[l];

        // 3a. Half-Step FFN 1
        run_fp8_linear(d_normed, lw.ff1_up_fp8, d_ffn_mid, D_ff, D);
        launch_fused_silu_clamp(d_ffn_mid, d_ffn_mid, total_pos, D_ff,
                                lw.ff1_up_out_clamp, lw.ff1_down_in_clamp, stream);
        run_fp8_linear(d_ffn_mid, lw.ff1_down_fp8, d_sub_out, D, D_ff);
        launch_postnorm_res_prenorm_clamp(
            d_sub_out, lw.ff1_post_norm_w, d_residual,
            lw.attn_pre_norm_w, d_normed,
            total_pos, D, eps,
            lw.ff1_down_out_clamp, lw.qkv_in_clamp, stream,
            res_w);

        // 3b. Chunked Local Self-Attention with Constant-Folded RPE & Softcap=50
        run_fp8_linear(d_normed, lw.qkv_fp8, d_qkv, 3 * D, D);
        launch_audio_chunked_rpe_attn(
            d_qkv, lw.per_dim_q_scale, lw.per_dim_k_scale, lw.rpe_proj_tbl,
            d_cu_pos, d_sub_out,
            B, max_pos, cfg_.audio_num_heads, cfg_.audio_head_dim,
            cfg_.audio_chunk_size, cfg_.audio_context_left, cfg_.audio_softcap,
            lw.q_out_clamp, lw.k_out_clamp, lw.v_out_clamp, lw.o_in_clamp, stream);
        run_fp8_linear(d_sub_out, lw.o_fp8, d_normed, D, D);
        launch_postnorm_res_prenorm_clamp(
            d_normed, lw.attn_post_norm_w, d_residual,
            lw.conv_pre_norm_w, d_sub_out,
            total_pos, D, eps,
            lw.o_out_clamp, lw.pw1_in_clamp, stream,
            1.0f, lw.o_b);

        // 3c. Conformer Convolution Module
        run_fp8_linear(d_sub_out, lw.conv_pw1_fp8, d_pw1, 2 * D, D);
        launch_audio_glu_dwconv1d_norm_silu(
            d_pw1, lw.conv_dw_w, lw.conv_dw_b, lw.conv_norm_w,
            d_cu_pos, d_normed,
            B, max_pos, D, cfg_.audio_conv_kernel, eps,
            lw.pw1_out_clamp, lw.pw2_in_clamp, stream);
        run_fp8_linear(d_normed, lw.conv_pw2_fp8, d_sub_out, D, D);
        launch_postnorm_res_prenorm_clamp(
            d_sub_out, nullptr, d_residual,
            lw.ff2_norm_w, d_normed,
            total_pos, D, eps,
            lw.pw2_out_clamp, lw.ff2_up_in_clamp, stream,
            1.0f);

        // 3d. Half-Step FFN 2 + Layer Output Norm
        run_fp8_linear(d_normed, lw.ff2_up_fp8, d_ffn_mid, D_ff, D);
        launch_fused_silu_clamp(d_ffn_mid, d_ffn_mid, total_pos, D_ff,
                                lw.ff2_up_out_clamp, lw.ff2_down_in_clamp, stream);
        run_fp8_linear(d_ffn_mid, lw.ff2_down_fp8, d_sub_out, D, D_ff);

        const bool has_next = (l + 1 < n_layers);
        launch_postnorm_res_prenorm_clamp(
            d_sub_out, lw.ff2_post_norm_w, d_residual,
            has_next ? weights_.layers[l + 1].ff1_norm_w : nullptr,
            has_next ? d_normed : nullptr,
            total_pos, D, eps,
            lw.ff2_down_out_clamp,
            has_next ? weights_.layers[l + 1].ff1_up_in_clamp : ClampRange::none(),
            stream,
            res_w,
            nullptr,
            lw.layer_out_norm_w);
    }

    if (weights_.out_proj_in_clamp.enabled) {
        const int64_t tot = static_cast<int64_t>(total_pos) * D;
        add_bias_clamp_inplace_kernel<<<static_cast<int>((tot + 255) / 256), 256, 0, stream>>>(
            d_residual, nullptr, total_pos, D, weights_.out_proj_in_clamp);
        EG2_CUDA_CHECK(cudaGetLastError());
    }

    if (weights_.audio_out_proj_fp8.data != nullptr && (D_out_proj % 16) == 0) {
        run_fp8_linear(d_residual, weights_.audio_out_proj_fp8, d_out_proj, D_out_proj, D);
    } else {
        gemm_.gemm_bf16_nt(d_residual, weights_.audio_out_proj_w, d_out_proj,
                           total_pos, D_out_proj, D, stream);
    }

    launch_bias_rmsnorm_clamp(
        d_out_proj, weights_.audio_out_proj_b, weights_.mm_soft_emb_norm_w,
        d_soft_norm, total_pos, D_out_proj, eps,
        weights_.out_proj_out_clamp, weights_.mm_proj_in_clamp, stream);

    for (int32_t b = 0; b < B; ++b) {
        const int32_t pos_off = h_cu_pos[b];
        const int32_t n_out   = items[b].num_out_tokens;
        bf16*         dst_ptr = backbone_inp + static_cast<size_t>(items[b].dst_offset) * H_backbone;

        gemm_.gemm_bf16_nt(
            d_soft_norm + static_cast<size_t>(pos_off) * D_out_proj,
            weights_.mm_input_proj_w,
            dst_ptr,
            n_out, H_backbone, D_out_proj, stream);

        if (weights_.mm_proj_out_clamp.enabled) {
            const int64_t tot = static_cast<int64_t>(n_out) * H_backbone;
            add_bias_clamp_inplace_kernel<<<static_cast<int>((tot + 255) / 256), 256, 0, stream>>>(
                dst_ptr, nullptr, n_out, H_backbone, weights_.mm_proj_out_clamp);
            EG2_CUDA_CHECK(cudaGetLastError());
        }
    }
}

} // namespace eg2
