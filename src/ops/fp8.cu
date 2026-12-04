#include "eg2/ops/fp8.hpp"

#include <cmath>
#include <stdexcept>

namespace eg2 {

namespace {

constexpr float kFp8E4M3Max = 448.0f;

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

template <int kThreads>
__device__ __forceinline__ float block_reduce_max(float val) {
    constexpr int kWarps = kThreads / 32;
    __shared__ float smem[kWarps];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;

    val = warp_max(val);
    if (lane == 0) smem[wid] = val;
    __syncthreads();

    val = (threadIdx.x < kWarps) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) val = warp_max(val);
    if (threadIdx.x == 0) smem[0] = val;
    __syncthreads();
    return smem[0];
}

// Scalar fallback single-block quantizer for non-8-aligned cols.
template <int kThreads>
__global__ void quantize_bf16_to_fp8_singleblock_scalar_kernel(
    const bf16* __restrict__ x,
    fp8_e4m3*   __restrict__ out,
    float*      __restrict__ d_scale,
    int64_t                  valid_elems,
    int64_t                  padded_elems) {

    float local_max = 0.0f;
    for (int64_t i = threadIdx.x; i < valid_elems; i += kThreads) {
        local_max = fmaxf(local_max, fabsf(__bfloat162float(x[i])));
    }
    const float amax  = block_reduce_max<kThreads>(local_max);
    const float scale = fmaxf(amax / kFp8E4M3Max, 1e-12f);
    const float inv_s = 1.0f / scale;

    if (threadIdx.x == 0) {
        *d_scale = scale;
    }

    for (int64_t i = threadIdx.x; i < valid_elems; i += kThreads) {
        float v = __bfloat162float(x[i]) * inv_s;
        v = fminf(fmaxf(v, -kFp8E4M3Max), kFp8E4M3Max);
        out[i] = fp8_e4m3(v);
    }
    for (int64_t i = valid_elems + threadIdx.x; i < padded_elems; i += kThreads) {
        out[i] = fp8_e4m3(0.0f);
    }
}

// Ultra-fast 1-launch 128-bit vectorized single-block quantizer for small tensors (<= 16384 elems).
template <int kThreads>
__global__ void quantize_bf16_to_fp8_singleblock_vec8_kernel(
    const bf16* __restrict__ x,
    fp8_e4m3*   __restrict__ out,
    float*      __restrict__ d_scale,
    int64_t                  valid_vec8,
    int64_t                  padded_vec8) {

    const uint4* x_vec   = reinterpret_cast<const uint4*>(x);
    uint2*       out_vec = reinterpret_cast<uint2*>(out);

    float local_max = 0.0f;
    for (int64_t idx = threadIdx.x; idx < valid_vec8; idx += kThreads) {
        uint4 raw = x_vec[idx];
        const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 f = __bfloat1622float2(pairs[p]);
            local_max = fmaxf(local_max, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    const float amax  = block_reduce_max<kThreads>(local_max);
    const float scale = fmaxf(amax / kFp8E4M3Max, 1e-12f);
    const float inv_s = 1.0f / scale;

    if (threadIdx.x == 0) {
        *d_scale = scale;
    }

    for (int64_t idx = threadIdx.x; idx < valid_vec8; idx += kThreads) {
        uint4 raw = x_vec[idx];
        const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
        fp8_e4m3 q[8];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 f = __bfloat1622float2(pairs[p]);
            float v0 = fminf(fmaxf(f.x * inv_s, -kFp8E4M3Max), kFp8E4M3Max);
            float v1 = fminf(fmaxf(f.y * inv_s, -kFp8E4M3Max), kFp8E4M3Max);
            q[2 * p]     = fp8_e4m3(v0);
            q[2 * p + 1] = fp8_e4m3(v1);
        }
        out_vec[idx] = *reinterpret_cast<const uint2*>(q);
    }
    for (int64_t idx = valid_vec8 + threadIdx.x; idx < padded_vec8; idx += kThreads) {
        out_vec[idx] = make_uint2(0u, 0u);
    }
}

// Zero-memset, zero-atomic multi-SM partial absmax reduction (writes <= 32 block partials).
template <int kThreads>
__global__ void absmax_bf16_vec8_partials_kernel(
    const bf16* __restrict__ x,
    float*      __restrict__ d_partials,
    int64_t                  valid_vec8) {

    const uint4* x_vec = reinterpret_cast<const uint4*>(x);
    float local_max = 0.0f;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kThreads;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x;
         idx < valid_vec8; idx += stride) {
        uint4 raw = x_vec[idx];
        const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 f = __bfloat1622float2(pairs[p]);
            local_max = fmaxf(local_max, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    const float bmax = block_reduce_max<kThreads>(local_max);
    if (threadIdx.x == 0) {
        d_partials[blockIdx.x] = bmax;
    }
}

// Reduces <= 32 partials in 1 warp (L2 hit) + streams vectorized uint4->uint2 FP8 quantization.
__global__ void quantize_bf16_to_fp8_vec8_kernel(
    const bf16*  __restrict__ x,
    fp8_e4m3*    __restrict__ out,
    const float* __restrict__ d_partials,
    int32_t                   num_partials,
    float*       __restrict__ d_scale,
    int64_t                   valid_vec8,
    int64_t                   padded_vec8) {

    __shared__ float s_inv_s;
    if (threadIdx.x < 32) {
        float v = (threadIdx.x < num_partials) ? d_partials[threadIdx.x] : 0.0f;
        float amax = warp_max(v);
        if (threadIdx.x == 0) {
            float scale = fmaxf(amax / kFp8E4M3Max, 1e-12f);
            s_inv_s = 1.0f / scale;
            if (blockIdx.x == 0) {
                *d_scale = scale;
            }
        }
    }
    __syncthreads();
    const float inv_s = s_inv_s;

    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= padded_vec8) {
        return;
    }

    uint2* out_vec = reinterpret_cast<uint2*>(out); // 8 x fp8 = 8 bytes = uint2
    if (idx >= valid_vec8) {
        out_vec[idx] = make_uint2(0u, 0u);
        return;
    }

    const uint4 raw = reinterpret_cast<const uint4*>(x)[idx];
    const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
    fp8_e4m3 q[8];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        float2 f = __bfloat1622float2(pairs[p]);
        float v0 = fminf(fmaxf(f.x * inv_s, -kFp8E4M3Max), kFp8E4M3Max);
        float v1 = fminf(fmaxf(f.y * inv_s, -kFp8E4M3Max), kFp8E4M3Max);
        q[2 * p]     = fp8_e4m3(v0);
        q[2 * p + 1] = fp8_e4m3(v1);
    }
    out_vec[idx] = *reinterpret_cast<const uint2*>(q);
}

} // namespace

void launch_quantize_bf16_to_fp8_dynamic(
    const bf16*  x,
    fp8_e4m3*    out,
    float*       d_scale,
    float*       d_absmax_tmp,
    int32_t      rows,
    int32_t      padded_rows,
    int32_t      cols,
    cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return;

    const int64_t valid_elems  = static_cast<int64_t>(rows) * cols;
    const int64_t padded_elems = static_cast<int64_t>(padded_rows) * cols;

    if ((cols % 8) != 0) {
        constexpr int kThreads = 256;
        quantize_bf16_to_fp8_singleblock_scalar_kernel<kThreads><<<1, kThreads, 0, stream>>>(
            x, out, d_scale, valid_elems, padded_elems);
        EG2_CUDA_CHECK(cudaGetLastError());
        return;
    }

    const int64_t valid_vec8  = valid_elems / 8;
    const int64_t padded_vec8 = padded_elems / 8;

    // Small tensor fast path (<= 16384 elems = 32 KB): 1 launch, 128-bit vectorized, fits in L1/L2!
    if (valid_elems <= 16384) {
        constexpr int kThreads = 256;
        quantize_bf16_to_fp8_singleblock_vec8_kernel<kThreads><<<1, kThreads, 0, stream>>>(
            x, out, d_scale, valid_vec8, padded_vec8);
        EG2_CUDA_CHECK(cudaGetLastError());
        return;
    }

    // Multi-SM zero-memset, zero-atomic vectorized path (engages all 26 SMs on RTX 5060!)
    constexpr int kThreads = 256;
    const int32_t red_blocks = static_cast<int32_t>(
        std::min<int64_t>((valid_vec8 + kThreads - 1) / kThreads, kFp8AbsmaxScratchFloats));
    absmax_bf16_vec8_partials_kernel<kThreads><<<red_blocks, kThreads, 0, stream>>>(
        x, d_absmax_tmp, valid_vec8);

    const int q_blocks = static_cast<int>((padded_vec8 + kThreads - 1) / kThreads);
    quantize_bf16_to_fp8_vec8_kernel<<<q_blocks, kThreads, 0, stream>>>(
        x, out, d_absmax_tmp, red_blocks, d_scale, valid_vec8, padded_vec8);
    EG2_CUDA_CHECK(cudaGetLastError());
}

void quantize_weight_bf16_to_fp8(
    const bf16*  w_bf16,
    fp8_e4m3*    w_fp8,
    float*       d_scale,
    int32_t      rows,
    int32_t      cols,
    cudaStream_t stream) {
    // Ensure any preceding H2D cudaMemcpy on default stream 0 has completed before reading w_bf16
    // on a cudaStreamNonBlocking stream!
    EG2_CUDA_CHECK(cudaStreamSynchronize(nullptr));
    float* d_tmp = nullptr;
    EG2_CUDA_CHECK(cudaMalloc(&d_tmp, kFp8AbsmaxScratchFloats * sizeof(float)));
    launch_quantize_bf16_to_fp8_dynamic(w_bf16, w_fp8, d_scale, d_tmp, rows, rows, cols, stream);
    EG2_CUDA_CHECK(cudaStreamSynchronize(stream));
    EG2_CUDA_CHECK(cudaFree(d_tmp));
}

namespace {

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

// Single-pass 100% coalesced BF16 -> MXFP8 (VEC32_UE8M0) kernel:
// 8 threads collaborate per 32-element block (each thread handles 4 consecutive BF16 via 64-bit uint2!).
__global__ void quantize_bf16_to_mxfp8_kernel(
    const bf16* __restrict__ x,
    fp8_e4m3*   __restrict__ out_q,
    uint8_t*    __restrict__ out_sf,
    int32_t                  rows,
    int32_t                  padded_rows,
    int32_t                  cols,
    int32_t                  k_blks,
    int32_t                  k_tiles) {

    const int32_t g8_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 3;
    const int32_t t8        = threadIdx.x & 7; // 0..7 -> owns 4 elems in 32-elem block
    const int32_t total_g8  = padded_rows * k_blks;
    if (g8_global >= total_g8) return;

    const int32_t r  = g8_global / k_blks;
    const int32_t kb = g8_global - r * k_blks;
    const int64_t elem_off = static_cast<int64_t>(r) * cols + kb * 32 + t8 * 4;

    if (r >= rows) {
        *reinterpret_cast<uint32_t*>(out_q + elem_off) = 0u;
        if (t8 == 0) {
            out_sf[mxfp8_sf_offset(r, kb, k_tiles)] = 127u;
        }
        return;
    }

    const uint2 raw = *reinterpret_cast<const uint2*>(x + elem_off);
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
    const float2 f01 = __bfloat1622float2(p[0]);
    const float2 f23 = __bfloat1622float2(p[1]);

    float local_max = fmaxf(fmaxf(fabsf(f01.x), fabsf(f01.y)), fmaxf(fabsf(f23.x), fabsf(f23.y)));
    const float amax = group8_max(local_max);
    const uint8_t e  = mxfp8_amax_to_ue8m0(amax);
    const float inv_s = mxfp8_ue8m0_to_inv_scale(e);

    *reinterpret_cast<uint32_t*>(out_q + elem_off) =
        pack_f4_e4m3_u32(f01.x * inv_s, f01.y * inv_s, f23.x * inv_s, f23.y * inv_s);
    if (t8 == 0) {
        out_sf[mxfp8_sf_offset(r, kb, k_tiles)] = e;
    }
}

__global__ void mxfp8_zero_pad_rows_kernel(
    fp8_e4m3* __restrict__ out_q,
    uint8_t*  __restrict__ out_sf,
    int32_t                rows,
    int32_t                padded_rows,
    int32_t                cols,
    int32_t                k_blks,
    int32_t                k_tiles) {

    const int32_t pad_rows = padded_rows - rows;
    const int32_t g8_idx   = (blockIdx.x * blockDim.x + threadIdx.x) >> 3;
    const int32_t t8       = threadIdx.x & 7;
    if (g8_idx >= pad_rows * k_blks) return;

    const int32_t r  = rows + (g8_idx / k_blks);
    const int32_t kb = g8_idx % k_blks;
    const int64_t elem_off = static_cast<int64_t>(r) * cols + kb * 32 + t8 * 4;
    *reinterpret_cast<uint32_t*>(out_q + elem_off) = 0u;
    if (t8 == 0) {
        out_sf[mxfp8_sf_offset(r, kb, k_tiles)] = 127u;
    }
}

} // namespace

void launch_quantize_bf16_to_mxfp8(
    const bf16*  x,
    fp8_e4m3*    out_q,
    uint8_t*     out_sf,
    int32_t      rows,
    int32_t      padded_rows,
    int32_t      cols,
    cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return;
    if ((cols % 32) != 0) {
        throw std::invalid_argument("launch_quantize_bf16_to_mxfp8 requires cols % 32 == 0");
    }
    const int32_t k_blks  = cols / 32;
    const int32_t k_tiles = (k_blks + 3) / 4;
    const int64_t total_threads = static_cast<int64_t>(padded_rows) * k_blks * 8;
    constexpr int kBlock = 256;
    const int grid = static_cast<int>((total_threads + kBlock - 1) / kBlock);
    quantize_bf16_to_mxfp8_kernel<<<grid, kBlock, 0, stream>>>(
        x, out_q, out_sf, rows, padded_rows, cols, k_blks, k_tiles);
    EG2_CUDA_CHECK(cudaGetLastError());
}

void quantize_weight_bf16_to_mxfp8(
    const bf16*  w_bf16,
    fp8_e4m3*    w_fp8,
    uint8_t*     w_sf,
    int32_t      rows,
    int32_t      cols,
    cudaStream_t stream) {
    EG2_CUDA_CHECK(cudaStreamSynchronize(nullptr));
    // Pre-fill swizzled padding bytes in sf with neutral 127 (scale = 1.0)
    EG2_CUDA_CHECK(cudaMemsetAsync(w_sf, 127, mxfp8_sf_bytes(rows, cols), stream));
    launch_quantize_bf16_to_mxfp8(w_bf16, w_fp8, w_sf, rows, rows, cols, stream);
    EG2_CUDA_CHECK(cudaStreamSynchronize(stream));
}

void launch_mxfp8_zero_pad_rows(
    fp8_e4m3*    out_q,
    uint8_t*     out_sf,
    int32_t      rows,
    int32_t      padded_rows,
    int32_t      cols,
    cudaStream_t stream) {
    if (padded_rows <= rows || cols <= 0) return;
    const int32_t k_blks  = cols / 32;
    const int32_t k_tiles = (k_blks + 3) / 4;
    const int64_t total_threads = static_cast<int64_t>(padded_rows - rows) * k_blks * 8;
    constexpr int kBlock = 256;
    const int grid = static_cast<int>((total_threads + kBlock - 1) / kBlock);
    mxfp8_zero_pad_rows_kernel<<<grid, kBlock, 0, stream>>>(
        out_q, out_sf, rows, padded_rows, cols, k_blks, k_tiles);
    EG2_CUDA_CHECK(cudaGetLastError());
}

} // namespace eg2
