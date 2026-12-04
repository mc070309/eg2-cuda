#pragma once

#include "eg2/common.hpp"
#include <cuda_fp8.h>

namespace eg2 {

using fp8_e4m3 = __nv_fp8_e4m3;

// Quantized static FP8 weight tensor (row-major [N, K]) + 1-float device dequant scale (absmax / 448).
struct Fp8Weight {
    const fp8_e4m3* data  = nullptr; // [N, K]
    const float*    scale = nullptr; // device pointer to single float: max(|W|) / 448.0f
};

// Blackwell Native OCP Microscaling MXFP8 (VEC32_UE8M0) weight tensor:
// Every 32 consecutive elements along K share one 8-bit UE8M0 power-of-2 exponent stored in
// cuBLASLt's 128x4 swizzled block-scaling layout.
struct MxFp8Weight {
    const fp8_e4m3* data = nullptr; // [N, K]
    const uint8_t*  sf   = nullptr; // swizzled 128x4 UE8M0 scale factors
};

// Required byte size of cuBLASLt 128x4 swizzled VEC32_UE8M0 scale factor buffer for [rows, cols].
__host__ __device__ __forceinline__ size_t mxfp8_sf_bytes(int32_t rows, int32_t cols) noexcept {
    const size_t r_tiles = (static_cast<size_t>(rows) + 127) / 128;
    const size_t k_blks  = static_cast<size_t>(cols) / 32;
    const size_t k_tiles = (k_blks + 3) / 4;
    return r_tiles * k_tiles * 512;
}

// Exact cuBLASLt 128x4 block-scaling byte offset for logical (row r, k_block kb = k/32).
__host__ __device__ __forceinline__ size_t mxfp8_sf_offset(
    int32_t r, int32_t kb, int32_t k_tiles) noexcept {
    const size_t tile_r = static_cast<size_t>(r >> 7);
    const size_t tile_k = static_cast<size_t>(kb >> 2);
    const size_t r_out  = static_cast<size_t>((r >> 5) & 3);
    const size_t r_in   = static_cast<size_t>(r & 31);
    const size_t k_in   = static_cast<size_t>(kb & 3);
    return (tile_r * static_cast<size_t>(k_tiles) + tile_k) * 512 + (r_in << 4) + (r_out << 2) + k_in;
}

#ifdef __CUDACC__
// Fast 4-instruction IEEE-754 bit-exact UE8M0 ceiling scale & shift-only inverse scale.
__device__ __forceinline__ uint8_t mxfp8_amax_to_ue8m0(float amax) {
    float t = fmaxf(amax * (1.0f / 448.0f), 1e-30f);
    uint32_t bits = __float_as_uint(t);
    uint32_t e = (bits >> 23) & 0xFFu;
    if ((bits & 0x007FFFFFu) != 0u) e += 1u;
    e = min(max(e, 1u), 253u);
    return static_cast<uint8_t>(e);
}

__device__ __forceinline__ float mxfp8_ue8m0_to_inv_scale(uint8_t e) {
    return __uint_as_float(static_cast<uint32_t>(254u - e) << 23);
}
#endif

constexpr int32_t kFp8AbsmaxScratchFloats = 32;

// Dynamic per-tensor BF16 -> FP8 E4M3 quantization (zero CPU sync, zero memset, zero atomics, 100% CUDA Graph safe!).
// Computes `scale = max(absmax(x) / 448.0f, 1e-12f)` into `*d_scale`,
// quantizes `x[rows, cols]` into `out[padded_rows, cols]` (zero-padding rows in [rows, padded_rows)
// so cuBLASLt FP8 always sees 16-aligned M!).
void launch_quantize_bf16_to_fp8_dynamic(
    const bf16*  x,            // [rows, cols]
    fp8_e4m3*    out,          // [padded_rows, cols]
    float*       d_scale,      // device scalar float (absmax / 448.0f)
    float*       d_absmax_tmp, // device scratch buffer of kFp8AbsmaxScratchFloats (32) floats
    int32_t      rows,
    int32_t      padded_rows,  // >= rows, multiple of 16
    int32_t      cols,
    cudaStream_t stream);

// Offline static weight quantization helper (BF16 [N, K] -> FP8 E4M3 [N, K] + device scale).
void quantize_weight_bf16_to_fp8(
    const bf16*  w_bf16,
    fp8_e4m3*    w_fp8,
    float*       d_scale,
    int32_t      rows,
    int32_t      cols,
    cudaStream_t stream);

// Single-pass zero-scratch BF16 -> Blackwell MXFP8 (VEC32_UE8M0) dynamic quantizer.
// Pads rows in [rows, padded_rows) with zeros (scale = 127 -> 1.0) so M is 16-aligned.
void launch_quantize_bf16_to_mxfp8(
    const bf16*  x,            // [rows, cols] (cols % 32 == 0)
    fp8_e4m3*    out_q,        // [padded_rows, cols]
    uint8_t*     out_sf,       // mxfp8_sf_bytes(padded_rows, cols) bytes
    int32_t      rows,
    int32_t      padded_rows,  // >= rows, multiple of 16
    int32_t      cols,
    cudaStream_t stream);

// Offline static weight quantization helper (BF16 [N, K] -> Blackwell MXFP8 [N, K] + swizzled UE8M0 sf).
void quantize_weight_bf16_to_mxfp8(
    const bf16*  w_bf16,
    fp8_e4m3*    w_fp8,
    uint8_t*     w_sf,
    int32_t      rows,
    int32_t      cols,
    cudaStream_t stream);

// Zero-fill trailing rows [rows, padded_rows) of an MXFP8 tensor (only launched if padded_rows > rows).
void launch_mxfp8_zero_pad_rows(
    fp8_e4m3*    out_q,
    uint8_t*     out_sf,
    int32_t      rows,
    int32_t      padded_rows,
    int32_t      cols,
    cudaStream_t stream);

} // namespace eg2
