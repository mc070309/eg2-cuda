#pragma once

#include "eg2/common.hpp"
#include "eg2/ops/fp8.hpp"
#include <cublasLt.h>

#include <cstdint>
#include <mutex>
#include <unordered_map>

namespace eg2 {

// Clamp bounds for Gemma4ClippableLinear.
// Default +/-inf disables clamping with zero branches/overhead in fused kernels.
struct ClampRange {
    float min_val = -1e30f;
    float max_val =  1e30f;
    bool  enabled = false;

    static ClampRange none() noexcept { return {}; }
    static ClampRange make(float lo, float hi) noexcept { return {lo, hi, true}; }
};

// Zero-runtime-malloc cuBLASLt BF16 Tensor Core GEMM engine with
// (M, N, K, ldc) descriptor & heuristic algorithm cache (CUDA Graph capture safe!).
// Computes row-major C[M, N] = A[M, K] @ B[N, K]^T with FP32 accumulation.
class CublasLtGemm {
public:
    explicit CublasLtGemm(size_t workspace_bytes = 32 * 1024 * 1024);
    ~CublasLtGemm();

    CublasLtGemm(const CublasLtGemm&)            = delete;
    CublasLtGemm& operator=(const CublasLtGemm&) = delete;

    // Row-major: A is [M, K] (ld=K), B is [N, K] (ld=K), C is [M, N] (ld=ldc, default N).
    void gemm_bf16_nt(
        const bf16*  A,
        const bf16*  B,
        bf16*        C,
        int32_t      M,
        int32_t      N,
        int32_t      K,
        cudaStream_t stream,
        float        alpha = 1.0f,
        float        beta  = 0.0f,
        int32_t      ldc   = 0) const;

    // Blackwell native FP8 E4M3 Tensor Core GEMM with FP32 accumulation -> BF16 output!
    // Computes row-major C[M, N] = (A_fp8[M, K] * *d_scale_a) @ (B_fp8[N, K] * *d_scale_b)^T.
    // Requires M, N, K multiples of 16 (caller pads M to multiple of 16 via launch_quantize_bf16_to_fp8_dynamic).
    void gemm_fp8_nt(
        const fp8_e4m3* A,
        const float*    d_scale_a,
        const fp8_e4m3* B,
        const float*    d_scale_b,
        bf16*           C,
        int32_t         M,
        int32_t         N,
        int32_t         K,
        cudaStream_t    stream,
        float           alpha = 1.0f,
        float           beta  = 0.0f,
        int32_t         ldc   = 0) const;

    // Blackwell native OCP Microscaling MXFP8 (VEC32_UE8M0) Tensor Core GEMM -> BF16 output!
    // Every 32 elements along K share one UE8M0 scale in cuBLASLt's 128x4 swizzled layout.
    // Enables ZERO-quantization fused epilogues in RMSNorm / GeGLU / PLE / FlashAttention!
    void gemm_mxfp8_nt(
        const fp8_e4m3* A,
        const uint8_t*  d_sf_a,
        const fp8_e4m3* B,
        const uint8_t*  d_sf_b,
        bf16*           C,
        int32_t         M,
        int32_t         N,
        int32_t         K,
        cudaStream_t    stream,
        float           alpha = 1.0f,
        float           beta  = 0.0f,
        int32_t         ldc   = 0) const;

    size_t cache_size() const noexcept;

private:
    struct CacheKey {
        int32_t M;
        int32_t N;
        int32_t K;
        int32_t ldc;
        int32_t mode; // 0 = BF16, 1 = FP8_SCALAR, 2 = MXFP8_VEC32_UE8M0
        bool operator==(const CacheKey& o) const noexcept {
            return M == o.M && N == o.N && K == o.K && ldc == o.ldc && mode == o.mode;
        }
    };

    struct CacheKeyHash {
        size_t operator()(const CacheKey& k) const noexcept {
            uint64_t h1 = (static_cast<uint64_t>(k.M) << 32) | static_cast<uint32_t>(k.N);
            uint64_t h2 = (static_cast<uint64_t>(k.K) << 32) | static_cast<uint32_t>(k.ldc);
            h1 ^= h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2);
            h1 ^= static_cast<uint64_t>(k.mode) * 0xbf58476d1ce4e5b9ULL;
            return static_cast<size_t>(h1);
        }
    };

    struct CachedPlan {
        cublasLtMatrixLayout_t layout_b = nullptr;
        cublasLtMatrixLayout_t layout_a = nullptr;
        cublasLtMatrixLayout_t layout_c = nullptr;
        cublasLtMatmulAlgo_t   algo{};
    };

    const CachedPlan& get_or_create_plan(int32_t M, int32_t N, int32_t K, int32_t ldc, int32_t mode) const;

    cublasLtHandle_t           handle_           = nullptr;
    cublasLtMatmulDesc_t       op_desc_nt_       = nullptr;
    cublasLtMatmulDesc_t       op_desc_fp8_nt_   = nullptr;
    cublasLtMatmulDesc_t       op_desc_mxfp8_nt_ = nullptr;
    cublasLtMatmulPreference_t pref_             = nullptr;
    void*                      workspace_       = nullptr;
    size_t                     workspace_bytes_ = 0;

    mutable std::mutex                                      cache_mu_;
    mutable std::unordered_map<CacheKey, CachedPlan, CacheKeyHash> cache_;
};

} // namespace eg2
