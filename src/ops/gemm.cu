#include "eg2/ops/gemm.hpp"

#include <cstdio>
#include <stdexcept>

#define EG2_CUBLAS_CHECK(expr)                                                              \
    do {                                                                                    \
        cublasStatus_t _st = (expr);                                                        \
        if (_st != CUBLAS_STATUS_SUCCESS) {                                                 \
            char _buf[256];                                                                 \
            std::snprintf(_buf, sizeof(_buf), "cuBLASLt error %d at %s:%d",                 \
                          static_cast<int>(_st), __FILE__, __LINE__);                       \
            throw std::runtime_error(_buf);                                                 \
        }                                                                                   \
    } while (0)

namespace eg2 {

CublasLtGemm::CublasLtGemm(size_t workspace_bytes)
    : workspace_bytes_(align_up(workspace_bytes)) {
    EG2_CUBLAS_CHECK(cublasLtCreate(&handle_));
    // Allocate workspace_bytes_ plus 256B tail for a dedicated 1.0f dummy scale scalar (never aliased by cuBLASLt).
    EG2_CUDA_CHECK(cudaMalloc(&workspace_, workspace_bytes_ + 256));
    const float one = 1.0f;
    float* dummy_scale_dev = reinterpret_cast<float*>(static_cast<char*>(workspace_) + workspace_bytes_);
    EG2_CUDA_CHECK(cudaMemcpy(dummy_scale_dev, &one, sizeof(float), cudaMemcpyHostToDevice));

    cublasOperation_t trans_t = CUBLAS_OP_T;
    cublasOperation_t trans_n = CUBLAS_OP_N;

    // BF16 descriptor
    EG2_CUBLAS_CHECK(cublasLtMatmulDescCreate(&op_desc_nt_, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    EG2_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        op_desc_nt_, CUBLASLT_MATMUL_DESC_TRANSA, &trans_t, sizeof(trans_t)));
    EG2_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        op_desc_nt_, CUBLASLT_MATMUL_DESC_TRANSB, &trans_n, sizeof(trans_n)));

    // FP8 E4M3 descriptor (with FAST_ACCUM + non-null 1.0f scale pointers so AlgoGetHeuristic
    // selects FP8-scaled Blackwell sm_120 Tensor Core kernels accurately!)
    int8_t fast_accum = 1;
    const float* dummy_scale = dummy_scale_dev;
    EG2_CUBLAS_CHECK(cublasLtMatmulDescCreate(&op_desc_fp8_nt_, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    EG2_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        op_desc_fp8_nt_, CUBLASLT_MATMUL_DESC_TRANSA, &trans_t, sizeof(trans_t)));
    EG2_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        op_desc_fp8_nt_, CUBLASLT_MATMUL_DESC_TRANSB, &trans_n, sizeof(trans_n)));
    EG2_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        op_desc_fp8_nt_, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, sizeof(fast_accum)));
    EG2_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        op_desc_fp8_nt_, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dummy_scale, sizeof(dummy_scale)));
    EG2_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        op_desc_fp8_nt_, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dummy_scale, sizeof(dummy_scale)));

    // Blackwell MXFP8 (VEC32_UE8M0) descriptor for heuristic lookup
    auto mxfp8_mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
    const void* dummy_sf = static_cast<const void*>(dummy_scale_dev);
    EG2_CUBLAS_CHECK(cublasLtMatmulDescCreate(&op_desc_mxfp8_nt_, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    EG2_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        op_desc_mxfp8_nt_, CUBLASLT_MATMUL_DESC_TRANSA, &trans_t, sizeof(trans_t)));
    EG2_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        op_desc_mxfp8_nt_, CUBLASLT_MATMUL_DESC_TRANSB, &trans_n, sizeof(trans_n)));
    EG2_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        op_desc_mxfp8_nt_, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &mxfp8_mode, sizeof(mxfp8_mode)));
    EG2_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        op_desc_mxfp8_nt_, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &mxfp8_mode, sizeof(mxfp8_mode)));
    EG2_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        op_desc_mxfp8_nt_, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dummy_sf, sizeof(dummy_sf)));
    EG2_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        op_desc_mxfp8_nt_, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dummy_sf, sizeof(dummy_sf)));

    EG2_CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref_));
    EG2_CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
        pref_, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
        &workspace_bytes_, sizeof(workspace_bytes_)));
}

CublasLtGemm::~CublasLtGemm() {
    for (auto& kv : cache_) {
        if (kv.second.layout_c) cublasLtMatrixLayoutDestroy(kv.second.layout_c);
        if (kv.second.layout_a) cublasLtMatrixLayoutDestroy(kv.second.layout_a);
        if (kv.second.layout_b) cublasLtMatrixLayoutDestroy(kv.second.layout_b);
    }
    cache_.clear();

    if (pref_)             cublasLtMatmulPreferenceDestroy(pref_);
    if (op_desc_mxfp8_nt_) cublasLtMatmulDescDestroy(op_desc_mxfp8_nt_);
    if (op_desc_fp8_nt_)   cublasLtMatmulDescDestroy(op_desc_fp8_nt_);
    if (op_desc_nt_)       cublasLtMatmulDescDestroy(op_desc_nt_);
    if (workspace_)        cudaFree(workspace_);
    if (handle_)           cublasLtDestroy(handle_);
}

size_t CublasLtGemm::cache_size() const noexcept {
    std::lock_guard<std::mutex> lock(cache_mu_);
    return cache_.size();
}

const CublasLtGemm::CachedPlan& CublasLtGemm::get_or_create_plan(
    int32_t M, int32_t N, int32_t K, int32_t ldc, int32_t mode) const {
    const CacheKey key{M, N, K, ldc, mode};
    std::lock_guard<std::mutex> lock(cache_mu_);
    auto it = cache_.find(key);
    if (it != cache_.end()) {
        return it->second;
    }

    const cudaDataType_t in_type = (mode == 0) ? CUDA_R_16BF : CUDA_R_8F_E4M3;
    const cublasLtMatmulDesc_t desc =
        (mode == 0) ? op_desc_nt_ : ((mode == 1) ? op_desc_fp8_nt_ : op_desc_mxfp8_nt_);

    CachedPlan plan{};
    EG2_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&plan.layout_b, in_type, K, N, K));
    EG2_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&plan.layout_a, in_type, K, M, K));
    EG2_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&plan.layout_c, CUDA_R_16BF, N, M, ldc));

    cublasLtMatmulHeuristicResult_t heuristic{};
    int returned_results = 0;
    EG2_CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(
        handle_, desc, plan.layout_b, plan.layout_a, plan.layout_c, plan.layout_c,
        pref_, 1, &heuristic, &returned_results));

    if (returned_results == 0) {
        cublasLtMatrixLayoutDestroy(plan.layout_c);
        cublasLtMatrixLayoutDestroy(plan.layout_a);
        cublasLtMatrixLayoutDestroy(plan.layout_b);
        throw std::runtime_error(mode == 2 ? "cuBLASLt found no valid MXFP8 GEMM heuristic"
                                 : (mode == 1 ? "cuBLASLt found no valid FP8 E4M3 GEMM heuristic"
                                              : "cuBLASLt found no valid BF16 GEMM heuristic"));
    }
    plan.algo = heuristic.algo;

    auto [inserted, _] = cache_.emplace(key, plan);
    return inserted->second;
}

void CublasLtGemm::gemm_bf16_nt(
    const bf16*  A,
    const bf16*  B,
    bf16*        C,
    int32_t      M,
    int32_t      N,
    int32_t      K,
    cudaStream_t stream,
    float        alpha,
    float        beta,
    int32_t      ldc) const {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (ldc <= 0) ldc = N;

    const CachedPlan& plan = get_or_create_plan(M, N, K, ldc, 0);
    EG2_CUBLAS_CHECK(cublasLtMatmul(
        handle_, op_desc_nt_,
        &alpha,
        B, plan.layout_b,
        A, plan.layout_a,
        &beta,
        C, plan.layout_c,
        C, plan.layout_c,
        &plan.algo,
        workspace_, workspace_bytes_,
        stream));
}

void CublasLtGemm::gemm_fp8_nt(
    const fp8_e4m3* A,
    const float*    d_scale_a,
    const fp8_e4m3* B,
    const float*    d_scale_b,
    bf16*           C,
    int32_t         M,
    int32_t         N,
    int32_t         K,
    cudaStream_t    stream,
    float           alpha,
    float           beta,
    int32_t         ldc) const {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (ldc <= 0) ldc = N;

    const CachedPlan& plan = get_or_create_plan(M, N, K, ldc, 1);

    cublasLtMatmulDesc_t desc = nullptr;
    cublasOperation_t trans_t = CUBLAS_OP_T;
    cublasOperation_t trans_n = CUBLAS_OP_N;
    int8_t fast_accum = 1;
    EG2_CUBLAS_CHECK(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    EG2_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_t, sizeof(trans_t)));
    EG2_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_n, sizeof(trans_n)));
    EG2_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, sizeof(fast_accum)));
    EG2_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_scale_b, sizeof(d_scale_b)));
    EG2_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_scale_a, sizeof(d_scale_a)));

    const void* c_src = (beta == 0.0f) ? nullptr : static_cast<const void*>(C);
    EG2_CUBLAS_CHECK(cublasLtMatmul(
        handle_, desc,
        &alpha,
        B, plan.layout_b,
        A, plan.layout_a,
        &beta,
        c_src, plan.layout_c,
        C, plan.layout_c,
        &plan.algo,
        workspace_, workspace_bytes_,
        stream));

    cublasLtMatmulDescDestroy(desc);
}

void CublasLtGemm::gemm_mxfp8_nt(
    const fp8_e4m3* A,
    const uint8_t*  d_sf_a,
    const fp8_e4m3* B,
    const uint8_t*  d_sf_b,
    bf16*           C,
    int32_t         M,
    int32_t         N,
    int32_t         K,
    cudaStream_t    stream,
    float           alpha,
    float           beta,
    int32_t         ldc) const {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (ldc <= 0) ldc = N;

    const CachedPlan& plan = get_or_create_plan(M, N, K, ldc, 2);

    cublasLtMatmulDesc_t desc = nullptr;
    cublasOperation_t trans_t = CUBLAS_OP_T;
    cublasOperation_t trans_n = CUBLAS_OP_N;
    auto mxfp8_mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
    const void* sf_b_ptr = static_cast<const void*>(d_sf_b);
    const void* sf_a_ptr = static_cast<const void*>(d_sf_a);
    EG2_CUBLAS_CHECK(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    EG2_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_t, sizeof(trans_t)));
    EG2_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_n, sizeof(trans_n)));
    EG2_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &mxfp8_mode, sizeof(mxfp8_mode)));
    EG2_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &mxfp8_mode, sizeof(mxfp8_mode)));
    EG2_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sf_b_ptr, sizeof(sf_b_ptr)));
    EG2_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sf_a_ptr, sizeof(sf_a_ptr)));

    const void* c_src = (beta == 0.0f) ? nullptr : static_cast<const void*>(C);
    EG2_CUBLAS_CHECK(cublasLtMatmul(
        handle_, desc,
        &alpha,
        B, plan.layout_b,
        A, plan.layout_a,
        &beta,
        c_src, plan.layout_c,
        C, plan.layout_c,
        &plan.algo,
        workspace_, workspace_bytes_,
        stream));

    cublasLtMatmulDescDestroy(desc);
}

} // namespace eg2
