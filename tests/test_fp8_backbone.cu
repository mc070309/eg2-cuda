#include "eg2/backbone/backbone.hpp"
#include "eg2/common.hpp"
#include "eg2/ops/attention.hpp"
#include "eg2/ops/fp8.hpp"
#include "eg2/ops/gemm.hpp"
#include "eg2/runtime/arena.hpp"
#include "eg2/runtime/stream_pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

struct DualWeightStore {
    std::vector<void*>   allocs;
    eg2::BackboneWeights view;

    ~DualWeightStore() {
        for (void* p : allocs) cudaFree(p);
    }

    eg2::bf16* upload_bf16(const std::vector<float>& src) {
        std::vector<eg2::bf16> h(src.size());
        for (size_t i = 0; i < src.size(); ++i) h[i] = __float2bfloat16_rn(src[i]);
        eg2::bf16* d = nullptr;
        EG2_CUDA_CHECK(cudaMalloc(&d, h.size() * sizeof(eg2::bf16)));
        EG2_CUDA_CHECK(cudaMemcpy(d, h.data(), h.size() * sizeof(eg2::bf16), cudaMemcpyHostToDevice));
        allocs.push_back(d);
        return d;
    }

    eg2::Fp8Weight quantize_from_bf16(const eg2::bf16* d_bf16, int rows, int cols, cudaStream_t stream) {
        eg2::fp8_e4m3* d_q = nullptr;
        float*         d_s = nullptr;
        EG2_CUDA_CHECK(cudaMalloc(&d_q, static_cast<size_t>(rows) * cols * sizeof(eg2::fp8_e4m3)));
        EG2_CUDA_CHECK(cudaMalloc(&d_s, sizeof(float)));
        eg2::quantize_weight_bf16_to_fp8(d_bf16, d_q, d_s, rows, cols, stream);
        allocs.push_back(d_q);
        allocs.push_back(d_s);
        return eg2::Fp8Weight{d_q, d_s};
    }

    eg2::MxFp8Weight quantize_mxfp8_from_bf16(const eg2::bf16* d_bf16, int rows, int cols, cudaStream_t stream) {
        eg2::fp8_e4m3* d_q  = nullptr;
        uint8_t*       d_sf = nullptr;
        EG2_CUDA_CHECK(cudaMalloc(&d_q, static_cast<size_t>(rows) * cols * sizeof(eg2::fp8_e4m3)));
        EG2_CUDA_CHECK(cudaMalloc(&d_sf, eg2::mxfp8_sf_bytes(rows, cols)));
        eg2::quantize_weight_bf16_to_mxfp8(d_bf16, d_q, d_sf, rows, cols, stream);
        allocs.push_back(d_q);
        allocs.push_back(d_sf);
        return eg2::MxFp8Weight{d_q, d_sf};
    }
};

void test_fp8_gemm_unit() {
    std::printf("[Test 1] Blackwell Native FP8 E4M3 GEMM Unit Accuracy Check...\n");
    eg2::StreamPool streams;
    eg2::CublasLtGemm gemm;

    struct Shape { int M; int N; int K; };
    const Shape shapes[] = {
        {64, 512, 512},
        {80, 128, 256},
        {80, 512, 256},
        {80, 256, 256},
        {80, 1024, 256},
        {80, 256, 512},
        {80, 256, 128},
    };
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    for (const auto& s : shapes) {
        const int M = s.M, N = s.N, K = s.K;
        std::vector<eg2::bf16> hA(M * K), hB(N * K);
        for (auto& v : hA) v = __float2bfloat16_rn(nd(rng));
        for (auto& v : hB) v = __float2bfloat16_rn(nd(rng));

        eg2::bf16 *dA = nullptr, *dB = nullptr, *dC_bf16 = nullptr, *dC_fp8 = nullptr;
        eg2::fp8_e4m3 *dA8 = nullptr, *dB8 = nullptr;
        float *dSA = nullptr, *dSB = nullptr, *dTmp = nullptr;
        EG2_CUDA_CHECK(cudaMalloc(&dA, M * K * sizeof(eg2::bf16)));
        EG2_CUDA_CHECK(cudaMalloc(&dB, N * K * sizeof(eg2::bf16)));
        EG2_CUDA_CHECK(cudaMalloc(&dC_bf16, M * N * sizeof(eg2::bf16)));
        EG2_CUDA_CHECK(cudaMalloc(&dC_fp8,  M * N * sizeof(eg2::bf16)));
        EG2_CUDA_CHECK(cudaMalloc(&dA8, M * K * sizeof(eg2::fp8_e4m3)));
        EG2_CUDA_CHECK(cudaMalloc(&dB8, N * K * sizeof(eg2::fp8_e4m3)));
        EG2_CUDA_CHECK(cudaMalloc(&dSA, sizeof(float)));
        EG2_CUDA_CHECK(cudaMalloc(&dSB, sizeof(float)));
        EG2_CUDA_CHECK(cudaMalloc(&dTmp, eg2::kFp8AbsmaxScratchFloats * sizeof(float)));

        EG2_CUDA_CHECK(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(eg2::bf16), cudaMemcpyHostToDevice));
        EG2_CUDA_CHECK(cudaMemcpy(dB, hB.data(), hB.size() * sizeof(eg2::bf16), cudaMemcpyHostToDevice));
        EG2_CUDA_CHECK(cudaDeviceSynchronize());

        eg2::quantize_weight_bf16_to_fp8(dB, dB8, dSB, N, K, streams.backbone());
        eg2::launch_quantize_bf16_to_fp8_dynamic(dA, dA8, dSA, dTmp, M, M, K, streams.backbone());

        gemm.gemm_bf16_nt(dA, dB, dC_bf16, M, N, K, streams.backbone());
        gemm.gemm_fp8_nt(dA8, dSA, dB8, dSB, dC_fp8, M, N, K, streams.backbone());
        EG2_CUDA_CHECK(cudaStreamSynchronize(streams.backbone()));

        std::vector<eg2::bf16> c_bf(M * N), c_fp(M * N);
        EG2_CUDA_CHECK(cudaMemcpy(c_bf.data(), dC_bf16, c_bf.size() * sizeof(eg2::bf16), cudaMemcpyDeviceToHost));
        EG2_CUDA_CHECK(cudaMemcpy(c_fp.data(), dC_fp8,  c_fp.size() * sizeof(eg2::bf16), cudaMemcpyDeviceToHost));

        double dot = 0.0, n1 = 0.0, n2 = 0.0;
        for (size_t i = 0; i < c_bf.size(); ++i) {
            double a = __bfloat162float(c_bf[i]);
            double b = __bfloat162float(c_fp[i]);
            dot += a * b; n1 += a * a; n2 += b * b;
        }
        double cos_sim = dot / (std::sqrt(n1) * std::sqrt(n2));
        std::printf("  FP8 vs BF16 (%2dx%4dx%3d): cosine = %.6f, norm_bf=%.2f, norm_fp8=%.2f\n",
                    M, N, K, cos_sim, std::sqrt(n1), std::sqrt(n2));
        if (!(cos_sim > 0.998)) {
            std::fprintf(stderr, "FP8 GEMM unit accuracy FAILED (cos=%.6f)\n", cos_sim);
            std::exit(1);
        }

        cudaFree(dA); cudaFree(dB); cudaFree(dC_bf16); cudaFree(dC_fp8);
        cudaFree(dA8); cudaFree(dB8); cudaFree(dSA); cudaFree(dSB); cudaFree(dTmp);
    }
    std::printf("  Done!\n\n");
}

void test_fp8_flash_attn_unit() {
    std::printf("[Test 1b] Blackwell FP8 m16n8k32 FlashAttention Accuracy & Kernel Speedup (d=64, 128, 256 SWA, 512 Global)...\n");
    eg2::StreamPool streams;
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    struct AttnCase {
        const char* name;
        int Hq, Hkv, dh, win_half;
        std::vector<int32_t> seqlens;
        int iters;
    };
    const AttnCase cases[] = {
        {"d= 64 Varlen Full ", 4, 2,  64,  -1, {37, 131, 69}, 40},
        {"d=128 Varlen SWA  ", 4, 1, 128,  32, {37, 131, 69}, 40},
        {"d=256 SWA    4096t", 4, 2, 256, 256, {4096},        30},
        {"d=512 Global 2048t", 4, 1, 512,  -1, {2048},        20},
        {"d=512 Global 4096t", 4, 1, 512,  -1, {4096},        10},
    };

    cudaEvent_t t0, t1;
    EG2_CUDA_CHECK(cudaEventCreate(&t0));
    EG2_CUDA_CHECK(cudaEventCreate(&t1));

    for (const auto& c : cases) {
        const int B = static_cast<int>(c.seqlens.size());
        std::vector<int32_t> cu(B + 1, 0);
        int max_seq = 0;
        for (int b = 0; b < B; ++b) {
            cu[b + 1] = cu[b] + c.seqlens[b];
            max_seq = std::max(max_seq, c.seqlens[b]);
        }
        const int T = cu[B];
        std::vector<int32_t> pos(T);
        for (int b = 0; b < B; ++b)
            for (int t = cu[b]; t < cu[b + 1]; ++t) pos[t] = t - cu[b];

        const int qkv_dim = (c.Hq + 2 * c.Hkv) * c.dh;
        std::vector<eg2::bf16> h_qkv(static_cast<size_t>(T) * qkv_dim);
        for (auto& x : h_qkv) x = __float2bfloat16_rn(nd(rng));
        const float qk_s = 1.0f / std::pow(static_cast<float>(c.dh), 0.25f);
        std::vector<eg2::bf16> h_qn(c.dh, __float2bfloat16_rn(qk_s));
        std::vector<eg2::bf16> h_kn(c.dh, __float2bfloat16_rn(qk_s));

        eg2::bf16 *d_qkv = nullptr, *d_qn = nullptr, *d_kn = nullptr;
        eg2::bf16 *d_qb = nullptr, *d_kb = nullptr, *d_vb = nullptr;
        eg2::fp8_e4m3 *d_qf = nullptr, *d_kf = nullptr, *d_vf = nullptr;
        float *d_qs = nullptr, *d_ks = nullptr, *d_vs = nullptr;
        eg2::bf16 *d_ob = nullptr, *d_of = nullptr;
        int32_t *d_cu = nullptr, *d_pos = nullptr;

        EG2_CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * sizeof(eg2::bf16)));
        EG2_CUDA_CHECK(cudaMalloc(&d_qn,  c.dh * sizeof(eg2::bf16)));
        EG2_CUDA_CHECK(cudaMalloc(&d_kn,  c.dh * sizeof(eg2::bf16)));
        EG2_CUDA_CHECK(cudaMalloc(&d_qb,  static_cast<size_t>(T) * c.Hq  * c.dh * sizeof(eg2::bf16)));
        EG2_CUDA_CHECK(cudaMalloc(&d_kb,  static_cast<size_t>(T) * c.Hkv * c.dh * sizeof(eg2::bf16)));
        EG2_CUDA_CHECK(cudaMalloc(&d_vb,  static_cast<size_t>(T) * c.Hkv * c.dh * sizeof(eg2::bf16)));
        EG2_CUDA_CHECK(cudaMalloc(&d_qf,  static_cast<size_t>(T) * c.Hq  * c.dh * sizeof(eg2::fp8_e4m3)));
        EG2_CUDA_CHECK(cudaMalloc(&d_kf,  static_cast<size_t>(T) * c.Hkv * c.dh * sizeof(eg2::fp8_e4m3)));
        EG2_CUDA_CHECK(cudaMalloc(&d_vf,  static_cast<size_t>(T) * c.Hkv * c.dh * sizeof(eg2::fp8_e4m3)));
        EG2_CUDA_CHECK(cudaMalloc(&d_qs,  static_cast<size_t>(T) * c.Hq  * sizeof(float)));
        EG2_CUDA_CHECK(cudaMalloc(&d_ks,  static_cast<size_t>(T) * c.Hkv * sizeof(float)));
        EG2_CUDA_CHECK(cudaMalloc(&d_vs,  static_cast<size_t>(T) * c.Hkv * sizeof(float)));
        EG2_CUDA_CHECK(cudaMalloc(&d_ob,  static_cast<size_t>(T) * c.Hq  * c.dh * sizeof(eg2::bf16)));
        EG2_CUDA_CHECK(cudaMalloc(&d_of,  static_cast<size_t>(T) * c.Hq  * c.dh * sizeof(eg2::bf16)));
        EG2_CUDA_CHECK(cudaMalloc(&d_cu,  cu.size() * sizeof(int32_t)));
        EG2_CUDA_CHECK(cudaMalloc(&d_pos, pos.size() * sizeof(int32_t)));

        EG2_CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(eg2::bf16), cudaMemcpyHostToDevice));
        EG2_CUDA_CHECK(cudaMemcpy(d_qn,  h_qn.data(),  h_qn.size()  * sizeof(eg2::bf16), cudaMemcpyHostToDevice));
        EG2_CUDA_CHECK(cudaMemcpy(d_kn,  h_kn.data(),  h_kn.size()  * sizeof(eg2::bf16), cudaMemcpyHostToDevice));
        EG2_CUDA_CHECK(cudaMemcpy(d_cu,  cu.data(),    cu.size()    * sizeof(int32_t),   cudaMemcpyHostToDevice));
        EG2_CUDA_CHECK(cudaMemcpy(d_pos, pos.data(),   pos.size()   * sizeof(int32_t),   cudaMemcpyHostToDevice));
        EG2_CUDA_CHECK(cudaDeviceSynchronize());

        eg2::launch_qkv_norm_rope_1d(d_qkv, d_qn, d_kn, d_pos, d_qb, d_kb, d_vb,
                                     T, c.Hq, c.Hkv, c.dh, 10000.0f, 1e-6f, streams.backbone());
        eg2::launch_qkv_norm_rope_1d_fp8(d_qkv, d_qn, d_kn, d_pos, d_qf, d_kf, d_vf, d_qs, d_ks, d_vs,
                                         T, c.Hq, c.Hkv, c.dh, 10000.0f, 1e-6f, streams.backbone());

        eg2::launch_varlen_bidirectional_flash_attn(
            d_qb, d_kb, d_vb, d_cu, d_ob, B, max_seq, c.Hq, c.Hkv, c.dh,
            1.0f, c.win_half, eg2::ClampRange::none(), streams.backbone());
        eg2::launch_varlen_bidirectional_flash_attn_fp8(
            d_qf, d_kf, d_vf, d_qs, d_ks, d_vs, d_cu, d_of, B, max_seq, c.Hq, c.Hkv, c.dh,
            1.0f, c.win_half, eg2::ClampRange::none(), streams.backbone());
        EG2_CUDA_CHECK(cudaStreamSynchronize(streams.backbone()));

        std::vector<eg2::bf16> h_ob(static_cast<size_t>(T) * c.Hq * c.dh), h_of(h_ob.size());
        EG2_CUDA_CHECK(cudaMemcpy(h_ob.data(), d_ob, h_ob.size() * sizeof(eg2::bf16), cudaMemcpyDeviceToHost));
        EG2_CUDA_CHECK(cudaMemcpy(h_of.data(), d_of, h_of.size() * sizeof(eg2::bf16), cudaMemcpyDeviceToHost));

        double dot = 0.0, n1 = 0.0, n2 = 0.0;
        for (size_t i = 0; i < h_ob.size(); ++i) {
            double a = __bfloat162float(h_ob[i]), b = __bfloat162float(h_of[i]);
            dot += a * b; n1 += a * a; n2 += b * b;
        }
        double cos_sim = dot / (std::sqrt(n1) * std::sqrt(n2));

        // Benchmark raw FlashAttention kernel (BF16 vs FP8 m16n8k32)
        for (int w = 0; w < 3; ++w) {
            eg2::launch_varlen_bidirectional_flash_attn(
                d_qb, d_kb, d_vb, d_cu, d_ob, B, max_seq, c.Hq, c.Hkv, c.dh,
                1.0f, c.win_half, eg2::ClampRange::none(), streams.backbone());
        }
        EG2_CUDA_CHECK(cudaEventRecord(t0, streams.backbone()));
        for (int it = 0; it < c.iters; ++it) {
            eg2::launch_varlen_bidirectional_flash_attn(
                d_qb, d_kb, d_vb, d_cu, d_ob, B, max_seq, c.Hq, c.Hkv, c.dh,
                1.0f, c.win_half, eg2::ClampRange::none(), streams.backbone());
        }
        EG2_CUDA_CHECK(cudaEventRecord(t1, streams.backbone()));
        EG2_CUDA_CHECK(cudaEventSynchronize(t1));
        float bf_ms = 0.0f;
        EG2_CUDA_CHECK(cudaEventElapsedTime(&bf_ms, t0, t1));
        bf_ms /= c.iters;

        for (int w = 0; w < 3; ++w) {
            eg2::launch_varlen_bidirectional_flash_attn_fp8(
                d_qf, d_kf, d_vf, d_qs, d_ks, d_vs, d_cu, d_of, B, max_seq, c.Hq, c.Hkv, c.dh,
                1.0f, c.win_half, eg2::ClampRange::none(), streams.backbone());
        }
        EG2_CUDA_CHECK(cudaEventRecord(t0, streams.backbone()));
        for (int it = 0; it < c.iters; ++it) {
            eg2::launch_varlen_bidirectional_flash_attn_fp8(
                d_qf, d_kf, d_vf, d_qs, d_ks, d_vs, d_cu, d_of, B, max_seq, c.Hq, c.Hkv, c.dh,
                1.0f, c.win_half, eg2::ClampRange::none(), streams.backbone());
        }
        EG2_CUDA_CHECK(cudaEventRecord(t1, streams.backbone()));
        EG2_CUDA_CHECK(cudaEventSynchronize(t1));
        float fp8_ms = 0.0f;
        EG2_CUDA_CHECK(cudaEventElapsedTime(&fp8_ms, t0, t1));
        fp8_ms /= c.iters;

        std::printf("  %s | cos = %.6f | BF16: %6.3f ms | FP8 m16n8k32: %6.3f ms (%.2fx)\n",
                    c.name, cos_sim, bf_ms, fp8_ms, bf_ms / fp8_ms);
        if (!(cos_sim > 0.995)) {
            std::fprintf(stderr, "FP8 FlashAttention accuracy FAILED (cos=%.6f)\n", cos_sim);
            std::exit(1);
        }

        cudaFree(d_qkv); cudaFree(d_qn); cudaFree(d_kn);
        cudaFree(d_qb);  cudaFree(d_kb); cudaFree(d_vb);
        cudaFree(d_qf);  cudaFree(d_kf); cudaFree(d_vf);
        cudaFree(d_qs);  cudaFree(d_ks); cudaFree(d_vs);
        cudaFree(d_ob);  cudaFree(d_of);
        cudaFree(d_cu);  cudaFree(d_pos);
    }
    cudaEventDestroy(t0); cudaEventDestroy(t1);
    std::printf("  PASS!\n\n");
}

void test_fp8_backbone_6l_accuracy() {
    std::printf("[Test 2] 6-Layer 5:1 Varlen Backbone: FP8 W8A8 vs BF16 Accuracy (non-16-aligned T=67)...\n");

    eg2::ModelConfig cfg;
    cfg.hidden_size         = 256;
    cfg.intermediate_dim    = 512;
    cfg.ple_dim             = 128;
    cfg.output_dim          = 768;
    cfg.num_layers          = 6;
    cfg.swa_num_heads       = 4;
    cfg.swa_num_kv_heads    = 2;
    cfg.swa_head_dim        = 64;
    cfg.global_num_heads    = 4;
    cfg.global_num_kv_heads = 1;
    cfg.global_head_dim     = 128;
    cfg.swa_window          = 16;

    eg2::StreamPool streams;
    eg2::CublasLtGemm gemm;
    eg2::GpuArena arena(32 * 1024 * 1024);

    std::mt19937 rng(2026);
    auto rand_vec = [&](size_t n, float s) {
        std::normal_distribution<float> nd(0.0f, s);
        std::vector<float> v(n);
        for (auto& x : v) x = nd(rng);
        return v;
    };
    auto rand_pos = [&](size_t n) {
        std::uniform_real_distribution<float> ud(0.85f, 1.15f);
        std::vector<float> v(n);
        for (auto& x : v) x = ud(rng);
        return v;
    };

    const int D = cfg.hidden_size, D_ff = cfg.intermediate_dim, D_ple = cfg.ple_dim;
    DualWeightStore store;
    store.view.per_layer_model_proj_w     = store.upload_bf16(rand_vec(static_cast<size_t>(cfg.num_layers * D_ple) * D, 0.05f));
    store.view.per_layer_model_proj_fp8   = store.quantize_from_bf16(store.view.per_layer_model_proj_w, cfg.num_layers * D_ple, D, streams.backbone());
    store.view.per_layer_model_proj_mxfp8 = store.quantize_mxfp8_from_bf16(store.view.per_layer_model_proj_w, cfg.num_layers * D_ple, D, streams.backbone());
    store.view.per_layer_proj_norm_w      = store.upload_bf16(rand_pos(D_ple));
    store.view.output_norm_w              = store.upload_bf16(rand_pos(D));
    store.view.output_proj_w              = store.upload_bf16(rand_vec(static_cast<size_t>(cfg.output_dim) * D, 0.05f));

    store.view.layers.resize(cfg.num_layers);
    for (int l = 0; l < cfg.num_layers; ++l) {
        const bool is_swa = cfg.is_swa_layer(l);
        const int Hq  = is_swa ? cfg.swa_num_heads    : cfg.global_num_heads;
        const int Hkv = is_swa ? cfg.swa_num_kv_heads : cfg.global_num_kv_heads;
        const int dh  = is_swa ? cfg.swa_head_dim     : cfg.global_head_dim;
        const int qkv = (Hq + 2 * Hkv) * dh;

        auto& lw = store.view.layers[l];
        lw.attn_norm_w      = store.upload_bf16(rand_pos(D));
        lw.qkv_w            = store.upload_bf16(rand_vec(static_cast<size_t>(qkv) * D, 0.05f));
        lw.qkv_fp8          = store.quantize_from_bf16(lw.qkv_w, qkv, D, streams.backbone());
        lw.qkv_mxfp8        = store.quantize_mxfp8_from_bf16(lw.qkv_w, qkv, D, streams.backbone());
        // Realistic Q/K norm scale (~1/d_head^0.25) so Q.K^T with attn_scale=1.0 has O(1) logits (like trained Gemma4)
        const float qk_scale = 1.0f / std::pow(static_cast<float>(dh), 0.25f);
        auto qn = rand_pos(dh); for (auto& x : qn) x *= qk_scale;
        auto kn = rand_pos(dh); for (auto& x : kn) x *= qk_scale;
        lw.q_norm_w         = store.upload_bf16(qn);
        lw.k_norm_w         = store.upload_bf16(kn);
        lw.o_w              = store.upload_bf16(rand_vec(static_cast<size_t>(D) * Hq * dh, 0.05f));
        lw.o_fp8            = store.quantize_from_bf16(lw.o_w, D, Hq * dh, streams.backbone());
        lw.o_mxfp8          = store.quantize_mxfp8_from_bf16(lw.o_w, D, Hq * dh, streams.backbone());
        lw.attn_post_norm_w = store.upload_bf16(rand_pos(D));
        lw.ffn_norm_w       = store.upload_bf16(rand_pos(D));
        lw.gate_up_w        = store.upload_bf16(rand_vec(static_cast<size_t>(2 * D_ff) * D, 0.05f));
        lw.gate_up_fp8      = store.quantize_from_bf16(lw.gate_up_w, 2 * D_ff, D, streams.backbone());
        lw.gate_up_mxfp8    = store.quantize_mxfp8_from_bf16(lw.gate_up_w, 2 * D_ff, D, streams.backbone());
        lw.down_w           = store.upload_bf16(rand_vec(static_cast<size_t>(D) * D_ff, 0.05f));
        lw.down_fp8         = store.quantize_from_bf16(lw.down_w, D, D_ff, streams.backbone());
        lw.down_mxfp8       = store.quantize_mxfp8_from_bf16(lw.down_w, D, D_ff, streams.backbone());
        lw.ffn_post_norm_w  = store.upload_bf16(rand_pos(D));
        lw.ple_gate_w       = store.upload_bf16(rand_vec(static_cast<size_t>(D_ple) * D, 0.05f));
        lw.ple_gate_fp8     = store.quantize_from_bf16(lw.ple_gate_w, D_ple, D, streams.backbone());
        lw.ple_gate_mxfp8   = store.quantize_mxfp8_from_bf16(lw.ple_gate_w, D_ple, D, streams.backbone());
        lw.ple_proj_w       = store.upload_bf16(rand_vec(static_cast<size_t>(D) * D_ple, 0.05f));
        lw.ple_proj_fp8     = store.quantize_from_bf16(lw.ple_proj_w, D, D_ple, streams.backbone());
        lw.ple_proj_mxfp8   = store.quantize_mxfp8_from_bf16(lw.ple_proj_w, D, D_ple, streams.backbone());
        lw.ple_post_norm_w  = store.upload_bf16(rand_pos(D));
        lw.out_scale        = 0.9f + 0.03f * l;
    }

    const std::vector<int32_t> cu = {0, 13, 48, 67}; // B=3, T=67 -> T_pad=80!
    const int B = 3, T = 67, max_seq = 35;
    std::vector<int32_t> pos(T);
    for (int b = 0; b < B; ++b)
        for (int t = cu[b]; t < cu[b + 1]; ++t) pos[t] = t - cu[b];

    eg2::bf16* d_inp = store.upload_bf16(rand_vec(static_cast<size_t>(T) * D, 1.0f));
    int32_t *d_cu = nullptr, *d_pos = nullptr;
    float *d_emb_bf = nullptr, *d_emb_fp = nullptr, *d_emb_mx = nullptr;
    EG2_CUDA_CHECK(cudaMalloc(&d_cu, cu.size() * sizeof(int32_t)));
    EG2_CUDA_CHECK(cudaMalloc(&d_pos, pos.size() * sizeof(int32_t)));
    EG2_CUDA_CHECK(cudaMalloc(&d_emb_bf, B * 768 * sizeof(float)));
    EG2_CUDA_CHECK(cudaMalloc(&d_emb_fp, B * 768 * sizeof(float)));
    EG2_CUDA_CHECK(cudaMalloc(&d_emb_mx, B * 768 * sizeof(float)));
    EG2_CUDA_CHECK(cudaMemcpy(d_cu, cu.data(), cu.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    EG2_CUDA_CHECK(cudaMemcpy(d_pos, pos.data(), pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    EG2_CUDA_CHECK(cudaDeviceSynchronize());

    eg2::PackedBatchView batch{d_inp, d_cu, d_pos, B, T, max_seq};

    // Quick 1-layer check + 6-layer check (BF16 vs Per-Tensor FP8 vs Zero-Quant MXFP8!)
    for (int test_layers : {1, 6}) {
        eg2::ModelConfig cfg_t = cfg;
        cfg_t.num_layers = test_layers;
        eg2::BackboneWeights w_t = store.view;
        w_t.layers.resize(test_layers);
        if (test_layers == 1) {
            w_t.per_layer_model_proj_w     = store.upload_bf16(rand_vec(static_cast<size_t>(1 * D_ple) * D, 0.05f));
            w_t.per_layer_model_proj_fp8   = store.quantize_from_bf16(w_t.per_layer_model_proj_w, 1 * D_ple, D, streams.backbone());
            w_t.per_layer_model_proj_mxfp8 = store.quantize_mxfp8_from_bf16(w_t.per_layer_model_proj_w, 1 * D_ple, D, streams.backbone());
        }
        eg2::Backbone bb_t(cfg_t, w_t, gemm);
        bb_t.forward(batch, d_emb_bf, 768, arena, streams.backbone());
        bb_t.forward_fp8(batch, d_emb_fp, 768, arena, streams.backbone());
        bb_t.forward_mxfp8(batch, d_emb_mx, 768, arena, streams.backbone());
        EG2_CUDA_CHECK(cudaStreamSynchronize(streams.backbone()));

        std::vector<float> e_bf(B * 768), e_fp(B * 768), e_mx(B * 768);
        EG2_CUDA_CHECK(cudaMemcpy(e_bf.data(), d_emb_bf, e_bf.size() * sizeof(float), cudaMemcpyDeviceToHost));
        EG2_CUDA_CHECK(cudaMemcpy(e_fp.data(), d_emb_fp, e_fp.size() * sizeof(float), cudaMemcpyDeviceToHost));
        EG2_CUDA_CHECK(cudaMemcpy(e_mx.data(), d_emb_mx, e_mx.size() * sizeof(float), cudaMemcpyDeviceToHost));

        auto cos_req = [&](const std::vector<float>& a, const std::vector<float>& c, int b) {
            double dot = 0.0, n1 = 0.0, n2 = 0.0;
            for (int d = 0; d < 768; ++d) {
                double x = a[b * 768 + d], y = c[b * 768 + d];
                dot += x * y; n1 += x * x; n2 += y * y;
            }
            return dot / (std::sqrt(n1) * std::sqrt(n2));
        };

        for (int b = 0; b < B; ++b) {
            double cos_fp = cos_req(e_bf, e_fp, b);
            double cos_mx = cos_req(e_bf, e_mx, b);
            std::printf("  [%dL] Req %d (len=%2d): FP8 cos = %.6f | MXFP8 (Zero-Quant) cos = %.6f\n",
                        test_layers, b, cu[b + 1] - cu[b], cos_fp, cos_mx);
            const double min_cos = (test_layers == 1) ? 0.995 : 0.985;
            if (!(cos_fp > min_cos) || !(cos_mx > min_cos)) {
                std::fprintf(stderr, "FP8/MXFP8 %dL Backbone accuracy FAILED (fp=%.6f, mx=%.6f)\n", test_layers, cos_fp, cos_mx);
                std::exit(1);
            }
        }
    }

    cudaFree(d_cu); cudaFree(d_pos); cudaFree(d_emb_bf); cudaFree(d_emb_fp); cudaFree(d_emb_mx);
    std::printf("  PASS!\n\n");
}

void benchmark_bf16_vs_fp8_24l() {
    std::printf("[Test 3] Full-Scale 24-Layer Backbone: BF16 vs Blackwell FP8 W8A8 (RTX 5060 sm_120)...\n");

    eg2::ModelConfig cfg;
    const int D = cfg.hidden_size, D_ff = cfg.intermediate_dim, D_ple = cfg.ple_dim;

    eg2::StreamPool   streams;
    eg2::CublasLtGemm gemm;
    eg2::GpuArena     arena(512 * 1024 * 1024);

    DualWeightStore store;
    auto make_const = [&](size_t n, float v) {
        std::vector<float> h(n, v);
        return store.upload_bf16(h);
    };

    store.view.per_layer_model_proj_w     = make_const(static_cast<size_t>(cfg.num_layers * D_ple) * D, 0.01f);
    store.view.per_layer_model_proj_fp8   = store.quantize_from_bf16(store.view.per_layer_model_proj_w, cfg.num_layers * D_ple, D, streams.backbone());
    store.view.per_layer_model_proj_mxfp8 = store.quantize_mxfp8_from_bf16(store.view.per_layer_model_proj_w, cfg.num_layers * D_ple, D, streams.backbone());
    store.view.per_layer_proj_norm_w      = make_const(D_ple, 1.0f);
    store.view.output_norm_w              = make_const(D, 1.0f);
    store.view.output_proj_w              = make_const(static_cast<size_t>(cfg.output_dim) * D, 0.01f);

    store.view.layers.resize(cfg.num_layers);
    for (int l = 0; l < cfg.num_layers; ++l) {
        const bool is_swa = cfg.is_swa_layer(l);
        const int Hq  = is_swa ? cfg.swa_num_heads    : cfg.global_num_heads;
        const int Hkv = is_swa ? cfg.swa_num_kv_heads : cfg.global_num_kv_heads;
        const int dh  = is_swa ? cfg.swa_head_dim     : cfg.global_head_dim;
        const int qkv = (Hq + 2 * Hkv) * dh;

        auto& lw = store.view.layers[l];
        lw.attn_norm_w      = make_const(D, 1.0f);
        lw.qkv_w            = make_const(static_cast<size_t>(qkv) * D, 0.01f);
        lw.qkv_fp8          = store.quantize_from_bf16(lw.qkv_w, qkv, D, streams.backbone());
        lw.qkv_mxfp8        = store.quantize_mxfp8_from_bf16(lw.qkv_w, qkv, D, streams.backbone());
        lw.q_norm_w         = make_const(dh, 1.0f);
        lw.k_norm_w         = make_const(dh, 1.0f);
        lw.o_w              = make_const(static_cast<size_t>(D) * Hq * dh, 0.01f);
        lw.o_fp8            = store.quantize_from_bf16(lw.o_w, D, Hq * dh, streams.backbone());
        lw.o_mxfp8          = store.quantize_mxfp8_from_bf16(lw.o_w, D, Hq * dh, streams.backbone());
        lw.attn_post_norm_w = make_const(D, 1.0f);
        lw.ffn_norm_w       = make_const(D, 1.0f);
        lw.gate_up_w        = make_const(static_cast<size_t>(2 * D_ff) * D, 0.01f);
        lw.gate_up_fp8      = store.quantize_from_bf16(lw.gate_up_w, 2 * D_ff, D, streams.backbone());
        lw.gate_up_mxfp8    = store.quantize_mxfp8_from_bf16(lw.gate_up_w, 2 * D_ff, D, streams.backbone());
        lw.down_w           = make_const(static_cast<size_t>(D) * D_ff, 0.01f);
        lw.down_fp8         = store.quantize_from_bf16(lw.down_w, D, D_ff, streams.backbone());
        lw.down_mxfp8       = store.quantize_mxfp8_from_bf16(lw.down_w, D, D_ff, streams.backbone());
        lw.ffn_post_norm_w  = make_const(D, 1.0f);
        lw.ple_gate_w       = make_const(static_cast<size_t>(D_ple) * D, 0.01f);
        lw.ple_gate_fp8     = store.quantize_from_bf16(lw.ple_gate_w, D_ple, D, streams.backbone());
        lw.ple_gate_mxfp8   = store.quantize_mxfp8_from_bf16(lw.ple_gate_w, D_ple, D, streams.backbone());
        lw.ple_proj_w       = make_const(static_cast<size_t>(D) * D_ple, 0.01f);
        lw.ple_proj_fp8     = store.quantize_from_bf16(lw.ple_proj_w, D, D_ple, streams.backbone());
        lw.ple_proj_mxfp8   = store.quantize_mxfp8_from_bf16(lw.ple_proj_w, D, D_ple, streams.backbone());
        lw.ple_post_norm_w  = make_const(D, 1.0f);
        lw.out_scale        = 1.0f;
    }

    eg2::Backbone bb(cfg, store.view, gemm);

    constexpr int kMaxTok = 8192;
    eg2::bf16* d_inp = nullptr;
    int32_t *d_cu = nullptr, *d_pos = nullptr;
    float* d_emb = nullptr;
    EG2_CUDA_CHECK(cudaMalloc(&d_inp, static_cast<size_t>(kMaxTok) * D * sizeof(eg2::bf16)));
    EG2_CUDA_CHECK(cudaMalloc(&d_cu,  65 * sizeof(int32_t)));
    EG2_CUDA_CHECK(cudaMalloc(&d_pos, kMaxTok * sizeof(int32_t)));
    EG2_CUDA_CHECK(cudaMalloc(&d_emb, 64 * cfg.output_dim * sizeof(float)));
    EG2_CUDA_CHECK(cudaMemset(d_inp, 0x3C, static_cast<size_t>(kMaxTok) * D * sizeof(eg2::bf16)));

    cudaEvent_t t0, t1;
    EG2_CUDA_CHECK(cudaEventCreate(&t0));
    EG2_CUDA_CHECK(cudaEventCreate(&t1));

    struct Case { const char* label; int B; int L; bool use_graph; int iters; };
    const Case cases[] = {
        {"pp32     B= 1 x L=  32 (Graph)",  1,   32, true,  100},
        {"pp128    B= 1 x L= 128 (Graph)",  1,  128, true,  100},
        {"pp256    B= 1 x L= 256 (Graph)",  1,  256, true,   60},
        {"pp512    B= 1 x L= 512 (Graph)",  1,  512, true,   40},
        {"pp2048   B= 1 x L=2048        ",  1, 2048, false,  15},
        {"pp4096   B= 1 x L=4096        ",  1, 4096, false,  10},
        {"Batched  B=32 x L= 128 (4096t)", 32,  128, false,  20},
        {"Batched  B=16 x L= 512 (8192t)", 16,  512, false,  10},
    };

    auto bench_mode = [&](const eg2::PackedBatchView& batch, int mode, bool use_graph, int iters) -> double {
        auto run_once = [&]() {
            if (mode == 2)      bb.forward_mxfp8(batch, d_emb, 768, arena, streams.backbone());
            else if (mode == 1) bb.forward_fp8(batch, d_emb, 768, arena, streams.backbone());
            else                bb.forward(batch, d_emb, 768, arena, streams.backbone());
        };
        for (int w = 0; w < 5; ++w) run_once();
        EG2_CUDA_CHECK(cudaStreamSynchronize(streams.backbone()));

        if (use_graph) {
            cudaGraph_t g{};
            cudaGraphExec_t exec{};
            EG2_CUDA_CHECK(cudaStreamBeginCapture(streams.backbone(), cudaStreamCaptureModeGlobal));
            run_once();
            EG2_CUDA_CHECK(cudaStreamEndCapture(streams.backbone(), &g));
            EG2_CUDA_CHECK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
            for (int w = 0; w < 5; ++w) EG2_CUDA_CHECK(cudaGraphLaunch(exec, streams.backbone()));
            EG2_CUDA_CHECK(cudaStreamSynchronize(streams.backbone()));

            EG2_CUDA_CHECK(cudaEventRecord(t0, streams.backbone()));
            for (int it = 0; it < iters; ++it) EG2_CUDA_CHECK(cudaGraphLaunch(exec, streams.backbone()));
            EG2_CUDA_CHECK(cudaEventRecord(t1, streams.backbone()));
            EG2_CUDA_CHECK(cudaEventSynchronize(t1));

            EG2_CUDA_CHECK(cudaGraphExecDestroy(exec));
            EG2_CUDA_CHECK(cudaGraphDestroy(g));
        } else {
            EG2_CUDA_CHECK(cudaEventRecord(t0, streams.backbone()));
            for (int it = 0; it < iters; ++it) run_once();
            EG2_CUDA_CHECK(cudaEventRecord(t1, streams.backbone()));
            EG2_CUDA_CHECK(cudaEventSynchronize(t1));
        }
        float ms = 0.0f;
        EG2_CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
        return ms / iters;
    };

    for (const auto& c : cases) {
        const int T = c.B * c.L;
        std::vector<int32_t> h_cu(c.B + 1), h_pos(T);
        for (int b = 0; b <= c.B; ++b) h_cu[b] = b * c.L;
        for (int b = 0; b < c.B; ++b)
            for (int l = 0; l < c.L; ++l) h_pos[b * c.L + l] = l;
        EG2_CUDA_CHECK(cudaMemcpy(d_cu,  h_cu.data(),  h_cu.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        EG2_CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), h_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        eg2::PackedBatchView batch{d_inp, d_cu, d_pos, c.B, T, c.L};
        double bf_ms  = bench_mode(batch, 0, c.use_graph, c.iters);
        double fp8_ms = bench_mode(batch, 1, c.use_graph, c.iters);
        double mx_ms  = bench_mode(batch, 2, c.use_graph, c.iters);
        double mx_ts  = (T * 1000.0) / mx_ms;

        std::printf("  %s | BF16: %6.2f | FP8: %6.2f (%.2fx) | MXFP8-Fused: %6.2f ms (%.2fx!) | %9.0f tok/s\n",
                    c.label, bf_ms, fp8_ms, bf_ms / fp8_ms, mx_ms, bf_ms / mx_ms, mx_ts);
    }

    cudaEventDestroy(t0); cudaEventDestroy(t1);
    cudaFree(d_inp); cudaFree(d_cu); cudaFree(d_pos); cudaFree(d_emb);
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::setvbuf(stderr, nullptr, _IONBF, 0);
    try {
        cudaDeviceProp prop{};
        EG2_CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
        std::printf("=== eg2-cuda Blackwell FP8 E4M3 (W8A8) Verification & Benchmark ===\n");
        std::printf("GPU: %s (sm_%d%d, %d SMs)\n\n",
                    prop.name, prop.major, prop.minor, prop.multiProcessorCount);

        test_fp8_gemm_unit();
        test_fp8_flash_attn_unit();
        test_fp8_backbone_6l_accuracy();
        benchmark_bf16_vs_fp8_24l();

        std::printf("\nAll Blackwell FP8 checks PASSED!\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Exception: %s\n", e.what());
        return 1;
    }
}
