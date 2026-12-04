#include "eg2/common.hpp"
#include "eg2/engine.hpp"
#include "eg2/frontend/audio_tower.hpp"
#include "eg2/frontend/vision_tower.hpp"
#include "eg2/ops/fp8.hpp"
#include "eg2/ops/gemm.hpp"
#include "eg2/runtime/arena.hpp"
#include "eg2/runtime/stream_pool.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

struct DevAllocPool {
    std::vector<void*> ptrs;
    ~DevAllocPool() {
        for (void* p : ptrs) cudaFree(p);
    }

    eg2::bf16* upload_bf16(const std::vector<float>& src) {
        std::vector<eg2::bf16> h(src.size());
        for (size_t i = 0; i < src.size(); ++i) h[i] = __float2bfloat16_rn(src[i]);
        eg2::bf16* d = nullptr;
        EG2_CUDA_CHECK(cudaMalloc(&d, h.size() * sizeof(eg2::bf16)));
        EG2_CUDA_CHECK(cudaMemcpy(d, h.data(), h.size() * sizeof(eg2::bf16), cudaMemcpyHostToDevice));
        ptrs.push_back(d);
        return d;
    }

    eg2::bf16* alloc_const_bf16(size_t n, float val) {
        std::vector<eg2::bf16> h(n, __float2bfloat16_rn(val));
        eg2::bf16* d = nullptr;
        EG2_CUDA_CHECK(cudaMalloc(&d, n * sizeof(eg2::bf16)));
        EG2_CUDA_CHECK(cudaMemcpy(d, h.data(), n * sizeof(eg2::bf16), cudaMemcpyHostToDevice));
        ptrs.push_back(d);
        return d;
    }

    eg2::Fp8Weight quantize_from_bf16(const eg2::bf16* d_bf16, int rows, int cols, cudaStream_t stream) {
        eg2::fp8_e4m3* d_q = nullptr;
        float*         d_s = nullptr;
        EG2_CUDA_CHECK(cudaMalloc(&d_q, static_cast<size_t>(rows) * cols * sizeof(eg2::fp8_e4m3)));
        EG2_CUDA_CHECK(cudaMalloc(&d_s, sizeof(float)));
        eg2::quantize_weight_bf16_to_fp8(d_bf16, d_q, d_s, rows, cols, stream);
        ptrs.push_back(d_q);
        ptrs.push_back(d_s);
        return eg2::Fp8Weight{d_q, d_s};
    }

    eg2::Fp8Weight alloc_const_fp8(int rows, int cols, float val) {
        eg2::fp8_e4m3* d_q = nullptr;
        float*         d_s = nullptr;
        const size_t n = static_cast<size_t>(rows) * cols;
        EG2_CUDA_CHECK(cudaMalloc(&d_q, n * sizeof(eg2::fp8_e4m3)));
        EG2_CUDA_CHECK(cudaMalloc(&d_s, sizeof(float)));
        const float scale = std::max(std::fabs(val) / 448.0f, 1e-12f);
        eg2::fp8_e4m3 qv(val / scale);
        std::vector<eg2::fp8_e4m3> hq(n, qv);
        EG2_CUDA_CHECK(cudaMemcpy(d_q, hq.data(), n * sizeof(eg2::fp8_e4m3), cudaMemcpyHostToDevice));
        EG2_CUDA_CHECK(cudaMemcpy(d_s, &scale, sizeof(float), cudaMemcpyHostToDevice));
        ptrs.push_back(d_q);
        ptrs.push_back(d_s);
        return eg2::Fp8Weight{d_q, d_s};
    }

    eg2::MxFp8Weight alloc_const_mxfp8(int rows, int cols, float val) {
        eg2::fp8_e4m3* d_q  = nullptr;
        uint8_t*       d_sf = nullptr;
        const size_t n = static_cast<size_t>(rows) * cols;
        const size_t sf_bytes = eg2::mxfp8_sf_bytes(rows, cols);
        EG2_CUDA_CHECK(cudaMalloc(&d_q, n * sizeof(eg2::fp8_e4m3)));
        EG2_CUDA_CHECK(cudaMalloc(&d_sf, sf_bytes));
        EG2_CUDA_CHECK(cudaMemset(d_q, 0x38, n * sizeof(eg2::fp8_e4m3)));
        EG2_CUDA_CHECK(cudaMemset(d_sf, 127, sf_bytes));
        ptrs.push_back(d_q);
        ptrs.push_back(d_sf);
        return eg2::MxFp8Weight{d_q, d_sf};
    }
};

double cosine_bf16(const std::vector<eg2::bf16>& a, const std::vector<eg2::bf16>& b) {
    double dot = 0.0, n1 = 0.0, n2 = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        double x = __bfloat162float(a[i]), y = __bfloat162float(b[i]);
        dot += x * y; n1 += x * x; n2 += y * y;
    }
    return dot / (std::sqrt(n1) * std::sqrt(n2));
}

void test_vision_fp8_accuracy() {
    std::printf("[Test 1] Vision Tower (gemma4v) Multi-Res FP8 vs BF16 Accuracy (96x96 + 144x96, T=90 -> T_pad=96)...\n");

    eg2::ModelConfig cfg;
    cfg.vision_hidden_size      = 128;
    cfg.vision_intermediate_dim = 256;
    cfg.vision_num_heads        = 2;
    cfg.vision_num_kv_heads     = 2;
    cfg.vision_head_dim         = 64;
    cfg.vision_num_layers       = 2;
    cfg.vision_patch_size       = 16;
    cfg.vision_pool_kernel      = 3;
    cfg.hidden_size             = 128;

    eg2::StreamPool streams;
    eg2::CublasLtGemm gemm;
    eg2::GpuArena arena(32 * 1024 * 1024);
    DevAllocPool pool;

    std::mt19937 rng(77);
    auto rvec = [&](size_t n, float s) {
        std::normal_distribution<float> nd(0.0f, s);
        std::vector<float> v(n);
        for (auto& x : v) x = nd(rng);
        return v;
    };
    auto rpos = [&](size_t n, float scale = 1.0f) {
        std::uniform_real_distribution<float> ud(0.85f * scale, 1.15f * scale);
        std::vector<float> v(n);
        for (auto& x : v) x = ud(rng);
        return v;
    };

    const int D = cfg.vision_hidden_size, D_ff = cfg.vision_intermediate_dim;
    const int P = cfg.vision_patch_size, patch_dim = P * P * 3;
    const int qkv_dim = (cfg.vision_num_heads + 2 * cfg.vision_num_kv_heads) * cfg.vision_head_dim;

    eg2::VisionWeights w;
    w.patch_proj_w    = pool.upload_bf16(rvec(static_cast<size_t>(D) * patch_dim, 0.04f));
    w.patch_proj_fp8  = pool.quantize_from_bf16(w.patch_proj_w, D, patch_dim, streams.vision());
    w.pos_tbl_x       = pool.upload_bf16(rvec(static_cast<size_t>(cfg.vision_pos_table_size) * D, 0.1f));
    w.pos_tbl_y       = pool.upload_bf16(rvec(static_cast<size_t>(cfg.vision_pos_table_size) * D, 0.1f));
    w.std_bias        = pool.upload_bf16(rvec(D, 0.05f));
    w.std_scale       = pool.upload_bf16(rpos(D));
    w.mm_input_proj_w = pool.upload_bf16(rvec(static_cast<size_t>(cfg.hidden_size) * D, 0.05f));

    w.layers.resize(cfg.vision_num_layers);
    const float qk_s = 1.0f / std::pow(static_cast<float>(cfg.vision_head_dim), 0.25f);
    for (int l = 0; l < cfg.vision_num_layers; ++l) {
        auto& lw = w.layers[l];
        lw.ln_1_w           = pool.upload_bf16(rpos(D));
        lw.qkv_w            = pool.upload_bf16(rvec(static_cast<size_t>(qkv_dim) * D, 0.05f));
        lw.qkv_fp8          = pool.quantize_from_bf16(lw.qkv_w, qkv_dim, D, streams.vision());
        lw.q_norm           = pool.upload_bf16(rpos(cfg.vision_head_dim, qk_s));
        lw.k_norm           = pool.upload_bf16(rpos(cfg.vision_head_dim, qk_s));
        lw.o_w              = pool.upload_bf16(rvec(static_cast<size_t>(D) * D, 0.05f));
        lw.o_fp8            = pool.quantize_from_bf16(lw.o_w, D, D, streams.vision());
        lw.attn_post_norm_w = pool.upload_bf16(rpos(D));
        lw.ln_2_w           = pool.upload_bf16(rpos(D));
        lw.gate_up_w        = pool.upload_bf16(rvec(static_cast<size_t>(2 * D_ff) * D, 0.05f));
        lw.gate_up_fp8      = pool.quantize_from_bf16(lw.gate_up_w, 2 * D_ff, D, streams.vision());
        lw.down_w           = pool.upload_bf16(rvec(static_cast<size_t>(D) * D_ff, 0.05f));
        lw.down_fp8         = pool.quantize_from_bf16(lw.down_w, D, D_ff, streams.vision());
        lw.ff_post_norm_w   = pool.upload_bf16(rpos(D));
        lw.qkv_in_clamp     = eg2::ClampRange::make(-6.0f, 6.0f);
        lw.down_out_clamp   = eg2::ClampRange::make(-8.0f, 8.0f);
    }

    std::uniform_int_distribution<int> u8d(0, 255);
    std::vector<uint8_t> img0(96 * 96 * 3), img1(144 * 96 * 3);
    for (auto& x : img0) x = static_cast<uint8_t>(u8d(rng));
    for (auto& x : img1) x = static_cast<uint8_t>(u8d(rng));

    uint8_t *d_img0 = nullptr, *d_img1 = nullptr;
    EG2_CUDA_CHECK(cudaMalloc(&d_img0, img0.size()));
    EG2_CUDA_CHECK(cudaMalloc(&d_img1, img1.size()));
    EG2_CUDA_CHECK(cudaMemcpy(d_img0, img0.data(), img0.size(), cudaMemcpyHostToDevice));
    EG2_CUDA_CHECK(cudaMemcpy(d_img1, img1.data(), img1.size(), cudaMemcpyHostToDevice));
    EG2_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<eg2::VisionItemDesc> items = {
        {d_img0, 96, 96, 0, 4},
        {d_img1, 144, 96, 4, 6},
    };
    const int tot_out = 10;
    eg2::bf16 *d_ob = nullptr, *d_of = nullptr;
    EG2_CUDA_CHECK(cudaMalloc(&d_ob, static_cast<size_t>(tot_out) * cfg.hidden_size * sizeof(eg2::bf16)));
    EG2_CUDA_CHECK(cudaMalloc(&d_of, static_cast<size_t>(tot_out) * cfg.hidden_size * sizeof(eg2::bf16)));

    eg2::VisionTower vt(cfg, w, gemm);
    vt.forward(items, d_ob, arena, streams.vision());
    vt.forward_fp8(items, d_of, arena, streams.vision());
    EG2_CUDA_CHECK(cudaStreamSynchronize(streams.vision()));

    std::vector<eg2::bf16> h_ob(static_cast<size_t>(tot_out) * cfg.hidden_size), h_of(h_ob.size());
    EG2_CUDA_CHECK(cudaMemcpy(h_ob.data(), d_ob, h_ob.size() * sizeof(eg2::bf16), cudaMemcpyDeviceToHost));
    EG2_CUDA_CHECK(cudaMemcpy(h_of.data(), d_of, h_of.size() * sizeof(eg2::bf16), cudaMemcpyDeviceToHost));

    double cos_sim = cosine_bf16(h_ob, h_of);
    std::printf("  2L Multi-Res ViT (FP8 GEMM + 2D RoPE FP8 + m16n8k32 FA) vs BF16: cosine = %.6f\n", cos_sim);
    if (!(cos_sim > 0.992)) {
        std::fprintf(stderr, "Vision FP8 accuracy FAILED (cos=%.6f)\n", cos_sim);
        std::exit(1);
    }
    cudaFree(d_img0); cudaFree(d_img1); cudaFree(d_ob); cudaFree(d_of);
    std::printf("  PASS!\n\n");
}

void test_audio_fp8_accuracy() {
    std::printf("[Test 2] Audio Tower (gemma4a) Varlen Conformer FP8 vs BF16 Accuracy (50f + 70f, T=31 -> T_pad=32)...\n");

    eg2::ModelConfig cfg;
    cfg.audio_mel_bins         = 32;
    cfg.audio_conv_ch0         = 16;
    cfg.audio_conv_ch1         = 16;
    cfg.audio_hidden_size      = 128;
    cfg.audio_intermediate_dim = 256;
    cfg.audio_num_heads        = 2;
    cfg.audio_head_dim         = 64;
    cfg.audio_num_layers       = 2;
    cfg.audio_out_proj_dim     = 192;
    cfg.hidden_size            = 128;

    eg2::StreamPool streams;
    eg2::CublasLtGemm gemm;
    eg2::GpuArena arena(32 * 1024 * 1024);
    DevAllocPool pool;

    std::mt19937 rng(88);
    auto rvec = [&](size_t n, float s) {
        std::normal_distribution<float> nd(0.0f, s);
        std::vector<float> v(n);
        for (auto& x : v) x = nd(rng);
        return v;
    };
    auto rpos = [&](size_t n) {
        std::uniform_real_distribution<float> ud(0.85f, 1.15f);
        std::vector<float> v(n);
        for (auto& x : v) x = ud(rng);
        return v;
    };

    const int D = cfg.audio_hidden_size, D_ff = cfg.audio_intermediate_dim;
    const int sscp_flat = ((cfg.audio_mel_bins + 1) / 2 + 1) / 2 * cfg.audio_conv_ch1; // 8 * 16 = 128

    eg2::AudioWeights w;
    w.sscp_conv0_w       = pool.upload_bf16(rvec(static_cast<size_t>(cfg.audio_conv_ch0) * 9, 0.1f));
    w.sscp_conv0_b       = pool.upload_bf16(rvec(cfg.audio_conv_ch0, 0.05f));
    w.sscp_norm0_w       = pool.upload_bf16(rpos(cfg.audio_conv_ch0));
    w.sscp_conv1_w       = pool.upload_bf16(rvec(static_cast<size_t>(cfg.audio_conv_ch1) * 9 * cfg.audio_conv_ch0, 0.05f));
    w.sscp_conv1_b       = pool.upload_bf16(rvec(cfg.audio_conv_ch1, 0.05f));
    w.sscp_norm1_w       = pool.upload_bf16(rpos(cfg.audio_conv_ch1));
    w.sscp_inp_proj_w    = pool.upload_bf16(rvec(static_cast<size_t>(D) * sscp_flat, 0.05f));
    w.sscp_inp_proj_fp8  = pool.quantize_from_bf16(w.sscp_inp_proj_w, D, sscp_flat, streams.audio());
    w.sscp_inp_proj_b    = pool.upload_bf16(rvec(D, 0.02f));
    w.audio_out_proj_w   = pool.upload_bf16(rvec(static_cast<size_t>(cfg.audio_out_proj_dim) * D, 0.05f));
    w.audio_out_proj_fp8 = pool.quantize_from_bf16(w.audio_out_proj_w, cfg.audio_out_proj_dim, D, streams.audio());
    w.audio_out_proj_b   = pool.upload_bf16(rvec(cfg.audio_out_proj_dim, 0.02f));
    w.mm_soft_emb_norm_w = pool.upload_bf16(rpos(cfg.audio_out_proj_dim));
    w.mm_input_proj_w    = pool.upload_bf16(rvec(static_cast<size_t>(cfg.hidden_size) * cfg.audio_out_proj_dim, 0.05f));

    w.layers.resize(cfg.audio_num_layers);
    for (int l = 0; l < cfg.audio_num_layers; ++l) {
        auto& lw = w.layers[l];
        lw.ff1_norm_w       = pool.upload_bf16(rpos(D));
        lw.ff1_up_w         = pool.upload_bf16(rvec(static_cast<size_t>(D_ff) * D, 0.05f));
        lw.ff1_up_fp8       = pool.quantize_from_bf16(lw.ff1_up_w, D_ff, D, streams.audio());
        lw.ff1_down_w       = pool.upload_bf16(rvec(static_cast<size_t>(D) * D_ff, 0.05f));
        lw.ff1_down_fp8     = pool.quantize_from_bf16(lw.ff1_down_w, D, D_ff, streams.audio());
        lw.ff1_post_norm_w  = pool.upload_bf16(rpos(D));
        lw.attn_pre_norm_w  = pool.upload_bf16(rpos(D));
        lw.qkv_w            = pool.upload_bf16(rvec(static_cast<size_t>(3 * D) * D, 0.05f));
        lw.qkv_fp8          = pool.quantize_from_bf16(lw.qkv_w, 3 * D, D, streams.audio());
        lw.per_dim_q_scale  = pool.upload_bf16(rpos(cfg.audio_head_dim));
        lw.per_dim_k_scale  = pool.upload_bf16(rpos(cfg.audio_head_dim));
        lw.rpe_proj_tbl     = pool.upload_bf16(rvec(static_cast<size_t>(cfg.audio_num_heads) * 13 * cfg.audio_head_dim, 0.05f));
        lw.o_w              = pool.upload_bf16(rvec(static_cast<size_t>(D) * D, 0.05f));
        lw.o_fp8            = pool.quantize_from_bf16(lw.o_w, D, D, streams.audio());
        lw.o_b              = pool.upload_bf16(rvec(D, 0.02f));
        lw.attn_post_norm_w = pool.upload_bf16(rpos(D));
        lw.conv_pre_norm_w  = pool.upload_bf16(rpos(D));
        lw.conv_pw1_w       = pool.upload_bf16(rvec(static_cast<size_t>(2 * D) * D, 0.05f));
        lw.conv_pw1_fp8     = pool.quantize_from_bf16(lw.conv_pw1_w, 2 * D, D, streams.audio());
        lw.conv_dw_w        = pool.upload_bf16(rvec(static_cast<size_t>(D) * 5, 0.1f));
        lw.conv_dw_b        = pool.upload_bf16(rvec(D, 0.02f));
        lw.conv_norm_w      = pool.upload_bf16(rpos(D));
        lw.conv_pw2_w       = pool.upload_bf16(rvec(static_cast<size_t>(D) * D, 0.05f));
        lw.conv_pw2_fp8     = pool.quantize_from_bf16(lw.conv_pw2_w, D, D, streams.audio());
        lw.ff2_norm_w       = pool.upload_bf16(rpos(D));
        lw.ff2_up_w         = pool.upload_bf16(rvec(static_cast<size_t>(D_ff) * D, 0.05f));
        lw.ff2_up_fp8       = pool.quantize_from_bf16(lw.ff2_up_w, D_ff, D, streams.audio());
        lw.ff2_down_w       = pool.upload_bf16(rvec(static_cast<size_t>(D) * D_ff, 0.05f));
        lw.ff2_down_fp8     = pool.quantize_from_bf16(lw.ff2_down_w, D, D_ff, streams.audio());
        lw.ff2_post_norm_w  = pool.upload_bf16(rpos(D));
        lw.layer_out_norm_w = pool.upload_bf16(rpos(D));
    }

    auto mel0 = rvec(50 * cfg.audio_mel_bins, 1.0f);
    auto mel1 = rvec(70 * cfg.audio_mel_bins, 1.0f);
    float *d_mel0 = nullptr, *d_mel1 = nullptr;
    EG2_CUDA_CHECK(cudaMalloc(&d_mel0, mel0.size() * sizeof(float)));
    EG2_CUDA_CHECK(cudaMalloc(&d_mel1, mel1.size() * sizeof(float)));
    EG2_CUDA_CHECK(cudaMemcpy(d_mel0, mel0.data(), mel0.size() * sizeof(float), cudaMemcpyHostToDevice));
    EG2_CUDA_CHECK(cudaMemcpy(d_mel1, mel1.data(), mel1.size() * sizeof(float), cudaMemcpyHostToDevice));
    EG2_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<eg2::AudioItemDesc> items = {
        {d_mel0, 50, cfg.audio_mel_bins, 0, 13},
        {d_mel1, 70, cfg.audio_mel_bins, 13, 18},
    };
    const int tot_out = 31;
    eg2::bf16 *d_ob = nullptr, *d_of = nullptr;
    EG2_CUDA_CHECK(cudaMalloc(&d_ob, static_cast<size_t>(tot_out) * cfg.hidden_size * sizeof(eg2::bf16)));
    EG2_CUDA_CHECK(cudaMalloc(&d_of, static_cast<size_t>(tot_out) * cfg.hidden_size * sizeof(eg2::bf16)));

    eg2::AudioTower at(cfg, w, gemm);
    at.forward(items, d_ob, arena, streams.audio());
    at.forward_fp8(items, d_of, arena, streams.audio());
    EG2_CUDA_CHECK(cudaStreamSynchronize(streams.audio()));

    std::vector<eg2::bf16> h_ob(static_cast<size_t>(tot_out) * cfg.hidden_size), h_of(h_ob.size());
    EG2_CUDA_CHECK(cudaMemcpy(h_ob.data(), d_ob, h_ob.size() * sizeof(eg2::bf16), cudaMemcpyDeviceToHost));
    EG2_CUDA_CHECK(cudaMemcpy(h_of.data(), d_of, h_of.size() * sizeof(eg2::bf16), cudaMemcpyDeviceToHost));

    double cos_sim = cosine_bf16(h_ob, h_of);
    std::printf("  2L Varlen Conformer (98 FP8 GEMMs + RPE + DWConv) vs BF16: cosine = %.6f\n", cos_sim);
    if (!(cos_sim > 0.992)) {
        std::fprintf(stderr, "Audio FP8 accuracy FAILED (cos=%.6f)\n", cos_sim);
        std::exit(1);
    }
    cudaFree(d_mel0); cudaFree(d_mel1); cudaFree(d_ob); cudaFree(d_of);
    std::printf("  PASS!\n\n");
}

void benchmark_full_740m_bf16_vs_fp8() {
    std::printf("[Test 3] Full-Scale 740M Multimodal Engine: BF16 vs Full-Stack Blackwell FP8 (RTX 5060 sm_120)...\n");

    eg2::ModelConfig cfg;
    DevAllocPool pool_bf16, pool_fp8;
    eg2::EngineWeights w_bf16, w_fp8;

    size_t free0 = 0, total0 = 0;
    EG2_CUDA_CHECK(cudaMemGetInfo(&free0, &total0));

    // Shared small/BF16 weights (tok_embd, norms, convs, exit projections)
    w_bf16.tok_embd = pool_bf16.alloc_const_bf16(static_cast<size_t>(cfg.vocab_size) * cfg.hidden_size, 0.01f);
    w_fp8.tok_embd  = w_bf16.tok_embd;

    // 1. Vision 170M (12L, D=768, D_ff=3072)
    {
        const int D = cfg.vision_hidden_size, D_ff = cfg.vision_intermediate_dim;
        const int pdim = cfg.vision_patch_size * cfg.vision_patch_size * 3;
        const int qkv = (cfg.vision_num_heads + 2 * cfg.vision_num_kv_heads) * cfg.vision_head_dim;

        w_bf16.vision.patch_proj_w    = pool_bf16.alloc_const_bf16(static_cast<size_t>(D) * pdim, 0.01f);
        w_bf16.vision.pos_tbl_x       = pool_bf16.alloc_const_bf16(static_cast<size_t>(cfg.vision_pos_table_size) * D, 0.01f);
        w_bf16.vision.pos_tbl_y       = pool_bf16.alloc_const_bf16(static_cast<size_t>(cfg.vision_pos_table_size) * D, 0.01f);
        w_bf16.vision.mm_input_proj_w = pool_bf16.alloc_const_bf16(static_cast<size_t>(cfg.hidden_size) * D, 0.01f);
        w_bf16.vision.layers.resize(cfg.vision_num_layers);

        w_fp8.vision = w_bf16.vision;
        w_fp8.vision.patch_proj_fp8 = pool_fp8.alloc_const_fp8(D, pdim, 0.01f);

        for (int l = 0; l < cfg.vision_num_layers; ++l) {
            auto& lb = w_bf16.vision.layers[l];
            lb.ln_1_w           = pool_bf16.alloc_const_bf16(D, 1.0f);
            lb.qkv_w            = pool_bf16.alloc_const_bf16(static_cast<size_t>(qkv) * D, 0.01f);
            lb.q_norm           = pool_bf16.alloc_const_bf16(cfg.vision_head_dim, 1.0f);
            lb.k_norm           = pool_bf16.alloc_const_bf16(cfg.vision_head_dim, 1.0f);
            lb.o_w              = pool_bf16.alloc_const_bf16(static_cast<size_t>(D) * D, 0.01f);
            lb.attn_post_norm_w = pool_bf16.alloc_const_bf16(D, 1.0f);
            lb.ln_2_w           = pool_bf16.alloc_const_bf16(D, 1.0f);
            lb.gate_up_w        = pool_bf16.alloc_const_bf16(static_cast<size_t>(2 * D_ff) * D, 0.01f);
            lb.down_w           = pool_bf16.alloc_const_bf16(static_cast<size_t>(D) * D_ff, 0.01f);
            lb.ff_post_norm_w   = pool_bf16.alloc_const_bf16(D, 1.0f);

            auto& lf = w_fp8.vision.layers[l];
            lf = lb;
            lf.qkv_fp8     = pool_fp8.alloc_const_fp8(qkv, D, 0.01f);
            lf.o_fp8       = pool_fp8.alloc_const_fp8(D, D, 0.01f);
            lf.gate_up_fp8 = pool_fp8.alloc_const_fp8(2 * D_ff, D, 0.01f);
            lf.down_fp8    = pool_fp8.alloc_const_fp8(D, D_ff, 0.01f);
        }
    }

    // 2. Audio 300M (12L Conformer, D=1024, D_ff=4096)
    {
        const int D = cfg.audio_hidden_size, D_ff = cfg.audio_intermediate_dim;
        const int C0 = cfg.audio_conv_ch0, C1 = cfg.audio_conv_ch1;

        w_bf16.audio.sscp_conv0_w       = pool_bf16.alloc_const_bf16(static_cast<size_t>(C0) * 9, 0.01f);
        w_bf16.audio.sscp_norm0_w       = pool_bf16.alloc_const_bf16(C0, 1.0f);
        w_bf16.audio.sscp_conv1_w       = pool_bf16.alloc_const_bf16(static_cast<size_t>(C1) * 9 * C0, 0.01f);
        w_bf16.audio.sscp_norm1_w       = pool_bf16.alloc_const_bf16(C1, 1.0f);
        w_bf16.audio.sscp_inp_proj_w    = pool_bf16.alloc_const_bf16(static_cast<size_t>(D) * D, 0.01f);
        w_bf16.audio.audio_out_proj_w   = pool_bf16.alloc_const_bf16(static_cast<size_t>(cfg.audio_out_proj_dim) * D, 0.01f);
        w_bf16.audio.mm_soft_emb_norm_w = pool_bf16.alloc_const_bf16(cfg.audio_out_proj_dim, 1.0f);
        w_bf16.audio.mm_input_proj_w    = pool_bf16.alloc_const_bf16(static_cast<size_t>(cfg.hidden_size) * cfg.audio_out_proj_dim, 0.01f);
        w_bf16.audio.layers.resize(cfg.audio_num_layers);

        w_fp8.audio = w_bf16.audio;
        w_fp8.audio.sscp_inp_proj_fp8  = pool_fp8.alloc_const_fp8(D, D, 0.01f);
        w_fp8.audio.audio_out_proj_fp8 = pool_fp8.alloc_const_fp8(cfg.audio_out_proj_dim, D, 0.01f);

        for (int l = 0; l < cfg.audio_num_layers; ++l) {
            auto& lb = w_bf16.audio.layers[l];
            lb.ff1_norm_w       = pool_bf16.alloc_const_bf16(D, 1.0f);
            lb.ff1_up_w         = pool_bf16.alloc_const_bf16(static_cast<size_t>(D_ff) * D, 0.01f);
            lb.ff1_down_w       = pool_bf16.alloc_const_bf16(static_cast<size_t>(D) * D_ff, 0.01f);
            lb.ff1_post_norm_w  = pool_bf16.alloc_const_bf16(D, 1.0f);
            lb.attn_pre_norm_w  = pool_bf16.alloc_const_bf16(D, 1.0f);
            lb.qkv_w            = pool_bf16.alloc_const_bf16(static_cast<size_t>(3 * D) * D, 0.01f);
            lb.rpe_proj_tbl     = pool_bf16.alloc_const_bf16(static_cast<size_t>(cfg.audio_num_heads) * 13 * cfg.audio_head_dim, 0.01f);
            lb.o_w              = pool_bf16.alloc_const_bf16(static_cast<size_t>(D) * D, 0.01f);
            lb.attn_post_norm_w = pool_bf16.alloc_const_bf16(D, 1.0f);
            lb.conv_pre_norm_w  = pool_bf16.alloc_const_bf16(D, 1.0f);
            lb.conv_pw1_w       = pool_bf16.alloc_const_bf16(static_cast<size_t>(2 * D) * D, 0.01f);
            lb.conv_dw_w        = pool_bf16.alloc_const_bf16(static_cast<size_t>(D) * 5, 0.05f);
            lb.conv_norm_w      = pool_bf16.alloc_const_bf16(D, 1.0f);
            lb.conv_pw2_w       = pool_bf16.alloc_const_bf16(static_cast<size_t>(D) * D, 0.01f);
            lb.ff2_norm_w       = pool_bf16.alloc_const_bf16(D, 1.0f);
            lb.ff2_up_w         = pool_bf16.alloc_const_bf16(static_cast<size_t>(D_ff) * D, 0.01f);
            lb.ff2_down_w       = pool_bf16.alloc_const_bf16(static_cast<size_t>(D) * D_ff, 0.01f);
            lb.ff2_post_norm_w  = pool_bf16.alloc_const_bf16(D, 1.0f);
            lb.layer_out_norm_w = pool_bf16.alloc_const_bf16(D, 1.0f);

            auto& lf = w_fp8.audio.layers[l];
            lf = lb;
            lf.ff1_up_fp8   = pool_fp8.alloc_const_fp8(D_ff, D, 0.01f);
            lf.ff1_down_fp8 = pool_fp8.alloc_const_fp8(D, D_ff, 0.01f);
            lf.qkv_fp8      = pool_fp8.alloc_const_fp8(3 * D, D, 0.01f);
            lf.o_fp8        = pool_fp8.alloc_const_fp8(D, D, 0.01f);
            lf.conv_pw1_fp8 = pool_fp8.alloc_const_fp8(2 * D, D, 0.01f);
            lf.conv_pw2_fp8 = pool_fp8.alloc_const_fp8(D, D, 0.01f);
            lf.ff2_up_fp8   = pool_fp8.alloc_const_fp8(D_ff, D, 0.01f);
            lf.ff2_down_fp8 = pool_fp8.alloc_const_fp8(D, D_ff, 0.01f);
        }
    }

    // 3. Backbone 270M (24L)
    {
        const int D = cfg.hidden_size, D_ff = cfg.intermediate_dim, D_ple = cfg.ple_dim;
        w_bf16.backbone.per_layer_model_proj_w = pool_bf16.alloc_const_bf16(static_cast<size_t>(cfg.num_layers * D_ple) * D, 0.01f);
        w_bf16.backbone.per_layer_proj_norm_w  = pool_bf16.alloc_const_bf16(D_ple, 1.0f);
        w_bf16.backbone.output_norm_w          = pool_bf16.alloc_const_bf16(D, 1.0f);
        w_bf16.backbone.output_proj_w          = pool_bf16.alloc_const_bf16(static_cast<size_t>(cfg.output_dim) * D, 0.01f);
        w_bf16.backbone.layers.resize(cfg.num_layers);

        w_fp8.backbone = w_bf16.backbone;
        w_fp8.backbone.per_layer_model_proj_fp8   = pool_fp8.alloc_const_fp8(cfg.num_layers * D_ple, D, 0.01f);
        w_fp8.backbone.per_layer_model_proj_mxfp8 = pool_fp8.alloc_const_mxfp8(cfg.num_layers * D_ple, D, 0.01f);

        for (int l = 0; l < cfg.num_layers; ++l) {
            const bool is_swa = cfg.is_swa_layer(l);
            const int Hq  = is_swa ? cfg.swa_num_heads    : cfg.global_num_heads;
            const int Hkv = is_swa ? cfg.swa_num_kv_heads : cfg.global_num_kv_heads;
            const int dh  = is_swa ? cfg.swa_head_dim     : cfg.global_head_dim;
            const int qkv = (Hq + 2 * Hkv) * dh;

            auto& lb = w_bf16.backbone.layers[l];
            lb.attn_norm_w      = pool_bf16.alloc_const_bf16(D, 1.0f);
            lb.qkv_w            = pool_bf16.alloc_const_bf16(static_cast<size_t>(qkv) * D, 0.01f);
            lb.q_norm_w         = pool_bf16.alloc_const_bf16(dh, 1.0f);
            lb.k_norm_w         = pool_bf16.alloc_const_bf16(dh, 1.0f);
            lb.o_w              = pool_bf16.alloc_const_bf16(static_cast<size_t>(D) * Hq * dh, 0.01f);
            lb.attn_post_norm_w = pool_bf16.alloc_const_bf16(D, 1.0f);
            lb.ffn_norm_w       = pool_bf16.alloc_const_bf16(D, 1.0f);
            lb.gate_up_w        = pool_bf16.alloc_const_bf16(static_cast<size_t>(2 * D_ff) * D, 0.01f);
            lb.down_w           = pool_bf16.alloc_const_bf16(static_cast<size_t>(D) * D_ff, 0.01f);
            lb.ffn_post_norm_w  = pool_bf16.alloc_const_bf16(D, 1.0f);
            lb.ple_gate_w       = pool_bf16.alloc_const_bf16(static_cast<size_t>(D_ple) * D, 0.01f);
            lb.ple_proj_w       = pool_bf16.alloc_const_bf16(static_cast<size_t>(D) * D_ple, 0.01f);
            lb.ple_post_norm_w  = pool_bf16.alloc_const_bf16(D, 1.0f);
            lb.out_scale        = 1.0f;

            auto& lf = w_fp8.backbone.layers[l];
            lf = lb;
            lf.qkv_fp8        = pool_fp8.alloc_const_fp8(qkv, D, 0.01f);
            lf.o_fp8          = pool_fp8.alloc_const_fp8(D, Hq * dh, 0.01f);
            lf.gate_up_fp8    = pool_fp8.alloc_const_fp8(2 * D_ff, D, 0.01f);
            lf.down_fp8       = pool_fp8.alloc_const_fp8(D, D_ff, 0.01f);
            lf.ple_gate_fp8   = pool_fp8.alloc_const_fp8(D_ple, D, 0.01f);
            lf.ple_proj_fp8   = pool_fp8.alloc_const_fp8(D, D_ple, 0.01f);
            lf.qkv_mxfp8      = pool_fp8.alloc_const_mxfp8(qkv, D, 0.01f);
            lf.o_mxfp8        = pool_fp8.alloc_const_mxfp8(D, Hq * dh, 0.01f);
            lf.gate_up_mxfp8  = pool_fp8.alloc_const_mxfp8(2 * D_ff, D, 0.01f);
            lf.down_mxfp8     = pool_fp8.alloc_const_mxfp8(D, D_ff, 0.01f);
            lf.ple_gate_mxfp8 = pool_fp8.alloc_const_mxfp8(D_ple, D, 0.01f);
            lf.ple_proj_mxfp8 = pool_fp8.alloc_const_mxfp8(D, D_ple, 0.01f);
        }
    }
    EG2_CUDA_CHECK(cudaDeviceSynchronize());

    // Standalone Tower Benchmarks (Vision 480p B=1/B=8, Audio 10s B=1/B=4)
    {
        eg2::StreamPool streams;
        eg2::CublasLtGemm gemm;
        eg2::GpuArena arena(384 * 1024 * 1024);
        cudaEvent_t t0, t1;
        EG2_CUDA_CHECK(cudaEventCreate(&t0));
        EG2_CUDA_CHECK(cudaEventCreate(&t1));

        // Vision 480x480
        uint8_t* d_rgb = nullptr;
        eg2::bf16* d_out = nullptr;
        EG2_CUDA_CHECK(cudaMalloc(&d_rgb, 480 * 480 * 3));
        EG2_CUDA_CHECK(cudaMalloc(&d_out, 8 * 100 * cfg.hidden_size * sizeof(eg2::bf16)));
        EG2_CUDA_CHECK(cudaMemset(d_rgb, 128, 480 * 480 * 3));

        eg2::VisionTower vt_bf(cfg, w_bf16.vision, gemm);
        eg2::VisionTower vt_fp(cfg, w_fp8.vision, gemm);

        for (int B : {1, 8}) {
            std::vector<eg2::VisionItemDesc> items;
            for (int b = 0; b < B; ++b) items.push_back({d_rgb, 480, 480, b * 100, 100});
            const int iters = (B == 1) ? 30 : 10;

            for (int w = 0; w < 3; ++w) vt_bf.forward(items, d_out, arena, streams.vision());
            EG2_CUDA_CHECK(cudaEventRecord(t0, streams.vision()));
            for (int i = 0; i < iters; ++i) vt_bf.forward(items, d_out, arena, streams.vision());
            EG2_CUDA_CHECK(cudaEventRecord(t1, streams.vision()));
            EG2_CUDA_CHECK(cudaEventSynchronize(t1));
            float bf_ms = 0; EG2_CUDA_CHECK(cudaEventElapsedTime(&bf_ms, t0, t1)); bf_ms /= iters;

            for (int w = 0; w < 3; ++w) vt_fp.forward_fp8(items, d_out, arena, streams.vision());
            EG2_CUDA_CHECK(cudaEventRecord(t0, streams.vision()));
            for (int i = 0; i < iters; ++i) vt_fp.forward_fp8(items, d_out, arena, streams.vision());
            EG2_CUDA_CHECK(cudaEventRecord(t1, streams.vision()));
            EG2_CUDA_CHECK(cudaEventSynchronize(t1));
            float fp_ms = 0; EG2_CUDA_CHECK(cudaEventElapsedTime(&fp_ms, t0, t1)); fp_ms /= iters;

            std::printf("  Vision 12L 480p B=%d | BF16: %6.2f ms | FP8 Full: %6.2f ms (%.2fx) | %6.1f img/s\n",
                        B, bf_ms, fp_ms, bf_ms / fp_ms, (B * 1000.0) / fp_ms);
        }
        cudaFree(d_rgb); cudaFree(d_out);

        // Audio 10s (1000 mel frames x 128 bins -> 250 tokens)
        float* d_mel = nullptr;
        EG2_CUDA_CHECK(cudaMalloc(&d_mel, 1000 * 128 * sizeof(float)));
        EG2_CUDA_CHECK(cudaMalloc(&d_out, 4 * 250 * cfg.hidden_size * sizeof(eg2::bf16)));
        EG2_CUDA_CHECK(cudaMemset(d_mel, 0, 1000 * 128 * sizeof(float)));

        eg2::AudioTower at_bf(cfg, w_bf16.audio, gemm);
        eg2::AudioTower at_fp(cfg, w_fp8.audio, gemm);

        for (int B : {1, 4}) {
            std::vector<eg2::AudioItemDesc> items;
            for (int b = 0; b < B; ++b) items.push_back({d_mel, 1000, 128, b * 250, 250});
            const int iters = (B == 1) ? 30 : 10;

            for (int w = 0; w < 3; ++w) at_bf.forward(items, d_out, arena, streams.audio());
            EG2_CUDA_CHECK(cudaEventRecord(t0, streams.audio()));
            for (int i = 0; i < iters; ++i) at_bf.forward(items, d_out, arena, streams.audio());
            EG2_CUDA_CHECK(cudaEventRecord(t1, streams.audio()));
            EG2_CUDA_CHECK(cudaEventSynchronize(t1));
            float bf_ms = 0; EG2_CUDA_CHECK(cudaEventElapsedTime(&bf_ms, t0, t1)); bf_ms /= iters;

            for (int w = 0; w < 3; ++w) at_fp.forward_fp8(items, d_out, arena, streams.audio());
            EG2_CUDA_CHECK(cudaEventRecord(t0, streams.audio()));
            for (int i = 0; i < iters; ++i) at_fp.forward_fp8(items, d_out, arena, streams.audio());
            EG2_CUDA_CHECK(cudaEventRecord(t1, streams.audio()));
            EG2_CUDA_CHECK(cudaEventSynchronize(t1));
            float fp_ms = 0; EG2_CUDA_CHECK(cudaEventElapsedTime(&fp_ms, t0, t1)); fp_ms /= iters;

            std::printf("  Audio  12L 10s  B=%d | BF16: %6.2f ms | FP8 Full: %6.2f ms (%.2fx) | %6.0fx RT\n",
                        B, bf_ms, fp_ms, bf_ms / fp_ms, (B * 10000.0) / fp_ms);
        }
        cudaFree(d_mel); cudaFree(d_out);
        cudaEventDestroy(t0); cudaEventDestroy(t1);
    }

    // End-to-End 740M Multimodal EG2Engine Benchmark (BF16 vs Full-Stack FP8)
    std::vector<uint8_t> h_rgb(480 * 480 * 3, 128);
    std::vector<float>   h_mel(1000 * 128, 0.1f);
    std::vector<int32_t> h_txt32(32, 42);
    std::vector<int32_t> h_txt2a = {10, 20};
    std::vector<int32_t> h_txt2b = {30, 40};
    std::vector<int32_t> h_txt128(128, 7);

    std::vector<eg2::MultimodalRequest> mm_batch(3);
    mm_batch[0].chunks.push_back(eg2::InputChunk::make_text(h_txt32.data(), 32));
    mm_batch[1].chunks.push_back(eg2::InputChunk::make_text(h_txt2a.data(), 2));
    mm_batch[1].chunks.push_back(eg2::InputChunk::make_image(h_rgb.data(), 480, 480));
    mm_batch[2].chunks.push_back(eg2::InputChunk::make_text(h_txt2b.data(), 2));
    mm_batch[2].chunks.push_back(eg2::InputChunk::make_audio(h_mel.data(), 1000, 128));

    std::vector<std::vector<eg2::MultimodalRequest>> pipe_batches(8);
    for (int bi = 0; bi < 8; ++bi) {
        pipe_batches[bi].resize(32);
        for (int r = 0; r < 32; ++r) {
            pipe_batches[bi][r].chunks.push_back(eg2::InputChunk::make_text(h_txt128.data(), 128));
        }
    }

    std::vector<eg2::MultimodalRequest> q32(1);
    q32[0].chunks.push_back(eg2::InputChunk::make_text(h_txt32.data(), 32));
    std::vector<int32_t> h_txt512(512, 11);
    std::vector<eg2::MultimodalRequest> q512(1);
    q512[0].chunks.push_back(eg2::InputChunk::make_text(h_txt512.data(), 512));

    auto bench_engine = [&](const char* label, const eg2::EngineWeights& w, bool enable_fp8) {
        eg2::EngineOptions opts;
        opts.arena_bytes = 384 * 1024 * 1024;
        opts.enable_fp8  = enable_fp8;
        eg2::EG2Engine eng(cfg, w, opts);

        // 1. Single Text Query B=1, L=32 (Full E2E: CPU Planner + H2D + Embed + 24L Graph + D2H)
        for (int i = 0; i < 5; ++i) eng.encode(q32, 768);
        auto q0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 60; ++i) eng.encode(q32, 768);
        auto q1 = std::chrono::steady_clock::now();
        double q32_ms = std::chrono::duration<double, std::milli>(q1 - q0).count() / 60.0;

        // 2. Single Text Query B=1, L=512 (Full E2E Graph)
        for (int i = 0; i < 5; ++i) eng.encode(q512, 768);
        auto l0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 30; ++i) eng.encode(q512, 768);
        auto l1 = std::chrono::steady_clock::now();
        double q512_ms = std::chrono::duration<double, std::milli>(l1 - l0).count() / 30.0;

        // 3. 3-Modality Batch (32t Text + 480p Img + 10s Audio + 24L)
        for (int i = 0; i < 3; ++i) eng.encode(mm_batch, 768);
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 15; ++i) eng.encode(mm_batch, 768);
        auto t1 = std::chrono::steady_clock::now();
        double mm_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / 15.0;

        // 4. 8-Batch Pipelined 32,768 tokens (Full E2E H2D + Embed + 24L + D2H)
        eng.encode_pipelined(pipe_batches, 768);
        auto p0 = std::chrono::steady_clock::now();
        eng.encode_pipelined(pipe_batches, 768);
        auto p1 = std::chrono::steady_clock::now();
        double pipe_ms = std::chrono::duration<double, std::milli>(p1 - p0).count();
        double pipe_ts = (32768.0 * 1000.0) / pipe_ms;

        std::printf("  E2E 740M [%s]\n"
                    "    B=1 L=32  (E2E Graph) : %6.2f ms (%5.0f QPS)\n"
                    "    B=1 L=512 (E2E Graph) : %6.2f ms (%6.0f tok/s)\n"
                    "    3-Modality Batch      : %6.2f ms\n"
                    "    32K-tok Pipelined E2E : %6.1f ms (%9.0f tok/s)\n",
                    label, q32_ms, 1000.0 / q32_ms, q512_ms, 512000.0 / q512_ms, mm_ms, pipe_ms, pipe_ts);
    };

    std::printf("\n");
    bench_engine("BF16             ", w_bf16, false);
    bench_engine("FP8+MXFP8 Fused  ", w_fp8,  true);
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::setvbuf(stderr, nullptr, _IONBF, 0);
    try {
        cudaDeviceProp prop{};
        EG2_CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
        std::printf("=== eg2-cuda Full-Stack Blackwell FP8 (Vision + Audio + Backbone) Suite ===\n");
        std::printf("GPU: %s (sm_%d%d, %d SMs)\n\n",
                    prop.name, prop.major, prop.minor, prop.multiProcessorCount);

        test_vision_fp8_accuracy();
        test_audio_fp8_accuracy();
        benchmark_full_740m_bf16_vs_fp8();

        std::printf("\nAll Full-Stack Blackwell FP8 checks PASSED!\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Exception: %s\n", e.what());
        return 1;
    }
}
