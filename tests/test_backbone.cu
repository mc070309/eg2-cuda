#include "eg2/backbone/backbone.hpp"
#include "eg2/common.hpp"
#include "eg2/ops/attention.hpp"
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

float gelu_tanh_cpu(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff       = 0.044715f;
    return 0.5f * x * (1.0f + std::tanh(kSqrt2OverPi * (x + kCoeff * x * x * x)));
}

void matmul_nt_cpu(const std::vector<float>& A, const std::vector<float>& B,
                   std::vector<float>& C, int M, int N, int K) {
    C.assign(static_cast<size_t>(M) * N, 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                acc += static_cast<double>(A[static_cast<size_t>(m) * K + k]) *
                       static_cast<double>(B[static_cast<size_t>(n) * K + k]);
            }
            C[static_cast<size_t>(m) * N + n] = static_cast<float>(acc);
        }
    }
}

void rmsnorm_cpu(const std::vector<float>& x, const std::vector<float>* w,
                 std::vector<float>& y, int rows, int dim, float eps) {
    y.resize(static_cast<size_t>(rows) * dim);
    for (int r = 0; r < rows; ++r) {
        double sq = 0.0;
        for (int d = 0; d < dim; ++d) {
            double v = x[static_cast<size_t>(r) * dim + d];
            sq += v * v;
        }
        float inv = 1.0f / std::sqrt(static_cast<float>(sq / dim) + eps);
        for (int d = 0; d < dim; ++d) {
            float v = x[static_cast<size_t>(r) * dim + d] * inv;
            if (w != nullptr) v *= (*w)[d];
            y[static_cast<size_t>(r) * dim + d] = v;
        }
    }
}

void rope_1d_neox_cpu(std::vector<float>& vec, int tokens, int heads, int head_dim,
                      const std::vector<int>& pos_ids, float theta) {
    const int half = head_dim / 2;
    for (int t = 0; t < tokens; ++t) {
        for (int h = 0; h < heads; ++h) {
            float* ptr = &vec[(static_cast<size_t>(t) * heads + h) * head_dim];
            for (int i = 0; i < half; ++i) {
                float inv_freq = std::pow(theta, -2.0f * i / static_cast<float>(head_dim));
                float a = pos_ids[t] * inv_freq;
                float c = std::cos(a), s = std::sin(a);
                float x0 = ptr[i], x1 = ptr[i + half];
                ptr[i]        = x0 * c - x1 * s;
                ptr[i + half] = x0 * s + x1 * c;
            }
        }
    }
}

struct HostBackboneLayer {
    std::vector<float> attn_norm, qkv, q_norm, k_norm, o, attn_post;
    std::vector<float> ffn_norm, gate_up, down, ffn_post;
    std::vector<float> ple_gate, ple_proj, ple_post;
    float              out_scale = 1.0f;
};

struct HostBackboneWeights {
    std::vector<float> ple_model_proj, ple_proj_norm;
    std::vector<HostBackboneLayer> layers;
    std::vector<float> output_norm, output_proj;
};

struct GpuBackboneWeightStore {
    std::vector<eg2::bf16*> allocs;
    eg2::BackboneWeights    view;

    ~GpuBackboneWeightStore() {
        for (auto* p : allocs) cudaFree(p);
    }

    eg2::bf16* upload(std::vector<float>& src) {
        std::vector<eg2::bf16> h(src.size());
        for (size_t i = 0; i < src.size(); ++i) {
            h[i]   = __float2bfloat16_rn(src[i]);
            src[i] = __bfloat162float(h[i]);
        }
        eg2::bf16* d = nullptr;
        EG2_CUDA_CHECK(cudaMalloc(&d, h.size() * sizeof(eg2::bf16)));
        EG2_CUDA_CHECK(cudaMemcpy(d, h.data(), h.size() * sizeof(eg2::bf16), cudaMemcpyHostToDevice));
        allocs.push_back(d);
        return d;
    }
};

std::vector<float> run_backbone_cpu_ref(
    const eg2::ModelConfig& cfg,
    const HostBackboneWeights& hw,
    const std::vector<float>& inp_hidden,
    const std::vector<int>& cu_seqlens,
    const std::vector<int>& pos_ids,
    int mrl_dim) {

    const int B     = static_cast<int>(cu_seqlens.size()) - 1;
    const int T     = cu_seqlens.back();
    const int D     = cfg.hidden_size;
    const int D_ff  = cfg.intermediate_dim;
    const int D_ple = cfg.ple_dim;
    const int L     = static_cast<int>(hw.layers.size());
    const float eps = cfg.rms_norm_eps;

    // 1. Global PLE precompute -> [L, T, D_ple]
    std::vector<float> ple_raw;
    matmul_nt_cpu(inp_hidden, hw.ple_model_proj, ple_raw, T, L * D_ple, D);
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(D));
    for (float& v : ple_raw) v *= inv_sqrt_d;
    rmsnorm_cpu(ple_raw, &hw.ple_proj_norm, ple_raw, T * L, D_ple, eps);

    std::vector<float> inp_per_layer(static_cast<size_t>(L) * T * D_ple);
    for (int t = 0; t < T; ++t) {
        for (int l = 0; l < L; ++l) {
            for (int d = 0; d < D_ple; ++d) {
                inp_per_layer[(static_cast<size_t>(l) * T + t) * D_ple + d] =
                    ple_raw[(static_cast<size_t>(t) * L + l) * D_ple + d];
            }
        }
    }

    // 2. Transformer layers
    std::vector<float> x = inp_hidden;
    for (int l = 0; l < L; ++l) {
        const auto& lw     = hw.layers[l];
        const bool  is_swa = cfg.is_swa_layer(l);
        const int   H_q    = is_swa ? cfg.swa_num_heads    : cfg.global_num_heads;
        const int   H_kv   = is_swa ? cfg.swa_num_kv_heads : cfg.global_num_kv_heads;
        const int   d_h    = is_swa ? cfg.swa_head_dim     : cfg.global_head_dim;
        const float theta  = is_swa ? cfg.rope_theta_swa   : cfg.rope_theta_global;
        const int   win_h  = is_swa ? (cfg.swa_window / 2) : -1;

        // 2a. Attention
        std::vector<float> h, qkv;
        rmsnorm_cpu(x, &lw.attn_norm, h, T, D, eps);
        const int qkv_dim = (H_q + 2 * H_kv) * d_h;
        matmul_nt_cpu(h, lw.qkv, qkv, T, qkv_dim, D);

        std::vector<float> Q(static_cast<size_t>(T) * H_q * d_h);
        std::vector<float> K(static_cast<size_t>(T) * H_kv * d_h);
        std::vector<float> V(static_cast<size_t>(T) * H_kv * d_h);
        for (int t = 0; t < T; ++t) {
            const float* src = &qkv[static_cast<size_t>(t) * qkv_dim];
            std::copy(src, src + H_q * d_h, &Q[static_cast<size_t>(t) * H_q * d_h]);
            std::copy(src + H_q * d_h, src + (H_q + H_kv) * d_h, &K[static_cast<size_t>(t) * H_kv * d_h]);
            std::copy(src + (H_q + H_kv) * d_h, src + qkv_dim, &V[static_cast<size_t>(t) * H_kv * d_h]);
        }

        rmsnorm_cpu(Q, &lw.q_norm, Q, T * H_q, d_h, eps);
        rmsnorm_cpu(K, &lw.k_norm, K, T * H_kv, d_h, eps);
        rmsnorm_cpu(V, nullptr,    V, T * H_kv, d_h, eps);
        rope_1d_neox_cpu(Q, T, H_q, d_h, pos_ids, theta);
        rope_1d_neox_cpu(K, T, H_kv, d_h, pos_ids, theta);

        std::vector<float> attn_out(static_cast<size_t>(T) * H_q * d_h, 0.0f);
        const int gqa = H_q / H_kv;
        for (int b = 0; b < B; ++b) {
            const int s0 = cu_seqlens[b], s1 = cu_seqlens[b + 1], slen = s1 - s0;
            for (int hq = 0; hq < H_q; ++hq) {
                const int hkv = hq / gqa;
                for (int qi = 0; qi < slen; ++qi) {
                    std::vector<float> sc(slen, -1e30f);
                    float smax = -1e30f;
                    for (int kj = 0; kj < slen; ++kj) {
                        if (win_h >= 0 && std::abs(qi - kj) > win_h) continue;
                        double dot = 0.0;
                        for (int d = 0; d < d_h; ++d) {
                            dot += Q[(static_cast<size_t>(s0 + qi) * H_q + hq) * d_h + d] *
                                   K[(static_cast<size_t>(s0 + kj) * H_kv + hkv) * d_h + d];
                        }
                        sc[kj] = static_cast<float>(dot);
                        smax = std::max(smax, sc[kj]);
                    }
                    double sum = 0.0;
                    for (int kj = 0; kj < slen; ++kj) {
                        if (sc[kj] <= -1e29f) { sc[kj] = 0.0f; continue; }
                        sc[kj] = std::exp(sc[kj] - smax);
                        sum += sc[kj];
                    }
                    for (int d = 0; d < d_h; ++d) {
                        double acc = 0.0;
                        for (int kj = 0; kj < slen; ++kj) {
                            acc += (sc[kj] / sum) * V[(static_cast<size_t>(s0 + kj) * H_kv + hkv) * d_h + d];
                        }
                        attn_out[(static_cast<size_t>(s0 + qi) * H_q + hq) * d_h + d] = static_cast<float>(acc);
                    }
                }
            }
        }

        std::vector<float> o_out;
        matmul_nt_cpu(attn_out, lw.o, o_out, T, D, H_q * d_h);
        rmsnorm_cpu(o_out, &lw.attn_post, o_out, T, D, eps);
        for (size_t i = 0; i < x.size(); ++i) x[i] += o_out[i];

        // 2b. GeGLU FFN
        rmsnorm_cpu(x, &lw.ffn_norm, h, T, D, eps);
        std::vector<float> gu, mid(static_cast<size_t>(T) * D_ff), down;
        matmul_nt_cpu(h, lw.gate_up, gu, T, 2 * D_ff, D);
        for (int t = 0; t < T; ++t) {
            for (int c = 0; c < D_ff; ++c) {
                mid[static_cast<size_t>(t) * D_ff + c] =
                    gelu_tanh_cpu(gu[static_cast<size_t>(t) * 2 * D_ff + c]) *
                    gu[static_cast<size_t>(t) * 2 * D_ff + D_ff + c];
            }
        }
        matmul_nt_cpu(mid, lw.down, down, T, D, D_ff);
        rmsnorm_cpu(down, &lw.ffn_post, down, T, D, eps);
        for (size_t i = 0; i < x.size(); ++i) x[i] += down[i];

        // 2c + 2d. PLE bypass + layer out_scale
        std::vector<float> pgate, pproj;
        matmul_nt_cpu(x, lw.ple_gate, pgate, T, D_ple, D);
        for (int t = 0; t < T; ++t) {
            for (int d = 0; d < D_ple; ++d) {
                pgate[static_cast<size_t>(t) * D_ple + d] =
                    gelu_tanh_cpu(pgate[static_cast<size_t>(t) * D_ple + d]) *
                    inp_per_layer[(static_cast<size_t>(l) * T + t) * D_ple + d];
            }
        }
        matmul_nt_cpu(pgate, lw.ple_proj, pproj, T, D, D_ple);
        rmsnorm_cpu(pproj, &lw.ple_post, pproj, T, D, eps);
        for (size_t i = 0; i < x.size(); ++i) x[i] = (x[i] + pproj[i]) * lw.out_scale;
    }

    // 3. Output norm + Mean Pool + Output Proj + MRL L2 Norm
    std::vector<float> x_norm;
    rmsnorm_cpu(x, &hw.output_norm, x_norm, T, D, eps);

    std::vector<float> pooled(static_cast<size_t>(B) * D, 0.0f);
    for (int b = 0; b < B; ++b) {
        const int s0 = cu_seqlens[b], s1 = cu_seqlens[b + 1], slen = s1 - s0;
        for (int t = s0; t < s1; ++t) {
            for (int d = 0; d < D; ++d) {
                pooled[static_cast<size_t>(b) * D + d] += x_norm[static_cast<size_t>(t) * D + d];
            }
        }
        for (int d = 0; d < D; ++d) pooled[static_cast<size_t>(b) * D + d] /= slen;
    }

    std::vector<float> proj;
    matmul_nt_cpu(pooled, hw.output_proj, proj, B, cfg.output_dim, D);

    std::vector<float> out(static_cast<size_t>(B) * mrl_dim);
    for (int b = 0; b < B; ++b) {
        double sq = 0.0;
        for (int d = 0; d < mrl_dim; ++d) {
            double v = proj[static_cast<size_t>(b) * cfg.output_dim + d];
            sq += v * v;
        }
        float inv = 1.0f / std::max(std::sqrt(static_cast<float>(sq)), 1e-12f);
        for (int d = 0; d < mrl_dim; ++d) {
            out[static_cast<size_t>(b) * mrl_dim + d] = proj[static_cast<size_t>(b) * cfg.output_dim + d] * inv;
        }
    }
    return out;
}

void test_backbone_accuracy_5_1_varlen() {
    std::printf("[Test 1] 6-Layer 5:1 (5 SWA + 1 Global) Varlen Backbone + PLE + MRL vs FP32 CPU Reference...\n");

    eg2::ModelConfig cfg;
    cfg.hidden_size         = 256;
    cfg.intermediate_dim    = 512;
    cfg.ple_dim             = 128;
    cfg.output_dim          = 768;
    cfg.num_layers          = 6; // 5 SWA + 1 Global (layer 5)
    cfg.swa_num_heads       = 4;
    cfg.swa_num_kv_heads    = 2;
    cfg.swa_head_dim        = 64;
    cfg.global_num_heads    = 4;
    cfg.global_num_kv_heads = 1;
    cfg.global_head_dim     = 128;
    cfg.swa_window          = 16; // |i - j| <= 8
    cfg.swa_pattern         = 6;

    std::mt19937 rng(1337);
    auto rand_vec = [&](size_t n, float s) {
        std::normal_distribution<float> nd(0.0f, s);
        std::vector<float> v(n);
        for (auto& x : v) x = nd(rng);
        return v;
    };
    auto rand_pos = [&](size_t n) {
        std::uniform_real_distribution<float> ud(0.8f, 1.2f);
        std::vector<float> v(n);
        for (auto& x : v) x = ud(rng);
        return v;
    };

    const int D = cfg.hidden_size, D_ff = cfg.intermediate_dim, D_ple = cfg.ple_dim;
    HostBackboneWeights hw;
    hw.ple_model_proj = rand_vec(static_cast<size_t>(cfg.num_layers * D_ple) * D, 0.05f);
    hw.ple_proj_norm  = rand_pos(D_ple);
    hw.output_norm    = rand_pos(D);
    hw.output_proj    = rand_vec(static_cast<size_t>(cfg.output_dim) * D, 0.05f);

    GpuBackboneWeightStore store;
    store.view.per_layer_model_proj_w = store.upload(hw.ple_model_proj);
    store.view.per_layer_proj_norm_w  = store.upload(hw.ple_proj_norm);
    store.view.output_norm_w          = store.upload(hw.output_norm);
    store.view.output_proj_w          = store.upload(hw.output_proj);

    hw.layers.resize(cfg.num_layers);
    store.view.layers.resize(cfg.num_layers);
    for (int l = 0; l < cfg.num_layers; ++l) {
        const bool is_swa = cfg.is_swa_layer(l);
        const int H_q  = is_swa ? cfg.swa_num_heads    : cfg.global_num_heads;
        const int H_kv = is_swa ? cfg.swa_num_kv_heads : cfg.global_num_kv_heads;
        const int dh   = is_swa ? cfg.swa_head_dim     : cfg.global_head_dim;
        const int qkv_dim = (H_q + 2 * H_kv) * dh;

        auto& hwl = hw.layers[l];
        auto& gwl = store.view.layers[l];
        hwl.attn_norm = rand_pos(D);
        hwl.qkv       = rand_vec(static_cast<size_t>(qkv_dim) * D, 0.05f);
        hwl.q_norm    = rand_pos(dh);
        hwl.k_norm    = rand_pos(dh);
        hwl.o         = rand_vec(static_cast<size_t>(D) * H_q * dh, 0.05f);
        hwl.attn_post = rand_pos(D);
        hwl.ffn_norm  = rand_pos(D);
        hwl.gate_up   = rand_vec(static_cast<size_t>(2 * D_ff) * D, 0.05f);
        hwl.down      = rand_vec(static_cast<size_t>(D) * D_ff, 0.05f);
        hwl.ffn_post  = rand_pos(D);
        hwl.ple_gate  = rand_vec(static_cast<size_t>(D_ple) * D, 0.05f);
        hwl.ple_proj  = rand_vec(static_cast<size_t>(D) * D_ple, 0.05f);
        hwl.ple_post  = rand_pos(D);
        hwl.out_scale = 0.85f + 0.05f * l;

        gwl.attn_norm_w      = store.upload(hwl.attn_norm);
        gwl.qkv_w            = store.upload(hwl.qkv);
        gwl.q_norm_w         = store.upload(hwl.q_norm);
        gwl.k_norm_w         = store.upload(hwl.k_norm);
        gwl.o_w              = store.upload(hwl.o);
        gwl.attn_post_norm_w = store.upload(hwl.attn_post);
        gwl.ffn_norm_w       = store.upload(hwl.ffn_norm);
        gwl.gate_up_w        = store.upload(hwl.gate_up);
        gwl.down_w           = store.upload(hwl.down);
        gwl.ffn_post_norm_w  = store.upload(hwl.ffn_post);
        gwl.ple_gate_w       = store.upload(hwl.ple_gate);
        gwl.ple_proj_w       = store.upload(hwl.ple_proj);
        gwl.ple_post_norm_w  = store.upload(hwl.ple_post);
        gwl.out_scale        = hwl.out_scale;
    }

    // 3 variable-length packed requests: len = 13, 35, 19 (total 67 tokens; 35 > swa_window=16!)
    const std::vector<int> cu_seqlens = {0, 13, 48, 67};
    const int B = 3, T = 67, max_seq = 35;
    std::vector<int> pos_ids(T);
    for (int b = 0; b < B; ++b) {
        for (int t = cu_seqlens[b]; t < cu_seqlens[b + 1]; ++t) {
            pos_ids[t] = t - cu_seqlens[b];
        }
    }

    std::vector<float> h_inp_f = rand_vec(static_cast<size_t>(T) * D, 1.0f);
    std::vector<eg2::bf16> h_inp(static_cast<size_t>(T) * D);
    for (size_t i = 0; i < h_inp.size(); ++i) {
        h_inp[i]   = __float2bfloat16_rn(h_inp_f[i]);
        h_inp_f[i] = __bfloat162float(h_inp[i]);
    }

    eg2::bf16* d_inp = nullptr;
    int32_t* d_cu = nullptr;
    int32_t* d_pos = nullptr;
    float* d_emb = nullptr;
    EG2_CUDA_CHECK(cudaMalloc(&d_inp, h_inp.size() * sizeof(eg2::bf16)));
    EG2_CUDA_CHECK(cudaMalloc(&d_cu,  cu_seqlens.size() * sizeof(int32_t)));
    EG2_CUDA_CHECK(cudaMalloc(&d_pos, pos_ids.size() * sizeof(int32_t)));
    EG2_CUDA_CHECK(cudaMalloc(&d_emb, static_cast<size_t>(B) * cfg.output_dim * sizeof(float)));
    EG2_CUDA_CHECK(cudaMemcpy(d_inp, h_inp.data(), h_inp.size() * sizeof(eg2::bf16), cudaMemcpyHostToDevice));
    EG2_CUDA_CHECK(cudaMemcpy(d_cu,  cu_seqlens.data(), cu_seqlens.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    EG2_CUDA_CHECK(cudaMemcpy(d_pos, pos_ids.data(), pos_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    eg2::StreamPool   streams;
    eg2::CublasLtGemm gemm;
    eg2::GpuArena     arena(32 * 1024 * 1024);
    eg2::Backbone     backbone(cfg, store.view, gemm);

    eg2::PackedBatchView batch{d_inp, d_cu, d_pos, B, T, max_seq};

    for (int mrl_dim : {768, 256}) {
        backbone.forward(batch, d_emb, mrl_dim, arena, streams.backbone());
        EG2_CUDA_CHECK(cudaStreamSynchronize(streams.backbone()));

        std::vector<float> got(static_cast<size_t>(B) * mrl_dim);
        EG2_CUDA_CHECK(cudaMemcpy(got.data(), d_emb, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        auto ref = run_backbone_cpu_ref(cfg, hw, h_inp_f, cu_seqlens, pos_ids, mrl_dim);

        for (int b = 0; b < B; ++b) {
            double dot = 0.0, ng = 0.0, nr = 0.0, max_e = 0.0;
            for (int d = 0; d < mrl_dim; ++d) {
                float g = got[static_cast<size_t>(b) * mrl_dim + d];
                float r = ref[static_cast<size_t>(b) * mrl_dim + d];
                dot += g * r; ng += g * g; nr += r * r;
                max_e = std::max(max_e, std::abs(static_cast<double>(g - r)));
            }
            double cos_sim = dot / (std::sqrt(ng) * std::sqrt(nr));
            std::printf("  MRL=%3d | Req %d (len=%2d): cosine = %.6f, ||g|| = %.6f, max_abs_err = %.5f\n",
                        mrl_dim, b, cu_seqlens[b + 1] - cu_seqlens[b], cos_sim, std::sqrt(ng), max_e);
            if (cos_sim < 0.9900 || max_e > 0.03 || std::abs(std::sqrt(ng) - 1.0) > 1e-4) {
                std::fprintf(stderr, "FAILED Backbone accuracy check!\n");
                std::exit(1);
            }
        }
    }

    EG2_CUDA_CHECK(cudaFree(d_inp));
    EG2_CUDA_CHECK(cudaFree(d_cu));
    EG2_CUDA_CHECK(cudaFree(d_pos));
    EG2_CUDA_CHECK(cudaFree(d_emb));
    std::printf("  PASS! 5:1 SWA/Global Varlen Backbone + PLE + MRL matches FP32 reference.\n");
}

void benchmark_full_scale_backbone_and_cuda_graph() {
    std::printf("\n[Test 2] Full-Scale 24-Layer Backbone Benchmark (270M: 20 SWA d=256 + 4 Global d=512, D=512, PLE=256)...\n");

    eg2::ModelConfig cfg; // Full 24-layer EmbeddingGemma 2 Backbone defaults
    const int D = cfg.hidden_size, D_ff = cfg.intermediate_dim, D_ple = cfg.ple_dim;

    GpuBackboneWeightStore store;
    auto alloc_const = [&](size_t n, float v) {
        std::vector<float> h(n, v);
        return store.upload(h);
    };

    store.view.per_layer_model_proj_w = alloc_const(static_cast<size_t>(cfg.num_layers * D_ple) * D, 0.01f);
    store.view.per_layer_proj_norm_w  = alloc_const(D_ple, 1.0f);
    store.view.output_norm_w          = alloc_const(D, 1.0f);
    store.view.output_proj_w          = alloc_const(static_cast<size_t>(cfg.output_dim) * D, 0.01f);

    store.view.layers.resize(cfg.num_layers);
    for (int l = 0; l < cfg.num_layers; ++l) {
        const bool is_swa = cfg.is_swa_layer(l);
        const int H_q  = is_swa ? cfg.swa_num_heads    : cfg.global_num_heads;
        const int H_kv = is_swa ? cfg.swa_num_kv_heads : cfg.global_num_kv_heads;
        const int dh   = is_swa ? cfg.swa_head_dim     : cfg.global_head_dim;
        const int qkv_dim = (H_q + 2 * H_kv) * dh;

        auto& gwl = store.view.layers[l];
        gwl.attn_norm_w      = alloc_const(D, 1.0f);
        gwl.qkv_w            = alloc_const(static_cast<size_t>(qkv_dim) * D, 0.01f);
        gwl.q_norm_w         = alloc_const(dh, 1.0f);
        gwl.k_norm_w         = alloc_const(dh, 1.0f);
        gwl.o_w              = alloc_const(static_cast<size_t>(D) * H_q * dh, 0.01f);
        gwl.attn_post_norm_w = alloc_const(D, 1.0f);
        gwl.ffn_norm_w       = alloc_const(D, 1.0f);
        gwl.gate_up_w        = alloc_const(static_cast<size_t>(2 * D_ff) * D, 0.01f);
        gwl.down_w           = alloc_const(static_cast<size_t>(D) * D_ff, 0.01f);
        gwl.ffn_post_norm_w  = alloc_const(D, 1.0f);
        gwl.ple_gate_w       = alloc_const(static_cast<size_t>(D_ple) * D, 0.01f);
        gwl.ple_proj_w       = alloc_const(static_cast<size_t>(D) * D_ple, 0.01f);
        gwl.ple_post_norm_w  = alloc_const(D, 1.0f);
        gwl.out_scale        = 1.0f;
    }

    eg2::StreamPool   streams;
    eg2::CublasLtGemm gemm;
    eg2::GpuArena     arena(512 * 1024 * 1024); // 512 MB workspace for up to 8192 tokens
    eg2::Backbone     backbone(cfg, store.view, gemm);

    constexpr int kMaxTok = 8192;
    eg2::bf16* d_inp = nullptr;
    int32_t* d_cu = nullptr;
    int32_t* d_pos = nullptr;
    float* d_emb = nullptr;
    EG2_CUDA_CHECK(cudaMalloc(&d_inp, static_cast<size_t>(kMaxTok) * D * sizeof(eg2::bf16)));
    EG2_CUDA_CHECK(cudaMalloc(&d_cu,  65 * sizeof(int32_t)));
    EG2_CUDA_CHECK(cudaMalloc(&d_pos, kMaxTok * sizeof(int32_t)));
    EG2_CUDA_CHECK(cudaMalloc(&d_emb, 64 * cfg.output_dim * sizeof(float)));
    EG2_CUDA_CHECK(cudaMemset(d_inp, 0x3C, static_cast<size_t>(kMaxTok) * D * sizeof(eg2::bf16)));

    cudaEvent_t t0, t1;
    EG2_CUDA_CHECK(cudaEventCreate(&t0));
    EG2_CUDA_CHECK(cudaEventCreate(&t1));

    struct Case { const char* label; int B; int L; bool test_graph; int iters; };
    const Case cases[] = {
        {"pp32     B= 1 x L=  32 (  32 tok)",  1,   32, true,  100},
        {"pp128    B= 1 x L= 128 ( 128 tok)",  1,  128, true,  100},
        {"pp256    B= 1 x L= 256 ( 256 tok)",  1,  256, true,   60},
        {"pp512    B= 1 x L= 512 ( 512 tok)",  1,  512, true,   40},
        {"pp2048   B= 1 x L=2048 (2048 tok)",  1, 2048, false,  15},
        {"pp4096   B= 1 x L=4096 (4096 tok)",  1, 4096, false,  10},
        {"Batched  B=32 x L= 128 (4096 tok)", 32,  128, false,  20},
        {"Batched  B=16 x L= 512 (8192 tok)", 16,  512, false,  10},
    };

    for (const auto& c : cases) {
        const int T = c.B * c.L;
        std::vector<int32_t> h_cu(c.B + 1);
        std::vector<int32_t> h_pos(T);
        for (int b = 0; b <= c.B; ++b) h_cu[b] = b * c.L;
        for (int b = 0; b < c.B; ++b) {
            for (int l = 0; l < c.L; ++l) h_pos[b * c.L + l] = l;
        }
        EG2_CUDA_CHECK(cudaMemcpy(d_cu,  h_cu.data(),  h_cu.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        EG2_CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), h_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        eg2::PackedBatchView batch{d_inp, d_cu, d_pos, c.B, T, c.L};

        // Warmup (populates cuBLASLt cache before optional CUDA Graph capture!)
        for (int w = 0; w < 5; ++w) {
            backbone.forward(batch, d_emb, 768, arena, streams.backbone());
        }
        EG2_CUDA_CHECK(cudaStreamSynchronize(streams.backbone()));

        // Measure Eager
        EG2_CUDA_CHECK(cudaEventRecord(t0, streams.backbone()));
        for (int it = 0; it < c.iters; ++it) {
            backbone.forward(batch, d_emb, 768, arena, streams.backbone());
        }
        EG2_CUDA_CHECK(cudaEventRecord(t1, streams.backbone()));
        EG2_CUDA_CHECK(cudaEventSynchronize(t1));
        float eager_ms_tot = 0.0f;
        EG2_CUDA_CHECK(cudaEventElapsedTime(&eager_ms_tot, t0, t1));
        const double eager_ms = eager_ms_tot / c.iters;
        const double tok_s    = (T * 1000.0) / eager_ms;

        if (c.test_graph) {
            cudaGraph_t     graph{};
            cudaGraphExec_t graph_exec{};
            EG2_CUDA_CHECK(cudaStreamBeginCapture(streams.backbone(), cudaStreamCaptureModeGlobal));
            backbone.forward(batch, d_emb, 768, arena, streams.backbone());
            EG2_CUDA_CHECK(cudaStreamEndCapture(streams.backbone(), &graph));
            EG2_CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

            for (int w = 0; w < 5; ++w) {
                EG2_CUDA_CHECK(cudaGraphLaunch(graph_exec, streams.backbone()));
            }
            EG2_CUDA_CHECK(cudaStreamSynchronize(streams.backbone()));

            EG2_CUDA_CHECK(cudaEventRecord(t0, streams.backbone()));
            for (int it = 0; it < c.iters; ++it) {
                EG2_CUDA_CHECK(cudaGraphLaunch(graph_exec, streams.backbone()));
            }
            EG2_CUDA_CHECK(cudaEventRecord(t1, streams.backbone()));
            EG2_CUDA_CHECK(cudaEventSynchronize(t1));
            float graph_ms_tot = 0.0f;
            EG2_CUDA_CHECK(cudaEventElapsedTime(&graph_ms_tot, t0, t1));
            const double graph_ms = graph_ms_tot / c.iters;
            const double g_tok_s  = (T * 1000.0) / graph_ms;

            std::printf("  %s | Eager: %6.2f ms | CUDA Graph: %5.2f ms (%.2fx!) | %8.0f tok/s\n",
                        c.label, eager_ms, graph_ms, eager_ms / graph_ms, g_tok_s);

            EG2_CUDA_CHECK(cudaGraphExecDestroy(graph_exec));
            EG2_CUDA_CHECK(cudaGraphDestroy(graph));
        } else {
            std::printf("  %s | Eager: %6.2f ms | %9.0f tok/s | arena peak = %.1f MB\n",
                        c.label, eager_ms, tok_s, arena.peak_bytes() / (1024.0 * 1024.0));
        }
    }

    EG2_CUDA_CHECK(cudaEventDestroy(t0));
    EG2_CUDA_CHECK(cudaEventDestroy(t1));
    EG2_CUDA_CHECK(cudaFree(d_inp));
    EG2_CUDA_CHECK(cudaFree(d_cu));
    EG2_CUDA_CHECK(cudaFree(d_pos));
    EG2_CUDA_CHECK(cudaFree(d_emb));
}

} // namespace

void test_splitd_flash_attn_256_512() {
    std::printf("[Test 0] Split-D 4-Warp Tensor Core FlashAttn-2 Unit Check (d=256 SWA & d=512 Global)...\n");
    eg2::StreamPool streams;
    std::mt19937 rng(999);
    std::normal_distribution<float> nd(0.0f, 0.15f);

    const std::vector<int32_t> cu = {0, 29, 77}; // 2 variable-length seqs: 29 & 48 tokens (> Bc=32!)
    const int B = 2, T = 77, max_seq = 48;

    int32_t* d_cu = nullptr;
    EG2_CUDA_CHECK(cudaMalloc(&d_cu, cu.size() * sizeof(int32_t)));
    EG2_CUDA_CHECK(cudaMemcpy(d_cu, cu.data(), cu.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    struct AttnCase { const char* name; int Hq; int Hkv; int dh; int win_h; };
    const AttnCase cases[] = {
        {"SWA    4H/2KV x d=256 (win_half=12)", 4, 2, 256, 12},
        {"Global 4H/1KV x d=512 (full)",        4, 1, 512, -1},
    };

    for (const auto& c : cases) {
        std::vector<float> hq(static_cast<size_t>(T) * c.Hq * c.dh);
        std::vector<float> hk(static_cast<size_t>(T) * c.Hkv * c.dh);
        std::vector<float> hv(static_cast<size_t>(T) * c.Hkv * c.dh);
        std::vector<eg2::bf16> bq(hq.size()), bk(hk.size()), bv(hv.size());
        for (size_t i = 0; i < hq.size(); ++i) { bq[i] = __float2bfloat16_rn(nd(rng)); hq[i] = __bfloat162float(bq[i]); }
        for (size_t i = 0; i < hk.size(); ++i) { bk[i] = __float2bfloat16_rn(nd(rng)); hk[i] = __bfloat162float(bk[i]); }
        for (size_t i = 0; i < hv.size(); ++i) { bv[i] = __float2bfloat16_rn(nd(rng)); hv[i] = __bfloat162float(bv[i]); }

        eg2::bf16 *dq = nullptr, *dk = nullptr, *dv = nullptr, *dout = nullptr;
        EG2_CUDA_CHECK(cudaMalloc(&dq,   bq.size() * sizeof(eg2::bf16)));
        EG2_CUDA_CHECK(cudaMalloc(&dk,   bk.size() * sizeof(eg2::bf16)));
        EG2_CUDA_CHECK(cudaMalloc(&dv,   bv.size() * sizeof(eg2::bf16)));
        EG2_CUDA_CHECK(cudaMalloc(&dout, bq.size() * sizeof(eg2::bf16)));
        EG2_CUDA_CHECK(cudaMemcpy(dq, bq.data(), bq.size() * sizeof(eg2::bf16), cudaMemcpyHostToDevice));
        EG2_CUDA_CHECK(cudaMemcpy(dk, bk.data(), bk.size() * sizeof(eg2::bf16), cudaMemcpyHostToDevice));
        EG2_CUDA_CHECK(cudaMemcpy(dv, bv.data(), bv.size() * sizeof(eg2::bf16), cudaMemcpyHostToDevice));

        eg2::launch_varlen_bidirectional_flash_attn(
            dq, dk, dv, d_cu, dout, B, max_seq, c.Hq, c.Hkv, c.dh,
            1.0f, c.win_h, eg2::ClampRange::none(), streams.backbone());
        EG2_CUDA_CHECK(cudaStreamSynchronize(streams.backbone()));

        std::vector<eg2::bf16> got(bq.size());
        EG2_CUDA_CHECK(cudaMemcpy(got.data(), dout, got.size() * sizeof(eg2::bf16), cudaMemcpyDeviceToHost));

        // FP32 CPU reference
        double dot = 0.0, ng = 0.0, nr = 0.0, max_e = 0.0;
        const int gqa = c.Hq / c.Hkv;
        for (int b = 0; b < B; ++b) {
            const int s0 = cu[b], s1 = cu[b + 1], slen = s1 - s0;
            for (int hq_i = 0; hq_i < c.Hq; ++hq_i) {
                const int hkv_i = hq_i / gqa;
                for (int qi = 0; qi < slen; ++qi) {
                    std::vector<float> sc(slen, -1e30f);
                    float smax = -1e30f;
                    for (int kj = 0; kj < slen; ++kj) {
                        if (c.win_h >= 0 && std::abs(qi - kj) > c.win_h) continue;
                        double acc = 0.0;
                        for (int d = 0; d < c.dh; ++d) {
                            acc += hq[(static_cast<size_t>(s0 + qi) * c.Hq + hq_i) * c.dh + d] *
                                   hk[(static_cast<size_t>(s0 + kj) * c.Hkv + hkv_i) * c.dh + d];
                        }
                        sc[kj] = static_cast<float>(acc);
                        smax = std::max(smax, sc[kj]);
                    }
                    double sum = 0.0;
                    for (int kj = 0; kj < slen; ++kj) {
                        if (sc[kj] <= -1e29f) { sc[kj] = 0.0f; continue; }
                        sc[kj] = std::exp(sc[kj] - smax);
                        sum += sc[kj];
                    }
                    for (int d = 0; d < c.dh; ++d) {
                        double ref = 0.0;
                        for (int kj = 0; kj < slen; ++kj) {
                            ref += (sc[kj] / sum) * hv[(static_cast<size_t>(s0 + kj) * c.Hkv + hkv_i) * c.dh + d];
                        }
                        float g = __bfloat162float(got[(static_cast<size_t>(s0 + qi) * c.Hq + hq_i) * c.dh + d]);
                        dot += g * ref; ng += g * g; nr += ref * ref;
                        max_e = std::max(max_e, std::abs(g - ref));
                    }
                }
            }
        }
        double cos_sim = dot / (std::sqrt(ng) * std::sqrt(nr));
        std::printf("  %s: cosine = %.6f, max_abs_err = %.5f\n", c.name, cos_sim, max_e);
        if (cos_sim < 0.9999 || max_e > 0.005) {
            std::fprintf(stderr, "FAILED Split-D FlashAttn unit check on %s!\n", c.name);
            std::exit(1);
        }
        EG2_CUDA_CHECK(cudaFree(dq)); EG2_CUDA_CHECK(cudaFree(dk));
        EG2_CUDA_CHECK(cudaFree(dv)); EG2_CUDA_CHECK(cudaFree(dout));
    }
    EG2_CUDA_CHECK(cudaFree(d_cu));
    std::printf("  PASS! Split-D Tensor Core FlashAttn-2 matches FP32 reference.\n\n");
}

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::setvbuf(stderr, nullptr, _IONBF, 0);
    try {
        cudaDeviceProp prop{};
        EG2_CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
        std::printf("=== eg2-cuda 24-Layer Backbone Verification & Benchmark ===\n");
        std::printf("GPU: %s (sm_%d%d, %d SMs)\n\n",
                    prop.name, prop.major, prop.minor, prop.multiProcessorCount);

        test_splitd_flash_attn_256_512();
        test_backbone_accuracy_5_1_varlen();
        benchmark_full_scale_backbone_and_cuda_graph();

        std::printf("\nAll Backbone checks PASSED!\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Exception: %s\n", e.what());
        return 1;
    }
}
