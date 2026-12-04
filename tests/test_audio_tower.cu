#include "eg2/common.hpp"
#include "eg2/frontend/audio_tower.hpp"
#include "eg2/ops/gemm.hpp"
#include "eg2/planner/input_planner.hpp"
#include "eg2/runtime/arena.hpp"
#include "eg2/runtime/ping_pong.hpp"
#include "eg2/runtime/stream_pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

float clamp_cpu(float v, eg2::ClampRange r) {
    return r.enabled ? std::min(std::max(v, r.min_val), r.max_val) : v;
}

float silu_cpu(float x) {
    return x / (1.0f + std::exp(-x));
}

float sigmoid_cpu(float x) {
    return 1.0f / (1.0f + std::exp(-x));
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

std::vector<float> conv2d_ch_ln_relu_cpu(
    const std::vector<float>& inp, const std::vector<float>& w,
    const std::vector<float>& b, const std::vector<float>& norm_w,
    int t_in, int f_in, int c_in, int c_out, float eps) {

    const int t_out = (t_in + 1) / 2;
    const int f_out = (f_in + 1) / 2;
    std::vector<float> out(static_cast<size_t>(t_out) * f_out * c_out, 0.0f);

    for (int to = 0; to < t_out; ++to) {
        for (int fo = 0; fo < f_out; ++fo) {
            std::vector<float> ch(c_out, 0.0f);
            double mean = 0.0;
            for (int co = 0; co < c_out; ++co) {
                double acc = b[co];
                for (int kt = 0; kt < 3; ++kt) {
                    int ti = to * 2 + kt - 1;
                    if (ti < 0 || ti >= t_in) continue;
                    for (int kf = 0; kf < 3; ++kf) {
                        int fi = fo * 2 + kf - 1;
                        if (fi < 0 || fi >= f_in) continue;
                        for (int ci = 0; ci < c_in; ++ci) {
                            acc += inp[(static_cast<size_t>(ti) * f_in + fi) * c_in + ci] *
                                   w[((static_cast<size_t>(co) * 3 + kt) * 3 + kf) * c_in + ci];
                        }
                    }
                }
                ch[co] = static_cast<float>(acc);
                mean += ch[co];
            }
            mean /= c_out;
            double var = 0.0;
            for (int co = 0; co < c_out; ++co) {
                double d = ch[co] - mean;
                var += d * d;
            }
            float inv = 1.0f / std::sqrt(static_cast<float>(var / c_out) + eps);
            for (int co = 0; co < c_out; ++co) {
                float y = (ch[co] - static_cast<float>(mean)) * inv * norm_w[co];
                out[(static_cast<size_t>(to) * f_out + fo) * c_out + co] = std::max(y, 0.0f);
            }
        }
    }
    return out;
}

struct HostAudioLayer {
    std::vector<float> ff1_norm, ff1_up, ff1_down, ff1_post;
    std::vector<float> attn_pre, qkv, q_scale, k_scale, k_rel_w, rpe_tbl, o, o_b, attn_post;
    std::vector<float> conv_pre, pw1, dw_w, dw_b, conv_norm, pw2;
    std::vector<float> ff2_norm, ff2_up, ff2_down, ff2_post;
    std::vector<float> lout_norm;
};

struct HostAudioWeights {
    std::vector<float> conv0_w, conv0_b, norm0_w;
    std::vector<float> conv1_w, conv1_b, norm1_w;
    std::vector<float> sscp_proj_w, sscp_proj_b;
    std::vector<HostAudioLayer> layers;
    std::vector<float> out_proj_w, out_proj_b, soft_norm_w, mm_proj_w;
};

struct GpuAudioWeightStore {
    std::vector<eg2::bf16*> allocs;
    eg2::AudioWeights       view;

    ~GpuAudioWeightStore() {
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

std::vector<float> run_audio_cpu_ref(
    const eg2::ModelConfig& cfg,
    const HostAudioWeights& hw,
    const eg2::AudioWeights& cl_root,
    const std::vector<float>& mel,
    int mel_frames) {

    const int F0 = cfg.audio_mel_bins;
    const int C0 = cfg.audio_conv_ch0;
    const int C1 = cfg.audio_conv_ch1;
    const int F1 = (F0 + 1) / 2;
    const int F2 = (F1 + 1) / 2;
    const int T1 = (mel_frames + 1) / 2;
    const int T2 = (T1 + 1) / 2;
    const int D  = cfg.audio_hidden_size;
    const int D_ff = cfg.audio_intermediate_dim;
    const int H  = cfg.audio_num_heads;
    const int dh = cfg.audio_head_dim;
    const int P  = cfg.audio_context_left;
    const int R  = P + 1;
    const int K_conv = cfg.audio_conv_kernel;
    const float eps  = cfg.audio_rms_norm_eps;
    const float res_w = cfg.audio_residual_weight;

    // 1. 2-stage Conv2D subsampling
    auto c0 = conv2d_ch_ln_relu_cpu(mel, hw.conv0_w, hw.conv0_b, hw.norm0_w, mel_frames, F0, 1, C0, eps);
    auto c1 = conv2d_ch_ln_relu_cpu(c0,  hw.conv1_w, hw.conv1_b, hw.norm1_w, T1, F1, C0, C1, eps);
    for (float& v : c1) v = clamp_cpu(v, cl_root.sscp_proj_in_clamp);

    std::vector<float> x;
    matmul_nt_cpu(c1, hw.sscp_proj_w, x, T2, D, F2 * C1);
    for (int t = 0; t < T2; ++t) {
        for (int d = 0; d < D; ++d) {
            x[static_cast<size_t>(t) * D + d] =
                clamp_cpu(x[static_cast<size_t>(t) * D + d], cl_root.sscp_proj_out_clamp) + hw.sscp_proj_b[d];
        }
    }

    const std::vector<float> pos_emb = eg2::build_gemma4_audio_rpe_basis(P, D);
    const float q_scale_const = (1.0f / std::sqrt(static_cast<float>(dh))) / std::log(2.0f);
    const float k_scale_const = std::log(1.0f + std::exp(1.0f)) / std::log(2.0f);

    // 2. Conformer layers
    for (size_t l = 0; l < hw.layers.size(); ++l) {
        const auto& lw = hw.layers[l];
        const auto& cl = cl_root.layers[l];

        // 2a. Half-step FFN 1
        std::vector<float> h, mid, sub;
        rmsnorm_cpu(x, &lw.ff1_norm, h, T2, D, eps);
        for (float& v : h) v = clamp_cpu(v, cl.ff1_up_in_clamp);
        matmul_nt_cpu(h, lw.ff1_up, mid, T2, D_ff, D);
        for (float& v : mid) v = clamp_cpu(silu_cpu(clamp_cpu(v, cl.ff1_up_out_clamp)), cl.ff1_down_in_clamp);
        matmul_nt_cpu(mid, lw.ff1_down, sub, T2, D, D_ff);
        for (float& v : sub) v = clamp_cpu(v, cl.ff1_down_out_clamp);
        rmsnorm_cpu(sub, &lw.ff1_post, sub, T2, D, eps);
        for (size_t i = 0; i < x.size(); ++i) x[i] += res_w * sub[i];

        // 2b. Chunked local attention with RPE & softcap (computed independently from pos_emb @ k_rel_w^T!)
        rmsnorm_cpu(x, &lw.attn_pre, h, T2, D, eps);
        for (float& v : h) v = clamp_cpu(v, cl.qkv_in_clamp);
        std::vector<float> qkv;
        matmul_nt_cpu(h, lw.qkv, qkv, T2, 3 * D, D);

        std::vector<float> rpe_p;
        matmul_nt_cpu(pos_emb, lw.k_rel_w, rpe_p, R, D, D); // [R, H*dh]

        std::vector<float> attn_out(static_cast<size_t>(T2) * D, 0.0f);
        for (int head = 0; head < H; ++head) {
            for (int gq = 0; gq < T2; ++gq) {
                std::vector<float> qv(dh);
                for (int d = 0; d < dh; ++d) {
                    float val = clamp_cpu(qkv[static_cast<size_t>(gq) * 3 * D + head * dh + d], cl.q_out_clamp);
                    qv[d] = val * q_scale_const * lw.q_scale[d];
                }
                int k_lo = std::max(0, gq - P + 1);
                int k_hi = gq;
                std::vector<float> sc(k_hi - k_lo + 1);
                float smax = -1e30f;
                for (int gk = k_lo; gk <= k_hi; ++gk) {
                    int dist  = gq - gk;
                    int r_idx = P - dist;
                    double dot_ac = 0.0, dot_bd = 0.0;
                    for (int d = 0; d < dh; ++d) {
                        float kv = clamp_cpu(qkv[static_cast<size_t>(gk) * 3 * D + D + head * dh + d], cl.k_out_clamp);
                        kv *= k_scale_const * lw.k_scale[d];
                        dot_ac += qv[d] * kv;
                        dot_bd += qv[d] * rpe_p[static_cast<size_t>(r_idx) * D + head * dh + d];
                    }
                    float s = static_cast<float>(dot_ac + dot_bd);
                    s = cfg.audio_softcap * std::tanh(s / cfg.audio_softcap);
                    sc[gk - k_lo] = s;
                    smax = std::max(smax, s);
                }
                double sum = 0.0;
                for (float& s : sc) { s = std::exp(s - smax); sum += s; }
                for (int d = 0; d < dh; ++d) {
                    double acc = 0.0;
                    for (int gk = k_lo; gk <= k_hi; ++gk) {
                        float vv = clamp_cpu(qkv[static_cast<size_t>(gk) * 3 * D + 2 * D + head * dh + d], cl.v_out_clamp);
                        acc += (sc[gk - k_lo] / sum) * vv;
                    }
                    attn_out[static_cast<size_t>(gq) * D + head * dh + d] = clamp_cpu(static_cast<float>(acc), cl.o_in_clamp);
                }
            }
        }
        matmul_nt_cpu(attn_out, lw.o, sub, T2, D, D);
        for (int t = 0; t < T2; ++t) {
            for (int d = 0; d < D; ++d) {
                sub[static_cast<size_t>(t) * D + d] =
                    clamp_cpu(sub[static_cast<size_t>(t) * D + d], cl.o_out_clamp) + lw.o_b[d];
            }
        }
        rmsnorm_cpu(sub, &lw.attn_post, sub, T2, D, eps);
        for (size_t i = 0; i < x.size(); ++i) x[i] += sub[i];

        // 2c. Conv Module
        rmsnorm_cpu(x, &lw.conv_pre, h, T2, D, eps);
        for (float& v : h) v = clamp_cpu(v, cl.pw1_in_clamp);
        std::vector<float> pw1;
        matmul_nt_cpu(h, lw.pw1, pw1, T2, 2 * D, D);
        std::vector<float> glu(static_cast<size_t>(T2) * D);
        for (int t = 0; t < T2; ++t) {
            for (int d = 0; d < D; ++d) {
                float a = clamp_cpu(pw1[static_cast<size_t>(t) * 2 * D + d], cl.pw1_out_clamp);
                float b = clamp_cpu(pw1[static_cast<size_t>(t) * 2 * D + D + d], cl.pw1_out_clamp);
                glu[static_cast<size_t>(t) * D + d] = a * sigmoid_cpu(b);
            }
        }
        std::vector<float> dw(static_cast<size_t>(T2) * D, 0.0f);
        for (int t = 0; t < T2; ++t) {
            for (int d = 0; d < D; ++d) {
                double acc = lw.dw_b[d];
                for (int k = 0; k < K_conv; ++k) {
                    int tk = t - (K_conv - 1) + k;
                    if (tk >= 0) {
                        acc += glu[static_cast<size_t>(tk) * D + d] * lw.dw_w[static_cast<size_t>(d) * K_conv + k];
                    }
                }
                dw[static_cast<size_t>(t) * D + d] = static_cast<float>(acc);
            }
        }
        rmsnorm_cpu(dw, &lw.conv_norm, dw, T2, D, eps);
        for (float& v : dw) v = clamp_cpu(silu_cpu(v), cl.pw2_in_clamp);
        matmul_nt_cpu(dw, lw.pw2, sub, T2, D, D);
        for (float& v : sub) v = clamp_cpu(v, cl.pw2_out_clamp);
        for (size_t i = 0; i < x.size(); ++i) x[i] += sub[i];

        // 2d. Half-step FFN 2 + Layer output norm
        rmsnorm_cpu(x, &lw.ff2_norm, h, T2, D, eps);
        for (float& v : h) v = clamp_cpu(v, cl.ff2_up_in_clamp);
        matmul_nt_cpu(h, lw.ff2_up, mid, T2, D_ff, D);
        for (float& v : mid) v = clamp_cpu(silu_cpu(clamp_cpu(v, cl.ff2_up_out_clamp)), cl.ff2_down_in_clamp);
        matmul_nt_cpu(mid, lw.ff2_down, sub, T2, D, D_ff);
        for (float& v : sub) v = clamp_cpu(v, cl.ff2_down_out_clamp);
        rmsnorm_cpu(sub, &lw.ff2_post, sub, T2, D, eps);
        for (size_t i = 0; i < x.size(); ++i) x[i] += res_w * sub[i];
        rmsnorm_cpu(x, &lw.lout_norm, x, T2, D, eps);
    }

    // 3. Exit projections
    for (float& v : x) v = clamp_cpu(v, cl_root.out_proj_in_clamp);
    std::vector<float> out_p;
    matmul_nt_cpu(x, hw.out_proj_w, out_p, T2, cfg.audio_out_proj_dim, D);
    for (int t = 0; t < T2; ++t) {
        for (int d = 0; d < cfg.audio_out_proj_dim; ++d) {
            out_p[static_cast<size_t>(t) * cfg.audio_out_proj_dim + d] =
                clamp_cpu(out_p[static_cast<size_t>(t) * cfg.audio_out_proj_dim + d], cl_root.out_proj_out_clamp) +
                hw.out_proj_b[d];
        }
    }
    rmsnorm_cpu(out_p, &hw.soft_norm_w, out_p, T2, cfg.audio_out_proj_dim, eps);
    for (float& v : out_p) v = clamp_cpu(v, cl_root.mm_proj_in_clamp);

    std::vector<float> final_out;
    matmul_nt_cpu(out_p, hw.mm_proj_w, final_out, T2, cfg.hidden_size, cfg.audio_out_proj_dim);
    for (float& v : final_out) v = clamp_cpu(v, cl_root.mm_proj_out_clamp);
    return final_out;
}

void test_audio_accuracy_varlen() {
    std::printf("[Test 1] Variable-Length Multi-Audio Conformer Tower vs FP32 CPU Reference...\n");

    eg2::ModelConfig cfg;
    cfg.hidden_size            = 512;
    cfg.audio_mel_bins         = 64;  // -> F1=32, F2=16
    cfg.audio_conv_ch0         = 32;
    cfg.audio_conv_ch1         = 16;  // F2*C1 = 256
    cfg.audio_hidden_size      = 256; // 4 heads x 64 head_dim
    cfg.audio_intermediate_dim = 512;
    cfg.audio_out_proj_dim     = 384;
    cfg.audio_num_layers       = 2;
    cfg.audio_num_heads        = 4;
    cfg.audio_head_dim         = 64;
    cfg.audio_chunk_size       = 12;
    cfg.audio_context_left     = 12;
    cfg.audio_conv_kernel      = 5;
    cfg.audio_softcap          = 50.0f;

    std::mt19937 rng(777);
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

    const int F2 = ((cfg.audio_mel_bins + 1) / 2 + 1) / 2;
    const int D  = cfg.audio_hidden_size;
    const int D_ff = cfg.audio_intermediate_dim;
    const int H  = cfg.audio_num_heads;
    const int dh = cfg.audio_head_dim;
    const int R  = cfg.audio_context_left + 1;

    HostAudioWeights hw;
    hw.conv0_w     = rand_vec(static_cast<size_t>(cfg.audio_conv_ch0) * 9, 0.2f);
    hw.conv0_b     = rand_vec(cfg.audio_conv_ch0, 0.05f);
    hw.norm0_w     = rand_pos(cfg.audio_conv_ch0);
    hw.conv1_w     = rand_vec(static_cast<size_t>(cfg.audio_conv_ch1) * 9 * cfg.audio_conv_ch0, 0.08f);
    hw.conv1_b     = rand_vec(cfg.audio_conv_ch1, 0.05f);
    hw.norm1_w     = rand_pos(cfg.audio_conv_ch1);
    hw.sscp_proj_w = rand_vec(static_cast<size_t>(D) * F2 * cfg.audio_conv_ch1, 0.06f);
    hw.sscp_proj_b = rand_vec(D, 0.02f);
    hw.out_proj_w  = rand_vec(static_cast<size_t>(cfg.audio_out_proj_dim) * D, 0.05f);
    hw.out_proj_b  = rand_vec(cfg.audio_out_proj_dim, 0.02f);
    hw.soft_norm_w = rand_pos(cfg.audio_out_proj_dim);
    hw.mm_proj_w   = rand_vec(static_cast<size_t>(cfg.hidden_size) * cfg.audio_out_proj_dim, 0.05f);

    GpuAudioWeightStore store;
    store.view.sscp_conv0_w        = store.upload(hw.conv0_w);
    store.view.sscp_conv0_b        = store.upload(hw.conv0_b);
    store.view.sscp_norm0_w        = store.upload(hw.norm0_w);
    store.view.sscp_conv1_w        = store.upload(hw.conv1_w);
    store.view.sscp_conv1_b        = store.upload(hw.conv1_b);
    store.view.sscp_norm1_w        = store.upload(hw.norm1_w);
    store.view.sscp_inp_proj_w     = store.upload(hw.sscp_proj_w);
    store.view.sscp_inp_proj_b     = store.upload(hw.sscp_proj_b);
    store.view.sscp_proj_in_clamp  = eg2::ClampRange::make(-5.0f, 5.0f);
    store.view.sscp_proj_out_clamp = eg2::ClampRange::make(-6.0f, 6.0f);
    store.view.audio_out_proj_w    = store.upload(hw.out_proj_w);
    store.view.audio_out_proj_b    = store.upload(hw.out_proj_b);
    store.view.mm_soft_emb_norm_w  = store.upload(hw.soft_norm_w);
    store.view.mm_input_proj_w     = store.upload(hw.mm_proj_w);
    store.view.out_proj_in_clamp   = eg2::ClampRange::make(-6.0f, 6.0f);
    store.view.out_proj_out_clamp  = eg2::ClampRange::make(-6.0f, 6.0f);
    store.view.mm_proj_in_clamp    = eg2::ClampRange::make(-6.0f, 6.0f);
    store.view.mm_proj_out_clamp   = eg2::ClampRange::make(-8.0f, 8.0f);

    const std::vector<float> pos_emb = eg2::build_gemma4_audio_rpe_basis(cfg.audio_context_left, D);
    hw.layers.resize(cfg.audio_num_layers);
    store.view.layers.resize(cfg.audio_num_layers);

    for (int l = 0; l < cfg.audio_num_layers; ++l) {
        auto& hwl = hw.layers[l];
        auto& gwl = store.view.layers[l];
        hwl.ff1_norm  = rand_pos(D);
        hwl.ff1_up    = rand_vec(static_cast<size_t>(D_ff) * D, 0.05f);
        hwl.ff1_down  = rand_vec(static_cast<size_t>(D) * D_ff, 0.05f);
        hwl.ff1_post  = rand_pos(D);
        hwl.attn_pre  = rand_pos(D);
        hwl.qkv       = rand_vec(static_cast<size_t>(3 * D) * D, 0.05f);
        hwl.q_scale   = rand_pos(dh);
        hwl.k_scale   = rand_pos(dh);
        hwl.k_rel_w   = rand_vec(static_cast<size_t>(D) * D, 0.04f);
        hwl.o         = rand_vec(static_cast<size_t>(D) * D, 0.05f);
        hwl.o_b       = rand_vec(D, 0.02f);
        hwl.attn_post = rand_pos(D);
        hwl.conv_pre  = rand_pos(D);
        hwl.pw1       = rand_vec(static_cast<size_t>(2 * D) * D, 0.05f);
        hwl.dw_w      = rand_vec(static_cast<size_t>(D) * cfg.audio_conv_kernel, 0.25f);
        hwl.dw_b      = rand_vec(D, 0.02f);
        hwl.conv_norm = rand_pos(D);
        hwl.pw2       = rand_vec(static_cast<size_t>(D) * D, 0.05f);
        hwl.ff2_norm  = rand_pos(D);
        hwl.ff2_up    = rand_vec(static_cast<size_t>(D_ff) * D, 0.05f);
        hwl.ff2_down  = rand_vec(static_cast<size_t>(D) * D_ff, 0.05f);
        hwl.ff2_post  = rand_pos(D);
        hwl.lout_norm = rand_pos(D);

        // Constant-fold RPE projection table once at load time: [H, R, dh]
        std::vector<float> rpe_flat;
        matmul_nt_cpu(pos_emb, hwl.k_rel_w, rpe_flat, R, D, D);
        hwl.rpe_tbl.resize(static_cast<size_t>(H) * R * dh);
        for (int head = 0; head < H; ++head) {
            for (int r = 0; r < R; ++r) {
                for (int d = 0; d < dh; ++d) {
                    hwl.rpe_tbl[(static_cast<size_t>(head) * R + r) * dh + d] =
                        rpe_flat[static_cast<size_t>(r) * D + head * dh + d];
                }
            }
        }

        gwl.ff1_norm_w       = store.upload(hwl.ff1_norm);
        gwl.ff1_up_w         = store.upload(hwl.ff1_up);
        gwl.ff1_down_w       = store.upload(hwl.ff1_down);
        gwl.ff1_post_norm_w  = store.upload(hwl.ff1_post);
        gwl.attn_pre_norm_w  = store.upload(hwl.attn_pre);
        gwl.qkv_w            = store.upload(hwl.qkv);
        gwl.per_dim_q_scale  = store.upload(hwl.q_scale);
        gwl.per_dim_k_scale  = store.upload(hwl.k_scale);
        gwl.rpe_proj_tbl     = store.upload(hwl.rpe_tbl);
        gwl.o_w              = store.upload(hwl.o);
        gwl.o_b              = store.upload(hwl.o_b);
        gwl.attn_post_norm_w = store.upload(hwl.attn_post);
        gwl.conv_pre_norm_w  = store.upload(hwl.conv_pre);
        gwl.conv_pw1_w       = store.upload(hwl.pw1);
        gwl.conv_dw_w        = store.upload(hwl.dw_w);
        gwl.conv_dw_b        = store.upload(hwl.dw_b);
        gwl.conv_norm_w      = store.upload(hwl.conv_norm);
        gwl.conv_pw2_w       = store.upload(hwl.pw2);
        gwl.ff2_norm_w       = store.upload(hwl.ff2_norm);
        gwl.ff2_up_w         = store.upload(hwl.ff2_up);
        gwl.ff2_down_w       = store.upload(hwl.ff2_down);
        gwl.ff2_post_norm_w  = store.upload(hwl.ff2_post);
        gwl.layer_out_norm_w = store.upload(hwl.lout_norm);

        // Enable ClippableLinear bounds
        gwl.ff1_up_in_clamp    = eg2::ClampRange::make(-4.0f, 4.0f);
        gwl.ff1_up_out_clamp   = eg2::ClampRange::make(-5.0f, 5.0f);
        gwl.ff1_down_in_clamp  = eg2::ClampRange::make(-4.0f, 4.0f);
        gwl.ff1_down_out_clamp = eg2::ClampRange::make(-6.0f, 6.0f);
        gwl.qkv_in_clamp       = eg2::ClampRange::make(-4.0f, 4.0f);
        gwl.q_out_clamp        = eg2::ClampRange::make(-5.0f, 5.0f);
        gwl.k_out_clamp        = eg2::ClampRange::make(-5.0f, 5.0f);
        gwl.v_out_clamp        = eg2::ClampRange::make(-5.0f, 5.0f);
        gwl.o_in_clamp         = eg2::ClampRange::make(-4.0f, 4.0f);
        gwl.o_out_clamp        = eg2::ClampRange::make(-6.0f, 6.0f);
        gwl.pw1_in_clamp       = eg2::ClampRange::make(-4.0f, 4.0f);
        gwl.pw1_out_clamp      = eg2::ClampRange::make(-5.0f, 5.0f);
        gwl.pw2_in_clamp       = eg2::ClampRange::make(-4.0f, 4.0f);
        gwl.pw2_out_clamp      = eg2::ClampRange::make(-6.0f, 6.0f);
        gwl.ff2_up_in_clamp    = eg2::ClampRange::make(-4.0f, 4.0f);
        gwl.ff2_up_out_clamp   = eg2::ClampRange::make(-5.0f, 5.0f);
        gwl.ff2_down_in_clamp  = eg2::ClampRange::make(-4.0f, 4.0f);
        gwl.ff2_down_out_clamp = eg2::ClampRange::make(-6.0f, 6.0f);
    }

    // Two DIFFERENT length audios in one packed multimodal batch:
    // Audio 0:  80 Mel frames -> 20 tokens (spans 2 chunks: 12 + 8)
    // Audio 1: 116 Mel frames -> 29 tokens (spans 3 chunks: 12 + 12 + 5)
    std::vector<float> mel0 = rand_vec(80 * cfg.audio_mel_bins, 1.0f);
    std::vector<float> mel1 = rand_vec(116 * cfg.audio_mel_bins, 1.0f);
    std::vector<int32_t> txt = {10, 20, 30};

    std::vector<eg2::MultimodalRequest> batch(2);
    batch[0].chunks = {
        eg2::InputChunk::make_text(txt.data(), 2),
        eg2::InputChunk::make_audio(mel0.data(), 80, cfg.audio_mel_bins, true),
    };
    batch[1].chunks = {
        eg2::InputChunk::make_audio(mel1.data(), 116, cfg.audio_mel_bins, true),
        eg2::InputChunk::make_text(txt.data(), 3),
    };

    eg2::StreamPool     streams;
    eg2::PingPongBuffer ping_pong(4 * 1024 * 1024);
    eg2::GpuArena       arena(32 * 1024 * 1024);
    eg2::CublasLtGemm   gemm;
    eg2::InputPlanner   planner(cfg);
    eg2::AudioTower     audio(cfg, store.view, gemm);

    auto& slot = ping_pong.acquire_next_slot();
    auto  plan = planner.plan_and_pack(batch, slot);
    slot.submit_h2d(streams.copy_h2d());

    eg2::GpuArena::Scope scope(arena);
    eg2::bf16* d_backbone_inp = arena.alloc<eg2::bf16>(static_cast<size_t>(plan.total_tokens) * cfg.hidden_size);
    EG2_CUDA_CHECK(cudaMemsetAsync(d_backbone_inp, 0,
                                   static_cast<size_t>(plan.total_tokens) * cfg.hidden_size * sizeof(eg2::bf16),
                                   streams.audio()));

    slot.wait_h2d_on(streams.audio());
    audio.forward(plan.audio_items, d_backbone_inp, arena, streams.audio());
    slot.record_audio_done(streams.audio());
    streams.sync_all();

    std::vector<eg2::bf16> h_out(static_cast<size_t>(plan.total_tokens) * cfg.hidden_size);
    EG2_CUDA_CHECK(cudaMemcpy(h_out.data(), d_backbone_inp,
                              h_out.size() * sizeof(eg2::bf16), cudaMemcpyDeviceToHost));

    auto ref0 = run_audio_cpu_ref(cfg, hw, store.view, mel0, 80);
    auto ref1 = run_audio_cpu_ref(cfg, hw, store.view, mel1, 116);

    auto check_aud = [&](const char* name, const eg2::AudioItemDesc& item, const std::vector<float>& ref) {
        double dot = 0.0, n_gpu = 0.0, n_ref = 0.0, max_err = 0.0, mean_err = 0.0;
        const size_t elems = static_cast<size_t>(item.num_out_tokens) * cfg.hidden_size;
        for (size_t i = 0; i < elems; ++i) {
            float g = __bfloat162float(h_out[static_cast<size_t>(item.dst_offset) * cfg.hidden_size + i]);
            float r = ref[i];
            dot   += static_cast<double>(g) * r;
            n_gpu += static_cast<double>(g) * g;
            n_ref += static_cast<double>(r) * r;
            double e = std::abs(static_cast<double>(g - r));
            max_err   = std::max(max_err, e);
            mean_err += e;
        }
        mean_err /= static_cast<double>(elems);
        double cos_sim = dot / (std::sqrt(n_gpu) * std::sqrt(n_ref) + 1e-12);
        std::printf("  %s (%d frames -> %d tok @ dst=%d): cosine = %.6f, mean_abs_err = %.5f, max_abs_err = %.5f\n",
                    name, item.mel_frames, item.num_out_tokens, item.dst_offset, cos_sim, mean_err, max_err);
        if (cos_sim < 0.9990 || mean_err > 0.03) {
            std::fprintf(stderr, "FAILED accuracy check on %s!\n", name);
            std::exit(1);
        }
    };

    check_aud("Audio 0", plan.audio_items[0], ref0);
    check_aud("Audio 1", plan.audio_items[1], ref1);
    std::printf("  PASS! Multi-audio packed Conformer Tower matches FP32 reference.\n");
}

void benchmark_full_scale_audio_tower() {
    std::printf("\n[Test 2] Full-Scale AudioTower Benchmark (gemma4a: 12L Conformer, D=1024, FF=4096, 8H x 128d)...\n");

    eg2::ModelConfig cfg; // Full 300M Conformer defaults
    const int F0 = cfg.audio_mel_bins;
    const int C0 = cfg.audio_conv_ch0;
    const int C1 = cfg.audio_conv_ch1;
    const int F2 = ((F0 + 1) / 2 + 1) / 2;
    const int D  = cfg.audio_hidden_size;
    const int D_ff = cfg.audio_intermediate_dim;
    const int H  = cfg.audio_num_heads;
    const int dh = cfg.audio_head_dim;
    const int R  = cfg.audio_context_left + 1;

    GpuAudioWeightStore store;
    auto alloc_const = [&](size_t n, float v) {
        std::vector<float> h(n, v);
        return store.upload(h);
    };

    store.view.sscp_conv0_w       = alloc_const(static_cast<size_t>(C0) * 9, 0.01f);
    store.view.sscp_conv0_b       = alloc_const(C0, 0.0f);
    store.view.sscp_norm0_w       = alloc_const(C0, 1.0f);
    store.view.sscp_conv1_w       = alloc_const(static_cast<size_t>(C1) * 9 * C0, 0.01f);
    store.view.sscp_conv1_b       = alloc_const(C1, 0.0f);
    store.view.sscp_norm1_w       = alloc_const(C1, 1.0f);
    store.view.sscp_inp_proj_w    = alloc_const(static_cast<size_t>(D) * F2 * C1, 0.01f);
    store.view.sscp_inp_proj_b    = alloc_const(D, 0.0f);
    store.view.audio_out_proj_w   = alloc_const(static_cast<size_t>(cfg.audio_out_proj_dim) * D, 0.01f);
    store.view.audio_out_proj_b   = alloc_const(cfg.audio_out_proj_dim, 0.0f);
    store.view.mm_soft_emb_norm_w = alloc_const(cfg.audio_out_proj_dim, 1.0f);
    store.view.mm_input_proj_w    = alloc_const(static_cast<size_t>(cfg.hidden_size) * cfg.audio_out_proj_dim, 0.01f);

    store.view.layers.resize(cfg.audio_num_layers);
    for (int l = 0; l < cfg.audio_num_layers; ++l) {
        auto& gwl = store.view.layers[l];
        gwl.ff1_norm_w       = alloc_const(D, 1.0f);
        gwl.ff1_up_w         = alloc_const(static_cast<size_t>(D_ff) * D, 0.01f);
        gwl.ff1_down_w       = alloc_const(static_cast<size_t>(D) * D_ff, 0.01f);
        gwl.ff1_post_norm_w  = alloc_const(D, 1.0f);
        gwl.attn_pre_norm_w  = alloc_const(D, 1.0f);
        gwl.qkv_w            = alloc_const(static_cast<size_t>(3 * D) * D, 0.01f);
        gwl.per_dim_q_scale  = alloc_const(dh, 1.0f);
        gwl.per_dim_k_scale  = alloc_const(dh, 1.0f);
        gwl.rpe_proj_tbl     = alloc_const(static_cast<size_t>(H) * R * dh, 0.01f);
        gwl.o_w              = alloc_const(static_cast<size_t>(D) * D, 0.01f);
        gwl.o_b              = alloc_const(D, 0.0f);
        gwl.attn_post_norm_w = alloc_const(D, 1.0f);
        gwl.conv_pre_norm_w  = alloc_const(D, 1.0f);
        gwl.conv_pw1_w       = alloc_const(static_cast<size_t>(2 * D) * D, 0.01f);
        gwl.conv_dw_w        = alloc_const(static_cast<size_t>(D) * cfg.audio_conv_kernel, 0.1f);
        gwl.conv_dw_b        = alloc_const(D, 0.0f);
        gwl.conv_norm_w      = alloc_const(D, 1.0f);
        gwl.conv_pw2_w       = alloc_const(static_cast<size_t>(D) * D, 0.01f);
        gwl.ff2_norm_w       = alloc_const(D, 1.0f);
        gwl.ff2_up_w         = alloc_const(static_cast<size_t>(D_ff) * D, 0.01f);
        gwl.ff2_down_w       = alloc_const(static_cast<size_t>(D) * D_ff, 0.01f);
        gwl.ff2_post_norm_w  = alloc_const(D, 1.0f);
        gwl.layer_out_norm_w = alloc_const(D, 1.0f);
    }

    eg2::StreamPool   streams;
    eg2::CublasLtGemm gemm;
    eg2::GpuArena     arena(256 * 1024 * 1024);
    eg2::AudioTower   audio(cfg, store.view, gemm);

    // Up to 4 x 10s (1000 frames) or 1 x 30s (3000 frames)
    constexpr int kMaxFrames = 4000;
    float* d_mel = nullptr;
    EG2_CUDA_CHECK(cudaMalloc(&d_mel, static_cast<size_t>(kMaxFrames) * F0 * sizeof(float)));
    EG2_CUDA_CHECK(cudaMemset(d_mel, 0, static_cast<size_t>(kMaxFrames) * F0 * sizeof(float)));

    eg2::bf16* d_backbone_inp = nullptr;
    EG2_CUDA_CHECK(cudaMalloc(&d_backbone_inp, static_cast<size_t>(1024) * cfg.hidden_size * sizeof(eg2::bf16)));

    cudaEvent_t t0, t1;
    EG2_CUDA_CHECK(cudaEventCreate(&t0));
    EG2_CUDA_CHECK(cudaEventCreate(&t1));

    struct Case { const char* label; int batch; int frames; };
    const Case cases[] = {
        {"1 x 10s (1000 frames ->  250 tok)", 1, 1000},
        {"1 x 30s (3000 frames ->  750 tok)", 1, 3000},
        {"4 x 10s (4000 frames -> 1000 tok)", 4, 1000},
    };

    for (const auto& c : cases) {
        std::vector<eg2::AudioItemDesc> items(c.batch);
        const int out_tok = cfg.audio_output_tokens(c.frames);
        for (int b = 0; b < c.batch; ++b) {
            items[b].dev_mel_ptr    = d_mel + static_cast<size_t>(b) * c.frames * F0;
            items[b].mel_frames     = c.frames;
            items[b].mel_bins       = F0;
            items[b].dst_offset     = b * out_tok;
            items[b].num_out_tokens = out_tok;
        }

        for (int w = 0; w < 3; ++w) {
            audio.forward(items, d_backbone_inp, arena, streams.audio());
        }
        EG2_CUDA_CHECK(cudaStreamSynchronize(streams.audio()));

        constexpr int kIters = 20;
        EG2_CUDA_CHECK(cudaEventRecord(t0, streams.audio()));
        for (int it = 0; it < kIters; ++it) {
            audio.forward(items, d_backbone_inp, arena, streams.audio());
        }
        EG2_CUDA_CHECK(cudaEventRecord(t1, streams.audio()));
        EG2_CUDA_CHECK(cudaEventSynchronize(t1));

        float ms = 0.0f;
        EG2_CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
        const double ms_per_batch = ms / kIters;
        const double audio_sec    = c.batch * (c.frames / 100.0); // 10ms/frame -> 100 frames/s
        const double rtfx         = audio_sec / (ms_per_batch * 1e-3);
        std::printf("  %s | %6.2f ms/batch | %6.0fx realtime | arena peak = %.1f MB\n",
                    c.label, ms_per_batch, rtfx, arena.peak_bytes() / (1024.0 * 1024.0));
    }

    // Standalone micro-benchmark of the 19.8 KB SMEM FusedChunkedRPEAttention kernel!
    {
        constexpr int kPos = 250; // 10s audio
        eg2::bf16* d_qkv = nullptr;
        eg2::bf16* d_out = nullptr;
        int32_t*   d_cu  = nullptr;
        EG2_CUDA_CHECK(cudaMalloc(&d_qkv, static_cast<size_t>(kPos) * 3 * D * sizeof(eg2::bf16)));
        EG2_CUDA_CHECK(cudaMalloc(&d_out, static_cast<size_t>(kPos) * D * sizeof(eg2::bf16)));
        EG2_CUDA_CHECK(cudaMalloc(&d_cu, 2 * sizeof(int32_t)));
        int32_t h_cu[2] = {0, kPos};
        EG2_CUDA_CHECK(cudaMemcpy(d_cu, h_cu, sizeof(h_cu), cudaMemcpyHostToDevice));
        EG2_CUDA_CHECK(cudaMemset(d_qkv, 0, static_cast<size_t>(kPos) * 3 * D * sizeof(eg2::bf16)));

        const auto& lw = store.view.layers[0];
        for (int w = 0; w < 10; ++w) {
            eg2::launch_audio_chunked_rpe_attn(
                d_qkv, lw.per_dim_q_scale, lw.per_dim_k_scale, lw.rpe_proj_tbl,
                d_cu, d_out, 1, kPos, H, dh, 12, 12, 50.0f,
                eg2::ClampRange::none(), eg2::ClampRange::none(),
                eg2::ClampRange::none(), eg2::ClampRange::none(), streams.audio());
        }
        EG2_CUDA_CHECK(cudaStreamSynchronize(streams.audio()));

        constexpr int kIters = 200;
        EG2_CUDA_CHECK(cudaEventRecord(t0, streams.audio()));
        for (int it = 0; it < kIters; ++it) {
            eg2::launch_audio_chunked_rpe_attn(
                d_qkv, lw.per_dim_q_scale, lw.per_dim_k_scale, lw.rpe_proj_tbl,
                d_cu, d_out, 1, kPos, H, dh, 12, 12, 50.0f,
                eg2::ClampRange::none(), eg2::ClampRange::none(),
                eg2::ClampRange::none(), eg2::ClampRange::none(), streams.audio());
        }
        EG2_CUDA_CHECK(cudaEventRecord(t1, streams.audio()));
        EG2_CUDA_CHECK(cudaEventSynchronize(t1));
        float ms = 0.0f;
        EG2_CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
        std::printf("\n  [Microbench] FusedChunkedRPEAttention (250 frames, 8H x 128d, 19.8KB SMEM): %.2f us/layer (%.2f ms for all 12L)\n",
                    (ms * 1000.0) / kIters, (ms * 12.0) / kIters);

        EG2_CUDA_CHECK(cudaFree(d_qkv));
        EG2_CUDA_CHECK(cudaFree(d_out));
        EG2_CUDA_CHECK(cudaFree(d_cu));
    }

    EG2_CUDA_CHECK(cudaEventDestroy(t0));
    EG2_CUDA_CHECK(cudaEventDestroy(t1));
    EG2_CUDA_CHECK(cudaFree(d_backbone_inp));
    EG2_CUDA_CHECK(cudaFree(d_mel));
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::setvbuf(stderr, nullptr, _IONBF, 0);
    try {
        cudaDeviceProp prop{};
        EG2_CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
        std::printf("=== eg2-cuda AudioTower Verification & Benchmark ===\n");
        std::printf("GPU: %s (sm_%d%d, %d SMs)\n\n",
                    prop.name, prop.major, prop.minor, prop.multiProcessorCount);

        test_audio_accuracy_varlen();
        benchmark_full_scale_audio_tower();

        std::printf("\nAll AudioTower checks PASSED!\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Exception: %s\n", e.what());
        return 1;
    }
}
