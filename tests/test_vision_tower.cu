#include "eg2/common.hpp"
#include "eg2/frontend/vision_tower.hpp"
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
            if (w != nullptr) {
                v *= (*w)[d];
            }
            y[static_cast<size_t>(r) * dim + d] = v;
        }
    }
}

void rope_2d_neox_cpu(std::vector<float>& vec, int tokens, int heads, int head_dim,
                      const std::vector<int>& pos_x, const std::vector<int>& pos_y, float theta) {
    const int d_half  = head_dim / 2;
    const int quarter = head_dim / 4;
    for (int t = 0; t < tokens; ++t) {
        for (int h = 0; h < heads; ++h) {
            float* ptr = &vec[(static_cast<size_t>(t) * heads + h) * head_dim];
            for (int i = 0; i < quarter; ++i) {
                float inv_freq = std::pow(theta, -2.0f * i / static_cast<float>(d_half));
                // X half
                float ax = pos_x[t] * inv_freq;
                float cx = std::cos(ax), sx = std::sin(ax);
                float x0 = ptr[i], x1 = ptr[i + quarter];
                ptr[i]           = x0 * cx - x1 * sx;
                ptr[i + quarter] = x0 * sx + x1 * cx;
                // Y half
                float ay = pos_y[t] * inv_freq;
                float cy = std::cos(ay), sy = std::sin(ay);
                float y0 = ptr[d_half + i], y1 = ptr[d_half + i + quarter];
                ptr[d_half + i]           = y0 * cy - y1 * sy;
                ptr[d_half + i + quarter] = y0 * sy + y1 * cy;
            }
        }
    }
}

struct HostVisionLayer {
    std::vector<float> ln_1, qkv, q_norm, k_norm, o, attn_post;
    std::vector<float> ln_2, gate_up, down, ff_post;
};

struct HostVisionWeights {
    std::vector<float> patch_proj, pos_x, pos_y, std_bias, std_scale, mm_proj;
    std::vector<HostVisionLayer> layers;
};

// Allocates BF16 copies of host weights on GPU and populates eg2::VisionWeights.
struct GpuVisionWeightStore {
    std::vector<eg2::bf16*> allocs;
    eg2::VisionWeights      view;

    ~GpuVisionWeightStore() {
        for (auto* p : allocs) {
            cudaFree(p);
        }
    }

    eg2::bf16* upload(std::vector<float>& src) {
        std::vector<eg2::bf16> h(src.size());
        for (size_t i = 0; i < src.size(); ++i) {
            h[i]   = __float2bfloat16_rn(src[i]);
            src[i] = __bfloat162float(h[i]); // Sync CPU ref weights to exact GPU BF16 weights
        }
        eg2::bf16* d = nullptr;
        EG2_CUDA_CHECK(cudaMalloc(&d, h.size() * sizeof(eg2::bf16)));
        EG2_CUDA_CHECK(cudaMemcpy(d, h.data(), h.size() * sizeof(eg2::bf16), cudaMemcpyHostToDevice));
        allocs.push_back(d);
        return d;
    }
};

std::vector<float> run_vision_cpu_ref(
    const eg2::ModelConfig& cfg,
    const HostVisionWeights& hw,
    const eg2::VisionWeights& clamps_src,
    const uint8_t* rgb,
    int height,
    int width) {

    const int P = cfg.vision_patch_size;
    const int n_rows = height / P;
    const int n_cols = width / P;
    const int N = n_rows * n_cols;
    const int patch_dim = P * P * 3;
    const int D = cfg.vision_hidden_size;
    const int D_ff = cfg.vision_intermediate_dim;
    const int H_q = cfg.vision_num_heads;
    const int H_kv = cfg.vision_num_kv_heads;
    const int d_h = cfg.vision_head_dim;
    const float eps = cfg.vision_rms_norm_eps;

    // 1. Patch extract + normalize
    std::vector<float> patches(static_cast<size_t>(N) * patch_dim);
    std::vector<int> pos_x(N), pos_y(N);
    for (int py = 0; py < n_rows; ++py) {
        for (int px = 0; px < n_cols; ++px) {
            int p = py * n_cols + px;
            pos_x[p] = px;
            pos_y[p] = py;
            for (int ky = 0; ky < P; ++ky) {
                for (int kx = 0; kx < P; ++kx) {
                    for (int c = 0; c < 3; ++c) {
                        uint8_t u = rgb[((py * P + ky) * width + (px * P + kx)) * 3 + c];
                        patches[static_cast<size_t>(p) * patch_dim + (ky * P + kx) * 3 + c] =
                            (2.0f / 255.0f) * static_cast<float>(u) - 1.0f;
                    }
                }
            }
        }
    }

    // 2. Patch proj + 2D pos embd
    std::vector<float> x;
    matmul_nt_cpu(patches, hw.patch_proj, x, N, D, patch_dim);
    for (int p = 0; p < N; ++p) {
        for (int d = 0; d < D; ++d) {
            x[static_cast<size_t>(p) * D + d] +=
                hw.pos_x[static_cast<size_t>(pos_x[p]) * D + d] +
                hw.pos_y[static_cast<size_t>(pos_y[p]) * D + d];
        }
    }

    // 3. ViT layers
    for (size_t l = 0; l < hw.layers.size(); ++l) {
        const auto& lw = hw.layers[l];
        const auto& cl = clamps_src.layers[l];

        std::vector<float> h;
        rmsnorm_cpu(x, &lw.ln_1, h, N, D, eps);
        for (float& v : h) v = clamp_cpu(v, cl.qkv_in_clamp);

        const int qkv_dim = (H_q + 2 * H_kv) * d_h;
        std::vector<float> qkv;
        matmul_nt_cpu(h, lw.qkv, qkv, N, qkv_dim, D);

        std::vector<float> Q(static_cast<size_t>(N) * H_q * d_h);
        std::vector<float> K(static_cast<size_t>(N) * H_kv * d_h);
        std::vector<float> V(static_cast<size_t>(N) * H_kv * d_h);
        for (int t = 0; t < N; ++t) {
            const float* src = &qkv[static_cast<size_t>(t) * qkv_dim];
            for (int i = 0; i < H_q * d_h; ++i)
                Q[static_cast<size_t>(t) * H_q * d_h + i] = clamp_cpu(src[i], cl.q_out_clamp);
            for (int i = 0; i < H_kv * d_h; ++i)
                K[static_cast<size_t>(t) * H_kv * d_h + i] = clamp_cpu(src[H_q * d_h + i], cl.k_out_clamp);
            for (int i = 0; i < H_kv * d_h; ++i)
                V[static_cast<size_t>(t) * H_kv * d_h + i] = clamp_cpu(src[(H_q + H_kv) * d_h + i], cl.v_out_clamp);
        }

        rmsnorm_cpu(Q, &lw.q_norm, Q, N * H_q, d_h, eps);
        rmsnorm_cpu(K, &lw.k_norm, K, N * H_kv, d_h, eps);
        rmsnorm_cpu(V, nullptr,    V, N * H_kv, d_h, eps);

        rope_2d_neox_cpu(Q, N, H_q, d_h, pos_x, pos_y, cfg.vision_rope_theta);
        rope_2d_neox_cpu(K, N, H_kv, d_h, pos_x, pos_y, cfg.vision_rope_theta);

        // Full bidirectional attention (scale = 1.0)
        std::vector<float> attn_out(static_cast<size_t>(N) * H_q * d_h, 0.0f);
        const int gqa = H_q / H_kv;
        for (int hq = 0; hq < H_q; ++hq) {
            const int hkv = hq / gqa;
            for (int qi = 0; qi < N; ++qi) {
                std::vector<float> s(N);
                float smax = -1e30f;
                for (int kj = 0; kj < N; ++kj) {
                    double dot = 0.0;
                    for (int d = 0; d < d_h; ++d) {
                        dot += Q[(static_cast<size_t>(qi) * H_q + hq) * d_h + d] *
                               K[(static_cast<size_t>(kj) * H_kv + hkv) * d_h + d];
                    }
                    s[kj] = static_cast<float>(dot);
                    smax = std::max(smax, s[kj]);
                }
                double sum = 0.0;
                for (int kj = 0; kj < N; ++kj) {
                    s[kj] = std::exp(s[kj] - smax);
                    sum += s[kj];
                }
                for (int d = 0; d < d_h; ++d) {
                    double acc = 0.0;
                    for (int kj = 0; kj < N; ++kj) {
                        acc += (s[kj] / sum) * V[(static_cast<size_t>(kj) * H_kv + hkv) * d_h + d];
                    }
                    attn_out[(static_cast<size_t>(qi) * H_q + hq) * d_h + d] =
                        clamp_cpu(static_cast<float>(acc), cl.o_in_clamp);
                }
            }
        }

        std::vector<float> o_out;
        matmul_nt_cpu(attn_out, lw.o, o_out, N, D, H_q * d_h);
        for (float& v : o_out) v = clamp_cpu(v, cl.o_out_clamp);
        rmsnorm_cpu(o_out, &lw.attn_post, o_out, N, D, eps);
        for (size_t i = 0; i < x.size(); ++i) x[i] += o_out[i];

        // FFN
        rmsnorm_cpu(x, &lw.ln_2, h, N, D, eps);
        for (float& v : h) v = clamp_cpu(v, cl.gate_up_in_clamp);
        std::vector<float> gu;
        matmul_nt_cpu(h, lw.gate_up, gu, N, 2 * D_ff, D);
        std::vector<float> mid(static_cast<size_t>(N) * D_ff);
        for (int t = 0; t < N; ++t) {
            for (int c = 0; c < D_ff; ++c) {
                float g = clamp_cpu(gu[static_cast<size_t>(t) * (2 * D_ff) + c], cl.gate_out_clamp);
                float u = clamp_cpu(gu[static_cast<size_t>(t) * (2 * D_ff) + D_ff + c], cl.up_out_clamp);
                mid[static_cast<size_t>(t) * D_ff + c] = clamp_cpu(gelu_tanh_cpu(g) * u, cl.down_in_clamp);
            }
        }
        std::vector<float> down_out;
        matmul_nt_cpu(mid, lw.down, down_out, N, D, D_ff);
        for (float& v : down_out) v = clamp_cpu(v, cl.down_out_clamp);
        rmsnorm_cpu(down_out, &lw.ff_post, down_out, N, D, eps);
        for (size_t i = 0; i < x.size(); ++i) x[i] += down_out[i];
    }

    // 4. Exit: 2D AvgPool -> *sqrt(D) -> (x - std_bias)*std_scale -> RMSNorm -> mm_input_proj
    const int K = cfg.vision_pool_kernel;
    const int oy_n = n_rows / K;
    const int ox_n = n_cols / K;
    const int out_tok = oy_n * ox_n;
    const float sqrt_d = std::sqrt(static_cast<float>(D));

    std::vector<float> pooled(static_cast<size_t>(out_tok) * D, 0.0f);
    for (int oy = 0; oy < oy_n; ++oy) {
        for (int ox = 0; ox < ox_n; ++ox) {
            int ot = oy * ox_n + ox;
            for (int d = 0; d < D; ++d) {
                double sum = 0.0;
                for (int ky = 0; ky < K; ++ky) {
                    for (int kx = 0; kx < K; ++kx) {
                        int p = (oy * K + ky) * n_cols + (ox * K + kx);
                        sum += x[static_cast<size_t>(p) * D + d];
                    }
                }
                float v = static_cast<float>(sum / (K * K)) * sqrt_d;
                v = (v - hw.std_bias[d]) * hw.std_scale[d];
                pooled[static_cast<size_t>(ot) * D + d] = v;
            }
        }
    }
    rmsnorm_cpu(pooled, nullptr, pooled, out_tok, D, eps);
    for (float& v : pooled) v = clamp_cpu(v, clamps_src.mm_proj_in_clamp);

    std::vector<float> final_out;
    matmul_nt_cpu(pooled, hw.mm_proj, final_out, out_tok, cfg.hidden_size, D);
    for (float& v : final_out) v = clamp_cpu(v, clamps_src.mm_proj_out_clamp);
    return final_out;
}

void test_vision_accuracy_multires() {
    std::printf("[Test 1] Multi-Resolution Variable-Length VisionTower vs FP32 CPU Reference...\n");

    eg2::ModelConfig cfg;
    cfg.hidden_size             = 512;
    cfg.vision_hidden_size      = 256;
    cfg.vision_intermediate_dim = 512;
    cfg.vision_num_layers       = 2;
    cfg.vision_num_heads        = 4;
    cfg.vision_num_kv_heads     = 2; // Exercise GQA too!
    cfg.vision_head_dim         = 64;
    cfg.vision_patch_size       = 16;
    cfg.vision_pool_kernel      = 3;
    cfg.vision_pos_table_size   = 64;
    cfg.vision_rope_theta       = 100.0f;

    std::mt19937 rng(2026);
    auto rand_vec = [&](size_t n, float std_dev) {
        std::normal_distribution<float> nd(0.0f, std_dev);
        std::vector<float> v(n);
        for (auto& x : v) x = nd(rng);
        return v;
    };
    auto rand_norm_w = [&](size_t n) {
        std::uniform_real_distribution<float> ud(0.8f, 1.2f);
        std::vector<float> v(n);
        for (auto& x : v) x = ud(rng);
        return v;
    };

    const int P = cfg.vision_patch_size;
    const int D = cfg.vision_hidden_size;
    const int D_ff = cfg.vision_intermediate_dim;
    const int qkv_dim = (cfg.vision_num_heads + 2 * cfg.vision_num_kv_heads) * cfg.vision_head_dim;

    HostVisionWeights hw;
    hw.patch_proj = rand_vec(static_cast<size_t>(D) * P * P * 3, 0.04f);
    hw.pos_x      = rand_vec(static_cast<size_t>(cfg.vision_pos_table_size) * D, 0.1f);
    hw.pos_y      = rand_vec(static_cast<size_t>(cfg.vision_pos_table_size) * D, 0.1f);
    hw.std_bias   = rand_vec(D, 0.05f);
    hw.std_scale  = rand_norm_w(D);
    hw.mm_proj    = rand_vec(static_cast<size_t>(cfg.hidden_size) * D, 0.05f);

    GpuVisionWeightStore store;
    store.view.patch_proj_w      = store.upload(hw.patch_proj);
    store.view.pos_tbl_x         = store.upload(hw.pos_x);
    store.view.pos_tbl_y         = store.upload(hw.pos_y);
    store.view.std_bias          = store.upload(hw.std_bias);
    store.view.std_scale         = store.upload(hw.std_scale);
    store.view.mm_input_proj_w   = store.upload(hw.mm_proj);
    store.view.mm_proj_in_clamp  = eg2::ClampRange::make(-6.0f, 6.0f);
    store.view.mm_proj_out_clamp = eg2::ClampRange::make(-8.0f, 8.0f);

    hw.layers.resize(cfg.vision_num_layers);
    store.view.layers.resize(cfg.vision_num_layers);
    for (int l = 0; l < cfg.vision_num_layers; ++l) {
        auto& hwl = hw.layers[l];
        auto& gwl = store.view.layers[l];
        hwl.ln_1      = rand_norm_w(D);
        hwl.qkv       = rand_vec(static_cast<size_t>(qkv_dim) * D, 0.05f);
        hwl.q_norm    = rand_norm_w(cfg.vision_head_dim);
        hwl.k_norm    = rand_norm_w(cfg.vision_head_dim);
        hwl.o         = rand_vec(static_cast<size_t>(D) * cfg.vision_num_heads * cfg.vision_head_dim, 0.05f);
        hwl.attn_post = rand_norm_w(D);
        hwl.ln_2      = rand_norm_w(D);
        hwl.gate_up   = rand_vec(static_cast<size_t>(2 * D_ff) * D, 0.05f);
        hwl.down      = rand_vec(static_cast<size_t>(D) * D_ff, 0.05f);
        hwl.ff_post   = rand_norm_w(D);

        gwl.ln_1_w           = store.upload(hwl.ln_1);
        gwl.qkv_w            = store.upload(hwl.qkv);
        gwl.q_norm           = store.upload(hwl.q_norm);
        gwl.k_norm           = store.upload(hwl.k_norm);
        gwl.o_w              = store.upload(hwl.o);
        gwl.attn_post_norm_w = store.upload(hwl.attn_post);
        gwl.ln_2_w           = store.upload(hwl.ln_2);
        gwl.gate_up_w        = store.upload(hwl.gate_up);
        gwl.down_w           = store.upload(hwl.down);
        gwl.ff_post_norm_w   = store.upload(hwl.ff_post);

        // Enable ClippableLinear bounds on every linear layer
        gwl.qkv_in_clamp     = eg2::ClampRange::make(-4.0f, 4.0f);
        gwl.q_out_clamp      = eg2::ClampRange::make(-5.0f, 5.0f);
        gwl.k_out_clamp      = eg2::ClampRange::make(-5.0f, 5.0f);
        gwl.v_out_clamp      = eg2::ClampRange::make(-5.0f, 5.0f);
        gwl.o_in_clamp       = eg2::ClampRange::make(-4.0f, 4.0f);
        gwl.o_out_clamp      = eg2::ClampRange::make(-6.0f, 6.0f);
        gwl.gate_up_in_clamp = eg2::ClampRange::make(-4.0f, 4.0f);
        gwl.gate_out_clamp   = eg2::ClampRange::make(-5.0f, 5.0f);
        gwl.up_out_clamp     = eg2::ClampRange::make(-5.0f, 5.0f);
        gwl.down_in_clamp    = eg2::ClampRange::make(-4.0f, 4.0f);
        gwl.down_out_clamp   = eg2::ClampRange::make(-6.0f, 6.0f);
    }

    // Two DIFFERENT resolution images in one packed multimodal batch:
    // Image 0: 96x96  -> 6x6 = 36 patches -> 2x2 = 4 tokens
    // Image 1: 144x96 -> 9x6 = 54 patches -> 3x2 = 6 tokens
    std::uniform_int_distribution<int> pix_dist(0, 255);
    std::vector<uint8_t> img0(96 * 96 * 3), img1(144 * 96 * 3);
    for (auto& b : img0) b = static_cast<uint8_t>(pix_dist(rng));
    for (auto& b : img1) b = static_cast<uint8_t>(pix_dist(rng));

    std::vector<int32_t> txt = {1, 2, 3};
    std::vector<eg2::MultimodalRequest> batch(2);
    batch[0].chunks = {
        eg2::InputChunk::make_text(txt.data(), 3),
        eg2::InputChunk::make_image(img0.data(), 96, 96, true),
    };
    batch[1].chunks = {
        eg2::InputChunk::make_image(img1.data(), 144, 96, true),
        eg2::InputChunk::make_text(txt.data(), 2),
    };

    eg2::StreamPool     streams;
    eg2::PingPongBuffer ping_pong(4 * 1024 * 1024);
    eg2::GpuArena       arena(32 * 1024 * 1024);
    eg2::CublasLtGemm   gemm;
    eg2::InputPlanner   planner(cfg);
    eg2::VisionTower    vision(cfg, store.view, gemm);

    auto& slot = ping_pong.acquire_next_slot();
    auto  plan = planner.plan_and_pack(batch, slot);
    slot.submit_h2d(streams.copy_h2d());

    eg2::GpuArena::Scope scope(arena);
    eg2::bf16* d_backbone_inp = arena.alloc<eg2::bf16>(static_cast<size_t>(plan.total_tokens) * cfg.hidden_size);
    EG2_CUDA_CHECK(cudaMemsetAsync(d_backbone_inp, 0,
                                   static_cast<size_t>(plan.total_tokens) * cfg.hidden_size * sizeof(eg2::bf16),
                                   streams.vision()));

    slot.wait_h2d_on(streams.vision());
    vision.forward(plan.vision_items, d_backbone_inp, arena, streams.vision());
    slot.record_vision_done(streams.vision());
    streams.sync_all();

    std::vector<eg2::bf16> h_out(static_cast<size_t>(plan.total_tokens) * cfg.hidden_size);
    EG2_CUDA_CHECK(cudaMemcpy(h_out.data(), d_backbone_inp,
                              h_out.size() * sizeof(eg2::bf16), cudaMemcpyDeviceToHost));

    // Compare both variable-resolution images against FP32 CPU reference
    const std::vector<float> ref0 = run_vision_cpu_ref(cfg, hw, store.view, img0.data(), 96, 96);
    const std::vector<float> ref1 = run_vision_cpu_ref(cfg, hw, store.view, img1.data(), 144, 96);

    auto check_img = [&](const char* name, const eg2::VisionItemDesc& item, const std::vector<float>& ref) {
        double dot = 0.0, n_gpu = 0.0, n_ref = 0.0, max_err = 0.0, mean_err = 0.0;
        const size_t elems = static_cast<size_t>(item.num_out_tokens) * cfg.hidden_size;
        for (size_t i = 0; i < elems; ++i) {
            float g = __bfloat162float(h_out[static_cast<size_t>(item.dst_offset) * cfg.hidden_size + i]);
            float r = ref[i];
            dot   += static_cast<double>(g) * r;
            n_gpu += static_cast<double>(g) * g;
            n_ref += static_cast<double>(r) * r;
            const double e = std::abs(static_cast<double>(g - r));
            max_err   = std::max(max_err, e);
            mean_err += e;
        }
        mean_err /= static_cast<double>(elems);
        double cos_sim = dot / (std::sqrt(n_gpu) * std::sqrt(n_ref) + 1e-12);
        std::printf("  %s (%dx%d -> %d tok @ dst=%d): cosine = %.6f, mean_abs_err = %.5f, max_abs_err = %.5f\n",
                    name, item.height, item.width, item.num_out_tokens, item.dst_offset, cos_sim, mean_err, max_err);
        if (cos_sim < 0.9990 || mean_err > 0.03) {
            std::fprintf(stderr, "FAILED accuracy check on %s!\n", name);
            std::exit(1);
        }
    };

    check_img("Image 0", plan.vision_items[0], ref0);
    check_img("Image 1", plan.vision_items[1], ref1);
    std::printf("  PASS! Multi-res packed VisionTower matches FP32 reference.\n");
}

void benchmark_full_scale_vision_tower() {
    std::printf("\n[Test 2] Full-Scale VisionTower Benchmark (gemma4v: 12L, D=768, FF=3072, 12H x 64d, 480x480)...\n");

    eg2::ModelConfig cfg; // default full-scale: 12L, D=768, FF=3072, 12H x 64d, patch=16, pool=3x3 -> 100 tok/img
    const int P = cfg.vision_patch_size;
    const int D = cfg.vision_hidden_size;
    const int D_ff = cfg.vision_intermediate_dim;
    const int qkv_dim = (cfg.vision_num_heads + 2 * cfg.vision_num_kv_heads) * cfg.vision_head_dim;

    GpuVisionWeightStore store;
    auto alloc_zero_or_small = [&](size_t count, float val) {
        std::vector<float> h(count, val);
        return store.upload(h);
    };

    store.view.patch_proj_w    = alloc_zero_or_small(static_cast<size_t>(D) * P * P * 3, 0.01f);
    store.view.pos_tbl_x       = alloc_zero_or_small(static_cast<size_t>(cfg.vision_pos_table_size) * D, 0.01f);
    store.view.pos_tbl_y       = alloc_zero_or_small(static_cast<size_t>(cfg.vision_pos_table_size) * D, 0.01f);
    store.view.std_bias        = alloc_zero_or_small(D, 0.0f);
    store.view.std_scale       = alloc_zero_or_small(D, 1.0f);
    store.view.mm_input_proj_w = alloc_zero_or_small(static_cast<size_t>(cfg.hidden_size) * D, 0.01f);

    store.view.layers.resize(cfg.vision_num_layers);
    for (int l = 0; l < cfg.vision_num_layers; ++l) {
        auto& gwl = store.view.layers[l];
        gwl.ln_1_w           = alloc_zero_or_small(D, 1.0f);
        gwl.qkv_w            = alloc_zero_or_small(static_cast<size_t>(qkv_dim) * D, 0.01f);
        gwl.q_norm           = alloc_zero_or_small(cfg.vision_head_dim, 1.0f);
        gwl.k_norm           = alloc_zero_or_small(cfg.vision_head_dim, 1.0f);
        gwl.o_w              = alloc_zero_or_small(static_cast<size_t>(D) * cfg.vision_num_heads * cfg.vision_head_dim, 0.01f);
        gwl.attn_post_norm_w = alloc_zero_or_small(D, 1.0f);
        gwl.ln_2_w           = alloc_zero_or_small(D, 1.0f);
        gwl.gate_up_w        = alloc_zero_or_small(static_cast<size_t>(2 * D_ff) * D, 0.01f);
        gwl.down_w           = alloc_zero_or_small(static_cast<size_t>(D) * D_ff, 0.01f);
        gwl.ff_post_norm_w   = alloc_zero_or_small(D, 1.0f);
    }

    eg2::StreamPool   streams;
    eg2::CublasLtGemm gemm;
    eg2::GpuArena     arena(256 * 1024 * 1024); // 256 MB workspace
    eg2::VisionTower  vision(cfg, store.view, gemm);

    constexpr int kH = 480, kW = 480;
    const size_t img_bytes = static_cast<size_t>(kH) * kW * 3;
    uint8_t* d_rgb = nullptr;
    EG2_CUDA_CHECK(cudaMalloc(&d_rgb, img_bytes * 8));
    EG2_CUDA_CHECK(cudaMemset(d_rgb, 128, img_bytes * 8));

    eg2::bf16* d_backbone_inp = nullptr;
    EG2_CUDA_CHECK(cudaMalloc(&d_backbone_inp, static_cast<size_t>(8 * 100) * cfg.hidden_size * sizeof(eg2::bf16)));

    cudaEvent_t t0, t1;
    EG2_CUDA_CHECK(cudaEventCreate(&t0));
    EG2_CUDA_CHECK(cudaEventCreate(&t1));

    const int batches[] = {1, 4, 8};
    for (int B : batches) {
        std::vector<eg2::VisionItemDesc> items(B);
        for (int b = 0; b < B; ++b) {
            items[b].dev_rgb_ptr    = d_rgb + b * img_bytes;
            items[b].height         = kH;
            items[b].width          = kW;
            items[b].dst_offset     = b * 100;
            items[b].num_out_tokens = 100;
        }

        // Warmup
        for (int w = 0; w < 3; ++w) {
            vision.forward(items, d_backbone_inp, arena, streams.vision());
        }
        EG2_CUDA_CHECK(cudaStreamSynchronize(streams.vision()));

        constexpr int kIters = 20;
        EG2_CUDA_CHECK(cudaEventRecord(t0, streams.vision()));
        for (int it = 0; it < kIters; ++it) {
            vision.forward(items, d_backbone_inp, arena, streams.vision());
        }
        EG2_CUDA_CHECK(cudaEventRecord(t1, streams.vision()));
        EG2_CUDA_CHECK(cudaEventSynchronize(t1));

        float ms = 0.0f;
        EG2_CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
        const double ms_per_batch = ms / kIters;
        const double imgs_per_sec = (B * 1000.0) / ms_per_batch;
        std::printf("  Batch=%d (%4d patches -> %3d tok) | %6.2f ms/batch | %6.1f img/s | arena peak = %.1f MB\n",
                    B, B * 900, B * 100, ms_per_batch, imgs_per_sec,
                    arena.peak_bytes() / (1024.0 * 1024.0));
    }

    EG2_CUDA_CHECK(cudaEventDestroy(t0));
    EG2_CUDA_CHECK(cudaEventDestroy(t1));
    EG2_CUDA_CHECK(cudaFree(d_backbone_inp));
    EG2_CUDA_CHECK(cudaFree(d_rgb));
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::setvbuf(stderr, nullptr, _IONBF, 0);
    try {
        cudaDeviceProp prop{};
        EG2_CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
        std::printf("=== eg2-cuda VisionTower Verification & Benchmark ===\n");
        std::printf("GPU: %s (sm_%d%d, %d SMs)\n\n",
                    prop.name, prop.major, prop.minor, prop.multiProcessorCount);

        test_vision_accuracy_multires();
        benchmark_full_scale_vision_tower();

        std::printf("\nAll VisionTower checks PASSED!\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Exception: %s\n", e.what());
        return 1;
    }
}
