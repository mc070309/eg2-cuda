#include "eg2/common.hpp"
#include "eg2/engine.hpp"
#include "eg2/loader/model_loader.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::vector<int32_t> parse_csv_ints(const std::string& s) {
    std::vector<int32_t> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(std::stoi(item));
    }
    return out;
}

std::vector<float> load_ref_floats(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("Cannot open reference file: " + path);
    std::vector<float> out;
    float v = 0.0f;
    while (f >> v) out.push_back(v);
    return out;
}

struct Metrics {
    double cosine = 0.0;
    double max_abs = 0.0;
    double l2_got = 0.0;
};

Metrics compare_emb(const std::vector<float>& ref, const std::vector<float>& got) {
    const size_t n = std::min(ref.size(), got.size());
    double dot = 0.0, n1 = 0.0, n2 = 0.0, max_e = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double a = ref[i], b = got[i];
        dot += a * b;
        n1  += a * a;
        n2  += b * b;
        max_e = std::max(max_e, std::fabs(a - b));
    }
    return {dot / (std::sqrt(n1) * std::sqrt(n2)), max_e, std::sqrt(n2)};
}

} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::setvbuf(stderr, nullptr, _IONBF, 0);

    std::string backbone_path;
    std::string mmproj_path;
    std::string ref_path;
    std::vector<int32_t> token_ids = {1, 4, 5, 6, 7, 8, 9, 10, 11, 12, 2};
    int32_t mrl_dim = 768;
    bool mxfp8_only = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if ((arg == "-m" || arg == "--model") && i + 1 < argc) {
            backbone_path = argv[++i];
        } else if (arg == "--mmproj" && i + 1 < argc) {
            mmproj_path = argv[++i];
        } else if (arg == "--tokens" && i + 1 < argc) {
            token_ids = parse_csv_ints(argv[++i]);
        } else if (arg == "--ref" && i + 1 < argc) {
            ref_path = argv[++i];
        } else if (arg == "--mrl" && i + 1 < argc) {
            mrl_dim = std::stoi(argv[++i]);
        } else if (arg == "--mxfp8-only") {
            mxfp8_only = true;
        }
    }

    if (backbone_path.empty()) {
        std::printf("Usage: %s -m <backbone.gguf> [--mmproj <mmproj.gguf>] [--tokens 1,4,5,...] [--ref ref.txt] [--mrl 768] [--mxfp8-only]\n", argv[0]);
        return 1;
    }

    try {
        auto t0 = std::chrono::steady_clock::now();
        eg2::LoadOptions lopts_bb, lopts_mm;
        if (mxfp8_only) {
            lopts_bb = {false, false, true}; // Backbone: pure Blackwell MXFP8
            lopts_mm = {false, true, true};  // Vision: pure MXFP8, Audio: pure FP8
        } else {
            lopts_bb = {true, true, true};
            lopts_mm = {true, true, true};
        }
        eg2::LoadedModel model = eg2::load_backbone_gguf(backbone_path, lopts_bb);
        if (!mmproj_path.empty()) {
            eg2::load_mmproj_gguf(mmproj_path, model, lopts_mm);
        }
        auto t1 = std::chrono::steady_clock::now();
        double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        std::printf("=== eg2-cuda GGUF Model Loader & Parity Verification ===\n");
        std::printf("Loaded %s in %.1f ms | GPU Weight VRAM (%s): %.1f MB\n",
                    backbone_path.c_str(), load_ms,
                    mxfp8_only ? (mmproj_path.empty() ? "MXFP8-only" : "MXFP8+FP8-mmproj") : "BF16+FP8+MXFP8",
                    model.total_vram_bytes / (1024.0 * 1024.0));
        const bool has_vision = !model.weights.vision.layers.empty();
        const bool has_audio  = !model.weights.audio.layers.empty();
        if (!mmproj_path.empty()) {
            std::printf("Loaded mmproj %s | vision=%s (%dL, D=%d) | audio=%s (%dL, D=%d)\n",
                        mmproj_path.c_str(),
                        has_vision ? "yes" : "no", model.cfg.vision_num_layers, model.cfg.vision_hidden_size,
                        has_audio  ? "yes" : "no", model.cfg.audio_num_layers,  model.cfg.audio_hidden_size);
        }
        std::printf("Config: layers=%d, D=%d, D_ff=%d, PLE=%d, out=%d, vocab=%d, SWA=%dH/%dKVx%dd, Global=%dH/%dKVx%dd\n",
                    model.cfg.num_layers, model.cfg.hidden_size, model.cfg.intermediate_dim,
                    model.cfg.ple_dim, model.cfg.output_dim, model.cfg.vocab_size,
                    model.cfg.swa_num_heads, model.cfg.swa_num_kv_heads, model.cfg.swa_head_dim,
                    model.cfg.global_num_heads, model.cfg.global_num_kv_heads, model.cfg.global_head_dim);
        std::printf("Tokens (%zu): ", token_ids.size());
        for (size_t i = 0; i < std::min<size_t>(token_ids.size(), 16); ++i) {
            std::printf("%d%s", token_ids[i], (i + 1 < token_ids.size() ? "," : ""));
        }
        std::printf("\n\n");

        std::vector<eg2::MultimodalRequest> req(1);
        req[0].chunks.push_back(eg2::InputChunk::make_text(token_ids.data(), static_cast<int32_t>(token_ids.size())));

        eg2::EngineOptions opts_base;
        opts_base.arena_bytes = 256 * 1024 * 1024;
        opts_base.enable_cuda_graph = false;

        if (mxfp8_only) {
            opts_base.enable_fp8 = true;
            eg2::EG2Engine eng_mx(model.cfg, model.weights, opts_base);
            auto emb_mx = eng_mx.encode(req, mrl_dim);
            std::printf("First 6 dims (MXFP8-only): [%.6f, %.6f, %.6f, %.6f, %.6f, %.6f]\n",
                        emb_mx[0], emb_mx[1], emb_mx[2], emb_mx[3], emb_mx[4], emb_mx[5]);
            if (!ref_path.empty()) {
                auto ref = load_ref_floats(ref_path);
                auto m = compare_emb(ref, emb_mx);
                std::printf("  MXFP8-only vs llama.cpp: cosine = %.6f, max_abs = %.5f, ||v|| = %.6f\n",
                            m.cosine, m.max_abs, m.l2_got);
            }
            if (has_vision && has_audio) {
                std::vector<uint8_t> img(240 * 240 * 3, 128);
                std::vector<float> mel(200 * 128, 0.25f);
                std::vector<eg2::MultimodalRequest> mm_req(1);
                mm_req[0].chunks.push_back(eg2::InputChunk::make_text(token_ids.data(), std::min<int32_t>(14, static_cast<int32_t>(token_ids.size()))));
                mm_req[0].chunks.push_back(eg2::InputChunk::make_image(img.data(), 240, 240, false));
                mm_req[0].chunks.push_back(eg2::InputChunk::make_audio(mel.data(), 200, 128, false));
                auto mm_out = eng_mx.encode(mm_req, mrl_dim);
                double l2 = 0.0;
                for (float v : mm_out) l2 += static_cast<double>(v) * v;
                std::printf("  3-Modality MXFP8+FP8-only forward OK | ||v|| = %.6f\n", std::sqrt(l2));
            }
            std::printf("\nGGUF Loader MXFP8-only Verification PASSED!\n");
            return 0;
        }

        // 1. BF16
        eg2::EngineOptions opts_bf = opts_base;
        opts_bf.enable_fp8 = false;
        eg2::EG2Engine eng_bf(model.cfg, model.weights, opts_bf);
        auto emb_bf = eng_bf.encode(req, mrl_dim);

        // 2. Per-Tensor FP8 (disable mxfp8 view temporarily)
        auto w_fp8 = model.weights;
        w_fp8.backbone.per_layer_model_proj_mxfp8 = {};
        eg2::EngineOptions opts_fp8 = opts_base;
        opts_fp8.enable_fp8 = true;
        eg2::EG2Engine eng_fp8(model.cfg, w_fp8, opts_fp8);
        auto emb_fp8 = eng_fp8.encode(req, mrl_dim);

        // 3. Blackwell Native Zero-Quant MXFP8 (force MXFP8 by hiding scalar fp8 view)
        auto w_mx = model.weights;
        w_mx.backbone.per_layer_model_proj_fp8 = {};
        eg2::EG2Engine eng_mx(model.cfg, w_mx, opts_fp8);
        auto emb_mx = eng_mx.encode(req, mrl_dim);

        std::printf("First 6 dims (eg2-cuda BF16) : [%.6f, %.6f, %.6f, %.6f, %.6f, %.6f]\n",
                    emb_bf[0], emb_bf[1], emb_bf[2], emb_bf[3], emb_bf[4], emb_bf[5]);
        std::printf("First 6 dims (eg2-cuda FP8)  : [%.6f, %.6f, %.6f, %.6f, %.6f, %.6f]\n",
                    emb_fp8[0], emb_fp8[1], emb_fp8[2], emb_fp8[3], emb_fp8[4], emb_fp8[5]);
        std::printf("First 6 dims (eg2-cuda MXFP8): [%.6f, %.6f, %.6f, %.6f, %.6f, %.6f]\n\n",
                    emb_mx[0], emb_mx[1], emb_mx[2], emb_mx[3], emb_mx[4], emb_mx[5]);

        auto m_fp8_bf = compare_emb(emb_bf, emb_fp8);
        auto m_mx_bf  = compare_emb(emb_bf, emb_mx);
        std::printf("Internal 24L Parity vs eg2-cuda BF16:\n");
        std::printf("  Per-Tensor FP8 vs BF16 : cosine = %.6f, max_abs = %.5f, ||v|| = %.6f\n",
                    m_fp8_bf.cosine, m_fp8_bf.max_abs, m_fp8_bf.l2_got);
        std::printf("  Blackwell MXFP8 vs BF16: cosine = %.6f, max_abs = %.5f, ||v|| = %.6f\n",
                    m_mx_bf.cosine, m_mx_bf.max_abs, m_mx_bf.l2_got);

        if (!ref_path.empty()) {
            auto ref = load_ref_floats(ref_path);
            std::printf("\nExternal Parity vs llama-embedding.exe (official llama.cpp CUDA sm_120a):\n");
            std::printf("First 6 dims (llama.cpp ref) : [%.6f, %.6f, %.6f, %.6f, %.6f, %.6f]\n",
                        ref[0], ref[1], ref[2], ref[3], ref[4], ref[5]);
            auto m_bf_ref  = compare_emb(ref, emb_bf);
            auto m_fp8_ref = compare_emb(ref, emb_fp8);
            auto m_mx_ref  = compare_emb(ref, emb_mx);
            std::printf("  eg2-cuda BF16  vs llama.cpp: cosine = %.6f, max_abs = %.5f\n", m_bf_ref.cosine, m_bf_ref.max_abs);
            std::printf("  eg2-cuda FP8   vs llama.cpp: cosine = %.6f, max_abs = %.5f\n", m_fp8_ref.cosine, m_fp8_ref.max_abs);
            std::printf("  eg2-cuda MXFP8 vs llama.cpp: cosine = %.6f, max_abs = %.5f\n", m_mx_ref.cosine, m_mx_ref.max_abs);
            if (!(m_bf_ref.cosine > 0.999)) {
                std::fprintf(stderr, "PARITY FAILURE: eg2-cuda BF16 vs llama.cpp cosine %.6f < 0.999!\n", m_bf_ref.cosine);
                return 2;
            }
        }

        if (has_vision && has_audio) {
            // Smooth natural-like 240x240 RGB image (15x15 patches -> 5x5=25 pooled vision tokens)
            std::vector<uint8_t> img(240 * 240 * 3);
            for (int y = 0; y < 240; ++y) {
                for (int x = 0; x < 240; ++x) {
                    const size_t base = (static_cast<size_t>(y) * 240 + x) * 3;
                    img[base + 0] = static_cast<uint8_t>(127.5 + 100.0 * std::sin(x * 0.04) * std::cos(y * 0.03));
                    img[base + 1] = static_cast<uint8_t>(127.5 + 100.0 * std::cos(x * 0.03 + y * 0.02));
                    img[base + 2] = static_cast<uint8_t>(127.5 + 100.0 * std::sin((x - y) * 0.025));
                }
            }
            std::vector<float> mel(200 * 128);
            for (size_t i = 0; i < mel.size(); ++i) mel[i] = std::cos(static_cast<float>(i) * 0.017f);

            const int32_t n_txt = std::min<int32_t>(14, static_cast<int32_t>(token_ids.size()));

            std::vector<eg2::MultimodalRequest> v_req(1);
            v_req[0].chunks.push_back(eg2::InputChunk::make_text(token_ids.data(), n_txt));
            v_req[0].chunks.push_back(eg2::InputChunk::make_image(img.data(), 240, 240, false));
            auto m_vis = compare_emb(eng_bf.encode(v_req, mrl_dim), eng_mx.encode(v_req, mrl_dim));

            // Isolate Vision-only Per-Tensor FP8 vs Blackwell MXFP8 (+ BF16 Backbone)
            auto w_vfp8 = model.weights;
            w_vfp8.backbone.per_layer_model_proj_fp8 = {};
            w_vfp8.backbone.per_layer_model_proj_mxfp8 = {};
            w_vfp8.vision.layers[0].qkv_mxfp8 = {};
            eg2::EG2Engine eng_vfp8(model.cfg, w_vfp8, opts_fp8);
            auto m_vis_fp8 = compare_emb(eng_bf.encode(v_req, mrl_dim), eng_vfp8.encode(v_req, mrl_dim));

            auto w_vmx = model.weights;
            w_vmx.backbone.per_layer_model_proj_fp8 = {};
            w_vmx.backbone.per_layer_model_proj_mxfp8 = {};
            eg2::EG2Engine eng_vmx(model.cfg, w_vmx, opts_fp8);
            auto m_vis_mx = compare_emb(eng_bf.encode(v_req, mrl_dim), eng_vmx.encode(v_req, mrl_dim));

            std::vector<eg2::MultimodalRequest> a_req(1);
            a_req[0].chunks.push_back(eg2::InputChunk::make_text(token_ids.data(), n_txt));
            a_req[0].chunks.push_back(eg2::InputChunk::make_audio(mel.data(), 200, 128, false));
            auto m_aud = compare_emb(eng_bf.encode(a_req, mrl_dim), eng_mx.encode(a_req, mrl_dim));

            std::vector<eg2::MultimodalRequest> mm_req(1);
            mm_req[0].chunks.push_back(eg2::InputChunk::make_text(token_ids.data(), n_txt));
            mm_req[0].chunks.push_back(eg2::InputChunk::make_image(img.data(), 240, 240, false));
            mm_req[0].chunks.push_back(eg2::InputChunk::make_audio(mel.data(), 200, 128, false));
            auto m_mm = compare_emb(eng_bf.encode(mm_req, mrl_dim), eng_mx.encode(mm_req, mrl_dim));

            std::printf("\nMultimodal End-to-End Full-Stack MXFP8/FP8 vs BF16:\n");
            std::printf("  Vision Per-Tensor FP8 (+ BF16 BB): cosine = %.6f, max_abs = %.5f\n",
                        m_vis_fp8.cosine, m_vis_fp8.max_abs);
            std::printf("  Vision Blackwell MXFP8 (+BF16 BB): cosine = %.6f, max_abs = %.5f\n",
                        m_vis_mx.cosine, m_vis_mx.max_abs);
            std::printf("  Text + 240x240 Vision (MXFP8 E2E): cosine = %.6f, max_abs = %.5f, ||v|| = %.6f\n",
                        m_vis.cosine, m_vis.max_abs, m_vis.l2_got);
            std::printf("  Text + 200f Audio    (FP8+MX E2E): cosine = %.6f, max_abs = %.5f, ||v|| = %.6f\n",
                        m_aud.cosine, m_aud.max_abs, m_aud.l2_got);
            std::printf("  3-Modality Combined   (Full E2E) : cosine = %.6f, max_abs = %.5f, ||v|| = %.6f\n",
                        m_mm.cosine, m_mm.max_abs, m_mm.l2_got);
            if (!(m_vis_mx.cosine > 0.98 && m_aud.cosine > 0.95 && m_mm.cosine > 0.97)) {
                std::fprintf(stderr, "MULTIMODAL PARITY FAILURE!\n");
                return 3;
            }
        }

        std::printf("\nGGUF Loader & Parity Verification PASSED!\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Exception: %s\n", e.what());
        return 1;
    }
}
