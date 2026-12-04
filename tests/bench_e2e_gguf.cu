#include "eg2/common.hpp"
#include "eg2/engine.hpp"
#include "eg2/loader/model_loader.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

std::vector<int32_t> make_tokens(int32_t len, int32_t vocab, int32_t seed) {
    std::vector<int32_t> toks(len);
    for (int32_t i = 0; i < len; ++i) {
        toks[i] = 4 + ((i * 31 + seed * 17) % (vocab - 4));
    }
    if (len > 0) toks[0] = 1;
    if (len > 1) toks[len - 1] = 2;
    return toks;
}

template <typename Fn>
double bench_median_ms(Fn&& fn, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) fn();
    EG2_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<double> samples;
    samples.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        auto t0 = Clock::now();
        fn();
        auto t1 = Clock::now();
        samples.push_back(elapsed_ms(t0, t1));
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::setvbuf(stderr, nullptr, _IONBF, 0);

    std::string backbone_path;
    std::string mmproj_path;
    std::string mode = "both"; // "bf16", "mxfp8", "both"

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "-m" || a == "--model") && i + 1 < argc) backbone_path = argv[++i];
        else if (a == "--mmproj" && i + 1 < argc)          mmproj_path   = argv[++i];
        else if (a == "--mode" && i + 1 < argc)            mode          = argv[++i];
    }

    if (backbone_path.empty()) {
        std::printf("Usage: %s -m <backbone.gguf> [--mmproj <mmproj.gguf>] [--mode bf16|mxfp8|both]\n", argv[0]);
        return 1;
    }

    auto run_mode = [&](bool use_fp8) {
        const char* tag = use_fp8 ? "MXFP8+FP8" : "BF16";
        std::printf("\n================================================================================\n");
        std::printf("eg2-cuda Real-GGUF End-to-End Benchmark [%s]\n", tag);
        std::printf("  Backbone: %s\n", backbone_path.c_str());
        if (!mmproj_path.empty()) std::printf("  MMProj  : %s\n", mmproj_path.c_str());
        std::printf("================================================================================\n");

        auto t_load0 = Clock::now();
        eg2::LoadOptions bb_opts{!use_fp8, false, use_fp8};
        eg2::LoadOptions mm_opts{!use_fp8, use_fp8, use_fp8}; // Vision: MXFP8, Audio: FP8
        eg2::LoadedModel model = eg2::load_backbone_gguf(backbone_path, bb_opts);
        if (!mmproj_path.empty()) {
            eg2::load_mmproj_gguf(mmproj_path, model, mm_opts);
        }
        auto t_load1 = Clock::now();
        std::printf("LOAD_MS=%.2f VRAM_MB=%.1f\n",
                    elapsed_ms(t_load0, t_load1), model.total_vram_bytes / (1024.0 * 1024.0));

        eg2::EngineOptions eopts;
        eopts.arena_bytes            = 768 * 1024 * 1024;
        eopts.ping_pong_slot_bytes   = 64 * 1024 * 1024;
        eopts.max_tokens_per_batch   = 8192;
        eopts.max_requests_per_batch = 128;
        eopts.cuda_graph_max_tokens  = 512;
        eopts.enable_cuda_graph      = true;
        eopts.enable_fp8             = use_fp8;

        eg2::EG2Engine engine(model.cfg, model.weights, eopts);

        // 1. Single-Request Low-Latency E2E (B=1, L=128..4096)
        const int32_t single_lens[] = {128, 256, 512, 1024, 2048, 4096};
        std::printf("\n--- 1. Single-Request E2E (Planner + H2D + Embed + 24L + Pool/L2 + D2H) ---\n");
        for (int32_t L : single_lens) {
            auto toks = make_tokens(L, model.cfg.vocab_size, L);
            std::vector<eg2::MultimodalRequest> req(1);
            req[0].chunks.push_back(eg2::InputChunk::make_text(toks.data(), L));

            const int iters = (L <= 512) ? 15 : (L <= 2048 ? 9 : 5);
            volatile float sink = 0.0f;
            double ms = bench_median_ms([&]() {
                auto out = engine.encode(req, 768);
                sink = out[0];
            }, 3, iters);
            (void)sink;
            double tps = static_cast<double>(L) / (ms * 1e-3);
            std::printf("SINGLE_%d: %.3f ms | %.0f tok/s | graph=%s\n",
                        L, ms, tps, (L <= eopts.cuda_graph_max_tokens ? "yes" : "no"));
        }

        // 2. Batched Throughput E2E (single batch & 32K-tok Ping-Pong pipelined)
        struct BatchCase { const char* name; int32_t B; int32_t L; int32_t n_batches; };
        const BatchCase bcases[] = {
            {"BATCH_32x128_1B",  32, 128, 1},
            {"BATCH_16x512_1B",  16, 512, 1},
            {"PIPE_256x128_32K", 32, 128, 8}, // 8 batches x 4096 = 32,768 tokens
            {"PIPE_64x512_32K",  16, 512, 4}, // 4 batches x 8192 = 32,768 tokens
            {"PIPE_256x128_64B", 64, 128, 4}, // 4 batches x 8192 = 32,768 tokens
        };
        std::printf("\n--- 2. Batched & Pipelined Corpus E2E ---\n");
        for (const auto& bc : bcases) {
            std::vector<std::vector<int32_t>> tok_store(static_cast<size_t>(bc.n_batches) * bc.B);
            std::vector<std::vector<eg2::MultimodalRequest>> batches(bc.n_batches);
            for (int32_t bi = 0; bi < bc.n_batches; ++bi) {
                batches[bi].resize(bc.B);
                for (int32_t r = 0; r < bc.B; ++r) {
                    const size_t idx = static_cast<size_t>(bi) * bc.B + r;
                    tok_store[idx] = make_tokens(bc.L, model.cfg.vocab_size, static_cast<int32_t>(idx + 1));
                    batches[bi][r].chunks.push_back(eg2::InputChunk::make_text(tok_store[idx].data(), bc.L));
                }
            }
            const int64_t total_toks = static_cast<int64_t>(bc.n_batches) * bc.B * bc.L;
            double ms = bench_median_ms([&]() {
                auto out = engine.encode_pipelined(batches, 768);
                (void)out;
            }, 2, 5);
            double tps = static_cast<double>(total_toks) / (ms * 1e-3);
            std::printf("%s (%lld tok): %.3f ms | %.0f tok/s\n", bc.name, static_cast<long long>(total_toks), ms, tps);
        }

        // 3. Multimodal 740M E2E (if mmproj loaded)
        const bool has_v = !model.weights.vision.layers.empty();
        const bool has_a = !model.weights.audio.layers.empty();
        if (has_v && has_a) {
            std::printf("\n--- 3. Multimodal 740M End-to-End (Real GGUF) ---\n");
            // 480p = 480x624 -> 30x39 patches (divisible by 16 and pool=3 -> 10x13 = 130 vision tokens)
            const int32_t img_h = 480, img_w = 624;
            std::vector<uint8_t> img(static_cast<size_t>(img_h) * img_w * 3, 128);
            // 10s audio = 1000 Mel frames x 128 bins -> 250 audio tokens
            std::vector<float> mel(1000 * 128, 0.1f);
            auto txt = make_tokens(32, model.cfg.vocab_size, 99);

            // Vision 480p B=1
            {
                std::vector<eg2::MultimodalRequest> req(1);
                req[0].chunks.push_back(eg2::InputChunk::make_text(txt.data(), 32));
                req[0].chunks.push_back(eg2::InputChunk::make_image(img.data(), img_h, img_w, false));
                double ms = bench_median_ms([&]() { auto o = engine.encode(req, 768); (void)o; }, 2, 7);
                std::printf("MM_VIS_480P_B1: %.3f ms | %.1f img/s\n", ms, 1000.0 / ms);
            }
            // Vision 480p B=8
            {
                std::vector<eg2::MultimodalRequest> req(8);
                for (int b = 0; b < 8; ++b) {
                    req[b].chunks.push_back(eg2::InputChunk::make_text(txt.data(), 32));
                    req[b].chunks.push_back(eg2::InputChunk::make_image(img.data(), img_h, img_w, false));
                }
                double ms = bench_median_ms([&]() { auto o = engine.encode(req, 768); (void)o; }, 2, 5);
                std::printf("MM_VIS_480P_B8: %.3f ms | %.1f img/s\n", ms, 8000.0 / ms);
            }
            // Audio 10s B=1
            {
                std::vector<eg2::MultimodalRequest> req(1);
                req[0].chunks.push_back(eg2::InputChunk::make_text(txt.data(), 32));
                req[0].chunks.push_back(eg2::InputChunk::make_audio(mel.data(), 1000, 128, false));
                double ms = bench_median_ms([&]() { auto o = engine.encode(req, 768); (void)o; }, 2, 7);
                std::printf("MM_AUD_10S_B1: %.3f ms | %.0fx RT\n", ms, 10000.0 / ms);
            }
            // Audio 10s B=4
            {
                std::vector<eg2::MultimodalRequest> req(4);
                for (int b = 0; b < 4; ++b) {
                    req[b].chunks.push_back(eg2::InputChunk::make_text(txt.data(), 32));
                    req[b].chunks.push_back(eg2::InputChunk::make_audio(mel.data(), 1000, 128, false));
                }
                double ms = bench_median_ms([&]() { auto o = engine.encode(req, 768); (void)o; }, 2, 5);
                std::printf("MM_AUD_10S_B4: %.3f ms | %.0fx RT\n", ms, 40000.0 / ms);
            }
            // 3-Modality Concurrent Batch (2xText + 1x480p Image + 1x10s Audio in one batch)
            {
                std::vector<eg2::MultimodalRequest> req(4);
                auto txt256 = make_tokens(256, model.cfg.vocab_size, 7);
                req[0].chunks.push_back(eg2::InputChunk::make_text(txt256.data(), 256));
                req[1].chunks.push_back(eg2::InputChunk::make_text(txt256.data(), 256));
                req[2].chunks.push_back(eg2::InputChunk::make_text(txt.data(), 32));
                req[2].chunks.push_back(eg2::InputChunk::make_image(img.data(), img_h, img_w, false));
                req[3].chunks.push_back(eg2::InputChunk::make_text(txt.data(), 32));
                req[3].chunks.push_back(eg2::InputChunk::make_audio(mel.data(), 1000, 128, false));
                double ms = bench_median_ms([&]() { auto o = engine.encode(req, 768); (void)o; }, 2, 5);
                std::printf("MM_3MOD_CONCURRENT: %.3f ms\n", ms);
            }
        }
    };

    try {
        if (mode == "bf16" || mode == "both")  run_mode(false);
        if (mode == "mxfp8" || mode == "both") run_mode(true);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Exception: %s\n", e.what());
        return 1;
    }
}
