#include "eg2/common.hpp"
#include "eg2/frontend/text_embedder.hpp"
#include "eg2/planner/input_planner.hpp"
#include "eg2/runtime/arena.hpp"
#include "eg2/runtime/ping_pong.hpp"
#include "eg2/runtime/stream_pool.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

// Lightweight GPU kernel to write a marker pattern into a contiguous token slice
// (simulating VisionTower / AudioTower writing directly into backbone_inp[dst_offset]).
__global__ void fill_marker_kernel(eg2::bf16* dst, int32_t offset_tok, int32_t num_tok,
                                   int32_t hidden_size, float marker_val) {
    const int64_t idx   = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(num_tok) * hidden_size;
    if (idx < total) {
        dst[static_cast<int64_t>(offset_tok) * hidden_size + idx] = __float2bfloat16_rn(marker_val);
    }
}

// Compute-bound dummy kernel (~1-2 ms) used to verify Copy Engine <-> SM hardware overlap.
__global__ void burn_compute_kernel(float* out, const uint8_t* staged_img, size_t nbytes, int iters) {
    const size_t tid    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    float acc = 0.0f;
    for (int it = 0; it < iters; ++it) {
        for (size_t i = tid; i < nbytes; i += stride * 16) {
            float v = static_cast<float>(staged_img[i]) * (2.0f / 255.0f) - 1.0f;
            acc = fmaf(v, 0.9999f, acc * 0.9999f + 1e-4f);
        }
    }
    if (tid < 1024) {
        out[tid] = acc;
    }
}

void test_multimodal_planner_and_text_scatter() {
    std::printf("[Test 1] Multimodal InputPlanner + 3-Stream Zero-Copy Scatter...\n");

    eg2::ModelConfig cfg;
    const int32_t H = cfg.hidden_size; // 512
    const float   scale = std::sqrt(static_cast<float>(H));

    // Use a compact vocab for fast deterministic host/device verification
    constexpr int32_t kTestVocab = 4096;
    cfg.boi_token_id = 4000;
    cfg.eoi_token_id = 4001;
    cfg.boa_token_id = 4002;
    cfg.eoa_token_id = 4003;

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<eg2::bf16> h_vocab(static_cast<size_t>(kTestVocab) * H);
    for (auto& v : h_vocab) {
        v = __float2bfloat16_rn(dist(rng));
    }

    eg2::bf16* d_vocab = nullptr;
    EG2_CUDA_CHECK(cudaMalloc(&d_vocab, h_vocab.size() * sizeof(eg2::bf16)));
    EG2_CUDA_CHECK(cudaMemcpy(d_vocab, h_vocab.data(),
                              h_vocab.size() * sizeof(eg2::bf16), cudaMemcpyHostToDevice));

    // Build 3 heterogeneous requests
    std::vector<int32_t> t0 = {10, 20, 30, 40, 50, 60, 70};
    std::vector<int32_t> t1a = {101, 102, 103};
    std::vector<int32_t> t1b = {201, 202};
    std::vector<int32_t> t2a = {301, 302};
    std::vector<int32_t> t2b = {401, 402, 403, 404};

    // 480x480 RGB image -> patch 16 -> 30x30 patches -> pool 3x3 -> 10x10 = 100 vision tokens
    std::vector<uint8_t> img_rgb(480 * 480 * 3, 128);
    // 100 frames x 128 bins Mel -> 2x stride-2 -> 25 audio tokens
    std::vector<float>   aud_mel(100 * 128, 0.25f);

    std::vector<eg2::MultimodalRequest> batch(3);
    batch[0].chunks = {eg2::InputChunk::make_text(t0.data(), static_cast<int32_t>(t0.size()))};
    batch[1].chunks = {
        eg2::InputChunk::make_text(t1a.data(), static_cast<int32_t>(t1a.size())),
        eg2::InputChunk::make_image(img_rgb.data(), 480, 480, true),
        eg2::InputChunk::make_text(t1b.data(), static_cast<int32_t>(t1b.size())),
    };
    batch[2].chunks = {
        eg2::InputChunk::make_text(t2a.data(), static_cast<int32_t>(t2a.size())),
        eg2::InputChunk::make_audio(aud_mel.data(), 100, 128, true),
        eg2::InputChunk::make_text(t2b.data(), static_cast<int32_t>(t2b.size())),
    };

    eg2::StreamPool     streams;
    eg2::PingPongBuffer ping_pong(8 * 1024 * 1024); // 8 MB per slot
    eg2::GpuArena       arena(16 * 1024 * 1024);    // 16 MB workspace
    eg2::InputPlanner   planner(cfg);

    eg2::PingPongSlot& slot = ping_pong.acquire_next_slot();
    eg2::PlannedBatch  plan = planner.plan_and_pack(batch, slot);

    // Expected lengths:
    // Req 0: 7
    // Req 1: 3 + 1(boi) + 100(img) + 1(eoi) + 2 = 107
    // Req 2: 2 + 1(boa) + 25(aud) + 1(eoa) + 4  = 33
    // Total: 147 (text=22 including 4 delimiters, vision=100, audio=25)
    if (plan.total_tokens != 147 || plan.num_text_tokens != 22 ||
        plan.total_vision_tokens != 100 || plan.total_audio_tokens != 25) {
        std::fprintf(stderr, "Planner count mismatch: total=%d text=%d vis=%d aud=%d\n",
                     plan.total_tokens, plan.num_text_tokens,
                     plan.total_vision_tokens, plan.total_audio_tokens);
        std::exit(1);
    }

    // 1. Single async DMA transfer for the entire packed multimodal batch
    slot.submit_h2d(streams.copy_h2d());

    // 2. Allocate unified backbone input buffer from static Arena
    eg2::GpuArena::Scope scope(arena);
    eg2::bf16* d_backbone_inp = arena.alloc<eg2::bf16>(static_cast<size_t>(plan.total_tokens) * H);

    // 3. Dispatch 3 independent frontend streams in parallel, all gated on slot.h2d_done
    slot.wait_h2d_on(streams.text());
    eg2::launch_text_embed_scatter(d_vocab, plan.dev_text_token_ids, plan.dev_text_dst_slots,
                                   d_backbone_inp, plan.num_text_tokens, H, scale, streams.text());
    slot.record_text_done(streams.text());

    slot.wait_h2d_on(streams.vision());
    for (const auto& item : plan.vision_items) {
        const int total = item.num_out_tokens * H;
        fill_marker_kernel<<<(total + 255) / 256, 256, 0, streams.vision()>>>(
            d_backbone_inp, item.dst_offset, item.num_out_tokens, H, 7.5f);
    }
    slot.record_vision_done(streams.vision());

    slot.wait_h2d_on(streams.audio());
    for (const auto& item : plan.audio_items) {
        const int total = item.num_out_tokens * H;
        fill_marker_kernel<<<(total + 255) / 256, 256, 0, streams.audio()>>>(
            d_backbone_inp, item.dst_offset, item.num_out_tokens, H, -3.25f);
    }
    slot.record_audio_done(streams.audio());

    // 4. Backbone stream waits on all 3 active frontend streams
    slot.wait_frontend_on(streams.backbone());
    slot.record_backbone_done(streams.backbone());
    streams.sync_all();

    // 5. Read back and verify every single token row bit-for-bit
    std::vector<eg2::bf16> h_out(static_cast<size_t>(plan.total_tokens) * H);
    EG2_CUDA_CHECK(cudaMemcpy(h_out.data(), d_backbone_inp,
                              h_out.size() * sizeof(eg2::bf16), cudaMemcpyDeviceToHost));

    std::vector<int32_t> h_text_ids(plan.num_text_tokens);
    std::vector<int32_t> h_text_dst(plan.num_text_tokens);
    EG2_CUDA_CHECK(cudaMemcpy(h_text_ids.data(), plan.dev_text_token_ids,
                              h_text_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    EG2_CUDA_CHECK(cudaMemcpy(h_text_dst.data(), plan.dev_text_dst_slots,
                              h_text_dst.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

    int mismatch = 0;
    for (int i = 0; i < plan.num_text_tokens; ++i) {
        const int tid = h_text_ids[i];
        const int dst = h_text_dst[i];
        for (int d = 0; d < H; ++d) {
            const float expected_f = __bfloat162float(h_vocab[static_cast<size_t>(tid) * H + d]) * scale;
            const eg2::bf16 expected = __float2bfloat16_rn(expected_f);
            const eg2::bf16 got      = h_out[static_cast<size_t>(dst) * H + d];
            if (std::memcmp(&expected, &got, sizeof(eg2::bf16)) != 0) {
                ++mismatch;
            }
        }
    }
    // Check vision & audio marker rows
    for (int t = plan.vision_items[0].dst_offset;
         t < plan.vision_items[0].dst_offset + plan.vision_items[0].num_out_tokens; ++t) {
        if (__bfloat162float(h_out[static_cast<size_t>(t) * H]) != 7.5f) ++mismatch;
    }
    for (int t = plan.audio_items[0].dst_offset;
         t < plan.audio_items[0].dst_offset + plan.audio_items[0].num_out_tokens; ++t) {
        if (__bfloat162float(h_out[static_cast<size_t>(t) * H]) != -3.25f) ++mismatch;
    }

    EG2_CUDA_CHECK(cudaFree(d_vocab));

    if (mismatch != 0) {
        std::fprintf(stderr, "FAILED: %d mismatches!\n", mismatch);
        std::exit(1);
    }
    std::printf("  PASS! Bit-exact match across all 147 packed multimodal tokens (staged %zu KB, arena peak %zu KB)\n",
                plan.staged_bytes / 1024, arena.peak_bytes() / 1024);
}

void benchmark_text_embed_scatter() {
    std::printf("\n[Test 2] TextEmbedScatter Benchmark (real 262,144 x 512 BF16 vocab = 268 MB)...\n");

    eg2::ModelConfig cfg;
    const int32_t V = cfg.vocab_size;  // 262144
    const int32_t H = cfg.hidden_size; // 512
    const float   scale = std::sqrt(static_cast<float>(H));

    eg2::bf16* d_vocab = nullptr;
    EG2_CUDA_CHECK(cudaMalloc(&d_vocab, static_cast<size_t>(V) * H * sizeof(eg2::bf16)));
    EG2_CUDA_CHECK(cudaMemset(d_vocab, 0x3F, static_cast<size_t>(V) * H * sizeof(eg2::bf16)));

    eg2::StreamPool streams;
    const int test_ns[] = {32, 256, 2048, 16384};

    cudaEvent_t t0, t1;
    EG2_CUDA_CHECK(cudaEventCreate(&t0));
    EG2_CUDA_CHECK(cudaEventCreate(&t1));

    for (int N : test_ns) {
        std::vector<int32_t> h_ids(N), h_dst(N);
        std::mt19937 rng(123);
        std::uniform_int_distribution<int32_t> dist(0, V - 1);
        for (int i = 0; i < N; ++i) {
            h_ids[i] = dist(rng);
            h_dst[i] = i;
        }
        int32_t* d_ids = nullptr;
        int32_t* d_dst = nullptr;
        eg2::bf16* d_out = nullptr;
        EG2_CUDA_CHECK(cudaMalloc(&d_ids, N * sizeof(int32_t)));
        EG2_CUDA_CHECK(cudaMalloc(&d_dst, N * sizeof(int32_t)));
        EG2_CUDA_CHECK(cudaMalloc(&d_out, static_cast<size_t>(N) * H * sizeof(eg2::bf16)));
        EG2_CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), N * sizeof(int32_t), cudaMemcpyHostToDevice));
        EG2_CUDA_CHECK(cudaMemcpy(d_dst, h_dst.data(), N * sizeof(int32_t), cudaMemcpyHostToDevice));

        // Warmup
        for (int w = 0; w < 10; ++w) {
            eg2::launch_text_embed_scatter(d_vocab, d_ids, d_dst, d_out, N, H, scale, streams.text());
        }
        EG2_CUDA_CHECK(cudaStreamSynchronize(streams.text()));

        constexpr int kIters = 100;
        EG2_CUDA_CHECK(cudaEventRecord(t0, streams.text()));
        for (int it = 0; it < kIters; ++it) {
            eg2::launch_text_embed_scatter(d_vocab, d_ids, d_dst, d_out, N, H, scale, streams.text());
        }
        EG2_CUDA_CHECK(cudaEventRecord(t1, streams.text()));
        EG2_CUDA_CHECK(cudaEventSynchronize(t1));

        float ms = 0.0f;
        EG2_CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
        const double us_per_call = (ms * 1000.0) / kIters;
        // Bytes moved: read N*H*2B + write N*H*2B + read 2*N*4B
        const double bytes = static_cast<double>(N) * (2.0 * H * 2.0 + 8.0);
        const double gbps  = (bytes / (us_per_call * 1e-6)) / 1e9;
        std::printf("  N=%5d tokens | latency = %7.2f us | effective BW = %6.1f GB/s\n",
                    N, us_per_call, gbps);

        EG2_CUDA_CHECK(cudaFree(d_ids));
        EG2_CUDA_CHECK(cudaFree(d_dst));
        EG2_CUDA_CHECK(cudaFree(d_out));
    }

    EG2_CUDA_CHECK(cudaEventDestroy(t0));
    EG2_CUDA_CHECK(cudaEventDestroy(t1));
    EG2_CUDA_CHECK(cudaFree(d_vocab));
}

void benchmark_ping_pong_overlap() {
    std::printf("\n[Test 3] 2-Slot Ping-Pong DMA <-> Compute Hardware Overlap Benchmark...\n");

    // 24 MB raw uint8 image batch per step (~32 x 512x512 RGB uint8 images)
    constexpr size_t kPayloadBytes = 24 * 1024 * 1024;
    constexpr int    kBatches      = 24;
    constexpr int    kComputeIters = 24;

    eg2::StreamPool     streams;
    eg2::PingPongBuffer ping_pong(kPayloadBytes + 4096);
    float*              d_sink = nullptr;
    EG2_CUDA_CHECK(cudaMalloc(&d_sink, 1024 * sizeof(float)));

    // Pre-fill both host pinned buffers once so we measure pure PCIe DMA vs GPU Compute overlap
    std::memset(ping_pong.slot(0).host_pinned, 0x5A, kPayloadBytes);
    std::memset(ping_pong.slot(1).host_pinned, 0xA5, kPayloadBytes);

    cudaEvent_t e_start, e_stop;
    EG2_CUDA_CHECK(cudaEventCreate(&e_start));
    EG2_CUDA_CHECK(cudaEventCreate(&e_stop));

    // A) Baseline: Serialized on a single stream (H2D -> Compute -> H2D -> Compute)
    streams.sync_all();
    EG2_CUDA_CHECK(cudaEventRecord(e_start, streams.vision()));
    for (int b = 0; b < kBatches; ++b) {
        auto& s = ping_pong.slot(0);
        EG2_CUDA_CHECK(cudaMemcpyAsync(s.device_buf, s.host_pinned, kPayloadBytes,
                                       cudaMemcpyHostToDevice, streams.vision()));
        burn_compute_kernel<<<128, 256, 0, streams.vision()>>>(
            d_sink, reinterpret_cast<const uint8_t*>(s.device_buf), kPayloadBytes, kComputeIters);
    }
    EG2_CUDA_CHECK(cudaEventRecord(e_stop, streams.vision()));
    EG2_CUDA_CHECK(cudaEventSynchronize(e_stop));
    float serial_ms = 0.0f;
    EG2_CUDA_CHECK(cudaEventElapsedTime(&serial_ms, e_start, e_stop));

    // B) 2-Slot Ping-Pong: Copy Engine (copy_h2d) overlapped with Compute Engine (vision)
    streams.sync_all();
    EG2_CUDA_CHECK(cudaEventRecord(e_start, streams.copy_h2d()));
    for (int b = 0; b < kBatches; ++b) {
        auto& s = ping_pong.acquire_next_slot();
        s.used_bytes = kPayloadBytes;
        s.submit_h2d(streams.copy_h2d());

        s.wait_h2d_on(streams.vision());
        burn_compute_kernel<<<128, 256, 0, streams.vision()>>>(
            d_sink, reinterpret_cast<const uint8_t*>(s.device_buf), kPayloadBytes, kComputeIters);
        s.record_vision_done(streams.vision());
    }
    EG2_CUDA_CHECK(cudaEventRecord(e_stop, streams.vision()));
    EG2_CUDA_CHECK(cudaEventSynchronize(e_stop));
    float overlap_ms = 0.0f;
    EG2_CUDA_CHECK(cudaEventElapsedTime(&overlap_ms, e_start, e_stop));

    std::printf("  %d batches x 24 MB raw uint8 payload:\n", kBatches);
    std::printf("    Serialized (1 stream)        : %7.2f ms (%.2f ms/batch)\n",
                serial_ms, serial_ms / kBatches);
    std::printf("    Ping-Pong (DMA + SM overlap) : %7.2f ms (%.2f ms/batch) -> %.2fx speedup!\n",
                overlap_ms, overlap_ms / kBatches, serial_ms / overlap_ms);

    EG2_CUDA_CHECK(cudaEventDestroy(e_start));
    EG2_CUDA_CHECK(cudaEventDestroy(e_stop));
    EG2_CUDA_CHECK(cudaFree(d_sink));
}

} // namespace

int main() {
    try {
        cudaDeviceProp prop{};
        EG2_CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
        std::printf("=== eg2-cuda Frontend Skeleton Verification ===\n");
        std::printf("GPU: %s (sm_%d%d, %d SMs, %.1f GB VRAM)\n\n",
                    prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                    prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));

        test_multimodal_planner_and_text_scatter();
        benchmark_text_embed_scatter();
        benchmark_ping_pong_overlap();

        std::printf("\nAll frontend skeleton checks PASSED!\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Exception: %s\n", e.what());
        return 1;
    }
}
