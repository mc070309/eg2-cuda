#pragma once

#include "eg2/backbone/backbone.hpp"
#include "eg2/common.hpp"
#include "eg2/frontend/audio_tower.hpp"
#include "eg2/frontend/text_embedder.hpp"
#include "eg2/frontend/vision_tower.hpp"
#include "eg2/ops/gemm.hpp"
#include "eg2/planner/input_planner.hpp"
#include "eg2/runtime/arena.hpp"
#include "eg2/runtime/ping_pong.hpp"
#include "eg2/runtime/stream_pool.hpp"

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace eg2 {

struct EngineWeights {
    const bf16*     tok_embd = nullptr; // [vocab_size, hidden_size]
    VisionWeights   vision;
    AudioWeights    audio;
    BackboneWeights backbone;
};

struct EngineOptions {
    size_t  ping_pong_slot_bytes  = 32 * 1024 * 1024;  // 32 MB per H2D slot
    size_t  arena_bytes           = 512 * 1024 * 1024; // 512 MB shared workspace
    int32_t max_tokens_per_batch  = 8192;
    int32_t max_requests_per_batch = 64;
    int32_t cuda_graph_max_tokens = 512;               // Auto-use CUDA Graph when T <= 512
    bool    enable_cuda_graph     = true;
    bool    enable_fp8            = true;              // Auto-use Blackwell FP8 W8A8 if FP8 weights are loaded
};

// Complete End-to-End EmbeddingGemma 2 Multimodal CUDA C++ Inference Engine:
//   CPU InputPlanner -> 2-Slot Pinned Ping-Pong DMA -> 3-Stream Parallel Frontend
//   (TextEmbedScatter + VisionTower + AudioTower) -> 24L Unified Bidirectional Backbone
//   (Auto-routed: CUDA Graph for low-latency T<=512, Varlen Tensor Core for high-throughput).
class EG2Engine {
public:
    EG2Engine(const ModelConfig& cfg, const EngineWeights& weights, const EngineOptions& opts = {});
    ~EG2Engine();

    EG2Engine(const EG2Engine&)            = delete;
    EG2Engine& operator=(const EG2Engine&) = delete;

    // Encode a single multimodal batch into L2-normalized FP32 embeddings [B, mrl_dim].
    std::vector<float> encode(const std::vector<MultimodalRequest>& requests,
                              int32_t mrl_dim = 768);

    // Stream multiple batches through the 2-slot Ping-Pong DMA <-> Compute pipeline.
    std::vector<std::vector<float>> encode_pipelined(
        const std::vector<std::vector<MultimodalRequest>>& batches,
        int32_t mrl_dim = 768);

    size_t graph_cache_size() const noexcept { return graph_cache_.size(); }
    size_t gemm_cache_size() const noexcept { return gemm_.cache_size(); }
    size_t arena_peak_bytes() const noexcept { return backbone_arena_.peak_bytes(); }

private:
    struct GraphKey {
        int32_t slot_idx;
        int32_t batch_size;
        int32_t total_tokens;
        int32_t max_seqlen;
        int32_t mrl_dim;
        const int32_t* dev_cu_seqlens;
        const int32_t* dev_pos_ids;

        bool operator==(const GraphKey& o) const noexcept {
            return slot_idx == o.slot_idx && batch_size == o.batch_size &&
                   total_tokens == o.total_tokens && max_seqlen == o.max_seqlen &&
                   mrl_dim == o.mrl_dim && dev_cu_seqlens == o.dev_cu_seqlens &&
                   dev_pos_ids == o.dev_pos_ids;
        }
    };

    struct GraphKeyHash {
        size_t operator()(const GraphKey& k) const noexcept {
            uint64_t h = static_cast<uint64_t>(k.slot_idx) ^
                         (static_cast<uint64_t>(k.batch_size) << 8) ^
                         (static_cast<uint64_t>(k.total_tokens) << 20) ^
                         (static_cast<uint64_t>(k.max_seqlen) << 36) ^
                         (static_cast<uint64_t>(k.mrl_dim) << 50);
            h ^= reinterpret_cast<uintptr_t>(k.dev_cu_seqlens) * 0x9e3779b97f4a7c15ULL;
            h ^= reinterpret_cast<uintptr_t>(k.dev_pos_ids) * 0xbf58476d1ce4e5b9ULL;
            return static_cast<size_t>(h);
        }
    };

    void run_backbone_maybe_graph(int32_t slot_idx,
                                  const PackedBatchView& batch,
                                  float* d_emb_out,
                                  int32_t mrl_dim);

    ModelConfig    cfg_;
    EngineWeights  weights_;
    EngineOptions  opts_;

    StreamPool     streams_;
    PingPongBuffer ping_pong_;
    CublasLtGemm   gemm_;
    GpuArena       vision_arena_;
    GpuArena       audio_arena_;
    GpuArena       backbone_arena_;
    InputPlanner   planner_;

    VisionTower    vision_;
    AudioTower     audio_;
    Backbone       backbone_;

    // 2-slot double-buffered Backbone inputs & outputs so Batch N+1 frontend overlaps Batch N backbone
    bf16*          d_backbone_inp_[2] = {nullptr, nullptr};
    float*         d_emb_out_[2]      = {nullptr, nullptr};
    float*         h_emb_pinned_[2]   = {nullptr, nullptr};
    cudaEvent_t    d2h_done_[2]       = {nullptr, nullptr};

    std::unordered_map<GraphKey, cudaGraphExec_t, GraphKeyHash> graph_cache_;
};

} // namespace eg2
