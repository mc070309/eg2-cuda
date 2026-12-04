#include "eg2/engine.hpp"

#include <cmath>
#include <cstring>
#include <stdexcept>

namespace eg2 {

EG2Engine::EG2Engine(const ModelConfig& cfg, const EngineWeights& weights, const EngineOptions& opts)
    : cfg_(cfg),
      weights_(weights),
      opts_(opts),
      ping_pong_(opts.ping_pong_slot_bytes),
      vision_arena_(opts.arena_bytes / 2),
      audio_arena_(opts.arena_bytes / 4),
      backbone_arena_(opts.arena_bytes),
      planner_(cfg),
      vision_(cfg, weights.vision, gemm_),
      audio_(cfg, weights.audio, gemm_),
      backbone_(cfg, weights.backbone, gemm_) {

    const size_t inp_bytes = static_cast<size_t>(opts_.max_tokens_per_batch) * cfg_.hidden_size * sizeof(bf16);
    const size_t emb_bytes = static_cast<size_t>(opts_.max_requests_per_batch) * cfg_.output_dim * sizeof(float);

    for (int i = 0; i < 2; ++i) {
        EG2_CUDA_CHECK(cudaMalloc(&d_backbone_inp_[i], inp_bytes));
        EG2_CUDA_CHECK(cudaMalloc(&d_emb_out_[i], emb_bytes));
        EG2_CUDA_CHECK(cudaMallocHost(&h_emb_pinned_[i], emb_bytes));
        EG2_CUDA_CHECK(cudaEventCreateWithFlags(&d2h_done_[i], cudaEventDisableTiming));
    }
}

EG2Engine::~EG2Engine() {
    streams_.sync_all();
    for (auto& kv : graph_cache_) {
        if (kv.second) cudaGraphExecDestroy(kv.second);
    }
    graph_cache_.clear();

    for (int i = 0; i < 2; ++i) {
        if (d2h_done_[i])       cudaEventDestroy(d2h_done_[i]);
        if (h_emb_pinned_[i])   cudaFreeHost(h_emb_pinned_[i]);
        if (d_emb_out_[i])      cudaFree(d_emb_out_[i]);
        if (d_backbone_inp_[i]) cudaFree(d_backbone_inp_[i]);
    }
}

void EG2Engine::run_backbone_maybe_graph(
    int32_t slot_idx,
    const PackedBatchView& batch,
    float* d_emb_out,
    int32_t mrl_dim) {

    const bool use_mxfp8 = opts_.enable_fp8 && weights_.backbone.has_mxfp8() &&
                           (batch.total_tokens >= 64 || !weights_.backbone.has_fp8());
    const bool use_fp8   = opts_.enable_fp8 && !use_mxfp8 && weights_.backbone.has_fp8();
    auto dispatch_backbone = [&]() {
        if (use_mxfp8) {
            backbone_.forward_mxfp8(batch, d_emb_out, mrl_dim, backbone_arena_, streams_.backbone());
        } else if (use_fp8) {
            backbone_.forward_fp8(batch, d_emb_out, mrl_dim, backbone_arena_, streams_.backbone());
        } else {
            backbone_.forward(batch, d_emb_out, mrl_dim, backbone_arena_, streams_.backbone());
        }
    };

    const bool use_graph = opts_.enable_cuda_graph && (batch.total_tokens <= opts_.cuda_graph_max_tokens);
    if (!use_graph) {
        dispatch_backbone();
        return;
    }

    const GraphKey key{
        slot_idx,
        batch.batch_size,
        batch.total_tokens,
        batch.max_seqlen,
        mrl_dim,
        batch.cu_seqlens,
        batch.pos_ids,
    };

    auto it = graph_cache_.find(key);
    if (it != graph_cache_.end()) {
        EG2_CUDA_CHECK(cudaGraphLaunch(it->second, streams_.backbone()));
        return;
    }

    // First hit for this shape: run eager once to populate cuBLASLt heuristic cache, then capture!
    dispatch_backbone();
    EG2_CUDA_CHECK(cudaStreamSynchronize(streams_.backbone()));

    cudaGraph_t     graph{};
    cudaGraphExec_t exec{};
    EG2_CUDA_CHECK(cudaStreamBeginCapture(streams_.backbone(), cudaStreamCaptureModeGlobal));
    dispatch_backbone();
    EG2_CUDA_CHECK(cudaStreamEndCapture(streams_.backbone(), &graph));
    EG2_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    EG2_CUDA_CHECK(cudaGraphDestroy(graph));

    graph_cache_.emplace(key, exec);
    // Notice eager already computed the output for this call; next calls hit the cached graph!
}

std::vector<float> EG2Engine::encode(
    const std::vector<MultimodalRequest>& requests,
    int32_t mrl_dim) {
    auto res = encode_pipelined({requests}, mrl_dim);
    return res.empty() ? std::vector<float>{} : std::move(res[0]);
}

std::vector<std::vector<float>> EG2Engine::encode_pipelined(
    const std::vector<std::vector<MultimodalRequest>>& batches,
    int32_t mrl_dim) {

    const size_t num_batches = batches.size();
    std::vector<std::vector<float>> results(num_batches);
    if (num_batches == 0) {
        return results;
    }

    const float embed_scale = std::sqrt(static_cast<float>(cfg_.hidden_size));

    struct InFlight {
        bool    active     = false;
        size_t  batch_idx  = 0;
        int32_t batch_size = 0;
    };
    InFlight inflight[2]{};

    auto drain_slot = [&](int slot_idx) {
        if (!inflight[slot_idx].active) return;
        EG2_CUDA_CHECK(cudaEventSynchronize(d2h_done_[slot_idx]));
        const size_t count = static_cast<size_t>(inflight[slot_idx].batch_size) * mrl_dim;
        auto& out_vec = results[inflight[slot_idx].batch_idx];
        out_vec.resize(count);
        std::memcpy(out_vec.data(), h_emb_pinned_[slot_idx], count * sizeof(float));
        inflight[slot_idx].active = false;
    };

    for (size_t bi = 0; bi < num_batches; ++bi) {
        const auto& reqs = batches[bi];
        if (reqs.empty()) continue;

        if (static_cast<int32_t>(reqs.size()) > opts_.max_requests_per_batch) {
            throw std::invalid_argument("Batch request count exceeds EngineOptions::max_requests_per_batch");
        }

        // Acquire alternating Ping-Pong slot (0 <-> 1); also drain previous D2H on that slot
        PingPongSlot& slot     = ping_pong_.acquire_next_slot();
        const int     slot_idx = ping_pong_.current_index();
        drain_slot(slot_idx);

        // 1. CPU Planner: route Text / Vision / Audio & pack contiguously into Pinned Memory
        PlannedBatch plan = planner_.plan_and_pack(reqs, slot);
        if (plan.total_tokens > opts_.max_tokens_per_batch) {
            throw std::invalid_argument("Total tokens exceeds EngineOptions::max_tokens_per_batch");
        }

        // 2. Single contiguous async DMA transfer (overlapped with previous batch's compute!)
        slot.submit_h2d(streams_.copy_h2d());

        bf16* d_inp = d_backbone_inp_[slot_idx];

        // 3. Dispatch 3 independent frontend towers in parallel on dedicated CUDA Streams
        if (plan.num_text_tokens > 0) {
            slot.wait_h2d_on(streams_.text());
            launch_text_embed_scatter(
                weights_.tok_embd,
                plan.dev_text_token_ids,
                plan.dev_text_dst_slots,
                d_inp,
                plan.num_text_tokens,
                cfg_.hidden_size,
                embed_scale,
                streams_.text());
            slot.record_text_done(streams_.text());
        }

        if (!plan.vision_items.empty()) {
            slot.wait_h2d_on(streams_.vision());
            if (opts_.enable_fp8 && weights_.vision.has_mxfp8()) {
                vision_.forward_mxfp8(plan.vision_items, d_inp, vision_arena_, streams_.vision());
            } else if (opts_.enable_fp8 && weights_.vision.has_fp8()) {
                vision_.forward_fp8(plan.vision_items, d_inp, vision_arena_, streams_.vision());
            } else {
                vision_.forward(plan.vision_items, d_inp, vision_arena_, streams_.vision());
            }
            slot.record_vision_done(streams_.vision());
        }

        if (!plan.audio_items.empty()) {
            slot.wait_h2d_on(streams_.audio());
            if (opts_.enable_fp8 && weights_.audio.has_fp8()) {
                audio_.forward_fp8(plan.audio_items, d_inp, audio_arena_, streams_.audio());
            } else {
                audio_.forward(plan.audio_items, d_inp, audio_arena_, streams_.audio());
            }
            slot.record_audio_done(streams_.audio());
        }

        // 4. Unified 24-Layer Bidirectional Backbone (waits for active frontend towers)
        slot.wait_frontend_on(streams_.backbone());
        PackedBatchView view{
            d_inp,
            plan.dev_cu_seqlens,
            plan.dev_pos_ids,
            plan.batch_size,
            plan.total_tokens,
            plan.max_seqlen,
        };
        run_backbone_maybe_graph(slot_idx, view, d_emb_out_[slot_idx], mrl_dim);
        slot.record_backbone_done(streams_.backbone());

        // 5. Async D2H copy of final unit embeddings into pinned slot
        const size_t emb_bytes = static_cast<size_t>(plan.batch_size) * mrl_dim * sizeof(float);
        EG2_CUDA_CHECK(cudaMemcpyAsync(h_emb_pinned_[slot_idx], d_emb_out_[slot_idx],
                                       emb_bytes, cudaMemcpyDeviceToHost, streams_.backbone()));
        EG2_CUDA_CHECK(cudaEventRecord(d2h_done_[slot_idx], streams_.backbone()));

        inflight[slot_idx] = InFlight{true, bi, plan.batch_size};
    }

    // Drain remaining in-flight slots
    drain_slot(0);
    drain_slot(1);
    return results;
}

} // namespace eg2
