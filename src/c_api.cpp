#include "eg2/c_api.h"

#include "eg2/engine.hpp"
#include "eg2/loader/model_loader.hpp"

#include <algorithm>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

struct eg2_engine_handle {
    eg2::LoadedModel                model;
    std::unique_ptr<eg2::EG2Engine> engine;
    int32_t                         max_tokens_per_batch = 8192;
    int32_t                         max_requests_per_batch = 128;
};

namespace {

thread_local std::string g_last_error;

void set_error(const std::string& msg) {
    g_last_error = msg;
}

} // namespace

extern "C" {

void eg2_default_options(eg2_create_options_t* out_opts) {
    if (!out_opts) return;
    out_opts->precision              = EG2_PRECISION_MXFP8;
    out_opts->enable_cuda_graph      = 1;
    out_opts->cuda_graph_max_tokens  = 512;
    out_opts->max_tokens_per_batch   = 8192;
    out_opts->max_requests_per_batch = 128;
    out_opts->arena_mb               = 512;
    out_opts->ping_pong_slot_mb      = 32;
}

const char* eg2_last_error(void) {
    return g_last_error.c_str();
}

eg2_engine_t* eg2_engine_create(
    const char*                 backbone_gguf_path,
    const char*                 mmproj_gguf_path,
    const eg2_create_options_t* opts_in) {
    g_last_error.clear();
    if (!backbone_gguf_path || backbone_gguf_path[0] == '\0') {
        set_error("backbone_gguf_path must be non-empty");
        return nullptr;
    }

    eg2_create_options_t opts{};
    eg2_default_options(&opts);
    if (opts_in) opts = *opts_in;

    try {
        eg2::LoadOptions bb_opts{};
        eg2::LoadOptions mm_opts{};
        if (opts.precision == EG2_PRECISION_BF16) {
            bb_opts = {true, false, false};
            mm_opts = {true, false, false};
        } else if (opts.precision == EG2_PRECISION_FP8) {
            bb_opts = {false, true, false};
            mm_opts = {false, true, false};
        } else {
            // Default: Blackwell Native Zero-Quant MXFP8 (Backbone + Vision) + FP8 (Audio)
            bb_opts = {false, false, true};
            mm_opts = {false, true, true};
        }

        auto handle = std::make_unique<eg2_engine_handle>();
        handle->model = eg2::load_backbone_gguf(backbone_gguf_path, bb_opts);
        if (mmproj_gguf_path && mmproj_gguf_path[0] != '\0') {
            eg2::load_mmproj_gguf(mmproj_gguf_path, handle->model, mm_opts);
        }

        eg2::EngineOptions eopts;
        eopts.enable_fp8             = (opts.precision != EG2_PRECISION_BF16);
        eopts.enable_cuda_graph      = (opts.enable_cuda_graph != 0);
        eopts.cuda_graph_max_tokens  = opts.cuda_graph_max_tokens > 0 ? opts.cuda_graph_max_tokens : 512;
        eopts.max_tokens_per_batch   = opts.max_tokens_per_batch > 0 ? opts.max_tokens_per_batch : 8192;
        eopts.max_requests_per_batch = opts.max_requests_per_batch > 0 ? opts.max_requests_per_batch : 128;
        eopts.arena_bytes            = static_cast<size_t>(std::max(128, opts.arena_mb)) * 1024ULL * 1024ULL;
        eopts.ping_pong_slot_bytes   = static_cast<size_t>(std::max(8, opts.ping_pong_slot_mb)) * 1024ULL * 1024ULL;

        handle->max_tokens_per_batch   = eopts.max_tokens_per_batch;
        handle->max_requests_per_batch = eopts.max_requests_per_batch;
        handle->engine = std::make_unique<eg2::EG2Engine>(handle->model.cfg, handle->model.weights, eopts);
        return handle.release();
    } catch (const std::exception& e) {
        set_error(e.what());
        return nullptr;
    } catch (...) {
        set_error("Unknown C++ exception in eg2_engine_create");
        return nullptr;
    }
}

void eg2_engine_destroy(eg2_engine_t* engine) {
    delete engine;
}

int32_t eg2_engine_get_info(const eg2_engine_t* engine, eg2_model_info_t* out_info) {
    g_last_error.clear();
    if (!engine || !out_info) {
        set_error("Invalid null pointer in eg2_engine_get_info");
        return -1;
    }
    const auto& cfg = engine->model.cfg;
    out_info->hidden_size        = cfg.hidden_size;
    out_info->output_dim         = cfg.output_dim;
    out_info->num_layers         = cfg.num_layers;
    out_info->vocab_size         = cfg.vocab_size;
    out_info->has_vision         = engine->model.weights.vision.layers.empty() ? 0 : 1;
    out_info->has_audio          = engine->model.weights.audio.layers.empty() ? 0 : 1;
    out_info->vision_num_layers  = static_cast<int32_t>(engine->model.weights.vision.layers.size());
    out_info->vision_patch_size  = cfg.vision_patch_size;
    out_info->vision_pool_kernel = cfg.vision_pool_kernel;
    out_info->audio_num_layers   = static_cast<int32_t>(engine->model.weights.audio.layers.size());
    out_info->audio_mel_bins     = cfg.audio_mel_bins;
    out_info->boi_token_id       = cfg.boi_token_id;
    out_info->eoi_token_id       = cfg.eoi_token_id;
    out_info->boa_token_id       = cfg.boa_token_id;
    out_info->eoa_token_id       = cfg.eoa_token_id;
    out_info->vram_bytes         = static_cast<uint64_t>(engine->model.total_vram_bytes);
    return 0;
}

int32_t eg2_engine_encode_batch(
    eg2_engine_t*        engine,
    const eg2_request_t* requests,
    int32_t              num_requests,
    int32_t              mrl_dim,
    float*               out_embeddings) {
    g_last_error.clear();
    if (!engine || !requests || !out_embeddings || num_requests <= 0) {
        set_error("Invalid argument in eg2_engine_encode_batch");
        return -1;
    }
    if (mrl_dim <= 0) mrl_dim = engine->model.cfg.output_dim;

    try {
        std::vector<eg2::MultimodalRequest> cpp_reqs(static_cast<size_t>(num_requests));
        for (int32_t r = 0; r < num_requests; ++r) {
            const auto& cr = requests[r];
            cpp_reqs[r].chunks.reserve(static_cast<size_t>(cr.num_chunks));
            for (int32_t c = 0; c < cr.num_chunks; ++c) {
                const auto& cc = cr.chunks[c];
                if (cc.kind == EG2_CHUNK_TEXT) {
                    cpp_reqs[r].chunks.push_back(eg2::InputChunk::make_text(cc.token_ids, cc.num_tokens));
                } else if (cc.kind == EG2_CHUNK_IMAGE_RGB) {
                    cpp_reqs[r].chunks.push_back(
                        eg2::InputChunk::make_image(cc.rgb_data, cc.height, cc.width, cc.add_delimiters != 0));
                } else if (cc.kind == EG2_CHUNK_AUDIO_MEL) {
                    cpp_reqs[r].chunks.push_back(
                        eg2::InputChunk::make_audio(cc.mel_data, cc.mel_frames, cc.mel_bins, cc.add_delimiters != 0));
                } else {
                    set_error("Unknown eg2_chunk_kind_t");
                    return -2;
                }
            }
        }

        auto emb = engine->engine->encode(cpp_reqs, mrl_dim);
        std::memcpy(out_embeddings, emb.data(), emb.size() * sizeof(float));
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -3;
    } catch (...) {
        set_error("Unknown C++ exception in eg2_engine_encode_batch");
        return -4;
    }
}

int32_t eg2_engine_encode_texts_pipelined(
    eg2_engine_t*  engine,
    const int32_t* flat_token_ids,
    const int32_t* seq_offsets,
    int32_t        num_seqs,
    int32_t        max_batch_tokens,
    int32_t        mrl_dim,
    float*         out_embeddings) {
    g_last_error.clear();
    if (!engine || !flat_token_ids || !seq_offsets || !out_embeddings || num_seqs <= 0) {
        set_error("Invalid argument in eg2_engine_encode_texts_pipelined");
        return -1;
    }
    if (mrl_dim <= 0) mrl_dim = engine->model.cfg.output_dim;
    const int32_t tok_cap = std::min(
        max_batch_tokens > 0 ? max_batch_tokens : 4096,
        engine->max_tokens_per_batch);
    const int32_t req_cap = engine->max_requests_per_batch;

    try {
        std::vector<std::vector<eg2::MultimodalRequest>> batches;
        std::vector<eg2::MultimodalRequest> cur_batch;
        int32_t cur_tokens = 0;

        for (int32_t i = 0; i < num_seqs; ++i) {
            const int32_t start = seq_offsets[i];
            const int32_t len   = seq_offsets[i + 1] - start;
            if (len <= 0) {
                set_error("Empty token sequence at index " + std::to_string(i));
                return -2;
            }
            if (len > tok_cap) {
                set_error("Sequence length " + std::to_string(len) + " exceeds max_batch_tokens " + std::to_string(tok_cap));
                return -2;
            }
            if (!cur_batch.empty() &&
                (cur_tokens + len > tok_cap || static_cast<int32_t>(cur_batch.size()) >= req_cap)) {
                batches.push_back(std::move(cur_batch));
                cur_batch.clear();
                cur_tokens = 0;
            }
            eg2::MultimodalRequest req;
            req.chunks.push_back(eg2::InputChunk::make_text(flat_token_ids + start, len));
            cur_batch.push_back(std::move(req));
            cur_tokens += len;
        }
        if (!cur_batch.empty()) {
            batches.push_back(std::move(cur_batch));
        }

        auto results = engine->engine->encode_pipelined(batches, mrl_dim);
        float* dst = out_embeddings;
        for (const auto& b_out : results) {
            std::memcpy(dst, b_out.data(), b_out.size() * sizeof(float));
            dst += b_out.size();
        }
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -3;
    } catch (...) {
        set_error("Unknown C++ exception in eg2_engine_encode_texts_pipelined");
        return -4;
    }
}

} // extern "C"
