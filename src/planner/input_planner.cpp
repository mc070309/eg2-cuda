#include "eg2/planner/input_planner.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace eg2 {

PlannedBatch InputPlanner::plan_and_pack(const std::vector<MultimodalRequest>& requests,
                                         PingPongSlot& slot) const {
    PlannedBatch plan;
    plan.batch_size = static_cast<int32_t>(requests.size());
    if (plan.batch_size == 0) {
        return plan;
    }

    // Pass 1: count exact sizes so we can allocate contiguous slices in PingPongSlot.
    int32_t total_tokens        = 0;
    int32_t total_text_tokens   = 0;
    int32_t total_vision_tokens = 0;
    int32_t total_audio_tokens  = 0;
    size_t  total_image_bytes   = 0;
    size_t  total_audio_floats  = 0;
    size_t  num_images          = 0;
    size_t  num_audios          = 0;

    for (const auto& req : requests) {
        int32_t seq_len = 0;
        for (const auto& chunk : req.chunks) {
            switch (chunk.kind) {
                case ChunkKind::Text: {
                    seq_len           += chunk.num_tokens;
                    total_text_tokens += chunk.num_tokens;
                    break;
                }
                case ChunkKind::ImageUint8: {
                    const int32_t n_img = cfg_.vision_output_tokens(chunk.height, chunk.width);
                    if (n_img <= 0) {
                        throw std::invalid_argument("Invalid image dimensions for VisionTower");
                    }
                    if (chunk.add_delimiters) {
                        seq_len           += 2;
                        total_text_tokens += 2;
                    }
                    seq_len             += n_img;
                    total_vision_tokens += n_img;
                    total_image_bytes   += align_up(static_cast<size_t>(chunk.height) * chunk.width * 3, 16);
                    ++num_images;
                    break;
                }
                case ChunkKind::AudioMel: {
                    const int32_t n_aud = cfg_.audio_output_tokens(chunk.mel_frames);
                    if (n_aud <= 0 || chunk.mel_bins <= 0) {
                        throw std::invalid_argument("Invalid audio Mel dimensions for AudioTower");
                    }
                    if (chunk.add_delimiters) {
                        seq_len           += 2;
                        total_text_tokens += 2;
                    }
                    seq_len            += n_aud;
                    total_audio_tokens += n_aud;
                    total_audio_floats += align_up(static_cast<size_t>(chunk.mel_frames) * chunk.mel_bins, 4);
                    ++num_audios;
                    break;
                }
            }
        }
        if (seq_len > cfg_.max_seq_len) {
            throw std::invalid_argument("Request sequence length exceeds ModelConfig::max_seq_len");
        }
        plan.max_seqlen = std::max(plan.max_seqlen, seq_len);
        total_tokens   += seq_len;
    }

    plan.total_tokens        = total_tokens;
    plan.num_text_tokens     = total_text_tokens;
    plan.total_vision_tokens = total_vision_tokens;
    plan.total_audio_tokens  = total_audio_tokens;
    plan.vision_items.reserve(num_images);
    plan.audio_items.reserve(num_audios);

    // Allocate contiguous slices in PingPongSlot (Host Pinned -> 1-to-1 mirrored Device offsets)
    auto cu_seqlens_s = slot.alloc<int32_t>(static_cast<size_t>(plan.batch_size) + 1);
    auto pos_ids_s    = slot.alloc<int32_t>(static_cast<size_t>(total_tokens));
    auto text_ids_s   = slot.alloc<int32_t>(static_cast<size_t>(total_text_tokens));
    auto text_dst_s   = slot.alloc<int32_t>(static_cast<size_t>(total_text_tokens));
    auto img_blob_s   = slot.alloc<uint8_t>(total_image_bytes);
    auto aud_blob_s   = slot.alloc<float>(total_audio_floats);

    plan.dev_cu_seqlens     = cu_seqlens_s.dev_ptr;
    plan.dev_pos_ids        = pos_ids_s.dev_ptr;
    plan.dev_text_token_ids = text_ids_s.dev_ptr;
    plan.dev_text_dst_slots = text_dst_s.dev_ptr;

    // Pass 2: populate packed metadata and stage raw image/audio bytes into Pinned Memory.
    int32_t global_tok = 0;
    int32_t text_idx   = 0;
    size_t  img_byte_cursor  = 0;
    size_t  aud_float_cursor = 0;

    cu_seqlens_s.host_ptr[0] = 0;

    for (int32_t b = 0; b < plan.batch_size; ++b) {
        int32_t local_pos = 0;
        const auto& req = requests[b];

        auto emit_text_token = [&](int32_t token_id) {
            text_ids_s.host_ptr[text_idx] = token_id;
            text_dst_s.host_ptr[text_idx] = global_tok;
            pos_ids_s.host_ptr[global_tok] = local_pos;
            ++text_idx;
            ++global_tok;
            ++local_pos;
        };

        for (const auto& chunk : req.chunks) {
            switch (chunk.kind) {
                case ChunkKind::Text: {
                    for (int32_t i = 0; i < chunk.num_tokens; ++i) {
                        emit_text_token(chunk.token_ids[i]);
                    }
                    break;
                }
                case ChunkKind::ImageUint8: {
                    if (chunk.add_delimiters) {
                        emit_text_token(cfg_.boi_token_id);
                    }
                    const int32_t n_img  = cfg_.vision_output_tokens(chunk.height, chunk.width);
                    const size_t  nbytes = static_cast<size_t>(chunk.height) * chunk.width * 3;
                    if (chunk.rgb_data != nullptr) {
                        std::memcpy(img_blob_s.host_ptr + img_byte_cursor, chunk.rgb_data, nbytes);
                    }
                    VisionItemDesc desc;
                    desc.dev_rgb_ptr    = img_blob_s.dev_ptr + img_byte_cursor;
                    desc.height         = chunk.height;
                    desc.width          = chunk.width;
                    desc.dst_offset     = global_tok;
                    desc.num_out_tokens = n_img;
                    plan.vision_items.push_back(desc);

                    img_byte_cursor += align_up(nbytes, 16);
                    for (int32_t i = 0; i < n_img; ++i) {
                        pos_ids_s.host_ptr[global_tok++] = local_pos++;
                    }
                    if (chunk.add_delimiters) {
                        emit_text_token(cfg_.eoi_token_id);
                    }
                    break;
                }
                case ChunkKind::AudioMel: {
                    if (chunk.add_delimiters) {
                        emit_text_token(cfg_.boa_token_id);
                    }
                    const int32_t n_aud   = cfg_.audio_output_tokens(chunk.mel_frames);
                    const size_t  nfloats = static_cast<size_t>(chunk.mel_frames) * chunk.mel_bins;
                    if (chunk.mel_data != nullptr) {
                        std::memcpy(aud_blob_s.host_ptr + aud_float_cursor,
                                    chunk.mel_data, nfloats * sizeof(float));
                    }
                    AudioItemDesc desc;
                    desc.dev_mel_ptr    = aud_blob_s.dev_ptr + aud_float_cursor;
                    desc.mel_frames     = chunk.mel_frames;
                    desc.mel_bins       = chunk.mel_bins;
                    desc.dst_offset     = global_tok;
                    desc.num_out_tokens = n_aud;
                    plan.audio_items.push_back(desc);

                    aud_float_cursor += align_up(nfloats, 4);
                    for (int32_t i = 0; i < n_aud; ++i) {
                        pos_ids_s.host_ptr[global_tok++] = local_pos++;
                    }
                    if (chunk.add_delimiters) {
                        emit_text_token(cfg_.eoa_token_id);
                    }
                    break;
                }
            }
        }
        cu_seqlens_s.host_ptr[b + 1] = global_tok;
    }

    plan.staged_bytes = slot.used_bytes;
    return plan;
}

} // namespace eg2
