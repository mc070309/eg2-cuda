#pragma once

#include "eg2/common.hpp"
#include "eg2/runtime/ping_pong.hpp"

#include <cstdint>
#include <vector>

namespace eg2 {

enum class ChunkKind : uint8_t {
    Text = 0,
    ImageUint8 = 1,
    AudioMel = 2,
};

// Host-side chunk inside a single multimodal request.
struct InputChunk {
    ChunkKind kind = ChunkKind::Text;

    // Text payload
    const int32_t* token_ids  = nullptr;
    int32_t        num_tokens = 0;

    // Image payload (packed RGB uint8 [height, width, 3])
    const uint8_t* rgb_data = nullptr;
    int32_t        height   = 0;
    int32_t        width    = 0;

    // Audio payload (Mel spectrogram float32 [mel_frames, mel_bins])
    const float*   mel_data   = nullptr;
    int32_t        mel_frames = 0;
    int32_t        mel_bins   = 0;

    // Auto-insert <start_of_image>/<end_of_image> or <start_of_audio>/<end_of_audio>
    bool add_delimiters = true;

    static InputChunk make_text(const int32_t* ids, int32_t n) {
        InputChunk c;
        c.kind       = ChunkKind::Text;
        c.token_ids  = ids;
        c.num_tokens = n;
        return c;
    }

    static InputChunk make_image(const uint8_t* rgb, int32_t h, int32_t w, bool delimiters = true) {
        InputChunk c;
        c.kind           = ChunkKind::ImageUint8;
        c.rgb_data       = rgb;
        c.height         = h;
        c.width          = w;
        c.add_delimiters = delimiters;
        return c;
    }

    static InputChunk make_audio(const float* mel, int32_t frames, int32_t bins, bool delimiters = true) {
        InputChunk c;
        c.kind           = ChunkKind::AudioMel;
        c.mel_data       = mel;
        c.mel_frames     = frames;
        c.mel_bins       = bins;
        c.add_delimiters = delimiters;
        return c;
    }
};

struct MultimodalRequest {
    std::vector<InputChunk> chunks;
};

// Per-image task descriptor handed to VisionTower (points into PingPongSlot device_buf).
struct VisionItemDesc {
    const uint8_t* dev_rgb_ptr    = nullptr; // [height, width, 3]
    int32_t        height         = 0;
    int32_t        width          = 0;
    int32_t        dst_offset     = 0;       // Contiguous slot offset in backbone_inp
    int32_t        num_out_tokens = 0;
};

// Per-audio task descriptor handed to AudioTower (points into PingPongSlot device_buf).
struct AudioItemDesc {
    const float*   dev_mel_ptr    = nullptr; // [mel_frames, mel_bins]
    int32_t        mel_frames     = 0;
    int32_t        mel_bins       = 0;
    int32_t        dst_offset     = 0;       // Contiguous slot offset in backbone_inp
    int32_t        num_out_tokens = 0;
};

// Output of CPU InputPlanner: all device pointers inside the target PingPongSlot
// ready to dispatch across copy_h2d + text + vision + audio + backbone streams.
struct PlannedBatch {
    int32_t batch_size   = 0;
    int32_t total_tokens = 0;
    int32_t max_seqlen   = 0;

    // Unified backbone sequence metadata (device pointers inside PingPongSlot)
    const int32_t* dev_cu_seqlens = nullptr; // [batch_size + 1]
    const int32_t* dev_pos_ids    = nullptr; // [total_tokens]

    // Text tower task list
    const int32_t* dev_text_token_ids = nullptr; // [num_text_tokens]
    const int32_t* dev_text_dst_slots = nullptr; // [num_text_tokens]
    int32_t        num_text_tokens    = 0;

    // Vision tower task list (host vector of descriptors referencing device RGB pointers)
    std::vector<VisionItemDesc> vision_items;
    int32_t                     total_vision_tokens = 0;

    // Audio tower task list (host vector of descriptors referencing device Mel pointers)
    std::vector<AudioItemDesc>  audio_items;
    int32_t                     total_audio_tokens = 0;

    size_t staged_bytes = 0;
};

class InputPlanner {
public:
    explicit InputPlanner(const ModelConfig& cfg) noexcept : cfg_(cfg) {}

    // Inspect all requests, compute exact slot offsets for Text/Vision/Audio,
    // and pack metadata + raw payloads contiguously into `slot.host_pinned`.
    PlannedBatch plan_and_pack(const std::vector<MultimodalRequest>& requests,
                               PingPongSlot& slot) const;

private:
    ModelConfig cfg_;
};

} // namespace eg2
