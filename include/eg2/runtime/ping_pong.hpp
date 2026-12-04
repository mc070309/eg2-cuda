#pragma once

#include "eg2/common.hpp"
#include "eg2/runtime/stream_pool.hpp"

#include <cstddef>
#include <cstdint>

namespace eg2 {

// One slot in the 2-slot H2D Ping-Pong staging buffer positioned BEFORE
// the 3 frontend towers' preprocessing.
//
// Host packs all batch metadata + raw inputs (token_ids, uint8 images, audio mels)
// contiguously into `host_pinned`, then issues ONE cudaMemcpyAsync into `device_buf`.
// As soon as the active frontend streams finish reading `device_buf`, the slot is
// released for the next H2D batch—even while the 24-layer backbone is still running.
struct PingPongSlot {
    std::byte*  host_pinned    = nullptr;
    std::byte*  device_buf     = nullptr;
    size_t      capacity_bytes = 0;
    size_t      used_bytes     = 0;

    cudaEvent_t h2d_done       = nullptr;
    cudaEvent_t text_done      = nullptr;
    cudaEvent_t vision_done    = nullptr;
    cudaEvent_t audio_done     = nullptr;
    cudaEvent_t backbone_done  = nullptr;

    bool        has_text       = false;
    bool        has_vision     = false;
    bool        has_audio      = false;
    bool        has_backbone   = false;
    bool        in_flight      = false;

    template <typename T>
    struct Slice {
        T*     host_ptr = nullptr;
        T*     dev_ptr  = nullptr;
        size_t count    = 0;
    };

    void reset_cursor() noexcept {
        used_bytes   = 0;
        has_text     = false;
        has_vision   = false;
        has_audio    = false;
        has_backbone = false;
    }

    template <typename T>
    Slice<T> alloc(size_t count, size_t align = 16) {
        if (count == 0) {
            return {};
        }
        const size_t off  = align_up(used_bytes, align);
        const size_t size = count * sizeof(T);
        if (off + size > capacity_bytes) {
            throw std::runtime_error("PingPongSlot staging buffer overflow");
        }
        used_bytes = off + size;
        return Slice<T>{
            reinterpret_cast<T*>(host_pinned + off),
            reinterpret_cast<T*>(device_buf + off),
            count,
        };
    }

    // Host waits only until previous frontend consumers of THIS slot finish reading it.
    void wait_free_on_host();

    // Submit a single contiguous async DMA transfer for the packed batch.
    void submit_h2d(cudaStream_t copy_stream);

    // Gate a frontend compute stream on this slot's H2D completion.
    void wait_h2d_on(cudaStream_t compute_stream) const;

    // Record per-tower completion so BOTH Backbone and the next H2D cycle know when done.
    void record_text_done(cudaStream_t text_stream);
    void record_vision_done(cudaStream_t vision_stream);
    void record_audio_done(cudaStream_t audio_stream);

    // Optional: record if Backbone directly reads cu_seqlens/pos_ids from this slot.
    void record_backbone_done(cudaStream_t backbone_stream);

    // Gate backbone stream until all active frontend towers for this slot complete.
    void wait_frontend_on(cudaStream_t backbone_stream) const;
};

class PingPongBuffer {
public:
    static constexpr int kNumSlots = 2;

    explicit PingPongBuffer(size_t slot_capacity_bytes);
    ~PingPongBuffer();

    PingPongBuffer(const PingPongBuffer&)            = delete;
    PingPongBuffer& operator=(const PingPongBuffer&) = delete;

    // Acquire the next slot (alternating 0 <-> 1), waiting on host if still read by GPU frontend.
    PingPongSlot& acquire_next_slot();

    PingPongSlot& slot(int idx) noexcept { return slots_[idx & 1]; }
    int           current_index() const noexcept { return (cursor_ - 1) & 1; }

private:
    PingPongSlot slots_[kNumSlots]{};
    int          cursor_ = 0;
};

} // namespace eg2
