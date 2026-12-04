#include "eg2/runtime/ping_pong.hpp"

namespace eg2 {

void PingPongSlot::wait_free_on_host() {
    if (!in_flight) {
        return;
    }
    if (has_text) {
        EG2_CUDA_CHECK(cudaEventSynchronize(text_done));
    }
    if (has_vision) {
        EG2_CUDA_CHECK(cudaEventSynchronize(vision_done));
    }
    if (has_audio) {
        EG2_CUDA_CHECK(cudaEventSynchronize(audio_done));
    }
    if (has_backbone) {
        EG2_CUDA_CHECK(cudaEventSynchronize(backbone_done));
    }
    if (!has_text && !has_vision && !has_audio && !has_backbone) {
        EG2_CUDA_CHECK(cudaEventSynchronize(h2d_done));
    }
    in_flight = false;
}

void PingPongSlot::submit_h2d(cudaStream_t copy_stream) {
    if (used_bytes > 0) {
        EG2_CUDA_CHECK(cudaMemcpyAsync(device_buf, host_pinned, used_bytes,
                                       cudaMemcpyHostToDevice, copy_stream));
    }
    EG2_CUDA_CHECK(cudaEventRecord(h2d_done, copy_stream));
    in_flight = true;
}

void PingPongSlot::wait_h2d_on(cudaStream_t compute_stream) const {
    EG2_CUDA_CHECK(cudaStreamWaitEvent(compute_stream, h2d_done, 0));
}

void PingPongSlot::record_text_done(cudaStream_t text_stream) {
    has_text = true;
    EG2_CUDA_CHECK(cudaEventRecord(text_done, text_stream));
}

void PingPongSlot::record_vision_done(cudaStream_t vision_stream) {
    has_vision = true;
    EG2_CUDA_CHECK(cudaEventRecord(vision_done, vision_stream));
}

void PingPongSlot::record_audio_done(cudaStream_t audio_stream) {
    has_audio = true;
    EG2_CUDA_CHECK(cudaEventRecord(audio_done, audio_stream));
}

void PingPongSlot::record_backbone_done(cudaStream_t backbone_stream) {
    has_backbone = true;
    EG2_CUDA_CHECK(cudaEventRecord(backbone_done, backbone_stream));
}

void PingPongSlot::wait_frontend_on(cudaStream_t backbone_stream) const {
    if (has_text) {
        EG2_CUDA_CHECK(cudaStreamWaitEvent(backbone_stream, text_done, 0));
    }
    if (has_vision) {
        EG2_CUDA_CHECK(cudaStreamWaitEvent(backbone_stream, vision_done, 0));
    }
    if (has_audio) {
        EG2_CUDA_CHECK(cudaStreamWaitEvent(backbone_stream, audio_done, 0));
    }
}

PingPongBuffer::PingPongBuffer(size_t slot_capacity_bytes) {
    const size_t cap = align_up(slot_capacity_bytes);
    for (int i = 0; i < kNumSlots; ++i) {
        auto& s = slots_[i];
        s.capacity_bytes = cap;
        EG2_CUDA_CHECK(cudaMallocHost(&s.host_pinned, cap));
        EG2_CUDA_CHECK(cudaMalloc(&s.device_buf, cap));
        EG2_CUDA_CHECK(cudaEventCreateWithFlags(&s.h2d_done,      cudaEventDisableTiming));
        EG2_CUDA_CHECK(cudaEventCreateWithFlags(&s.text_done,     cudaEventDisableTiming));
        EG2_CUDA_CHECK(cudaEventCreateWithFlags(&s.vision_done,   cudaEventDisableTiming));
        EG2_CUDA_CHECK(cudaEventCreateWithFlags(&s.audio_done,    cudaEventDisableTiming));
        EG2_CUDA_CHECK(cudaEventCreateWithFlags(&s.backbone_done, cudaEventDisableTiming));
    }
}

PingPongBuffer::~PingPongBuffer() {
    for (int i = 0; i < kNumSlots; ++i) {
        auto& s = slots_[i];
        if (s.h2d_done)      cudaEventDestroy(s.h2d_done);
        if (s.text_done)     cudaEventDestroy(s.text_done);
        if (s.vision_done)   cudaEventDestroy(s.vision_done);
        if (s.audio_done)    cudaEventDestroy(s.audio_done);
        if (s.backbone_done) cudaEventDestroy(s.backbone_done);
        if (s.device_buf)    cudaFree(s.device_buf);
        if (s.host_pinned)   cudaFreeHost(s.host_pinned);
    }
}

PingPongSlot& PingPongBuffer::acquire_next_slot() {
    PingPongSlot& s = slots_[cursor_ & 1];
    ++cursor_;
    s.wait_free_on_host();
    s.reset_cursor();
    return s;
}

} // namespace eg2
