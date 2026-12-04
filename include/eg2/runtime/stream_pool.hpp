#pragma once

#include "eg2/common.hpp"

namespace eg2 {

// Dedicated non-blocking CUDA streams for DMA + 3-tower parallel frontend + unified backbone.
class StreamPool {
public:
    StreamPool();
    ~StreamPool();

    StreamPool(const StreamPool&)            = delete;
    StreamPool& operator=(const StreamPool&) = delete;

    cudaStream_t copy_h2d() const noexcept { return copy_h2d_; }
    cudaStream_t text() const noexcept { return text_; }
    cudaStream_t vision() const noexcept { return vision_; }
    cudaStream_t audio() const noexcept { return audio_; }
    cudaStream_t backbone() const noexcept { return backbone_; }

    void sync_all() const;

private:
    cudaStream_t copy_h2d_ = nullptr;
    cudaStream_t text_     = nullptr;
    cudaStream_t vision_   = nullptr;
    cudaStream_t audio_    = nullptr;
    cudaStream_t backbone_ = nullptr;
};

} // namespace eg2
