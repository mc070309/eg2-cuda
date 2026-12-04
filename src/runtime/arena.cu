#include "eg2/runtime/arena.hpp"

#include <algorithm>
#include <cstdio>

namespace eg2 {

GpuArena::GpuArena(size_t capacity_bytes) : capacity_(align_up(capacity_bytes)) {
    if (capacity_ > 0) {
        EG2_CUDA_CHECK(cudaMalloc(&base_, capacity_));
    }
}

GpuArena::~GpuArena() {
    if (base_ != nullptr) {
        cudaFree(base_);
        base_ = nullptr;
    }
}

void* GpuArena::alloc_bytes(size_t bytes, size_t align) {
    if (bytes == 0) {
        return nullptr;
    }
    const size_t aligned_off = align_up(offset_, align);
    const size_t next_off    = aligned_off + bytes;
    if (next_off > capacity_) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "GpuArena OOM: requested %zu bytes at offset %zu, capacity %zu bytes",
                      bytes, aligned_off, capacity_);
        throw std::runtime_error(buf);
    }
    offset_ = next_off;
    peak_   = std::max(peak_, offset_);
    return base_ + aligned_off;
}

} // namespace eg2
