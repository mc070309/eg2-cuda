#pragma once

#include "eg2/common.hpp"
#include <cstddef>
#include <stdexcept>

namespace eg2 {

// Static bump-pointer GPU scratchpad arena.
// Zero cudaMalloc/cudaFree during inference; all sub-allocations are 256B aligned.
class GpuArena {
public:
    explicit GpuArena(size_t capacity_bytes);
    ~GpuArena();

    GpuArena(const GpuArena&)            = delete;
    GpuArena& operator=(const GpuArena&) = delete;

    void* alloc_bytes(size_t bytes, size_t align = kGpuAlignBytes);

    template <typename T>
    T* alloc(size_t count, size_t align = kGpuAlignBytes) {
        return static_cast<T*>(alloc_bytes(count * sizeof(T), align));
    }

    size_t save() const noexcept { return offset_; }
    void   restore(size_t checkpoint) noexcept { offset_ = checkpoint; }
    void   reset() noexcept { offset_ = 0; }

    size_t capacity_bytes() const noexcept { return capacity_; }
    size_t used_bytes() const noexcept { return offset_; }
    size_t peak_bytes() const noexcept { return peak_; }

    class Scope {
    public:
        explicit Scope(GpuArena& arena) noexcept : arena_(arena), mark_(arena.save()) {}
        ~Scope() { arena_.restore(mark_); }
        Scope(const Scope&)            = delete;
        Scope& operator=(const Scope&) = delete;

    private:
        GpuArena& arena_;
        size_t    mark_;
    };

private:
    std::byte* base_     = nullptr;
    size_t     capacity_ = 0;
    size_t     offset_   = 0;
    size_t     peak_     = 0;
};

} // namespace eg2
