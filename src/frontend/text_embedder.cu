#include "eg2/frontend/text_embedder.hpp"

#include <stdexcept>

namespace eg2 {

namespace {

// 128-bit vectorized (uint4 = 8 x bf16) gather + scale + scatter kernel.
// Mapping: 1 warp (32 threads) processes 1 token; 4 warps (128 threads) per block.
// For hidden_size = 512: 512 / 8 = 64 uint4 chunks -> exactly 2 coalesced 128-bit loads/stores per lane.
__global__ void text_embed_scatter_vec8_kernel(
    const bf16*    __restrict__ tok_embd,
    const int32_t* __restrict__ token_ids,
    const int32_t* __restrict__ dst_slots,
    bf16*          __restrict__ backbone_inp,
    int32_t                     num_text_tokens,
    int32_t                     hidden_vec8, // hidden_size / 8
    float                       embed_scale) {

    constexpr int kWarpSize = 32;
    const int warp_in_block = threadIdx.x / kWarpSize;
    const int lane          = threadIdx.x & (kWarpSize - 1);
    const int warps_per_blk = blockDim.x / kWarpSize;
    const int tok_idx       = blockIdx.x * warps_per_blk + warp_in_block;

    if (tok_idx >= num_text_tokens) {
        return;
    }

    const int64_t tid = token_ids[tok_idx];
    const int64_t dst = dst_slots[tok_idx];

    const uint4* src_row = reinterpret_cast<const uint4*>(tok_embd)     + tid * hidden_vec8;
    uint4*       dst_row = reinterpret_cast<uint4*>(backbone_inp)       + dst * hidden_vec8;

    for (int v = lane; v < hidden_vec8; v += kWarpSize) {
        uint4 raw = __ldg(src_row + v);

        // Unpack 4 x bfloat162 -> FP32 multiply by sqrt(D) -> round-to-nearest BF16
        __nv_bfloat162* pairs = reinterpret_cast<__nv_bfloat162*>(&raw);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 f = __bfloat1622float2(pairs[p]);
            f.x *= embed_scale;
            f.y *= embed_scale;
            pairs[p] = __float22bfloat162_rn(f);
        }

        dst_row[v] = raw;
    }
}

} // namespace

void launch_text_embed_scatter(
    const bf16*    tok_embd,
    const int32_t* token_ids,
    const int32_t* dst_slots,
    bf16*          backbone_inp,
    int32_t        num_text_tokens,
    int32_t        hidden_size,
    float          embed_scale,
    cudaStream_t   stream) {
    if (num_text_tokens <= 0) {
        return;
    }
    if ((hidden_size % 8) != 0) {
        throw std::invalid_argument("launch_text_embed_scatter requires hidden_size % 8 == 0");
    }

    constexpr int kWarpsPerBlock = 4;
    constexpr int kThreads       = kWarpsPerBlock * 32;
    const int     blocks         = (num_text_tokens + kWarpsPerBlock - 1) / kWarpsPerBlock;

    text_embed_scatter_vec8_kernel<<<blocks, kThreads, 0, stream>>>(
        tok_embd,
        token_ids,
        dst_slots,
        backbone_inp,
        num_text_tokens,
        hidden_size / 8,
        embed_scale);
    EG2_CUDA_CHECK(cudaGetLastError());
}

} // namespace eg2
