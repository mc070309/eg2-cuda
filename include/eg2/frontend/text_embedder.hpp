#pragma once

#include "eg2/common.hpp"

namespace eg2 {

// Fused Text Embedding Gather + *sqrt(hidden_size) + Zero-Copy Scatter.
// Reads `tok_embd[token_ids[i], :]`, scales by `embed_scale` (sqrt(512)),
// and writes directly into `backbone_inp[dst_slots[i], :]`.
void launch_text_embed_scatter(
    const bf16*    tok_embd,      // [vocab_size, hidden_size]
    const int32_t* token_ids,     // [num_text_tokens]
    const int32_t* dst_slots,     // [num_text_tokens]
    bf16*          backbone_inp,  // [total_tokens, hidden_size]
    int32_t        num_text_tokens,
    int32_t        hidden_size,
    float          embed_scale,
    cudaStream_t   stream);

} // namespace eg2
