#pragma once

#include "eg2/common.hpp"
#include "eg2/engine.hpp"
#include "eg2/loader/gguf.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace eg2 {

struct LoadOptions {
    bool build_bf16  = true;  // Keep BF16 linear weights on GPU
    bool build_fp8   = true;  // Quantize linear weights to Per-Tensor FP8 E4M3 on GPU
    bool build_mxfp8 = true;  // Quantize Backbone linear weights to Blackwell Native MXFP8 (VEC32_UE8M0)
};

// RAII owner of all GPU weight allocations loaded from GGUF files.
struct LoadedModel {
    ModelConfig        cfg;
    EngineWeights      weights;
    std::vector<void*> gpu_allocs;
    size_t             total_vram_bytes = 0;

    LoadedModel() = default;
    ~LoadedModel();

    LoadedModel(const LoadedModel&)            = delete;
    LoadedModel& operator=(const LoadedModel&) = delete;
    LoadedModel(LoadedModel&& other) noexcept;
    LoadedModel& operator=(LoadedModel&& other) noexcept;

    void clear();
};

// Load EmbeddingGemma 2 Text Backbone GGUF (`general.architecture == "gemma-embedding2"`).
// Performs offline Q+K+V & Gate+Up weight fusion and optional GPU FP8 / Blackwell MXFP8 quantization.
LoadedModel load_backbone_gguf(const std::string& gguf_path, const LoadOptions& opts = {});

// Load multimodal projector GGUF (Vision `gemma4v` and/or Audio `gemma4a`) into an existing LoadedModel.
// Performs offline PatchProj/Conv2D/DWConv transposes, Q+K+V & Gate+Up fusion, ClippableLinear clamp
// extraction, Audio sinusoidal RPE constant-folding, and optional GPU FP8 quantization.
void load_mmproj_gguf(const std::string& mmproj_path, LoadedModel& model, const LoadOptions& opts = {});

} // namespace eg2
