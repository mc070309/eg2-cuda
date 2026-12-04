# eg2-cuda

High-performance native **CUDA C++** inference engine for Google's multimodal **EmbeddingGemma 2** (~740M parameters: 270M 24-layer bidirectional text backbone + 170M 12-layer Vision ViT + 300M 12-layer Audio Conformer), engineered specifically for **NVIDIA Blackwell (`sm_120`)** GPUs.

## Highlights

- **Blackwell Native Zero-Quantization MXFP8 (`VEC32_UE8M0`) Backbone**
  - Uses cuBLASLt native block-scaled FP8 (`CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0`, 32-element UE8M0 micro-scaling) with register-resident fused epilogues (`PostNorm + Residual + PreNorm -> MXFP8`, `GeGLU -> MXFP8`, and `FP8 FlashAttention -> MXFP8`), eliminating **all** standalone quantization kernels across all 24 layers.
- **Custom Blackwell `m16n8k32.e4m3` Bidirectional FlashAttention**
  - Native varlen `cu_seqlens` packed attention supporting symmetric Sliding Window Attention (`SWA=512`, `d=256`) and Global Attention (`d=512`) with 2D-tiled Split-D kernels, online dual-rescaling, and 6-in-1 fused `QKV Norm + 1D/2D RoPE + FP8 Quantize`.
- **Full 3-Modality Concurrent Frontend + 2-Slot Ping-Pong Pipeline**
  - Dedicated CUDA streams for Text Embed Scatter, Vision ViT (`gemma4v`, 2D RoPE + `ClippableLinear`), and Audio Conformer (`gemma4a`, SSCP Conv2D + chunked sinusoidal RPE + depthwise Conv1D), overlapped with 2-slot pinned Host↔Device DMA and automatic CUDA Graph capture (`T ≤ 512`).
- **Zero-Dependency GGUF Loader**
  - Drop-in support for `llama.cpp` `gemma-embedding2` backbone GGUFs and `gemma4v`/`gemma4a` `mmproj` GGUFs (`BF16`, `F16`, `F32`, `Q8_0`) with offline `Q+K+V` / `Gate+Up` fusion, Conv2D/PatchProj HWC transposes, Audio RPE constant-folding, and on-GPU FP8/MXFP8 quantization.
- **Exact 24-Layer Parity with `llama.cpp`**
  - Verified against official `llama-embedding` (`CUDA sm_120`) on the exact same 24-layer GGUF:
    - **62 tokens**: BF16 cosine **`0.999925`**, MXFP8 cosine **`0.991476`**
    - **722 tokens (> `SWA=512` window)**: BF16 cosine **`0.999954`**, MXFP8 cosine **`0.991886`**

---

## Benchmarks (RTX 5060 Laptop GPU, Blackwell `sm_120`, 8 GB VRAM)

All backbone comparisons below load the **exact same 24-layer `gemma-embedding2` BF16 GGUF**. `eg2-cuda` timings measure **full end-to-end wall latency** (CPU `InputPlanner` → Pinned H2D → Frontend → 24L Backbone → MeanPool + L2 Norm → Pinned D2H).

### 1. Single-Request Low-Latency E2E (`B = 1`)

| Seq Len | `llama.cpp` (`llama-bench -fa 1`) | `eg2-cuda` BF16 E2E | `eg2-cuda` MXFP8 E2E | Speedup vs `llama.cpp` |
| :---: | :---: | :---: | :---: | :---: |
| 128 | 6.484 ms (`19,742 tok/s`) | 3.138 ms (`40,786 tok/s`) | **2.659 ms** (`48,137 tok/s`) | **2.44×** |
| 256 | 8.261 ms (`30,990 tok/s`) | 5.627 ms (`45,497 tok/s`) | **3.464 ms** (`73,899 tok/s`) | **2.38×** |
| 512 | 14.333 ms (`35,722 tok/s`) | 11.573 ms (`44,240 tok/s`) | **6.511 ms** (`78,637 tok/s`) | **2.20×** |
| 1024 | 30.012 ms (`34,120 tok/s`) | 24.704 ms (`41,451 tok/s`) | **14.309 ms** (`71,562 tok/s`) | **2.10×** |
| 2048 | 78.803 ms (`25,989 tok/s`) | 58.891 ms (`34,776 tok/s`) | **30.398 ms** (`67,373 tok/s`) | **2.59×** |
| 4096 | 241.885 ms (`16,934 tok/s`) | 150.889 ms (`27,146 tok/s`) | **81.546 ms** (`50,229 tok/s`) | **2.97×** |

### 2. Batched & Pipelined Corpus E2E (32,768 Tokens)

`llama-embedding` baseline excludes ~826 ms process startup/model load time to measure pure batched compute throughput.

| Workload | `llama-embedding` (compute-only) | `eg2-cuda` BF16 E2E | `eg2-cuda` MXFP8 E2E | Speedup vs `llama.cpp` |
| :--- | :---: | :---: | :---: | :---: |
| Single Batch `32 × 128` (4K tok) | ~214 ms (`19,048 tok/s`) | 77.58 ms (`52,797 tok/s`) | **33.70 ms** (**`121,553 tok/s`**) | **6.38×** |
| Corpus `256 × 128` (32K tok) | 1,713.5 ms (`19,048 tok/s`) | 550.78 ms (`59,494 tok/s`) | **280.00 ms** (**`117,030 tok/s`**) | **6.12×** |
| Corpus `64 × 512` (32K tok) | 1,614.0 ms (`19,985 tok/s`) | 687.50 ms (`47,663 tok/s`) | **354.31 ms** (**`92,485 tok/s`**) | **4.56×** |

### 3. Full 740M 3-Modality End-to-End (Backbone + Vision + Audio GGUFs)

| Metric / Workload | `eg2-cuda` BF16 | `eg2-cuda` MXFP8 + FP8 | Gain |
| :--- | :---: | :---: | :---: |
| Full 740M Weight VRAM *(4K / 262K vocab)* | 1,054 MB / ~1,314 MB | **550 MB / ~810 MB** | **1.92×** compression |
| Vision 480p + Text (`B = 1` / `B = 8`) | 23.68 ms / 180.37 ms | **15.48 ms** (`64.6 img/s`) / **109.75 ms** (`72.9 img/s`) | **1.53× / 1.64×** |
| Audio 10s + Text (`B = 1` / `B = 4`) | 21.01 ms / 81.21 ms | **15.86 ms** (`631× RT`) / **51.26 ms** (`780× RT`) | **1.32× / 1.58×** |
| 3-Modality Concurrent (`2×Text256 + 480p + 10s Audio`) | 56.95 ms | **33.74 ms** | **1.69×** |

---

## Architecture Overview

```text
include/eg2/ & src/
├── runtime/     # GpuArena (zero-malloc scoped workspace), 5-stream StreamPool, 2-slot PingPongBuffer
├── planner/     # CPU InputPlanner: varlen sequence packing, cu_seqlens, 1D/2D pos_ids
├── ops/         # Blackwell MXFP8/FP8 quantizers, cuBLASLt GEMM, fused Norm/GeGLU, m16n8k32 FlashAttn
├── frontend/    # TextEmbedScatter, VisionTower (12L ViT), AudioTower (12L Conformer)
├── backbone/    # 24L Bidirectional Transformer (SWA + Global + PLE + MeanPool + MRL + L2)
├── loader/      # Zero-dependency GGUF v2/v3 parser & multimodal model loader
└── engine.cu    # EG2Engine orchestrating async DMA, 3-stream frontend, and CUDA Graphs
```

---

## Requirements & Build

- **GPU**: NVIDIA Blackwell (`sm_120`, e.g. RTX 50-series) for native MXFP8 (`VEC32_UE8M0`) and FP8 `m16n8k32` paths
- **CUDA Toolkit**: 12.8+ / 13.x (tested with CUDA 13.2)
- **Compiler**: MSVC 2022 (Windows) or GCC/Clang with C++20 (Linux), CMake 3.24+

### Build (Windows — VS 2022 Developer Prompt / PowerShell)

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --target test_gguf_parity bench_e2e_gguf
```

### Build (Linux)

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --target test_gguf_parity bench_e2e_gguf
```

---

## Usage

### Run Parity Check on Real or Synthetic GGUF Weights

```bash
# Production low-VRAM mode (MXFP8 Backbone + FP8 Vision/Audio)
./build/test_gguf_parity -m path/to/embeddinggemma2.gguf --mmproj path/to/mmproj.gguf --mxfp8-only

# Full BF16 vs FP8 vs MXFP8 parity check against llama-embedding reference vector
./build/test_gguf_parity -m path/to/embeddinggemma2.gguf --tokens 1,4,5,6,2 --ref ref_emb.txt
```

### Run End-to-End Benchmarks

```bash
# Standalone eg2-cuda BF16 & MXFP8+FP8 benchmark
./build/bench_e2e_gguf -m path/to/embeddinggemma2.gguf --mmproj path/to/mmproj.gguf --mode both

# Side-by-side comparison against official llama.cpp binaries
python scripts/bench_e2e_vs_llamacpp.py \
  -m path/to/embeddinggemma2.gguf \
  --mmproj path/to/mmproj.gguf \
  --llama-bin-dir path/to/llama.cpp/build/bin
```

### C++ API

```cpp
#include "eg2/engine.hpp"
#include "eg2/loader/model_loader.hpp"

eg2::LoadOptions bb_opts{/*build_bf16=*/false, /*build_fp8=*/false, /*build_mxfp8=*/true};
eg2::LoadOptions mm_opts{/*build_bf16=*/false, /*build_fp8=*/true,  /*build_mxfp8=*/false};

auto model = eg2::load_backbone_gguf("embeddinggemma2.gguf", bb_opts);
eg2::load_mmproj_gguf("mmproj.gguf", model, mm_opts); // optional

eg2::EG2Engine engine(model.cfg, model.weights);
std::vector<eg2::MultimodalRequest> batch(1);
batch[0].chunks.push_back(eg2::InputChunk::make_text(token_ids.data(), token_ids.size()));

std::vector<float> emb_768 = engine.encode(batch, /*mrl_dim=*/768);
```

## License

[MIT](LICENSE)
