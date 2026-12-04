# eg2-cuda

High-performance native **CUDA C++** inference engine for Google's multimodal **EmbeddingGemma 2** (~740M parameters: 270M 24-layer bidirectional text backbone + 170M 16-layer Vision ViT + 300M 12-layer Audio Conformer), engineered specifically for **NVIDIA Blackwell (`sm_120`)** GPUs.

## Highlights

- **Blackwell Native Zero-Quantization MXFP8 (`VEC32_UE8M0`) Backbone & Vision Tower**
  - Uses cuBLASLt native block-scaled FP8 (`CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0`, 32-element UE8M0 micro-scaling) with register-resident fused epilogues (`PostNorm + Residual + PreNorm -> MXFP8`, `GeGLU -> MXFP8`, `Add2DPos + PreNorm -> MXFP8`, and `FP8 FlashAttention -> MXFP8`), eliminating **all** standalone quantization kernels across all 24 Backbone layers and all 16 Vision ViT layers.
  - Keeps convolutional stems (`patch_embd`, 1.18 MB, `<0.4%` FLOPs) and exit projectors (`mm_input_proj`, `output.weight`) in BF16 for exact Gabor-filter cancellation and cross-modal alignment fidelity (boosting real 16L Vision parity from `0.9507` Per-Tensor FP8 to **`0.9913`** Blackwell MXFP8!).
- **Custom Blackwell `m16n8k32.e4m3` Bidirectional FlashAttention**
  - Native varlen `cu_seqlens` packed attention supporting symmetric Sliding Window Attention (`SWA=512`, `d=256`), Global Attention (`d=512`), and Vision ViT (`d=64`) with 2D-tiled Split-D kernels, online dual-rescaling, and 6-in-1 fused `QKV Norm + 1D/2D RoPE + FP8 Quantize`.
- **Full 3-Modality Concurrent Frontend + 2-Slot Ping-Pong Pipeline**
  - Dedicated CUDA streams for Text Embed Scatter, Vision ViT (`gemma4v`, 16L, 2D RoPE + MXFP8), and Audio Conformer (`gemma4a`, 12L, SSCP Conv2D + chunked sinusoidal RPE + depthwise Conv1D + `ClippableLinear`), overlapped with 2-slot pinned Host↔Device DMA and automatic CUDA Graph capture (`T ≤ 512`).
- **Zero-Dependency GGUF Loader**
  - Drop-in verified support for official [`ggml-org/embeddinggemma-2-GGUF`](https://huggingface.co/ggml-org/embeddinggemma-2-GGUF) (`embeddinggemma-2-BF16.gguf` + `mmproj-embeddinggemma-2-BF16.gguf`, `BF16` / `F16` / `F32` / `Q8_0`) with offline `Q+K+V` / `Gate+Up` fusion, Conv2D/PatchProj HWC transposes, Audio RPE constant-folding, and on-GPU MXFP8/FP8 quantization.

---

## Verified Official-Weight Parity (`ggml-org/embeddinggemma-2-GGUF`)

Verified against official `llama-embedding` (`CUDA sm_120`) loading the exact same `embeddinggemma-2-BF16.gguf` (24L, `D=512`, `PLE=512`, 262K vocab) and `mmproj-embeddinggemma-2-BF16.gguf` (16L Vision + 12L Audio):

| Evaluation Workload (Official Google Weights) | `eg2-cuda BF16` vs `llama.cpp` | `eg2-cuda MXFP8` vs `llama.cpp` |
| :--- | :---: | :---: |
| Multilingual EN/ZH Queries (15–27 tokens) | **`0.999961 – 0.999978`** | **`0.9976 – 0.9988`** |
| Long Context (`828 tokens > SWA 512` window) | **`0.999973`** | **`0.9978`** |
| 16L Vision MXFP8 vs BF16 (`+ BF16 Backbone`) | — | **`0.9913`** *(vs `0.9507` Per-Tensor FP8)* |
| 12L Audio FP8 + 24L MXFP8 vs BF16 (36 deep layers) | — | **`0.9860`** |
| 3-Modality Combined (Text + Vision + Audio E2E) | — | **`0.9758`** |

---

## End-to-End Benchmarks (RTX 5060 Laptop GPU, Blackwell `sm_120`, 8 GB VRAM)

All benchmarks below load the **exact same official Google weights** (`embeddinggemma-2-BF16.gguf`, 532 MB + `mmproj-embeddinggemma-2-BF16.gguf`, 937 MB). `eg2-cuda` timings measure **full end-to-end wall latency** (CPU `InputPlanner` → Pinned H2D → Frontend → 24L Backbone → MeanPool + L2 Norm → Pinned D2H).

### 1. Single-Request Low-Latency E2E (`B = 1`)

| Seq Len | `llama.cpp` (`llama-bench -fa 1`) | `eg2-cuda` BF16 E2E | `eg2-cuda` MXFP8 E2E | Speedup vs `llama.cpp` |
| :---: | :---: | :---: | :---: | :---: |
| 128 | 6.632 ms (`19,302 tok/s`) | 3.447 ms (`37,136 tok/s`) | **2.364 – 2.729 ms** (`46.9K – 54.1K tok/s`) | **2.43× – 2.81×** |
| 256 | 8.562 ms (`29,900 tok/s`) | 5.884 ms (`43,511 tok/s`) | **3.482 – 3.571 ms** (`71.7K – 73.5K tok/s`) | **2.40× – 2.46×** |
| 512 | 14.590 ms (`35,094 tok/s`) | 12.034 ms (`42,548 tok/s`) | **6.102 – 6.435 ms** (`79.6K – 83.9K tok/s`) | **2.27× – 2.39×** |
| 1024 | 30.971 ms (`33,063 tok/s`) | 26.877 ms (`38,100 tok/s`) | **14.637 – 15.137 ms** (`67.6K – 70.0K tok/s`) | **2.05× – 2.12×** |
| 2048 | 82.396 ms (`24,856 tok/s`) | 65.957 ms (`31,051 tok/s`) | **31.546 – 32.281 ms** (`63.4K – 64.9K tok/s`) | **2.55× – 2.61×** |
| 4096 | 248.745 ms (`16,467 tok/s`) | 164.370 ms (`24,919 tok/s`) | **82.079 – 85.416 ms** (`48.0K – 49.9K tok/s`) | **2.91× – 3.03×** |

### 2. Batched & Pipelined Corpus E2E (32,768 Real Tokens)

`llama-embedding` baseline excludes ~2.2 s model load startup time to measure pure batched compute throughput.

| Workload | `llama-embedding` (compute-only) | `eg2-cuda` BF16 E2E | `eg2-cuda` MXFP8 E2E | Speedup vs `llama.cpp` |
| :--- | :---: | :---: | :---: | :---: |
| Single Batch `32 × 128` (4K tok) | ~230 ms (`17,716 tok/s`) | 71.35 ms (`57,411 tok/s`) | **32.02 ms** (**`127,903 tok/s`**) | **7.22×** |
| Corpus `256 × 128` (32K tok) | 1,842.4 ms (`17,716 tok/s`) | 570.79 ms (`57,408 tok/s`) | **266.66 ms** (**`122,883 tok/s`**) | **6.94×** *(15.3× wall)* |
| Corpus `64 × 512` (32K tok) | 1,773.5 ms (`18,188 tok/s`) | 747.77 ms (`43,821 tok/s`) | **349.96 ms** (**`93,634 tok/s`**) | **5.07×** *(11.2× wall)* |

### 3. Full 740M 3-Modality End-to-End (Official 24L Backbone + 16L Vision + 12L Audio)

| Metric / Workload | `eg2-cuda` BF16 | `eg2-cuda` MXFP8 + FP8 | Gain |
| :--- | :---: | :---: | :---: |
| Full 740M + 262K Vocab Weight VRAM | 1,396.1 MB | **852.1 MB** | **1.64×** compression |
| 16L Vision 480p + Text (`B = 1` / `B = 8`) | 28.19 ms / 204.76 ms | **14.14 ms** (`70.7 img/s`) / **105.19 ms** (`76.1 img/s`) | **1.99× / 1.95×** |
| 12L Audio 10s + Text (`B = 1` / `B = 4`) | 20.09 ms / 74.11 ms | **15.16 ms** (`660× RT`) / **46.16 ms** (`867× RT`) | **1.33× / 1.61×** |
| 3-Modality Concurrent (`2×Text256 + 480p + 10s Audio`) | 59.41 ms | **33.65 ms** | **1.77×** |

---

## Architecture Overview

```text
include/eg2/ & src/
├── runtime/     # GpuArena (zero-malloc scoped workspace), 5-stream StreamPool, 2-slot PingPongBuffer
├── planner/     # CPU InputPlanner: varlen sequence packing, cu_seqlens, 1D/2D pos_ids
├── ops/         # Blackwell MXFP8/FP8 quantizers, cuBLASLt GEMM, fused Norm/GeGLU, m16n8k32 FlashAttn
├── frontend/    # TextEmbedScatter, VisionTower (16L MXFP8 ViT), AudioTower (12L FP8 Conformer)
├── backbone/    # 24L Bidirectional Transformer (Zero-Quant MXFP8 + SWA/Global + PLE + MeanPool + L2)
├── loader/      # Zero-dependency GGUF v2/v3 parser & multimodal model loader
└── engine.cu    # EG2Engine orchestrating async DMA, 3-stream frontend, and CUDA Graphs
```

---

## Requirements & Build

- **GPU**: NVIDIA Blackwell (`sm_120`, e.g. RTX 50-series) for native MXFP8 (`VEC32_UE8M0`) and FP8 `m16n8k32` paths
- **CUDA Toolkit**: 12.8+ / 13.x (tested with CUDA 13.2)
- **Compiler**: MSVC 2022 (Windows) or GCC/Clang with C++20 (Linux), CMake 3.24+

### Build (Windows / Linux)

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --target eg2_cuda test_gguf_parity bench_e2e_gguf
pip install -e .
```

---

## Python Quickstart (`import eg2_cuda`)

Download `embeddinggemma-2-BF16.gguf` (532 MB) and optionally `mmproj-embeddinggemma-2-BF16.gguf` (937 MB) from [`ggml-org/embeddinggemma-2-GGUF`](https://huggingface.co/ggml-org/embeddinggemma-2-GGUF).

`eg2_cuda` automatically reconstructs a Rust-backed `tokenizers.Tokenizer` directly from the `.gguf` file (100% token-for-token exact with `llama.cpp`, zero extra download), and also accepts official HuggingFace `AutoTokenizer` / `AutoProcessor`:

```python
import eg2_cuda

with eg2_cuda.EG2Model(
    "embeddinggemma-2-BF16.gguf",
    mmproj_path="mmproj-embeddinggemma-2-BF16.gguf",  # optional
    precision="mxfp8",  # Blackwell native MXFP8 (~852 MB VRAM for all 740M params)
) as model:
    # 1. Text batch (auto Ping-Pong pipelined: ~123,600 tok/s end-to-end from Python!)
    vecs = model.encode([
        "How to optimize CUDA tensor core matrix multiplication on NVIDIA Blackwell GPUs?",
        "如何在英伟达 Blackwell 显卡上优化 CUDA FP8 矩阵乘法算子？",
    ])
    print("EN-ZH cosine:", float(vecs[0] @ vecs[1]))  # ~0.88

    # 2. Matryoshka dimension truncation (128 / 256 / 512 / 768)
    v256 = model.encode("Matryoshka embedding", mrl_dim=256)

    # 3. Multimodal (Text + Image path/PIL + Audio WAV/16kHz waveform in one batch!)
    mm_vecs = model.encode([
        {"text": "A sunset over the ocean", "image": "sunset.jpg"},
        {"text": "Spoken clip", "audio": "speech.wav"},
    ])

    # Or pass an official HuggingFace processor/tokenizer directly:
    # model = eg2_cuda.EG2Model("embeddinggemma-2-BF16.gguf", processor=hf_processor)
```

---

## CLI / C++ Usage

### Run Parity Check & End-to-End Benchmarks

```bash
# Production low-VRAM mode (MXFP8 Backbone + MXFP8 Vision + FP8 Audio, ~852 MB total)
./build/test_gguf_parity -m embeddinggemma-2-BF16.gguf --mmproj mmproj-embeddinggemma-2-BF16.gguf --mxfp8-only

# Standalone BF16 & MXFP8+FP8 end-to-end benchmark
./build/bench_e2e_gguf -m embeddinggemma-2-BF16.gguf --mmproj mmproj-embeddinggemma-2-BF16.gguf --mode both

# Side-by-side comparison against official llama.cpp binaries
python scripts/bench_e2e_vs_llamacpp.py \
  -m embeddinggemma-2-BF16.gguf \
  --mmproj mmproj-embeddinggemma-2-BF16.gguf \
  --llama-bin-dir path/to/llama.cpp/build/bin
```

### C++ API

```cpp
#include "eg2/engine.hpp"
#include "eg2/loader/model_loader.hpp"

eg2::LoadOptions bb_opts{/*build_bf16=*/false, /*build_fp8=*/false, /*build_mxfp8=*/true};
eg2::LoadOptions mm_opts{/*build_bf16=*/false, /*build_fp8=*/true,  /*build_mxfp8=*/true};

auto model = eg2::load_backbone_gguf("embeddinggemma-2-BF16.gguf", bb_opts);
eg2::load_mmproj_gguf("mmproj-embeddinggemma-2-BF16.gguf", model, mm_opts); // optional

eg2::EG2Engine engine(model.cfg, model.weights);
std::vector<eg2::MultimodalRequest> batch(1);
batch[0].chunks.push_back(eg2::InputChunk::make_text(token_ids.data(), token_ids.size()));

std::vector<float> emb_768 = engine.encode(batch, /*mrl_dim=*/768);
```

## License

[MIT](LICENSE)
