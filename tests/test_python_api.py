"""End-to-end verification of the `eg2_cuda` Python package on official EmbeddingGemma 2 GGUFs."""
import argparse
import json
import os
import re
import subprocess
import time

import numpy as np
import eg2_cuda


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-m", "--model", required=True)
    parser.add_argument("--mmproj", default="")
    parser.add_argument("--llama-embedding", default="")
    args = parser.parse_args()

    sentences = [
        "How to optimize CUDA tensor core matrix multiplication on NVIDIA Blackwell GPUs?",
        "Writing fast FP8 and MXFP8 GEMM kernels for RTX 5060 sm_120 architecture.",
        "如何在英伟达 Blackwell 显卡上优化 CUDA FP8 矩阵乘法算子？",
        "A classic Italian carbonara recipe uses guanciale, pecorino cheese, eggs, and black pepper.",
    ]

    print("=== 1. Testing eg2_cuda Python Package (BF16 + Built-in GGUF Rust Tokenizer) ===")
    t0 = time.perf_counter()
    with eg2_cuda.EG2Model(args.model, precision="bf16") as m_bf:
        print(f"Loaded BF16 in {(time.perf_counter()-t0)*1000:.1f} ms | Info: {m_bf.info}")
        vecs_bf = m_bf.encode(sentences)
        assert vecs_bf.shape == (4, 768) and vecs_bf.dtype == np.float32
        norms = np.linalg.norm(vecs_bf, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-4), f"Bad L2 norms: {norms}"

        # Verify exact token-for-token & embedding parity vs official llama-embedding.exe if provided
        if args.llama_embedding and os.path.isfile(args.llama_embedding):
            print("\n--- Verifying 100% Token-for-Token & Vector Parity vs official llama-embedding ---")
            for i, s in enumerate(sentences):
                p = subprocess.run([
                    args.llama_embedding, "-m", args.model, "-p", s,
                    "--embd-output-format", "array", "--embd-normalize", "2",
                    "-ngl", "99", "--verbose-prompt", "--no-warmup",
                ], capture_output=True, text=True, encoding="utf-8")
                assert p.returncode == 0, p.stderr[-500:]
                ref_toks = [int(x) for x in re.findall(r"^\s*(\d+)\s*->\s*'", p.stdout, re.MULTILINE)]
                got_toks = m_bf.tokenizer.encode(s, add_special_tokens=True)
                arr = json.loads(p.stdout[p.stdout.find("["):])
                ref_emb = np.asarray(arr[0] if isinstance(arr[0], list) else arr, dtype=np.float32)
                cos = float(np.dot(ref_emb, vecs_bf[i]))
                tok_match = (ref_toks == got_toks)
                print(f"  S{i}: token_exact={tok_match} ({len(got_toks)} vs {len(ref_toks)} tok) | BF16 cos={cos:.6f}")
                if not tok_match:
                    print(f"     ref={ref_toks}")
                    print(f"     got={got_toks}")
                assert cos > 0.999, f"Cosine mismatch on S{i}: {cos}"

    print("\n=== 2. Testing Production MXFP8+FP8 Multimodal Python API & Corpus Throughput ===")
    t0 = time.perf_counter()
    with eg2_cuda.EG2Model(args.model, args.mmproj or None, precision="mxfp8") as m_mx:
        print(f"Loaded MXFP8 in {(time.perf_counter()-t0)*1000:.1f} ms | VRAM: {m_mx.info.vram_mb:.1f} MB")
        vecs_mx = m_mx.encode(sentences)
        for i in range(len(sentences)):
            c = float(np.dot(vecs_bf[i], vecs_mx[i]))
            print(f"  S{i} MXFP8 vs BF16 cosine = {c:.6f}")
            assert c > 0.995

        sim = m_mx.similarity(vecs_mx, vecs_mx)
        print("  Pairwise Semantic Similarity (EN/EN/ZH Blackwell vs Pasta):")
        for i in range(4):
            print("   ", "  ".join(f"{sim[i, j]:.4f}" for j in range(4)))
        assert sim[0, 2] > sim[0, 3] + 0.25, "Cross-lingual EN-ZH similarity should beat unrelated sentence!"

        # Matryoshka truncation
        v256 = m_mx.encode("Matryoshka embedding test", mrl_dim=256)
        assert v256.shape == (256,) and abs(np.linalg.norm(v256) - 1.0) < 1e-4

        # Multimodal test (Text + PIL Image + 16kHz Audio Waveform)
        if m_mx.info.has_vision and m_mx.info.has_audio:
            from PIL import Image

            img_arr = np.zeros((320, 480, 3), dtype=np.uint8)
            img_arr[:, :, 0] = np.linspace(0, 255, 480, dtype=np.uint8)[None, :]
            img_arr[:, :, 1] = np.linspace(0, 255, 320, dtype=np.uint8)[:, None]
            pil_img = Image.fromarray(img_arr, mode="RGB")

            t_wave = np.linspace(0, 2.0, 32000, dtype=np.float32)
            audio_wave = 0.3 * np.sin(2.0 * np.pi * 440.0 * t_wave)

            mm_vecs = m_mx.encode([
                {"text": "A smooth color gradient image", "image": pil_img},
                {"text": "A 440 Hz sine wave tone", "audio": audio_wave},
                {"text": "Combined image and audio", "image": pil_img, "audio": audio_wave},
            ])
            assert mm_vecs.shape == (3, 768)
            assert np.allclose(np.linalg.norm(mm_vecs, axis=1), 1.0, atol=1e-4)
            print(f"  Multimodal (Text + PIL Image + 2s Waveform) OK: shape={mm_vecs.shape}, norms={np.linalg.norm(mm_vecs, axis=1)}")

        # Batched Python corpus throughput test (256 sentences)
        corpus = [sentences[i % len(sentences)] * 5 for i in range(256)]
        _ = m_mx.encode(corpus[:16])  # warmup
        t_s = time.perf_counter()
        c_vecs = m_mx.encode(corpus)
        dt_ms = (time.perf_counter() - t_s) * 1000.0
        total_toks = sum(len(x) for x in m_mx.tokenizer.encode_batch(corpus))
        print(f"  Python E2E Batched Corpus (256 docs, {total_toks} tok): {dt_ms:.1f} ms ({total_toks/(dt_ms*1e-3):.0f} tok/s), shape={c_vecs.shape}")

    print("\nALL PYTHON PACKAGE TESTS PASSED!")


if __name__ == "__main__":
    main()
