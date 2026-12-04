"""Generate a full-rank Vision (12L gemma4v) + Audio (12L gemma4a) mmproj BF16 GGUF
using exact upstream llama.cpp mtmd tensor names and ClippableLinear bounds."""
import argparse
import os
import sys
import numpy as np

if os.environ.get("LLAMA_CPP_DIR"):
    sys.path.insert(0, os.path.join(os.environ["LLAMA_CPP_DIR"], "gguf-py"))
import gguf  # noqa: E402


def fp32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    u32 = arr.astype(np.float32).view(np.uint32)
    lsb = (u32 >> 16) & np.uint32(1)
    u32 = u32 + np.uint32(0x7FFF) + lsb
    return (u32 >> 16).astype(np.uint16)


def main():
    parser = argparse.ArgumentParser(description="Generate full-rank Vision+Audio mmproj BF16 GGUF.")
    parser.add_argument("-o", "--output", default=os.path.join("build", "parity_mmproj_bf16.gguf"))
    args = parser.parse_args()
    out_path = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    rng = np.random.default_rng(20261205)

    w = gguf.GGUFWriter(out_path, "clip")
    w.add_name("EmbeddingGemma-2-FullRank-MMProj-BF16")
    w.add_file_type(gguf.LlamaFileType.MOSTLY_BF16)

    # Vision metadata (12L, D=768, D_ff=3072, H=12, P=16, pool=3, pos_tbl=10240)
    vL, vD, vF, vH, vP, vPos = 12, 768, 3072, 12, 16, 10240
    # Audio metadata (12L, D=1024, D_ff=4096, out_proj=1536, H=8, dh=128, mel=128, c0=128, c1=32)
    aL, aD, aF, aOut, aH = 12, 1024, 4096, 1536, 8
    D_text = 512

    w.add_bool("clip.has_vision_encoder", True)
    w.add_bool("clip.has_audio_encoder", True)
    w.add_string("clip.projector_type", "gemma4v")

    w.add_uint32("clip.vision.block_count", vL)
    w.add_uint32("clip.vision.embedding_length", vD)
    w.add_uint32("clip.vision.feed_forward_length", vF)
    w.add_uint32("clip.vision.attention.head_count", vH)
    w.add_uint32("clip.vision.patch_size", vP)
    w.add_uint32("clip.vision.projector.scale_factor", 3)
    w.add_float32("clip.vision.attention.layer_norm_epsilon", 1e-6)

    w.add_uint32("clip.audio.block_count", aL)
    w.add_uint32("clip.audio.embedding_length", aD)
    w.add_uint32("clip.audio.feed_forward_length", aF)
    w.add_uint32("clip.audio.attention.head_count", aH)
    w.add_uint32("clip.audio.num_mel_bins", 128)
    w.add_uint32("clip.audio.conv_kernel_size", 5)
    w.add_uint32("clip.audio.chunk_size", 12)
    w.add_uint32("clip.audio.left_context", 13)
    w.add_float32("clip.audio.attention.layer_norm_epsilon", 1e-6)

    def add_bf16(name: str, shape, std: float = 0.02):
        arr = rng.normal(0.0, std, size=shape).astype(np.float32)
        w.add_tensor(name, fp32_to_bf16_u16(arr), raw_dtype=gguf.GGMLQuantizationType.BF16)

    def add_f32_pos(name: str, shape, scale: float = 1.0):
        arr = rng.uniform(0.9 * scale, 1.1 * scale, size=shape).astype(np.float32)
        w.add_tensor(name, arr, raw_dtype=gguf.GGMLQuantizationType.F32)

    def add_clamp(base: str, lo: float = -6.0, hi: float = 6.0):
        w.add_tensor(f"{base}.input_min", np.array([lo], dtype=np.float32), raw_dtype=gguf.GGMLQuantizationType.F32)
        w.add_tensor(f"{base}.input_max", np.array([hi], dtype=np.float32), raw_dtype=gguf.GGMLQuantizationType.F32)
        w.add_tensor(f"{base}.output_min", np.array([lo], dtype=np.float32), raw_dtype=gguf.GGMLQuantizationType.F32)
        w.add_tensor(f"{base}.output_max", np.array([hi], dtype=np.float32), raw_dtype=gguf.GGMLQuantizationType.F32)

    # Vision tensors (note numpy shape is reversed vs GGML ne[0..3])
    # GGML v.patch_embd.weight ne = [P, P, 3, vD] -> numpy (vD, 3, P, P)
    add_bf16("v.patch_embd.weight", (vD, 3, vP, vP), 0.02)
    # GGML v.position_embd.weight ne = [vD, vPos, 2] -> numpy (2, vPos, vD)
    add_bf16("v.position_embd.weight", (2, vPos, vD), 0.02)
    add_f32_pos("v.std_bias", (vD,), 0.01)
    add_f32_pos("v.std_scale", (vD,), 1.0)
    add_bf16("mm.input_projection.weight", (D_text, vD), 0.02)

    for i in range(vL):
        p = f"v.blk.{i}"
        add_f32_pos(f"{p}.ln1.weight", (vD,))
        add_bf16(f"{p}.attn_q.weight", (vD, vD))
        add_bf16(f"{p}.attn_k.weight", (vD, vD))
        add_bf16(f"{p}.attn_v.weight", (vD, vD))
        add_bf16(f"{p}.attn_out.weight", (vD, vD))
        add_clamp(f"{p}.attn_q")
        add_clamp(f"{p}.attn_out")
        add_f32_pos(f"{p}.attn_q_norm.weight", (vD // vH,), 1.0 / ((vD // vH) ** 0.25))
        add_f32_pos(f"{p}.attn_k_norm.weight", (vD // vH,), 1.0 / ((vD // vH) ** 0.25))
        add_f32_pos(f"{p}.attn_post_norm.weight", (vD,), 0.5)
        add_f32_pos(f"{p}.ln2.weight", (vD,))
        add_bf16(f"{p}.ffn_gate.weight", (vF, vD))
        add_bf16(f"{p}.ffn_up.weight", (vF, vD))
        add_bf16(f"{p}.ffn_down.weight", (vD, vF))
        add_clamp(f"{p}.ffn_down")
        add_f32_pos(f"{p}.ffn_post_norm.weight", (vD,), 0.5)

    # Audio tensors (GGML Conv2D ne = [3, 3, Cin, Cout] -> numpy (Cout, Cin, 3, 3))
    add_bf16("a.conv1d.0.weight", (128, 1, 3, 3), 0.02)
    add_f32_pos("a.conv1d.0.bias", (128,), 0.01)
    add_f32_pos("a.conv1d.0.norm.weight", (128,), 1.0)
    add_bf16("a.conv1d.1.weight", (32, 128, 3, 3), 0.02)
    add_f32_pos("a.conv1d.1.bias", (32,), 0.01)
    add_f32_pos("a.conv1d.1.norm.weight", (32,), 1.0)
    add_bf16("a.input_projection.weight", (aD, 1024), 0.02)
    add_f32_pos("a.input_projection.bias", (aD,), 0.01)
    add_bf16("a.pre_encode.out.weight", (aOut, aD), 0.02)
    add_f32_pos("a.pre_encode.out.bias", (aOut,), 0.01)
    add_f32_pos("mm.a.soft_emb_norm.weight", (aOut,), 1.0)
    add_bf16("mm.a.input_projection.weight", (D_text, aOut), 0.02)

    for i in range(aL):
        p = f"a.blk.{i}"
        add_f32_pos(f"{p}.ffn_norm.weight", (aD,))
        add_bf16(f"{p}.ffn_up.weight", (aF, aD))
        add_bf16(f"{p}.ffn_down.weight", (aD, aF))
        add_f32_pos(f"{p}.ffn_post_norm.weight", (aD,), 0.5)

        add_f32_pos(f"{p}.attn_pre_norm.weight", (aD,))
        add_bf16(f"{p}.attn_q.weight", (aD, aD))
        add_bf16(f"{p}.attn_k.weight", (aD, aD))
        add_bf16(f"{p}.attn_v.weight", (aD, aD))
        add_bf16(f"{p}.attn_k_rel.weight", (aD, aD))
        add_bf16(f"{p}.attn_out.weight", (aD, aD))
        add_f32_pos(f"{p}.attn_post_norm.weight", (aD,), 0.5)

        # Upstream llama.cpp swapped names: conv_norm = pre_norm, norm_conv = mid_norm
        add_f32_pos(f"{p}.conv_norm.weight", (aD,))
        add_bf16(f"{p}.conv_pw1.weight", (2 * aD, aD))
        add_bf16(f"{p}.conv_dw.weight", (aD, 1, 5))
        add_f32_pos(f"{p}.norm_conv.weight", (aD,))
        add_bf16(f"{p}.conv_pw2.weight", (aD, aD))
        add_f32_pos(f"{p}.conv_post_norm.weight", (aD,), 0.5)

        add_f32_pos(f"{p}.ffn_norm_1.weight", (aD,))
        add_bf16(f"{p}.ffn_up_1.weight", (aF, aD))
        add_bf16(f"{p}.ffn_down_1.weight", (aD, aF))
        add_f32_pos(f"{p}.ffn_post_norm_1.weight", (aD,), 0.5)
        add_f32_pos(f"{p}.norm_out.weight", (aD,))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"Generated {out_path} ({os.path.getsize(out_path) / (1024*1024):.1f} MB)")


if __name__ == "__main__":
    main()
