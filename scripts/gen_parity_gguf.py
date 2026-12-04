"""Generate a full-rank 24-layer EmbeddingGemma 2 BF16 GGUF with realistic Gaussian weights
for exact 24-layer mathematical parity verification between llama-embedding.exe and eg2-cuda."""
import argparse
import os
import sys
import numpy as np

if os.environ.get("LLAMA_CPP_DIR"):
    sys.path.insert(0, os.path.join(os.environ["LLAMA_CPP_DIR"], "gguf-py"))
import gguf  # noqa: E402


def fp32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    u32 = arr.astype(np.float32).view(np.uint32)
    # round to nearest even
    lsb = (u32 >> 16) & np.uint32(1)
    u32 = u32 + np.uint32(0x7FFF) + lsb
    return (u32 >> 16).astype(np.uint16)


def main():
    parser = argparse.ArgumentParser(description="Generate full-rank 24L EmbeddingGemma 2 BF16 GGUF for parity checks.")
    parser.add_argument("-o", "--output", default=os.path.join("build", "parity_eg2_bf16.gguf"))
    args = parser.parse_args()
    out_path = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    rng = np.random.default_rng(20261204)

    arch = "gemma-embedding2"
    vocab_size = 4096  # compact vocab for fast 5-second parity generation; exact 24L architecture!
    n_embd = 512
    n_embd_out = 768
    n_embd_ple = 256
    n_layer = 24
    n_ff = 2048
    n_head = 4
    swa_pattern = 6

    w = gguf.GGUFWriter(out_path, arch)
    w.add_name("EmbeddingGemma-2-24L-FullRank-Parity-BF16")
    w.add_file_type(gguf.LlamaFileType.MOSTLY_BF16)

    w.add_uint32(f"{arch}.context_length", 8192)
    w.add_uint32(f"{arch}.embedding_length", n_embd)
    w.add_uint32(f"{arch}.embedding_length_out", n_embd_out)
    w.add_uint32(f"{arch}.embedding_length_per_layer_input", n_embd_ple)
    w.add_uint32(f"{arch}.block_count", n_layer)
    w.add_uint32(f"{arch}.feed_forward_length", n_ff)
    w.add_uint32(f"{arch}.attention.head_count", n_head)

    head_count_kv = [2 if ((i + 1) % swa_pattern != 0) else 1 for i in range(n_layer)]
    w.add_array(f"{arch}.attention.head_count_kv", head_count_kv)
    w.add_uint32(f"{arch}.attention.key_length", 512)
    w.add_uint32(f"{arch}.attention.value_length", 512)
    w.add_uint32(f"{arch}.attention.key_length_swa", 256)
    w.add_uint32(f"{arch}.attention.value_length_swa", 256)
    w.add_float32(f"{arch}.attention.layer_norm_rms_epsilon", 1e-6)
    w.add_uint32(f"{arch}.attention.sliding_window", 512)
    w.add_float32(f"{arch}.rope.freq_base", 1000000.0)
    w.add_float32(f"{arch}.rope.freq_base_swa", 10000.0)
    w.add_uint32(f"{arch}.rope.dimension_count", 512)
    w.add_uint32(f"{arch}.rope.dimension_count_swa", 256)
    w.add_uint32(f"{arch}.pooling_type", 1)  # MEAN

    w.add_tokenizer_model("llama")
    tokens = [f"tok{i}" for i in range(vocab_size)]
    tokens[0] = "<unk>"
    tokens[1] = "<s>"
    tokens[2] = "</s>"
    tokens[3] = "<pad>"
    # Standard SentencePiece 256 byte fallback tokens + newline + space piece
    for b in range(256):
        tokens[4 + b] = f"<0x{b:02X}>"
    tokens[260] = "\n"
    tokens[261] = "▁"
    sample_words = ["▁hello", "▁world", "▁blackwell", "▁gemma", "▁cuda", "▁tensor", "▁core", "▁fp8", "▁mxfp8", "▁test"]
    for idx, tok in enumerate(sample_words):
        tokens[262 + idx] = tok
    scores = [-10.0] * vocab_size
    scores[261] = -1.0
    for idx in range(len(sample_words)):
        scores[262 + idx] = -0.1
    token_types = [1] * vocab_size
    token_types[0] = 2  # UNKNOWN
    token_types[1] = 3  # CONTROL
    token_types[2] = 3  # CONTROL
    token_types[3] = 3  # CONTROL
    for b in range(256):
        token_types[4 + b] = 6  # BYTE
    w.add_token_list(tokens)
    w.add_token_scores(scores)
    w.add_token_types(token_types)
    w.add_bos_token_id(1)
    w.add_eos_token_id(2)
    w.add_unk_token_id(0)
    w.add_pad_token_id(3)
    w.add_add_bos_token(True)
    w.add_add_eos_token(True)

    def add_bf16_rand(name: str, rows: int, cols: int, std: float = 0.03):
        arr = rng.normal(0.0, std, size=(rows, cols)).astype(np.float32)
        w.add_tensor(name, fp32_to_bf16_u16(arr), raw_dtype=gguf.GGMLQuantizationType.BF16)

    def add_f32_pos(name: str, dim: int, scale: float = 1.0):
        arr = rng.uniform(0.85 * scale, 1.15 * scale, size=(dim,)).astype(np.float32)
        w.add_tensor(name, arr, raw_dtype=gguf.GGMLQuantizationType.F32)

    add_bf16_rand("token_embd.weight", vocab_size, n_embd, 0.04)
    add_bf16_rand("per_layer_model_proj.weight", n_layer * n_embd_ple, n_embd, 0.03)
    add_f32_pos("per_layer_proj_norm.weight", n_embd_ple, 1.0)
    add_f32_pos("output_norm.weight", n_embd, 1.0)
    add_bf16_rand("output.weight", n_embd_out, n_embd, 0.04)

    for i in range(n_layer):
        is_swa = ((i + 1) % swa_pattern) != 0
        dh = 256 if is_swa else 512
        n_kv = 2 if is_swa else 1
        qk_s = 1.0 / (dh ** 0.25)

        add_f32_pos(f"blk.{i}.attn_norm.weight", n_embd, 1.0)
        add_bf16_rand(f"blk.{i}.attn_q.weight", n_head * dh, n_embd, 0.03)
        add_bf16_rand(f"blk.{i}.attn_k.weight", n_kv * dh, n_embd, 0.03)
        add_bf16_rand(f"blk.{i}.attn_v.weight", n_kv * dh, n_embd, 0.03)
        add_bf16_rand(f"blk.{i}.attn_output.weight", n_embd, n_head * dh, 0.03)
        add_f32_pos(f"blk.{i}.attn_q_norm.weight", dh, qk_s)
        add_f32_pos(f"blk.{i}.attn_k_norm.weight", dh, qk_s)
        add_f32_pos(f"blk.{i}.post_attention_norm.weight", n_embd, 0.5)

        add_f32_pos(f"blk.{i}.ffn_norm.weight", n_embd, 1.0)
        add_bf16_rand(f"blk.{i}.ffn_gate.weight", n_ff, n_embd, 0.03)
        add_bf16_rand(f"blk.{i}.ffn_up.weight", n_ff, n_embd, 0.03)
        add_bf16_rand(f"blk.{i}.ffn_down.weight", n_embd, n_ff, 0.03)
        add_f32_pos(f"blk.{i}.post_ffw_norm.weight", n_embd, 0.5)

        add_bf16_rand(f"blk.{i}.inp_gate.weight", n_embd_ple, n_embd, 0.03)
        add_bf16_rand(f"blk.{i}.proj.weight", n_embd, n_embd_ple, 0.03)
        add_f32_pos(f"blk.{i}.post_norm.weight", n_embd, 0.5)
        out_sc = np.array([0.85 + 0.015 * i], dtype=np.float32)
        w.add_tensor(f"blk.{i}.layer_output_scale.weight", out_sc, raw_dtype=gguf.GGMLQuantizationType.F32)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"Generated {out_path} ({os.path.getsize(out_path) / (1024*1024):.1f} MB)")


if __name__ == "__main__":
    main()
