"""Generate a spec-compliant BF16 gemma-embedding2 GGUF matching eg2-cuda's exact 24-layer Backbone."""
import argparse
import os
import sys
import numpy as np

if os.environ.get("LLAMA_CPP_DIR"):
    sys.path.insert(0, os.path.join(os.environ["LLAMA_CPP_DIR"], "gguf-py"))
import gguf  # noqa: E402


def fp32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    u32 = arr.astype(np.float32).view(np.uint32)
    return (u32 >> 16).astype(np.uint16)


def main():
    parser = argparse.ArgumentParser(description="Generate 262K-vocab EmbeddingGemma 2 BF16 GGUF.")
    parser.add_argument("-o", "--output", default=os.path.join("build", "bench_eg2_bf16.gguf"))
    args = parser.parse_args()
    out_path = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    arch = "gemma-embedding2"
    vocab_size = 262144
    n_embd = 512
    n_embd_out = 768
    n_embd_ple = 256
    n_layer = 24
    n_ff = 2048
    n_head = 4
    swa_pattern = 6

    w = gguf.GGUFWriter(out_path, arch)
    w.add_name("EmbeddingGemma-2-270M-Synthetic-BF16-Bench")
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

    # Minimal tokenizer metadata required by llama_model_loader
    w.add_tokenizer_model("llama")
    tokens = [f"t{i}" for i in range(vocab_size)]
    tokens[0] = "<unk>"
    tokens[1] = "<s>"
    tokens[2] = "</s>"
    scores = [0.0] * vocab_size
    token_types = [1] * vocab_size
    token_types[0] = 2
    token_types[1] = 3
    token_types[2] = 3
    w.add_token_list(tokens)
    w.add_token_scores(scores)
    w.add_token_types(token_types)
    w.add_bos_token_id(1)
    w.add_eos_token_id(2)
    w.add_unk_token_id(0)

    def add_bf16(name: str, rows: int, cols: int, val: float = 0.01):
        arr = np.full((rows, cols), val, dtype=np.float32)
        bf = fp32_to_bf16_u16(arr)
        w.add_tensor(name, bf, raw_dtype=gguf.GGMLQuantizationType.BF16)

    def add_f32(name: str, shape, val: float = 1.0):
        arr = np.full(shape, val, dtype=np.float32)
        w.add_tensor(name, arr, raw_dtype=gguf.GGMLQuantizationType.F32)

    add_bf16("token_embd.weight", vocab_size, n_embd, 0.02)
    add_bf16("per_layer_model_proj.weight", n_layer * n_embd_ple, n_embd, 0.01)
    add_f32("per_layer_proj_norm.weight", (n_embd_ple,), 1.0)
    add_f32("output_norm.weight", (n_embd,), 1.0)
    add_bf16("output.weight", n_embd_out, n_embd, 0.01)

    for i in range(n_layer):
        is_swa = ((i + 1) % swa_pattern) != 0
        dh = 256 if is_swa else 512
        n_kv = 2 if is_swa else 1

        add_f32(f"blk.{i}.attn_norm.weight", (n_embd,), 1.0)
        add_bf16(f"blk.{i}.attn_q.weight", n_head * dh, n_embd, 0.01)
        add_bf16(f"blk.{i}.attn_k.weight", n_kv * dh, n_embd, 0.01)
        add_bf16(f"blk.{i}.attn_v.weight", n_kv * dh, n_embd, 0.01)
        add_bf16(f"blk.{i}.attn_output.weight", n_embd, n_head * dh, 0.01)
        add_f32(f"blk.{i}.attn_q_norm.weight", (dh,), 1.0)
        add_f32(f"blk.{i}.attn_k_norm.weight", (dh,), 1.0)
        add_f32(f"blk.{i}.post_attention_norm.weight", (n_embd,), 1.0)

        add_f32(f"blk.{i}.ffn_norm.weight", (n_embd,), 1.0)
        add_bf16(f"blk.{i}.ffn_gate.weight", n_ff, n_embd, 0.01)
        add_bf16(f"blk.{i}.ffn_up.weight", n_ff, n_embd, 0.01)
        add_bf16(f"blk.{i}.ffn_down.weight", n_embd, n_ff, 0.01)
        add_f32(f"blk.{i}.post_ffw_norm.weight", (n_embd,), 1.0)

        add_bf16(f"blk.{i}.inp_gate.weight", n_embd_ple, n_embd, 0.01)
        add_bf16(f"blk.{i}.proj.weight", n_embd, n_embd_ple, 0.01)
        add_f32(f"blk.{i}.post_norm.weight", (n_embd,), 1.0)
        add_f32(f"blk.{i}.layer_output_scale.weight", (1,), 1.0)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"Generated {out_path} ({os.path.getsize(out_path) / (1024*1024):.1f} MB)")


if __name__ == "__main__":
    main()
