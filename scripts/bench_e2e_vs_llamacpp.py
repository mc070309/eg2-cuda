"""Apples-to-Apples End-to-End Benchmark: eg2-cuda (BF16 & Blackwell MXFP8) vs official llama.cpp
on the exact same 24-layer EmbeddingGemma 2 GGUF (+ optional 740M Multimodal mmproj GGUF)."""
import argparse
import json
import os
import re
import subprocess
import tempfile
import time


def run_llama_bench(llama_bench: str, gguf_bb: str):
    print("\n=== [1/3] Official llama.cpp llama-bench (CUDA, FlashAttn=1, Same GGUF) ===")
    cmd = [
        llama_bench,
        "-m", gguf_bb,
        "-ngl", "99",
        "-fa", "1",
        "-n", "0",
        "-p", "128,256,512,1024,2048,4096",
        "-b", "4096",
        "-ub", "4096",
        "-r", "5",
        "-o", "json",
    ]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        print("llama-bench failed:", p.stderr)
        return {}
    rows = json.loads(p.stdout)
    res = {}
    for r in rows:
        n_p = int(r["n_prompt"])
        tps = float(r["avg_ts"])
        ms = (n_p / tps) * 1000.0
        res[n_p] = (ms, tps)
        print(f"  pp{n_p:<4d}: {ms:7.3f} ms | {tps:9.0f} tok/s")
    return res


def verify_token_count(llama_embd: str, gguf_bb: str, line: str) -> int:
    p = subprocess.run([
        llama_embd, "-m", gguf_bb, "-p", line,
        "-ngl", "99", "--no-warmup", "--verbose-prompt", "--embd-output-format", "none"
    ], capture_output=True, text=True)
    m = re.search(r"number of tokens in prompt\s*=\s*(\d+)", p.stderr)
    return int(m.group(1)) if m else -1


def bench_llama_embedding_corpus(llama_embd: str, gguf_bb: str, name: str,
                                 n_seqs: int, seq_len: int, batch_tokens: int):
    base = "a" * (seq_len - 3)
    actual = verify_token_count(llama_embd, gguf_bb, base)
    if actual != seq_len and actual > 0:
        base = "a" * max(1, (seq_len - 3) + (seq_len - actual))
        actual = verify_token_count(llama_embd, gguf_bb, base)

    with tempfile.TemporaryDirectory() as tmpdir:
        f_one = os.path.join(tmpdir, "corpus_1.txt")
        f_all = os.path.join(tmpdir, f"corpus_{name}.txt")
        with open(f_one, "w") as f:
            f.write(base + "\n")
        with open(f_all, "w") as f:
            for _ in range(n_seqs):
                f.write(base + "\n")

        def run_file(path: str, repeats: int = 2) -> float:
            walls = []
            for _ in range(repeats):
                t0 = time.perf_counter()
                p = subprocess.run([
                    llama_embd, "-m", gguf_bb, "-f", path,
                    "-ngl", "99", "-fa", "on",
                    "-b", str(batch_tokens), "-ub", str(batch_tokens), "-c", str(max(4096, batch_tokens)),
                    "--embd-normalize", "2", "--embd-output-format", "none", "--no-warmup",
                ], capture_output=True, text=True)
                wall_ms = (time.perf_counter() - t0) * 1000.0
                assert p.returncode == 0, p.stderr[-800:]
                walls.append(wall_ms)
            return min(walls)

        run_file(f_one, repeats=1)
        t_one_ms = run_file(f_one, repeats=2)
        t_all_ms = run_file(f_all, repeats=2)

    marginal_ms = max(1.0, t_all_ms - t_one_ms)
    total_toks = (n_seqs - 1) * actual
    marg_tps = total_toks / (marginal_ms * 1e-3)
    full_tps = (n_seqs * actual) / (t_all_ms * 1e-3)
    print(f"  {name:<18s} ({n_seqs}x{actual}={n_seqs*actual} tok, b={batch_tokens}): "
          f"wall={t_all_ms:7.1f} ms (init~{t_one_ms:5.1f} ms) | compute~{marginal_ms:6.1f} ms | "
          f"{marg_tps:8.0f} tok/s (wall {full_tps:7.0f} tok/s)")
    return {"total_toks": n_seqs * actual, "wall_ms": t_all_ms, "compute_ms": marginal_ms, "tps": marg_tps}


def run_eg2_bench(eg2_bench: str, gguf_bb: str, gguf_mm: str):
    print("\n=== [3/3] eg2-cuda Real-GGUF End-to-End Benchmark (BF16 & Blackwell MXFP8+FP8) ===")
    cmd = [eg2_bench, "-m", gguf_bb, "--mode", "both"]
    if gguf_mm:
        cmd.extend(["--mmproj", gguf_mm])
    p = subprocess.run(cmd, capture_output=True, text=True)
    print(p.stdout)
    if p.returncode != 0:
        print("STDERR:", p.stderr)
    return p.stdout


def main():
    exe_ext = ".exe" if os.name == "nt" else ""
    parser = argparse.ArgumentParser(description="Benchmark eg2-cuda vs official llama.cpp on the same GGUF.")
    parser.add_argument("-m", "--model", required=True, help="Path to gemma-embedding2 GGUF file")
    parser.add_argument("--mmproj", default="", help="Optional path to Vision+Audio mmproj GGUF file")
    parser.add_argument("--llama-bin-dir", default="", help="Directory containing llama-bench and llama-embedding")
    parser.add_argument("--eg2-bench", default=os.path.join("build", f"bench_e2e_gguf{exe_ext}"))
    args = parser.parse_args()

    if args.llama_bin_dir:
        llama_bench = os.path.join(args.llama_bin_dir, f"llama-bench{exe_ext}")
        llama_embd = os.path.join(args.llama_bin_dir, f"llama-embedding{exe_ext}")
        if os.path.isfile(llama_bench):
            run_llama_bench(llama_bench, args.model)
        if os.path.isfile(llama_embd):
            print("\n=== [2/3] Official llama.cpp llama-embedding Batched Corpus E2E (Same GGUF) ===")
            bench_llama_embedding_corpus(llama_embd, args.model, "PIPE_256x128_32K", 256, 128, 4096)
            bench_llama_embedding_corpus(llama_embd, args.model, "PIPE_64x512_32K", 64, 512, 4096)

    run_eg2_bench(args.eg2_bench, args.model, args.mmproj)
    print("\n=== DONE ===")


if __name__ == "__main__":
    main()
