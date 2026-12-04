"""Fast zero-download GGUF -> Rust HuggingFace `tokenizers.Tokenizer` loader,
plus seamless adapter for official `transformers` AutoTokenizer / AutoProcessor."""
from __future__ import annotations

import struct
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union


# GGUF KV value type IDs (GGUF v2/v3 spec)
_GGUF_SCALAR_FMTS = {
    0: "<B",   # UINT8
    1: "<b",   # INT8
    2: "<H",   # UINT16
    3: "<h",   # INT16
    4: "<I",   # UINT32
    5: "<i",   # INT32
    6: "<f",   # FLOAT32
    7: "<?",   # BOOL
    10: "<Q",  # UINT64
    11: "<q",  # INT64
    12: "<d",  # FLOAT64
}

_WANTED_KEYS = {
    "tokenizer.ggml.model",
    "tokenizer.ggml.tokens",
    "tokenizer.ggml.token_type",
    "tokenizer.ggml.merges",
    "tokenizer.ggml.bos_token_id",
    "tokenizer.ggml.eos_token_id",
    "tokenizer.ggml.unknown_token_id",
    "tokenizer.ggml.padding_token_id",
    "tokenizer.ggml.add_bos_token",
    "tokenizer.ggml.add_eos_token",
    "tokenizer.ggml.add_space_prefix",
}


def _read_gguf_tokenizer_kv(gguf_path: Union[str, Path]) -> Dict[str, Any]:
    """Read ONLY tokenizer.ggml.* KV fields from a GGUF header in ~0.3s (zero gguf-py dep)."""
    kv: Dict[str, Any] = {}
    with open(gguf_path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a valid GGUF file: {gguf_path}")
        version, _n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version: {version}")

        def read_str() -> str:
            (n,) = struct.unpack("<Q", f.read(8))
            return f.read(n).decode("utf-8", errors="replace")

        def skip_val(vtype: int) -> None:
            if vtype in _GGUF_SCALAR_FMTS:
                f.seek(struct.calcsize(_GGUF_SCALAR_FMTS[vtype]), 1)
            elif vtype == 8:  # STRING
                (n,) = struct.unpack("<Q", f.read(8))
                f.seek(n, 1)
            elif vtype == 9:  # ARRAY
                elem_t, count = struct.unpack("<IQ", f.read(12))
                if elem_t in _GGUF_SCALAR_FMTS:
                    f.seek(struct.calcsize(_GGUF_SCALAR_FMTS[elem_t]) * count, 1)
                else:
                    for _ in range(count):
                        skip_val(elem_t)
            else:
                raise ValueError(f"Unknown GGUF value type: {vtype}")

        def read_val(vtype: int) -> Any:
            if vtype in _GGUF_SCALAR_FMTS:
                fmt = _GGUF_SCALAR_FMTS[vtype]
                return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
            if vtype == 8:
                return read_str()
            if vtype == 9:
                elem_t, count = struct.unpack("<IQ", f.read(12))
                if elem_t in _GGUF_SCALAR_FMTS:
                    fmt = _GGUF_SCALAR_FMTS[elem_t]
                    raw = f.read(struct.calcsize(fmt) * count)
                    return list(struct.unpack(f"<{count}{fmt[1]}", raw))
                if elem_t == 8:
                    return [read_str() for _ in range(count)]
                return [read_val(elem_t) for _ in range(count)]
            raise ValueError(f"Unknown GGUF value type: {vtype}")

        for _ in range(n_kv):
            key = read_str()
            (vtype,) = struct.unpack("<I", f.read(4))
            if key in _WANTED_KEYS:
                kv[key] = read_val(vtype)
            else:
                skip_val(vtype)
    return kv


class GgufTokenizer:
    """Fast Rust-backed HuggingFace `tokenizers.Tokenizer` reconstructed directly from a GGUF file."""

    def __init__(self, gguf_path: Union[str, Path]) -> None:
        from tokenizers import AddedToken, Tokenizer, decoders, models, normalizers, pre_tokenizers

        kv = _read_gguf_tokenizer_kv(gguf_path)
        tokens: List[str] = kv["tokenizer.ggml.tokens"]
        token_types: List[int] = kv.get("tokenizer.ggml.token_type", [1] * len(tokens))
        merges_raw: List[str] = kv.get("tokenizer.ggml.merges", [])

        self.bos_id: Optional[int] = kv.get("tokenizer.ggml.bos_token_id")
        self.eos_id: Optional[int] = kv.get("tokenizer.ggml.eos_token_id")
        self.unk_id: int = int(kv.get("tokenizer.ggml.unknown_token_id", 3))
        self.add_bos: bool = bool(kv.get("tokenizer.ggml.add_bos_token", True))
        self.add_eos: bool = bool(kv.get("tokenizer.ggml.add_eos_token", True))
        self.add_space_prefix: bool = bool(kv.get("tokenizer.ggml.add_space_prefix", False))

        vocab = {tok: idx for idx, tok in enumerate(tokens)}
        merges: List[Tuple[str, str]] = []
        for m in merges_raw:
            sp = m.find(" ")
            if sp > 0:
                merges.append((m[:sp], m[sp + 1 :]))

        unk_tok = tokens[self.unk_id] if 0 <= self.unk_id < len(tokens) else "<unk>"
        tok = Tokenizer(models.BPE(vocab=vocab, merges=merges, unk_token=unk_tok, byte_fallback=True))

        # Gemma 4 / EmbeddingGemma 2 uses Metaspace '▁' without prepending space prefix
        if self.add_space_prefix:
            tok.normalizer = normalizers.Sequence([
                normalizers.Prepend("\u2581"),
                normalizers.Replace(" ", "\u2581"),
            ])
        else:
            tok.normalizer = normalizers.Replace(" ", "\u2581")

        # Split digits individually? Let's keep Gemma4 exact pre_tokenizer = None (pure BPE on metaspace-normalized text)
        tok.pre_tokenizer = pre_tokenizers.Sequence([])
        tok.decoder = decoders.Sequence([
            decoders.Replace("\u2581", " "),
            decoders.ByteFallback(),
            decoders.Fuse(),
        ])

        # Register control/user-defined special tokens (type 3=CONTROL, 4=USER_DEFINED)
        specials = [
            AddedToken(tokens[i], special=True, normalized=False)
            for i, tt in enumerate(token_types)
            if tt in (3, 4) and tokens[i]
        ]
        if specials:
            tok.add_special_tokens(specials)

        self._tok = tok
        self.vocab_size = len(tokens)

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        ids = self._tok.encode(text, add_special_tokens=False).ids
        if add_special_tokens:
            if self.add_bos and self.bos_id is not None:
                ids = [int(self.bos_id)] + ids
            if self.add_eos and self.eos_id is not None:
                ids = ids + [int(self.eos_id)]
        return ids

    def encode_batch(self, texts: Sequence[str], add_special_tokens: bool = True) -> List[List[int]]:
        encs = self._tok.encode_batch(list(texts), add_special_tokens=False)
        out: List[List[int]] = []
        prefix = [int(self.bos_id)] if (add_special_tokens and self.add_bos and self.bos_id is not None) else []
        suffix = [int(self.eos_id)] if (add_special_tokens and self.add_eos and self.eos_id is not None) else []
        for e in encs:
            out.append(prefix + e.ids + suffix)
        return out


def wrap_tokenizer(tokenizer: Any, gguf_path: Union[str, Path]) -> Any:
    """Accept an official HuggingFace AutoTokenizer/AutoProcessor, or build GgufTokenizer from GGUF."""
    if tokenizer is None:
        return GgufTokenizer(gguf_path)
    # If user passed a HuggingFace AutoProcessor, extract its .tokenizer
    if hasattr(tokenizer, "tokenizer") and hasattr(tokenizer.tokenizer, "encode"):
        return tokenizer.tokenizer
    return tokenizer


def encode_texts_with_tokenizer(
    tokenizer: Any,
    texts: Sequence[str],
    add_special_tokens: bool = True,
) -> List[List[int]]:
    """Unified batch tokenization for GgufTokenizer, transformers.PreTrainedTokenizerBase, or tokenizers.Tokenizer."""
    if isinstance(tokenizer, GgufTokenizer):
        return tokenizer.encode_batch(texts, add_special_tokens=add_special_tokens)
    # Official HuggingFace `transformers` tokenizer (callable returning dict with "input_ids")
    if callable(tokenizer):
        res = tokenizer(list(texts), add_special_tokens=add_special_tokens, padding=False, truncation=False)
        return [list(map(int, row)) for row in res["input_ids"]]
    # Raw Rust `tokenizers.Tokenizer`
    if hasattr(tokenizer, "encode_batch"):
        return [list(e.ids) for e in tokenizer.encode_batch(list(texts), add_special_tokens=add_special_tokens)]
    return [list(map(int, tokenizer.encode(t, add_special_tokens=add_special_tokens))) for t in texts]
