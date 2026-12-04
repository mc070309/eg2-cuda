"""High-level Pythonic API for eg2-cuda (EmbeddingGemma 2 Blackwell MXFP8/FP8 CUDA Engine)."""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np

from ._native import (
    CHUNK_AUDIO_MEL,
    CHUNK_IMAGE_RGB,
    CHUNK_TEXT,
    PRECISION_MAP,
    Eg2Chunk,
    Eg2CreateOptions,
    Eg2ModelInfo,
    Eg2Request,
    last_error,
    load_library,
)
from .media import preprocess_audio, preprocess_image
from .tokenizer import encode_texts_with_tokenizer, wrap_tokenizer


@dataclass(frozen=True)
class ModelInfo:
    hidden_size: int
    output_dim: int
    num_layers: int
    vocab_size: int
    has_vision: bool
    has_audio: bool
    vision_num_layers: int
    vision_patch_size: int
    vision_pool_kernel: int
    audio_num_layers: int
    audio_mel_bins: int
    boi_token_id: int
    eoi_token_id: int
    boa_token_id: int
    eoa_token_id: int
    vram_bytes: int

    @property
    def vram_mb(self) -> float:
        return self.vram_bytes / (1024.0 * 1024.0)


class EG2Model:
    """Blackwell-native CUDA C++ inference wrapper for multimodal EmbeddingGemma 2.

    Supports:
    - Official HuggingFace `transformers` AutoTokenizer / AutoProcessor OR zero-download
      built-in Rust tokenizer loaded directly from the `.gguf` file.
    - Pure text batches (automatically packed into 2-slot Ping-Pong pipelined batches
      at >120K tok/s on RTX 5060).
    - Multimodal inputs mixing text, images (file path / PIL.Image / ndarray), and
      audio (WAV path / 16kHz waveform / 128-bin Mel spectrogram) in the same batch.
    - Matryoshka Representation Learning (MRL) dimension truncation (`mrl_dim` = 128..768).
    """

    def __init__(
        self,
        model_path: Union[str, Path],
        mmproj_path: Optional[Union[str, Path]] = None,
        *,
        precision: str = "mxfp8",
        tokenizer: Any = None,
        processor: Any = None,
        enable_cuda_graph: bool = True,
        cuda_graph_max_tokens: int = 512,
        max_tokens_per_batch: int = 8192,
        max_requests_per_batch: int = 128,
        arena_mb: int = 512,
        ping_pong_slot_mb: int = 32,
        lib_path: Optional[str] = None,
    ) -> None:
        prec_key = precision.lower()
        if prec_key not in PRECISION_MAP:
            raise ValueError(f"precision must be one of {list(PRECISION_MAP)}, got {precision!r}")

        self._lib = load_library(lib_path)
        self._handle: Optional[ctypes.c_void_p] = None

        opts = Eg2CreateOptions()
        self._lib.eg2_default_options(ctypes.byref(opts))
        opts.precision = PRECISION_MAP[prec_key]
        opts.enable_cuda_graph = 1 if enable_cuda_graph else 0
        opts.cuda_graph_max_tokens = int(cuda_graph_max_tokens)
        opts.max_tokens_per_batch = int(max_tokens_per_batch)
        opts.max_requests_per_batch = int(max_requests_per_batch)
        opts.arena_mb = int(arena_mb)
        opts.ping_pong_slot_mb = int(ping_pong_slot_mb)

        bb_bytes = str(Path(model_path)).encode("utf-8")
        mm_bytes = str(Path(mmproj_path)).encode("utf-8") if mmproj_path else None

        handle = self._lib.eg2_engine_create(bb_bytes, mm_bytes, ctypes.byref(opts))
        if not handle:
            raise RuntimeError(f"Failed to create EG2Engine: {last_error(self._lib)}")
        self._handle = handle

        raw_info = Eg2ModelInfo()
        rc = self._lib.eg2_engine_get_info(self._handle, ctypes.byref(raw_info))
        if rc != 0:
            self.close()
            raise RuntimeError(f"eg2_engine_get_info failed: {last_error(self._lib)}")

        self.info = ModelInfo(
            hidden_size=raw_info.hidden_size,
            output_dim=raw_info.output_dim,
            num_layers=raw_info.num_layers,
            vocab_size=raw_info.vocab_size,
            has_vision=bool(raw_info.has_vision),
            has_audio=bool(raw_info.has_audio),
            vision_num_layers=raw_info.vision_num_layers,
            vision_patch_size=raw_info.vision_patch_size,
            vision_pool_kernel=raw_info.vision_pool_kernel,
            audio_num_layers=raw_info.audio_num_layers,
            audio_mel_bins=raw_info.audio_mel_bins,
            boi_token_id=raw_info.boi_token_id,
            eoi_token_id=raw_info.eoi_token_id,
            boa_token_id=raw_info.boa_token_id,
            eoa_token_id=raw_info.eoa_token_id,
            vram_bytes=raw_info.vram_bytes,
        )

        self._processor = processor
        self._image_processor = getattr(processor, "image_processor", None) if processor is not None else None
        self._feature_extractor = getattr(processor, "feature_extractor", None) if processor is not None else None
        self.tokenizer = wrap_tokenizer(tokenizer if tokenizer is not None else processor, model_path)

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.eg2_engine_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> "EG2Model":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def _check_open(self) -> None:
        if not self._handle:
            raise RuntimeError("EG2Model has been closed")

    def encode_token_ids(
        self,
        token_id_seqs: Sequence[Sequence[int]],
        *,
        mrl_dim: Optional[int] = None,
        max_batch_tokens: int = 4096,
    ) -> np.ndarray:
        """Encode pre-tokenized integer ID sequences via the 2-slot Ping-Pong pipeline."""
        self._check_open()
        n = len(token_id_seqs)
        dim = self.info.output_dim if mrl_dim is None else int(mrl_dim)
        if n == 0:
            return np.empty((0, dim), dtype=np.float32)

        offsets = np.empty(n + 1, dtype=np.int32)
        offsets[0] = 0
        total = 0
        for i, seq in enumerate(token_id_seqs):
            total += len(seq)
            offsets[i + 1] = total

        flat = np.empty(total, dtype=np.int32)
        cursor = 0
        for seq in token_id_seqs:
            m = len(seq)
            flat[cursor : cursor + m] = seq
            cursor += m

        out = np.empty((n, dim), dtype=np.float32)
        rc = self._lib.eg2_engine_encode_texts_pipelined(
            self._handle,
            flat.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            n,
            int(max_batch_tokens),
            dim,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc != 0:
            raise RuntimeError(f"eg2_engine_encode_texts_pipelined failed: {last_error(self._lib)}")
        return out

    def encode_texts(
        self,
        texts: Union[str, Sequence[str]],
        *,
        mrl_dim: Optional[int] = None,
        max_batch_tokens: int = 4096,
        add_special_tokens: bool = True,
    ) -> np.ndarray:
        """Encode a string or list of strings into L2-normalized float32 embeddings."""
        single = isinstance(texts, str)
        text_list = [texts] if single else list(texts)
        id_seqs = encode_texts_with_tokenizer(self.tokenizer, text_list, add_special_tokens=add_special_tokens)
        out = self.encode_token_ids(id_seqs, mrl_dim=mrl_dim, max_batch_tokens=max_batch_tokens)
        return out[0] if single else out

    def encode(
        self,
        inputs: Union[str, Dict[str, Any], Sequence[Union[str, Dict[str, Any]]]],
        *,
        mrl_dim: Optional[int] = None,
        max_batch_tokens: int = 4096,
        max_image_tokens: int = 256,
        add_delimiters: bool = True,
    ) -> np.ndarray:
        """Unified encoder supporting strings, lists of strings, or multimodal dicts:

        Examples:
            model.encode("hello world")
            model.encode(["doc 1", "doc 2"])
            model.encode({"text": "A sunset", "image": "sunset.jpg"})
            model.encode([
                {"text": "Caption", "image": pil_img},
                {"text": "Speech", "audio": "clip.wav"},
            ])
        """
        self._check_open()
        single = isinstance(inputs, (str, dict))
        items = [inputs] if single else list(inputs)
        if not items:
            dim = self.info.output_dim if mrl_dim is None else int(mrl_dim)
            return np.empty((0, dim), dtype=np.float32)

        # Fast path: pure text list -> zero-overhead Ping-Pong pipeline
        if all(isinstance(x, str) for x in items):
            out = self.encode_texts(items, mrl_dim=mrl_dim, max_batch_tokens=max_batch_tokens)
            return out[0] if single else out

        dim = self.info.output_dim if mrl_dim is None else int(mrl_dim)
        keep_alive: List[Any] = []
        c_reqs = (Eg2Request * len(items))()

        for r_idx, item in enumerate(items):
            chunks_py: List[Eg2Chunk] = []

            if isinstance(item, str):
                ids = np.asarray(
                    encode_texts_with_tokenizer(self.tokenizer, [item], add_special_tokens=True)[0],
                    dtype=np.int32,
                )
                keep_alive.append(ids)
                ch = Eg2Chunk()
                ch.kind = CHUNK_TEXT
                ch.token_ids = ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
                ch.num_tokens = len(ids)
                chunks_py.append(ch)
            elif isinstance(item, dict):
                has_media = ("image" in item and item["image"] is not None) or (
                    "audio" in item and item["audio"] is not None
                )
                # Prepend <bos> if text not present and tokenizer has bos
                bos_id = getattr(self.tokenizer, "bos_id", None) or getattr(self.tokenizer, "bos_token_id", None)
                eos_id = getattr(self.tokenizer, "eos_id", None) or getattr(self.tokenizer, "eos_token_id", None)

                if "token_ids" in item and item["token_ids"] is not None:
                    ids = np.ascontiguousarray(item["token_ids"], dtype=np.int32)
                    keep_alive.append(ids)
                    ch = Eg2Chunk()
                    ch.kind = CHUNK_TEXT
                    ch.token_ids = ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
                    ch.num_tokens = len(ids)
                    chunks_py.append(ch)
                elif "text" in item and item["text"] is not None:
                    ids_list = encode_texts_with_tokenizer(
                        self.tokenizer, [str(item["text"])], add_special_tokens=not has_media
                    )[0]
                    if has_media and bos_id is not None:
                        ids_list = [int(bos_id)] + ids_list
                    ids = np.asarray(ids_list, dtype=np.int32)
                    keep_alive.append(ids)
                    ch = Eg2Chunk()
                    ch.kind = CHUNK_TEXT
                    ch.token_ids = ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
                    ch.num_tokens = len(ids)
                    chunks_py.append(ch)
                elif has_media and bos_id is not None:
                    ids = np.asarray([int(bos_id)], dtype=np.int32)
                    keep_alive.append(ids)
                    ch = Eg2Chunk()
                    ch.kind = CHUNK_TEXT
                    ch.token_ids = ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
                    ch.num_tokens = 1
                    chunks_py.append(ch)

                if "image" in item and item["image"] is not None:
                    if not self.info.has_vision:
                        raise RuntimeError("Vision input provided, but no Vision mmproj was loaded")
                    rgb = preprocess_image(
                        item["image"],
                        patch_size=self.info.vision_patch_size,
                        pool_kernel=self.info.vision_pool_kernel,
                        max_soft_tokens=max_image_tokens,
                        image_processor=self._image_processor,
                    )
                    keep_alive.append(rgb)
                    ch = Eg2Chunk()
                    ch.kind = CHUNK_IMAGE_RGB
                    ch.rgb_data = rgb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
                    ch.height = rgb.shape[0]
                    ch.width = rgb.shape[1]
                    ch.add_delimiters = 1 if add_delimiters else 0
                    chunks_py.append(ch)

                if "audio" in item and item["audio"] is not None:
                    if not self.info.has_audio:
                        raise RuntimeError("Audio input provided, but no Audio mmproj was loaded")
                    mel = preprocess_audio(
                        item["audio"],
                        n_mels=self.info.audio_mel_bins,
                        feature_extractor=self._feature_extractor,
                    )
                    keep_alive.append(mel)
                    ch = Eg2Chunk()
                    ch.kind = CHUNK_AUDIO_MEL
                    ch.mel_data = mel.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                    ch.mel_frames = mel.shape[0]
                    ch.mel_bins = mel.shape[1]
                    ch.add_delimiters = 1 if add_delimiters else 0
                    chunks_py.append(ch)

                if has_media and eos_id is not None:
                    eos_arr = np.asarray([int(eos_id)], dtype=np.int32)
                    keep_alive.append(eos_arr)
                    ch = Eg2Chunk()
                    ch.kind = CHUNK_TEXT
                    ch.token_ids = eos_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
                    ch.num_tokens = 1
                    chunks_py.append(ch)
            else:
                raise TypeError(f"Unsupported input type at index {r_idx}: {type(item)}")

            c_chunks = (Eg2Chunk * len(chunks_py))(*chunks_py)
            keep_alive.append(c_chunks)
            c_reqs[r_idx].chunks = c_chunks
            c_reqs[r_idx].num_chunks = len(chunks_py)

        out = np.empty((len(items), dim), dtype=np.float32)
        rc = self._lib.eg2_engine_encode_batch(
            self._handle,
            c_reqs,
            len(items),
            dim,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc != 0:
            raise RuntimeError(f"eg2_engine_encode_batch failed: {last_error(self._lib)}")
        return out[0] if single else out

    @staticmethod
    def similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Compute cosine similarity matrix between L2-normalized embedding arrays."""
        a2 = np.atleast_2d(a)
        b2 = np.atleast_2d(b)
        return a2 @ b2.T
