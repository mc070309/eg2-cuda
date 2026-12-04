"""Low-level ctypes bindings to the eg2_cuda C ABI shared library."""
from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path
from typing import Optional


class Eg2CreateOptions(ctypes.Structure):
    _fields_ = [
        ("precision", ctypes.c_int32),
        ("enable_cuda_graph", ctypes.c_int32),
        ("cuda_graph_max_tokens", ctypes.c_int32),
        ("max_tokens_per_batch", ctypes.c_int32),
        ("max_requests_per_batch", ctypes.c_int32),
        ("arena_mb", ctypes.c_int32),
        ("ping_pong_slot_mb", ctypes.c_int32),
    ]


class Eg2ModelInfo(ctypes.Structure):
    _fields_ = [
        ("hidden_size", ctypes.c_int32),
        ("output_dim", ctypes.c_int32),
        ("num_layers", ctypes.c_int32),
        ("vocab_size", ctypes.c_int32),
        ("has_vision", ctypes.c_int32),
        ("has_audio", ctypes.c_int32),
        ("vision_num_layers", ctypes.c_int32),
        ("vision_patch_size", ctypes.c_int32),
        ("vision_pool_kernel", ctypes.c_int32),
        ("audio_num_layers", ctypes.c_int32),
        ("audio_mel_bins", ctypes.c_int32),
        ("boi_token_id", ctypes.c_int32),
        ("eoi_token_id", ctypes.c_int32),
        ("boa_token_id", ctypes.c_int32),
        ("eoa_token_id", ctypes.c_int32),
        ("vram_bytes", ctypes.c_uint64),
    ]


class Eg2Chunk(ctypes.Structure):
    _fields_ = [
        ("kind", ctypes.c_int32),
        ("token_ids", ctypes.POINTER(ctypes.c_int32)),
        ("num_tokens", ctypes.c_int32),
        ("rgb_data", ctypes.POINTER(ctypes.c_uint8)),
        ("height", ctypes.c_int32),
        ("width", ctypes.c_int32),
        ("mel_data", ctypes.POINTER(ctypes.c_float)),
        ("mel_frames", ctypes.c_int32),
        ("mel_bins", ctypes.c_int32),
        ("add_delimiters", ctypes.c_int32),
    ]


class Eg2Request(ctypes.Structure):
    _fields_ = [
        ("chunks", ctypes.POINTER(Eg2Chunk)),
        ("num_chunks", ctypes.c_int32),
    ]


PRECISION_MAP = {
    "bf16": 0,
    "fp8": 1,
    "mxfp8": 2,
}

CHUNK_TEXT = 0
CHUNK_IMAGE_RGB = 1
CHUNK_AUDIO_MEL = 2

_LIB_CACHE: Optional[ctypes.CDLL] = None


def _add_cuda_dll_dirs() -> None:
    """On Windows Python 3.8+, ensure CUDA toolkit bin dirs are on the DLL search path."""
    if os.name != "nt" or not hasattr(os, "add_dll_directory"):
        return
    candidates = []
    cuda_path = os.environ.get("CUDA_PATH")
    if cuda_path:
        candidates.append(Path(cuda_path) / "bin")
        candidates.append(Path(cuda_path) / "bin" / "x64")
    # Also scan PATH entries mentioning CUDA
    for p in os.environ.get("PATH", "").split(os.pathsep):
        if "cuda" in p.lower() and os.path.isdir(p):
            candidates.append(Path(p))
    seen = set()
    for d in candidates:
        s = str(d)
        if s not in seen and d.is_dir():
            seen.add(s)
            try:
                os.add_dll_directory(s)
            except OSError:
                pass


def find_library(lib_path: Optional[str] = None) -> Path:
    if lib_path:
        p = Path(lib_path)
        if p.is_file():
            return p
        raise FileNotFoundError(f"Specified eg2_cuda library not found: {p}")

    env_path = os.environ.get("EG2_CUDA_LIB")
    if env_path and Path(env_path).is_file():
        return Path(env_path)

    if sys.platform == "win32":
        names = ["eg2_cuda.dll"]
    elif sys.platform == "darwin":
        names = ["libeg2_cuda.dylib"]
    else:
        names = ["libeg2_cuda.so"]

    pkg_dir = Path(__file__).resolve().parent
    repo_root = pkg_dir.parent.parent
    search_dirs = [
        pkg_dir,
        repo_root / "build",
        repo_root / "build" / "Release",
        Path.cwd() / "build",
        Path.cwd(),
    ]
    for d in search_dirs:
        for name in names:
            cand = d / name
            if cand.is_file():
                return cand

    raise FileNotFoundError(
        "Could not locate eg2_cuda shared library (eg2_cuda.dll / libeg2_cuda.so). "
        "Build it with `cmake --build build --target eg2_cuda` or set EG2_CUDA_LIB."
    )


def load_library(lib_path: Optional[str] = None) -> ctypes.CDLL:
    global _LIB_CACHE
    if _LIB_CACHE is not None and lib_path is None:
        return _LIB_CACHE

    _add_cuda_dll_dirs()
    path = find_library(lib_path)
    if os.name == "nt" and hasattr(os, "add_dll_directory"):
        try:
            os.add_dll_directory(str(path.parent))
        except OSError:
            pass

    lib = ctypes.CDLL(str(path))

    lib.eg2_default_options.argtypes = [ctypes.POINTER(Eg2CreateOptions)]
    lib.eg2_default_options.restype = None

    lib.eg2_last_error.argtypes = []
    lib.eg2_last_error.restype = ctypes.c_char_p

    lib.eg2_engine_create.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.POINTER(Eg2CreateOptions),
    ]
    lib.eg2_engine_create.restype = ctypes.c_void_p

    lib.eg2_engine_destroy.argtypes = [ctypes.c_void_p]
    lib.eg2_engine_destroy.restype = None

    lib.eg2_engine_get_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(Eg2ModelInfo)]
    lib.eg2_engine_get_info.restype = ctypes.c_int32

    lib.eg2_engine_encode_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(Eg2Request),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.eg2_engine_encode_batch.restype = ctypes.c_int32

    lib.eg2_engine_encode_texts_pipelined.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.eg2_engine_encode_texts_pipelined.restype = ctypes.c_int32

    if lib_path is None:
        _LIB_CACHE = lib
    return lib


def last_error(lib: ctypes.CDLL) -> str:
    raw = lib.eg2_last_error()
    return raw.decode("utf-8", errors="replace") if raw else "Unknown native error"
