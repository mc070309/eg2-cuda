"""Official Gemma 4 / EmbeddingGemma 2 image & audio preprocessors (zero-download built-in
or direct delegation to HuggingFace `transformers` AutoProcessor / AutoFeatureExtractor)."""
from __future__ import annotations

import math
import wave
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np


def preprocess_image(
    image: Union[str, Path, np.ndarray, Any],
    patch_size: int = 16,
    pool_kernel: int = 3,
    max_soft_tokens: int = 256,
    image_processor: Any = None,
) -> np.ndarray:
    """Convert a file path, PIL.Image, or RGB ndarray into a contiguous uint8 [H, W, 3]
    array whose dimensions are exact multiples of `patch_size * pool_kernel` (48 for Gemma4v).

    If `image_processor` (e.g. official HuggingFace `Gemma4ImageProcessor`) is provided,
    uses it to determine target spatial geometry.
    """
    if isinstance(image, (str, Path)):
        from PIL import Image

        pil_img = Image.open(image).convert("RGB")
    elif isinstance(image, np.ndarray):
        arr = np.asarray(image)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Expected RGB image [H, W, 3], got shape {arr.shape}")
        if arr.dtype != np.uint8:
            if np.issubdtype(arr.dtype, np.floating) and arr.max() <= 1.0 + 1e-3:
                arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
            else:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
        unit = patch_size * pool_kernel
        h, w = arr.shape[:2]
        if (h % unit) == 0 and (w % unit) == 0 and (h // unit) * (w // unit) <= max_soft_tokens:
            return np.ascontiguousarray(arr, dtype=np.uint8)
        from PIL import Image

        pil_img = Image.fromarray(arr, mode="RGB")
    else:
        # Assume PIL.Image.Image
        pil_img = image.convert("RGB")

    if image_processor is not None:
        out = image_processor(images=pil_img, return_tensors="np")
        pv = out["pixel_values"][0]
        if pv.ndim == 3 and pv.shape[0] == 3:
            pv = np.transpose(pv, (1, 2, 0))
        if np.issubdtype(pv.dtype, np.floating):
            if pv.min() < 0.0:
                pv = (pv + 1.0) * 127.5
            elif pv.max() <= 1.0 + 1e-3:
                pv = pv * 255.0
            pv = np.clip(pv, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(pv, dtype=np.uint8)

    # Aspect-ratio preserving resize to exact multiples of `unit = patch_size * pool_kernel` (48)
    unit = patch_size * pool_kernel
    orig_w, orig_h = pil_img.size
    aspect = orig_w / max(1, orig_h)
    # Solve ox * oy <= max_soft_tokens with ox / oy ≈ aspect
    oy = max(1, int(round(math.sqrt(max_soft_tokens / max(aspect, 1e-6)))))
    ox = max(1, int(round(oy * aspect)))
    while ox * oy > max_soft_tokens:
        if ox >= oy and ox > 1:
            ox -= 1
        elif oy > 1:
            oy -= 1
        else:
            break
    target_w, target_h = ox * unit, oy * unit
    if (orig_w, orig_h) != (target_w, target_h):
        from PIL import Image

        pil_img = pil_img.resize((target_w, target_h), Image.Resampling.BICUBIC)
    return np.ascontiguousarray(np.asarray(pil_img, dtype=np.uint8))


def _hz_to_mel_htk(f: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + f / 700.0)


def _mel_to_hz_htk(m: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)


def _build_gemma4_mel_filterbank(
    sample_rate: int = 16000,
    n_fft: int = 512,
    n_mels: int = 128,
    fmin: float = 125.0,
    fmax: float = 7500.0,
) -> np.ndarray:
    """Triangular Mel filterbank matching Gemma4AudioFeatureExtractor [n_fft//2 + 1, n_mels]."""
    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sample_rate / 2.0, n_freqs, dtype=np.float64)
    mel_pts = np.linspace(_hz_to_mel_htk(np.array(fmin)), _hz_to_mel_htk(np.array(fmax)), n_mels + 2)
    hz_pts = _mel_to_hz_htk(mel_pts)

    fb = np.zeros((n_freqs, n_mels), dtype=np.float64)
    for m in range(n_mels):
        left, center, right = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        up = (fft_freqs - left) / max(center - left, 1e-12)
        down = (right - fft_freqs) / max(right - center, 1e-12)
        fb[:, m] = np.maximum(0.0, np.minimum(up, down))
    return fb.astype(np.float32)


_MEL_FB_CACHE: Optional[np.ndarray] = None


def _load_wav_mono_16k(path: Union[str, Path], target_sr: int = 16000) -> np.ndarray:
    try:
        import soundfile as sf

        wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
        if wav.ndim == 2:
            wav = wav.mean(axis=1)
    except ImportError:
        with wave.open(str(path), "rb") as wf:
            sr = wf.getframerate()
            nch = wf.getnchannels()
            sw = wf.getsampwidth()
            raw = wf.readframes(wf.getnframes())
        if sw == 2:
            wav = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        elif sw == 4:
            wav = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
        else:
            raise ValueError(f"Unsupported WAV sample width: {sw} bytes (install `soundfile`)")
        if nch > 1:
            wav = wav.reshape(-1, nch).mean(axis=1)

    if sr != target_sr:
        # Linear resample fallback (or scipy.signal.resample_poly if available)
        try:
            from math import gcd
            from scipy.signal import resample_poly

            g = gcd(target_sr, sr)
            wav = resample_poly(wav, target_sr // g, sr // g).astype(np.float32)
        except ImportError:
            n_out = max(1, int(round(len(wav) * target_sr / sr)))
            x_old = np.linspace(0.0, 1.0, len(wav), dtype=np.float64)
            x_new = np.linspace(0.0, 1.0, n_out, dtype=np.float64)
            wav = np.interp(x_new, x_old, wav).astype(np.float32)
    return np.ascontiguousarray(wav, dtype=np.float32)


def preprocess_audio(
    audio: Union[str, Path, np.ndarray],
    sample_rate: int = 16000,
    n_mels: int = 128,
    feature_extractor: Any = None,
) -> np.ndarray:
    """Convert an audio file path, 1D float waveform, or precomputed [T, 128] Mel spectrogram
    into a contiguous float32 [mel_frames, 128] Log-Mel spectrogram matching Gemma 4 audio
    (sr=16000, frame_length_ms=20 -> win=320, n_fft=512, hop=160, 128 mel bins).

    If `feature_extractor` (e.g. official HuggingFace `Gemma4AudioFeatureExtractor`) is provided,
    delegates directly to it.
    """
    if isinstance(audio, np.ndarray) and audio.ndim == 2 and audio.shape[1] == n_mels:
        return np.ascontiguousarray(audio, dtype=np.float32)

    if isinstance(audio, (str, Path)):
        wav = _load_wav_mono_16k(audio, target_sr=sample_rate)
    else:
        wav = np.asarray(audio, dtype=np.float32)
        if wav.ndim == 2:
            wav = wav.mean(axis=1)
        if wav.ndim != 1:
            raise ValueError(f"Expected 1D waveform or 2D [T, {n_mels}] Mel spectrogram, got shape {wav.shape}")

    if feature_extractor is not None:
        out = feature_extractor(wav, sampling_rate=sample_rate, return_tensors="np")
        feats = out["input_features"][0]
        if feats.shape[0] == n_mels and feats.shape[1] != n_mels:
            feats = feats.T
        return np.ascontiguousarray(feats, dtype=np.float32)

    # Exact Gemma 4 audio framing: win=320 (20ms), hop=160 (10ms), n_fft=512, periodic Hann window
    win_len = 320
    hop_len = 160
    n_fft = 512
    if len(wav) < win_len:
        wav = np.pad(wav, (0, win_len - len(wav)))
    n_frames = 1 + (len(wav) - win_len) // hop_len
    strides = (wav.strides[0] * hop_len, wav.strides[0])
    frames = np.lib.stride_tricks.as_strided(wav, shape=(n_frames, win_len), strides=strides).copy()

    # Periodic Hann window
    window = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(win_len, dtype=np.float32) / win_len))
    frames *= window[None, :]

    spec = np.fft.rfft(frames, n=n_fft, axis=1)
    power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)

    global _MEL_FB_CACHE
    if _MEL_FB_CACHE is None or _MEL_FB_CACHE.shape != (n_fft // 2 + 1, n_mels):
        _MEL_FB_CACHE = _build_gemma4_mel_filterbank(sample_rate, n_fft, n_mels)

    mel = np.matmul(power, _MEL_FB_CACHE)
    log_mel = np.log(np.maximum(mel, 1e-3)).astype(np.float32)
    return np.ascontiguousarray(log_mel, dtype=np.float32)
