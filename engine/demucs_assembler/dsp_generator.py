# SPDX-License-Identifier: MIT
# Copyright (C) 2026 RevLayDust

"""Deterministic NumPy generators for Demucs ONNX STFT/ISTFT DSP constant tensors.

Synthesizes the precomputed orthonormal STFT Conv1d kernels, the fused IRFFT+Hann
MatMul synthesis basis, and the 4-way Overlap-Add squared Hann window envelope
without embedding binary DSP tables in the repository.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np


def _periodic_hann_window(n_fft: int) -> np.ndarray:
    """Return a double-precision periodic Hann window matching torch.hann_window(n_fft, periodic=True)."""
    return np.hanning(n_fft + 1)[:-1].astype(np.float64)


def generate_stft_bases(n_fft: int = 4096) -> Tuple[np.ndarray, np.ndarray]:
    """Generate orthonormal periodic-Hann STFT Conv1d basis kernels (cos, -sin).

    Returns:
        (cos_kernel, neg_sin_kernel), each with shape (n_fft // 2 + 1, 1, n_fft) and dtype float32.
    """
    window = _periodic_hann_window(n_fft)
    n = np.arange(n_fft, dtype=np.float64)
    freqs = np.arange(n_fft // 2 + 1, dtype=np.float64)
    angles = (2.0 * np.pi / float(n_fft)) * freqs[:, None] * n[None, :]
    scale = window[None, :] / np.sqrt(float(n_fft))

    cos_basis = (np.cos(angles) * scale)[:, None, :].astype(np.float32)
    neg_sin_basis = (-np.sin(angles) * scale)[:, None, :].astype(np.float32)
    return np.ascontiguousarray(cos_basis), np.ascontiguousarray(neg_sin_basis)


def generate_istft_matmul_basis(n_fft: int = 4096) -> np.ndarray:
    """Generate fused orthonormal IRFFT + periodic Hann MatMul basis matrix.

    Layout stacks real cosine rows followed by imaginary (-sin) rows so that
    `frames = spec_concat @ basis` produces windowed time-domain frames of length n_fft.

    Returns:
        Contiguous float32 matrix with shape (n_fft + 2, n_fft).
    """
    window = _periodic_hann_window(n_fft)
    n = np.arange(n_fft, dtype=np.float64)
    num_freqs = n_fft // 2 + 1
    freqs = np.arange(num_freqs, dtype=np.float64)
    angles = (2.0 * np.pi / float(n_fft)) * freqs[:, None] * n[None, :]

    # Hermitian symmetry weights: DC and Nyquist appear once, interior bins twice.
    hermitian_scale = np.full(num_freqs, 2.0, dtype=np.float64)
    hermitian_scale[0] = 1.0
    hermitian_scale[-1] = 1.0

    factor = (hermitian_scale[:, None] * window[None, :]) / np.sqrt(float(n_fft))
    cos_rows = np.cos(angles) * factor
    neg_sin_rows = -np.sin(angles) * factor
    basis = np.concatenate([cos_rows, neg_sin_rows], axis=0).astype(np.float32)
    return np.ascontiguousarray(basis)


def generate_istft_ola_envelope(
    n_fft: int = 4096,
    hop_length: int = 1024,
    num_frames: int = 340,
    center_trim: int = 2048,
) -> np.ndarray:
    """Generate the precomputed squared periodic-Hann overlap-add normalization envelope.

    Returns:
        Contiguous 1D float32 array of length hop_length * (num_frames - 1) + n_fft - 2 * center_trim.
    """
    window_sq = _periodic_hann_window(n_fft) ** 2
    full_length = hop_length * (num_frames - 1) + n_fft
    envelope = np.zeros(full_length, dtype=np.float64)
    for frame_idx in range(num_frames):
        start = frame_idx * hop_length
        envelope[start : start + n_fft] += window_sq

    if center_trim > 0:
        trimmed = envelope[center_trim : full_length - center_trim]
    else:
        trimmed = envelope

    return np.ascontiguousarray(trimmed.astype(np.float32))


def generate_sinusoidal_pos_inv_freq(length: int, max_period: float = 10000.0) -> np.ndarray:
    """Generate deterministic sinusoidal positional encoding inverse frequencies.

    Matches `exp(-log(max_period) * arange(length) / length)` used by HTDemucs CrossTransformer.
    """
    idx = np.arange(length, dtype=np.float64)
    inv_freq = np.exp(-np.log(float(max_period)) * idx / float(length))
    return np.ascontiguousarray(inv_freq.astype(np.float32))


def generate_dsp_tensor(spec: Dict[str, Any]) -> np.ndarray:
    """Dispatch deterministic DSP tensor generation from a weight_map constant specification."""
    kind = str(spec.get("kind", "")).strip()
    n_fft = int(spec.get("n_fft", 4096))

    if kind == "stft_cos":
        cos_basis, _ = generate_stft_bases(n_fft=n_fft)
        return cos_basis
    if kind == "stft_neg_sin":
        _, neg_sin_basis = generate_stft_bases(n_fft=n_fft)
        return neg_sin_basis
    if kind == "istft_matmul_basis":
        return generate_istft_matmul_basis(n_fft=n_fft)
    if kind == "istft_ola_envelope":
        return generate_istft_ola_envelope(
            n_fft=n_fft,
            hop_length=int(spec.get("hop_length", 1024)),
            num_frames=int(spec.get("num_frames", 340)),
            center_trim=int(spec.get("center_trim", n_fft // 2)),
        )
    if kind == "sinusoidal_pos_inv_freq":
        return generate_sinusoidal_pos_inv_freq(
            length=int(spec["length"]),
            max_period=float(spec.get("max_period", 10000.0)),
        )

    raise ValueError(f"Unknown DSP constant generator kind: {kind!r}")
