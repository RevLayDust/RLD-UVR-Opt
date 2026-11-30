# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 RevLayDust

"""Objective audio output quality metrics for UVR CLI benchmarking.

Provides pure NumPy + soundfile signal evaluation without adding heavy
dependencies or contaminating timed inference/telemetry windows:
- Reference-free metrics: mixture consistency SNR and per-stem signal health
  (RMS dBFS, peak dBFS, clipping ratio, finiteness).
- Full-reference separation metrics (when ground-truth stems are supplied):
  SI-SDR, SDR, SIR, and SAR via orthogonal BSS subspace projection.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf

_EPS = 1e-10
_DB_FLOOR = -120.0
_STEM_PAREN_RE = re.compile(r"_\(([^()]+)\)$")
_AUDIO_EXTENSIONS = {".wav", ".flac", ".ogg", ".aiff", ".aif", ".mp3"}

_STEM_ALIAS_MAP = {
    "vocal": "vocals",
    "vocals": "vocals",
    "drum": "drums",
    "drums": "drums",
    "bass": "bass",
    "other": "other",
    "others": "other",
    "guitar": "guitar",
    "piano": "piano",
    "inst": "instrumental",
    "instrumental": "instrumental",
    "no vocals": "instrumental",
    "no_vocals": "instrumental",
}


def _load_audio_2d(audio_path: str | Path) -> Tuple[np.ndarray, int]:
    """Load an audio file as float32 2D array of shape (samples, channels)."""
    data, samplerate = sf.read(str(audio_path), dtype="float32", always_2d=True)
    return np.asarray(data, dtype=np.float32), int(samplerate)


def _resample_linear_2d(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Resample a 2D audio array (samples, channels) using pure NumPy linear interpolation."""
    if src_sr == dst_sr or src_sr <= 0 or dst_sr <= 0 or audio.shape[0] == 0:
        return audio
    new_len = max(1, int(round(audio.shape[0] * (float(dst_sr) / float(src_sr)))))
    if new_len == audio.shape[0]:
        return audio
    old_idx = np.linspace(0.0, 1.0, audio.shape[0], endpoint=False)
    new_idx = np.linspace(0.0, 1.0, new_len, endpoint=False)
    channels = [np.interp(new_idx, old_idx, audio[:, ch]) for ch in range(audio.shape[1])]
    return np.stack(channels, axis=1).astype(np.float32)


def _align_pair(est: np.ndarray, ref: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Align two 2D audio arrays (samples, channels) to common length and channels."""
    a = np.asarray(est, dtype=np.float64)
    b = np.asarray(ref, dtype=np.float64)
    if a.ndim == 1:
        a = a[:, np.newaxis]
    if b.ndim == 1:
        b = b[:, np.newaxis]

    if a.shape[1] != b.shape[1]:
        if a.shape[1] == 1:
            a = np.repeat(a, b.shape[1], axis=1)
        elif b.shape[1] == 1:
            b = np.repeat(b, a.shape[1], axis=1)
        else:
            min_ch = min(a.shape[1], b.shape[1])
            a = a[:, :min_ch]
            b = b[:, :min_ch]

    min_len = min(a.shape[0], b.shape[0])
    return a[:min_len], b[:min_len]


def extract_stem_label(path: Path) -> str:
    """Extract stem label from UVR naming '<base>_(<Stem>).wav' or file stem."""
    match = _STEM_PAREN_RE.search(path.stem)
    if match:
        return match.group(1).strip()
    return path.stem.strip()


def canonical_stem_key(label: str) -> str:
    """Normalize a stem label to a canonical lowercase comparison key."""
    clean = label.strip().lower().replace("-", " ")
    clean = re.sub(r"\s+", " ", clean)
    return _STEM_ALIAS_MAP.get(clean, clean)


def compute_signal_health(audio: np.ndarray) -> Dict[str, Any]:
    """Compute reference-free per-stem signal health metrics."""
    arr = np.asarray(audio, dtype=np.float64)
    is_finite = bool(np.isfinite(arr).all())
    if arr.size == 0:
        return {
            "rms_dbfs": _DB_FLOOR,
            "peak_dbfs": _DB_FLOOR,
            "clipping_ratio": 0.0,
            "is_finite": is_finite,
        }

    safe_arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0) if not is_finite else arr
    rms = float(np.sqrt(np.mean(safe_arr ** 2)))
    peak = float(np.max(np.abs(safe_arr)))
    rms_dbfs = max(_DB_FLOOR, 20.0 * math.log10(max(rms, 1e-12)))
    peak_dbfs = max(_DB_FLOOR, 20.0 * math.log10(max(peak, 1e-12)))
    clipping_ratio = float(np.mean(np.abs(safe_arr) >= 0.9999))

    return {
        "rms_dbfs": round(rms_dbfs, 4),
        "peak_dbfs": round(peak_dbfs, 4),
        "clipping_ratio": round(clipping_ratio, 6),
        "is_finite": is_finite,
    }


def compute_mix_consistency_snr_db(
    mix: np.ndarray,
    stem_arrays: Sequence[np.ndarray],
) -> Optional[float]:
    """Compute SNR (dB) between input mixture and sum of generated complementary stems."""
    if len(stem_arrays) < 2:
        return None

    mix_2d = np.asarray(mix, dtype=np.float64)
    if mix_2d.ndim == 1:
        mix_2d = mix_2d[:, np.newaxis]
    if mix_2d.size == 0:
        return None

    aligned_stems: List[np.ndarray] = []
    min_len = mix_2d.shape[0]
    target_ch = mix_2d.shape[1]

    for stem in stem_arrays:
        s_aligned, m_aligned = _align_pair(stem, mix_2d)
        min_len = min(min_len, s_aligned.shape[0], m_aligned.shape[0])
        target_ch = min(target_ch, s_aligned.shape[1])
        aligned_stems.append(s_aligned)

    if min_len == 0:
        return None

    mix_trimmed = mix_2d[:min_len, :target_ch]
    recon = np.zeros_like(mix_trimmed, dtype=np.float64)
    for s_arr in aligned_stems:
        recon += s_arr[:min_len, :target_ch]

    mix_energy = float(np.sum(mix_trimmed ** 2))
    err_energy = float(np.sum((mix_trimmed - recon) ** 2))
    if mix_energy < _EPS:
        return 0.0 if err_energy < _EPS else round(10.0 * math.log10(_EPS / (err_energy + _EPS)), 4)

    snr_db = 10.0 * math.log10((mix_energy + _EPS) / (err_energy + _EPS))
    return round(float(snr_db), 4)


def compute_si_sdr_db(estimate: np.ndarray, reference: np.ndarray) -> float:
    """Compute Scale-Invariant Signal-to-Distortion Ratio (SI-SDR) in dB."""
    est_2d, ref_2d = _align_pair(estimate, reference)
    s_hat = est_2d.reshape(-1)
    s = ref_2d.reshape(-1)
    if s.size == 0:
        return 0.0

    ref_energy = float(np.dot(s, s))
    est_energy = float(np.dot(s_hat, s_hat))
    if ref_energy < _EPS:
        if est_energy < _EPS:
            return 0.0
        return round(float(10.0 * math.log10(_EPS / (est_energy + _EPS))), 4)

    scale = float(np.dot(s_hat, s)) / (ref_energy + _EPS)
    s_target = scale * s
    e_noise = s_hat - s_target

    target_energy = float(np.dot(s_target, s_target))
    noise_energy = float(np.dot(e_noise, e_noise))
    return round(float(10.0 * math.log10((target_energy + _EPS) / (noise_energy + _EPS))), 4)


def compute_sdr_db(estimate: np.ndarray, reference: np.ndarray) -> float:
    """Compute standard Signal-to-Distortion Ratio (SDR) in dB."""
    est_2d, ref_2d = _align_pair(estimate, reference)
    s_hat = est_2d.reshape(-1)
    s = ref_2d.reshape(-1)
    if s.size == 0:
        return 0.0

    ref_energy = float(np.dot(s, s))
    err = s_hat - s
    err_energy = float(np.dot(err, err))
    if ref_energy < _EPS and err_energy < _EPS:
        return 0.0

    return round(float(10.0 * math.log10((ref_energy + _EPS) / (err_energy + _EPS))), 4)


def compute_bss_sir_sar_db(
    estimate: np.ndarray,
    target_reference: np.ndarray,
    all_references: Sequence[np.ndarray],
) -> Tuple[Optional[float], float]:
    """Compute BSS SIR and SAR (dB) via orthogonal projection onto reference stem subspace.

    Returns (sir_db, sar_db). sir_db is None when fewer than 2 reference stems
    are supplied because the interference subspace is undefined for a single stem.
    """
    est_2d, ref_2d = _align_pair(estimate, target_reference)
    min_len = est_2d.shape[0]
    target_ch = est_2d.shape[1]

    aligned_refs: List[np.ndarray] = []
    for ref_arr in all_references:
        r_aligned, _ = _align_pair(ref_arr, ref_2d)
        min_len = min(min_len, r_aligned.shape[0])
        target_ch = min(target_ch, r_aligned.shape[1])
        aligned_refs.append(r_aligned)

    if min_len == 0:
        return (0.0 if len(aligned_refs) >= 2 else None), 0.0

    s_hat = est_2d[:min_len, :target_ch].reshape(-1)
    s_j = ref_2d[:min_len, :target_ch].reshape(-1)
    ref_energy = float(np.dot(s_j, s_j))
    est_energy = float(np.dot(s_hat, s_hat))

    if ref_energy < _EPS:
        s_target = np.zeros_like(s_j)
    else:
        s_target = (float(np.dot(s_hat, s_j)) / (ref_energy + _EPS)) * s_j

    if len(aligned_refs) >= 2:
        ref_matrix = np.column_stack([r[:min_len, :target_ch].reshape(-1) for r in aligned_refs])
        coeffs, _, _, _ = np.linalg.lstsq(ref_matrix, s_hat, rcond=None)
        p_all = ref_matrix @ coeffs
        e_interf = p_all - s_target
        e_artif = s_hat - p_all

        target_energy = float(np.dot(s_target, s_target))
        interf_energy = float(np.dot(e_interf, e_interf))
        if ref_energy < _EPS and interf_energy < _EPS:
            sir_db: Optional[float] = 0.0
        else:
            sir_db = round(float(10.0 * math.log10((target_energy + _EPS) / (interf_energy + _EPS))), 4)

        sig_plus_interf = s_target + e_interf
        si_energy = float(np.dot(sig_plus_interf, sig_plus_interf))
        artif_energy = float(np.dot(e_artif, e_artif))
        if si_energy < _EPS and artif_energy < _EPS:
            sar_db = 0.0
        else:
            sar_db = round(float(10.0 * math.log10((si_energy + _EPS) / (artif_energy + _EPS))), 4)
        return sir_db, sar_db

    # Single reference stem: interference subspace is undefined (SIR=None), SAR reduces to SI-SDR
    e_artif = s_hat - s_target
    target_energy = float(np.dot(s_target, s_target))
    artif_energy = float(np.dot(e_artif, e_artif))
    if ref_energy < _EPS and est_energy < _EPS:
        return None, 0.0
    sar_db = round(float(10.0 * math.log10((target_energy + _EPS) / (artif_energy + _EPS))), 4)
    return None, sar_db


def _discover_reference_stems(reference_dir: Path) -> Dict[str, Path]:
    """Map canonical stem keys to ground-truth audio paths inside reference_dir."""
    ref_map: Dict[str, Path] = {}
    if not reference_dir.is_dir():
        return ref_map

    for item in sorted(reference_dir.iterdir(), key=lambda p: p.name.lower()):
        if not item.is_file() or item.suffix.lower() not in _AUDIO_EXTENSIONS:
            continue
        key = canonical_stem_key(extract_stem_label(item))
        ref_map.setdefault(key, item)
    return ref_map


def _safe_mean(values: Sequence[Optional[float]]) -> Optional[float]:
    valid = [float(v) for v in values if v is not None and math.isfinite(v)]
    if not valid:
        return None
    return round(sum(valid) / len(valid), 4)


def evaluate_separation_quality(
    input_audio_path: str | Path,
    output_stem_paths: Sequence[str | Path],
    reference_dir: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Evaluate reference-free and optional full-reference quality metrics for separated stems."""
    input_path = Path(input_audio_path).resolve()
    mix_audio, mix_sr = _load_audio_2d(input_path)

    loaded_outputs: List[Tuple[str, str, Path, np.ndarray]] = []
    stems_report: Dict[str, Dict[str, Any]] = {}

    for raw_path in output_stem_paths:
        stem_path = Path(raw_path).resolve()
        if not stem_path.is_file():
            continue
        label = extract_stem_label(stem_path)
        key = canonical_stem_key(label)
        audio, stem_sr = _load_audio_2d(stem_path)
        if stem_sr != mix_sr:
            audio = _resample_linear_2d(audio, stem_sr, mix_sr)
        health = compute_signal_health(audio)
        stems_report[label] = {
            "file": stem_path.name,
            **health,
        }
        loaded_outputs.append((label, key, stem_path, audio))

    mix_consistency = compute_mix_consistency_snr_db(
        mix_audio,
        [item[3] for item in loaded_outputs],
    )

    ref_dir_resolved: Optional[Path] = Path(reference_dir).resolve() if reference_dir else None
    ref_stems_evaluated: List[str] = []
    si_sdr_vals: List[Optional[float]] = []
    sdr_vals: List[Optional[float]] = []
    sir_vals: List[Optional[float]] = []
    sar_vals: List[Optional[float]] = []

    if ref_dir_resolved is not None and ref_dir_resolved.is_dir():
        ref_path_map = _discover_reference_stems(ref_dir_resolved)
        loaded_refs: Dict[str, Tuple[Path, np.ndarray]] = {}
        for r_key, r_path in ref_path_map.items():
            try:
                r_audio, r_sr = _load_audio_2d(r_path)
                if r_sr != mix_sr:
                    r_audio = _resample_linear_2d(r_audio, r_sr, mix_sr)
                loaded_refs[r_key] = (r_path, r_audio)
            except Exception:
                continue

        all_ref_arrays = [pair[1] for pair in loaded_refs.values()]
        for label, key, _stem_path, est_audio in loaded_outputs:
            if key not in loaded_refs:
                continue
            ref_path, ref_audio = loaded_refs[key]
            si_sdr = compute_si_sdr_db(est_audio, ref_audio)
            sdr = compute_sdr_db(est_audio, ref_audio)
            sir, sar = compute_bss_sir_sar_db(est_audio, ref_audio, all_ref_arrays)

            stems_report[label].update({
                "reference_file": ref_path.name,
                "si_sdr_db": si_sdr,
                "sdr_db": sdr,
                "sir_db": sir,
                "sar_db": sar,
            })
            ref_stems_evaluated.append(label)
            si_sdr_vals.append(si_sdr)
            sdr_vals.append(sdr)
            sir_vals.append(sir)
            sar_vals.append(sar)

    return {
        "reference_dir": str(ref_dir_resolved) if ref_dir_resolved is not None else None,
        "reference_stems_evaluated": ref_stems_evaluated,
        "mix_consistency_snr_db": mix_consistency,
        "mean_si_sdr_db": _safe_mean(si_sdr_vals),
        "mean_sdr_db": _safe_mean(sdr_vals),
        "mean_sir_db": _safe_mean(sir_vals),
        "mean_sar_db": _safe_mean(sar_vals),
        "stems": stems_report,
    }
