# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 RevLayDust

"""Model resolution and headless configuration adapter for UVR models.

Discovers models, computes UVR MD5 hashes, parses model configurations,
and constructs HeadlessModelData objects suitable for direct ingestion by
separate.py separator classes (SeperateMDX, SeperateMDXC, SeperateVR, SeperateDemucs).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from gui_data.constants import (
    ALL_STEMS,
    CKPT,
    DEFAULT,
    DEMUCS_2_SOURCE,
    DEMUCS_2_SOURCE_MAPPER,
    DEMUCS_4_SOURCE,
    DEMUCS_4_SOURCE_LIST,
    DEMUCS_4_SOURCE_MAPPER,
    DEMUCS_6_SOURCE_LIST,
    DEMUCS_6_SOURCE_MAPPER,
    DEMUCS_6_STEM_MODEL,
    DEMUCS_ARCH_TYPE,
    DEMUCS_NEWER_TAGS,
    DEMUCS_UVR_MODEL,
    DEMUCS_V1,
    DEMUCS_V1_TAG,
    DEMUCS_V2,
    DEMUCS_V2_TAG,
    DEMUCS_V3,
    DEMUCS_V3_TAG,
    DEMUCS_V4,
    DEMUCS_V4_TAG,
    DEMUCS_VERSION_MAPPER,
    INST_STEM,
    M4A,
    MDX_ARCH_TYPE,
    MODEL_PRECISION_DEFAULT,
    MODEL_PRECISION_FP16,
    MODEL_PRECISION_FP32,
    # Temporarily disabled: BF16 will be genuinely implemented once everything is stable.
    # MODEL_PRECISION_BF16,
    MODEL_PRECISION_OPTIONS,
    MP3,
    NO_MODEL,
    ONNX,
    OPUS,
    PRIMARY_STEM,
    PTH,
    VOCAL_STEM,
    VR_ARCH_TYPE,
    WAV,
    YAML,
    normalize_model_precision,
    secondary_stem,
)
from .cli import (
    _BF16_DISABLED_MESSAGE,
    _EXPERIMENTAL_BF16_PRECISION,
    is_bf16_precision_request,
    normalize_backend_arg,
    normalize_demucs_stem_arg,
    normalize_output_format_arg,
    resolve_effective_bitrate,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
MDX_MODELS_DIR = MODELS_DIR / "MDX_Net_Models"
VR_MODELS_DIR = MODELS_DIR / "VR_Models"
DEMUCS_MODELS_DIR = MODELS_DIR / "Demucs_Models"
DEMUCS_NEWER_REPO_DIR = DEMUCS_MODELS_DIR / "v3_v4_repo"

MDX_HASH_DIR = MDX_MODELS_DIR / "model_data"
MDX_HASH_JSON = MDX_HASH_DIR / "model_data.json"
MDX_C_CONFIG_PATH = MDX_HASH_DIR / "mdx_c_configs"
MDX_NAME_MAPPER_PATH = MDX_HASH_DIR / "model_name_mapper.json"

VR_HASH_DIR = VR_MODELS_DIR / "model_data"
VR_HASH_JSON = VR_HASH_DIR / "model_data.json"
VR_PARAM_DIR = PROJECT_ROOT / "lib_v5" / "vr_network" / "modelparams"

DEMUCS_NAME_MAPPER_PATH = DEMUCS_MODELS_DIR / "model_data" / "model_name_mapper.json"


def compute_uvr_hash(model_path: str | Path) -> str:
    """Compute the model hash using UVR's exact algorithm.

    Reads the last 10,000 * 1024 bytes (or full file if smaller) and computes MD5.
    """
    path = Path(model_path).resolve()
    with open(path, "rb") as stream:
        try:
            stream.seek(-10000 * 1024, 2)
            return hashlib.md5(stream.read()).hexdigest()
        except (OSError, ValueError):
            stream.seek(0)
            return hashlib.md5(stream.read()).hexdigest()


class HeadlessModelData:
    """Lightweight configuration container compatible with SeperateAttributes."""

    def __init__(self, **kwargs: Any) -> None:
        # Default flags matching SeperateAttributes expectations
        self.process_method: str = MDX_ARCH_TYPE
        self.model_path: str = ""
        self.model_name: str = ""
        self.model_basename: str = ""
        self.model_hash: Optional[str] = None
        self.model_status: bool = True
        self.device_set: str = "0"
        self.execution_provider: str = "CUDAExecutionProvider"
        self.is_gpu_conversion: int = 0
        self.is_use_opencl: bool = False
        self.model_precision: str = MODEL_PRECISION_DEFAULT
        self.save_format: str = WAV
        self.wav_type_set: str = "PCM_16"
        self.mp3_bit_set: str = "320k"
        self.m4a_bit_set: str = "256k"
        self.opus_bit_set: str = "192k"
        self.output_bitrate: Optional[str] = None
        self.is_normalization: bool = False
        self.is_primary_stem_only: bool = False
        self.is_secondary_stem_only: bool = False
        self.is_pitch_change: bool = False
        self.semitone_shift: float = 0.0
        self.is_match_frequency_pitch: bool = False
        self.is_invert_spec: bool = False
        self.is_deverb_vocals: bool = False
        self.is_mixer_mode: bool = False
        self.primary_stem: str = "Instrumental"
        self.secondary_stem: str = "Vocals"
        self.primary_stem_native: str = "Instrumental"
        self.model_samplerate: int = 44100
        self.model_capacity: Tuple[int, int] = (32, 128)
        self.is_vr_51_model: bool = False

        # Secondary / chain model placeholders
        self.is_secondary_model: bool = False
        self.is_secondary_model_activated: bool = False
        self.secondary_model: Any = None
        self.secondary_model_scale: Any = None
        self.primary_model_primary_stem: Any = None
        self.is_primary_model_primary_stem_only: bool = False
        self.is_primary_model_secondary_stem_only: bool = False
        self.is_pre_proc_model: bool = False
        self.pre_proc_model_activated: bool = False
        self.pre_proc_model: Any = None
        self.vocal_split_model: Any = None
        self.is_vocal_split_model: bool = False
        self.is_vocal_split_model_activated: bool = False
        self.is_save_inst_vocal_splitter: bool = False
        self.is_inst_only_voc_splitter: bool = False
        self.is_save_vocal_only: bool = False
        self.is_karaoke: bool = False
        self.is_bv_model: bool = False
        self.bv_model_rebalance: float = 0.0
        self.is_sec_bv_rebalance: bool = False
        self.deverb_vocal_opt: Any = None
        self.DENOISER_MODEL: Any = None
        self.DEVERBER_MODEL: Any = None

        # Ensemble flags
        self.is_ensemble_mode: bool = False
        self.is_4_stem_ensemble: bool = False
        self.is_multi_stem_ensemble: bool = False
        self.ensemble_primary_stem: Any = None
        self.ensemble_secondary_stem: Any = None

        # MDX specific
        self.is_mdx_ckpt: bool = False
        self.is_mdx_c: bool = False
        self.mdx_c_configs: Any = None
        self.mdx_dim_f_set: int = 2048
        self.mdx_dim_t_set: int = 8
        self.mdx_n_fft_scale_set: int = 6144
        self.compensate: Optional[float] = 1.035
        self.mdxnet_stem_select: str = "Vocals"
        self.mdx_batch_size: int = 1
        self.mdx_segment_size: int = 256
        self.overlap: float = 0.25
        self.overlap_mdx: Any = "Default"
        self.overlap_mdx23: int = 8
        self.chunks: int = 0
        self.margin: int = 44100
        self.is_adaptive_chunk: bool = False
        self.is_denoise: bool = False
        self.is_denoise_model: bool = False
        self.is_mdx_combine_stems: bool = False
        self.is_mdx_c_seg_def: bool = False
        self.mixer_path: str = str(MDX_MODELS_DIR / "mixer_val.ckpt")

        # VR specific
        self.vr_model_param: Any = None
        self.is_high_end_process: str = "mirroring"
        self.is_tta: bool = False
        self.is_post_process: bool = False
        self.window_size: int = 512
        self.batch_size: int = 1
        self.crop_size: int = 256
        self.post_process_threshold: float = 0.2
        self.aggression_setting: float = 0.05

        # Demucs specific
        self.demucs_version: str = DEMUCS_V4
        self.demucs_stems: str = ALL_STEMS
        self.demucs_source_list: List[str] = list(DEMUCS_4_SOURCE_LIST)
        self.demucs_source_map: Dict[str, Any] = dict(DEMUCS_4_SOURCE_MAPPER)
        self.demucs_stem_count: int = 4
        self.shifts: int = 0
        self.segment: Any = DEFAULT
        self.is_split_mode: bool = True
        self.is_chunk_demucs: bool = False
        self.is_demucs_combine_stems: bool = False
        self.secondary_model_4_stem: List[Any] = []
        self.secondary_model_4_stem_scale: List[Any] = []
        self.is_demucs_pre_proc_model_inst_mix: bool = False

        for k, v in kwargs.items():
            setattr(self, k, v)


def _load_json(path: Path) -> Dict[str, Any]:
    if path.is_file():
        try:
            with path.open("r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def list_available_models(backend: str) -> List[Dict[str, Any]]:
    """Discover installed ONNX models scoped strictly to the specified backend.

    Args:
        backend: Mandatory backend name or alias ('mdx', 'mdx-net', 'mdxnet', 'demucs').
                 Passing None or an unrecognized backend raises ValueError.
    """
    norm_backend = normalize_backend_arg(backend)
    results: List[Dict[str, Any]] = []

    if norm_backend == MDX_ARCH_TYPE:
        if MDX_MODELS_DIR.is_dir():
            files = sorted(MDX_MODELS_DIR.iterdir(), key=lambda p: p.name.lower())
            for file in files:
                if file.is_file() and file.suffix.lower() == ONNX:
                    results.append({
                        "name": file.name,
                        "basename": file.stem,
                        "path": str(file),
                        "architecture": MDX_ARCH_TYPE,
                        "size_mb": round(file.stat().st_size / (1024 * 1024), 2),
                        "format": file.suffix.lower(),
                    })
        return results

    if norm_backend == DEMUCS_ARCH_TYPE:
        # Mirror separate.py monolithic Demucs ONNX discovery without importing separate.py:
        # surface installed .onnx files only, hiding orphan .yaml configs and legacy .th checkpoints.
        seen_paths: set[str] = set()
        for search_dir in (DEMUCS_NEWER_REPO_DIR, DEMUCS_MODELS_DIR):
            if not search_dir.is_dir():
                continue
            files = sorted(search_dir.iterdir(), key=lambda p: p.name.lower())
            for file in files:
                if not (file.is_file() and file.suffix.lower() == ONNX):
                    continue
                norm_key = os.path.normcase(os.path.normpath(os.path.abspath(str(file))))
                if norm_key in seen_paths:
                    continue
                seen_paths.add(norm_key)
                results.append({
                    "name": file.name,
                    "basename": file.stem,
                    "path": str(file),
                    "architecture": DEMUCS_ARCH_TYPE,
                    "size_mb": round(file.stat().st_size / (1024 * 1024), 2),
                    "format": file.suffix.lower(),
                })
        return results

    raise ValueError(f"Unsupported backend: '{backend}'")


def resolve_model_file(model_identifier: str, backend: str) -> Tuple[Path, str]:
    """Resolve a model name, filename, or path strictly within the requested backend.

    Args:
        model_identifier: Model filename, stem, YAML name (Demucs), or file path.
        backend: Mandatory backend name or alias ('mdx', 'demucs').
    """
    norm_backend = normalize_backend_arg(backend)
    raw_ident = str(model_identifier).strip()
    ident_path = Path(raw_ident)

    if norm_backend == MDX_ARCH_TYPE:
        # 1. Direct path check
        direct_path = ident_path.resolve()
        if direct_path.is_file():
            ext = direct_path.suffix.lower()
            if ext != ONNX:
                raise ValueError(
                    f"Non-ONNX model format '{ext}' is not supported for MDX-Net CLI inference. "
                    f"Only .onnx models are accepted. Got: {direct_path.name}"
                )
            return direct_path, MDX_ARCH_TYPE

        # 2. Search by filename or stem inside MDX_Net_Models
        for candidate in (
            MDX_MODELS_DIR / raw_ident,
            MDX_MODELS_DIR / f"{raw_ident}.onnx",
        ):
            if candidate.is_file() and candidate.suffix.lower() == ONNX:
                return candidate.resolve(), MDX_ARCH_TYPE

        # 3. Fallback search through discovered MDX ONNX models
        for m in list_available_models(MDX_ARCH_TYPE):
            if raw_ident.lower() in (m["name"].lower(), m["basename"].lower()):
                return Path(m["path"]).resolve(), MDX_ARCH_TYPE

        raise FileNotFoundError(
            f"MDX-Net ONNX model '{model_identifier}' could not be located in "
            f"models/MDX_Net_Models/. Ensure the .onnx file is present."
        )

    if norm_backend == DEMUCS_ARCH_TYPE:
        demucs_dirs: List[Path] = []
        if ident_path.parent and str(ident_path.parent) != ".":
            demucs_dirs.append(ident_path.parent.resolve())
        demucs_dirs.extend([DEMUCS_NEWER_REPO_DIR, DEMUCS_MODELS_DIR])

        def _try_lazy_assemble(ident_for_assembler: str, dirs_to_search: List[Path]) -> Optional[Path]:
            try:
                from engine.demucs_assembler import ensure_demucs_onnx_from_local_th

                assembled = ensure_demucs_onnx_from_local_th(
                    ident_for_assembler,
                    dirs_to_search,
                    progress_callback=lambda msg, _frac: print(f"[DEMUCS-ASSEMBLER] {msg}"),
                )
                if assembled is not None and assembled.is_file():
                    return assembled.resolve()
            except Exception as exc:
                print(f"[DEMUCS-ASSEMBLER] [WARN] Lazy ONNX assembly failed for '{ident_for_assembler}': {exc}")
            return None

        # 1. Explicit YAML configuration -> resolve to backing monolithic <stem>.onnx
        if ident_path.suffix.lower() in (YAML, ".yml"):
            stem_base = ident_path.stem
            mono_filename = f"{stem_base}.onnx"
            for search_dir in demucs_dirs:
                candidate = search_dir / mono_filename
                if candidate.is_file():
                    return candidate.resolve(), DEMUCS_ARCH_TYPE
            assembled = _try_lazy_assemble(ident_path.name, demucs_dirs)
            if assembled is not None:
                return assembled, DEMUCS_ARCH_TYPE
            raise FileNotFoundError(
                f"Demucs ONNX weights '{mono_filename}' for '{ident_path.name}' could not be found "
                f"in models/Demucs_Models/v3_v4_repo/. Ensure the monolithic .onnx file is installed "
                f"(or run 'python -m uvr_cli download-demucs {stem_base}')."
            )

        # 2. Direct path check
        direct_path = ident_path.resolve()
        if direct_path.is_file():
            ext = direct_path.suffix.lower()
            if ext == ONNX:
                return direct_path, DEMUCS_ARCH_TYPE
            if ext == ".th":
                from engine.demucs_assembler import find_spec_by_th_filename

                if find_spec_by_th_filename(direct_path.name) is not None:
                    assembled = _try_lazy_assemble(str(direct_path), [direct_path.parent, *demucs_dirs])
                    if assembled is not None:
                        return assembled, DEMUCS_ARCH_TYPE
            raise ValueError(
                f"Legacy or unsupported Demucs model format '{ext}' cannot be used in Demucs ONNX CLI mode. "
                f"Provide a monolithic .onnx file (or a .yaml backed by <name>.onnx). Got: {direct_path.name}"
            )

        # 3. Search by filename or stem across Demucs model directories
        for search_dir in (DEMUCS_NEWER_REPO_DIR, DEMUCS_MODELS_DIR):
            for candidate in (
                search_dir / raw_ident,
                search_dir / f"{raw_ident}.onnx",
            ):
                if candidate.is_file() and candidate.suffix.lower() == ONNX:
                    return candidate.resolve(), DEMUCS_ARCH_TYPE

        # 4. Fallback search through discovered Demucs ONNX models
        for m in list_available_models(DEMUCS_ARCH_TYPE):
            if raw_ident.lower() in (m["name"].lower(), m["basename"].lower()):
                return Path(m["path"]).resolve(), DEMUCS_ARCH_TYPE

        # 5. Lazy assembly if an official Meta .th checkpoint already exists locally
        assembled = _try_lazy_assemble(raw_ident, demucs_dirs)
        if assembled is not None:
            return assembled, DEMUCS_ARCH_TYPE

        raise FileNotFoundError(
            f"Demucs ONNX model '{model_identifier}' could not be located in "
            f"models/Demucs_Models/v3_v4_repo/. Ensure the monolithic .onnx file is installed "
            f"(or run 'python -m uvr_cli download-demucs htdemucs')."
        )

    raise ValueError(f"Unsupported backend: '{backend}'")


def parse_and_validate_device(device_str: str) -> Tuple[bool, str, str]:
    """Parse and validate CLI device string.

    Returns:
        (is_gpu, device_index, execution_provider)

    Raises:
        ValueError if the device format or name is invalid.
    """
    dev = device_str.strip().lower()
    if dev == "cpu":
        return False, "0", "CPUExecutionProvider"

    parts = dev.split(":")
    prefix = parts[0]
    index = parts[1] if len(parts) > 1 else "0"

    if prefix not in ("cuda", "trt_rtx"):
        raise ValueError(
            f"Invalid device '{device_str}'. Valid choices are: 'cuda[:N]', 'trt_rtx[:N]', or 'cpu' (e.g. 'cuda:0', 'trt_rtx:0', 'cpu')."
        )

    if not index.isdigit():
        raise ValueError(
            f"Invalid device index in '{device_str}'. Device index must be an integer (e.g. 'cuda:0', 'trt_rtx:0')."
        )

    if prefix == "trt_rtx":
        ep = "NvTensorRTRTXExecutionProvider"
    else:
        ep = "CUDAExecutionProvider"

    return True, index, ep


def _parse_mdx_segment_size(segment_size: Any) -> int:
    raw = str(segment_size).strip()
    try:
        # Reject floats like '7.8' or non-numeric strings like 'Default' for MDX
        if "." in raw:
            raise ValueError()
        parsed = int(raw)
    except (ValueError, TypeError) as exc:
        raise ValueError(
            f"Invalid MDX-Net '--segment-size' value '{segment_size}'. Expected a positive integer (e.g. 256, 4000)."
        ) from exc
    if parsed <= 0:
        raise ValueError(
            f"Invalid MDX-Net '--segment-size' value '{segment_size}'. Value must be greater than 0."
        )
    return parsed


def _parse_demucs_segment_size(segment_size: Any) -> Any:
    raw = str(segment_size).strip()
    if not raw or raw.lower() == DEFAULT.lower():
        return DEFAULT
    try:
        val = float(raw)
    except (ValueError, TypeError) as exc:
        raise ValueError(
            f"Invalid Demucs '--segment-size' value '{segment_size}'. "
            "Expected 'Default', positive seconds (e.g. 2, 4, 7.8), or sample count (>= 1000)."
        ) from exc
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(
            f"Invalid Demucs '--segment-size' value '{segment_size}'. Value must be a positive number."
        )
    if val >= 1000.0 and val.is_integer():
        return int(val)
    return raw


def build_headless_model_data(
    model_path: Path,
    architecture: str,
    precision: str = MODEL_PRECISION_DEFAULT,
    device: str = "cuda:0",
    segment_size: Optional[Any] = None,
    overlap: Optional[float] = None,
    batch_size: int = 1,
    demucs_stems: Optional[str] = None,
    allow_experimental_bf16: bool = False,
    save_format: str = WAV,
    bitrate: str = "auto",
) -> HeadlessModelData:
    """Build a complete HeadlessModelData object configured for the requested model."""
    model_path = Path(model_path).resolve()
    model_name = model_path.name
    model_basename = model_path.stem
    model_hash = compute_uvr_hash(model_path)

    is_gpu, device_set, chosen_ep = parse_and_validate_device(device)

    # Provider availability and fallback
    if is_gpu:
        import torch
        if not torch.cuda.is_available():
            print(f"[WARN] GPU acceleration requested ('{device}') but CUDA is not available. Falling back to CPU.")
            is_gpu = False
            device_set = "0"
            chosen_ep = "CPUExecutionProvider"
        elif chosen_ep == "NvTensorRTRTXExecutionProvider":
            try:
                from engine.tensorrt_rtx import is_trt_rtx_available
                dev_idx = int(device_set)
                if not is_trt_rtx_available(dev_idx):
                    print(f"[BACKEND] TensorRT-RTX EP is not available on device {dev_idx}. Falling back to CUDAExecutionProvider.")
                    chosen_ep = "CUDAExecutionProvider"
            except Exception:
                print("[BACKEND] TensorRT-RTX EP check failed. Falling back to CUDAExecutionProvider.")
                chosen_ep = "CUDAExecutionProvider"

    clean_prec = str(precision).strip().lower()
    if is_bf16_precision_request(clean_prec):
        if not allow_experimental_bf16:
            raise ValueError(_BF16_DISABLED_MESSAGE)
        precision = _EXPERIMENTAL_BF16_PRECISION
    elif clean_prec in ("fp32", "32"):
        precision = MODEL_PRECISION_FP32
    elif clean_prec in ("fp16", "16"):
        precision = MODEL_PRECISION_FP16
    # Temporarily disabled: BF16 will be genuinely implemented once everything is stable.
    # elif clean_prec in ("bf16",):
    #     precision = MODEL_PRECISION_BF16

    norm_precision = normalize_model_precision(precision)
    if is_bf16_precision_request(norm_precision) and not allow_experimental_bf16:
        raise ValueError(_BF16_DISABLED_MESSAGE)

    norm_save_format = normalize_output_format_arg(save_format)
    effective_bitrate = resolve_effective_bitrate(norm_save_format, bitrate)

    data = HeadlessModelData(
        process_method=architecture,
        model_path=str(model_path),
        model_name=model_name,
        model_basename=model_basename,
        model_hash=model_hash,
        model_precision=norm_precision,
        device_set=device_set,
        device_name=device,
        is_gpu_conversion=0 if is_gpu else -1,
    )
    data.execution_provider = chosen_ep
    data.save_format = norm_save_format
    data.output_bitrate = effective_bitrate
    if norm_save_format == MP3 and effective_bitrate is not None:
        data.mp3_bit_set = effective_bitrate
    elif norm_save_format == M4A and effective_bitrate is not None:
        data.m4a_bit_set = effective_bitrate
    elif norm_save_format == OPUS and effective_bitrate is not None:
        data.opus_bit_set = effective_bitrate

    if overlap is not None:
        data.overlap = overlap
        data.overlap_mdx = overlap
        try:
            data.overlap_mdx23 = int(overlap)
        except Exception:
            pass

    data.batch_size = batch_size
    data.mdx_batch_size = batch_size

    if architecture == MDX_ARCH_TYPE:
        if segment_size is not None:
            mdx_seg = _parse_mdx_segment_size(segment_size)
            data.segment_size = mdx_seg
            data.mdx_segment_size = mdx_seg

        data.is_mdx_ckpt = model_name.endswith(CKPT)

        # Check for model settings in hash json, then model_data.json
        hash_file = MDX_HASH_DIR / f"{model_hash}.json"
        hash_data = _load_json(hash_file)
        if not hash_data:
            master_data = _load_json(MDX_HASH_JSON)
            hash_data = master_data.get(model_hash, {})

        if hash_data:
            if "config_yaml" in hash_data:
                data.is_mdx_c = True
                cfg_path = MDX_C_CONFIG_PATH / hash_data["config_yaml"]
                if cfg_path.is_file():
                    import yaml
                    from ml_collections import ConfigDict

                    with cfg_path.open("r", encoding="utf-8") as f:
                        data.mdx_c_configs = ConfigDict(yaml.load(f, Loader=yaml.FullLoader))
                    target = getattr(data.mdx_c_configs.training, "target_instrument", None)
                    if target:
                        data.primary_stem = target
                    else:
                        stems = getattr(data.mdx_c_configs.training, "instruments", ["Vocals"])
                        data.primary_stem = stems[0]
            else:
                data.compensate = hash_data.get("compensate", 1.035)
                data.mdx_dim_f_set = hash_data.get("mdx_dim_f_set", 2048)
                data.mdx_dim_t_set = hash_data.get("mdx_dim_t_set", 8)
                data.mdx_n_fft_scale_set = hash_data.get("mdx_n_fft_scale_set", 6144)
                data.primary_stem = hash_data.get("primary_stem", "Instrumental")
                data.primary_stem_native = data.primary_stem
                data.is_karaoke = hash_data.get("is_karaoke", False)

        data.secondary_stem = secondary_stem(data.primary_stem)

    elif architecture == VR_ARCH_TYPE:
        if segment_size is not None:
            data.segment_size = _parse_mdx_segment_size(segment_size)

        hash_file = VR_HASH_DIR / f"{model_hash}.json"
        hash_data = _load_json(hash_file)
        if not hash_data:
            master_data = _load_json(VR_HASH_JSON)
            hash_data = master_data.get(model_hash, {})

        if hash_data:
            data.primary_stem = hash_data.get("primary_stem", "Vocals")
            data.secondary_stem = secondary_stem(data.primary_stem)
            vr_param_file = VR_PARAM_DIR / f"{hash_data.get('vr_model_param', '1_HP-UVR')}.json"
            if vr_param_file.is_file():
                from lib_v5.vr_network.model_param_init import ModelParameters
                data.vr_model_param = ModelParameters(str(vr_param_file))
                data.model_samplerate = data.vr_model_param.param.get("sr", 44100)

            if "nout" in hash_data and "nout_lstm" in hash_data:
                data.model_capacity = (hash_data["nout"], hash_data["nout_lstm"])
                data.is_vr_51_model = True

    elif architecture == DEMUCS_ARCH_TYPE:
        data.demucs_version = DEMUCS_V4
        for ver, tag in DEMUCS_VERSION_MAPPER.items():
            if tag in model_name:
                data.demucs_version = ver

        lower_model = model_name.lower()
        if DEMUCS_UVR_MODEL.lower() in lower_model:
            data.demucs_source_list = list(DEMUCS_2_SOURCE)
            data.demucs_source_map = dict(DEMUCS_2_SOURCE_MAPPER)
            data.demucs_stem_count = 2
        elif DEMUCS_6_STEM_MODEL.lower() in lower_model:
            data.demucs_source_list = list(DEMUCS_6_SOURCE_LIST)
            data.demucs_source_map = dict(DEMUCS_6_SOURCE_MAPPER)
            data.demucs_stem_count = 6
        else:
            data.demucs_source_list = list(DEMUCS_4_SOURCE_LIST)
            data.demucs_source_map = dict(DEMUCS_4_SOURCE_MAPPER)
            data.demucs_stem_count = 4

        chosen_stem = normalize_demucs_stem_arg(demucs_stems)
        if chosen_stem == ALL_STEMS:
            data.demucs_stems = ALL_STEMS
            data.primary_stem = PRIMARY_STEM
            data.secondary_stem = secondary_stem(PRIMARY_STEM)
        else:
            if chosen_stem not in data.demucs_source_map:
                supported = ", ".join(data.demucs_source_map.keys())
                raise ValueError(
                    f"Stem '{chosen_stem}' is not supported by Demucs model '{model_name}'. "
                    f"Supported stems: {supported}."
                )
            data.demucs_stems = chosen_stem
            data.primary_stem = chosen_stem
            data.secondary_stem = secondary_stem(chosen_stem)

        data.segment = _parse_demucs_segment_size(segment_size) if segment_size is not None else DEFAULT
        data.overlap = float(overlap) if overlap is not None else 0.25
        data.shifts = 0
        data.batch_size = 1

        # Align reported precision with separate.py runtime policy (ONNX-Demucs executes at FP32)
        if model_path.suffix.lower() == ONNX and data.model_precision != MODEL_PRECISION_FP32:
            print(
                f"[PRECISION] Demucs ONNX model '{model_name}' requires FP32 execution "
                f"(requested '{data.model_precision}'). Normalizing effective precision to {MODEL_PRECISION_FP32}."
            )
            data.model_precision = MODEL_PRECISION_FP32

    return data
