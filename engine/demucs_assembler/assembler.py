# SPDX-License-Identifier: MIT
# Copyright (C) 2026 RevLayDust

"""Local Demucs ONNX model assembler from weight-less MIT blueprints and official .th weights."""

from __future__ import annotations

import gzip
import json
import os
from pathlib import Path
import threading
from typing import Any, Callable, Dict, Optional, Sequence
import urllib.request

import numpy as np
import onnx
from onnx import numpy_helper

from .dsp_generator import generate_dsp_tensor
from .registry import (
    BLUEPRINTS_DIR,
    DEFAULT_DEMUCS_REPO_DIR,
    DemucsBlueprintSpec,
    find_spec_by_identifier,
    get_spec,
)
from .safe_th_loader import load_th_state_dict


class AssemblyError(RuntimeError):
    """Raised when local ONNX assembly fails validation or I/O."""


_ASSEMBLY_LOCKS_GUARD = threading.Lock()
_ASSEMBLY_LOCKS: Dict[str, threading.Lock] = {}


def _get_model_lock(model_id: str) -> threading.Lock:
    with _ASSEMBLY_LOCKS_GUARD:
        lock = _ASSEMBLY_LOCKS.get(model_id)
        if lock is None:
            lock = threading.Lock()
            _ASSEMBLY_LOCKS[model_id] = lock
        return lock


def _notify(
    callback: Optional[Callable[[str, float], None]],
    message: str,
    progress: float,
) -> None:
    if callback is not None:
        try:
            callback(message, progress)
        except Exception:
            pass


def _numpy_dtype_from_name(name: str) -> np.dtype:
    mapping = {
        "float32": np.dtype(np.float32),
        "float16": np.dtype(np.float16),
        "int64": np.dtype(np.int64),
        "int32": np.dtype(np.int32),
        "bool": np.dtype(np.bool_),
    }
    key = str(name).strip().lower()
    if key not in mapping:
        raise AssemblyError(f"Unsupported target tensor dtype in weight_map: {name!r}")
    return mapping[key]


def _apply_weight_rule(state_dict: Dict[str, np.ndarray], rule: Dict[str, Any]) -> np.ndarray:
    """Apply a deterministic weight mapping transform from a .th state_dict entry."""
    source_key = rule["source"]
    if source_key not in state_dict:
        raise AssemblyError(
            f"Required checkpoint weight '{source_key}' is missing from .th state_dict."
        )

    arr = state_dict[source_key]
    op = str(rule.get("op", "direct")).strip().lower()
    target_dtype = _numpy_dtype_from_name(rule.get("dtype", "float32"))
    expected_shape = tuple(int(d) for d in rule["shape"])

    arr = np.asarray(arr, dtype=target_dtype)

    if op == "direct":
        out = arr
    elif op == "reshape":
        out = arr.reshape(expected_shape)
    elif op == "transpose":
        perm = rule.get("perm")
        out = arr.transpose(tuple(perm)) if perm is not None else arr.T
    elif op == "slice":
        axis = int(rule.get("axis", 0))
        start = int(rule["start"])
        end = int(rule["end"])
        slices = [slice(None)] * arr.ndim
        slices[axis] = slice(start, end)
        out = arr[tuple(slices)]
        if rule.get("transpose", False):
            perm = rule.get("perm")
            out = out.transpose(tuple(perm)) if perm is not None else out.T
        if tuple(out.shape) != expected_shape:
            out = out.reshape(expected_shape)
    else:
        raise AssemblyError(f"Unsupported weight transform op '{op}' for source '{source_key}'.")

    out = np.ascontiguousarray(out, dtype=target_dtype)
    if tuple(out.shape) != expected_shape:
        raise AssemblyError(
            f"Shape mismatch after '{op}' on '{source_key}': expected {expected_shape}, got {out.shape}."
        )
    if np.issubdtype(out.dtype, np.floating) and not np.all(np.isfinite(out)):
        raise AssemblyError(
            f"Non-finite values (NaN/Inf) detected while assembling weight from '{source_key}'."
        )
    return out


def _load_skeleton_model(skeleton_path: Path) -> onnx.ModelProto:
    if not skeleton_path.is_file():
        raise FileNotFoundError(
            f"Demucs ONNX blueprint skeleton not found: {skeleton_path}"
        )
    if skeleton_path.suffix.lower() == ".gz":
        with gzip.open(skeleton_path, "rb") as gz_handle:
            raw_bytes = gz_handle.read()
        return onnx.load_from_string(raw_bytes)
    return onnx.load(str(skeleton_path), load_external_data=False)


def _load_weight_map(weight_map_path: Path) -> Dict[str, Any]:
    if not weight_map_path.is_file():
        raise FileNotFoundError(
            f"Demucs ONNX blueprint weight_map not found: {weight_map_path}"
        )
    with weight_map_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _tensor_has_payload(tensor: onnx.TensorProto) -> bool:
    return bool(
        tensor.raw_data
        or tensor.float_data
        or tensor.int32_data
        or tensor.int64_data
        or tensor.double_data
        or tensor.uint64_data
        or tensor.string_data
    )


def assemble_demucs_onnx(
    model_id: str,
    th_path: str | Path,
    output_path: Optional[str | Path] = None,
    *,
    blueprints_dir: Optional[Path] = None,
    allow_unverified_hash: bool = False,
    delete_th_on_success: bool = False,
    progress_callback: Optional[Callable[[str, float], None]] = None,
) -> Path:
    """Assemble a monolithic FP32 Demucs ONNX file from a blueprint and an official .th checkpoint.

    Args:
        model_id: Canonical model ID ('htdemucs' or 'htdemucs_6s').
        th_path: Path to the local official Meta .th checkpoint file.
        output_path: Destination .onnx file path. Defaults to `<th_path.parent>/<spec.onnx_filename>`.
        blueprints_dir: Optional override directory containing skeleton and weight_map files.
        allow_unverified_hash: Explicit opt-in to skip SHA-256 enforcement (pickle allowlist stays enforced).
        delete_th_on_success: Remove `th_path` only after the assembled `.onnx` is atomically committed.
        progress_callback: Optional callable accepting `(status_message, fraction_0_to_1)`.

    Returns:
        Resolved Path to the assembled `.onnx` file.
    """
    spec = get_spec(model_id)
    checkpoint_path = Path(th_path).resolve()
    target_path = (
        Path(output_path).resolve()
        if output_path is not None
        else (checkpoint_path.parent / spec.onnx_filename).resolve()
    )
    target_path.parent.mkdir(parents=True, exist_ok=True)

    bp_dir = Path(blueprints_dir) if blueprints_dir is not None else BLUEPRINTS_DIR
    skeleton_path = spec.skeleton_path(bp_dir)
    weight_map_path = spec.weight_map_path(bp_dir)

    _notify(progress_callback, f"Verifying and reading {checkpoint_path.name}...", 0.10)
    state_dict = load_th_state_dict(
        checkpoint_path,
        expected_sha256=spec.th_sha256,
        allow_unverified_hash=allow_unverified_hash,
    )

    _notify(progress_callback, f"Loading {spec.model_id} ONNX blueprint...", 0.30)
    model = _load_skeleton_model(skeleton_path)
    weight_map = _load_weight_map(weight_map_path)

    initializer_rules: Dict[str, Dict[str, Any]] = weight_map.get("initializers", {})
    dsp_constant_rules: Dict[str, Dict[str, Any]] = weight_map.get("dsp_constants", {})

    if not initializer_rules:
        raise AssemblyError(f"Blueprint weight_map '{weight_map_path.name}' contains no initializer rules.")

    _notify(progress_callback, f"Injecting {len(initializer_rules)} neural weights...", 0.50)
    skeleton_init_names = [init.name for init in model.graph.initializer]
    if set(skeleton_init_names) != set(initializer_rules.keys()):
        missing = sorted(set(skeleton_init_names) - set(initializer_rules.keys()))
        extra = sorted(set(initializer_rules.keys()) - set(skeleton_init_names))
        raise AssemblyError(
            f"Initializer mismatch between skeleton and weight_map for '{spec.model_id}': "
            f"missing={missing[:5]}, extra={extra[:5]}"
        )

    new_initializers = []
    for init_name in skeleton_init_names:
        arr = _apply_weight_rule(state_dict, initializer_rules[init_name])
        new_initializers.append(numpy_helper.from_array(arr, name=init_name))

    del model.graph.initializer[:]
    model.graph.initializer.extend(new_initializers)

    _notify(progress_callback, "Synthesizing deterministic STFT/ISTFT DSP constants...", 0.72)
    injected_dsp: set[str] = set()
    for node in model.graph.node:
        if node.op_type != "Constant" or not node.output:
            continue
        out_name = node.output[0]
        if out_name not in dsp_constant_rules:
            continue

        rule = dsp_constant_rules[out_name]
        dsp_arr = generate_dsp_tensor(rule)
        expected_shape = tuple(int(d) for d in rule["shape"])
        if tuple(dsp_arr.shape) != expected_shape:
            raise AssemblyError(
                f"DSP tensor '{out_name}' shape mismatch: expected {expected_shape}, got {dsp_arr.shape}."
            )
        if not np.all(np.isfinite(dsp_arr)):
            raise AssemblyError(f"DSP tensor '{out_name}' contains non-finite values.")

        replaced = False
        for attr in node.attribute:
            if attr.name == "value":
                attr.t.CopyFrom(numpy_helper.from_array(dsp_arr))
                replaced = True
                break
        if not replaced:
            raise AssemblyError(
                f"Constant node '{node.name}' ({out_name}) is missing a 'value' tensor attribute."
            )
        injected_dsp.add(out_name)

    missing_dsp = sorted(set(dsp_constant_rules.keys()) - injected_dsp)
    if missing_dsp:
        raise AssemblyError(
            f"Failed to locate DSP Constant nodes in skeleton '{spec.model_id}': {missing_dsp}"
        )

    # Final integrity check: verify every initializer has populated tensor data
    for init in model.graph.initializer:
        if not _tensor_has_payload(init):
            raise AssemblyError(f"Initializer '{init.name}' has empty payload after assembly.")

    _notify(progress_callback, f"Writing {target_path.name} atomically...", 0.88)
    tmp_path = target_path.parent / f".{target_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        onnx.save_model(model, str(tmp_path))
        if not tmp_path.is_file() or tmp_path.stat().st_size == 0:
            raise AssemblyError(f"Temporary ONNX output '{tmp_path}' was not written properly.")
        os.replace(str(tmp_path), str(target_path))
    except Exception:
        try:
            if tmp_path.is_file():
                tmp_path.unlink()
        except OSError:
            pass
        raise

    if delete_th_on_success:
        try:
            if checkpoint_path.is_file():
                checkpoint_path.unlink()
        except OSError:
            pass

    _notify(progress_callback, f"Assembled {target_path.name} successfully.", 1.0)
    return target_path


def _download_file_atomic(
    url: str,
    dest_path: Path,
    progress_callback: Optional[Callable[[str, float], None]] = None,
    *,
    label: str = "",
    timeout_sec: int = 60,
) -> Path:
    """Stream-download a URL into a temporary file and atomically rename to dest_path."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.parent / f".{dest_path.name}.{os.getpid()}.{threading.get_ident()}.part"

    request = urllib.request.Request(
        url,
        headers={"User-Agent": "UltimateVocalRemover-DemucsAssembler/1.0"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_sec) as response:
            total_header = response.headers.get("Content-Length")
            total_bytes = int(total_header) if total_header and total_header.isdigit() else 0
            downloaded = 0
            chunk_size = 1024 * 256
            with part_path.open("wb") as out_file:
                while True:
                    chunk = response.read(chunk_size)
                    if not chunk:
                        break
                    out_file.write(chunk)
                    downloaded += len(chunk)
                    if total_bytes > 0:
                        frac = min(1.0, downloaded / float(total_bytes))
                        _notify(
                            progress_callback,
                            f"Downloading {label or dest_path.name}... {int(frac * 100)}%",
                            frac * 0.70,
                        )
        os.replace(str(part_path), str(dest_path))
    except Exception:
        try:
            if part_path.is_file():
                part_path.unlink()
        except OSError:
            pass
        raise

    return dest_path


def _ensure_yaml_file(target_dir: Path, spec: DemucsBlueprintSpec) -> Path:
    yaml_path = target_dir / spec.yaml_filename
    if not yaml_path.is_file():
        tmp_yaml = target_dir / f".{spec.yaml_filename}.{os.getpid()}.tmp"
        try:
            tmp_yaml.write_text(spec.yaml_content, encoding="utf-8", newline="")
            os.replace(str(tmp_yaml), str(yaml_path))
        except Exception:
            try:
                if tmp_yaml.is_file():
                    tmp_yaml.unlink()
            except OSError:
                pass
            raise
    return yaml_path


def download_and_assemble_demucs(
    model_id: str,
    target_dir: Optional[str | Path] = None,
    *,
    blueprints_dir: Optional[Path] = None,
    allow_unverified_hash: bool = False,
    force: bool = False,
    keep_th: bool = False,
    write_yaml: bool = True,
    progress_callback: Optional[Callable[[str, float], None]] = None,
) -> Path:
    """Download an official Meta Demucs .th checkpoint (if needed) and assemble its local ONNX model.

    If the official .th file already exists in `target_dir`, it is reused and preserved on disk.
    If the .th file is freshly downloaded by this function, it is automatically deleted after
    successful ONNX assembly unless `keep_th=True`.
    """
    spec = get_spec(model_id)
    dest_dir = Path(target_dir).resolve() if target_dir is not None else DEFAULT_DEMUCS_REPO_DIR.resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = dest_dir / spec.onnx_filename

    with _get_model_lock(spec.model_id):
        if onnx_path.is_file() and not force:
            if write_yaml:
                _ensure_yaml_file(dest_dir, spec)
            _notify(progress_callback, f"{spec.onnx_filename} already installed.", 1.0)
            return onnx_path

        existing_th_path = dest_dir / spec.th_filename
        th_existed_before = existing_th_path.is_file()
        downloaded_temp_th: Optional[Path] = None

        if th_existed_before:
            active_th_path = existing_th_path
            _notify(progress_callback, f"Using existing {spec.th_filename}...", 0.15)
        else:
            if keep_th:
                active_th_path = existing_th_path
            else:
                downloaded_temp_th = (
                    dest_dir / f".{spec.th_filename}.{os.getpid()}.{threading.get_ident()}.dl.th"
                )
                active_th_path = downloaded_temp_th

            _notify(progress_callback, f"Downloading {spec.th_filename} from Meta CDN...", 0.02)
            _download_file_atomic(
                spec.th_url,
                active_th_path,
                progress_callback=progress_callback,
                label=spec.th_filename,
            )

        def _assembly_progress(msg: str, frac: float) -> None:
            scaled = 0.70 + 0.30 * max(0.0, min(1.0, frac))
            _notify(progress_callback, msg, scaled)

        try:
            assembled = assemble_demucs_onnx(
                spec.model_id,
                active_th_path,
                output_path=onnx_path,
                blueprints_dir=blueprints_dir,
                allow_unverified_hash=allow_unverified_hash,
                delete_th_on_success=(not th_existed_before and not keep_th),
                progress_callback=_assembly_progress,
            )
        except Exception:
            if downloaded_temp_th is not None and downloaded_temp_th.is_file():
                try:
                    downloaded_temp_th.unlink()
                except OSError:
                    pass
            raise

        if write_yaml:
            _ensure_yaml_file(dest_dir, spec)

        return assembled


def ensure_demucs_onnx_from_local_th(
    identifier: str,
    search_dirs: Sequence[str | Path],
    *,
    blueprints_dir: Optional[Path] = None,
    allow_unverified_hash: bool = False,
    progress_callback: Optional[Callable[[str, float], None]] = None,
) -> Optional[Path]:
    """Lazily assemble a Demucs ONNX model if a matching official .th checkpoint exists locally.

    Always preserves the pre-existing user .th file on disk.
    Returns the assembled `.onnx` path if an existing or newly assembled model is ready,
    or None if the identifier is unsupported or no local .th file is present.
    """
    spec = find_spec_by_identifier(identifier)
    if spec is None:
        return None

    ident_path = Path(str(identifier).strip())
    explicit_th: Optional[Path] = None
    if ident_path.is_file() and ident_path.name.lower() == spec.th_filename.lower():
        explicit_th = ident_path.resolve()
        explicit_onnx = explicit_th.parent / spec.onnx_filename
        if explicit_onnx.is_file():
            return explicit_onnx
        with _get_model_lock(spec.model_id):
            if explicit_onnx.is_file():
                return explicit_onnx
            return assemble_demucs_onnx(
                spec.model_id,
                explicit_th,
                output_path=explicit_onnx,
                blueprints_dir=blueprints_dir,
                allow_unverified_hash=allow_unverified_hash,
                delete_th_on_success=False,
                progress_callback=progress_callback,
            )

    normalized_dirs: list[Path] = []
    seen: set[str] = set()
    for raw_dir in search_dirs:
        if not raw_dir:
            continue
        try:
            resolved = Path(raw_dir).resolve()
        except Exception:
            continue
        key = os.path.normcase(str(resolved))
        if key not in seen:
            seen.add(key)
            normalized_dirs.append(resolved)

    # Fast path: ONNX already exists in any search directory
    for directory in normalized_dirs:
        candidate_onnx = directory / spec.onnx_filename
        if candidate_onnx.is_file():
            return candidate_onnx

    # Check if an official .th checkpoint exists in search directories
    th_candidates: list[Path] = []
    for directory in normalized_dirs:
        candidate_th = directory / spec.th_filename
        if candidate_th.is_file():
            th_candidates.append(candidate_th.resolve())

    if not th_candidates:
        return None

    local_th = th_candidates[0]
    target_onnx = local_th.parent / spec.onnx_filename

    with _get_model_lock(spec.model_id):
        if target_onnx.is_file():
            return target_onnx
        return assemble_demucs_onnx(
            spec.model_id,
            local_th,
            output_path=target_onnx,
            blueprints_dir=blueprints_dir,
            allow_unverified_hash=allow_unverified_hash,
            delete_th_on_success=False,
            progress_callback=progress_callback,
        )
