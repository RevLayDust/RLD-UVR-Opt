# SPDX-License-Identifier: MIT
# Copyright (C) 2026 RevLayDust

"""Developer tool to extract weight-less MIT ONNX blueprints from local Demucs exports.

Reads local full ONNX exports alongside official Meta .th checkpoints, derives a
verified deterministic weight_map.json, strips 100% of neural weights and large
DSP constant tables from the ONNX graph, audits that zero pretrained weight bytes
remain, and writes reproducible gzipped skeletons to models/Demucs_Models/onnx_blueprints/.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

import numpy as np
import onnx
from onnx import numpy_helper

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.demucs_assembler.dsp_generator import (
    generate_istft_matmul_basis,
    generate_istft_ola_envelope,
    generate_sinusoidal_pos_inv_freq,
    generate_stft_bases,
)
from engine.demucs_assembler.registry import (
    BLUEPRINTS_DIR,
    DEFAULT_DEMUCS_REPO_DIR,
    get_spec,
    list_supported_models,
)
from engine.demucs_assembler.safe_th_loader import load_th_state_dict


def _dtype_name(arr: np.ndarray) -> str:
    return np.dtype(arr.dtype).name


def _clear_tensor_payload(tensor: onnx.TensorProto) -> None:
    """Erase all tensor data fields while keeping name, dims, and data_type metadata."""
    tensor.ClearField("raw_data")
    tensor.ClearField("float_data")
    tensor.ClearField("int32_data")
    tensor.ClearField("int64_data")
    tensor.ClearField("double_data")
    tensor.ClearField("uint64_data")
    tensor.ClearField("string_data")
    tensor.ClearField("external_data")
    tensor.data_location = onnx.TensorProto.DEFAULT


def _tensor_payload_bytes(tensor: onnx.TensorProto) -> int:
    return (
        len(tensor.raw_data)
        + len(tensor.float_data) * 4
        + len(tensor.int32_data) * 4
        + len(tensor.int64_data) * 8
        + len(tensor.double_data) * 8
        + len(tensor.uint64_data) * 8
    )


def _match_initializer_to_state_dict(
    init_name: str,
    init_arr: np.ndarray,
    sd_fp32: Dict[str, np.ndarray],
    atol: float = 1e-6,
) -> Dict[str, Any]:
    """Find the exact deterministic mapping from a .th state_dict tensor to an ONNX initializer."""
    target_shape = [int(d) for d in init_arr.shape]
    target_dtype = _dtype_name(init_arr)

    # 1. Exact key + exact shape direct match
    if init_name in sd_fp32:
        src = sd_fp32[init_name]
        if list(src.shape) == target_shape and np.allclose(src, init_arr, atol=atol, rtol=0.0):
            return {
                "source": init_name,
                "op": "direct",
                "shape": target_shape,
                "dtype": target_dtype,
            }

    # 2. Same-element-count reshape or 2D transpose
    matches: List[Dict[str, Any]] = []
    for sk, src in sd_fp32.items():
        if src.size != init_arr.size:
            continue
        if np.allclose(src.reshape(init_arr.shape), init_arr, atol=atol, rtol=0.0):
            op = "direct" if list(src.shape) == target_shape else "reshape"
            matches.append(
                {
                    "source": sk,
                    "op": op,
                    "shape": target_shape,
                    "dtype": target_dtype,
                }
            )
            continue
        if (
            src.ndim == 2
            and init_arr.ndim == 2
            and src.T.shape == init_arr.shape
            and np.allclose(src.T, init_arr, atol=atol, rtol=0.0)
        ):
            matches.append(
                {
                    "source": sk,
                    "op": "transpose",
                    "perm": [1, 0],
                    "shape": target_shape,
                    "dtype": target_dtype,
                }
            )

    if matches:
        # Prefer direct over reshape/transpose if multiple candidates exist
        matches.sort(key=lambda item: (0 if item["op"] == "direct" else 1, item["source"]))
        return matches[0]

    # 3. Contiguous equal-chunk slice along axis 0 (e.g. MultiheadAttention in_proj_weight/in_proj_bias)
    slice_matches: List[Dict[str, Any]] = []
    for sk, src in sd_fp32.items():
        if src.ndim != init_arr.ndim or src.ndim not in (1, 2):
            continue

        # 1D slice: e.g. [3*D] -> [D]
        if src.ndim == 1 and src.shape[0] > init_arr.shape[0] and src.shape[0] % init_arr.shape[0] == 0:
            chunk = init_arr.shape[0]
            for start in range(0, src.shape[0], chunk):
                end = start + chunk
                if np.allclose(src[start:end], init_arr, atol=atol, rtol=0.0):
                    slice_matches.append(
                        {
                            "source": sk,
                            "op": "slice",
                            "axis": 0,
                            "start": start,
                            "end": end,
                            "transpose": False,
                            "shape": target_shape,
                            "dtype": target_dtype,
                        }
                    )

        # 2D slice (with or without transpose): e.g. [3*D, D] -> [D, D] or [D, D].T
        if src.ndim == 2:
            rows = init_arr.shape[0]
            if src.shape[1] == init_arr.shape[1] and src.shape[0] > rows and src.shape[0] % rows == 0:
                for start in range(0, src.shape[0], rows):
                    end = start + rows
                    if np.allclose(src[start:end, :], init_arr, atol=atol, rtol=0.0):
                        slice_matches.append(
                            {
                                "source": sk,
                                "op": "slice",
                                "axis": 0,
                                "start": start,
                                "end": end,
                                "transpose": False,
                                "shape": target_shape,
                                "dtype": target_dtype,
                            }
                        )
            cols = init_arr.shape[1]
            if src.shape[1] == init_arr.shape[0] and src.shape[0] > cols and src.shape[0] % cols == 0:
                for start in range(0, src.shape[0], cols):
                    end = start + cols
                    if np.allclose(src[start:end, :].T, init_arr, atol=atol, rtol=0.0):
                        slice_matches.append(
                            {
                                "source": sk,
                                "op": "slice",
                                "axis": 0,
                                "start": start,
                                "end": end,
                                "transpose": True,
                                "perm": [1, 0],
                                "shape": target_shape,
                                "dtype": target_dtype,
                            }
                        )

    if slice_matches:
        slice_matches.sort(key=lambda item: (item["source"], item["start"]))
        return slice_matches[0]

    raise RuntimeError(
        f"Failed to match ONNX initializer '{init_name}' (shape={target_shape}, dtype={target_dtype}) "
        "to any tensor in the official .th checkpoint."
    )


def _match_dsp_constant(arr: np.ndarray, atol: float = 1e-6) -> Dict[str, Any]:
    """Identify a large baked DSP Constant tensor and return its deterministic generator spec."""
    stft_cos, stft_neg_sin = generate_stft_bases(n_fft=4096)
    istft_basis = generate_istft_matmul_basis(n_fft=4096)
    istft_env = generate_istft_ola_envelope(
        n_fft=4096,
        hop_length=1024,
        num_frames=340,
        center_trim=2048,
    )

    candidates: List[Tuple[np.ndarray, Dict[str, Any]]] = [
        (
            stft_cos,
            {"kind": "stft_cos", "n_fft": 4096, "shape": list(stft_cos.shape), "dtype": "float32"},
        ),
        (
            stft_neg_sin,
            {
                "kind": "stft_neg_sin",
                "n_fft": 4096,
                "shape": list(stft_neg_sin.shape),
                "dtype": "float32",
            },
        ),
        (
            istft_basis,
            {
                "kind": "istft_matmul_basis",
                "n_fft": 4096,
                "shape": list(istft_basis.shape),
                "dtype": "float32",
            },
        ),
        (
            istft_env,
            {
                "kind": "istft_ola_envelope",
                "n_fft": 4096,
                "hop_length": 1024,
                "num_frames": 340,
                "center_trim": 2048,
                "shape": list(istft_env.shape),
                "dtype": "float32",
            },
        ),
    ]

    if arr.ndim == 1 and arr.dtype == np.float32 and arr.size > 8:
        inv_freq_ref = generate_sinusoidal_pos_inv_freq(length=int(arr.size), max_period=10000.0)
        if np.allclose(inv_freq_ref, arr, atol=atol, rtol=0.0):
            return {
                "kind": "sinusoidal_pos_inv_freq",
                "length": int(arr.size),
                "max_period": 10000.0,
                "shape": [int(arr.size)],
                "dtype": "float32",
            }

    for ref, spec in candidates:
        if ref.shape == arr.shape and np.allclose(ref, arr, atol=atol, rtol=0.0):
            return spec

    raise RuntimeError(
        f"Unrecognized large Constant tensor (shape={list(arr.shape)}, dtype={arr.dtype}). "
        "Refusing to leave unverified tensor data inside MIT blueprint."
    )


def build_blueprint(
    model_id: str,
    repo_dir: Path = DEFAULT_DEMUCS_REPO_DIR,
    out_dir: Path = BLUEPRINTS_DIR,
) -> Tuple[Path, Path]:
    """Extract skeleton.onnx.gz and weight_map.json for one Demucs model and audit zero leaked weights."""
    spec = get_spec(model_id)
    onnx_path = repo_dir / spec.onnx_filename
    th_path = repo_dir / spec.th_filename

    if not onnx_path.is_file():
        raise FileNotFoundError(f"Reference ONNX model not found: {onnx_path}")
    if not th_path.is_file():
        raise FileNotFoundError(f"Official Meta checkpoint not found: {th_path}")

    print(f"[{model_id}] Loading and verifying {th_path.name}...")
    state_dict = load_th_state_dict(th_path, expected_sha256=spec.th_sha256)
    sd_fp32 = {k: v.astype(np.float32) for k, v in state_dict.items()}

    print(f"[{model_id}] Loading reference ONNX graph {onnx_path.name}...")
    model = onnx.load(str(onnx_path))

    initializer_rules: Dict[str, Dict[str, Any]] = {}
    op_counts: Dict[str, int] = {}
    for init in model.graph.initializer:
        arr = numpy_helper.to_array(init)
        rule = _match_initializer_to_state_dict(init.name, arr, sd_fp32)
        initializer_rules[init.name] = rule
        op_counts[rule["op"]] = op_counts.get(rule["op"], 0) + 1
        _clear_tensor_payload(init)

    dsp_constant_rules: Dict[str, Dict[str, Any]] = {}
    for node in model.graph.node:
        if node.op_type != "Constant" or not node.output:
            continue
        out_name = node.output[0]
        for attr in node.attribute:
            if attr.name != "value" or not attr.t.dims:
                continue
            arr = numpy_helper.to_array(attr.t)
            if arr.size > 8:
                dsp_spec = _match_dsp_constant(arr)
                dsp_constant_rules[out_name] = dsp_spec
                _clear_tensor_payload(attr.t)

    # Strict audit: zero bytes left in initializers, and no large/float weight tables left in Constants
    leaked_init_bytes = sum(_tensor_payload_bytes(init) for init in model.graph.initializer)
    if leaked_init_bytes != 0:
        raise RuntimeError(
            f"AUDIT FAILED for {model_id}: {leaked_init_bytes} bytes remain in graph.initializer!"
        )

    suspicious_constants: List[Tuple[str, List[int], int]] = []
    for node in model.graph.node:
        if node.op_type != "Constant":
            continue
        for attr in node.attribute:
            if attr.name == "value":
                nbytes = _tensor_payload_bytes(attr.t)
                dims = list(attr.t.dims)
                n_elem = int(np.prod(dims)) if dims else 1
                if nbytes > 0 and n_elem > 8:
                    suspicious_constants.append((node.name, dims, nbytes))

    if suspicious_constants:
        raise RuntimeError(
            f"AUDIT FAILED for {model_id}: large non-empty Constant nodes remain: {suspicious_constants}"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    skeleton_path = spec.skeleton_path(out_dir)
    weight_map_path = spec.weight_map_path(out_dir)

    raw_skeleton = model.SerializeToString()
    with gzip.GzipFile(filename="", mode="wb", fileobj=skeleton_path.open("wb"), compresslevel=9, mtime=0) as gz:
        gz.write(raw_skeleton)

    weight_map_payload = {
        "schema_version": 1,
        "model_id": spec.model_id,
        "source_th_filename": spec.th_filename,
        "source_th_sha256": spec.th_sha256,
        "onnx_filename": spec.onnx_filename,
        "initializer_count": len(initializer_rules),
        "dsp_constant_count": len(dsp_constant_rules),
        "initializers": initializer_rules,
        "dsp_constants": dsp_constant_rules,
    }
    json_text = json.dumps(weight_map_payload, indent=2) + "\n"
    weight_map_path.write_bytes(json_text.replace("\n", "\r\n").encode("utf-8"))

    print(
        f"[{model_id}] Blueprint built & audited cleanly: "
        f"inits={len(initializer_rules)} ({op_counts}), "
        f"dsp_constants={len(dsp_constant_rules)}, "
        f"skeleton_raw={len(raw_skeleton)/1024:.1f} KiB, "
        f"skeleton_gz={skeleton_path.stat().st_size/1024:.1f} KiB, "
        f"weight_map={weight_map_path.stat().st_size/1024:.1f} KiB"
    )
    return skeleton_path, weight_map_path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build audited weight-less MIT ONNX blueprints for Demucs v4 models."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(list_supported_models()),
        help="Model IDs to extract (default: all supported models)",
    )
    parser.add_argument(
        "--repo-dir",
        type=Path,
        default=DEFAULT_DEMUCS_REPO_DIR,
        help="Directory containing local reference .onnx and official .th files",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=BLUEPRINTS_DIR,
        help="Output directory for MIT skeleton.onnx.gz and weight_map.json blueprints",
    )
    args = parser.parse_args()

    for model_id in args.models:
        build_blueprint(model_id, repo_dir=args.repo_dir, out_dir=args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
