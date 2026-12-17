# SPDX-License-Identifier: MIT
# Copyright (C) 2026 RevLayDust

"""Safe, pure-Python loader for official PyTorch ZIP (.th) Demucs checkpoints.

Reads raw float16/float32 tensor buffers directly from PyTorch ZIP archives
without importing PyTorch, enforcing SHA-256 verification and a strict pickle
class allowlist to prevent arbitrary code execution.
"""

from __future__ import annotations

import codecs
from collections import OrderedDict
from fractions import Fraction
import hashlib
import io
import pickle
from pathlib import Path
import re
from typing import Any, Dict, Optional, Tuple
import zipfile

import numpy as np


class CheckpointSecurityError(ValueError):
    """Raised when a checkpoint pickle contains disallowed globals or unsafe paths."""


class CheckpointIntegrityError(ValueError):
    """Raised when a checkpoint fails SHA-256 or archive structure validation."""


_SAFE_STORAGE_KEY_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
_ALLOWED_CODECS = frozenset({"latin1", "latin-1", "utf-8", "utf8", "ascii"})

_TORCH_STORAGE_DTYPES: Dict[str, np.dtype] = {
    "HalfStorage": np.dtype("<f2"),
    "FloatStorage": np.dtype("<f4"),
    "DoubleStorage": np.dtype("<f8"),
    "LongStorage": np.dtype("<i8"),
    "IntStorage": np.dtype("<i4"),
    "ShortStorage": np.dtype("<i2"),
    "CharStorage": np.dtype("<i1"),
    "ByteStorage": np.dtype("<u1"),
    "BoolStorage": np.dtype("?"),
}

_ALLOWED_NUMPY_SCALAR_KINDS = frozenset({"b", "i", "u", "f"})


class _SafeDummyMeta:
    """Inert placeholder class for non-tensor Demucs metadata in checkpoints."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._args = args
        self._kwargs = kwargs

    def __setstate__(self, state: Any) -> None:
        self._state = state


def _safe_codecs_encode(obj: Any, encoding: str = "utf-8") -> bytes:
    """Restricted codecs.encode helper used by pickle for legacy numpy scalar bytes."""
    if not isinstance(obj, str):
        raise CheckpointSecurityError(
            f"Disallowed codecs.encode input type: {type(obj).__name__}"
        )
    if not isinstance(encoding, str) or encoding.lower() not in _ALLOWED_CODECS:
        raise CheckpointSecurityError(f"Disallowed codecs.encode encoding: {encoding!r}")
    return codecs.encode(obj, encoding)


def _safe_numpy_dtype(
    obj: Any,
    align: bool = False,
    copy: bool = False,
) -> np.dtype:
    """Construct a numeric numpy.dtype safely while rejecting object/callable dtypes."""
    dt = np.dtype(obj, align=align, copy=copy)
    if dt.hasobject or dt.kind not in _ALLOWED_NUMPY_SCALAR_KINDS:
        raise CheckpointSecurityError(f"Disallowed numpy dtype in checkpoint: {dt!r}")
    return dt


def _safe_numpy_scalar(dtype: Any, raw_bytes: Any) -> Any:
    """Reconstruct a primitive numeric numpy scalar from raw bytes."""
    if not isinstance(dtype, np.dtype) or dtype.hasobject:
        raise CheckpointSecurityError(f"Disallowed numpy scalar dtype: {dtype!r}")
    if dtype.kind not in _ALLOWED_NUMPY_SCALAR_KINDS:
        raise CheckpointSecurityError(f"Disallowed numpy scalar dtype kind: {dtype!r}")
    if not isinstance(raw_bytes, (bytes, bytearray)):
        raise CheckpointSecurityError(
            f"Invalid numpy scalar payload type: {type(raw_bytes).__name__}"
        )
    if len(raw_bytes) != dtype.itemsize:
        raise CheckpointIntegrityError(
            f"Corrupt numpy scalar payload: expected {dtype.itemsize} bytes, got {len(raw_bytes)}"
        )
    return np.frombuffer(raw_bytes, dtype=dtype, count=1)[0]


def compute_file_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute the lowercase hex SHA-256 digest of a file using streaming reads."""
    file_path = Path(path)
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest().lower()


def verify_checkpoint_sha256(path: str | Path, expected_sha256: str) -> str:
    """Verify file SHA-256 against an expected digest, raising CheckpointIntegrityError on mismatch."""
    expected = str(expected_sha256).strip().lower()
    actual = compute_file_sha256(path)
    if actual != expected:
        raise CheckpointIntegrityError(
            f"SHA-256 mismatch for '{Path(path).name}': expected {expected}, got {actual}."
        )
    return actual


class _RestrictedTorchUnpickler(pickle.Unpickler):
    """Strict allowlist Unpickler for PyTorch ZIP checkpoints without importing torch."""

    def __init__(self, file_obj: io.BytesIO, zf: zipfile.ZipFile, archive_prefix: str) -> None:
        super().__init__(file_obj)
        self._zf = zf
        self._archive_prefix = archive_prefix
        self._storage_cache: Dict[Tuple[str, str], np.ndarray] = {}

    def find_class(self, module: str, name: str) -> Any:
        key = (module, name)
        if key == ("collections", "OrderedDict"):
            return OrderedDict
        if key == ("fractions", "Fraction"):
            return Fraction
        if key == ("_codecs", "encode"):
            return _safe_codecs_encode
        if key == ("numpy", "dtype"):
            return _safe_numpy_dtype
        if key in (
            ("numpy.core.multiarray", "scalar"),
            ("numpy._core.multiarray", "scalar"),
        ):
            return _safe_numpy_scalar
        if key == ("torch._utils", "_rebuild_tensor_v2"):
            return self._rebuild_tensor_v2
        if module == "torch" and name in _TORCH_STORAGE_DTYPES:
            return name
        if key in (
            ("demucs.htdemucs", "HTDemucs"),
            ("demucs.hdemucs", "HDemucs"),
        ):
            return _SafeDummyMeta

        raise CheckpointSecurityError(
            f"Disallowed pickle global in Demucs checkpoint: '{module}.{name}'"
        )

    def persistent_load(self, pid: Any) -> Tuple[str, str, int]:
        if not isinstance(pid, tuple) or len(pid) < 5 or pid[0] != "storage":
            raise CheckpointSecurityError(
                f"Unsupported persistent_load record in checkpoint: {pid!r}"
            )
        storage_type = pid[1]
        storage_key = pid[2]
        num_elements = pid[4]

        if not isinstance(storage_type, str) or storage_type not in _TORCH_STORAGE_DTYPES:
            raise CheckpointSecurityError(f"Disallowed torch storage type: {storage_type!r}")
        if not isinstance(storage_key, str) or not _SAFE_STORAGE_KEY_RE.match(storage_key):
            raise CheckpointSecurityError(f"Unsafe storage key in checkpoint: {storage_key!r}")
        if not isinstance(num_elements, int) or num_elements < 0:
            raise CheckpointIntegrityError(
                f"Invalid storage element count in checkpoint: {num_elements!r}"
            )

        return (storage_type, storage_key, num_elements)

    def _load_storage(self, storage_type: str, storage_key: str, num_elements: int) -> np.ndarray:
        cache_key = (storage_type, storage_key)
        cached = self._storage_cache.get(cache_key)
        if cached is not None:
            return cached

        dtype = _TORCH_STORAGE_DTYPES[storage_type]
        member_name = (
            f"{self._archive_prefix}/data/{storage_key}"
            if self._archive_prefix
            else f"data/{storage_key}"
        )
        try:
            raw = self._zf.read(member_name)
        except KeyError as exc:
            raise CheckpointIntegrityError(
                f"Missing tensor storage '{member_name}' inside checkpoint archive."
            ) from exc

        expected_bytes = num_elements * dtype.itemsize
        if len(raw) < expected_bytes:
            raise CheckpointIntegrityError(
                f"Truncated storage '{member_name}': expected at least {expected_bytes} bytes, "
                f"got {len(raw)}."
            )
        arr = np.frombuffer(raw, dtype=dtype, count=num_elements)
        self._storage_cache[cache_key] = arr
        return arr

    def _rebuild_tensor_v2(
        self,
        storage: Tuple[str, str, int],
        storage_offset: int,
        size: Tuple[int, ...],
        stride: Tuple[int, ...],
        requires_grad: bool,
        backward_hooks: Any,
        metadata: Any = None,
    ) -> np.ndarray:
        del requires_grad, backward_hooks, metadata
        storage_type, storage_key, num_elements = storage

        if not isinstance(storage_offset, int) or storage_offset < 0:
            raise CheckpointIntegrityError(f"Invalid tensor storage_offset: {storage_offset!r}")
        if not isinstance(size, (tuple, list)) or not isinstance(stride, (tuple, list)):
            raise CheckpointIntegrityError("Invalid tensor size/stride types in checkpoint.")
        if len(size) != len(stride):
            raise CheckpointIntegrityError(
                f"Mismatched tensor size/stride lengths: {size!r} vs {stride!r}"
            )

        shape = tuple(int(d) for d in size)
        strides = tuple(int(s) for s in stride)
        if any(d < 0 for d in shape) or any(s < 0 for s in strides):
            raise CheckpointIntegrityError(
                f"Negative tensor dimension or stride not allowed: shape={shape}, stride={strides}"
            )

        flat = self._load_storage(storage_type, storage_key, num_elements)

        if len(shape) == 0:
            if storage_offset >= flat.size:
                raise CheckpointIntegrityError(
                    f"Scalar tensor offset {storage_offset} out of bounds for size {flat.size}"
                )
            return flat[storage_offset : storage_offset + 1].reshape(()).copy()

        if any(d == 0 for d in shape):
            return np.empty(shape, dtype=flat.dtype)

        max_index = storage_offset + sum((d - 1) * s for d, s in zip(shape, strides))
        if max_index >= flat.size:
            raise CheckpointIntegrityError(
                f"Tensor view exceeds storage bounds: max_index={max_index}, storage_size={flat.size}"
            )

        itemsize = flat.dtype.itemsize
        byte_strides = tuple(s * itemsize for s in strides)
        view = np.lib.stride_tricks.as_strided(
            flat[storage_offset:],
            shape=shape,
            strides=byte_strides,
            writeable=False,
        )
        return np.ascontiguousarray(view)


def _find_data_pkl_member(zf: zipfile.ZipFile) -> Tuple[str, str]:
    """Locate the primary data.pkl entry inside a PyTorch ZIP archive."""
    candidates = [
        name for name in zf.namelist()
        if name == "data.pkl" or name.endswith("/data.pkl")
    ]
    if not candidates:
        raise CheckpointIntegrityError(
            "Checkpoint archive does not contain a PyTorch 'data.pkl' entry."
        )
    # Prefer the shallowest data.pkl path (typically 'archive/data.pkl')
    member = min(candidates, key=lambda item: (item.count("/"), len(item)))
    prefix = member[: -len("/data.pkl")] if member.endswith("/data.pkl") else ""
    return member, prefix


def load_th_state_dict(
    th_path: str | Path,
    *,
    expected_sha256: Optional[str] = None,
    allow_unverified_hash: bool = False,
) -> Dict[str, np.ndarray]:
    """Load tensor arrays from a PyTorch ZIP (.th) checkpoint without importing PyTorch.

    Args:
        th_path: Path to the local .th checkpoint file.
        expected_sha256: Expected SHA-256 hex digest for official checkpoints.
        allow_unverified_hash: Explicit opt-in to bypass SHA-256 enforcement while
            retaining strict pickle allowlist sandboxing.

    Returns:
        Dictionary mapping parameter names to contiguous numpy arrays.
    """
    checkpoint_path = Path(th_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Demucs checkpoint file not found: {checkpoint_path}")

    if expected_sha256 is not None and not allow_unverified_hash:
        verify_checkpoint_sha256(checkpoint_path, expected_sha256)

    if not zipfile.is_zipfile(checkpoint_path):
        raise CheckpointIntegrityError(
            f"Checkpoint '{checkpoint_path.name}' is not a valid PyTorch ZIP archive."
        )

    with zipfile.ZipFile(checkpoint_path, "r") as zf:
        pkl_member, archive_prefix = _find_data_pkl_member(zf)
        pkl_bytes = zf.read(pkl_member)
        unpickler = _RestrictedTorchUnpickler(io.BytesIO(pkl_bytes), zf, archive_prefix)
        loaded = unpickler.load()

    if isinstance(loaded, dict) and "state" in loaded and isinstance(loaded["state"], dict):
        raw_state = loaded["state"]
    elif isinstance(loaded, dict):
        raw_state = loaded
    else:
        raise CheckpointIntegrityError(
            f"Unexpected checkpoint top-level object type: {type(loaded).__name__}"
        )

    state_dict: Dict[str, np.ndarray] = {}
    for key, value in raw_state.items():
        if isinstance(key, str) and isinstance(value, np.ndarray):
            state_dict[key] = value

    if not state_dict:
        raise CheckpointIntegrityError(
            f"No tensor weights found inside checkpoint '{checkpoint_path.name}'."
        )

    return state_dict
