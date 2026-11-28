"""Session creation and lifecycle management for TensorRT-RTX with graceful fallback."""

from __future__ import annotations

import hashlib
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from .environment import (
    PROVIDER_CPU,
    PROVIDER_CUDA,
    PROVIDER_TRT_PLUGIN,
    PROVIDER_TRT_RTX,
    register_trt_rtx_libraries,
)

DEFAULT_CUDA_OPTIONS = {
    "arena_extend_strategy": "kSameAsRequested",
    "cudnn_conv_algo_search": "HEURISTIC",
    "do_copy_in_default_stream": "True",
}


def get_default_cache_dir() -> Path:
    """Return default directory for cached TensorRT engine plans."""
    project_root = Path(__file__).resolve().parents[2]
    cache_dir = project_root / "models" / "MDX_Net_Models" / "trt_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def build_trt_rtx_options(
    device_id: int = 0,
    cache_dir: Optional[Union[str, Path]] = None,
    enable_cuda_graph: bool = False,
) -> Dict[str, str]:
    """Construct configuration options dictionary for TensorRT-RTX Execution Provider."""
    target_cache = Path(cache_dir) if cache_dir else get_default_cache_dir()
    target_cache.mkdir(parents=True, exist_ok=True)

    opts = {
        "device_id": str(int(device_id)),
        "nv_runtime_cache_path": str(target_cache),
    }
    if enable_cuda_graph:
        opts["enable_cuda_graph"] = "1"
    return opts


# Backward-compatibility alias
build_trt_options = build_trt_rtx_options


def _build_cuda_session_options(ort_module: Any) -> Any:
    """Build SessionOptions preventing Run-2 BFC Arena double-allocation on CUDA EP."""
    so = ort_module.SessionOptions()
    so.enable_mem_pattern = False
    return so


def resolve_ep_context_cache_path(
    model_input: Union[str, Path, bytes],
    *,
    device_id: int = 0,
    cache_dir: Optional[Union[str, Path]] = None,
    model_name: Optional[str] = None,
    enable_cuda_graph: bool = False,
    plugin_version: str = "",
    ort_version: str = "",
) -> Optional[Path]:
    """Compute a deterministic TensorRT-RTX EP Context cache file path for a model.

    Returns None when model_input is a non-existent path string (e.g. unit-test stubs)
    so EP Context caching is only engaged for real on-disk models or in-memory byte buffers.
    """
    hasher = hashlib.sha256()

    if isinstance(model_input, (bytes, bytearray)):
        if len(model_input) == 0:
            return None
        stem_source = model_name or "in_memory_model"
        hasher.update(b"bytes:")
        hasher.update(hashlib.sha256(model_input).digest())
        hasher.update(str(len(model_input)).encode("utf-8"))
    else:
        model_path = Path(model_input)
        try:
            if not model_path.is_file():
                return None
            stat = model_path.stat()
            abs_norm = os.path.normcase(os.path.normpath(os.path.abspath(str(model_path))))
        except OSError:
            return None
        stem_source = model_name or model_path.name
        hasher.update(b"file:")
        hasher.update(abs_norm.encode("utf-8"))
        hasher.update(f"|{stat.st_size}|{stat.st_mtime_ns}".encode("utf-8"))

    # Bind cache identity to hardware device, runtime versions, and graph options
    gpu_sig = f"dev={int(device_id)}"
    try:
        import torch
        if torch.cuda.is_available() and 0 <= int(device_id) < torch.cuda.device_count():
            cc = torch.cuda.get_device_capability(int(device_id))
            gpu_name = torch.cuda.get_device_name(int(device_id))
            gpu_sig = f"dev={int(device_id)}|{gpu_name}|cc={cc[0]}.{cc[1]}"
    except Exception:
        pass

    hasher.update(
        f"|{gpu_sig}|ort={ort_version}|trt={plugin_version}|cg={int(bool(enable_cuda_graph))}".encode("utf-8")
    )

    raw_stem = Path(stem_source).stem
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_stem).strip("._-") or "model"
    target_cache = Path(cache_dir) if cache_dir else get_default_cache_dir()
    ctx_dir = target_cache / "ep_context"
    return ctx_dir / f"{safe_stem}_{hasher.hexdigest()[:16]}.ctx.onnx"


def create_trt_rtx_session(
    model_input: Union[str, Path, bytes],
    device_id: int = 0,
    cuda_options: Optional[Dict[str, Any]] = None,
    cache_dir: Optional[Union[str, Path]] = None,
    model_name: Optional[str] = None,
    enable_cuda_graph: bool = False,
    enable_ep_context_cache: bool = True,
) -> Any:
    """Create an ONNX Runtime InferenceSession preferring TensorRT-RTX with automatic fallback.

    Fallback chain:
        1. TensorRT-RTX EP (via EP plugin with persistent EP Context engine cache)
        2. Built-in NvTensorRTRTXExecutionProvider
        3. CUDAExecutionProvider (with enable_mem_pattern=False to avoid VRAM double-allocation)
        4. CPUExecutionProvider
    """
    import onnxruntime as ort

    register_trt_rtx_libraries()
    cuda_opts = cuda_options or DEFAULT_CUDA_OPTIONS
    trt_opts = build_trt_rtx_options(
        device_id=device_id,
        cache_dir=cache_dir,
        enable_cuda_graph=enable_cuda_graph,
    )

    if model_name:
        display_name = model_name
    elif isinstance(model_input, (str, Path)):
        display_name = os.path.basename(str(model_input))
    else:
        display_name = f"in-memory-model ({len(model_input) / (1024 ** 2):.2f} MiB)"

    # Strategy 1: Standalone EP ABI plugin (onnxruntime-ep-nv-tensorrt-rtx)
    try:
        if hasattr(ort, "get_ep_devices"):
            import onnxruntime_ep_nv_tensorrt_rtx as trt_ep
            plugin_ep_name = trt_ep.get_ep_name()
            ep_devices = [
                d for d in ort.get_ep_devices()
                if getattr(d, "ep_name", "") == plugin_ep_name
            ]
            if ep_devices:
                target_idx = int(device_id) if 0 <= int(device_id) < len(ep_devices) else 0
                target_dev = ep_devices[target_idx]
                plugin_meta = getattr(target_dev, "ep_metadata", {}) or {}
                plugin_ver = str(plugin_meta.get("version", "")) if isinstance(plugin_meta, dict) else ""
                # Avoid duplicate ep.nv_tensorrt_rtx.device_id overwrite warning on selected device
                plugin_opts = {k: v for k, v in trt_opts.items() if k != "device_id"}

                ctx_path = (
                    resolve_ep_context_cache_path(
                        model_input,
                        device_id=device_id,
                        cache_dir=cache_dir,
                        model_name=model_name,
                        enable_cuda_graph=enable_cuda_graph,
                        plugin_version=plugin_ver,
                        ort_version=str(getattr(ort, "__version__", "")),
                    )
                    if enable_ep_context_cache
                    else None
                )

                # 1a. Fast path: load precompiled EP Context engine cache when available
                if ctx_path is not None and ctx_path.is_file() and ctx_path.stat().st_size > 0:
                    try:
                        print(f"[BACKEND] Loading cached TensorRT-RTX EP Context for {display_name} ({ctx_path.name})...")
                        so_cached = ort.SessionOptions()
                        so_cached.add_provider_for_devices([target_dev], plugin_opts)
                        session = ort.InferenceSession(str(ctx_path), sess_options=so_cached)
                        active = session.get_providers()[0] if hasattr(session, "get_providers") else PROVIDER_TRT_RTX
                        print(f"[BACKEND] Active execution provider: {active}")
                        return session
                    except Exception as cache_exc:
                        print(
                            f"[BACKEND] Cached TensorRT-RTX EP Context '{ctx_path.name}' failed to load "
                            f"({type(cache_exc).__name__}: {cache_exc}); rebuilding engine..."
                        )
                        try:
                            ctx_path.unlink(missing_ok=True)
                        except OSError:
                            pass

                # 1b. Cold build path: compile TensorRT-RTX engine and persist EP Context cache
                print(f"[BACKEND] Initializing TensorRT-RTX plugin session for {display_name}...")
                if ctx_path is not None:
                    try:
                        ctx_path.parent.mkdir(parents=True, exist_ok=True)
                        ctx_path.unlink(missing_ok=True)
                        so = ort.SessionOptions()
                        so.add_session_config_entry("ep.context_enable", "1")
                        so.add_session_config_entry("ep.context_embed_mode", "1")
                        so.add_session_config_entry("ep.context_file_path", str(ctx_path))
                        so.add_provider_for_devices([target_dev], plugin_opts)
                        session = ort.InferenceSession(model_input, sess_options=so)
                        if ctx_path.is_file():
                            ctx_mib = ctx_path.stat().st_size / (1024 ** 2)
                            print(f"[BACKEND] Saved TensorRT-RTX EP Context cache: {ctx_path.name} ({ctx_mib:.1f} MiB)")
                        active = session.get_providers()[0] if hasattr(session, "get_providers") else PROVIDER_TRT_RTX
                        print(f"[BACKEND] Active execution provider: {active}")
                        return session
                    except Exception as dump_exc:
                        print(
                            f"[BACKEND] TensorRT-RTX EP Context cache build failed ({type(dump_exc).__name__}: {dump_exc}); "
                            "retrying TensorRT-RTX without EP Context dump..."
                        )
                        try:
                            ctx_path.unlink(missing_ok=True)
                        except OSError:
                            pass

                so_plain = ort.SessionOptions()
                so_plain.add_provider_for_devices([target_dev], plugin_opts)
                session = ort.InferenceSession(model_input, sess_options=so_plain)
                active = session.get_providers()[0] if hasattr(session, "get_providers") else PROVIDER_TRT_RTX
                print(f"[BACKEND] Active execution provider: {active}")
                return session
    except Exception as exc:
        print(f"[BACKEND] TensorRT-RTX plugin session creation failed ({type(exc).__name__}: {exc})")
        print("[BACKEND] Falling back to CUDAExecutionProvider...")

    # Strategy 2: Built-in NvTensorRTRTXExecutionProvider (if present)
    avail_provs = ort.get_available_providers()
    if PROVIDER_TRT_RTX in avail_provs:
        try:
            print(f"[BACKEND] Initializing built-in {PROVIDER_TRT_RTX} session for {display_name}...")
            providers: List[Union[str, Tuple[str, Dict[str, Any]]]] = [
                (PROVIDER_TRT_RTX, trt_opts),
                (PROVIDER_CUDA, cuda_opts),
                PROVIDER_CPU,
            ]
            session = ort.InferenceSession(model_input, providers=providers)
            active = session.get_providers()[0] if hasattr(session, "get_providers") else PROVIDER_TRT_RTX
            print(f"[BACKEND] Active execution provider: {active}")
            return session
        except Exception as exc:
            print(f"[BACKEND] {PROVIDER_TRT_RTX} session creation failed ({type(exc).__name__}: {exc})")
            print("[BACKEND] Falling back to CUDAExecutionProvider...")

    # Strategy 3: CUDAExecutionProvider fallback
    if PROVIDER_CUDA in avail_provs:
        try:
            print(f"[BACKEND] Creating CUDAExecutionProvider session for {display_name}...")
            cuda_so = _build_cuda_session_options(ort)
            session = ort.InferenceSession(
                model_input,
                sess_options=cuda_so,
                providers=[(PROVIDER_CUDA, cuda_opts), PROVIDER_CPU],
            )
            active = session.get_providers()[0] if hasattr(session, "get_providers") else PROVIDER_CUDA
            print(f"[BACKEND] Active execution provider: {active}")
            return session
        except Exception as exc:
            print(f"[BACKEND] CUDAExecutionProvider failed ({type(exc).__name__}: {exc})")
            print("[BACKEND] Falling back to CPUExecutionProvider...")

    # Strategy 4: CPUExecutionProvider fallback
    print(f"[BACKEND] Creating CPUExecutionProvider session for {display_name}...")
    session = ort.InferenceSession(model_input, providers=[PROVIDER_CPU])
    print(f"[BACKEND] Active execution provider: {PROVIDER_CPU}")
    return session
