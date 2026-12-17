# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 RevLayDust

"""Command-Line Interface for UVR CLI-Only inference and performance benchmarking."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
import tempfile
import time
import wave
from pathlib import Path
from typing import Optional, Tuple

from gui_data.constants import (
    ALL_STEMS,
    BASS_STEM,
    DEMUCS_ARCH_TYPE,
    DRUM_STEM,
    FLAC,
    GUITAR_STEM,
    INST_STEM,
    M4A,
    MDX_ARCH_TYPE,
    # Temporarily disabled: BF16 will be genuinely implemented once everything is stable.
    # MODEL_PRECISION_BF16,
    MODEL_PRECISION_DEFAULT,
    MODEL_PRECISION_FP16,
    MODEL_PRECISION_FP32,
    MODEL_PRECISION_OPTIONS,
    MP3,
    OPERATING_SYSTEM,
    OPUS,
    OTHER_STEM,
    PIANO_STEM,
    VOCAL_STEM,
    WAV,
)

# Canonical experimental BF16 label retained strictly for manual developer opt-in
_EXPERIMENTAL_BF16_PRECISION = "Balanced (BF16)"

# Map shorthand precision arguments to UVR canonical precision strings
PRECISION_MAP = {
    "fp32": MODEL_PRECISION_FP32,
    "fp16": MODEL_PRECISION_FP16,
    # Temporarily disabled: BF16 will be genuinely implemented once everything is stable.
    # "bf16": MODEL_PRECISION_BF16,
}

_BACKEND_ALIAS_MAP = {
    "mdx": MDX_ARCH_TYPE,
    "mdx-net": MDX_ARCH_TYPE,
    "mdxnet": MDX_ARCH_TYPE,
    "demucs": DEMUCS_ARCH_TYPE,
}

_DEMUCS_STEM_ALIAS_MAP = {
    "all": ALL_STEMS,
    "all_stems": ALL_STEMS,
    "all-stems": ALL_STEMS,
    "all stems": ALL_STEMS,
    "vocal": VOCAL_STEM,
    "vocals": VOCAL_STEM,
    "drum": DRUM_STEM,
    "drums": DRUM_STEM,
    "bass": BASS_STEM,
    "other": OTHER_STEM,
    "others": OTHER_STEM,
    "guitar": GUITAR_STEM,
    "piano": PIANO_STEM,
    "inst": INST_STEM,
    "instrumental": INST_STEM,
}

_OUTPUT_FORMAT_ALIAS_MAP = {
    "wav": WAV,
    "flac": FLAC,
    "mp3": MP3,
    "m4a": M4A,
    "aac": M4A,
    "opus": OPUS,
}

_AUTO_BITRATE_DEFAULTS = {
    MP3: "320k",
    M4A: "256k",
    OPUS: "192k",
}

_CODEC_BITRATE_BOUNDS_KBPS = {
    MP3: (32, 320),
    M4A: (32, 512),
    OPUS: (16, 510),
}

_BITRATE_RE = re.compile(r"^([1-9][0-9]*)[kK]$")

_BF16_DISABLED_MESSAGE = (
    "BF16 precision is temporarily disabled in uvr_cli until full BF16 support is stable. "
    "Use '--precision fp16' or '--precision fp32' for normal operation. "
    "Advanced users/developers who still want experimental BF16 must explicitly pass "
    "'--enable-experimental-bf16' and confirm they understand the risks."
)


def normalize_backend_arg(backend_str: str) -> str:
    """Normalize mandatory CLI backend argument to a canonical UVR architecture string.

    Raises ValueError if None, empty, or unrecognized.
    """
    if backend_str is None or not isinstance(backend_str, str) or not backend_str.strip():
        raise ValueError("Backend argument '--backend' / '-b' is required. Valid backends: mdx, demucs.")
    clean = backend_str.strip().lower()
    if clean in _BACKEND_ALIAS_MAP:
        return _BACKEND_ALIAS_MAP[clean]
    raise ValueError(
        f"Unsupported backend '{backend_str}'. Valid backends: mdx (or mdx-net, mdxnet), demucs."
    )


def _argparse_backend_type(value: str) -> str:
    try:
        return normalize_backend_arg(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def normalize_demucs_stem_arg(stem_str: Optional[str]) -> str:
    """Normalize optional Demucs '--stems' / '-s' argument to a canonical UVR stem name."""
    if stem_str is None or not str(stem_str).strip():
        return ALL_STEMS
    clean = str(stem_str).strip().lower()
    if clean in _DEMUCS_STEM_ALIAS_MAP:
        return _DEMUCS_STEM_ALIAS_MAP[clean]
    raise ValueError(
        f"Invalid Demucs stem '{stem_str}'. "
        "Valid choices: all, vocal, drums, bass, other, guitar, piano, instrumental."
    )


def normalize_output_format_arg(format_str: str) -> str:
    """Normalize CLI '--format' / '-f' output codec argument to a canonical UVR format string."""
    if format_str is None or not isinstance(format_str, str) or not format_str.strip():
        raise ValueError("Output format '--format' / '-f' cannot be empty. Valid formats: wav, flac, mp3, m4a, opus.")
    clean = format_str.strip().lower()
    if clean in _OUTPUT_FORMAT_ALIAS_MAP:
        return _OUTPUT_FORMAT_ALIAS_MAP[clean]
    raise ValueError(
        f"Unsupported output format '{format_str}'. Valid choices: wav, flac, mp3, m4a (or aac), opus."
    )


def _argparse_format_type(value: str) -> str:
    try:
        return normalize_output_format_arg(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def normalize_bitrate_arg(bitrate_str: Optional[str]) -> str:
    """Validate and normalize CLI '--bitrate' / '-br' argument ('auto' or '<N>k')."""
    if bitrate_str is None or not str(bitrate_str).strip():
        return "auto"
    clean = str(bitrate_str).strip()
    if clean.lower() == "auto":
        return "auto"
    match = _BITRATE_RE.match(clean)
    if match:
        return f"{int(match.group(1))}k"
    raise ValueError(
        f"Invalid bitrate '{bitrate_str}'. "
        "Expected kilobits with 'k' suffix (e.g. '--bitrate 192k', '--bitrate 256k', '--bitrate 320k') or 'auto'."
    )


def _argparse_bitrate_type(value: str) -> str:
    try:
        return normalize_bitrate_arg(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def resolve_effective_bitrate(save_format: str, bitrate_arg: Optional[str] = "auto") -> Optional[str]:
    """Resolve effective FFmpeg target bitrate for the chosen output format.

    Returns None for lossless formats (WAV, FLAC) and a validated '<N>k' string for lossy formats.
    """
    norm_format = normalize_output_format_arg(save_format)
    norm_bitrate = normalize_bitrate_arg(bitrate_arg)

    if norm_format in (WAV, FLAC):
        return None

    if norm_bitrate == "auto":
        return _AUTO_BITRATE_DEFAULTS[norm_format]

    kbps = int(norm_bitrate[:-1])
    min_kbps, max_kbps = _CODEC_BITRATE_BOUNDS_KBPS[norm_format]
    if kbps < min_kbps or kbps > max_kbps:
        raise ValueError(
            f"Bitrate '{norm_bitrate}' is out of range for {norm_format}. "
            f"Supported range: {min_kbps}k-{max_kbps}k (or 'auto')."
        )
    return norm_bitrate


def _is_ffmpeg_available() -> bool:
    """Check whether FFmpeg is reachable without importing heavy inference modules."""
    if OPERATING_SYSTEM == "Darwin":
        bundled = Path(__file__).resolve().parents[1] / "ffmpeg"
        if bundled.is_file() and os.access(str(bundled), os.X_OK):
            return True
    return shutil.which("ffmpeg") is not None


def is_bf16_precision_request(prec_arg: Optional[str]) -> bool:
    """Return True if the user requested BF16 precision in shorthand or canonical form."""
    if not prec_arg:
        return False
    clean = str(prec_arg).strip().lower()
    return clean in ("bf16", "bfloat16", _EXPERIMENTAL_BF16_PRECISION.lower())


def confirm_experimental_bf16(enable_flag: bool, confirm_flag: bool = False) -> bool:
    """Enforce manual developer opt-in and explicit confirmation gate for experimental BF16."""
    if not enable_flag:
        print(f"[ERROR] {_BF16_DISABLED_MESSAGE}")
        return False

    print(
        "\n[WARNING] Experimental BF16 mode requested in uvr_cli.\n"
        "  - BF16 is temporarily disabled because full BF16 support is not yet stable.\n"
        "  - ONNX Runtime has no native in-memory BF16 downcasting pipeline yet and may "
        "fall back to FP32 or fail on unsupported providers.\n"
    )

    if confirm_flag:
        print("[INFO] Experimental BF16 explicitly confirmed via '--confirm-experimental-bf16'.")
        return True

    if not sys.stdin.isatty():
        print(
            "[ERROR] Experimental BF16 requires explicit interactive confirmation "
            "(or '--confirm-experimental-bf16' in non-interactive environments). Aborting."
        )
        return False

    try:
        response = input("Type 'I UNDERSTAND' to proceed with experimental BF16: ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\n[INFO] Experimental BF16 cancelled.")
        return False

    if response == "I UNDERSTAND":
        return True

    print("[INFO] Confirmation not received. Experimental BF16 cancelled.")
    return False


def normalize_cli_precision(
    prec_arg: Optional[str],
    *,
    allow_experimental_bf16: bool = False,
) -> str:
    """Map user CLI input (e.g. 'fp16') to UVR canonical precision name."""
    if not prec_arg:
        return MODEL_PRECISION_DEFAULT

    if is_bf16_precision_request(prec_arg):
        if not allow_experimental_bf16:
            raise ValueError(_BF16_DISABLED_MESSAGE)
        return _EXPERIMENTAL_BF16_PRECISION

    clean = prec_arg.strip().lower()
    if clean in PRECISION_MAP:
        return PRECISION_MAP[clean]

    for opt in MODEL_PRECISION_OPTIONS:
        if clean == opt.lower():
            if is_bf16_precision_request(opt) and not allow_experimental_bf16:
                raise ValueError(_BF16_DISABLED_MESSAGE)
            return opt

    raise ValueError(
        f"Invalid precision '{prec_arg}'. Valid choices: fp16, fp32 (bf16 is temporarily disabled)."
    )


def _validate_and_resolve_stems(backend: str, raw_stems: Optional[str]) -> Optional[str]:
    """Validate '--stems' compatibility with the chosen backend."""
    if raw_stems is not None and backend != DEMUCS_ARCH_TYPE:
        raise ValueError(
            f"'--stems' / '-s' is only supported for the 'demucs' backend (got backend '{backend}')."
        )
    if backend == DEMUCS_ARCH_TYPE:
        return normalize_demucs_stem_arg(raw_stems)
    return None


def _resolve_precision_with_gate(args: argparse.Namespace) -> Optional[Tuple[str, bool]]:
    """Run BF16 opt-in/confirmation gate and normalize CLI precision.

    Returns (canonical_precision, allow_experimental_bf16) or None if rejected/cancelled.
    """
    raw_prec = getattr(args, "precision", "fp16")
    allow_bf16 = False
    if is_bf16_precision_request(raw_prec):
        approved = confirm_experimental_bf16(
            enable_flag=bool(getattr(args, "enable_experimental_bf16", False)),
            confirm_flag=bool(getattr(args, "confirm_experimental_bf16", False)),
        )
        if not approved:
            return None
        allow_bf16 = True

    try:
        precision = normalize_cli_precision(raw_prec, allow_experimental_bf16=allow_bf16)
    except ValueError as err:
        print(f"[ERROR] {err}")
        return None
    return precision, allow_bf16


def format_elapsed_time(seconds: float) -> str:
    """Format elapsed seconds into a human-readable string.

    Under 60s:  '3.42s'
    60s or more: '1m 12.38s'
    """
    if seconds < 60.0:
        return f"{seconds:.2f}s"
    minutes = int(seconds // 60)
    remaining = seconds - (minutes * 60)
    return f"{minutes}m {remaining:.2f}s"


def create_synthetic_audio(duration_sec: float = 2.0, samplerate: int = 44100) -> Path:
    """Create a temporary sine-wave test WAV file for smoke testing."""
    import numpy as np

    temp_dir = Path(tempfile.mkdtemp(prefix="uvr_smoke_test_"))
    audio_path = temp_dir / "synthetic_test_input.wav"

    total_samples = int(duration_sec * samplerate)
    t = np.linspace(0, duration_sec, total_samples, endpoint=False)
    # 440 Hz (A4) sine wave in stereo
    signal = 0.5 * np.sin(2 * np.pi * 440 * t)
    stereo_signal = np.vstack((signal, signal)).T
    int_signal = (stereo_signal * 32767).astype(np.int16)

    with wave.open(str(audio_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(samplerate)
        wf.writeframes(int_signal.tobytes())

    return audio_path


def handle_list_models(args: argparse.Namespace) -> int:
    """List installed UVR models for the requested backend."""
    from uvr_cli.model_resolver import list_available_models

    try:
        backend = normalize_backend_arg(args.backend)
        models = list_available_models(backend)
    except ValueError as err:
        print(f"[ERROR] {err}")
        return 1

    if not models:
        print(f"No installed {backend} ONNX models found in models/ directories.")
        return 0

    print(f"\n{'='*75}")
    print(f" INSTALLED {backend.upper()} MODELS ({len(models)} found)")
    print(f"{'='*75}")
    print(f"{'Architecture':<15} | {'Size (MB)':<10} | {'Model Name'}")
    print(f"{'-'*15}-+-{'-'*10}-+-{'-'*45}")
    for m in models:
        print(f"{m['architecture']:<15} | {m['size_mb']:<10.2f} | {m['name']}")
    print(f"{'='*75}\n")
    return 0


def handle_run(args: argparse.Namespace) -> int:
    """Perform CLI-only separation directly through UVR core."""
    from uvr_cli.model_resolver import build_headless_model_data, resolve_model_file
    from uvr_cli.progress import InferenceProgressBar
    from uvr_cli.runner import execute_inference, get_existing_outputs

    try:
        backend = normalize_backend_arg(args.backend)
        demucs_stems = _validate_and_resolve_stems(backend, getattr(args, "stems", None))
        save_format = normalize_output_format_arg(getattr(args, "format", MP3))
        norm_bitrate = normalize_bitrate_arg(getattr(args, "bitrate", "auto"))
        effective_bitrate = resolve_effective_bitrate(save_format, norm_bitrate)
    except ValueError as val_err:
        print(f"[ERROR] {val_err}")
        return 1

    prec_gate = _resolve_precision_with_gate(args)
    if prec_gate is None:
        return 1
    precision, allow_bf16 = prec_gate

    if norm_bitrate != "auto" and save_format in (WAV, FLAC):
        print(f"[INFO] '--bitrate {norm_bitrate}' is ignored for lossless format '{save_format}'.")

    # Fail fast before loading heavy models if FFmpeg is missing for non-WAV output
    if save_format != WAV and not _is_ffmpeg_available():
        print(
            f"[ERROR] FFmpeg executable was not found on PATH, which is required for '--format {save_format.lower()}'. "
            "Install FFmpeg and add it to PATH, or use '--format wav'."
        )
        return 1

    try:
        model_path, arch = resolve_model_file(args.model, backend=backend)
        print(f"Resolving model: {model_path.name} ({arch})")
        model_data = build_headless_model_data(
            model_path=model_path,
            architecture=arch,
            precision=precision,
            device=args.device,
            segment_size=args.segment_size,
            overlap=args.overlap,
            batch_size=args.batch_size,
            demucs_stems=demucs_stems,
            allow_experimental_bf16=allow_bf16,
            save_format=save_format,
            bitrate=norm_bitrate,
        )
    except (FileNotFoundError, ValueError) as err:
        print(f"[ERROR] {err}")
        return 1

    audio_path = Path(args.audio).resolve()
    output_dir = Path(args.output_dir).resolve()

    if not audio_path.is_file():
        print(f"[ERROR] Input audio file not found: {audio_path}")
        return 1

    if effective_bitrate is None:
        format_display = f"{model_data.save_format} (lossless)"
    elif norm_bitrate == "auto":
        format_display = f"{model_data.save_format} (bitrate: {effective_bitrate} [auto])"
    else:
        format_display = f"{model_data.save_format} (bitrate: {effective_bitrate})"

    print(f"Separating     : {audio_path.name}")
    print(f"Backend        : {arch}")
    if arch == DEMUCS_ARCH_TYPE:
        print(f"Stems          : {model_data.demucs_stems}")
    print(f"Precision      : {model_data.model_precision}")
    print(f"Output format  : {format_display}")
    print(f"Output folder  : {output_dir}")

    # Check for existing conflicting output stems
    existing_outputs = get_existing_outputs(model_data, audio_path, output_dir)
    overwrite = getattr(args, "overwrite", False)

    if existing_outputs and not overwrite:
        print(f"\n[!] Output file(s) already exist:")
        for f in existing_outputs:
            print(f"  -> {f.name}")

        if not sys.stdin.isatty():
            print(f"\n[ERROR] Output files already exist. Use '--overwrite' or '-y' to overwrite.")
            return 1

        try:
            choice = input("\nOverwrite? [Y/N]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\n[INFO] Operation cancelled.")
            return 0

        if choice in ("y", "yes"):
            overwrite = True
        else:
            print("[INFO] Separation cancelled. Existing files were preserved.")
            return 0

    progress_bar = InferenceProgressBar()

    def console_handler(text: str, base: str = "") -> None:
        progress_bar.write_message(f"[UVR Core] {text}")

    t_start = time.perf_counter()
    result = execute_inference(
        model_data=model_data,
        audio_path=audio_path,
        export_dir=output_dir,
        progress_callback=progress_bar,
        console_callback=console_handler,
        overwrite=overwrite,
    )
    fallback_elapsed = time.perf_counter() - t_start
    stems, is_valid = result
    t_elapsed = getattr(result, "inference_time", None)
    if t_elapsed is None or t_elapsed <= 0.0:
        t_elapsed = fallback_elapsed

    if is_valid and stems:
        print(f"\n[OK] Separation completed successfully! Generated {len(stems)} stem(s):")
        for stem in stems:
            print(f"  -> {stem.name} ({round(stem.stat().st_size / (1024*1024), 2)} MB)")
        print(f"\nProcess complete")
        print(f"Time elapsed: {format_elapsed_time(t_elapsed)}")
        return 0
    else:
        print(f"\n[ERROR] Separation completed but no valid outputs were generated.")
        return 1


def handle_bench(args: argparse.Namespace) -> int:
    """Run real performance benchmark on UVR models."""
    from uvr_cli.engine import BenchmarkEngine
    from uvr_cli.model_resolver import build_headless_model_data, resolve_model_file

    try:
        backend = normalize_backend_arg(args.backend)
        demucs_stems = _validate_and_resolve_stems(backend, getattr(args, "stems", None))
    except ValueError as val_err:
        print(f"[ERROR] {val_err}")
        return 1

    prec_gate = _resolve_precision_with_gate(args)
    if prec_gate is None:
        return 1
    precision, allow_bf16 = prec_gate

    try:
        model_path, arch = resolve_model_file(args.model, backend=backend)
        model_data = build_headless_model_data(
            model_path=model_path,
            architecture=arch,
            precision=precision,
            device=args.device,
            segment_size=args.segment_size,
            overlap=args.overlap,
            batch_size=args.batch_size,
            demucs_stems=demucs_stems,
            allow_experimental_bf16=allow_bf16,
        )
    except (FileNotFoundError, ValueError) as err:
        print(f"[ERROR] {err}")
        return 1

    device_idx = int(args.device.split(":")[-1]) if ":" in args.device else 0

    engine = BenchmarkEngine(
        model_data=model_data,
        audio_path=args.audio,
        results_dir=args.export_dir,
        rounds=args.rounds,
        warmup=args.warmup,
        device_index=device_idx,
        reference_dir=getattr(args, "reference_dir", None),
    )

    results = engine.run(verbose=True)
    return 0 if results["summary"]["rounds_measured"] > 0 else 1


def handle_smoke_test(args: argparse.Namespace) -> int:
    """Run end-to-end smoke test with synthetic audio."""
    from uvr_cli.engine import BenchmarkEngine
    from uvr_cli.model_resolver import (
        build_headless_model_data,
        list_available_models,
        resolve_model_file,
    )

    try:
        backend = normalize_backend_arg(args.backend)
        demucs_stems = _validate_and_resolve_stems(backend, getattr(args, "stems", None))
    except ValueError as val_err:
        print(f"[ERROR] {val_err}")
        return 1

    prec_gate = _resolve_precision_with_gate(args)
    if prec_gate is None:
        return 1
    precision, allow_bf16 = prec_gate

    print("Generating 2.0-second synthetic stereo audio for smoke test...")
    audio_path = create_synthetic_audio(duration_sec=2.0)

    try:
        if args.model:
            model_target = args.model
        else:
            models = list_available_models(backend)
            if not models:
                print(f"[ERROR] No installed {backend} ONNX models found to test with.")
                return 1
            model_target = models[0]["path"]

        try:
            model_path, arch = resolve_model_file(model_target, backend=backend)
            print(f"Selected smoke test model: {model_path.name} ({arch})")
            model_data = build_headless_model_data(
                model_path=model_path,
                architecture=arch,
                precision=precision,
                device=args.device,
                demucs_stems=demucs_stems,
                allow_experimental_bf16=allow_bf16,
            )
        except (FileNotFoundError, ValueError) as err:
            print(f"[ERROR] {err}")
            return 1

        device_idx = int(args.device.split(":")[-1]) if ":" in args.device else 0

        engine = BenchmarkEngine(
            model_data=model_data,
            audio_path=audio_path,
            results_dir=args.export_dir,
            rounds=1,
            warmup=1,
            device_index=device_idx,
        )

        results = engine.run(verbose=True)
        if results["summary"]["rounds_measured"] > 0:
            print("\n[OK] Smoke test passed successfully!")
            return 0
        else:
            print("\n[FAIL] Smoke test completed without successful rounds.")
            return 1

    finally:
        try:
            if audio_path.is_file():
                audio_path.unlink()
            if audio_path.parent.is_dir():
                audio_path.parent.rmdir()
        except Exception:
            pass


def handle_download_demucs(args: argparse.Namespace) -> int:
    """Handle the 'download-demucs' command to download official Meta .th weights and assemble ONNX locally."""
    from engine.demucs_assembler import (
        DEFAULT_DEMUCS_REPO_DIR,
        assemble_demucs_onnx,
        download_and_assemble_demucs,
        find_spec_by_identifier,
        find_spec_by_th_filename,
        get_spec,
        list_supported_models,
    )

    target_dir = Path(args.output_dir).resolve() if args.output_dir else DEFAULT_DEMUCS_REPO_DIR.resolve()
    from_th = Path(args.from_th).resolve() if args.from_th else None

    if from_th is not None:
        if args.all:
            print("[ERROR] '--from-th' cannot be combined with '--all'.")
            return 1
        if args.models:
            if len(args.models) != 1:
                print("[ERROR] '--from-th' accepts at most one model ID.")
                return 1
            spec = find_spec_by_identifier(args.models[0])
            if spec is None:
                supported = ", ".join(list_supported_models())
                print(f"[ERROR] Unsupported Demucs model '{args.models[0]}'. Supported: {supported}.")
                return 1
        else:
            spec = find_spec_by_th_filename(from_th.name)
            if spec is None:
                supported = ", ".join(list_supported_models())
                print(
                    f"[ERROR] Could not infer Demucs model from checkpoint filename '{from_th.name}'. "
                    f"Specify the model ID explicitly (supported: {supported})."
                )
                return 1

        out_onnx = target_dir / spec.onnx_filename
        if out_onnx.is_file() and not args.force:
            print(f"[OK] Already installed: {out_onnx} (use --force to reassemble)")
            return 0

        if args.allow_unverified_hash:
            print(
                "[WARNING] '--allow-unverified-hash' enabled: skipping official Meta SHA-256 verification "
                "(strict pickle allowlist remains active)."
            )

        try:
            assembled = assemble_demucs_onnx(
                spec.model_id,
                from_th,
                output_path=out_onnx,
                allow_unverified_hash=args.allow_unverified_hash,
                delete_th_on_success=False,
                progress_callback=lambda msg, _frac: print(f"[DEMUCS-ASSEMBLER] {msg}"),
            )
            yaml_path = target_dir / spec.yaml_filename
            if not yaml_path.is_file():
                yaml_path.write_text(spec.yaml_content, encoding="utf-8", newline="")
            print(f"[OK] Assembled {spec.model_id} -> {assembled}")
            return 0
        except Exception as err:
            print(f"[ERROR] Failed to assemble '{spec.model_id}' from '{from_th}': {err}")
            return 1

    if args.all:
        requested_models = list(list_supported_models())
    elif args.models:
        requested_models = []
        for raw_name in args.models:
            spec = find_spec_by_identifier(raw_name)
            if spec is None:
                supported = ", ".join(list_supported_models())
                print(f"[ERROR] Unsupported Demucs model '{raw_name}'. Supported: {supported}.")
                return 1
            if spec.model_id not in requested_models:
                requested_models.append(spec.model_id)
    else:
        supported = ", ".join(list_supported_models())
        print(f"[ERROR] Specify one or more Demucs models ({supported}) or pass '--all'.")
        return 1

    print(
        "[INFO] Pretrained Demucs weights are downloaded directly from Meta Research's official CDN "
        "(dl.fbaipublicfiles.com) and assembled locally into ONNX using MIT-licensed blueprints. "
        "Pretrained weights remain subject to Meta's original model and dataset terms."
    )
    if args.allow_unverified_hash:
        print(
            "[WARNING] '--allow-unverified-hash' enabled: skipping official Meta SHA-256 verification "
            "(strict pickle allowlist remains active)."
        )

    last_pct_printed = {"pct": -1}

    def _cli_progress(msg: str, frac: float) -> None:
        pct = max(0, min(100, int(round(frac * 100))))
        if pct != last_pct_printed["pct"] or not msg.startswith("Downloading "):
            last_pct_printed["pct"] = pct
            print(f"[DEMUCS-ASSEMBLER] [{pct:3d}%] {msg}")

    for model_id in requested_models:
        spec = get_spec(model_id)
        last_pct_printed["pct"] = -1
        try:
            assembled = download_and_assemble_demucs(
                spec.model_id,
                target_dir=target_dir,
                allow_unverified_hash=args.allow_unverified_hash,
                force=args.force,
                keep_th=args.keep_th,
                write_yaml=True,
                progress_callback=_cli_progress,
            )
            print(f"[OK] Ready: {assembled}")
        except Exception as err:
            print(f"[ERROR] Failed to prepare '{spec.model_id}': {err}")
            return 1

    return 0


def _add_backend_argument(subparser: argparse.ArgumentParser) -> None:
    subparser.add_argument(
        "--backend",
        "-b",
        required=True,
        type=_argparse_backend_type,
        metavar="{mdx,demucs}",
        help="Target backend architecture (required): mdx, demucs",
    )


def _add_demucs_stems_argument(subparser: argparse.ArgumentParser) -> None:
    subparser.add_argument(
        "--stems",
        "-s",
        default=None,
        help=(
            "Demucs stem selection (demucs backend only): "
            "all, vocal, drums, bass, other, guitar, piano, instrumental (default: all)"
        ),
    )


def _add_experimental_bf16_arguments(subparser: argparse.ArgumentParser) -> None:
    subparser.add_argument(
        "--enable-experimental-bf16",
        action="store_true",
        default=False,
        help="Manually opt in to experimental BF16 mode (requires explicit confirmation)",
    )
    subparser.add_argument(
        "--confirm-experimental-bf16",
        action="store_true",
        default=False,
        help="Non-interactive acknowledgement of experimental BF16 risks (requires --enable-experimental-bf16)",
    )


def build_parser() -> argparse.ArgumentParser:
    """Build command-line parser."""
    parser = argparse.ArgumentParser(
        prog="uvr_cli",
        description="Ultimate Vocal Remover - CLI-Only Inference & Performance Benchmarking Suite",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available subcommands")

    # Command: list-models
    list_parser = subparsers.add_parser("list-models", help="List available installed models for a backend")
    _add_backend_argument(list_parser)

    # Command: download-demucs
    dl_demucs_parser = subparsers.add_parser(
        "download-demucs",
        help="Download official Meta Demucs .th weights and assemble monolithic ONNX models locally",
    )
    dl_demucs_parser.add_argument(
        "models",
        nargs="*",
        help="Demucs model IDs to prepare (e.g. htdemucs, htdemucs_6s)",
    )
    dl_demucs_parser.add_argument(
        "--all",
        action="store_true",
        default=False,
        help="Download and assemble all supported Demucs ONNX models",
    )
    dl_demucs_parser.add_argument(
        "--from-th",
        default=None,
        help="Assemble directly from a local .th checkpoint file instead of downloading",
    )
    dl_demucs_parser.add_argument(
        "--output-dir",
        "-o",
        default=None,
        help="Target directory for assembled .onnx models (default: models/Demucs_Models/v3_v4_repo)",
    )
    dl_demucs_parser.add_argument(
        "--keep-th",
        action="store_true",
        default=False,
        help="Keep freshly downloaded .th checkpoint files after ONNX assembly",
    )
    dl_demucs_parser.add_argument(
        "--force",
        action="store_true",
        default=False,
        help="Reassemble even if the target .onnx file already exists",
    )
    dl_demucs_parser.add_argument(
        "--allow-unverified-hash",
        action="store_true",
        default=False,
        help="Opt-in bypass for pinned official Meta SHA-256 verification (pickle allowlist stays enforced)",
    )

    # Command: run
    run_parser = subparsers.add_parser("run", help="Run UVR separation directly via CLI (No GUI)")
    run_parser.add_argument("--audio", "-a", required=True, help="Path to input audio file")
    _add_backend_argument(run_parser)
    run_parser.add_argument("--model", "-m", required=True, help="Model name, filename, or absolute path")
    _add_demucs_stems_argument(run_parser)
    run_parser.add_argument(
        "--precision",
        "-p",
        default="fp16",
        # Temporarily disabled: BF16 will be genuinely implemented once everything is stable.
        # help="Inference precision: fp32, fp16, bf16 (default: fp16)",
        help="Inference precision: fp32, fp16 (default: fp16; bf16 is temporarily disabled)",
    )
    _add_experimental_bf16_arguments(run_parser)
    run_parser.add_argument("--device", "-d", default="cuda:0", help="Target device: cuda[:N], trt_rtx[:N], cpu (default: cuda:0)")
    run_parser.add_argument("--output-dir", "-o", default="separated_outputs", help="Output directory for stems")
    run_parser.add_argument(
        "--format",
        "-f",
        default="mp3",
        type=_argparse_format_type,
        metavar="{wav,flac,mp3,m4a,opus}",
        help="Output audio format/codec: wav, flac, mp3, m4a (aac), opus (default: mp3)",
    )
    run_parser.add_argument(
        "--bitrate",
        "-br",
        default="auto",
        type=_argparse_bitrate_type,
        metavar="BITRATE",
        help="Target bitrate for lossy formats with 'k' suffix (e.g. 192k, 256k, 320k) or 'auto' (default: auto)",
    )
    run_parser.add_argument(
        "--segment-size",
        type=str,
        default=None,
        help="Segment size: MDX integer chunk size (e.g. 256, 4000) or Demucs pad-and-crop seconds / 'Default' (e.g. 2, 4, 7.8)",
    )
    run_parser.add_argument("--overlap", type=float, default=None, help="Overlap ratio (e.g. 0.25)")
    run_parser.add_argument("--batch-size", type=int, default=1, help="Inference batch size (default: 1)")
    run_parser.add_argument(
        "--overwrite",
        "-y",
        action="store_true",
        help="Overwrite existing output stems without prompting",
    )

    # Command: bench
    bench_parser = subparsers.add_parser("bench", help="Run real benchmark with hardware telemetry & metric export")
    bench_parser.add_argument("--audio", "-a", required=True, help="Path to input audio file")
    _add_backend_argument(bench_parser)
    bench_parser.add_argument("--model", "-m", required=True, help="Model name, filename, or absolute path")
    _add_demucs_stems_argument(bench_parser)
    bench_parser.add_argument(
        "--precision",
        "-p",
        default="fp16",
        # Temporarily disabled: BF16 will be genuinely implemented once everything is stable.
        # help="Inference precision: fp32, fp16, bf16 (default: fp16)",
        help="Inference precision: fp32, fp16 (default: fp16; bf16 is temporarily disabled)",
    )
    _add_experimental_bf16_arguments(bench_parser)
    bench_parser.add_argument("--device", "-d", default="cuda:0", help="Target device: cuda[:N], trt_rtx[:N], cpu (default: cuda:0)")
    bench_parser.add_argument("--rounds", "-r", type=int, default=3, help="Number of measurement rounds (default: 3)")
    bench_parser.add_argument("--warmup", "-w", type=int, default=1, help="Number of warmup rounds (default: 1)")
    bench_parser.add_argument(
        "--export-dir",
        "-e",
        default="benchmark_results",
        help="Directory to save JSON & CSV reports (default: benchmark_results)",
    )
    bench_parser.add_argument(
        "--reference-dir",
        default=None,
        help="Optional directory with ground-truth reference stem WAV/FLAC files for SI-SDR/SDR/SIR/SAR evaluation",
    )
    bench_parser.add_argument(
        "--segment-size",
        type=str,
        default=None,
        help="Segment size: MDX integer chunk size (e.g. 256, 4000) or Demucs pad-and-crop seconds / 'Default' (e.g. 2, 4, 7.8)",
    )
    bench_parser.add_argument("--overlap", type=float, default=None, help="Overlap ratio (e.g. 0.25)")
    bench_parser.add_argument("--batch-size", type=int, default=1, help="Inference batch size (default: 1)")

    # Command: smoke-test
    smoke_parser = subparsers.add_parser("smoke-test", help="Run automated smoke test using synthetic audio")
    _add_backend_argument(smoke_parser)
    smoke_parser.add_argument("--model", "-m", default=None, help="Optional model name (defaults to first available for backend)")
    _add_demucs_stems_argument(smoke_parser)
    smoke_parser.add_argument(
        "--precision",
        "-p",
        default="fp16",
        help="Inference precision: fp32, fp16 (default: fp16; bf16 is temporarily disabled)",
    )
    _add_experimental_bf16_arguments(smoke_parser)
    smoke_parser.add_argument("--device", "-d", default="cuda:0", help="Target device: cuda[:N], trt_rtx[:N], cpu (default: cuda:0)")
    smoke_parser.add_argument(
        "--export-dir",
        "-e",
        default="benchmark_results",
        help="Directory to save smoke test reports (default: benchmark_results)",
    )

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    if args.command == "list-models":
        sys.exit(handle_list_models(args))
    elif args.command == "download-demucs":
        sys.exit(handle_download_demucs(args))
    elif args.command == "run":
        sys.exit(handle_run(args))
    elif args.command == "bench":
        sys.exit(handle_bench(args))
    elif args.command == "smoke-test":
        sys.exit(handle_smoke_test(args))
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
