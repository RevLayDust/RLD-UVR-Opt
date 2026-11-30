# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 RevLayDust

"""Benchmarking engine managing warmup, measurement rounds, timing, quality metrics, and export."""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from gui_data.constants import ALL_STEMS, DEMUCS_ARCH_TYPE
from .exporter import export_benchmark_csv, export_benchmark_json
from .model_resolver import HeadlessModelData
from .runner import execute_inference, get_audio_metadata
from .telemetry import TelemetrySampler, collect_system_info, sync_cuda


def _get_git_commit() -> str:
    """Return the current Git commit SHA, or 'unknown' if unavailable."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=5,
            cwd=str(Path(__file__).resolve().parent.parent),
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except Exception:
        pass
    return "unknown"


def _compute_file_sha256(file_path: Path) -> str:
    """Compute a SHA-256 hash of a file."""
    sha = hashlib.sha256()
    try:
        with file_path.open("rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                sha.update(chunk)
        return sha.hexdigest()
    except Exception:
        return "unknown"


class BenchmarkEngine:
    """Orchestrates end-to-end performance and quality benchmarking for UVR inference."""

    def __init__(
        self,
        model_data: HeadlessModelData,
        audio_path: str | Path,
        results_dir: str | Path = "benchmark_results",
        rounds: int = 1,
        warmup: int = 0,
        device_index: int = 0,
        reference_dir: Optional[str | Path] = None,
    ) -> None:
        self.model_data = model_data
        self.audio_path = Path(audio_path).resolve()
        self.results_dir = Path(results_dir).resolve()
        self.rounds = max(1, rounds)
        self.warmup = max(0, warmup)
        self.device_index = device_index
        self.reference_dir = Path(reference_dir).resolve() if reference_dir else None

        self.session_id = f"session_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        self.results_dir.mkdir(parents=True, exist_ok=True)

    def _resolve_model_params(self) -> Dict[str, Any]:
        """Return backend-accurate segment_size, overlap, batch_size, and Demucs stem metadata."""
        if self.model_data.process_method == DEMUCS_ARCH_TYPE:
            return {
                "segment_size": getattr(self.model_data, "segment", "Default"),
                "overlap": getattr(self.model_data, "overlap", 0.25),
                "batch_size": 1,
                "demucs_stems": getattr(self.model_data, "demucs_stems", ALL_STEMS),
            }

        seg = getattr(self.model_data, "mdx_segment_size", None) or getattr(self.model_data, "segment_size", None)
        overlap = (
            self.model_data.overlap_mdx
            if getattr(self.model_data, "overlap_mdx", "Default") != "Default"
            else getattr(self.model_data, "overlap", 0.25)
        )
        batch_size = getattr(self.model_data, "mdx_batch_size", getattr(self.model_data, "batch_size", 1))
        return {
            "segment_size": seg,
            "overlap": overlap,
            "batch_size": batch_size,
            "demucs_stems": None,
        }

    def run(self, verbose: bool = True) -> Dict[str, Any]:
        """Run warmup and measurement rounds, gather telemetry, evaluate quality, and export results."""
        model_params = self._resolve_model_params()

        if verbose:
            print(f"\n{'='*70}")
            print(f" UVR BENCHMARK SESSION: {self.session_id}")
            print(f"{'='*70}")
            print(f"Model        : {self.model_data.model_name}")
            print(f"Backend      : {self.model_data.process_method}")
            if model_params["demucs_stems"] is not None:
                print(f"Stems        : {model_params['demucs_stems']}")
            print(f"Precision    : {self.model_data.model_precision}")
            print(f"Audio File   : {self.audio_path.name}")
            print(f"Rounds       : {self.rounds} (Warmup: {self.warmup})")
            print(f"Device Index : {self.device_index}")
            if self.reference_dir is not None:
                print(f"Reference Dir: {self.reference_dir}")
            print(f"{'='*70}\n")

        system_info = collect_system_info(self.device_index)
        audio_info = get_audio_metadata(self.audio_path)

        git_commit = _get_git_commit()
        python_version = sys.version.split()[0]
        input_hash = _compute_file_sha256(self.audio_path)

        all_runs_data: List[Dict[str, Any]] = []
        csv_rows: List[Dict[str, Any]] = []

        total_iterations = self.warmup + self.rounds
        current_iter = 0

        temp_stems_dir = self.results_dir / "temp_stems" / self.session_id
        temp_stems_dir.mkdir(parents=True, exist_ok=True)

        last_measured_valid_stems: List[Path] = []
        last_any_valid_stems: List[Path] = []
        quality_metrics: Optional[Dict[str, Any]] = None

        try:
            for _ in range(total_iterations):
                current_iter += 1
                is_warmup_run = current_iter <= self.warmup
                round_number = current_iter if is_warmup_run else (current_iter - self.warmup)
                run_label = f"Warmup {round_number}" if is_warmup_run else f"Measurement Round {round_number}/{self.rounds}"

                if verbose:
                    print(f"--> Starting {run_label}...")

                round_export_dir = temp_stems_dir / f"round_{current_iter}"
                round_export_dir.mkdir(parents=True, exist_ok=True)

                sampler = TelemetrySampler(device_index=self.device_index, interval_sec=0.1)
                sync_cuda(self.device_index)

                sampler.start()
                start_time = time.perf_counter()

                result = execute_inference(
                    model_data=self.model_data,
                    audio_path=self.audio_path,
                    export_dir=round_export_dir,
                )
                stems, is_valid = result

                sync_cuda(self.device_index)
                end_time = time.perf_counter()
                telemetry = sampler.stop()

                if is_valid and stems:
                    last_any_valid_stems = list(stems)
                    if not is_warmup_run:
                        last_measured_valid_stems = list(stems)

                inference_time = getattr(result, "inference_time", None)
                if inference_time is not None and inference_time > 0.0:
                    total_time = round(inference_time, 4)
                else:
                    total_time = round(end_time - start_time, 4)
                duration_sec = audio_info.get("duration_sec", 0.0)
                speed_factor = round(duration_sec / total_time, 2) if total_time > 0 and duration_sec > 0 else 0.0

                run_record = {
                    "iteration": current_iter,
                    "is_warmup": is_warmup_run,
                    "round": round_number,
                    "total_time_sec": total_time,
                    "speed_factor_rt": speed_factor,
                    "is_valid": is_valid,
                    "output_stems": [s.name for s in stems],
                    "telemetry": telemetry,
                }
                all_runs_data.append(run_record)

                csv_row = {
                    "session_id": self.session_id,
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "gpu_name": system_info.get("gpu_name", "N/A"),
                    "cpu_name": system_info.get("cpu_name") or system_info.get("cpu", "N/A"),
                    "model_name": self.model_data.model_name,
                    "model_hash": self.model_data.model_hash,
                    "backend": self.model_data.process_method,
                    "precision": self.model_data.model_precision,
                    "device": getattr(self.model_data, "device_name", "cpu"),
                    "segment_size": model_params["segment_size"],
                    "overlap": model_params["overlap"],
                    "batch_size": model_params["batch_size"],
                    "audio_file": self.audio_path.name,
                    "audio_duration_sec": duration_sec,
                    "round": f"warmup_{round_number}" if is_warmup_run else str(round_number),
                    "total_time_sec": total_time,
                    "inference_time_sec": total_time,  # Pure separator execution
                    "speed_factor_rt": speed_factor,
                    "peak_torch_vram_mb": telemetry.get("torch_peak_allocated_vram_mb", 0.0),
                    "peak_device_vram_mb": telemetry.get("peak_device_vram_mb", 0.0),
                    "avg_gpu_util_percent": telemetry.get("avg_gpu_utilization_percent", 0.0),
                    "peak_gpu_util_percent": telemetry.get("peak_gpu_utilization_percent", 0.0),
                    "avg_cpu_util_percent": telemetry.get("avg_process_cpu_percent", 0.0),
                    "peak_process_ram_mb": telemetry.get("peak_process_ram_mb", 0.0),
                    "mix_consistency_snr_db": None,
                    "mean_si_sdr_db": None,
                    "mean_sdr_db": None,
                    "mean_sir_db": None,
                    "mean_sar_db": None,
                    "git_commit": git_commit,
                    "python_version": python_version,
                    "input_hash": input_hash,
                    "status": "COMPLETED" if is_valid else "VALIDATION_FAILED",
                }
                csv_rows.append(csv_row)

                if verbose:
                    print(
                        f"    Time: {total_time:.2f}s ({speed_factor}x RT) | "
                        f"Peak Torch VRAM: {telemetry.get('torch_peak_allocated_vram_mb', 0):.1f} MiB | "
                        f"Peak Device VRAM: {telemetry.get('peak_device_vram_mb', 0):.1f} MiB | "
                        f"GPU Util: {telemetry.get('avg_gpu_utilization_percent', 0):.1f}% (Peak: {telemetry.get('peak_gpu_utilization_percent', 0):.1f}%)"
                    )

            # Evaluate audio output quality strictly outside timed inference and telemetry windows
            eval_stems = last_measured_valid_stems or last_any_valid_stems
            if eval_stems:
                try:
                    from .quality_metrics import evaluate_separation_quality

                    quality_metrics = evaluate_separation_quality(
                        input_audio_path=self.audio_path,
                        output_stem_paths=eval_stems,
                        reference_dir=self.reference_dir,
                    )
                except Exception as q_err:
                    if verbose:
                        print(f"[WARN] Audio quality evaluation skipped ({type(q_err).__name__}: {q_err})")

        finally:
            # Clean up temporary stems after benchmarking and quality evaluation
            try:
                shutil.rmtree(temp_stems_dir, ignore_errors=True)
            except Exception:
                pass

        # Populate flat quality metric columns on completed CSV rows
        if quality_metrics is not None:
            for row in csv_rows:
                if row.get("status") == "COMPLETED":
                    row["mix_consistency_snr_db"] = quality_metrics.get("mix_consistency_snr_db")
                    row["mean_si_sdr_db"] = quality_metrics.get("mean_si_sdr_db")
                    row["mean_sdr_db"] = quality_metrics.get("mean_sdr_db")
                    row["mean_sir_db"] = quality_metrics.get("mean_sir_db")
                    row["mean_sar_db"] = quality_metrics.get("mean_sar_db")

        # Compute summary metrics across non-warmup rounds (or all if only warmup was run)
        measured_runs = [r for r in all_runs_data if not r["is_warmup"]]
        if not measured_runs:
            measured_runs = all_runs_data

        measured_times = [r["total_time_sec"] for r in measured_runs]
        measured_speed_factors = [r["speed_factor_rt"] for r in measured_runs]
        measured_torch_vram = [r["telemetry"].get("torch_peak_allocated_vram_mb", 0.0) for r in measured_runs]
        measured_device_vram = [r["telemetry"].get("peak_device_vram_mb", 0.0) for r in measured_runs]

        quality_summary = (
            {
                "mix_consistency_snr_db": quality_metrics.get("mix_consistency_snr_db"),
                "mean_si_sdr_db": quality_metrics.get("mean_si_sdr_db"),
                "mean_sdr_db": quality_metrics.get("mean_sdr_db"),
                "mean_sir_db": quality_metrics.get("mean_sir_db"),
                "mean_sar_db": quality_metrics.get("mean_sar_db"),
                "reference_stems_evaluated": quality_metrics.get("reference_stems_evaluated", []),
            }
            if quality_metrics is not None
            else None
        )

        summary = {
            "rounds_measured": len(measured_runs),
            "warmup_rounds": self.warmup,
            "avg_total_time_sec": round(sum(measured_times) / len(measured_times), 4),
            "min_total_time_sec": min(measured_times),
            "max_total_time_sec": max(measured_times),
            "avg_speed_factor_rt": round(sum(measured_speed_factors) / len(measured_speed_factors), 2),
            "peak_torch_allocated_vram_mb": max(measured_torch_vram) if measured_torch_vram else 0.0,
            "peak_device_vram_mb": max(measured_device_vram) if measured_device_vram else 0.0,
            "quality_metrics": quality_summary,
        }

        model_info: Dict[str, Any] = {
            "name": self.model_data.model_name,
            "hash": self.model_data.model_hash,
            "backend": self.model_data.process_method,
            "precision": self.model_data.model_precision,
            "device": getattr(self.model_data, "device_name", "cpu"),
            "segment_size": model_params["segment_size"],
            "overlap": model_params["overlap"],
            "batch_size": model_params["batch_size"],
        }
        if model_params["demucs_stems"] is not None:
            model_info["demucs_stems"] = model_params["demucs_stems"]

        report_data: Dict[str, Any] = {
            "session_id": self.session_id,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "system_info": system_info,
            "audio_info": audio_info,
            "model_info": model_info,
            "git_commit": git_commit,
            "python_version": python_version,
            "input_hash": input_hash,
            "summary": summary,
            "quality_metrics": quality_metrics,
            "runs": all_runs_data,
        }

        # Export JSON and CSV
        json_file = self.results_dir / f"{self.session_id}.json"
        csv_file = self.results_dir / "summary.csv"

        export_benchmark_json(report_data, json_file)
        export_benchmark_csv(csv_rows, csv_file)

        if verbose:
            print(f"\n{'='*70}")
            print(f" BENCHMARK SUMMARY")
            print(f"{'='*70}")
            print(f"Avg Time     : {summary['avg_total_time_sec']:.2f}s (Min: {summary['min_total_time_sec']:.2f}s, Max: {summary['max_total_time_sec']:.2f}s)")
            print(f"Speed Factor : {summary['avg_speed_factor_rt']:.2f}x real-time")
            print(f"Peak VRAM    : Torch: {summary['peak_torch_allocated_vram_mb']:.1f} MiB | Device: {summary['peak_device_vram_mb']:.1f} MiB")
            if quality_metrics is not None:
                mix_snr = quality_metrics.get("mix_consistency_snr_db")
                mix_snr_str = f"{mix_snr:.2f} dB" if mix_snr is not None else "N/A"
                print(f"Mix Consist. : {mix_snr_str}")
                if quality_metrics.get("reference_stems_evaluated"):
                    si_sdr = quality_metrics.get("mean_si_sdr_db")
                    sdr = quality_metrics.get("mean_sdr_db")
                    sir = quality_metrics.get("mean_sir_db")
                    sar = quality_metrics.get("mean_sar_db")
                    fmt_db = lambda v: f"{v:.2f} dB" if v is not None else "N/A"
                    print(
                        f"Ref Quality  : SI-SDR={fmt_db(si_sdr)} | SDR={fmt_db(sdr)} | "
                        f"SIR={fmt_db(sir)} | SAR={fmt_db(sar)} "
                        f"({', '.join(quality_metrics['reference_stems_evaluated'])})"
                    )
            print(f"JSON Report  : {json_file}")
            print(f"CSV Summary  : {csv_file}")
            print(f"{'='*70}\n")

        return report_data
