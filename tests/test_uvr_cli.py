"""Automated unit and regression tests for UVR CLI and Benchmarking suite."""

from __future__ import annotations

import contextlib
import csv
import io
import json
import math
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from gui_data.constants import (
    ALL_STEMS,
    BASS_STEM,
    DEFAULT,
    DEMUCS_2_SOURCE,
    DEMUCS_2_SOURCE_MAPPER,
    DEMUCS_4_SOURCE_LIST,
    DEMUCS_4_SOURCE_MAPPER,
    DEMUCS_6_SOURCE_LIST,
    DEMUCS_6_SOURCE_MAPPER,
    DEMUCS_ARCH_TYPE,
    DRUM_STEM,
    GUITAR_STEM,
    INST_STEM,
    MDX_ARCH_TYPE,
    MODEL_PRECISION_FP16,
    MODEL_PRECISION_FP32,
    OTHER_STEM,
    PIANO_STEM,
    PRIMARY_STEM,
    VOCAL_STEM,
)
from uvr_cli.cli import (
    build_parser,
    confirm_experimental_bf16,
    create_synthetic_audio,
    format_elapsed_time,
    handle_bench,
    handle_run,
    handle_smoke_test,
    normalize_backend_arg,
    normalize_cli_precision,
    normalize_demucs_stem_arg,
)
from uvr_cli.exporter import CSV_FIELDS, export_benchmark_csv, export_benchmark_json, sanitize_path
from uvr_cli.model_resolver import (
    HeadlessModelData,
    build_headless_model_data,
    list_available_models,
    parse_and_validate_device,
    resolve_model_file,
)
from uvr_cli.progress import InferenceProgressBar
from uvr_cli.runner import InferenceResult, get_existing_outputs, get_expected_stem_paths
from uvr_cli.telemetry import TelemetrySampler, collect_system_info, get_cpu_name


class BenchmarkCLITests(unittest.TestCase):
    """Test coverage for model resolution, telemetry, CLI parsing, quality metrics, and export."""

    def test_model_discovery_finds_installed_models(self):
        models = list_available_models("mdx")
        self.assertIsInstance(models, list)
        self.assertGreater(len(models), 0, "Should detect at least one installed MDX-Net UVR model")
        first = models[0]
        self.assertIn("name", first)
        self.assertIn("architecture", first)
        self.assertIn("path", first)
        self.assertEqual(first["architecture"], MDX_ARCH_TYPE)

    def test_model_resolution_and_headless_data(self):
        models = list_available_models("mdx")
        target = models[0]["name"]
        path, arch = resolve_model_file(target, backend="mdx")
        self.assertTrue(path.is_file())
        self.assertEqual(arch, MDX_ARCH_TYPE)

        model_data = build_headless_model_data(
            model_path=path,
            architecture=arch,
            precision=MODEL_PRECISION_FP16,
            device="cpu",
        )
        self.assertIsInstance(model_data, HeadlessModelData)
        self.assertEqual(model_data.process_method, arch)
        self.assertEqual(model_data.model_precision, MODEL_PRECISION_FP16)
        self.assertIsNotNone(model_data.model_hash)

        # Test custom parameters (overlap, segment_size, batch_size)
        model_data_custom = build_headless_model_data(
            model_path=path,
            architecture=arch,
            precision=MODEL_PRECISION_FP32,
            device="cuda:0",
            segment_size=4000,
            overlap=0.75,
            batch_size=2,
        )
        self.assertEqual(model_data_custom.overlap, 0.75)
        self.assertEqual(model_data_custom.overlap_mdx, 0.75)
        self.assertEqual(model_data_custom.mdx_segment_size, 4000)
        self.assertEqual(model_data_custom.segment_size, 4000)
        self.assertEqual(model_data_custom.mdx_batch_size, 2)
        self.assertEqual(model_data_custom.batch_size, 2)
        self.assertEqual(model_data_custom.device_name, "cuda:0")

    def test_device_selection_cuda_and_cpu(self):
        is_gpu, idx, ep = parse_and_validate_device("cuda:0")
        self.assertTrue(is_gpu)
        self.assertEqual(idx, "0")
        self.assertEqual(ep, "CUDAExecutionProvider")

        is_gpu, idx, ep = parse_and_validate_device("cpu")
        self.assertFalse(is_gpu)
        self.assertEqual(idx, "0")
        self.assertEqual(ep, "CPUExecutionProvider")

    def test_device_selection_trt_rtx(self):
        is_gpu, idx, ep = parse_and_validate_device("trt_rtx:0")
        self.assertTrue(is_gpu)
        self.assertEqual(idx, "0")
        self.assertEqual(ep, "NvTensorRTRTXExecutionProvider")

    def test_device_selection_invalid_rejected(self):
        with self.assertRaises(ValueError):
            parse_and_validate_device("vulkan:0")
        with self.assertRaises(ValueError):
            parse_and_validate_device("cuda:invalid")
        with self.assertRaises(ValueError):
            parse_and_validate_device("invalid")

    def test_telemetry_sampler_lifecycle(self):
        sampler = TelemetrySampler(device_index=0, interval_sec=0.05)
        sampler.start()
        # Brief pause to collect samples
        time.sleep(0.2)
        metrics = sampler.stop()

        self.assertIn("avg_process_cpu_percent", metrics)
        self.assertIn("peak_process_cpu_percent", metrics)
        self.assertIn("peak_process_ram_mb", metrics)
        self.assertIn("samples_count", metrics)
        self.assertGreaterEqual(metrics["samples_count"], 1)

    def test_system_info_collection(self):
        info = collect_system_info(device_index=0)
        self.assertIn("os", info)
        self.assertIn("cpu", info)
        self.assertIn("cpu_name", info)
        self.assertIn("system_ram_gb", info)
        self.assertIn("python_version", info)
        self.assertEqual(info["cpu"], info["cpu_name"])
        self.assertGreater(len(info["cpu_name"]), 0)

    def test_get_cpu_name(self):
        cpu_name = get_cpu_name()
        self.assertIsInstance(cpu_name, str)
        self.assertGreater(len(cpu_name), 0)

    def test_path_sanitization(self):
        raw_path = r"C:\Users\JohnDoe\AppData\Local\test.wav"
        sanitized = sanitize_path(raw_path)
        self.assertNotIn("JohnDoe", sanitized)
        self.assertIn("<user_dir>/", sanitized)

    def test_export_json_and_csv(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            json_file = temp_path / "test_session.json"
            csv_file = temp_path / "summary.csv"

            dummy_data = {
                "session_id": "test_123",
                "system_info": {"os": "TestOS"},
                "summary": {"avg_total_time_sec": 1.23},
            }
            export_benchmark_json(dummy_data, json_file)
            self.assertTrue(json_file.is_file())
            with json_file.open("r", encoding="utf-8") as f:
                loaded = json.load(f)
            self.assertEqual(loaded["session_id"], "test_123")

            dummy_rows = [{
                "session_id": "test_123",
                "timestamp_utc": "2026-09-06T00:00:00Z",
                "gpu_name": "TestGPU",
                "cpu_name": "TestCPU",
                "model_name": "test_model.onnx",
                "model_hash": "abc123hash",
                "backend": "MDX-Net",
                "precision": "Performance (FP16)",
                "device": "cuda:0",
                "segment_size": 256,
                "overlap": 0.25,
                "batch_size": 1,
                "audio_file": "sample.wav",
                "audio_duration_sec": 10.0,
                "round": "1",
                "total_time_sec": 2.5,
                "inference_time_sec": 2.5,
                "speed_factor_rt": 4.0,
                "peak_torch_vram_mb": 1024.0,
                "peak_device_vram_mb": 2048.0,
                "avg_gpu_util_percent": 85.0,
                "peak_gpu_util_percent": 95.0,
                "avg_cpu_util_percent": 50.0,
                "peak_process_ram_mb": 512.0,
                "mix_consistency_snr_db": 45.2,
                "mean_si_sdr_db": 12.5,
                "mean_sdr_db": 12.8,
                "mean_sir_db": 18.4,
                "mean_sar_db": 14.1,
                "git_commit": "abc1234deadbeef",
                "python_version": "3.11.0",
                "input_hash": "sha256_dummy_hash",
                "status": "COMPLETED",
            }]
            export_benchmark_csv(dummy_rows, csv_file)
            self.assertTrue(csv_file.is_file())
            with csv_file.open("r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                rows = list(reader)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["model_name"], "test_model.onnx")
            self.assertEqual(rows[0]["device"], "cuda:0")
            self.assertEqual(rows[0]["segment_size"], "256")
            self.assertEqual(rows[0]["overlap"], "0.25")
            self.assertEqual(rows[0]["batch_size"], "1")
            self.assertEqual(rows[0]["mix_consistency_snr_db"], "45.2")
            self.assertEqual(rows[0]["mean_si_sdr_db"], "12.5")
            self.assertEqual(rows[0]["git_commit"], "abc1234deadbeef")
            self.assertEqual(rows[0]["python_version"], "3.11.0")
            self.assertEqual(rows[0]["input_hash"], "sha256_dummy_hash")

    def test_cli_argument_parsing(self):
        parser = build_parser()

        # Test 'list-models'
        args_list = parser.parse_args(["list-models", "-b", "mdx"])
        self.assertEqual(args_list.command, "list-models")
        self.assertEqual(args_list.backend, MDX_ARCH_TYPE)

        # Test 'run'
        args_run = parser.parse_args([
            "run",
            "--backend", "mdx",
            "--audio", "test.wav",
            "--model", "UVR-MDX-NET-Inst_HQ_4.onnx",
            "--precision", "fp16",
            "--device", "cuda:0",
        ])
        self.assertEqual(args_run.command, "run")
        self.assertEqual(args_run.backend, MDX_ARCH_TYPE)
        self.assertEqual(args_run.precision, "fp16")

        # Test 'bench'
        args_bench = parser.parse_args([
            "bench",
            "-b", "mdx",
            "--audio", "test.wav",
            "--model", "UVR-MDX-NET-Inst_HQ_4.onnx",
            "--rounds", "3",
            "--warmup", "1",
            "--segment-size", "4000",
            "--overlap", "0.75",
            "--batch-size", "2",
            "--reference-dir", "refs/track",
        ])
        self.assertEqual(args_bench.command, "bench")
        self.assertEqual(args_bench.backend, MDX_ARCH_TYPE)
        self.assertEqual(args_bench.rounds, 3)
        self.assertEqual(args_bench.warmup, 1)
        self.assertEqual(args_bench.segment_size, "4000")
        self.assertEqual(args_bench.overlap, 0.75)
        self.assertEqual(args_bench.batch_size, 2)
        self.assertEqual(args_bench.reference_dir, "refs/track")

        # Test 'run' with --overwrite and -y
        args_run_ow = parser.parse_args([
            "run",
            "-b", "mdx",
            "--audio", "test.wav",
            "--model", "UVR-MDX-NET-Inst_HQ_4.onnx",
            "--overwrite",
        ])
        self.assertTrue(args_run_ow.overwrite)

        args_run_y = parser.parse_args([
            "run",
            "-b", "mdx",
            "-a", "test.wav",
            "-m", "UVR-MDX-NET-Inst_HQ_4.onnx",
            "-y",
        ])
        self.assertTrue(args_run_y.overwrite)

        # Test 'smoke-test' with demucs and --stems
        args_smoke = parser.parse_args([
            "smoke-test",
            "-b", "demucs",
            "--stems", "vocal",
            "--device", "cpu",
        ])
        self.assertEqual(args_smoke.command, "smoke-test")
        self.assertEqual(args_smoke.backend, DEMUCS_ARCH_TYPE)
        self.assertEqual(args_smoke.stems, "vocal")

    def test_backend_argument_mandatory_and_aliases(self):
        """Verify omitting -b fails across all 4 subcommands and aliases normalize cleanly."""
        parser = build_parser()

        missing_backend_invocations = [
            ["list-models"],
            ["run", "-a", "test.wav", "-m", "htdemucs.onnx"],
            ["bench", "-a", "test.wav", "-m", "htdemucs.onnx"],
            ["smoke-test", "--device", "cpu"],
        ]
        for argv in missing_backend_invocations:
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    parser.parse_args(argv)
            self.assertNotEqual(ctx.exception.code, 0, f"Expected parser failure for {argv}")

        # Invalid backend rejected by parser
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                parser.parse_args(["list-models", "-b", "vr"])

        # Direct normalization checks (None/empty/invalid disallowed)
        for bad_val in (None, "", "   ", "vr", "unknown"):
            with self.assertRaises(ValueError):
                normalize_backend_arg(bad_val)  # type: ignore[arg-type]

        for alias in ("mdx", "MDX", "mdx-net", "mdxnet", "MDX-Net"):
            self.assertEqual(normalize_backend_arg(alias), MDX_ARCH_TYPE)
            parsed = parser.parse_args(["list-models", "-b", alias])
            self.assertEqual(parsed.backend, MDX_ARCH_TYPE)

        for alias in ("demucs", "DEMUCS", "Demucs"):
            self.assertEqual(normalize_backend_arg(alias), DEMUCS_ARCH_TYPE)
            parsed = parser.parse_args(["list-models", "-b", alias])
            self.assertEqual(parsed.backend, DEMUCS_ARCH_TYPE)

    def test_demucs_stems_argument_parsing_and_validation(self):
        """Verify --stems aliases, model-specific stem validation, and rejection on MDX."""
        expected_aliases = {
            None: ALL_STEMS,
            "": ALL_STEMS,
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
        for raw, canonical in expected_aliases.items():
            self.assertEqual(normalize_demucs_stem_arg(raw), canonical)

        with self.assertRaises(ValueError):
            normalize_demucs_stem_arg("brass")

        # Reject 'guitar' on 4-stem htdemucs.onnx
        htdemucs_path, arch = resolve_model_file("htdemucs.onnx", backend="demucs")
        self.assertEqual(arch, DEMUCS_ARCH_TYPE)
        with self.assertRaises(ValueError):
            build_headless_model_data(
                model_path=htdemucs_path,
                architecture=DEMUCS_ARCH_TYPE,
                precision="fp32",
                device="cpu",
                demucs_stems="guitar",
            )

        # Reject --stems when passed together with -b mdx across run, bench, and smoke-test
        parser = build_parser()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            args_run = parser.parse_args(["run", "-b", "mdx", "-a", "test.wav", "-m", "dummy.onnx", "--stems", "vocal"])
            self.assertEqual(handle_run(args_run), 1)
            args_bench = parser.parse_args(["bench", "-b", "mdx", "-a", "test.wav", "-m", "dummy.onnx", "-s", "drums"])
            self.assertEqual(handle_bench(args_bench), 1)
            args_smoke = parser.parse_args(["smoke-test", "-b", "mdx", "--stems", "vocal", "--device", "cpu"])
            self.assertEqual(handle_smoke_test(args_smoke), 1)
        self.assertIn("only supported for the 'demucs' backend", buf.getvalue())

    def test_bf16_temporarily_disabled_and_manual_opt_in_confirmation(self):
        """Verify BF16 is commented out, rejected by default, and gated behind opt-in + confirmation."""
        pkg_dir = Path(__file__).resolve().parent.parent / "uvr_cli"
        cli_src = (pkg_dir / "cli.py").read_text(encoding="utf-8")
        resolver_src = (pkg_dir / "model_resolver.py").read_text(encoding="utf-8")

        self.assertIn('# "bf16": MODEL_PRECISION_BF16,', cli_src)
        self.assertIn("# MODEL_PRECISION_BF16,", cli_src)
        self.assertIn("# MODEL_PRECISION_BF16,", resolver_src)
        self.assertIn('# elif clean_prec in ("bf16",):', resolver_src)

        # Default rejection in normalize_cli_precision and build_headless_model_data
        with self.assertRaises(ValueError):
            normalize_cli_precision("bf16")
        with self.assertRaises(ValueError):
            normalize_cli_precision("Balanced (BF16)")

        mdx_models = list_available_models("mdx")
        mdx_path = Path(mdx_models[0]["path"])
        with self.assertRaises(ValueError):
            build_headless_model_data(
                model_path=mdx_path,
                architecture=MDX_ARCH_TYPE,
                precision="bf16",
                device="cpu",
            )
        with self.assertRaises(ValueError):
            build_headless_model_data(
                model_path=mdx_path,
                architecture=MDX_ARCH_TYPE,
                precision="Balanced (BF16)",
                device="cpu",
            )

        # Confirmation gate checks
        with contextlib.redirect_stdout(io.StringIO()):
            # Without --enable-experimental-bf16, always False
            self.assertFalse(confirm_experimental_bf16(enable_flag=False, confirm_flag=True))

            # Non-interactive (non-TTY) without --confirm-experimental-bf16 -> False
            with mock.patch("sys.stdin.isatty", return_value=False):
                self.assertFalse(confirm_experimental_bf16(enable_flag=True, confirm_flag=False))

            # Interactive TTY with wrong confirmation text -> False
            with mock.patch("sys.stdin.isatty", return_value=True), mock.patch("builtins.input", return_value="yes"):
                self.assertFalse(confirm_experimental_bf16(enable_flag=True, confirm_flag=False))

            # Interactive TTY with exact confirmation phrase -> True
            with mock.patch("sys.stdin.isatty", return_value=True), mock.patch("builtins.input", return_value="I UNDERSTAND"):
                self.assertTrue(confirm_experimental_bf16(enable_flag=True, confirm_flag=False))

            # Explicit non-interactive opt-in + confirmation -> True
            self.assertTrue(confirm_experimental_bf16(enable_flag=True, confirm_flag=True))

        # Succeeds only when allow_experimental_bf16=True
        self.assertEqual(normalize_cli_precision("bf16", allow_experimental_bf16=True), "Balanced (BF16)")
        bf16_data = build_headless_model_data(
            model_path=mdx_path,
            architecture=MDX_ARCH_TYPE,
            precision="bf16",
            device="cpu",
            allow_experimental_bf16=True,
        )
        self.assertEqual(bf16_data.model_precision, "Balanced (BF16)")

        # CLI handle_run rejects --precision bf16 without opt-in flags
        parser = build_parser()
        args_bf16_blocked = parser.parse_args([
            "run", "-b", "mdx", "-a", "test.wav", "-m", mdx_models[0]["name"], "-p", "bf16", "--device", "cpu",
        ])
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(handle_run(args_bf16_blocked), 1)
        self.assertIn("temporarily disabled", out.getvalue())

    def test_model_discovery_with_mandatory_backend(self):
        """Verify mandatory backend discovery for Demucs (monolithic ONNX only) and MDX."""
        with self.assertRaises(ValueError):
            list_available_models(None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            list_available_models("")

        demucs_models = list_available_models("demucs")
        self.assertGreater(len(demucs_models), 0, "Should discover installed Demucs ONNX models")
        demucs_names = [m["name"] for m in demucs_models]
        self.assertIn("htdemucs.onnx", demucs_names)
        self.assertNotIn("htdemucs_ft.yaml", demucs_names)
        self.assertNotIn("htdemucs.yaml", demucs_names)
        self.assertEqual(len(demucs_names), len(set(demucs_names)), "Must not emit duplicate Demucs entries")
        for m in demucs_models:
            self.assertEqual(m["architecture"], DEMUCS_ARCH_TYPE)
            self.assertEqual(m["format"], ".onnx")
            self.assertFalse(m["name"].endswith(".th"))
            self.assertFalse(m["name"].endswith(".yaml"))

        mdx_models = list_available_models("mdx")
        self.assertGreater(len(mdx_models), 0)
        for m in mdx_models:
            self.assertEqual(m["architecture"], MDX_ARCH_TYPE)
            self.assertEqual(m["format"], ".onnx")

    def test_demucs_model_resolution(self):
        """Verify Demucs resolution for .onnx, bare stem, backed .yaml, and orphan .yaml rejection."""
        with self.assertRaises(ValueError):
            resolve_model_file("htdemucs.onnx", None)  # type: ignore[arg-type]

        path_onnx, arch_onnx = resolve_model_file("htdemucs.onnx", backend="demucs")
        self.assertEqual(arch_onnx, DEMUCS_ARCH_TYPE)
        self.assertTrue(path_onnx.is_file())
        self.assertEqual(path_onnx.name, "htdemucs.onnx")

        path_stem, arch_stem = resolve_model_file("htdemucs", backend="demucs")
        self.assertEqual(arch_stem, DEMUCS_ARCH_TYPE)
        self.assertEqual(path_stem, path_onnx)

        path_yaml, arch_yaml = resolve_model_file("htdemucs.yaml", backend="demucs")
        self.assertEqual(arch_yaml, DEMUCS_ARCH_TYPE)
        self.assertEqual(path_yaml, path_onnx)

        # Orphan YAML (no htdemucs_ft.onnx on disk) must raise FileNotFoundError
        with self.assertRaises(FileNotFoundError) as ctx:
            resolve_model_file("htdemucs_ft.yaml", backend="demucs")
        self.assertIn("v3_v4_repo", str(ctx.exception))

        # Backend isolation: Demucs model cannot resolve under MDX backend
        with self.assertRaises(FileNotFoundError):
            resolve_model_file("htdemucs.onnx", backend="mdx")

    def test_demucs_headless_model_data_stems_and_precision(self):
        """Verify 4/6/2-stem layouts, single-stem mapping, segment parsing, and FP16->FP32 alignment."""
        htdemucs_path, _ = resolve_model_file("htdemucs.onnx", backend="demucs")

        # 4-stem default ALL_STEMS + automatic FP16 -> FP32 normalization
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            md_4 = build_headless_model_data(
                model_path=htdemucs_path,
                architecture=DEMUCS_ARCH_TYPE,
                precision=MODEL_PRECISION_FP16,
                device="cpu",
            )
        self.assertEqual(md_4.process_method, DEMUCS_ARCH_TYPE)
        self.assertEqual(md_4.demucs_stem_count, 4)
        self.assertEqual(md_4.demucs_stems, ALL_STEMS)
        self.assertEqual(md_4.primary_stem, PRIMARY_STEM)
        self.assertEqual(md_4.segment, DEFAULT)
        self.assertEqual(md_4.overlap, 0.25)
        self.assertEqual(md_4.shifts, 0)
        self.assertEqual(md_4.batch_size, 1)
        self.assertEqual(md_4.model_precision, MODEL_PRECISION_FP32)
        self.assertIn("[PRECISION]", buf.getvalue())

        # Single-stem --stems vocal and --stems drums
        md_vocal = build_headless_model_data(
            model_path=htdemucs_path,
            architecture=DEMUCS_ARCH_TYPE,
            precision=MODEL_PRECISION_FP32,
            device="cpu",
            demucs_stems="vocal",
        )
        self.assertEqual(md_vocal.demucs_stems, VOCAL_STEM)
        self.assertEqual(md_vocal.primary_stem, VOCAL_STEM)
        self.assertEqual(md_vocal.secondary_stem, INST_STEM)

        md_drums = build_headless_model_data(
            model_path=htdemucs_path,
            architecture=DEMUCS_ARCH_TYPE,
            precision=MODEL_PRECISION_FP32,
            device="cpu",
            demucs_stems="drums",
        )
        self.assertEqual(md_drums.demucs_stems, DRUM_STEM)
        self.assertEqual(md_drums.primary_stem, DRUM_STEM)
        self.assertEqual(md_drums.secondary_stem, "No Drums")

        # Demucs pad-and-crop segment mapping: float seconds, sample count, and Default
        self.assertEqual(
            build_headless_model_data(htdemucs_path, DEMUCS_ARCH_TYPE, "fp32", "cpu", segment_size="4").segment,
            "4",
        )
        self.assertEqual(
            build_headless_model_data(htdemucs_path, DEMUCS_ARCH_TYPE, "fp32", "cpu", segment_size="7.8").segment,
            "7.8",
        )
        self.assertEqual(
            build_headless_model_data(htdemucs_path, DEMUCS_ARCH_TYPE, "fp32", "cpu", segment_size="343980").segment,
            343980,
        )
        self.assertEqual(
            build_headless_model_data(htdemucs_path, DEMUCS_ARCH_TYPE, "fp32", "cpu", segment_size="Default").segment,
            DEFAULT,
        )
        for bad_seg in ("-1", "0", "not_a_number"):
            with self.assertRaises(ValueError):
                build_headless_model_data(htdemucs_path, DEMUCS_ARCH_TYPE, "fp32", "cpu", segment_size=bad_seg)

        # Invalid MDX segment values rejected
        mdx_path = Path(list_available_models("mdx")[0]["path"])
        for bad_mdx_seg in ("7.8", "Default", "0", "-10"):
            with self.assertRaises(ValueError):
                build_headless_model_data(mdx_path, MDX_ARCH_TYPE, "fp32", "cpu", segment_size=bad_mdx_seg)

        # 6-stem (htdemucs_6s) and 2-stem (UVR_Model) layouts
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            mock_6s = tmp_path / "htdemucs_6s.onnx"
            mock_6s.write_bytes(b"mock6s")
            md_6 = build_headless_model_data(
                model_path=mock_6s,
                architecture=DEMUCS_ARCH_TYPE,
                precision="fp32",
                device="cpu",
                demucs_stems="guitar",
            )
            self.assertEqual(md_6.demucs_stem_count, 6)
            self.assertEqual(md_6.demucs_stems, GUITAR_STEM)
            self.assertEqual(md_6.primary_stem, GUITAR_STEM)
            self.assertEqual(md_6.secondary_stem, "No Guitar")

            mock_2s = tmp_path / "UVR_Model_demo.onnx"
            mock_2s.write_bytes(b"mock2s")
            md_2 = build_headless_model_data(
                model_path=mock_2s,
                architecture=DEMUCS_ARCH_TYPE,
                precision="fp32",
                device="cpu",
                demucs_stems="inst",
            )
            self.assertEqual(md_2.demucs_stem_count, 2)
            self.assertEqual(md_2.demucs_stems, INST_STEM)
            self.assertEqual(md_2.primary_stem, INST_STEM)
            self.assertEqual(md_2.secondary_stem, VOCAL_STEM)

    def test_demucs_expected_stem_paths_all_and_single_stem(self):
        """Verify get_expected_stem_paths() handles 4/6/2-stem ALL_STEMS and single-stem Demucs."""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            audio = temp_path / "song.wav"
            audio.touch()

            # 4-stem ALL_STEMS with is_4_stem_ensemble=False
            md_4_all = HeadlessModelData(
                process_method=DEMUCS_ARCH_TYPE,
                is_4_stem_ensemble=False,
                demucs_stems=ALL_STEMS,
                demucs_source_list=list(DEMUCS_4_SOURCE_LIST),
                demucs_source_map=dict(DEMUCS_4_SOURCE_MAPPER),
            )
            names_4 = {p.name for p in get_expected_stem_paths(md_4_all, audio, temp_path)}
            self.assertEqual(
                names_4,
                {"song_(Bass).wav", "song_(Drums).wav", "song_(Other).wav", "song_(Vocals).wav"},
            )

            # 6-stem ALL_STEMS
            md_6_all = HeadlessModelData(
                process_method=DEMUCS_ARCH_TYPE,
                is_4_stem_ensemble=False,
                demucs_stems=ALL_STEMS,
                demucs_source_list=list(DEMUCS_6_SOURCE_LIST),
                demucs_source_map=dict(DEMUCS_6_SOURCE_MAPPER),
            )
            names_6 = {p.name for p in get_expected_stem_paths(md_6_all, audio, temp_path)}
            self.assertEqual(
                names_6,
                {
                    "song_(Bass).wav",
                    "song_(Drums).wav",
                    "song_(Other).wav",
                    "song_(Vocals).wav",
                    "song_(Guitar).wav",
                    "song_(Piano).wav",
                },
            )

            # 2-stem ALL_STEMS
            md_2_all = HeadlessModelData(
                process_method=DEMUCS_ARCH_TYPE,
                is_4_stem_ensemble=False,
                demucs_stems=ALL_STEMS,
                demucs_source_list=list(DEMUCS_2_SOURCE),
                demucs_source_map=dict(DEMUCS_2_SOURCE_MAPPER),
            )
            names_2 = {p.name for p in get_expected_stem_paths(md_2_all, audio, temp_path)}
            self.assertEqual(names_2, {"song_(Instrumental).wav", "song_(Vocals).wav"})

            # Single-stem --stems vocal
            md_vocal = HeadlessModelData(
                process_method=DEMUCS_ARCH_TYPE,
                is_4_stem_ensemble=False,
                demucs_stems=VOCAL_STEM,
                primary_stem=VOCAL_STEM,
                secondary_stem=INST_STEM,
                demucs_source_list=list(DEMUCS_4_SOURCE_LIST),
                demucs_source_map=dict(DEMUCS_4_SOURCE_MAPPER),
            )
            names_vocal = {p.name for p in get_expected_stem_paths(md_vocal, audio, temp_path)}
            self.assertEqual(names_vocal, {"song_(Vocals).wav", "song_(Instrumental).wav"})

            # Single-stem --stems drums
            md_drums = HeadlessModelData(
                process_method=DEMUCS_ARCH_TYPE,
                is_4_stem_ensemble=False,
                demucs_stems=DRUM_STEM,
                primary_stem=DRUM_STEM,
                secondary_stem="No Drums",
                demucs_source_list=list(DEMUCS_4_SOURCE_LIST),
                demucs_source_map=dict(DEMUCS_4_SOURCE_MAPPER),
            )
            names_drums = {p.name for p in get_expected_stem_paths(md_drums, audio, temp_path)}
            self.assertEqual(names_drums, {"song_(Drums).wav", "song_(No Drums).wav"})

    def test_audio_quality_metrics_calculation_and_csv_schema_migration(self):
        """Verify DSP metrics math, BenchmarkEngine Demucs/quality export, and CSV header migration."""
        import numpy as np
        import soundfile as sf

        from uvr_cli.engine import BenchmarkEngine
        from uvr_cli.quality_metrics import (
            compute_bss_sir_sar_db,
            compute_mix_consistency_snr_db,
            compute_sdr_db,
            compute_si_sdr_db,
            compute_signal_health,
        )

        # Build strictly orthogonal synthetic stereo signals (integer cycles over 1 second)
        sr = 8000
        t = np.arange(sr, dtype=np.float64) / sr
        s1_mono = 0.4 * np.sin(2.0 * np.pi * 200.0 * t)
        s2_mono = 0.4 * np.sin(2.0 * np.pi * 500.0 * t)
        art_mono = 0.4 * np.sin(2.0 * np.pi * 1100.0 * t)
        s1 = np.column_stack((s1_mono, s1_mono))
        s2 = np.column_stack((s2_mono, s2_mono))
        art = np.column_stack((art_mono, art_mono))

        # 1. Exact reconstruction -> very high dB
        self.assertGreater(compute_si_sdr_db(s1, s1), 60.0)
        self.assertGreater(compute_sdr_db(s1, s1), 60.0)
        exact_sir, exact_sar = compute_bss_sir_sar_db(s1, s1, [s1, s2])
        self.assertIsNotNone(exact_sir)
        self.assertGreater(exact_sir, 60.0)
        self.assertGreater(exact_sar, 60.0)
        mix_exact_snr = compute_mix_consistency_snr_db(s1 + s2, [s1, s2])
        self.assertIsNotNone(mix_exact_snr)
        self.assertGreater(mix_exact_snr, 60.0)

        # 2. Known interference: est = s1 + 0.1 * s2 -> SIR ~ 20 dB, SDR ~ 20 dB, SAR > 60 dB
        est_interf = s1 + 0.1 * s2
        sir_interf, sar_interf = compute_bss_sir_sar_db(est_interf, s1, [s1, s2])
        self.assertIsNotNone(sir_interf)
        self.assertAlmostEqual(sir_interf, 20.0, delta=0.5)
        self.assertAlmostEqual(compute_sdr_db(est_interf, s1), 20.0, delta=0.5)
        self.assertGreater(sar_interf, 60.0)

        # 3. Known artifact outside reference subspace: est = s1 + 0.1 * art -> SIR > 60 dB, SAR ~ 20 dB
        est_art = s1 + 0.1 * art
        sir_art, sar_art = compute_bss_sir_sar_db(est_art, s1, [s1, s2])
        self.assertIsNotNone(sir_art)
        self.assertGreater(sir_art, 60.0)
        self.assertAlmostEqual(sar_art, 20.0, delta=0.5)

        # 4. Single reference stem -> SIR is None, SAR is finite
        sir_single, sar_single = compute_bss_sir_sar_db(est_art, s1, [s1])
        self.assertIsNone(sir_single)
        self.assertAlmostEqual(sar_single, 20.0, delta=0.5)

        # 5. Silent stem safety guards -> finite values, no NaN/Inf
        zeros = np.zeros_like(s1)
        for val in (
            compute_si_sdr_db(zeros, zeros),
            compute_si_sdr_db(s1, zeros),
            compute_sdr_db(zeros, zeros),
            compute_bss_sir_sar_db(zeros, zeros, [zeros, s2])[0],
            compute_bss_sir_sar_db(zeros, zeros, [zeros, s2])[1],
        ):
            self.assertIsNotNone(val)
            self.assertTrue(math.isfinite(val))
        zero_health = compute_signal_health(zeros)
        self.assertTrue(zero_health["is_finite"])
        self.assertEqual(zero_health["clipping_ratio"], 0.0)

        # 6. BenchmarkEngine integration with Demucs metadata + quality metrics export
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            audio_file = tmp_path / "mix.wav"
            ref_dir = tmp_path / "refs"
            ref_dir.mkdir()
            results_dir = tmp_path / "results"

            mix_sig = (s1 + s2).astype(np.float32)
            sf.write(str(audio_file), mix_sig, sr)
            sf.write(str(ref_dir / "vocals.wav"), s1.astype(np.float32), sr)
            sf.write(str(ref_dir / "drums.wav"), s2.astype(np.float32), sr)

            htdemucs_path, _ = resolve_model_file("htdemucs.onnx", backend="demucs")
            with contextlib.redirect_stdout(io.StringIO()):
                demucs_data = build_headless_model_data(
                    model_path=htdemucs_path,
                    architecture=DEMUCS_ARCH_TYPE,
                    precision="fp16",
                    device="cpu",
                    segment_size="4",
                    overlap=0.5,
                )

            def fake_execute_inference(model_data, audio_path, export_dir, **kwargs):
                out_dir = Path(export_dir)
                out_v = out_dir / f"{Path(audio_path).stem}_(Vocals).wav"
                out_d = out_dir / f"{Path(audio_path).stem}_(Drums).wav"
                sf.write(str(out_v), s1.astype(np.float32), sr)
                sf.write(str(out_d), s2.astype(np.float32), sr)
                return InferenceResult([out_v, out_d], True, inference_time=0.1234)

            with mock.patch("uvr_cli.engine.execute_inference", side_effect=fake_execute_inference):
                engine = BenchmarkEngine(
                    model_data=demucs_data,
                    audio_path=audio_file,
                    results_dir=results_dir,
                    rounds=1,
                    warmup=0,
                    device_index=0,
                    reference_dir=ref_dir,
                )
                report = engine.run(verbose=False)

            self.assertEqual(report["model_info"]["backend"], DEMUCS_ARCH_TYPE)
            self.assertEqual(report["model_info"]["precision"], MODEL_PRECISION_FP32)
            self.assertEqual(report["model_info"]["segment_size"], "4")
            self.assertEqual(report["model_info"]["overlap"], 0.5)
            self.assertEqual(report["model_info"]["batch_size"], 1)
            self.assertEqual(report["model_info"]["demucs_stems"], ALL_STEMS)
            self.assertEqual(report["runs"][0]["total_time_sec"], 0.1234)

            qm = report["quality_metrics"]
            self.assertIsNotNone(qm)
            self.assertGreater(qm["mix_consistency_snr_db"], 60.0)
            self.assertGreater(qm["mean_si_sdr_db"], 60.0)
            self.assertGreater(qm["mean_sdr_db"], 60.0)
            self.assertGreater(qm["mean_sir_db"], 60.0)
            self.assertGreater(qm["mean_sar_db"], 60.0)
            self.assertEqual(report["summary"]["quality_metrics"]["mean_si_sdr_db"], qm["mean_si_sdr_db"])

            csv_path = results_dir / "summary.csv"
            with csv_path.open("r", encoding="utf-8") as cf:
                csv_rows = list(csv.DictReader(cf))
            self.assertEqual(len(csv_rows), 1)
            self.assertEqual(csv_rows[0]["segment_size"], "4")
            self.assertEqual(csv_rows[0]["precision"], MODEL_PRECISION_FP32)
            self.assertGreater(float(csv_rows[0]["mix_consistency_snr_db"]), 60.0)
            self.assertGreater(float(csv_rows[0]["mean_si_sdr_db"]), 60.0)

        # 7. CSV schema migration: older 28-column summary.csv upgraded in place without shifting rows
        with tempfile.TemporaryDirectory() as tmpdir:
            legacy_csv = Path(tmpdir) / "summary.csv"
            legacy_fields = [
                f for f in CSV_FIELDS
                if f not in (
                    "mix_consistency_snr_db",
                    "mean_si_sdr_db",
                    "mean_sdr_db",
                    "mean_sir_db",
                    "mean_sar_db",
                )
            ]
            with legacy_csv.open("w", newline="", encoding="utf-8") as wf:
                writer = csv.DictWriter(wf, fieldnames=legacy_fields)
                writer.writeheader()
                writer.writerow({
                    "session_id": "legacy_001",
                    "timestamp_utc": "2026-01-01T00:00:00Z",
                    "gpu_name": "LegacyGPU",
                    "cpu_name": "LegacyCPU",
                    "model_name": "Kim_Inst.onnx",
                    "model_hash": "legacyhash",
                    "backend": "MDX-Net",
                    "precision": "Performance (FP16)",
                    "device": "cuda:0",
                    "segment_size": "256",
                    "overlap": "0.25",
                    "batch_size": "1",
                    "audio_file": "old.wav",
                    "audio_duration_sec": "10.0",
                    "round": "1",
                    "total_time_sec": "1.5",
                    "inference_time_sec": "1.5",
                    "speed_factor_rt": "6.67",
                    "peak_torch_vram_mb": "512.0",
                    "peak_device_vram_mb": "1024.0",
                    "avg_gpu_util_percent": "70.0",
                    "peak_gpu_util_percent": "90.0",
                    "avg_cpu_util_percent": "25.0",
                    "peak_process_ram_mb": "300.0",
                    "git_commit": "oldcommitsha",
                    "python_version": "3.11.0",
                    "input_hash": "oldinputsha",
                    "status": "COMPLETED",
                })

            export_benchmark_csv([{
                "session_id": "new_002",
                "model_name": "htdemucs.onnx",
                "backend": "Demucs",
                "precision": "Ultra Quality (FP32)",
                "segment_size": "Default",
                "mix_consistency_snr_db": 42.5,
                "mean_si_sdr_db": 11.2,
                "mean_sdr_db": 11.4,
                "mean_sir_db": 18.0,
                "mean_sar_db": 12.9,
                "git_commit": "newcommitsha",
                "python_version": "3.11.0",
                "input_hash": "newinputsha",
                "status": "COMPLETED",
            }], legacy_csv)

            with legacy_csv.open("r", encoding="utf-8") as rf:
                reader = csv.DictReader(rf)
                self.assertEqual(reader.fieldnames, CSV_FIELDS)
                migrated_rows = list(reader)

            self.assertEqual(len(migrated_rows), 2)
            # Legacy row preserved without any column shift
            self.assertEqual(migrated_rows[0]["session_id"], "legacy_001")
            self.assertEqual(migrated_rows[0]["mix_consistency_snr_db"], "")
            self.assertEqual(migrated_rows[0]["mean_si_sdr_db"], "")
            self.assertEqual(migrated_rows[0]["git_commit"], "oldcommitsha")
            self.assertEqual(migrated_rows[0]["python_version"], "3.11.0")
            self.assertEqual(migrated_rows[0]["input_hash"], "oldinputsha")
            self.assertEqual(migrated_rows[0]["status"], "COMPLETED")
            # Newly appended row populated cleanly
            self.assertEqual(migrated_rows[1]["session_id"], "new_002")
            self.assertEqual(migrated_rows[1]["mix_consistency_snr_db"], "42.5")
            self.assertEqual(migrated_rows[1]["mean_si_sdr_db"], "11.2")
            self.assertEqual(migrated_rows[1]["status"], "COMPLETED")

    def test_expected_stem_paths_and_existing_outputs(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            dummy_audio = temp_path / "song.wav"
            dummy_audio.touch()

            model_data = HeadlessModelData(
                primary_stem="Instrumental",
                secondary_stem="Vocals",
            )

            expected = get_expected_stem_paths(model_data, dummy_audio, temp_path)
            expected_names = [p.name for p in expected]
            self.assertIn("song_(Instrumental).wav", expected_names)
            self.assertIn("song_(Vocals).wav", expected_names)

            # Initially no files exist
            existing = get_existing_outputs(model_data, dummy_audio, temp_path)
            self.assertEqual(len(existing), 0)

            # Create one stem
            stem1 = temp_path / "song_(Instrumental).wav"
            stem1.touch()

            existing = get_existing_outputs(model_data, dummy_audio, temp_path)
            self.assertEqual(len(existing), 1)
            self.assertEqual(existing[0].name, "song_(Instrumental).wav")

    def test_synthetic_audio_creation(self):
        audio_path = create_synthetic_audio(duration_sec=1.0, samplerate=44100)
        try:
            self.assertTrue(audio_path.is_file())
            self.assertGreater(audio_path.stat().st_size, 1000)
        finally:
            if audio_path.is_file():
                audio_path.unlink()
            if audio_path.parent.is_dir():
                audio_path.parent.rmdir()

    def test_progress_bar_renders_block_style_and_fallback(self):
        # Unicode block mode
        buf_unicode = io.StringIO()
        bar_uni = InferenceProgressBar(stream=buf_unicode, bar_width=10, ascii_only=False)
        bar_uni.update(step=0.1, inference_iterations=0.4, current_chunk=5, total_chunks=10)
        content_uni = buf_unicode.getvalue()
        self.assertIn("5/10 chunks (50.0%)", content_uni)
        # Should contain full blocks
        self.assertTrue("█" in content_uni or "#" in content_uni)

        # ASCII fallback mode
        buf_ascii = io.StringIO()
        bar_ascii = InferenceProgressBar(stream=buf_ascii, bar_width=10, ascii_only=True)
        bar_ascii.update(step=0.1, inference_iterations=0.4, current_chunk=5, total_chunks=10)
        content_ascii = buf_ascii.getvalue()
        self.assertIn("[#####-----]", content_ascii)
        self.assertIn("5/10 chunks (50.0%)", content_ascii)

    def test_progress_bar_speed_and_eta_calculation(self):
        buf = io.StringIO()
        bar = InferenceProgressBar(stream=buf, bar_width=10, ascii_only=True)

        # Chunk 1: speed might not be established yet or ETA --:--
        bar.update(step=0.1, inference_iterations=0.08, current_chunk=1, total_chunks=10)
        content1 = buf.getvalue()
        self.assertIn("1/10 chunks (10.0%)", content1)

        # Simulate time passing for subsequent chunks
        time.sleep(0.06)
        bar.update(step=0.1, inference_iterations=0.40, current_chunk=5, total_chunks=10)
        content2 = buf.getvalue()
        self.assertIn("5/10 chunks (50.0%)", content2)
        self.assertIn("chunks/s", content2)
        self.assertIn("ETA:", content2)

    def test_progress_bar_in_place_updates_and_no_newline_spam(self):
        buf = io.StringIO()
        bar = InferenceProgressBar(stream=buf, bar_width=10, ascii_only=True)

        for i in range(1, 5):
            bar.update(step=0.1, inference_iterations=0.2 * i, current_chunk=i, total_chunks=5)

        output = buf.getvalue()
        # All in-progress updates must start with \r carriage returns
        self.assertIn("\r", output)
        # Should not have finished with newline yet before reaching final chunk
        self.assertFalse(output.endswith("\n"))

        # Reach final chunk (5/5)
        bar.update(step=0.1, inference_iterations=0.8, current_chunk=5, total_chunks=5)
        final_output = buf.getvalue()
        # Must conclude with a single newline when finished
        self.assertTrue(final_output.endswith("\n"))

    def test_progress_bar_write_message_interleaving(self):
        buf = io.StringIO()
        bar = InferenceProgressBar(stream=buf, bar_width=10, ascii_only=True)
        bar.update(step=0.1, inference_iterations=0.2, current_chunk=1, total_chunks=4)

        # Interleave a console message - write_message closes the bar first
        bar.write_message("[UVR Core] Intermediate notice")
        output = buf.getvalue()
        self.assertIn("[UVR Core] Intermediate notice\n", output)
        # Bar should be closed after write_message
        self.assertTrue(bar._closed)

    def test_format_elapsed_time(self):
        # Under 60 seconds
        self.assertEqual(format_elapsed_time(0.0), "0.00s")
        self.assertEqual(format_elapsed_time(3.42), "3.42s")
        self.assertEqual(format_elapsed_time(59.99), "59.99s")
        # 60 seconds and above
        self.assertEqual(format_elapsed_time(60.0), "1m 0.00s")
        self.assertEqual(format_elapsed_time(72.38), "1m 12.38s")
        self.assertEqual(format_elapsed_time(125.5), "2m 5.50s")
        self.assertEqual(format_elapsed_time(3661.12), "61m 1.12s")

    def test_cli_startup_isolation_does_not_load_heavy_backends(self):
        """Verify that importing cli/model_resolver and building parser does not load heavy backends."""
        import subprocess
        import sys

        code = (
            "import sys; "
            "import uvr_cli.cli; "
            "import uvr_cli.model_resolver; "
            "parser = uvr_cli.cli.build_parser(); "
            "loaded = set(sys.modules.keys()); "
            "heavy = {'torch', 'separate', 'onnxruntime', 'librosa', 'scipy', 'numpy', 'soundfile'} & loaded; "
            "assert not heavy, f'Heavy modules unexpectedly loaded: {heavy}'; "
            "print('ISOLATED_OK')"
        )
        res = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("ISOLATED_OK", res.stdout)

    def test_lazy_package_exports(self):
        """Verify that uvr_cli exports attributes lazily and correctly."""
        import uvr_cli

        self.assertEqual(uvr_cli.__version__, "2.0.0")
        self.assertTrue(callable(uvr_cli.resolve_model_file))
        self.assertTrue(callable(uvr_cli.normalize_backend_arg))
        self.assertTrue(callable(uvr_cli.normalize_demucs_stem_arg))
        self.assertTrue(callable(uvr_cli.confirm_experimental_bf16))
        self.assertTrue(callable(uvr_cli.evaluate_separation_quality))
        self.assertTrue(callable(uvr_cli.InferenceProgressBar))
        self.assertTrue(callable(uvr_cli.collect_system_info))
        self.assertTrue(callable(uvr_cli.BenchmarkEngine))
        self.assertIn("BenchmarkEngine", dir(uvr_cli))
        self.assertIn("execute_inference", uvr_cli.__all__)

        with self.assertRaises(AttributeError):
            _ = uvr_cli.non_existent_attribute_xyz

    def test_inference_result_structure(self):
        """Verify that InferenceResult unpacks as a 2-tuple while providing inference_time."""
        sample_paths = [Path("test_(Vocals).wav"), Path("test_(Instrumental).wav")]
        res = InferenceResult(sample_paths, True, inference_time=3.42)

        self.assertIsInstance(res, tuple)
        self.assertEqual(len(res), 2)
        stems, is_valid = res
        self.assertEqual(stems, sample_paths)
        self.assertTrue(is_valid)
        self.assertEqual(res.inference_time, 3.42)
        self.assertEqual(res.output_files, sample_paths)
        self.assertTrue(res.is_valid)

    def test_uvr_cli_license_file_exists_and_valid(self):
        """Verify that uvr_cli/LICENSE exists and contains GNU AGPL v3 text with copyright notice."""
        license_path = Path(__file__).resolve().parent.parent / "uvr_cli" / "LICENSE"
        self.assertTrue(license_path.is_file(), "uvr_cli/LICENSE must exist")
        content = license_path.read_text(encoding="utf-8")
        self.assertIn("GNU AFFERO GENERAL PUBLIC LICENSE", content)
        self.assertIn("Version 3", content)
        self.assertIn("Copyright (C) 2026 RevLayDust", content)

    def test_uvr_cli_source_files_contain_spdx_headers(self):
        """Verify that every python module in uvr_cli includes SPDX and copyright headers."""
        pkg_dir = Path(__file__).resolve().parent.parent / "uvr_cli"
        py_files = list(pkg_dir.glob("*.py"))
        self.assertGreater(len(py_files), 0, "Should find python files in uvr_cli package")

        for py_file in py_files:
            content = py_file.read_text(encoding="utf-8")
            self.assertIn(
                "# SPDX-License-Identifier: AGPL-3.0-or-later",
                content,
                f"Missing SPDX header in {py_file.name}",
            )
            self.assertIn(
                "# Copyright (C) 2026 RevLayDust",
                content,
                f"Missing copyright notice in {py_file.name}",
            )


if __name__ == "__main__":
    unittest.main()
