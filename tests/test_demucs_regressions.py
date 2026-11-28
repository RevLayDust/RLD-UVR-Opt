"""Regression tests for monolithic Demucs ONNX progress, discovery/naming, GPU/CPU cache isolation, and pad-and-crop."""

from __future__ import annotations

import io
import os
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import separate
from gui_data.constants import (
    ALL_STEMS,
    CHOOSE_MODEL,
    CHOSEN_PROCESS_METHOD_HELP,
    DEMUCS_ARCH_TYPE,
    DEMUCS_OPTION,
    DEMUCS_SEGMENTS,
    MODEL_PRECISION_FP16,
    MODEL_PRECISION_FP32,
    OPTION_LIST,
    REG_SEGMENTS,
    SEGMENT_HELP,
    VOCAL_STEM,
)
from gui_data.error_handling import error_text
from separate import (
    MODEL_CACHE,
    ModelCacheManager,
    SeperateDemucs,
    SeperateMDX,
    SeperateMDXC,
    SeperateVR,
    SmartPrecisionPolicy,
    create_onnx_session,
    discover_demucs_onnx_entries,
    resolve_demucs_display_to_path,
)
from tests.test_demucs_onnx import MockModelData, make_mock_process_data
from uvr_cli.progress import InferenceProgressBar


class _MockORTSession:
    """Minimal mock ONNX Runtime session carrying providers and stem marker output."""

    def __init__(self, providers: list[str], stem_values: tuple[float, ...] = (1.0, 2.0, 3.0, 4.0), segment_size: int = 343980):
        self._providers = list(providers)
        self._stem_values = stem_values
        self._segment_size = segment_size

    def get_providers(self) -> list[str]:
        return list(self._providers)

    def get_inputs(self):
        meta = type("InputMeta", (), {"name": "mix", "shape": [1, 2, self._segment_size], "type": "tensor(float)"})()
        return [meta]

    def get_outputs(self):
        meta = type("OutputMeta", (), {"name": "stems", "shape": [1, len(self._stem_values), 2, self._segment_size], "type": "tensor(float)"})()
        return [meta]

    def run(self, _outputs, feed):
        arr = next(iter(feed.values()))
        seg = arr.shape[-1]
        out = np.zeros((1, len(self._stem_values), 2, seg), dtype=np.float32)
        for ch_idx, marker in enumerate(self._stem_values):
            out[0, ch_idx, :, :] = marker
        return [out]


class TestDemucsProgressRegression(unittest.TestCase):
    """Bug 1: Ensure Demucs ONNX progress stays bounded <= 100% across GUI and CLI consumers."""

    def test_gui_and_cli_progress_never_exceeds_100_percent(self):
        md = MockModelData("htdemucs.onnx")
        sep = SeperateDemucs(md, make_mock_process_data())
        sep.demucs = _MockORTSession(["CPUExecutionProvider"])

        # Simulate GUI process_update_progress consumer (true_model_count=1, total_files=2)
        gui_percentages: list[float] = []
        total_count = 2

        def gui_set_progress_bar(step: float, inference_iterations: float = 0.0):
            base = 100.0 / total_count
            iteration = 1
            progress = base * iteration - base + base * (step + inference_iterations)
            gui_percentages.append(progress)

        sep.set_progress_bar = gui_set_progress_bar

        # Short audio (<= 1 segment)
        _ = sep.demix_demucs(np.sin(np.linspace(0, 20, 44100, dtype=np.float32)))
        self.assertEqual(len(gui_percentages), 1)
        self.assertAlmostEqual(gui_percentages[0], 45.0, places=5)
        self.assertLessEqual(max(gui_percentages), 100.0)

        # Multi-chunk audio (> 1 segment)
        gui_percentages.clear()
        _ = sep.demix_demucs(np.sin(np.linspace(0, 100, 44100 * 12, dtype=np.float32)))
        self.assertGreater(len(gui_percentages), 1)
        self.assertLessEqual(max(gui_percentages), 45.0 + 1e-5)
        for prev, curr in zip(gui_percentages, gui_percentages[1:]):
            self.assertGreaterEqual(curr, prev)

    def test_cli_runner_progress_calculation_exactness(self):
        md = MockModelData("htdemucs.onnx")
        sep = SeperateDemucs(md, make_mock_process_data())
        sep.demucs = _MockORTSession(["CPUExecutionProvider"])

        stream = io.StringIO()
        bar = InferenceProgressBar(stream=stream, ascii_only=True)
        calculated_total = 0

        def cli_default_progress(step: float, inference_iterations: float = 0.0):
            nonlocal calculated_total
            current_chunk = sep.progress_value if sep.progress_value > 0 else 0
            if inference_iterations > 0.0 and calculated_total == 0:
                ratio = inference_iterations / 0.8
                if ratio > 0.0:
                    calculated_total = max(current_chunk, round(current_chunk / ratio))
            bar.update(step, inference_iterations, current_chunk=current_chunk, total_chunks=calculated_total)

        sep.set_progress_bar = cli_default_progress
        _ = sep.demix_demucs(np.sin(np.linspace(0, 100, 44100 * 12, dtype=np.float32)))
        self.assertGreater(calculated_total, 1)
        self.assertEqual(calculated_total, sep.progress_value)
        bar.close()


class TestDemucsDropdownDiscoveryRegression(unittest.TestCase):
    """Bug 2: Ensure ONNX-first Demucs discovery surfaces installed monolithic models and hides orphan YAMLs."""

    def test_discovery_lists_monolithic_onnx_and_hides_orphan_yamls(self):
        with tempfile.TemporaryDirectory() as td:
            repo_dir = Path(td)
            # Monolithic htdemucs ONNX + matching YAML -> single "(ONNX)" entry pointing directly to .onnx
            (repo_dir / "htdemucs.yaml").write_text("models: ['955717e8']\n", encoding="utf-8")
            (repo_dir / "htdemucs.onnx").write_bytes(b"stub")
            # Orphan YAML without ONNX weights -> must be hidden
            (repo_dir / "htdemucs_ft.yaml").write_text("models: ['a', 'b', 'c', 'd']\n", encoding="utf-8")
            # Legacy PyTorch checkpoint -> must be hidden
            (repo_dir / "955717e8-8726e21a.th").write_bytes(b"stub")
            # Standalone single ONNX without YAML -> surfaced cleanly
            (repo_dir / "htdemucs_6s.onnx").write_bytes(b"stub")

            entries = discover_demucs_onnx_entries(str(repo_dir))

            self.assertIn("htdemucs (ONNX)", entries)
            self.assertTrue(entries["htdemucs (ONNX)"].endswith("htdemucs.onnx"))
            self.assertIn("htdemucs_6s (ONNX)", entries)
            self.assertTrue(entries["htdemucs_6s (ONNX)"].endswith("htdemucs_6s.onnx"))
            self.assertNotIn("htdemucs_ft (ONNX)", entries)
            self.assertNotIn("955717e8-8726e21a (ONNX)", entries)

            # Round-trip resolution, legacy name mapping, and stale/orphan fallback checks
            mono_path, mono_valid = resolve_demucs_display_to_path("htdemucs (ONNX)", str(repo_dir), discovered_entries=entries)
            self.assertTrue(mono_valid)
            self.assertTrue(mono_path.endswith("htdemucs.onnx"))

            legacy_ht_path, legacy_ht_valid = resolve_demucs_display_to_path(
                "v4 | htdemucs",
                str(repo_dir),
                name_mapper={"htdemucs.yaml": "v4 | htdemucs"},
                discovered_entries=entries,
            )
            self.assertTrue(legacy_ht_valid)
            self.assertTrue(legacy_ht_path.endswith("htdemucs.onnx"))

            orphan_path, orphan_valid = resolve_demucs_display_to_path(
                "v4 | htdemucs_ft",
                str(repo_dir),
                name_mapper={"htdemucs_ft.yaml": "v4 | htdemucs_ft"},
                discovered_entries=entries,
            )
            self.assertFalse(orphan_valid)
            self.assertTrue(orphan_path.endswith("htdemucs_ft.yaml"))

            stale_ft_path, stale_ft_valid = resolve_demucs_display_to_path(
                "htdemucs_ft (ONNX)",
                str(repo_dir),
                discovered_entries=entries,
            )
            self.assertFalse(stale_ft_valid)
            self.assertTrue(stale_ft_path.endswith("htdemucs_ft.yaml"))

            missing_path, missing_valid = resolve_demucs_display_to_path(
                CHOOSE_MODEL,
                str(repo_dir),
                discovered_entries=entries,
            )
            self.assertFalse(missing_valid)
            self.assertEqual(missing_path, "")

    def test_real_repo_demucs_discovery(self):
        repo_dir = os.path.join("models", "Demucs_Models", "v3_v4_repo")
        if not os.path.isfile(os.path.join(repo_dir, "htdemucs.onnx")):
            self.skipTest("Monolithic htdemucs.onnx weights not present in workspace.")

        entries = discover_demucs_onnx_entries(repo_dir)
        self.assertIn("htdemucs (ONNX)", entries)
        self.assertTrue(entries["htdemucs (ONNX)"].lower().endswith("htdemucs.onnx"))
        # Unbacked htdemucs_ft.yaml and legacy names must stay hidden
        self.assertNotIn("htdemucs_ft (ONNX)", entries)
        self.assertNotIn("v4 | htdemucs", entries)


class TestDeviceAwareModelCacheAndCPUEnforcement(unittest.TestCase):
    """Bug 3: Ensure disabling GPU Conversion never reuses GPU cache entries or runs on GPU."""

    def setUp(self):
        MODEL_CACHE.clear_all()

    def tearDown(self):
        MODEL_CACHE.clear_all()

    def test_cache_manager_isolates_device_provider_and_evicts(self):
        manager = ModelCacheManager()
        gpu_session = _MockORTSession(["NvTensorRTRTXExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"])
        cpu_session = _MockORTSession(["CPUExecutionProvider"])

        manager.set_model(
            "htdemucs.onnx",
            gpu_session,
            precision_mode=MODEL_PRECISION_FP32,
            device_key="cuda|NvTensorRTRTXExecutionProvider->CUDAExecutionProvider->CPUExecutionProvider",
        )
        # Same path & precision but GPU Conversion OFF -> must miss and evict GPU session
        miss = manager.get_model(
            "htdemucs.onnx",
            precision_mode=MODEL_PRECISION_FP32,
            device_key="cpu|CPUExecutionProvider",
        )
        self.assertIsNone(miss)
        self.assertEqual(len(manager.cache), 0)

        manager.set_model(
            "htdemucs.onnx",
            cpu_session,
            precision_mode=MODEL_PRECISION_FP32,
            device_key="cpu|CPUExecutionProvider",
        )
        hit = manager.get_model(
            "htdemucs.onnx",
            precision_mode=MODEL_PRECISION_FP32,
            device_key="cpu|CPUExecutionProvider",
        )
        self.assertIs(hit, cpu_session)

        # Switching EP or CUDA GPU index must also miss cache
        self.assertIsNone(
            manager.get_model(
                "htdemucs.onnx",
                precision_mode=MODEL_PRECISION_FP32,
                device_key="cuda|CUDAExecutionProvider->CPUExecutionProvider",
            )
        )

    def test_demucs_gpu_off_never_reuses_cached_gpu_session(self):
        onnx_path = os.path.join("models", "Demucs_Models", "v3_v4_repo", "htdemucs.onnx")
        if not os.path.isfile(onnx_path):
            self.skipTest("htdemucs.onnx not present.")

        gpu_sess = _MockORTSession(["CUDAExecutionProvider", "CPUExecutionProvider"])
        cpu_sess = _MockORTSession(["CPUExecutionProvider"])

        md_gpu = MockModelData(onnx_path)
        md_gpu.primary_stem = VOCAL_STEM
        md_gpu.demucs_stems = VOCAL_STEM
        md_gpu.is_gpu_conversion = 0
        md_gpu.execution_provider = "NvTensorRTRTXExecutionProvider"

        md_cpu = MockModelData(onnx_path)
        md_cpu.primary_stem = VOCAL_STEM
        md_cpu.demucs_stems = VOCAL_STEM
        md_cpu.is_gpu_conversion = -1
        md_cpu.execution_provider = "NvTensorRTRTXExecutionProvider"

        orig_prepare_mix = separate.prepare_mix
        try:
            separate.prepare_mix = lambda p: np.zeros((2, 1000), dtype=np.float32)

            with mock.patch.object(separate, "create_onnx_session", side_effect=[gpu_sess, cpu_sess]) as create_mock:
                sep_gpu = SeperateDemucs(md_gpu, make_mock_process_data())
                sep_gpu.demix_demucs = lambda m: np.zeros((4, 2, 1000), dtype=np.float32)
                sep_gpu.write_audio = lambda *a, **k: None
                sep_gpu.seperate()

                sep_cpu = SeperateDemucs(md_cpu, make_mock_process_data())
                sep_cpu.demix_demucs = lambda m: np.zeros((4, 2, 1000), dtype=np.float32)
                sep_cpu.write_audio = lambda *a, **k: None
                sep_cpu.seperate()

            self.assertEqual(sep_cpu.run_type, ["CPUExecutionProvider"])
            self.assertIsNot(sep_cpu.demucs, sep_gpu.demucs)
            self.assertEqual(sep_cpu.demucs.get_providers(), ["CPUExecutionProvider"])
            self.assertEqual(create_mock.call_count, 2)
            second_call_providers = create_mock.call_args_list[1].args[1]
            self.assertEqual(second_call_providers, ["CPUExecutionProvider"])
        finally:
            separate.prepare_mix = orig_prepare_mix

    def test_create_onnx_session_cpu_never_delegates_to_gpu_or_demucs_fp16(self):
        policy_fp16 = SmartPrecisionPolicy(MODEL_PRECISION_FP16)
        fake_session = _MockORTSession(["CPUExecutionProvider"])
        with mock.patch.object(separate, "create_onnx_fp16_session") as fp16_mock, mock.patch.object(
            separate.ort, "InferenceSession", return_value=fake_session
        ) as ort_mock:
            sess = create_onnx_session(
                "models/Demucs_Models/v3_v4_repo/htdemucs.onnx",
                ["CPUExecutionProvider"],
                policy_fp16,
            )

        self.assertIs(sess, fake_session)
        fp16_mock.assert_not_called()
        ort_mock.assert_called_once_with(
            "models/Demucs_Models/v3_v4_repo/htdemucs.onnx",
            providers=["CPUExecutionProvider"],
        )

    def test_create_onnx_session_cuda_disables_mem_pattern_to_prevent_vram_doubling(self):
        policy_fp32 = SmartPrecisionPolicy(MODEL_PRECISION_FP32)
        fake_session = _MockORTSession(["CUDAExecutionProvider", "CPUExecutionProvider"])
        cuda_providers = [
            (
                "CUDAExecutionProvider",
                {
                    "arena_extend_strategy": "kSameAsRequested",
                    "cudnn_conv_algo_search": "HEURISTIC",
                    "do_copy_in_default_stream": "True",
                },
            ),
            "CPUExecutionProvider",
        ]
        with mock.patch.object(separate.ort, "InferenceSession", return_value=fake_session) as ort_mock:
            sess = create_onnx_session(
                "models/Demucs_Models/v3_v4_repo/htdemucs.onnx",
                cuda_providers,
                policy_fp32,
            )

        self.assertIs(sess, fake_session)
        ort_mock.assert_called_once()
        sess_options = ort_mock.call_args.kwargs.get("sess_options")
        self.assertIsNotNone(sess_options)
        self.assertFalse(sess_options.enable_mem_pattern)

    def test_separator_cache_device_keys_distinguish_cpu_and_gpu(self):
        for cls_type in (SeperateDemucs, SeperateMDX, SeperateMDXC, SeperateVR):
            md_cpu = MockModelData("dummy.onnx")
            md_cpu.process_method = DEMUCS_ARCH_TYPE
            md_cpu.is_gpu_conversion = -1
            proc = make_mock_process_data()
            if cls_type is SeperateVR:
                md_cpu.vr_model_param = type("P", (), {"param": {"band": {1: {"crop_stop": 0}}}})()
            sep_cpu = cls_type(md_cpu, proc)
            self.assertEqual(sep_cpu._get_cache_device_key(), "cpu|CPUExecutionProvider")


class TestDemucsProactiveFixesRegression(unittest.TestCase):
    """Proactive hunt regression coverage: monolithic single-pass stems, FP16 policy, missing files, loop resets, constants."""

    def setUp(self):
        MODEL_CACHE.clear_all()

    def tearDown(self):
        MODEL_CACHE.clear_all()

    def test_monolithic_htdemucs_all_stems_runs_single_pass_without_reloads(self):
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            onnx_path = repo / "htdemucs.onnx"
            onnx_path.write_bytes(b"stub")

            # Native HTDemucs output order is [drums, bass, other, vocals] -> (11, 22, 33, 44)
            mono_session = _MockORTSession(
                ["CPUExecutionProvider"],
                stem_values=(11.0, 22.0, 33.0, 44.0),
                segment_size=100,
            )

            md = MockModelData(str(onnx_path))
            md.is_gpu_conversion = -1
            md.demucs_stems = ALL_STEMS
            md.primary_stem = "Primary Stem"
            md.model_precision = MODEL_PRECISION_FP16

            sep = SeperateDemucs(md, make_mock_process_data())
            written_stems = {}
            sep.write_audio = lambda path, data, sr, stem_name=None: written_stems.setdefault(stem_name, data.copy())

            orig_prepare_mix = separate.prepare_mix
            try:
                # Zero-mean unit-std stereo mix so Demucs normalization preserves session markers
                alt = np.tile(np.array([1.0, -1.0], dtype=np.float32), 40)
                mix_sig = np.stack([alt, alt], axis=0)
                separate.prepare_mix = lambda p: mix_sig

                with mock.patch.object(separate, "create_onnx_session", return_value=mono_session) as create_mock:
                    sep.seperate()

                # Monolithic htdemucs loads ONCE and produces all 4 stems in canonical UVR order
                self.assertEqual(create_mock.call_count, 1)
                self.assertAlmostEqual(float(written_stems["Bass"].mean()), 22.0, places=3)
                self.assertAlmostEqual(float(written_stems["Drums"].mean()), 11.0, places=3)
                self.assertAlmostEqual(float(written_stems["Other"].mean()), 33.0, places=3)
                self.assertAlmostEqual(float(written_stems["Vocals"].mean()), 44.0, places=3)
                self.assertEqual(len(MODEL_CACHE.cache), 1)
            finally:
                separate.prepare_mix = orig_prepare_mix

    def test_monolithic_htdemucs_combine_stems_runs_single_pass(self):
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            onnx_path = repo / "htdemucs.onnx"
            onnx_path.write_bytes(b"stub")

            # Native order: Drums=10, Bass=20, Other=30, Vocals=40
            mono_session = _MockORTSession(
                ["CPUExecutionProvider"],
                stem_values=(10.0, 20.0, 30.0, 40.0),
                segment_size=100,
            )
            md = MockModelData(str(onnx_path))
            md.is_gpu_conversion = -1
            md.demucs_stems = VOCAL_STEM
            md.primary_stem = VOCAL_STEM
            md.secondary_stem = "Instrumental"
            md.is_demucs_combine_stems = True
            md.model_precision = MODEL_PRECISION_FP32

            sep = SeperateDemucs(md, make_mock_process_data())
            written = {}
            sep.write_audio = lambda path, data, sr, stem_name=None: written.setdefault(stem_name, data.copy())
            orig_prepare_mix = separate.prepare_mix
            try:
                alt = np.tile(np.array([1.0, -1.0], dtype=np.float32), 40)
                separate.prepare_mix = lambda p: np.stack([alt, alt], axis=0)
                with mock.patch.object(separate, "create_onnx_session", return_value=mono_session) as create_mock:
                    sep.seperate()

                self.assertEqual(create_mock.call_count, 1)
                self.assertAlmostEqual(float(written["Vocals"].mean()), 40.0, places=3)
                # Combined Instrumental = Bass (20) + Drums (10) + Other (30) = 60
                self.assertAlmostEqual(float(written["Instrumental"].mean()), 60.0, places=3)
            finally:
                separate.prepare_mix = orig_prepare_mix

    def test_monolithic_6_stem_dynamic_output_support(self):
        md = MockModelData("htdemucs_6s.onnx")
        sep = SeperateDemucs(md, make_mock_process_data())
        # Native 6-stem order: [drums, bass, other, vocals, guitar, piano]
        sep.demucs = _MockORTSession(
            ["CPUExecutionProvider"],
            stem_values=(1.0, 2.0, 3.0, 4.0, 5.0, 6.0),
            segment_size=100,
        )
        sep.segment = "Default"
        alt = np.tile(np.array([1.0, -1.0], dtype=np.float32), 120)
        mix = np.stack([alt, alt], axis=0)

        out = sep.demix_demucs(mix)
        self.assertEqual(out.shape, (6, 2, 240))
        # UVR order swaps drums (0) and bass (1): [bass, drums, other, vocals, guitar, piano]
        for idx, expected in enumerate((2.0, 1.0, 3.0, 4.0, 5.0, 6.0)):
            self.assertAlmostEqual(float(out[idx].mean()), expected, places=3)

    def test_smart_precision_policy_demucs_onnx_reports_fp32_effective_mode(self):
        policy = SmartPrecisionPolicy(MODEL_PRECISION_FP16)
        self.assertEqual(policy.effective_mode_for("ONNX-Demucs"), "FP32")
        sess = _MockORTSession(["CPUExecutionProvider"])
        report = policy.diagnose(sess, "ONNX-Demucs", execution_provider="['CPUExecutionProvider']")
        self.assertEqual(report["effective_mode"], "FP32")
        self.assertIn("fallback_reason", report)

    def test_missing_demucs_onnx_file_error_mapping(self):
        md = MockModelData("C:/nonexistent/missing_demucs.onnx")
        md.is_gpu_conversion = -1
        sep = SeperateDemucs(md, make_mock_process_data())
        orig_prepare_mix = separate.prepare_mix
        try:
            separate.prepare_mix = lambda p: np.zeros((2, 100), dtype=np.float32)
            with self.assertRaises(FileNotFoundError) as ctx:
                sep.seperate()
            rendered = error_text(DEMUCS_ARCH_TYPE, ctx.exception)
            self.assertIn("models/Demucs_Models/v3_v4_repo/", rendered)
        finally:
            separate.prepare_mix = orig_prepare_mix

    def test_gui_constants_include_demucs_help_and_options(self):
        self.assertIn(DEMUCS_OPTION, OPTION_LIST)
        self.assertIn("Demucs", CHOSEN_PROCESS_METHOD_HELP)

    def test_demucs_4_stem_secondary_loop_resets_per_stem_and_writes_merged_secondary(self):
        with tempfile.TemporaryDirectory() as td:
            onnx_path = Path(td) / "htdemucs.onnx"
            onnx_path.write_bytes(b"stub")

            # Case 1: ALL_STEMS loop must reset secondary stem source per iteration
            md = MockModelData(str(onnx_path))
            md.is_gpu_conversion = -1
            md.demucs_stems = ALL_STEMS
            md.is_secondary_model_activated = True
            sec_bass = type("SecModel", (), {"demucs_stem_count": 4, "model_basename": "sec_bass"})()
            md.secondary_model_4_stem = [sec_bass, None, None, None]
            md.secondary_model_4_stem_scale = [0.5, 0.5, 0.5, 0.5]

            sep = SeperateDemucs(md, make_mock_process_data())
            sep.demix_demucs = lambda m: np.stack([
                np.full((2, 16), 1.0, dtype=np.float32),
                np.full((2, 16), 2.0, dtype=np.float32),
                np.full((2, 16), 3.0, dtype=np.float32),
                np.full((2, 16), 4.0, dtype=np.float32),
            ], axis=0)

            written = {}
            sep.write_audio = lambda p, data, sr, stem_name=None: written.setdefault(stem_name, data.copy())

            orig_prepare_mix = separate.prepare_mix
            orig_proc_sec = separate.process_secondary_model
            try:
                separate.prepare_mix = lambda p: np.zeros((2, 16), dtype=np.float32)
                # Secondary model supplies value 9.0 for Bass; Drums/Other/Vocals must remain pure 2.0/3.0/4.0
                separate.process_secondary_model = lambda *a, **k: np.full((4, 2, 16), 9.0, dtype=np.float32)
                with mock.patch.object(separate, "create_onnx_session", return_value=_MockORTSession(["CPUExecutionProvider"])):
                    sep.seperate()

                self.assertAlmostEqual(float(written["Bass"].mean()), 5.0, places=3)
                self.assertAlmostEqual(float(written["Drums"].mean()), 2.0, places=3)
                self.assertAlmostEqual(float(written["Other"].mean()), 3.0, places=3)
                self.assertAlmostEqual(float(written["Vocals"].mean()), 4.0, places=3)
            finally:
                separate.prepare_mix = orig_prepare_mix
                separate.process_secondary_model = orig_proc_sec

            # Case 2: Single-stem secondary_save must write the averaged secondary stem, not pre-merge array
            MODEL_CACHE.clear_all()
            md2 = MockModelData(str(onnx_path))
            md2.is_gpu_conversion = -1
            md2.demucs_stems = VOCAL_STEM
            md2.primary_stem = VOCAL_STEM
            md2.secondary_stem = "Instrumental"
            md2.is_demucs_combine_stems = False
            md2.is_secondary_model_activated = True
            md2.secondary_model = object()
            md2.secondary_model_scale = 0.5

            sep2 = SeperateDemucs(md2, make_mock_process_data())
            sep2.demix_demucs = lambda m: np.ones((4, 2, 16), dtype=np.float32)
            written2 = {}
            sep2.write_audio = lambda p, data, sr, stem_name=None: written2.setdefault(stem_name, data.copy())

            try:
                separate.prepare_mix = lambda p: np.full((2, 16), 3.0, dtype=np.float32)  # raw_mixture - vocals = 2.0
                separate.process_secondary_model = lambda *a, **k: (
                    np.ones((16, 2), dtype=np.float32),
                    np.full((16, 2), 6.0, dtype=np.float32),
                )
                with mock.patch.object(separate, "create_onnx_session", return_value=_MockORTSession(["CPUExecutionProvider"])):
                    sep2.seperate()

                # Average of 2.0 and 6.0 at scale 0.5 is 4.0 (previously wrote unmerged 2.0)
                self.assertAlmostEqual(float(written2["Instrumental"].mean()), 4.0, places=3)
            finally:
                separate.prepare_mix = orig_prepare_mix
                separate.process_secondary_model = orig_proc_sec


class _RecordingIdentityORTSession:
    """Identity mock session that records every tensor shape passed to ONNX Runtime."""

    def __init__(self, segment_size: int = 343980):
        self.segment_size = segment_size
        self.seen_shapes: list[tuple[int, ...]] = []

    def get_providers(self) -> list[str]:
        return ["CPUExecutionProvider"]

    def get_inputs(self):
        meta = type("InputMeta", (), {"name": "mix", "shape": [1, 2, self.segment_size], "type": "tensor(float)"})()
        return [meta]

    def get_outputs(self):
        meta = type("OutputMeta", (), {"name": "stems", "shape": [1, 4, 2, self.segment_size], "type": "tensor(float)"})()
        return [meta]

    def run(self, _outputs, feed):
        arr = next(iter(feed.values()))
        self.seen_shapes.append(tuple(arr.shape))
        chunk = arr[0]
        return [np.stack([chunk, chunk, chunk, chunk], axis=0)[np.newaxis, ...]]


class TestDemucsPadAndCropSegmentRegression(unittest.TestCase):
    """Verify configurable Demucs ONNX segment size using symmetric pad-and-crop windowing."""

    def setUp(self):
        MODEL_CACHE.clear_all()

    def tearDown(self):
        MODEL_CACHE.clear_all()

    def test_segment_resolution_defaults_seconds_samples_clamping_and_invalid(self):
        md = MockModelData("htdemucs.onnx")
        sep = SeperateDemucs(md, make_mock_process_data())

        cases = [
            ("Default", 343980),
            (None, 343980),
            ("", 343980),
            ("invalid", 343980),
            ("-2", 343980),
            ("0", 343980),
            ("1", 44100),
            ("2.5", 110250),
            ("4", 176400),
            ("7.8", 343980),
            ("10", 343980),
            ("100", 343980),
            (100000, 100000),
            (343980, 343980),
            (500000, 343980),
        ]
        for raw_val, expected in cases:
            with self.subTest(segment=raw_val):
                sep.segment = raw_val
                self.assertEqual(sep._resolve_demucs_onnx_segment_size(343980), expected)

    def test_pad_and_crop_exact_reconstruction_and_chunk_scaling(self):
        sr = 44100
        num_samples = sr * 12
        t = np.linspace(0.0, 12.0, num_samples, dtype=np.float32)
        mix = np.stack(
            [
                0.4 * np.sin(2 * np.pi * 220.0 * t) + 0.2 * np.cos(2 * np.pi * 880.0 * t),
                0.3 * np.cos(2 * np.pi * 330.0 * t) - 0.1 * np.sin(2 * np.pi * 660.0 * t),
            ],
            axis=0,
        )

        chunk_counts = {}
        for seg_opt in ("2", "4", "6", "7.8", "Default", "50"):
            with self.subTest(segment=seg_opt):
                md = MockModelData("htdemucs.onnx")
                md.segment = seg_opt
                sep = SeperateDemucs(md, make_mock_process_data())
                session = _RecordingIdentityORTSession(segment_size=343980)
                sep.demucs = session
                sep.overlap = 0.25

                progress_totals: list[float] = []
                sep.set_progress_bar = lambda step, it=0.0: progress_totals.append(step + it)

                out = sep.demix_demucs(mix)

                self.assertEqual(out.shape, (4, 2, num_samples))
                self.assertTrue(np.isfinite(out).all())
                for s_idx in range(4):
                    max_err = float(np.max(np.abs(out[s_idx] - mix)))
                    self.assertLess(max_err, 1e-5, f"Pad-and-crop distortion for segment={seg_opt}: {max_err}")

                # Static ONNX input shape (1, 2, 343980) must be respected on every call
                self.assertTrue(all(shape == (1, 2, 343980) for shape in session.seen_shapes))
                chunk_counts[seg_opt] = len(session.seen_shapes)

                # Progress stays monotonic and bounded <= 0.9
                self.assertEqual(len(progress_totals), len(session.seen_shapes))
                self.assertAlmostEqual(progress_totals[-1], 0.9, places=5)
                for a, b in zip(progress_totals, progress_totals[1:]):
                    self.assertGreaterEqual(b, a)
                    self.assertLessEqual(b, 0.9 + 1e-6)

        self.assertGreater(chunk_counts["2"], chunk_counts["4"])
        self.assertGreater(chunk_counts["4"], chunk_counts["6"])
        self.assertGreater(chunk_counts["6"], chunk_counts["Default"])
        self.assertEqual(chunk_counts["7.8"], chunk_counts["Default"])
        self.assertEqual(chunk_counts["50"], chunk_counts["Default"])

    def test_pad_and_crop_all_stems_single_pass_progress_accuracy(self):
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            onnx_path = repo / "htdemucs.onnx"
            onnx_path.write_bytes(b"stub")

            session = _RecordingIdentityORTSession(segment_size=343980)

            md = MockModelData(str(onnx_path))
            md.is_gpu_conversion = -1
            md.demucs_stems = ALL_STEMS
            md.primary_stem = "Primary Stem"
            md.segment = "2"

            sep = SeperateDemucs(md, make_mock_process_data())
            progress_totals: list[float] = []
            sep.set_progress_bar = lambda step, it=0.0: progress_totals.append(step + it)
            sep.write_audio = lambda *a, **k: None

            orig_prepare_mix = separate.prepare_mix
            try:
                separate.prepare_mix = lambda p: np.sin(
                    np.linspace(0.0, 20.0, 44100 * 5, dtype=np.float32)
                )[np.newaxis, :].repeat(2, axis=0)
                with mock.patch.object(separate, "create_onnx_session", return_value=session) as create_mock:
                    sep.seperate()

                self.assertEqual(create_mock.call_count, 1)
                total_ort_calls = len(session.seen_shapes)
                self.assertGreater(total_ort_calls, 1)
                infer_updates = [v for v in progress_totals if v > 0.09]
                self.assertEqual(len(infer_updates), total_ort_calls)
                self.assertAlmostEqual(infer_updates[-1], 0.9, places=5)
                for a, b in zip(infer_updates, infer_updates[1:]):
                    self.assertGreaterEqual(b, a)
                    self.assertLessEqual(b, 0.9 + 1e-6)
            finally:
                separate.prepare_mix = orig_prepare_mix

    def test_pad_and_crop_real_demucs_onnx_session(self):
        model_path = os.path.join("models", "Demucs_Models", "v3_v4_repo", "htdemucs.onnx")
        if not os.path.isfile(model_path):
            self.skipTest("Demucs ONNX weights not present in workspace.")

        session = create_onnx_session(model_path, ["CPUExecutionProvider"], SmartPrecisionPolicy(MODEL_PRECISION_FP32))
        md = MockModelData(model_path)
        md.is_gpu_conversion = -1
        md.segment = "2"

        sep = SeperateDemucs(md, make_mock_process_data())
        sep.demucs = session
        sep.overlap = 0.25

        num_samples = 44100 * 4
        t = np.linspace(0.0, 4.0, num_samples, dtype=np.float32)
        mix = np.stack([np.sin(2 * np.pi * 440.0 * t), np.cos(2 * np.pi * 440.0 * t)], axis=0)

        out = sep.demix_demucs(mix)
        self.assertEqual(out.shape, (4, 2, num_samples))
        self.assertTrue(np.isfinite(out).all())
        self.assertGreater(sep.progress_value, 1)

    def test_gui_segment_presets_and_regex_validation(self):
        for option in DEMUCS_SEGMENTS:
            self.assertIsNotNone(re.fullmatch(REG_SEGMENTS, option), f"Preset {option!r} failed REG_SEGMENTS")
        for valid in ("Default", "0.5", "0.75", "1", "3.5", "7.8", "10", "100", "200"):
            self.assertIsNotNone(re.fullmatch(REG_SEGMENTS, valid), f"Valid input {valid!r} rejected")
        for invalid in ("", "0", "0.4", "-1", "200.5", "999", "abc"):
            self.assertIsNone(re.fullmatch(REG_SEGMENTS, invalid), f"Invalid input {invalid!r} accepted")
        self.assertIn("pad-and-crop", SEGMENT_HELP.lower())
        self.assertIn("htdemucs ONNX", SEGMENT_HELP)


class TestLibrosaApiCompatibilityRegression(unittest.TestCase):
    """Verify all librosa.resample, librosa.load, and librosa.stft calls conform to librosa >= 0.10 keyword-only API."""

    def test_ast_no_positional_librosa_keyword_only_calls(self):
        import ast

        repo_root = Path(__file__).resolve().parent.parent
        checked_funcs = {"resample", "load", "stft"}
        violations = []

        for rel_path in ("lib_v5/spec_utils.py", "separate.py"):
            file_path = repo_root / rel_path
            tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "librosa"
                    and node.func.attr in checked_funcs
                    and len(node.args) > 1
                ):
                    violations.append((rel_path, node.lineno, node.func.attr, len(node.args)))

        self.assertEqual(
            violations,
            [],
            f"Found librosa calls passing >1 positional arguments (breaks librosa >= 0.10): {violations}",
        )

    def test_change_pitch_semitones_and_demucs_pitch_shift_roundtrip(self):
        from lib_v5 import spec_utils

        sr = 44100
        num_samples = sr // 2
        t = np.linspace(0.0, 0.5, num_samples, endpoint=False, dtype=np.float32)
        mix = np.stack(
            [
                0.4 * np.sin(2.0 * np.pi * 440.0 * t),
                0.4 * np.cos(2.0 * np.pi * 660.0 * t),
            ],
            axis=0,
        )

        for shift in (-2, -1, 0, 1, 2):
            with self.subTest(semitone_shift=shift):
                shifted, new_sr = spec_utils.change_pitch_semitones(mix, sr, semitone_shift=shift)
                self.assertEqual(shifted.shape[0], 2)
                self.assertTrue(np.isfinite(shifted).all())
                self.assertGreater(new_sr, 0.0)

                md = MockModelData("htdemucs.onnx")
                md.is_pitch_change = True
                md.semitone_shift = shift
                sep = SeperateDemucs(md, make_mock_process_data())
                sep.demucs = _RecordingIdentityORTSession(segment_size=343980)

                out = sep.demix_demucs(mix)
                self.assertEqual(out.shape, (4, 2, num_samples))
                self.assertTrue(np.isfinite(out).all())

    def test_spec_utils_stft_and_multiband_resample_compatibility(self):
        import soundfile as sf
        from lib_v5 import spec_utils

        wave = np.random.RandomState(42).randn(2, 4096).astype(np.float32) * 0.1

        # 1. wave_to_spectrogram_old and stft helpers
        spec_old = spec_utils.wave_to_spectrogram_old(wave, hop_length=512, n_fft=1024)
        self.assertEqual(spec_old.shape[0], 2)
        self.assertTrue(np.isfinite(spec_old).all())

        spec_direct = spec_utils.stft(wave, nfft=1024, hl=512)
        self.assertEqual(spec_direct.shape, spec_old.shape)

        # 2. Multi-band VR model params exercising both separate.loading_mix, SeperateVR.loading_mix, and cmb_spectrogram_to_wave
        mp = type(
            "MockMP",
            (),
            {
                "param": {
                    "bins": 384,
                    "reverse": False,
                    "mid_side": False,
                    "mid_side_b2": False,
                    "stereo_w": False,
                    "pre_filter_start": 0,
                    "pre_filter_stop": 0,
                    "band": {
                        1: {
                            "sr": 11025,
                            "hl": 128,
                            "n_fft": 256,
                            "crop_start": 0,
                            "crop_stop": 128,
                            "lpf_start": 60,
                            "lpf_stop": 100,
                            "hpf_start": 0,
                            "hpf_stop": 0,
                            "res_type": "sinc_fastest",
                        },
                        2: {
                            "sr": 22050,
                            "hl": 256,
                            "n_fft": 512,
                            "crop_start": 0,
                            "crop_stop": 128,
                            "lpf_start": 80,
                            "lpf_stop": 110,
                            "hpf_start": 40,
                            "hpf_stop": 20,
                            "res_type": "sinc_fastest",
                        },
                        3: {
                            "sr": 44100,
                            "hl": 512,
                            "n_fft": 1024,
                            "crop_start": 0,
                            "crop_stop": 128,
                            "lpf_start": 0,
                            "lpf_stop": 0,
                            "hpf_start": 50,
                            "hpf_stop": 25,
                            "res_type": "sinc_fastest",
                        },
                    },
                }
            },
        )()

        # Exercises separate.loading_mix (line 2946) + spec_utils.wave_to_spectrogram (lines 274-275)
        x_spec = separate.loading_mix(wave, mp)
        self.assertEqual(x_spec.shape[0], 2)
        self.assertGreaterEqual(x_spec.shape[1], 384)
        self.assertTrue(np.isfinite(x_spec).all())

        # Exercises spec_utils.cmb_spectrogram_to_wave lower + mid band resample (lines 340, 350)
        reconstructed = spec_utils.cmb_spectrogram_to_wave(x_spec, mp, is_v51_model=True)
        self.assertEqual(reconstructed.shape[0], 2)
        self.assertTrue(np.isfinite(reconstructed).all())

        # Exercises SeperateVR.loading_mix (librosa.load line 2595 + librosa.resample line 2604)
        from gui_data.constants import VR_ARCH_TYPE

        with tempfile.TemporaryDirectory() as td:
            wav_path = os.path.join(td, "vr_test.wav")
            sf.write(wav_path, wave.T, 44100)
            md_vr = MockModelData("dummy_vr.pth")
            md_vr.process_method = VR_ARCH_TYPE
            md_vr.vr_model_param = mp
            md_vr.is_vr_51_model = True
            md_vr.is_gpu_conversion = -1
            md_vr.is_high_end_process = "none"
            md_vr.is_tta = False
            md_vr.is_post_process = False
            md_vr.aggression_setting = 0.05
            md_vr.window_size = 512
            md_vr.batch_size = 1
            md_vr.post_process_threshold = 0.2
            proc_vr = make_mock_process_data()
            proc_vr["audio_file"] = wav_path
            sep_vr = SeperateVR(md_vr, proc_vr)
            vr_spec = sep_vr.loading_mix()
            self.assertEqual(vr_spec.shape[0], 2)
            self.assertEqual(vr_spec.shape[1], x_spec.shape[1])
            self.assertTrue(np.isfinite(vr_spec).all())


if __name__ == "__main__":
    unittest.main()
