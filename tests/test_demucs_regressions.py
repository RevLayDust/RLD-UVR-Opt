"""Regression tests for Demucs ONNX progress, dropdown discovery/naming, GPU/CPU cache isolation, and bag assembly."""

from __future__ import annotations

import io
import os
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
    MODEL_PRECISION_FP16,
    MODEL_PRECISION_FP32,
    OPTION_LIST,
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

    def __init__(self, providers: list[str], stem_values: tuple[float, float, float, float] = (1.0, 2.0, 3.0, 4.0), segment_size: int = 343980):
        self._providers = list(providers)
        self._stem_values = stem_values
        self._segment_size = segment_size

    def get_providers(self) -> list[str]:
        return list(self._providers)

    def get_inputs(self):
        meta = type("InputMeta", (), {"name": "mix", "shape": [1, 2, self._segment_size], "type": "tensor(float)"})()
        return [meta]

    def get_outputs(self):
        meta = type("OutputMeta", (), {"name": "add_67", "shape": [1, 4, 2, self._segment_size], "type": "tensor(float)"})()
        return [meta]

    def run(self, _outputs, feed):
        arr = next(iter(feed.values()))
        seg = arr.shape[-1]
        out = np.zeros((1, 4, 2, seg), dtype=np.float32)
        for ch_idx, marker in enumerate(self._stem_values):
            out[0, ch_idx, :, :] = marker
        return [out]


class TestDemucsProgressRegression(unittest.TestCase):
    """Bug 1: Ensure Demucs ONNX progress stays bounded <= 100% across GUI and CLI consumers."""

    def test_gui_and_cli_progress_never_exceeds_100_percent(self):
        md = MockModelData("htdemucs_ft_vocals.onnx")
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
        md = MockModelData("htdemucs_ft_vocals.onnx")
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
    """Bug 2: Ensure ONNX-first Demucs discovery hides unbacked YAMLs and degrades legacy names safely."""

    def test_discovery_groups_yaml_ensemble_and_hides_missing_weights(self):
        with tempfile.TemporaryDirectory() as td:
            repo_dir = Path(td)
            # Orphan YAML with zero weights -> must be hidden
            (repo_dir / "htdemucs.yaml").write_text("models: ['orphan']\n", encoding="utf-8")
            # Backed ensemble YAML + 4 ONNX stems -> single "(ONNX)" entry
            (repo_dir / "htdemucs_ft.yaml").write_text("models: ['a', 'b', 'c', 'd']\n", encoding="utf-8")
            for stem in ("vocals", "drums", "bass", "other"):
                (repo_dir / f"htdemucs_ft_{stem}.onnx").write_bytes(b"stub")
            # Standalone single ONNX without YAML -> surfaced cleanly
            (repo_dir / "custom_solo.onnx").write_bytes(b"stub")

            entries = discover_demucs_onnx_entries(str(repo_dir))

            self.assertIn("htdemucs_ft (ONNX)", entries)
            self.assertTrue(entries["htdemucs_ft (ONNX)"].endswith("htdemucs_ft.yaml"))
            self.assertIn("custom_solo (ONNX)", entries)
            self.assertTrue(entries["custom_solo (ONNX)"].endswith("custom_solo.onnx"))
            self.assertNotIn("htdemucs (ONNX)", entries)
            self.assertNotIn("htdemucs_ft_vocals (ONNX)", entries)

            # Round-trip resolution and orphan / unknown fallback checks
            ft_path, ft_valid = resolve_demucs_display_to_path("htdemucs_ft (ONNX)", str(repo_dir), discovered_entries=entries)
            self.assertTrue(ft_valid)
            self.assertTrue(ft_path.endswith("htdemucs_ft.yaml"))

            orphan_path, orphan_valid = resolve_demucs_display_to_path(
                "v4 | htdemucs",
                str(repo_dir),
                name_mapper={"htdemucs.yaml": "v4 | htdemucs"},
                discovered_entries=entries,
            )
            self.assertFalse(orphan_valid)
            self.assertTrue(orphan_path.endswith("htdemucs.yaml"))

            missing_path, missing_valid = resolve_demucs_display_to_path(
                CHOOSE_MODEL,
                str(repo_dir),
                discovered_entries=entries,
            )
            self.assertFalse(missing_valid)
            self.assertEqual(missing_path, "")

    def test_real_repo_demucs_discovery(self):
        repo_dir = os.path.join("models", "Demucs_Models", "v3_v4_repo")
        if not os.path.isfile(os.path.join(repo_dir, "htdemucs_ft_vocals.onnx")):
            self.skipTest("Demucs ONNX weights not present in workspace.")

        entries = discover_demucs_onnx_entries(repo_dir)
        self.assertIn("htdemucs_ft (ONNX)", entries)
        # htdemucs.yaml has no weights on disk and must stay hidden
        self.assertNotIn("htdemucs (ONNX)", entries)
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
            "htdemucs_ft_vocals.onnx",
            gpu_session,
            precision_mode=MODEL_PRECISION_FP32,
            device_key="cuda|NvTensorRTRTXExecutionProvider->CUDAExecutionProvider->CPUExecutionProvider",
        )
        # Same path & precision but GPU Conversion OFF -> must miss and evict GPU session
        miss = manager.get_model(
            "htdemucs_ft_vocals.onnx",
            precision_mode=MODEL_PRECISION_FP32,
            device_key="cpu|CPUExecutionProvider",
        )
        self.assertIsNone(miss)
        self.assertEqual(len(manager.cache), 0)

        manager.set_model(
            "htdemucs_ft_vocals.onnx",
            cpu_session,
            precision_mode=MODEL_PRECISION_FP32,
            device_key="cpu|CPUExecutionProvider",
        )
        hit = manager.get_model(
            "htdemucs_ft_vocals.onnx",
            precision_mode=MODEL_PRECISION_FP32,
            device_key="cpu|CPUExecutionProvider",
        )
        self.assertIs(hit, cpu_session)

        # Switching EP or CUDA GPU index must also miss cache
        self.assertIsNone(
            manager.get_model(
                "htdemucs_ft_vocals.onnx",
                precision_mode=MODEL_PRECISION_FP32,
                device_key="cuda|CUDAExecutionProvider->CPUExecutionProvider",
            )
        )

    def test_demucs_gpu_off_never_reuses_cached_gpu_session(self):
        yaml_path = os.path.join("models", "Demucs_Models", "v3_v4_repo", "htdemucs_ft.yaml")
        if not os.path.isfile(yaml_path):
            self.skipTest("htdemucs_ft.yaml not present.")

        gpu_sess = _MockORTSession(["CUDAExecutionProvider", "CPUExecutionProvider"])
        cpu_sess = _MockORTSession(["CPUExecutionProvider"])

        md_gpu = MockModelData(yaml_path)
        md_gpu.primary_stem = VOCAL_STEM
        md_gpu.demucs_stems = VOCAL_STEM
        md_gpu.is_gpu_conversion = 0
        md_gpu.execution_provider = "NvTensorRTRTXExecutionProvider"

        md_cpu = MockModelData(yaml_path)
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
                "models/Demucs_Models/v3_v4_repo/htdemucs_ft_vocals.onnx",
                ["CPUExecutionProvider"],
                policy_fp16,
            )

        self.assertIs(sess, fake_session)
        fp16_mock.assert_not_called()
        ort_mock.assert_called_once_with(
            "models/Demucs_Models/v3_v4_repo/htdemucs_ft_vocals.onnx",
            providers=["CPUExecutionProvider"],
        )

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
    """Proactive hunt regression coverage: bag stems, FP16 policy, missing files, loop resets, constants."""

    def setUp(self):
        MODEL_CACHE.clear_all()

    def tearDown(self):
        MODEL_CACHE.clear_all()

    def test_htdemucs_ft_bag_assembles_each_specialist_model_for_all_stems(self):
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            yaml_path = repo / "htdemucs_ft.yaml"
            yaml_path.write_text("models: ['d', 'b', 'o', 'v']\n", encoding="utf-8")
            stem_files = {}
            for s in ("drums", "bass", "other", "vocals"):
                p = repo / f"htdemucs_ft_{s}.onnx"
                p.write_bytes(b"stub")
                stem_files[str(p.resolve())] = s

            # Each specialist model puts a unique recognizable constant in ALL 4 channels,
            # proving that bag mode picks channel s ONLY from specialist file _s.onnx.
            specialist_sessions = {
                stem_files_key: _MockORTSession(
                    ["CPUExecutionProvider"],
                    stem_values=(val, val, val, val),
                    segment_size=100,
                )
                for stem_files_key, val in (
                    (str((repo / "htdemucs_ft_drums.onnx").resolve()), 11.0),
                    (str((repo / "htdemucs_ft_bass.onnx").resolve()), 22.0),
                    (str((repo / "htdemucs_ft_other.onnx").resolve()), 33.0),
                    (str((repo / "htdemucs_ft_vocals.onnx").resolve()), 44.0),
                )
            }

            def mock_create_session(model_path, providers, policy, allow_fp16=True):
                return specialist_sessions[str(Path(model_path).resolve())]

            md = MockModelData(str(yaml_path))
            md.is_gpu_conversion = -1
            md.demucs_stems = ALL_STEMS
            md.primary_stem = "Primary Stem"
            md.model_precision = MODEL_PRECISION_FP16

            sep = SeperateDemucs(md, make_mock_process_data())
            written_stems = {}
            sep.write_audio = lambda path, data, sr, stem_name=None: written_stems.setdefault(stem_name, data.copy())

            orig_prepare_mix = separate.prepare_mix
            try:
                # Zero-mean unit-std stereo mix so Demucs normalization leaves session markers unchanged
                alt = np.tile(np.array([1.0, -1.0], dtype=np.float32), 40)
                mix_sig = np.stack([alt, alt], axis=0)
                separate.prepare_mix = lambda p: mix_sig

                with mock.patch.object(separate, "create_onnx_session", side_effect=mock_create_session) as create_mock:
                    sep.seperate()

                # Canonical map in UVR is: Bass=0 (22.0), Drums=1 (11.0), Other=2 (33.0), Vocals=3 (44.0)
                self.assertEqual(create_mock.call_count, 4)
                self.assertAlmostEqual(float(written_stems["Bass"].mean()), 22.0, places=3)
                self.assertAlmostEqual(float(written_stems["Drums"].mean()), 11.0, places=3)
                self.assertAlmostEqual(float(written_stems["Other"].mean()), 33.0, places=3)
                self.assertAlmostEqual(float(written_stems["Vocals"].mean()), 44.0, places=3)
                self.assertLessEqual(len(MODEL_CACHE.cache), 1)
            finally:
                separate.prepare_mix = orig_prepare_mix

    def test_htdemucs_ft_single_stem_without_combine_runs_single_model(self):
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            yaml_path = repo / "htdemucs_ft.yaml"
            yaml_path.write_text("models: ['d', 'b', 'o', 'v']\n", encoding="utf-8")
            for s in ("drums", "bass", "other", "vocals"):
                (repo / f"htdemucs_ft_{s}.onnx").write_bytes(b"stub")

            sess = _MockORTSession(["CPUExecutionProvider"], segment_size=100)
            md = MockModelData(str(yaml_path))
            md.is_gpu_conversion = -1
            md.demucs_stems = VOCAL_STEM
            md.primary_stem = VOCAL_STEM
            md.is_demucs_combine_stems = False
            md.model_precision = MODEL_PRECISION_FP32

            sep = SeperateDemucs(md, make_mock_process_data())
            sep.write_audio = lambda *a, **k: None
            orig_prepare_mix = separate.prepare_mix
            try:
                separate.prepare_mix = lambda p: np.ones((2, 80), dtype=np.float32)
                with mock.patch.object(separate, "create_onnx_session", return_value=sess) as create_mock:
                    sep.seperate()
                self.assertEqual(create_mock.call_count, 1)
                self.assertTrue(create_mock.call_args_list[0].args[0].endswith("htdemucs_ft_vocals.onnx"))
            finally:
                separate.prepare_mix = orig_prepare_mix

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
            onnx_path = Path(td) / "htdemucs_ft_vocals.onnx"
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


if __name__ == "__main__":
    unittest.main()
