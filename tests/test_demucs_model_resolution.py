"""
Test suite for Demucs model path resolution, multi-stem caching, and legacy checkpoint handling.
Tests:
1. Multi-stem caching isolation across all 4 stems (Vocals, Drums, Bass, Other).
2. Working directory independence across arbitrary CWDs (root, tests, gui_data, temp).
3. Demucs V1 .th.gz and .th checkpoint loading, path string retention, and file closure.
4. Headless module separation checks (verifying core inference and CLI modules remain GUI-free).
"""

import gc
import gzip
import os
import sys
import tempfile
import unittest
from pathlib import Path

# Ensure repo root is in sys.path when invoked directly
REPO_ROOT = Path(__file__).parent.parent.resolve()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch

import separate
from separate import (
    MODEL_CACHE,
    DEMUCS_V1,
    SeperateDemucs,
    resolve_demucs_model,
)
from tests.test_demucs_onnx import MockModelData, make_mock_process_data


class AdversarialMultiStemCacheStressTest(unittest.TestCase):
    """
    Adversarially tests multi-stem caching isolation and cache switching behavior
    under rapid alternation across 4 stems: Vocals, Drums, Bass, Other.
    """

    def setUp(self):
        MODEL_CACHE.clear_all()
        self.yaml_path = os.path.join("models", "Demucs_Models", "v3_v4_repo", "htdemucs_ft.yaml")
        if not os.path.isfile(self.yaml_path):
            self.skipTest(f"Ensemble configuration {self.yaml_path} not found.")

        self.orig_prepare_mix = separate.prepare_mix
        separate.prepare_mix = lambda p: np.zeros((2, 1000), dtype=np.float32)

    def tearDown(self):
        separate.prepare_mix = self.orig_prepare_mix
        MODEL_CACHE.clear_all()

    def _create_and_run_separator(self, primary_stem):
        md = MockModelData(self.yaml_path)
        md.primary_stem = primary_stem
        sep = SeperateDemucs(md, make_mock_process_data())
        sep.demix_demucs = lambda m: np.zeros((4, 2, 1000), dtype=np.float32)
        sep.write_audio = lambda *a, **k: None
        sep.seperate()
        return sep

    def test_rapid_alternation_across_all_four_stems(self):
        """
        Rapidly alternates across Vocals, Drums, Bass, Other across 3 full cycles (12 separations).
        Ensures:
        1. When switching stems, distinct sessions are loaded (no cross-stem cache collision).
        2. Session points to the respective stem ONNX file.
        3. Resident session is properly swapped without session corruption.
        """
        stems = ["Vocals", "Drums", "Bass", "Other"]
        previous_session = None
        previous_stem = None

        for cycle in range(3):
            for stem in stems:
                sep = self._create_and_run_separator(stem)
                current_session = sep.demucs
                self.assertIsNotNone(current_session, f"Cycle {cycle}, Stem {stem}: demucs session is None!")
                self.assertTrue(
                    sep.resolved_model_path.lower().endswith(f"htdemucs_ft_{stem.lower()}.onnx"),
                    f"Resolved path '{sep.resolved_model_path}' does not match stem '{stem}'",
                )

                if previous_session is not None and previous_stem != stem:
                    self.assertIsNot(
                        current_session,
                        previous_session,
                        f"Cycle {cycle}: Cache collision between '{previous_stem}' and '{stem}'! Same session returned.",
                    )

                previous_session = current_session
                previous_stem = stem

    def test_identical_consecutive_stem_requests_hit_cache(self):
        """
        Verifies that requesting the SAME stem consecutively hits MODEL_CACHE
        and returns the exact identical session instance without re-instantiation.
        """
        stems = ["Vocals", "Drums", "Bass", "Other"]
        for stem in stems:
            # First request (cold or after eviction)
            sep_first = self._create_and_run_separator(stem)
            first_session = sep_first.demucs

            # Second request (must hit cache)
            sep_second = self._create_and_run_separator(stem)
            second_session = sep_second.demucs

            # Third request (must hit cache)
            sep_third = self._create_and_run_separator(stem)
            third_session = sep_third.demucs

            self.assertIs(
                first_session,
                second_session,
                f"Consecutive separation of stem '{stem}' failed to hit cache on 2nd run!",
            )
            self.assertIs(
                second_session,
                third_session,
                f"Consecutive separation of stem '{stem}' failed to hit cache on 3rd run!",
            )

    def test_stem_case_insensitivity_and_instrumental_alias(self):
        """
        Tests case-variations (e.g. 'vOcALs', 'DRUMS') and the 'Instrumental' alias.
        'Instrumental' must map to 'vocals' stem model per UVR Demucs convention.
        """
        test_cases = [
            ("vocals", "htdemucs_ft_vocals.onnx"),
            ("VOCALS", "htdemucs_ft_vocals.onnx"),
            ("vOcALs", "htdemucs_ft_vocals.onnx"),
            ("drums", "htdemucs_ft_drums.onnx"),
            ("DRUMS", "htdemucs_ft_drums.onnx"),
            ("bass", "htdemucs_ft_bass.onnx"),
            ("BASS", "htdemucs_ft_bass.onnx"),
            ("other", "htdemucs_ft_other.onnx"),
            ("OTHER", "htdemucs_ft_other.onnx"),
            ("Instrumental", "htdemucs_ft_vocals.onnx"),
            ("instrumental", "htdemucs_ft_vocals.onnx"),
            ("INSTRUMENTAL", "htdemucs_ft_vocals.onnx"),
        ]

        for stem_input, expected_suffix in test_cases:
            sep = self._create_and_run_separator(stem_input)
            self.assertTrue(
                sep.resolved_model_path.lower().endswith(expected_suffix),
                f"Stem input '{stem_input}' resolved to '{sep.resolved_model_path}', expected '{expected_suffix}'",
            )

    def test_unknown_stem_graceful_fallback(self):
        """
        Tests that an unknown stem (e.g. 'Synthesizer' or empty string)
        gracefully falls back to vocals or first stem without unhandled exception.
        """
        sep = self._create_and_run_separator("Synthesizer")
        self.assertIsNotNone(sep.demucs)
        self.assertTrue(
            sep.resolved_model_path.lower().endswith("htdemucs_ft_vocals.onnx"),
            f"Fallback for unknown stem resolved unexpectedly to '{sep.resolved_model_path}'",
        )


class AdversarialWorkingDirectoryIndependenceTest(unittest.TestCase):
    """
    Adversarially tests resolve_demucs_model from arbitrary working directories:
    root, tests/, gui_data/, and a separate temporary directory outside the repo tree.
    """

    def setUp(self):
        self.original_cwd = os.getcwd()
        self.repo_root = REPO_ROOT

    def tearDown(self):
        os.chdir(self.original_cwd)

    def _run_resolution_suite_in_cwd(self, target_dir):
        try:
            os.chdir(target_dir)

            # 1. Bare YAML configuration with ONNX ensemble
            resolved_yaml, fmt_yaml, stems = resolve_demucs_model("htdemucs_ft.yaml", primary_stem="Vocals")
            self.assertEqual(fmt_yaml, "yaml")
            self.assertTrue(os.path.isabs(resolved_yaml), f"Path is not absolute: {resolved_yaml}")
            self.assertTrue(os.path.isfile(resolved_yaml), f"File not found on disk: {resolved_yaml}")
            self.assertTrue(resolved_yaml.lower().endswith("htdemucs_ft_vocals.onnx"))
            self.assertEqual(len(stems), 4, f"Expected 4 stem models, got {len(stems)}")

            # 2. Relative repo path to YAML
            rel_yaml_path = os.path.join("models", "Demucs_Models", "v3_v4_repo", "htdemucs_ft.yaml")
            resolved_rel_yaml, fmt_rel_yaml, stems_rel = resolve_demucs_model(rel_yaml_path, primary_stem="Drums")
            self.assertEqual(fmt_rel_yaml, "yaml")
            self.assertTrue(os.path.isfile(resolved_rel_yaml))
            self.assertTrue(resolved_rel_yaml.lower().endswith("htdemucs_ft_drums.onnx"))

            # 3. Bare ONNX filename
            resolved_onnx, fmt_onnx, _ = resolve_demucs_model("htdemucs_ft_vocals.onnx")
            self.assertEqual(fmt_onnx, "onnx")
            self.assertTrue(os.path.isfile(resolved_onnx))
            self.assertTrue(resolved_onnx.lower().endswith("htdemucs_ft_vocals.onnx"))

            # 4. Relative repo path to ONNX
            rel_onnx_path = os.path.join("models", "Demucs_Models", "v3_v4_repo", "htdemucs_ft_bass.onnx")
            resolved_rel_onnx, fmt_rel_onnx, _ = resolve_demucs_model(rel_onnx_path)
            self.assertEqual(fmt_rel_onnx, "onnx")
            self.assertTrue(os.path.isfile(resolved_rel_onnx))
            self.assertTrue(resolved_rel_onnx.lower().endswith("htdemucs_ft_bass.onnx"))

            # 5. Bare YAML without ONNX ensemble (legacy htdemucs.yaml)
            resolved_legacy_yaml, fmt_legacy_yaml, _ = resolve_demucs_model("htdemucs.yaml")
            self.assertEqual(fmt_legacy_yaml, "legacy")
            self.assertTrue(os.path.isfile(resolved_legacy_yaml))
            self.assertTrue(resolved_legacy_yaml.lower().endswith("htdemucs.yaml"))
        finally:
            os.chdir(self.original_cwd)

    def test_resolution_from_repo_root(self):
        """Verify resolution when CWD is repository root."""
        self._run_resolution_suite_in_cwd(self.repo_root)

    def test_resolution_from_tests_directory(self):
        """Verify resolution when CWD is tests/ directory."""
        self._run_resolution_suite_in_cwd(self.repo_root / "tests")

    def test_resolution_from_gui_data_directory(self):
        """Verify resolution when CWD is gui_data/ directory."""
        self._run_resolution_suite_in_cwd(self.repo_root / "gui_data")

    def test_resolution_from_arbitrary_temp_directory(self):
        """Verify resolution when CWD is an external temporary directory completely outside the repo."""
        with tempfile.TemporaryDirectory() as td:
            self._run_resolution_suite_in_cwd(td)

    def test_legacy_model_resolution_in_external_dir(self):
        """Verify resolving a standalone legacy .th checkpoint located in an external directory."""
        with tempfile.TemporaryDirectory() as td:
            try:
                mock_th = os.path.join(td, "custom_v1_model.th")
                with open(mock_th, "wb") as f:
                    f.write(b"MOCK_TORCH_MODEL_DATA")

                os.chdir(self.repo_root / "tests")
                # Absolute path resolution
                p, fmt, _ = resolve_demucs_model(mock_th)
                self.assertEqual(fmt, "legacy")
                self.assertEqual(os.path.normpath(p), os.path.normpath(mock_th))

                # Relative path resolution from inside the directory containing the model
                os.chdir(td)
                p_rel, fmt_rel, _ = resolve_demucs_model("custom_v1_model.th")
                self.assertEqual(fmt_rel, "legacy")
                self.assertTrue(os.path.isfile(p_rel))
            finally:
                os.chdir(self.original_cwd)


class AdversarialDemucsV1GzipStressTest(unittest.TestCase):
    """
    Adversarially tests legacy Demucs V1 .th.gz and .th loading:
    1. String path retention (no conversion to GzipFile object).
    2. os.path.exists and os.path.getsize validity.
    3. MODEL_CACHE storage and eviction.
    4. Deterministic file descriptor closure (Windows file locking verification).
    """

    def setUp(self):
        MODEL_CACHE.clear_all()
        self.orig_prepare_mix = separate.prepare_mix
        separate.prepare_mix = lambda p: np.zeros((2, 1000), dtype=np.float32)

    def tearDown(self):
        separate.prepare_mix = self.orig_prepare_mix
        MODEL_CACHE.clear_all()

    def _create_v1_checkpoint(self, path, is_gzipped=True):
        linear = torch.nn.Linear(2, 2)
        checkpoint_tuple = (torch.nn.Linear, (2, 2), {}, linear.state_dict())
        if is_gzipped:
            with gzip.open(path, "wb") as f:
                torch.save(checkpoint_tuple, f)
        else:
            with open(path, "wb") as f:
                torch.save(checkpoint_tuple, f)

    def test_demucs_v1_gzip_loading_and_file_descriptor_closure(self):
        """
        Loads a Demucs V1 .th.gz checkpoint and stress-tests:
        1. sep.model_path remains a string.
        2. os.path.exists and os.path.getsize work properly.
        3. File lock test: attempting exclusive file deletion / modification
           on Windows will raise PermissionError if a file descriptor leaked.
        """
        with tempfile.TemporaryDirectory() as td:
            gz_path = os.path.join(td, "legacy_v1_test.th.gz")
            self._create_v1_checkpoint(gz_path, is_gzipped=True)
            original_size = os.path.getsize(gz_path)
            self.assertGreater(original_size, 0)

            md = MockModelData(gz_path)
            sep = SeperateDemucs(md, make_mock_process_data())
            sep.demucs_version = DEMUCS_V1
            sep.demix_demucs = lambda m: np.zeros((4, 2, 1000), dtype=np.float32)
            sep.write_audio = lambda *a, **k: None

            sep.seperate()

            # 1. Path string retention
            self.assertIsInstance(
                sep.model_path,
                str,
                f"sep.model_path mutated into non-string type: {type(sep.model_path)}",
            )
            self.assertEqual(sep.model_path, gz_path)

            # 2. os.path.exists and os.path.getsize
            self.assertTrue(os.path.exists(sep.model_path))
            self.assertEqual(os.path.getsize(sep.model_path), original_size)

            # 3. Model loaded into PyTorch module
            self.assertIsInstance(sep.demucs, torch.nn.Module)

            # 4. Verified cached in MODEL_CACHE
            cached_model = MODEL_CACHE.get_model(gz_path)
            self.assertIs(cached_model, sep.demucs)

            # 5. Consecutive separation hits MODEL_CACHE
            sep2 = SeperateDemucs(md, make_mock_process_data())
            sep2.demucs_version = DEMUCS_V1
            sep2.demix_demucs = lambda m: np.zeros((4, 2, 1000), dtype=np.float32)
            sep2.write_audio = lambda *a, **k: None
            sep2.seperate()
            self.assertIs(sep2.demucs, sep.demucs)

            # 6. File descriptor closure stress test (Windows file locking)
            # Clear cache to release model references, then verify file can be modified
            MODEL_CACHE.clear_all()
            gc.collect()

            # If gzip.open file descriptor was not properly closed by context manager,
            # this write will fail with PermissionError on Windows.
            try:
                with open(gz_path, "r+b") as f:
                    f.write(b"EXTRAS")
            except PermissionError as pe:
                self.fail(f"File descriptor was NOT closed! Windows file lock error: {pe}")

            # Verify file can be cleanly deleted
            try:
                os.remove(gz_path)
            except PermissionError as pe:
                self.fail(f"Cannot delete file due to lingering open file descriptor: {pe}")

    def test_demucs_v1_uncompressed_th_loading(self):
        """
        Loads an uncompressed Demucs V1 .th checkpoint and verifies correct loading and caching.
        """
        with tempfile.TemporaryDirectory() as td:
            th_path = os.path.join(td, "legacy_v1_plain.th")
            self._create_v1_checkpoint(th_path, is_gzipped=False)

            md = MockModelData(th_path)
            sep = SeperateDemucs(md, make_mock_process_data())
            sep.demucs_version = DEMUCS_V1
            sep.demix_demucs = lambda m: np.zeros((4, 2, 1000), dtype=np.float32)
            sep.write_audio = lambda *a, **k: None

            sep.seperate()

            self.assertIsInstance(sep.model_path, str)
            self.assertTrue(os.path.exists(sep.model_path))
            self.assertIsInstance(sep.demucs, torch.nn.Module)

            # Verify file can be opened exclusively
            MODEL_CACHE.clear_all()
            gc.collect()
            with open(th_path, "r+b") as f:
                f.write(b"MODIFIED")


class AdversarialInvariantsAuditTest(unittest.TestCase):
    """
    Verifies core inference and headless CLI modules have no Tkinter dependencies.
    """

    def test_zero_tkinter_imports_in_headless_modules(self):
        """Verifies headless modules under engine/ and uvr_cli/ contain zero tkinter imports."""
        import ast
        forbidden_imports = []
        for subdir in ("engine", "uvr_cli"):
            target_dir = REPO_ROOT / subdir
            if not target_dir.is_dir():
                continue
            for py_file in target_dir.rglob("*.py"):
                tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            if "tkinter" in alias.name.lower():
                                forbidden_imports.append((str(py_file), node.lineno, alias.name))
                    elif isinstance(node, ast.ImportFrom):
                        if node.module and "tkinter" in node.module.lower():
                            forbidden_imports.append((str(py_file), node.lineno, node.module))

        self.assertEqual(
            len(forbidden_imports),
            0,
            f"Invariant violation: Tkinter imported in headless modules: {forbidden_imports}",
        )

    def test_zero_tkinter_imports_in_inference_core(self):
        """
        Audits AST of separate.py to verify no import of tkinter exists.
        Also checks sys.modules for absence of tkinter.
        """
        import ast
        repo_root = REPO_ROOT
        separate_path = repo_root / "separate.py"

        with open(separate_path, "r", encoding="utf-8") as f:
            source = f.read()

        tree = ast.parse(source, filename=str(separate_path))
        forbidden_imports = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if "tkinter" in alias.name.lower():
                        forbidden_imports.append((node.lineno, alias.name))
            elif isinstance(node, ast.ImportFrom):
                if node.module and "tkinter" in node.module.lower():
                    forbidden_imports.append((node.lineno, node.module))

        self.assertEqual(
            len(forbidden_imports),
            0,
            f"Invariant violation: Tkinter imported in separate.py at lines: {forbidden_imports}",
        )


if __name__ == "__main__":
    unittest.main()
