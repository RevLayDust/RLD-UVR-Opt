"""
Adversarial challenge test suite for Milestone 1:
1. Demucs Execution Provider (EP) ladder behavior (CPU, GPU/CUDA, fallback transparency, TRT-RTX ladder).
2. Concurrency and thread safety of MODEL_CACHE under multi-stem YAML ensemble switching.
3. Backward compatibility verification for MDX and VR separator classes.

Constraints:
- Pure English code comments.
- Zero Tkinter imports anywhere in test files.
"""

import os
import io
import sys
import unittest
import threading
import concurrent.futures
from unittest import mock
import numpy as np
import torch
import onnxruntime as ort

import separate
from pathlib import Path
from uvr_cli.model_resolver import build_headless_model_data
from separate import (
    SeperateDemucs,
    SeperateMDX,
    SeperateVR,
    MODEL_CACHE,
    create_onnx_session,
    SmartPrecisionPolicy,
    resolve_demucs_model,
)
from gui_data.constants import (
    DEMUCS_ARCH_TYPE,
    MDX_ARCH_TYPE,
    VR_ARCH_TYPE,
    DEMUCS_V4,
    DEMUCS_4_SOURCE_MAPPER,
    DEMUCS_4_SOURCE_LIST,
    ALL_STEMS,
    VOCAL_STEM,
    INST_STEM,
    DRUM_STEM,
    BASS_STEM,
    OTHER_STEM,
    DEFAULT,
    WAV,
    MODEL_PRECISION_FP32,
    MODEL_PRECISION_FP16,
)
from tests.test_demucs_onnx import MockModelData, make_mock_process_data

DEMUCS_ONNX_MODEL_PATH = os.path.join(
    "models", "Demucs_Models", "v3_v4_repo", "htdemucs_ft_vocals.onnx"
)
DEMUCS_YAML_MODEL_PATH = os.path.join(
    "models", "Demucs_Models", "v3_v4_repo", "htdemucs_ft.yaml"
)


class TestDemucsExecutionProviderLadder(unittest.TestCase):
    """Adversarial stress-testing of Execution Provider negotiation in SeperateDemucs."""

    def setUp(self):
        MODEL_CACHE.clear_all()
        self.orig_prepare_mix = separate.prepare_mix
        separate.prepare_mix = lambda p: np.zeros((2, 1000), dtype=np.float32)

    def tearDown(self):
        separate.prepare_mix = self.orig_prepare_mix
        MODEL_CACHE.clear_all()

    def test_cpu_only_provider_ladder(self):
        """
        Verify that CPU-only configuration selects CPUExecutionProvider,
        successfully initializes an InferenceSession with CPUExecutionProvider,
        and logs active providers without any spurious GPU claims.
        """
        md = MockModelData(DEMUCS_ONNX_MODEL_PATH)
        md.is_gpu_conversion = -1  # CPU mode
        md.execution_provider = "CPUExecutionProvider"

        sep = SeperateDemucs(md, make_mock_process_data())
        self.assertEqual(sep.run_type, ["CPUExecutionProvider"])

        sep.demix_demucs = lambda m: np.zeros((4, 2, 1000), dtype=np.float32)
        sep.write_audio = lambda *a, **k: None

        captured_stdout = io.StringIO()
        with mock.patch("sys.stdout", captured_stdout):
            sep.seperate()

        output_log = captured_stdout.getvalue()
        self.assertIsNotNone(sep.demucs)
        providers = sep.demucs.get_providers()
        self.assertIn("CPUExecutionProvider", providers)
        self.assertNotIn("CUDAExecutionProvider", providers)
        # Verify precision report logs execution provider
        self.assertIn("execution_provider: ['CPUExecutionProvider']", output_log)
        self.assertIn("active_providers: ['CPUExecutionProvider']", output_log)

    def test_cuda_provider_ladder_when_gpu_available(self):
        """
        Verify that when GPU is available and requested, SeperateDemucs configures
        CUDAExecutionProvider in run_type, acquires a CUDA-backed session, and logs it.
        """
        if not torch.cuda.is_available() or "CUDAExecutionProvider" not in ort.get_available_providers():
            self.skipTest("CUDA GPU / CUDAExecutionProvider not available in this test environment.")

        md = MockModelData(DEMUCS_ONNX_MODEL_PATH)
        md.is_gpu_conversion = 0  # GPU mode
        md.device_set = "0"
        md.execution_provider = "CUDAExecutionProvider"

        sep = SeperateDemucs(md, make_mock_process_data())
        # Verify provider ladder ordering: CUDA options first, then CPU fallback
        self.assertIsInstance(sep.run_type, list)
        self.assertEqual(sep.run_type[0][0], "CUDAExecutionProvider")
        self.assertEqual(sep.run_type[1], "CPUExecutionProvider")

        sep.demix_demucs = lambda m: np.zeros((4, 2, 1000), dtype=np.float32)
        sep.write_audio = lambda *a, **k: None

        captured_stdout = io.StringIO()
        with mock.patch("sys.stdout", captured_stdout):
            sep.seperate()

        output_log = captured_stdout.getvalue()
        self.assertIsNotNone(sep.demucs)
        providers = sep.demucs.get_providers()
        self.assertEqual(providers[0], "CUDAExecutionProvider")
        self.assertIn("CUDAExecutionProvider", output_log)

    def test_gpu_fallback_transparency_and_warning(self):
        """
        Adversarially simulate GPU failure where CUDA was requested but the active provider
        fell back to CPUExecutionProvider. Ensure clear warning is emitted and no silent GPU claim occurs.
        """
        md = MockModelData(DEMUCS_ONNX_MODEL_PATH)
        md.is_gpu_conversion = 0
        md.execution_provider = "CUDAExecutionProvider"

        sep = SeperateDemucs(md, make_mock_process_data())
        sep.demix_demucs = lambda m: np.zeros((4, 2, 1000), dtype=np.float32)
        sep.write_audio = lambda *a, **k: None

        # Mock create_onnx_session to simulate fallback to CPU session
        cpu_session = ort.InferenceSession(
            os.path.abspath(DEMUCS_ONNX_MODEL_PATH),
            providers=["CPUExecutionProvider"]
        )

        with mock.patch("separate.create_onnx_session", return_value=cpu_session):
            captured_stdout = io.StringIO()
            with mock.patch("sys.stdout", captured_stdout):
                sep.seperate()

            output_log = captured_stdout.getvalue()
            # Assert that the warning is clearly logged
            self.assertIn("[DEMUCS-ONNX] [WARN] GPU execution requested in run_type", output_log)
            self.assertIn("Falling back to CPU execution", output_log)
            self.assertEqual(sep.demucs.get_providers(), ["CPUExecutionProvider"])

    def test_trt_rtx_provider_ladder_configuration(self):
        """
        Verify that when NvTensorRTRTXExecutionProvider is requested, the ladder is built
        in exact priority order: NvTensorRTRTXExecutionProvider -> CUDAExecutionProvider -> CPUExecutionProvider.
        """
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available to configure GPU provider ladder.")

        md = MockModelData(DEMUCS_ONNX_MODEL_PATH)
        md.is_gpu_conversion = 0
        md.device_set = "0"
        md.execution_provider = "NvTensorRTRTXExecutionProvider"

        sep = SeperateDemucs(md, make_mock_process_data())
        self.assertEqual(len(sep.run_type), 3)
        self.assertEqual(sep.run_type[0], "NvTensorRTRTXExecutionProvider")
        self.assertEqual(sep.run_type[1][0], "CUDAExecutionProvider")
        self.assertEqual(sep.run_type[2], "CPUExecutionProvider")


class TestDemucsModelCacheConcurrency(unittest.TestCase):
    """Adversarial stress-testing of MODEL_CACHE under multi-threaded concurrency and multi-stem YAML switching."""

    def setUp(self):
        MODEL_CACHE.clear_all()

    def tearDown(self):
        MODEL_CACHE.clear_all()

    def test_concurrent_same_stem_retrieval(self):
        """
        Stress test 20 concurrent worker threads querying and setting the same model key.
        Ensures thread safety with zero deadlocks and zero exceptions.
        """
        errors = []
        sessions_retrieved = []
        model_file = os.path.abspath(DEMUCS_ONNX_MODEL_PATH)

        # Pre-populate cache
        session_init = ort.InferenceSession(model_file, providers=["CPUExecutionProvider"])
        MODEL_CACHE.set_model(model_file, session_init, size_bytes=100, precision_mode=MODEL_PRECISION_FP32)

        def worker(thread_id):
            try:
                for _ in range(25):
                    s = MODEL_CACHE.get_model(model_file, precision_mode=MODEL_PRECISION_FP32)
                    if s is not None:
                        sessions_retrieved.append(s)
            except Exception as e:
                errors.append((thread_id, e))

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(len(errors), 0, f"Thread errors encountered: {errors}")
        self.assertGreater(len(sessions_retrieved), 0)
        # All retrieved sessions must be the identical resident session object
        for s in sessions_retrieved:
            self.assertIs(s, session_init)

    def test_concurrent_multi_stem_yaml_switching_and_isolation(self):
        """
        Adversarially stress test 30 concurrent threads requesting different stems
        (Vocals, Drums, Bass, Other) of the YAML ensemble model.
        Verify that no cross-stem contamination occurs and no dictionary mutation crash happens.
        """
        stems = ["vocals", "drums", "bass", "other"]
        resolved_stems = {}
        sessions_map = {}

        for stem in stems:
            _, _, stem_dict = resolve_demucs_model(DEMUCS_YAML_MODEL_PATH, primary_stem=stem.capitalize())
            resolved_file = stem_dict.get(stem)
            self.assertIsNotNone(resolved_file, f"Missing stem ONNX for {stem}")
            resolved_stems[stem] = resolved_file
            # Create a mock or lightweight session object identified by stem name
            sessions_map[stem] = f"SessionFor_{stem}"

        errors = []
        contamination_count = 0

        def worker(thread_idx):
            nonlocal contamination_count
            try:
                for cycle in range(20):
                    target_stem = stems[(thread_idx + cycle) % len(stems)]
                    target_key = resolved_stems[target_stem]
                    target_session = sessions_map[target_stem]

                    # Read or Write
                    cached = MODEL_CACHE.get_model(target_key, precision_mode=MODEL_PRECISION_FP32)
                    if cached is not None:
                        # Check stem isolation: if we got a cached session, it MUST be the requested one!
                        if cached != target_session:
                            contamination_count += 1
                    else:
                        MODEL_CACHE.set_model(
                            target_key,
                            target_session,
                            size_bytes=1000,
                            precision_mode=MODEL_PRECISION_FP32
                        )
            except Exception as e:
                errors.append((thread_idx, e))

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(30)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(len(errors), 0, f"Concurrent switching encountered errors: {errors}")
        self.assertEqual(
            contamination_count,
            0,
            f"Adversarial cache collision detected: {contamination_count} cross-stem contaminations occurred!"
        )

    def test_concurrent_clear_all_and_eviction_under_heavy_load(self):
        """
        Stress test concurrent operations while clear_all() and evict_if_necessary()
        are being called asynchronously by background threads.
        """
        stop_event = threading.Event()
        errors = []

        def reader_writer(thread_id):
            key = os.path.abspath(DEMUCS_ONNX_MODEL_PATH)
            dummy_obj = f"DummySession_{thread_id}"
            try:
                while not stop_event.is_set():
                    cached = MODEL_CACHE.get_model(key, precision_mode=MODEL_PRECISION_FP32)
                    if cached is None:
                        MODEL_CACHE.set_model(key, dummy_obj, size_bytes=10, precision_mode=MODEL_PRECISION_FP32)
            except Exception as e:
                errors.append((thread_id, e))

        def purger(thread_id):
            try:
                while not stop_event.is_set():
                    MODEL_CACHE.clear_all()
                    MODEL_CACHE.evict_if_necessary()
            except Exception as e:
                errors.append((thread_id, e))

        workers = [threading.Thread(target=reader_writer, args=(i,)) for i in range(15)]
        purgers = [threading.Thread(target=purger, args=(i + 100,)) for i in range(5)]

        for t in workers + purgers:
            t.start()

        # Let the stress run for 1.5 seconds under high contention
        import time
        time.sleep(1.5)
        stop_event.set()

        for t in workers + purgers:
            t.join()

        self.assertEqual(len(errors), 0, f"Concurrency under purge encountered errors: {errors}")


class TestDemucsBackwardCompatibility(unittest.TestCase):
    """Verify SeperateMDX and SeperateVR remain completely functional and regression-free."""

    def test_seperate_mdx_backward_compatibility(self):
        """Verify SeperateMDX initializes and configures without interference."""
        mdx_path = Path("models/MDX_Net_Models/UVR-MDX-NET-Inst_HQ_4.onnx")
        if not mdx_path.is_file():
            self.skipTest(f"MDX model file not found: {mdx_path}")
        md = build_headless_model_data(mdx_path, MDX_ARCH_TYPE)
        sep_mdx = SeperateMDX(md, make_mock_process_data())
        self.assertIsInstance(sep_mdx, SeperateMDX)
        self.assertEqual(sep_mdx.process_method, MDX_ARCH_TYPE)
        self.assertEqual(sep_mdx.hop, 1024)

    def test_seperate_vr_backward_compatibility(self):
        """Verify SeperateVR initializes and configures without interference."""
        vr_path = Path("models/VR_Models/UVR-DeEcho-DeReverb.pth")
        if not vr_path.is_file():
            self.skipTest(f"VR model file not found: {vr_path}")
        md = build_headless_model_data(vr_path, VR_ARCH_TYPE)
        sep_vr = SeperateVR(md, make_mock_process_data())
        self.assertIsInstance(sep_vr, SeperateVR)
        self.assertEqual(sep_vr.process_method, VR_ARCH_TYPE)


if __name__ == "__main__":
    unittest.main()
