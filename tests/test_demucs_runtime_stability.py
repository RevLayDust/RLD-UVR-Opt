"""
Runtime stability and callback contract test suite for Demucs ONNX Runtime integration.

Focus Areas:
1. Memory usage and leak verification across 10 sequential separations of synthetic audio.
2. Headless execution verification: zero Tkinter presence, mock headless environment.
3. Progress bar callback contract and resilience: None, deleted, 2-arg, 1-arg, raising TypeError/RuntimeError/Exception.
4. Overlap-add audio chunking edge cases: non-standard input shapes, zero length, overlap parameter bounds.
"""

import gc
import os
import sys
import unittest
from unittest import mock
import numpy as np
import onnxruntime as ort

from separate import (
    SeperateDemucs,
    create_onnx_session,
    SmartPrecisionPolicy,
    MODEL_CACHE,
)
from gui_data.constants import (
    MODEL_PRECISION_FP32,
)
from tests.test_demucs_onnx import (
    MockModelData,
    make_mock_process_data,
    generate_synthetic_stereo_sine,
)

DEMUCS_ONNX_MODEL_PATH = os.path.join(
    "models", "Demucs_Models", "v3_v4_repo", "htdemucs_ft_vocals.onnx"
)

_SHARED_SESSION = None


def get_shared_session():
    """Lazily initialize and share a single ONNX Runtime session across all test fixtures."""
    global _SHARED_SESSION
    if _SHARED_SESSION is None:
        if not os.path.isfile(DEMUCS_ONNX_MODEL_PATH):
            raise unittest.SkipTest(f"Model file not found: {DEMUCS_ONNX_MODEL_PATH}")
        policy = SmartPrecisionPolicy(MODEL_PRECISION_FP32)
        _SHARED_SESSION = create_onnx_session(
            DEMUCS_ONNX_MODEL_PATH, ["CPUExecutionProvider"], policy
        )
    return _SHARED_SESSION


class TestDemucsMemoryStability(unittest.TestCase):
    """
    Empirical memory usage and leak check across sequential ONNX separations.
    """

    @classmethod
    def setUpClass(cls):
        cls.session = get_shared_session()

    def setUp(self):
        self.model_data = MockModelData(DEMUCS_ONNX_MODEL_PATH)
        self.process_data = make_mock_process_data()
        self.separator = SeperateDemucs(self.model_data, self.process_data)
        self.separator.demucs = self.session

    def test_ten_sequential_separations_memory_leak_check(self):
        """
        Execute 10 sequential separations of synthetic audio.
        Verify memory usage remains stable (no compounding memory leak) and all
        outputs are finite with exact shape (4, 2, num_samples).
        """
        import tracemalloc

        # 3 seconds of audio (132,300 samples)
        duration_sec = 3.0
        mix = generate_synthetic_stereo_sine(duration_sec=duration_sec, sample_rate=44100)
        expected_samples = int(duration_sec * 44100)

        tracemalloc.start()
        gc.collect()

        # Warm-up run to initialize ONNX Runtime internal scratch buffers and execution plans
        warmup_out = self.separator.demix_demucs(mix)
        self.assertEqual(warmup_out.shape, (4, 2, expected_samples))
        self.assertTrue(np.isfinite(warmup_out).all())
        del warmup_out
        gc.collect()

        snapshot_start = tracemalloc.take_snapshot()
        memory_usage_samples = []

        try:
            import psutil
            process = psutil.Process(os.getpid())
            get_rss = lambda: process.memory_info().rss
        except ImportError:
            get_rss = lambda: tracemalloc.get_traced_memory()[0]

        initial_rss = get_rss()

        for iteration in range(10):
            # Generate fresh synthetic audio per iteration to prevent buffer caching
            iter_mix = generate_synthetic_stereo_sine(
                duration_sec=duration_sec,
                freq_left=440.0 + iteration * 20.0,
                freq_right=880.0 + iteration * 20.0,
            )
            output = self.separator.demix_demucs(iter_mix)

            self.assertEqual(output.shape, (4, 2, expected_samples))
            self.assertTrue(np.isfinite(output).all(), f"NaN or Inf encountered on iteration {iteration}")

            del output
            del iter_mix
            gc.collect()

            current_rss = get_rss()
            memory_usage_samples.append(current_rss)

        snapshot_end = tracemalloc.take_snapshot()
        tracemalloc.stop()

        # Memory stability analysis
        # Check that memory between iteration 1 and iteration 9 does not exhibit unbounded growth
        # We allow small fluctuations (e.g., Python allocator fragmentation < 25 MB)
        rss_growth_bytes = memory_usage_samples[-1] - memory_usage_samples[1]
        rss_growth_mb = rss_growth_bytes / (1024 * 1024)

        self.assertLess(
            rss_growth_mb,
            25.0,
            f"Excessive memory growth detected across 10 runs: {rss_growth_mb:.2f} MB growth"
        )


class TestDemucsHeadlessExecution(unittest.TestCase):
    """
    Verifies headless execution without Tkinter or GUI display dependencies.
    """

    @classmethod
    def setUpClass(cls):
        cls.session = get_shared_session()

    def test_headless_execution_without_tkinter_or_display(self):
        """
        Verify that SeperateDemucs.demix_demucs() executes successfully when
        Tkinter is completely blocked / poisoned and DISPLAY is absent.
        """
        # Verify tkinter is not currently imported
        self.assertNotIn("tkinter", sys.modules, "Tkinter was already imported prior to test!")

        # Poison tkinter in sys.modules so any attempt to import it raises ModuleNotFoundError
        with mock.patch.dict(sys.modules, {"tkinter": None, "tkinter.ttk": None}):
            # Clear display environment variables
            env_override = {
                "DISPLAY": "",
                "WAYLAND_DISPLAY": "",
            }
            with mock.patch.dict(os.environ, env_override):
                model_data = MockModelData(DEMUCS_ONNX_MODEL_PATH)
                process_data = make_mock_process_data()
                separator = SeperateDemucs(model_data, process_data)
                separator.demucs = self.session

                # Unset GUI progress callback to simulate pure headless CLI runner
                separator.set_progress_bar = None

                mix = generate_synthetic_stereo_sine(duration_sec=1.0)
                # If demix_demucs attempts to import tkinter, it will raise ModuleNotFoundError
                output = separator.demix_demucs(mix)

                self.assertEqual(output.shape, (4, 2, 44100))
                self.assertTrue(np.isfinite(output).all())
                self.assertIsNone(sys.modules["tkinter"], "Tkinter module was replaced during inference!")

        # After exiting block, verify tkinter was not imported
        self.assertNotIn("tkinter", sys.modules, "Tkinter remained in sys.modules after headless inference!")


class TestDemucsProgressBarStress(unittest.TestCase):
    """
    Stress-tests the progress bar callback mechanism in demix_demucs under adversarial inputs:
    - None callback
    - Missing callback attribute
    - 2-arg callback (step, total)
    - 1-arg callback (val)
    - Callback raising TypeError
    - Callback raising RuntimeError / Exception
    """

    @classmethod
    def setUpClass(cls):
        cls.session = get_shared_session()

    def setUp(self):
        self.model_data = MockModelData(DEMUCS_ONNX_MODEL_PATH)
        self.process_data = make_mock_process_data()
        self.separator = SeperateDemucs(self.model_data, self.process_data)
        self.separator.demucs = self.session

    def test_progress_bar_none(self):
        """Verify inference completes cleanly when set_progress_bar is None."""
        self.separator.set_progress_bar = None
        mix = generate_synthetic_stereo_sine(duration_sec=1.5)
        output = self.separator.demix_demucs(mix)
        self.assertEqual(output.shape, (4, 2, 66150))
        self.assertTrue(np.isfinite(output).all())

    def test_progress_bar_attribute_missing(self):
        """Verify inference completes cleanly when set_progress_bar attribute is absent."""
        if hasattr(self.separator, "set_progress_bar"):
            delattr(self.separator, "set_progress_bar")
        mix = generate_synthetic_stereo_sine(duration_sec=1.5)
        output = self.separator.demix_demucs(mix)
        self.assertEqual(output.shape, (4, 2, 66150))
        self.assertTrue(np.isfinite(output).all())

    def test_progress_bar_two_arguments_monotonically_increasing(self):
        """
        Verify 2-argument progress callback conforms to UVR's fraction contract
        (step=0.1, inference_iterations in (0.0, 0.8]) so step + iterations never exceeds 1.0.
        """
        calls = []

        def mock_callback(step, inference_iterations):
            calls.append((step, inference_iterations))

        self.separator.set_progress_bar = mock_callback

        # Test A: Single chunk audio (<= 343980 samples)
        mix_short = generate_synthetic_stereo_sine(duration_sec=2.0)
        _ = self.separator.demix_demucs(mix_short)
        self.assertEqual(len(calls), 1)
        self.assertAlmostEqual(calls[0][0], 0.1, places=5)
        self.assertAlmostEqual(calls[0][1], 0.8, places=5)
        self.assertLessEqual(calls[0][0] + calls[0][1], 1.0)
        self.assertEqual(self.separator.progress_value, 1)

        # Test B: Multi-chunk audio (> 343980 samples, e.g. 10 seconds = 441000 samples)
        calls.clear()
        mix_long = generate_synthetic_stereo_sine(duration_sec=10.0)
        _ = self.separator.demix_demucs(mix_long)

        self.assertGreater(len(calls), 1)
        self.assertEqual(len(calls), self.separator.progress_value)
        prev_total = 0.0
        for step, inference_iterations in calls:
            self.assertAlmostEqual(step, 0.1, places=5)
            self.assertGreater(inference_iterations, 0.0)
            self.assertLessEqual(inference_iterations, 0.8 + 1e-6)
            combined = step + inference_iterations
            self.assertGreaterEqual(combined, prev_total, "Progress fraction did not increase monotonically!")
            self.assertLessEqual(combined, 1.0, "Combined fraction exceeded 1.0 (>100%)!")
            prev_total = combined

        self.assertAlmostEqual(calls[-1][0] + calls[-1][1], 0.9, places=5)

    def test_progress_bar_single_argument_fallback(self):
        """
        Verify fallback to 1-argument progress callback (float in 0.1..0.9) when
        2-argument call raises TypeError.
        """
        calls = []

        def single_arg_callback(val):
            calls.append(val)

        self.separator.set_progress_bar = single_arg_callback

        mix = generate_synthetic_stereo_sine(duration_sec=10.0)
        _ = self.separator.demix_demucs(mix)

        self.assertGreater(len(calls), 1)
        prev_val = 0.0
        for val in calls:
            self.assertIsInstance(val, float)
            self.assertGreaterEqual(val, prev_val)
            self.assertGreater(val, 0.1)
            self.assertLessEqual(val, 0.9 + 1e-6)
            prev_val = val

        self.assertAlmostEqual(calls[-1], 0.9, places=5)

    def test_progress_bar_raising_exception_does_not_crash(self):
        """
        Verify that unexpected exceptions in set_progress_bar (e.g. GUI closed,
        RuntimeError, ValueError) are absorbed without aborting separation.
        """
        def crashing_callback(*args, **kwargs):
            raise RuntimeError("GUI window was closed by user")

        self.separator.set_progress_bar = crashing_callback

        mix = generate_synthetic_stereo_sine(duration_sec=2.0)
        # Must not raise RuntimeError
        output = self.separator.demix_demucs(mix)
        self.assertEqual(output.shape, (4, 2, 88200))
        self.assertTrue(np.isfinite(output).all())


class TestDemucsOverlapAddBoundaryStress(unittest.TestCase):
    """
    Adversarial testing of audio chunking boundary conditions, invalid parameters,
    and dimension formatting.
    """

    @classmethod
    def setUpClass(cls):
        cls.session = get_shared_session()

    def setUp(self):
        self.model_data = MockModelData(DEMUCS_ONNX_MODEL_PATH)
        self.process_data = make_mock_process_data()
        self.separator = SeperateDemucs(self.model_data, self.process_data)
        self.separator.demucs = self.session

    def test_empty_audio_input(self):
        """Verify zero-sample audio returns (4, 2, 0) gracefully."""
        mix = np.zeros((2, 0), dtype=np.float32)
        out = self.separator.demix_demucs(mix)
        self.assertEqual(out.shape, (4, 2, 0))

    def test_single_sample_audio_input(self):
        """Verify ultra-short 1-sample audio separates with center padding."""
        mix = np.array([[0.5], [-0.5]], dtype=np.float32)
        out = self.separator.demix_demucs(mix)
        self.assertEqual(out.shape, (4, 2, 1))
        self.assertTrue(np.isfinite(out).all())

    def test_mono_1d_input_auto_conversion(self):
        """Verify 1D mono input (num_samples,) is auto-converted to 2-channel stereo."""
        mix = np.sin(np.linspace(0, 10, 44100, dtype=np.float32))
        out = self.separator.demix_demucs(mix)
        self.assertEqual(out.shape, (4, 2, 44100))
        self.assertTrue(np.isfinite(out).all())

    def test_transposed_input_auto_conversion(self):
        """Verify transposed input (num_samples, 2) is auto-converted to (2, num_samples)."""
        mix = np.zeros((44100, 2), dtype=np.float32)
        out = self.separator.demix_demucs(mix)
        self.assertEqual(out.shape, (4, 2, 44100))
        self.assertTrue(np.isfinite(out).all())

    def test_single_channel_2d_input_auto_conversion(self):
        """Verify single channel input (1, num_samples) is repeated across stereo channels."""
        mix = np.zeros((1, 44100), dtype=np.float32)
        out = self.separator.demix_demucs(mix)
        self.assertEqual(out.shape, (4, 2, 44100))
        self.assertTrue(np.isfinite(out).all())

    def test_invalid_overlap_parameter_fallback(self):
        """
        Verify that out-of-bounds or invalid overlap values fallback safely to default (0.25).
        """
        mix = generate_synthetic_stereo_sine(duration_sec=9.0)

        # Test negative overlap
        self.separator.overlap = -0.5
        out_neg = self.separator.demix_demucs(mix)
        self.assertEqual(out_neg.shape, (4, 2, int(9.0 * 44100)))

        # Test overlap >= 1.0
        self.separator.overlap = 1.0
        out_one = self.separator.demix_demucs(mix)
        self.assertEqual(out_one.shape, (4, 2, int(9.0 * 44100)))

        # Test non-numeric overlap
        self.separator.overlap = "corrupt"
        out_corrupt = self.separator.demix_demucs(mix)
        self.assertEqual(out_corrupt.shape, (4, 2, int(9.0 * 44100)))

    def test_exact_segment_length_boundary(self):
        """Verify audio exactly equal to segment size (343980 samples) separates cleanly."""
        segment_size = 343980
        mix = generate_synthetic_stereo_sine(duration_sec=segment_size / 44100)
        out = self.separator.demix_demucs(mix)
        self.assertEqual(out.shape, (4, 2, segment_size))
        self.assertTrue(np.isfinite(out).all())


if __name__ == "__main__":
    unittest.main()
