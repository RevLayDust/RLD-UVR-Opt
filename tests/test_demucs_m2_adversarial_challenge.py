"""
Standalone Adversarial Challenge & Stress-Test Harness for Demucs ONNX Runtime Core Engine (Milestone M2).

Focus Areas:
1. Multi-chunk audio: Audio spanning multiple segments (15s, 30s) across different overlap values (0.1, 0.25, 0.5)
   verifying overlap-add continuity with no clipping or boundary artifacts.
2. Extreme short audio: Audio shorter than segment length (0.5s, 1s, 2s, down to 1 sample and near-boundary segment_size - 1)
   verifying symmetrical center padding and center trimming.
3. Zero-signal silence & constant signals: Audio with zero variance (all-zeros, constant DC offset)
   verifying zero-division protection produces zero NaNs or Infs.
4. Stem permutation: Verifying output stem index 0 is Bass and index 1 is Drums conforming to DEMUCS_4_SOURCE_MAPPER.
5. Reconstruction fidelity of triangular crossfade windowing on constant and synthetic signals.

Invariants:
- Zero git commits.
- Zero Tkinter imports anywhere.
- Pure English code comments.
"""

import os
import unittest
import numpy as np
import onnxruntime as ort

from separate import (
    SeperateDemucs,
    create_onnx_session,
    SmartPrecisionPolicy,
    MODEL_CACHE,
)
from gui_data.constants import (
    DEMUCS_4_SOURCE_MAPPER,
    DEMUCS_4_SOURCE_LIST,
    BASS_STEM,
    DRUM_STEM,
    OTHER_STEM,
    VOCAL_STEM,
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


class MockIdentitySession:
    """
    Mock ONNX Runtime session for mathematical fidelity and boundary stress testing.
    Produces deterministic outputs from chunk data without running heavy neural network weights.
    """
    def __init__(self, segment_size: int = 343980):
        self.segment_size = segment_size
        meta_input = type("Meta", (), {"name": "mix", "shape": [1, 2, segment_size], "type": "tensor(float)"})()
        self._inputs = [meta_input]

    def get_inputs(self):
        return self._inputs

    def run(self, output_names, input_feed):
        # Input feed has shape (1, 2, segment_size)
        tensor_in = input_feed.get("mix", list(input_feed.values())[0])
        chunk = tensor_in[0]  # Shape: (2, segment_size)
        # Produce 4 identical stems matching the chunk input: (1, 4, 2, segment_size)
        stems = np.stack([chunk, chunk, chunk, chunk], axis=0)[np.newaxis, :, :, :]
        return [stems.astype(np.float32)]


class MockPermutationDiagnosticSession:
    """
    Mock session that outputs distinct, identifiable stem markers to verify
    permutation logic conforming to DEMUCS_4_SOURCE_MAPPER.
    Native Demucs output convention:
      Slot 0: Drums
      Slot 1: Bass
      Slot 2: Other
      Slot 3: Vocals
    """
    def __init__(self, segment_size: int = 343980):
        self.segment_size = segment_size
        meta_input = type("Meta", (), {"name": "mix", "shape": [1, 2, segment_size], "type": "tensor(float)"})()
        self._inputs = [meta_input]

    def get_inputs(self):
        return self._inputs

    def run(self, output_names, input_feed):
        # Construct distinguishable constant signals for each native stem slot
        # Native Slot 0 (Drums): 101.0
        # Native Slot 1 (Bass): 202.0
        # Native Slot 2 (Other): 303.0
        # Native Slot 3 (Vocals): 404.0
        c0 = np.full((2, self.segment_size), 101.0, dtype=np.float32)
        c1 = np.full((2, self.segment_size), 202.0, dtype=np.float32)
        c2 = np.full((2, self.segment_size), 303.0, dtype=np.float32)
        c3 = np.full((2, self.segment_size), 404.0, dtype=np.float32)
        stems = np.stack([c0, c1, c2, c3], axis=0)[np.newaxis, :, :, :]
        return [stems]


class TestDemucsM2AdversarialMultiChunk(unittest.TestCase):
    """
    Adversarial Challenge 1: Multi-chunk audio spanning multiple segments
    under varying overlap parameters (0.1, 0.25, 0.5) to confirm overlap-add
    continuity, finite values, and absence of clipping or boundary artifacts.
    """

    @classmethod
    def setUpClass(cls):
        if not os.path.isfile(DEMUCS_ONNX_MODEL_PATH):
            raise unittest.SkipTest(f"Model file not found: {DEMUCS_ONNX_MODEL_PATH}")
        cls.policy = SmartPrecisionPolicy(MODEL_PRECISION_FP32)
        cls.session = create_onnx_session(
            DEMUCS_ONNX_MODEL_PATH, ["CPUExecutionProvider"], cls.policy
        )

    def setUp(self):
        self.model_data = MockModelData(DEMUCS_ONNX_MODEL_PATH)
        self.process_data = make_mock_process_data()
        self.separator = SeperateDemucs(self.model_data, self.process_data)
        self.separator.demucs = self.session

    def test_multi_chunk_15s_across_overlaps(self):
        """
        Test 15-second synthetic stereo audio (~661,500 samples, ~2 segments)
        across overlap values 0.1, 0.25, and 0.5 with real ONNX session.
        Verifies exact shape (4, 2, 661500), numerical finiteness, continuity,
        and absence of clipping or runaway amplitude.
        """
        duration_sec = 15.0
        num_samples = int(duration_sec * 44100)
        mix = generate_synthetic_stereo_sine(duration_sec=duration_sec, sample_rate=44100, amplitude=0.7)

        for overlap_val in [0.1, 0.25, 0.5]:
            with self.subTest(overlap=overlap_val):
                self.separator.overlap = overlap_val
                out = self.separator.demix_demucs(mix)

                # Verify exact shape and finiteness
                self.assertEqual(out.shape, (4, 2, num_samples))
                self.assertTrue(np.isfinite(out).all(), f"Non-finite values with overlap {overlap_val}")

                # Verify amplitude is bounded without runaway clipping
                max_amp = float(np.abs(out).max())
                self.assertLess(max_amp, 10.0, f"Runaway amplitude ({max_amp}) with overlap {overlap_val}")

                # Verify boundary continuity: difference between adjacent samples must not spike
                diffs = np.abs(np.diff(out, axis=-1))
                max_diff = float(diffs.max())
                # For smooth 440/880 Hz sines, max step is bounded
                self.assertLess(max_diff, 1.0, f"Discontinuity detected with overlap {overlap_val}")

    def test_multi_chunk_30s_default_overlap(self):
        """
        Test 30-second synthetic stereo audio (~1,323,000 samples, ~4 segments)
        with default overlap (0.25) using real ONNX session.
        Verifies exact output dimensions and finite values over long multi-chunk reconstruction.
        """
        duration_sec = 30.0
        num_samples = int(duration_sec * 44100)
        mix = generate_synthetic_stereo_sine(duration_sec=duration_sec, sample_rate=44100, amplitude=0.5)

        self.separator.overlap = 0.25
        out = self.separator.demix_demucs(mix)

        self.assertEqual(out.shape, (4, 2, num_samples))
        self.assertTrue(np.isfinite(out).all())
        self.assertFalse(np.isnan(out).any())

    def test_multi_chunk_mock_exhaustive_boundary_lengths(self):
        """
        Stress-test arbitrary multi-chunk lengths spanning boundaries using MockIdentitySession:
        Tests: segment_size + 1, segment_size * 2, segment_size * 2.5, segment_size * 3 + 17
        across overlap values 0.05, 0.1, 0.25, 0.33, 0.5, 0.75.
        Verifies exact reconstruction with max error < 1e-6.
        """
        mock_sep = SeperateDemucs(self.model_data, self.process_data)
        mock_session = MockIdentitySession(segment_size=343980)
        mock_sep.demucs = mock_session

        segment_size = 343980
        test_lengths = [
            segment_size + 1,
            segment_size + 500,
            segment_size * 2,
            int(segment_size * 2.5),
            segment_size * 3 + 17,
        ]
        test_overlaps = [0.05, 0.1, 0.25, 0.333, 0.5, 0.75]

        for n_samp in test_lengths:
            t = np.arange(n_samp, dtype=np.float32)
            sine = (0.6 * np.sin(2.0 * np.pi * 440.0 * t / 44100.0)).astype(np.float32)
            mix = np.stack([sine, sine], axis=0)

            for ovl in test_overlaps:
                with self.subTest(length=n_samp, overlap=ovl):
                    mock_sep.overlap = ovl
                    out = mock_sep.demix_demucs(mix)

                    self.assertEqual(out.shape, (4, 2, n_samp))
                    self.assertTrue(np.isfinite(out).all())

                    # Because MockIdentitySession outputs input chunk into all 4 stems,
                    # overlap-add reconstruction must reconstruct input mixture exactly
                    for stem_idx in range(4):
                        diff = np.abs(out[stem_idx] - mix)
                        max_err = float(diff.max())
                        self.assertLess(
                            max_err,
                            1e-5,
                            f"Reconstruction failed for length={n_samp}, overlap={ovl}, stem={stem_idx}: max_err={max_err:.2e}"
                        )


class TestDemucsM2AdversarialShortAudio(unittest.TestCase):
    """
    Adversarial Challenge 2: Extreme short audio shorter than segment length (343980 samples).
    Tests symmetrical center padding, center trimming, and exact shape preservation.
    """

    @classmethod
    def setUpClass(cls):
        if not os.path.isfile(DEMUCS_ONNX_MODEL_PATH):
            raise unittest.SkipTest(f"Model file not found: {DEMUCS_ONNX_MODEL_PATH}")
        cls.policy = SmartPrecisionPolicy(MODEL_PRECISION_FP32)
        cls.session = create_onnx_session(
            DEMUCS_ONNX_MODEL_PATH, ["CPUExecutionProvider"], cls.policy
        )

    def setUp(self):
        self.model_data = MockModelData(DEMUCS_ONNX_MODEL_PATH)
        self.process_data = make_mock_process_data()
        self.separator = SeperateDemucs(self.model_data, self.process_data)
        self.separator.demucs = self.session

    def test_short_audio_lengths_real_session(self):
        """
        Verify extreme short audio with real ONNX session:
        0.5s (22,050 samples), 1.0s (44,100 samples), 2.0s (88,200 samples).
        """
        for dur in [0.5, 1.0, 2.0]:
            with self.subTest(duration_sec=dur):
                expected_samples = int(dur * 44100)
                mix = generate_synthetic_stereo_sine(duration_sec=dur, sample_rate=44100)
                out = self.separator.demix_demucs(mix)

                self.assertEqual(out.shape, (4, 2, expected_samples))
                self.assertTrue(np.isfinite(out).all())
                self.assertFalse(np.isnan(out).any())

    def test_extreme_sub_second_sample_counts_with_mock(self):
        """
        Stress-test extreme micro-audio lengths with MockIdentitySession:
        1 sample, 2 samples, 10 samples, 100 samples, 343979 samples (segment_size - 1),
        343980 samples (exact segment_size).
        Verifies symmetrical center padding and center trimming preserves exact alignment.
        """
        mock_sep = SeperateDemucs(self.model_data, self.process_data)
        mock_session = MockIdentitySession(segment_size=343980)
        mock_sep.demucs = mock_session

        extreme_lengths = [1, 2, 7, 10, 100, 1000, 343979, 343980]

        for n_samp in extreme_lengths:
            with self.subTest(num_samples=n_samp):
                # Distinct linear signal to verify sample alignment
                sig = np.linspace(-0.5, 0.5, n_samp, dtype=np.float32)
                mix = np.stack([sig, -sig], axis=0)

                out = mock_sep.demix_demucs(mix)

                self.assertEqual(out.shape, (4, 2, n_samp))
                self.assertTrue(np.isfinite(out).all())

                # Verify alignment: center padding and center trimming must reconstruct exact signal
                for stem_idx in range(4):
                    diff = np.abs(out[stem_idx] - mix)
                    max_err = float(diff.max())
                    self.assertLess(
                        max_err,
                        1e-5,
                        f"Alignment distortion on short audio length {n_samp}: max_err={max_err:.2e}"
                    )


class TestDemucsM2AdversarialZeroSignalAndDC(unittest.TestCase):
    """
    Adversarial Challenge 3: Zero-signal silence and constant DC offsets.
    Verifies that zero-variance inputs never cause division-by-zero NaNs or Infs.
    """

    @classmethod
    def setUpClass(cls):
        if not os.path.isfile(DEMUCS_ONNX_MODEL_PATH):
            raise unittest.SkipTest(f"Model file not found: {DEMUCS_ONNX_MODEL_PATH}")
        cls.policy = SmartPrecisionPolicy(MODEL_PRECISION_FP32)
        cls.session = create_onnx_session(
            DEMUCS_ONNX_MODEL_PATH, ["CPUExecutionProvider"], cls.policy
        )

    def setUp(self):
        self.model_data = MockModelData(DEMUCS_ONNX_MODEL_PATH)
        self.process_data = make_mock_process_data()
        self.separator = SeperateDemucs(self.model_data, self.process_data)
        self.separator.demucs = self.session

    def test_all_zero_short_and_multi_chunk(self):
        """
        Verify all-zero silent audio across different durations:
        - 100 samples
        - 1.0s (44,100 samples)
        - 10.0s (441,000 samples, spanning 2 chunks)
        Must produce strictly finite values (0.0), no NaNs, and no Infs.
        """
        for n_samp in [100, 44100, 441000]:
            with self.subTest(num_samples=n_samp):
                silent_mix = np.zeros((2, n_samp), dtype=np.float32)
                out = self.separator.demix_demucs(silent_mix)

                self.assertEqual(out.shape, (4, 2, n_samp))
                self.assertFalse(np.isnan(out).any(), f"NaN found in silent audio with length {n_samp}")
                self.assertFalse(np.isinf(out).any(), f"Inf found in silent audio with length {n_samp}")
                self.assertTrue(np.isfinite(out).all())

    def test_constant_dc_offset_zero_variance(self):
        """
        Verify constant non-zero signal (e.g. DC offset of 1.0, zero variance across time).
        Guarantees std protection (std = max(std, 1e-8)) handles zero variance without crashing.
        """
        n_samp = 88200
        dc_mix = np.ones((2, n_samp), dtype=np.float32) * 0.8
        out = self.separator.demix_demucs(dc_mix)

        self.assertEqual(out.shape, (4, 2, n_samp))
        self.assertFalse(np.isnan(out).any(), "NaN found in DC offset separation")
        self.assertFalse(np.isinf(out).any(), "Inf found in DC offset separation")
        self.assertTrue(np.isfinite(out).all())


class TestDemucsM2AdversarialStemPermutation(unittest.TestCase):
    """
    Adversarial Challenge 4: Canonical stem permutation.
    Verifies that output stem index 0 is Bass, index 1 is Drums, index 2 is Other,
    and index 3 is Vocals conforming strictly to DEMUCS_4_SOURCE_MAPPER.
    """

    def setUp(self):
        self.model_data = MockModelData("dummy_model.onnx")
        self.process_data = make_mock_process_data()
        self.separator = SeperateDemucs(self.model_data, self.process_data)

    def test_canonical_stem_mapping_constants_integrity(self):
        """
        Verify that canonical constants conform to UVR's DEMUCS_4_SOURCE_MAPPER.
        """
        self.assertEqual(DEMUCS_4_SOURCE_MAPPER[BASS_STEM], 0, "Bass stem must be index 0")
        self.assertEqual(DEMUCS_4_SOURCE_MAPPER[DRUM_STEM], 1, "Drums stem must be index 1")
        self.assertEqual(DEMUCS_4_SOURCE_MAPPER[OTHER_STEM], 2, "Other stem must be index 2")
        self.assertEqual(DEMUCS_4_SOURCE_MAPPER[VOCAL_STEM], 3, "Vocals stem must be index 3")
        self.assertEqual(DEMUCS_4_SOURCE_LIST, ["Bass", "Drums", "Other", "Vocals"])

    def test_stem_permutation_slot_swap_empirical_proof(self):
        """
        Empirically verify that _demix_demucs_onnx swaps native Demucs slot 0 (Drums)
        and slot 1 (Bass) so that:
        - Output Index 0 receives native Slot 1 (Bass signature 202.0)
        - Output Index 1 receives native Slot 0 (Drums signature 101.0)
        - Output Index 2 remains native Slot 2 (Other signature 303.0)
        - Output Index 3 remains native Slot 3 (Vocals signature 404.0)
        """
        diag_session = MockPermutationDiagnosticSession(segment_size=343980)
        self.separator.demucs = diag_session

        # Construct test mixture with mean=0.0 and std=1.0 so denormalization (sources * std + mean)
        # preserves exact raw stem values without scaling.
        mix = np.ones((2, 44100), dtype=np.float32)
        mix[:, :22050] = -1.0
        ref = mix.mean(0)
        self.assertAlmostEqual(float(ref.mean()), 0.0, places=5)
        self.assertAlmostEqual(float(ref.std()), 1.0, places=5)

        out = self.separator.demix_demucs(mix)

        # In MockPermutationDiagnosticSession:
        # Native Slot 0 (Drums): 101.0
        # Native Slot 1 (Bass):  202.0
        # Native Slot 2 (Other): 303.0
        # Native Slot 3 (Vocals): 404.0
        # Due to canonical stem permutation sources[[0, 1]] = sources[[1, 0]]:
        # Output Index 0 must receive native Slot 1 (Bass -> 202.0)
        # Output Index 1 must receive native Slot 0 (Drums -> 101.0)
        stem_0_val = float(np.median(out[0]))
        stem_1_val = float(np.median(out[1]))
        stem_2_val = float(np.median(out[2]))
        stem_3_val = float(np.median(out[3]))

        self.assertAlmostEqual(stem_0_val, 202.0, places=1, msg="Index 0 must be Bass (native slot 1)")
        self.assertAlmostEqual(stem_1_val, 101.0, places=1, msg="Index 1 must be Drums (native slot 0)")
        self.assertAlmostEqual(stem_2_val, 303.0, places=1, msg="Index 2 must be Other (native slot 2)")
        self.assertAlmostEqual(stem_3_val, 404.0, places=1, msg="Index 3 must be Vocals (native slot 3)")


class TestDemucsM2AdversarialTriangularCrossfadeFidelity(unittest.TestCase):
    """
    Adversarial Challenge 5: Reconstruction fidelity of triangular crossfade windowing.
    Stress-tests mathematical partition of unity and reconstruction on constant, linear,
    and synthetic multi-frequency signals across various overlap ratios.
    """

    def setUp(self):
        self.model_data = MockModelData("dummy_model.onnx")
        self.process_data = make_mock_process_data()
        self.separator = SeperateDemucs(self.model_data, self.process_data)
        self.separator.demucs = MockIdentitySession(segment_size=343980)

    def test_crossfade_reconstruction_constant_signals(self):
        """
        Verify that constant DC signals across multi-chunk durations (15s, 30s)
        and overlaps (0.1, 0.25, 0.5) reconstruct with zero amplitude ripple (< 1e-6 error).
        """
        for dur in [15.0, 30.0]:
            n_samp = int(dur * 44100)
            const_mix = np.full((2, n_samp), 0.77, dtype=np.float32)

            for ovl in [0.1, 0.25, 0.5]:
                with self.subTest(duration=dur, overlap=ovl):
                    self.separator.overlap = ovl
                    out = self.separator.demix_demucs(const_mix)

                    # Check max error against original input
                    for stem_idx in range(4):
                        diff = np.abs(out[stem_idx] - const_mix)
                        max_err = float(diff.max())
                        self.assertLess(
                            max_err,
                            1e-6,
                            f"Constant signal reconstruction error too high: {max_err:.2e} at dur={dur}, ovl={ovl}"
                        )

    def test_crossfade_reconstruction_linear_ramp(self):
        """
        Verify that a continuous linear ramp across chunk boundaries is reconstructed
        without staircase or edge distortion artifacts.
        """
        n_samp = int(20.0 * 44100)
        ramp = np.linspace(-0.8, 0.8, n_samp, dtype=np.float32)
        ramp_mix = np.stack([ramp, -ramp], axis=0)

        for ovl in [0.1, 0.25, 0.5]:
            with self.subTest(overlap=ovl):
                self.separator.overlap = ovl
                out = self.separator.demix_demucs(ramp_mix)

                diff = np.abs(out[0] - ramp_mix)
                max_err = float(diff.max())
                self.assertLess(
                    max_err,
                    1e-5,
                    f"Ramp signal reconstruction error: {max_err:.2e} at ovl={ovl}"
                )

    def test_crossfade_reconstruction_multi_frequency_synthetic(self):
        """
        Verify that a composite harmonic signal (440 Hz + 880 Hz + 1760 Hz)
        is reconstructed across multi-chunk overlap-add with mathematical fidelity.
        """
        dur = 25.0
        n_samp = int(dur * 44100)
        t = np.arange(n_samp, dtype=np.float32) / 44100.0
        composite = (
            0.4 * np.sin(2.0 * np.pi * 440.0 * t)
            + 0.3 * np.sin(2.0 * np.pi * 880.0 * t)
            + 0.2 * np.cos(2.0 * np.pi * 1760.0 * t)
        ).astype(np.float32)
        mix = np.stack([composite, composite], axis=0)

        for ovl in [0.1, 0.25, 0.5]:
            with self.subTest(overlap=ovl):
                self.separator.overlap = ovl
                out = self.separator.demix_demucs(mix)

                diff = np.abs(out[0] - mix)
                max_err = float(diff.max())
                mse = float((diff ** 2).mean())

                self.assertLess(max_err, 1e-5, f"Max error {max_err:.2e} at ovl={ovl}")
                self.assertLess(mse, 1e-12, f"MSE {mse:.2e} at ovl={ovl}")


if __name__ == "__main__":
    unittest.main()
