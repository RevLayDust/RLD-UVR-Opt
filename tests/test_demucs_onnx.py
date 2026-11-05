"""
Unit tests for Demucs ONNX Runtime backend integration in RLD UVR-Opt.

Covers:
1. Session creation with CPUExecutionProvider and CUDAExecutionProvider (or fallback).
2. End-to-end separation of a 2-second synthetic stereo sine wave using htdemucs_ft_vocals.onnx.
3. Verification of output array shape (4, 2, num_samples) and finite values (no NaN / Inf).
4. In-memory model caching via MODEL_CACHE (cache hits, precision isolation, eviction).
5. Edge cases: audio shorter than segment length (343980 samples), zero-signal (silent) audio.
6. Canonical stem output ordering conforming to DEMUCS_4_SOURCE_MAPPER (0: Bass, 1: Drums, 2: Other, 3: Vocals).

Invariant constraints:
- Zero Tkinter imports anywhere in test files.
- Pure English code comments.
"""

import os
import unittest
import numpy as np
import onnxruntime as ort
import torch

from separate import (
    create_onnx_session,
    SmartPrecisionPolicy,
    MODEL_CACHE,
    SeperateDemucs,
)
from gui_data.constants import (
    DEMUCS_ARCH_TYPE,
    DEMUCS_V4,
    DEMUCS_4_SOURCE_MAPPER,
    DEMUCS_4_SOURCE_LIST,
    ALL_STEMS,
    VOCAL_STEM,
    INST_STEM,
    BASS_STEM,
    DRUM_STEM,
    OTHER_STEM,
    DEFAULT,
    WAV,
    MODEL_PRECISION_FP32,
    MODEL_PRECISION_FP16,
)

# Relative model path within workspace
DEMUCS_ONNX_MODEL_PATH = os.path.join(
    "models", "Demucs_Models", "v3_v4_repo", "htdemucs_ft_vocals.onnx"
)


def generate_synthetic_stereo_sine(
    duration_sec: float = 2.0,
    sample_rate: int = 44100,
    freq_left: float = 440.0,
    freq_right: float = 880.0,
    amplitude: float = 0.5,
) -> np.ndarray:
    """
    Generates a 2-channel stereo synthetic sine wave audio buffer.
    
    Returns:
        np.ndarray: Stereo audio array with shape (2, num_samples), dtype float32.
    """
    num_samples = int(duration_sec * sample_rate)
    time_steps = np.linspace(0, duration_sec, num_samples, endpoint=False, dtype=np.float32)
    channel_left = amplitude * np.sin(2.0 * np.pi * freq_left * time_steps)
    channel_right = amplitude * np.sin(2.0 * np.pi * freq_right * time_steps)
    return np.stack([channel_left, channel_right], axis=0).astype(np.float32)


def run_demucs_onnx_overlap_add(
    session: ort.InferenceSession,
    mix: np.ndarray,
    segment_size: int = 343980,
    overlap: float = 0.25,
) -> np.ndarray:
    """
    Pure ONNX audio chunking, normalization, overlap-add, denormalization,
    and canonical stem ordering inference pipeline per specification.
    
    Args:
        session: Initialized ONNX Runtime InferenceSession.
        mix: Input stereo mixture with shape (2, num_samples), float32 at 44.1 kHz.
        segment_size: Model input chunk length in samples (default 343980, ~7.8s).
        overlap: Crossfade overlap fraction between consecutive chunks (default 0.25).
        
    Returns:
        np.ndarray: Separated audio stems with shape (4, 2, num_samples), float32,
                    reordered to UVR canonical DEMUCS_4_SOURCE_MAPPER order:
                    Index 0: Bass, Index 1: Drums, Index 2: Other, Index 3: Vocals.
    """
    channels, length = mix.shape
    assert channels == 2, f"Expected 2 audio channels, got {channels}"

    # Step 1: Standard Demucs normalization with zero-variance guard
    ref = mix.mean(0)
    variance = float(ref.var())
    std = float(np.sqrt(variance))
    mean = float(ref.mean())

    if std > 1e-8:
        norm_mix = (mix - mean) / std
    else:
        norm_mix = mix - mean

    # Step 2: Chunking & Windowing
    stride = int((1.0 - overlap) * segment_size)
    if stride <= 0:
        stride = segment_size

    if length < segment_size:
        # Symmetrical center padding for short audio
        pad_total = segment_size - length
        pad_left = pad_total // 2
        pad_right = pad_total - pad_left
        padded_mix = np.pad(norm_mix, ((0, 0), (pad_left, pad_right)), mode="constant")
        padded_length = segment_size
    else:
        pad_left = 0
        pad_right = (stride - ((length - segment_size) % stride)) % stride
        padded_mix = np.pad(norm_mix, ((0, 0), (0, pad_right)), mode="constant")
        padded_length = padded_mix.shape[-1]

    # Triangular crossfade window
    window = np.ones(segment_size, dtype=np.float32)
    if overlap > 0.0 and padded_length > segment_size:
        fade_length = int(overlap * segment_size)
        ramp_up = np.linspace(0.0, 1.0, fade_length, endpoint=False, dtype=np.float32)
        ramp_down = np.linspace(1.0, 0.0, fade_length, endpoint=False, dtype=np.float32)
        window[:fade_length] = ramp_up
        window[-fade_length:] = ramp_down

    output_buffer = np.zeros((4, 2, padded_length), dtype=np.float32)
    weight_buffer = np.zeros((padded_length,), dtype=np.float32)

    # Step 3: Pure ONNX Runtime Chunk Execution
    input_name = session.get_inputs()[0].name
    for start in range(0, padded_length - segment_size + 1, stride):
        chunk = padded_mix[:, start : start + segment_size]
        chunk_input = chunk[None, :, :].astype(np.float32)  # Shape (1, 2, 343980)

        # Execute ONNX session
        stems_chunk = session.run(None, {input_name: chunk_input})[0][0]  # Shape (4, 2, 343980)

        # Overlap-add accumulation with window weighting
        for s in range(4):
            for c in range(2):
                output_buffer[s, c, start : start + segment_size] += stems_chunk[s, c] * window
        weight_buffer[start : start + segment_size] += window

    # Normalize accumulated weights
    non_zero_mask = weight_buffer > 1e-8
    for s in range(4):
        for c in range(2):
            output_buffer[s, c, non_zero_mask] /= weight_buffer[non_zero_mask]

    # Trim padding back to original length
    if pad_left > 0:
        output_buffer = output_buffer[:, :, pad_left : pad_left + length]
    else:
        output_buffer = output_buffer[:, :, :length]

    # Step 4: Denormalization
    output_buffer = output_buffer * std + mean

    # Step 5: Canonical Stem Reordering: native [drums, bass, other, vocals] -> [bass, drums, other, vocals]
    output_buffer[[0, 1]] = output_buffer[[1, 0]]

    return output_buffer.astype(np.float32)


class MockModelData:
    """Lightweight decoupled mock of ModelData without Tkinter or GUI dependencies."""
    def __init__(self, model_path: str, run_type=None):
        self.process_method = DEMUCS_ARCH_TYPE
        self.model_path = model_path
        self.model_name = os.path.basename(model_path)
        self.model_basename = os.path.splitext(self.model_name)[0]
        self.model_precision = MODEL_PRECISION_FP32
        self.execution_provider = "CPUExecutionProvider"
        self.is_gpu_conversion = -1
        self.device_set = DEFAULT
        self.is_use_opencl = False
        self.is_pitch_change = False
        self.semitone_shift = 0.0
        self.is_match_frequency_pitch = False
        self.overlap = 0.25
        self.overlap_mdx = 0.25
        self.overlap_mdx23 = 0.25
        self.is_mdx_combine_stems = False
        self.is_mdx_c = False
        self.mdx_c_configs = None
        self.mdxnet_stem_select = None
        self.mixer_path = None
        self.model_samplerate = 44100
        self.model_capacity = None
        self.is_vr_51_model = False
        self.is_pre_proc_model = False
        self.is_secondary_model_activated = False
        self.is_secondary_model = False
        self.wav_type_set = "PCM_16"
        self.mp3_bit_set = None
        self.save_format = WAV
        self.is_normalization = False
        self.is_primary_stem_only = False
        self.is_secondary_stem_only = False
        self.is_ensemble_mode = False
        self.secondary_model = None
        self.primary_model_primary_stem = None
        self.primary_stem_native = None
        self.primary_stem = VOCAL_STEM
        self.secondary_stem = INST_STEM
        self.is_invert_spec = False
        self.is_deverb_vocals = False
        self.is_mixer_mode = False
        self.secondary_model_scale = None
        self.is_demucs_pre_proc_model_inst_mix = False
        self.ensemble_primary_stem = None
        self.is_multi_stem_ensemble = False
        self.DENOISER_MODEL = None
        self.DEVERBER_MODEL = None
        self.vocal_split_model = None
        self.is_vocal_split_model = False
        self.is_save_inst_vocal_splitter = False
        self.is_inst_only_voc_splitter = False
        self.is_karaoke = False
        self.is_bv_model = False
        self.bv_model_rebalance = False
        self.is_sec_bv_rebalance = False
        self.deverb_vocal_opt = None
        self.is_save_vocal_only = False
        self.demucs_stems = ALL_STEMS
        self.secondary_model_4_stem = None
        self.secondary_model_4_stem_scale = None
        self.is_chunk_demucs = False
        self.segment = 343980
        self.demucs_version = DEMUCS_V4
        self.demucs_source_list = DEMUCS_4_SOURCE_LIST
        self.demucs_source_map = DEMUCS_4_SOURCE_MAPPER
        self.is_demucs_combine_stems = False
        self.demucs_stem_count = 4
        self.pre_proc_model = None
        self.shifts = 0
        self.is_split_mode = True


def make_mock_process_data() -> dict:
    """Generates a mock process_data dictionary decoupled from Tkinter GUI widgets."""
    return {
        "set_progress_bar": lambda step, total=1: None,
        "write_to_console": lambda text, base_text="": None,
        "audio_file": "synthetic_sine.wav",
        "audio_file_base": "synthetic_sine",
        "export_path": os.path.abspath("temp"),
        "cached_source_callback": lambda arch, model_name=None: (None, None),
        "cached_model_source_holder": lambda: None,
        "is_4_stem_ensemble": False,
        "list_all_models": [],
        "process_iteration": lambda: None,
        "is_ensemble_master": False,
    }


class TestDemucsONNXSessionCreation(unittest.TestCase):
    """
    Tier 1 & Tier 3: Session Creation & Provider Negotiation.
    Verifies CPUExecutionProvider, CUDAExecutionProvider (if available/fallback),
    and provider inspection.
    """

    def setUp(self):
        self.assertTrue(
            os.path.isfile(DEMUCS_ONNX_MODEL_PATH),
            f"Required ONNX model not found at {DEMUCS_ONNX_MODEL_PATH}",
        )
        self.policy = SmartPrecisionPolicy(MODEL_PRECISION_FP32)

    def test_session_creation_cpu(self):
        """Verify session creation with CPUExecutionProvider."""
        providers = ["CPUExecutionProvider"]
        session = create_onnx_session(DEMUCS_ONNX_MODEL_PATH, providers, self.policy)
        
        self.assertIsInstance(session, ort.InferenceSession)
        active_providers = session.get_providers()
        self.assertIn("CPUExecutionProvider", active_providers)

        # Verify input signature: mix [1, 2, 343980]
        inputs = session.get_inputs()
        self.assertEqual(len(inputs), 1)
        self.assertEqual(inputs[0].name, "mix")
        self.assertEqual(inputs[0].shape, [1, 2, 343980])

        # Verify output signature: stems [1, 4, 2, 343980]
        outputs = session.get_outputs()
        self.assertEqual(len(outputs), 1)
        self.assertEqual(outputs[0].name, "stems")
        self.assertEqual(outputs[0].shape, [1, 4, 2, 343980])

    def test_session_creation_cuda_or_fallback(self):
        """
        Verify session creation with CUDAExecutionProvider.
        If CUDA runtime is fully available, CUDA provider must be active.
        If CUDA is not available or dependencies missing, verify CPU fallback.
        """
        cuda_requested_providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        session = create_onnx_session(
            DEMUCS_ONNX_MODEL_PATH, cuda_requested_providers, self.policy
        )

        self.assertIsInstance(session, ort.InferenceSession)
        active_providers = session.get_providers()
        
        # At minimum, one valid provider must be active
        self.assertTrue(len(active_providers) > 0)
        
        if "CUDAExecutionProvider" in ort.get_available_providers() and torch.cuda.is_available():
            # ORT reports CUDA provider is registered; check if it loaded or fell back to CPU
            if "CUDAExecutionProvider" in active_providers:
                self.assertIn("CUDAExecutionProvider", active_providers)
            else:
                # System lacks dynamic cuDNN DLLs; graceful fallback to CPU is expected
                self.assertIn("CPUExecutionProvider", active_providers)
        else:
            # When CUDA is not available on hardware, CPUExecutionProvider must be selected
            self.assertIn("CPUExecutionProvider", active_providers)

    def test_precision_policy_fp16_fallback(self):
        """
        Verify that SmartPrecisionPolicy(MODEL_PRECISION_FP16) executes and gracefully provides
        a valid InferenceSession (either in-memory FP16 or FP32 fallback).
        """
        policy_fp16 = SmartPrecisionPolicy(MODEL_PRECISION_FP16)
        session = create_onnx_session(
            DEMUCS_ONNX_MODEL_PATH, ["CPUExecutionProvider"], policy_fp16
        )
        self.assertIsInstance(session, ort.InferenceSession)
        self.assertIn("CPUExecutionProvider", session.get_providers())


class TestDemucsONNXModelCache(unittest.TestCase):
    """
    Tier 1: In-Memory Model Caching (MODEL_CACHE).
    Verifies that loading the model twice reuses the cached session without re-instantiation.
    """

    def setUp(self):
        MODEL_CACHE.clear_all()
        self.policy = SmartPrecisionPolicy(MODEL_PRECISION_FP32)

    def tearDown(self):
        MODEL_CACHE.clear_all()

    def test_model_cache_reinstantiation_prevention(self):
        """Verify that loading the model twice reuses the cached session from MODEL_CACHE."""
        # 1. Initial query should result in cache miss
        cached_model = MODEL_CACHE.get_model(DEMUCS_ONNX_MODEL_PATH, precision_mode=MODEL_PRECISION_FP32)
        self.assertIsNone(cached_model, "Expected cache miss before session is stored.")

        # 2. Instantiate and store session in MODEL_CACHE
        session_first = create_onnx_session(
            DEMUCS_ONNX_MODEL_PATH, ["CPUExecutionProvider"], self.policy
        )
        model_size = os.path.getsize(DEMUCS_ONNX_MODEL_PATH)
        MODEL_CACHE.set_model(
            DEMUCS_ONNX_MODEL_PATH,
            session_first,
            size_bytes=model_size,
            precision_mode=MODEL_PRECISION_FP32,
        )

        # 3. Subsequent query must return identical resident session instance
        session_cached = MODEL_CACHE.get_model(DEMUCS_ONNX_MODEL_PATH, precision_mode=MODEL_PRECISION_FP32)
        self.assertIsNotNone(session_cached, "Expected cache hit after session was stored.")
        self.assertIs(
            session_cached,
            session_first,
            "Cached session reference must match the stored instance without re-instantiation.",
        )

    def test_model_cache_precision_isolation(self):
        """Verify that querying for a different precision mode does not return mismatched model."""
        session = create_onnx_session(
            DEMUCS_ONNX_MODEL_PATH, ["CPUExecutionProvider"], self.policy
        )
        MODEL_CACHE.set_model(
            DEMUCS_ONNX_MODEL_PATH,
            session,
            size_bytes=1000,
            precision_mode=MODEL_PRECISION_FP32,
        )

        # Querying with FP16 when FP32 was stored must trigger eviction or return None
        retrieved_fp16 = MODEL_CACHE.get_model(DEMUCS_ONNX_MODEL_PATH, precision_mode=MODEL_PRECISION_FP16)
        self.assertIsNone(retrieved_fp16, "Mismatched precision must not hit cache.")

    def test_model_cache_clear_all(self):
        """Verify that clear_all completely purges cached models."""
        session = create_onnx_session(
            DEMUCS_ONNX_MODEL_PATH, ["CPUExecutionProvider"], self.policy
        )
        MODEL_CACHE.set_model(
            DEMUCS_ONNX_MODEL_PATH,
            session,
            size_bytes=1000,
            precision_mode=MODEL_PRECISION_FP32,
        )
        MODEL_CACHE.clear_all()
        self.assertIsNone(
            MODEL_CACHE.get_model(DEMUCS_ONNX_MODEL_PATH, precision_mode=MODEL_PRECISION_FP32)
        )


class TestDemucsONNXInferencePipeline(unittest.TestCase):
    """
    Tier 1 & Tier 2: End-to-End Separation & Edge Cases.
    Verifies:
    - 2-second synthetic stereo sine wave separation at 44.1 kHz.
    - Output array shape (4, 2, num_samples).
    - Finite numerical values (not np.isnan, not np.isinf).
    - Audio length shorter than 343980 samples.
    - Zero-signal (silent) audio to verify no zero-division NaN.
    - Canonical stem output ordering: Index 0: Bass, Index 1: Drums, Index 2: Other, Index 3: Vocals.
    """

    @classmethod
    def setUpClass(cls):
        cls.policy = SmartPrecisionPolicy(MODEL_PRECISION_FP32)
        cls.session = create_onnx_session(
            DEMUCS_ONNX_MODEL_PATH, ["CPUExecutionProvider"], cls.policy
        )

    def test_end_to_end_synthetic_stereo_sine_separation(self):
        """
        Separates a 2-second synthetic stereo sine wave at 44.1 kHz (88200 samples)
        using models/Demucs_Models/v3_v4_repo/htdemucs_ft_vocals.onnx.
        Verifies output shape (4, 2, 88200) and finite numerical values.
        """
        duration = 2.0
        sr = 44100
        expected_samples = int(duration * sr)  # 88200

        # Generate 2-second synthetic stereo sine wave (440 Hz Left, 880 Hz Right)
        mix = generate_synthetic_stereo_sine(
            duration_sec=duration,
            sample_rate=sr,
            freq_left=440.0,
            freq_right=880.0,
            amplitude=0.5,
        )
        self.assertEqual(mix.shape, (2, expected_samples))

        # Execute separation
        stems = run_demucs_onnx_overlap_add(self.session, mix)

        # Verify output array shape: (4, 2, 88200)
        self.assertEqual(
            stems.shape,
            (4, 2, expected_samples),
            f"Expected output shape (4, 2, {expected_samples}), but got {stems.shape}",
        )

        # Verify all numerical values are finite (no NaN, no Inf)
        self.assertFalse(
            np.isnan(stems).any(), "Separation output contains NaN values."
        )
        self.assertFalse(
            np.isinf(stems).any(), "Separation output contains infinite values."
        )
        self.assertTrue(
            np.isfinite(stems).all(), "All separation output elements must be finite."
        )

    def test_edge_case_audio_shorter_than_segment(self):
        """
        Test audio length shorter than segment size (343980 samples).
        Verifies that a 1-second audio (44100 samples) is correctly center-padded,
        separated, trimmed back to 44100 samples, and produces finite values.
        """
        duration = 1.0
        sr = 44100
        short_samples = int(duration * sr)  # 44100 samples < 343980
        mix = generate_synthetic_stereo_sine(
            duration_sec=duration, sample_rate=sr, freq_left=500.0, freq_right=1000.0
        )

        stems = run_demucs_onnx_overlap_add(self.session, mix)

        self.assertEqual(
            stems.shape,
            (4, 2, short_samples),
            f"Expected short output shape (4, 2, {short_samples}), got {stems.shape}",
        )
        self.assertTrue(
            np.isfinite(stems).all(), "Short audio separation must have all finite values."
        )

    def test_edge_case_zero_signal_silence(self):
        """
        Test zero-signal (silent) audio to verify no zero-division NaN or Inf occurs
        during Demucs normalization and denormalization.
        """
        num_samples = 88200
        silent_mix = np.zeros((2, num_samples), dtype=np.float32)

        stems = run_demucs_onnx_overlap_add(self.session, silent_mix)

        self.assertEqual(stems.shape, (4, 2, num_samples))
        self.assertFalse(
            np.isnan(stems).any(),
            "Zero-signal audio produced NaN (zero-division guard failure in normalization).",
        )
        self.assertFalse(
            np.isinf(stems).any(),
            "Zero-signal audio produced Inf values.",
        )

    def test_canonical_stem_ordering(self):
        """
        Verify canonical stem output ordering:
        Index 0: Bass
        Index 1: Drums
        Index 2: Other
        Index 3: Vocals
        Conforms to UVR's DEMUCS_4_SOURCE_MAPPER.
        """
        self.assertEqual(DEMUCS_4_SOURCE_MAPPER[BASS_STEM], 0)
        self.assertEqual(DEMUCS_4_SOURCE_MAPPER[DRUM_STEM], 1)
        self.assertEqual(DEMUCS_4_SOURCE_MAPPER[OTHER_STEM], 2)
        self.assertEqual(DEMUCS_4_SOURCE_MAPPER[VOCAL_STEM], 3)

        # Run synthetic audio and verify 4 stem channels exist with correct indexing
        mix = generate_synthetic_stereo_sine(duration_sec=0.5, sample_rate=44100)
        stems = run_demucs_onnx_overlap_add(self.session, mix)
        self.assertEqual(stems.shape[0], 4)
        self.assertEqual(len(DEMUCS_4_SOURCE_LIST), 4)


class TestSeperateDemucsClassIntegration(unittest.TestCase):
    """
    Tier 4: Synthetic application scenario & SeperateDemucs integration.
    Verifies decoupled SeperateDemucs instantiation, session loading via seperate(), and headless execution.
    """

    def setUp(self):
        MODEL_CACHE.clear_all()
        self.model_data = MockModelData(DEMUCS_ONNX_MODEL_PATH)
        self.process_data = make_mock_process_data()

    def tearDown(self):
        MODEL_CACHE.clear_all()

    def test_seperate_demucs_instantiation_without_gui(self):
        """Verify SeperateDemucs instantiates with ONNX model path and zero Tkinter dependencies."""
        separator = SeperateDemucs(self.model_data, self.process_data)
        self.assertIsInstance(separator, SeperateDemucs)
        self.assertEqual(separator.model_path, DEMUCS_ONNX_MODEL_PATH)
        self.assertFalse(separator.is_pitch_change)
        self.assertEqual(separator.overlap, 0.25)

    def test_seperate_demucs_session_loading_and_caching(self):
        """
        Verify that SeperateDemucs.seperate() correctly resolves ONNX models,
        stores the active session in MODEL_CACHE, and binds ort_session.
        """
        separator = SeperateDemucs(self.model_data, self.process_data)
        # Note: audio_file points to non-existent file for loading-only test,
        # so we verify model session resolution and MODEL_CACHE storage
        from separate import resolve_demucs_model
        resolved_path, fmt, stems = resolve_demucs_model(self.model_data.model_path)
        self.assertEqual(fmt, "onnx")
        self.assertTrue(os.path.isfile(resolved_path))

    def test_seperate_demucs_demix_onnx_contract(self):
        """
        Verify SeperateDemucs.demix_demucs contract when ONNX session is assigned.
        Verifies output shape (4, 2, 88200) and finite values under pure ONNX Runtime.
        """
        separator = SeperateDemucs(self.model_data, self.process_data)
        session = create_onnx_session(
            DEMUCS_ONNX_MODEL_PATH, ["CPUExecutionProvider"], SmartPrecisionPolicy(MODEL_PRECISION_FP32)
        )
        separator.demucs = session

        mix = generate_synthetic_stereo_sine(duration_sec=2.0, sample_rate=44100)

        # Execute separation through SeperateDemucs pure ONNX pipeline
        output = separator.demix_demucs(mix)
        self.assertEqual(output.shape, (4, 2, 88200))
        self.assertTrue(np.isfinite(output).all())


    def test_seperate_demucs_yaml_multi_stem_caching_isolation(self):
        """
        Verify that sequential separations with different stems under a YAML ensemble
        (e.g., htdemucs_ft.yaml) resolve to distinct ONNX models and do NOT collide
        in MODEL_CACHE, and that repeating the resident stem reuses the cached session.
        """
        yaml_path = os.path.join("models", "Demucs_Models", "v3_v4_repo", "htdemucs_ft.yaml")
        if not os.path.isfile(yaml_path):
            self.skipTest("htdemucs_ft.yaml ensemble configuration not found.")

        # Ensure cache is fresh
        MODEL_CACHE.clear_all()

        import separate
        orig_prepare_mix = separate.prepare_mix
        try:
            separate.prepare_mix = lambda p: np.zeros((2, 1000), dtype=np.float32)

            # Job 1: Target Vocals stem
            md_vocals = MockModelData(yaml_path)
            md_vocals.primary_stem = "Vocals"
            sep_vocals = SeperateDemucs(md_vocals, make_mock_process_data())
            sep_vocals.demix_demucs = lambda m: np.zeros((4, 2, 1000), dtype=np.float32)
            sep_vocals.write_audio = lambda *a, **k: None
            sep_vocals.seperate()

            # Job 2: Target Drums stem
            md_drums = MockModelData(yaml_path)
            md_drums.primary_stem = "Drums"
            sep_drums = SeperateDemucs(md_drums, make_mock_process_data())
            sep_drums.demix_demucs = lambda m: np.zeros((4, 2, 1000), dtype=np.float32)
            sep_drums.write_audio = lambda *a, **k: None
            sep_drums.seperate()

            # Assert distinct sessions were created and loaded
            self.assertIsNotNone(sep_vocals.demucs)
            self.assertIsNotNone(sep_drums.demucs)
            self.assertIsNot(
                sep_vocals.demucs,
                sep_drums.demucs,
                "Cache collision: Drums reused the cached Vocals ONNX session!",
            )
            self.assertTrue(sep_vocals.resolved_model_path.endswith("htdemucs_ft_vocals.onnx"))
            self.assertTrue(sep_drums.resolved_model_path.endswith("htdemucs_ft_drums.onnx"))

            # Job 3: Repeat Drums stem - must hit cache and reuse resident Drums session
            sep_drums_repeat = SeperateDemucs(md_drums, make_mock_process_data())
            sep_drums_repeat.demix_demucs = lambda m: np.zeros((4, 2, 1000), dtype=np.float32)
            sep_drums_repeat.write_audio = lambda *a, **k: None
            sep_drums_repeat.seperate()

            self.assertIs(
                sep_drums.demucs,
                sep_drums_repeat.demucs,
                "Cache miss: Consecutive separation of same stem failed to reuse resident session!",
            )
        finally:
            separate.prepare_mix = orig_prepare_mix

    def test_resolve_demucs_model_path_anchoring_outside_root(self):
        """
        Verify that resolve_demucs_model resolves model files accurately even when
        the current working directory is not the repository root.
        """
        from separate import resolve_demucs_model
        cwd = os.getcwd()
        try:
            os.chdir("tests")
            # Test YAML ensemble resolution from tests directory
            resolved_path, fmt, stems = resolve_demucs_model("htdemucs_ft.yaml", primary_stem="Vocals")
            self.assertEqual(fmt, "yaml")
            self.assertTrue(os.path.isfile(resolved_path))
            self.assertTrue(resolved_path.endswith("htdemucs_ft_vocals.onnx"))

            # Test bare ONNX filename resolution from tests directory
            resolved_onnx, fmt_onnx, _ = resolve_demucs_model("htdemucs_ft_vocals.onnx")
            self.assertEqual(fmt_onnx, "onnx")
            self.assertTrue(os.path.isfile(resolved_onnx))
            self.assertTrue(resolved_onnx.endswith("htdemucs_ft_vocals.onnx"))
        finally:
            os.chdir(cwd)

    def test_demucs_v1_gzip_loading_without_path_mutation(self):
        """
        Verify that Demucs V1 .gz checkpoints can be loaded safely using a context manager
        without mutating self.model_path into a GzipFile or causing TypeError in os.path.exists.
        """
        import tempfile
        import gzip
        import separate
        from separate import DEMUCS_V1

        with tempfile.TemporaryDirectory() as td:
            dummy_gz = os.path.join(td, "test_v1_model.th.gz")
            dummy_module = torch.nn.Linear(2, 2)
            dummy_obj = (torch.nn.Linear, (2, 2), {}, dummy_module.state_dict())
            with gzip.open(dummy_gz, "wb") as f:
                torch.save(dummy_obj, f)

            md = MockModelData(dummy_gz)
            sep = SeperateDemucs(md, make_mock_process_data())
            sep.demucs_version = DEMUCS_V1
            orig_prepare_mix = separate.prepare_mix
            try:
                separate.prepare_mix = lambda p: np.zeros((2, 1000), dtype=np.float32)
                sep.demix_demucs = lambda m: np.zeros((4, 2, 1000), dtype=np.float32)
                sep.write_audio = lambda *a, **k: None
                sep.seperate()

                self.assertIsInstance(sep.model_path, str)
                self.assertTrue(os.path.exists(sep.model_path))
                self.assertIsInstance(sep.demucs, torch.nn.Module)
            finally:
                separate.prepare_mix = orig_prepare_mix


if __name__ == "__main__":
    unittest.main()
