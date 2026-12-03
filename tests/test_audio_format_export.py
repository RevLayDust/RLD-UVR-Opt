"""Automated unit and FFmpeg integration tests for WAV/FLAC/MP3/M4A/Opus export."""

from __future__ import annotations

import inspect
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf

from gui_data.constants import (
    DEFAULT_DATA,
    FLAC,
    M4A,
    M4A_BIT_RATES,
    M4A_BITRATE_TEXT,
    MP3,
    OPUS,
    OPUS_BIT_RATES,
    OPUS_BITRATE_TEXT,
    WAV,
)
import separate
from separate import resolve_ffmpeg_binary, save_format


def _write_synthetic_stereo_wav(path: Path, subtype: str = "PCM_16", duration_sec: float = 0.5, sr: int = 44100) -> Path:
    """Write a synthetic stereo 440 Hz / 880 Hz WAV file."""
    n_samples = int(duration_sec * sr)
    t = np.arange(n_samples, dtype=np.float32) / float(sr)
    left = 0.4 * np.sin(2.0 * np.pi * 440.0 * t)
    right = 0.4 * np.sin(2.0 * np.pi * 880.0 * t)
    stereo = np.column_stack((left, right)).astype(np.float32)
    sf.write(str(path), stereo, sr, subtype=subtype)
    return path


def _probe_audio_codec(file_path: Path) -> str | None:
    """Return the first audio stream codec_name via ffprobe if available."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return None
    proc = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=codec_name",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(file_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    return proc.stdout.strip().lower()


class AudioFormatExportTests(unittest.TestCase):
    """Test coverage for direct FFmpeg audio export, path safety, failure safety, and GUI constants."""

    def test_save_format_encodes_flac_mp3_m4a_opus_with_ffmpeg(self):
        """Verify WAV passthrough and real FFmpeg export to FLAC, MP3, M4A (AAC), and Opus."""
        self.assertTrue(Path(resolve_ffmpeg_binary()).is_file(), "FFmpeg binary must be available for integration test")

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)

            # WAV passthrough leaves source file untouched
            wav_src = _write_synthetic_stereo_wav(tmp / "stem_wav.wav")
            wav_out = Path(save_format(str(wav_src), WAV, "320k", "256k", "192k"))
            self.assertEqual(wav_out, wav_src)
            self.assertTrue(wav_src.is_file())

            cases = [
                (FLAC, ".flac", "flac", ("320k", "256k", "192k")),
                (MP3, ".mp3", "mp3", ("192k", "256k", "192k")),
                (M4A, ".m4a", "aac", ("320k", "256k", "192k")),
                (OPUS, ".opus", "opus", ("320k", "256k", "192k")),
            ]
            for fmt, expected_ext, expected_codec, bitrates in cases:
                with self.subTest(format=fmt):
                    src = _write_synthetic_stereo_wav(tmp / f"stem_{fmt.lower()}.wav", subtype="PCM_16")
                    out_path = Path(save_format(str(src), fmt, *bitrates))
                    self.assertEqual(out_path.suffix.lower(), expected_ext)
                    self.assertTrue(out_path.is_file(), f"Expected encoded file {out_path} to exist")
                    self.assertGreater(out_path.stat().st_size, 0, f"Encoded file {out_path} must be non-empty")
                    self.assertFalse(src.is_file(), f"Temporary WAV {src} should be removed after successful export")

                    codec = _probe_audio_codec(out_path)
                    if codec is not None:
                        self.assertEqual(codec, expected_codec)

    def test_save_format_handles_32bit_float_wav_input(self):
        """Verify 32-bit IEEE float WAV input converts cleanly to M4A and Opus via FFmpeg."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            for fmt, expected_ext, expected_codec in ((M4A, ".m4a", "aac"), (OPUS, ".opus", "opus")):
                with self.subTest(format=fmt):
                    src = _write_synthetic_stereo_wav(tmp / f"float32_{fmt.lower()}.wav", subtype="FLOAT")
                    out_path = Path(save_format(str(src), fmt, "320k", "256k", "160k"))
                    self.assertEqual(out_path.suffix.lower(), expected_ext)
                    self.assertTrue(out_path.is_file())
                    self.assertGreater(out_path.stat().st_size, 0)
                    self.assertFalse(src.is_file())

                    codec = _probe_audio_codec(out_path)
                    if codec is not None:
                        self.assertEqual(codec, expected_codec)

    def test_save_format_preserves_paths_containing_dot_wav_in_directory(self):
        """Verify .wav substrings in parent folders or filenames are never corrupted."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tricky_dir = Path(tmpdir) / "folder.wav.test"
            tricky_dir.mkdir(parents=True, exist_ok=True)

            for fmt, expected_ext in ((M4A, ".m4a"), (OPUS, ".opus")):
                with self.subTest(format=fmt):
                    src = _write_synthetic_stereo_wav(tricky_dir / f"my.wav.{fmt.lower()}.wav")
                    out_path = Path(save_format(str(src), fmt, "320k", "256k", "192k"))
                    self.assertEqual(out_path.parent, tricky_dir)
                    self.assertEqual(out_path.name, f"my.wav.{fmt.lower()}{expected_ext}")
                    self.assertTrue(out_path.is_file())
                    self.assertGreater(out_path.stat().st_size, 0)
                    self.assertFalse(src.is_file())

    def test_save_format_failure_preserves_source_wav(self):
        """Verify missing FFmpeg, FFmpeg error exit, and invalid format never delete the source WAV."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)

            # 1. Missing FFmpeg executable
            src_missing = _write_synthetic_stereo_wav(tmp / "missing_ffmpeg.wav")
            orig_size = src_missing.stat().st_size
            with mock.patch.object(separate.shutil, "which", return_value=None), mock.patch.object(
                separate.os.path, "isfile", return_value=False
            ):
                with self.assertRaises(FileNotFoundError):
                    save_format(str(src_missing), M4A, "320k", "256k", "192k")
            self.assertTrue(src_missing.is_file())
            self.assertEqual(src_missing.stat().st_size, orig_size)

            # 2. FFmpeg returns non-zero exit code (also cleans up empty partial output)
            src_fail = _write_synthetic_stereo_wav(tmp / "ffmpeg_fail.wav")
            partial_target = src_fail.with_suffix(".opus")

            def fake_failed_run(cmd, **kwargs):
                partial_target.write_bytes(b"")
                return subprocess.CompletedProcess(cmd, returncode=1, stdout="", stderr="simulated encoder failure")

            with mock.patch.object(separate, "resolve_ffmpeg_binary", return_value="ffmpeg"), mock.patch.object(
                separate.subprocess, "run", side_effect=fake_failed_run
            ):
                with self.assertRaises(RuntimeError) as ctx:
                    save_format(str(src_fail), OPUS, "320k", "256k", "192k")
            self.assertIn("simulated encoder failure", str(ctx.exception))
            self.assertTrue(src_fail.is_file())
            self.assertFalse(partial_target.exists())

            # 3. Unsupported format string
            src_bad = _write_synthetic_stereo_wav(tmp / "bad_fmt.wav")
            with self.assertRaises(ValueError):
                save_format(str(src_bad), "WMA_UNSUPPORTED", "320k")
            self.assertTrue(src_bad.is_file())

    def test_gui_constants_and_defaults_backward_compatible(self):
        """Verify M4A/Opus constants, DEFAULT_DATA keys, and 3-arg save_format backward compatibility."""
        self.assertEqual(M4A, "M4A")
        self.assertEqual(OPUS, "OPUS")
        self.assertIn("256k", M4A_BIT_RATES)
        self.assertIn("192k", OPUS_BIT_RATES)
        self.assertEqual(M4A_BITRATE_TEXT, "M4A (AAC) Bitrate")
        self.assertEqual(OPUS_BITRATE_TEXT, "Opus Bitrate")
        self.assertEqual(DEFAULT_DATA["m4a_bit_set"], "256k")
        self.assertEqual(DEFAULT_DATA["opus_bit_set"], "192k")

        # Verify 3-arg backward-compatible call signature and execution
        sig = inspect.signature(save_format)
        params = list(sig.parameters.values())
        self.assertGreaterEqual(len(params), 5)
        self.assertEqual(params[3].default, "256k")
        self.assertEqual(params[4].default, "192k")

        with tempfile.TemporaryDirectory() as tmpdir:
            src = _write_synthetic_stereo_wav(Path(tmpdir) / "compat_3arg.wav")
            out_path = Path(save_format(str(src), M4A, "256k"))
            self.assertEqual(out_path.suffix.lower(), ".m4a")
            self.assertTrue(out_path.is_file())
            self.assertGreater(out_path.stat().st_size, 0)
            self.assertFalse(src.is_file())


if __name__ == "__main__":
    unittest.main()
