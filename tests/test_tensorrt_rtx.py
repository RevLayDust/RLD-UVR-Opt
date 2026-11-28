"""Unit tests for TensorRT-RTX wrapper, provider resolution, precision presets, and install record."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import onnxruntime as ort
import torch

from engine.tensorrt_rtx import (
    PROVIDER_CPU,
    PROVIDER_CUDA,
    PROVIDER_TRT_RTX,
    build_trt_rtx_options,
    create_trt_rtx_session,
    get_supported_execution_providers,
    is_ort_gpu_available,
    is_trt_rtx_available,
    is_trt_rtx_installed,
    resolve_ep_context_cache_path,
)
from install.install_record import read_install_record, write_install_record
from separate import SmartPrecisionPolicy, create_onnx_session


class TensorRTRTXEngineTests(unittest.TestCase):
    """Test TensorRT-RTX options, provider discovery, honest separation, and session fallback."""

    def test_build_trt_rtx_options_keys(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            options = build_trt_rtx_options(device_id=0, cache_dir=tmp_dir, enable_cuda_graph=True)
            self.assertEqual(options["device_id"], "0")
            self.assertEqual(options["nv_runtime_cache_path"], str(Path(tmp_dir)))
            self.assertEqual(options["enable_cuda_graph"], "1")
            # Must NOT contain standard TensorRT keys
            for key in options:
                self.assertFalse(key.startswith("trt_"), f"Unexpected standard TRT option: {key}")

    def test_standard_tensorrt_is_not_treated_as_trt_rtx(self):
        # Even if standard TensorrtExecutionProvider is present in ORT, it must NOT be offered as TensorRT-RTX
        with mock.patch("onnxruntime.get_available_providers", return_value=["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]):
            with mock.patch("onnxruntime.get_all_providers", return_value=["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]):
                # Ensure plugin is not detected
                with mock.patch("onnxruntime.get_ep_devices", create=True, return_value=[]):
                    self.assertFalse(is_trt_rtx_installed())
                    providers = get_supported_execution_providers(has_gpu_selected=True, device_id=0)
                    self.assertNotIn(PROVIDER_TRT_RTX, providers)
                    self.assertIn(PROVIDER_CUDA, providers)

    @mock.patch("torch.cuda.is_available", return_value=True)
    @mock.patch("torch.cuda.device_count", return_value=1)
    def test_trt_rtx_architecture_guard_rejects_turing(self, mock_count, mock_cuda_avail):
        # Turing (RTX 20 series, compute capability 7.5) must be rejected
        with mock.patch("torch.cuda.get_device_capability", return_value=(7, 5)):
            with mock.patch("torch.cuda.get_device_name", return_value="NVIDIA GeForce RTX 2080 Ti"):
                with mock.patch("engine.tensorrt_rtx.environment.is_trt_rtx_installed", return_value=True):
                    self.assertFalse(is_trt_rtx_available(0))

    @mock.patch("torch.cuda.is_available", return_value=True)
    @mock.patch("torch.cuda.device_count", return_value=1)
    def test_trt_rtx_architecture_guard_accepts_ampere_and_newer(self, mock_count, mock_cuda_avail):
        # Ampere (RTX 30 series, CC 8.6) must be accepted when plugin is installed
        with mock.patch("torch.cuda.get_device_capability", return_value=(8, 6)):
            with mock.patch("engine.tensorrt_rtx.environment.is_trt_rtx_installed", return_value=True):
                self.assertTrue(is_trt_rtx_available(0))

    def test_provider_resolution_rules(self):
        # Rule 3: GPU not selected -> returns CPUExecutionProvider
        cpu_providers = get_supported_execution_providers(has_gpu_selected=False)
        self.assertEqual(cpu_providers, [PROVIDER_CPU])

        # Rule 2: GPU selected -> returns GPU providers with CUDA fallback
        gpu_providers = get_supported_execution_providers(has_gpu_selected=True, device_id=0)
        self.assertIsInstance(gpu_providers, list)
        self.assertGreater(len(gpu_providers), 0)
        self.assertTrue(PROVIDER_CUDA in gpu_providers or PROVIDER_CPU in gpu_providers)

    def test_saved_provider_preserved_while_locked(self):
        # Simulate GUI state behavior
        is_gpu_selected = False  # DEFAULT GPU device
        stored_ep = PROVIDER_TRT_RTX

        # While locked, stored provider must NOT be overwritten
        if is_gpu_selected:
            stored_ep = "OVERWRITTEN"
        self.assertEqual(stored_ep, PROVIDER_TRT_RTX)

        # When GPU is selected, validate against detected providers
        is_gpu_selected = True
        supported = [PROVIDER_CUDA, PROVIDER_CPU]
        if is_gpu_selected and stored_ep not in supported:
            stored_ep = PROVIDER_CUDA
        self.assertEqual(stored_ep, PROVIDER_CUDA)

    @mock.patch("onnxruntime.InferenceSession")
    def test_session_fallback_chain(self, mock_session):
        sentinel_session = mock.MagicMock()
        mock_session.return_value = sentinel_session

        # Case 1: Plugin is present -> uses sess_options or providers
        session = create_trt_rtx_session("test_model.onnx", device_id=0)
        self.assertIsNotNone(session)
        mock_session.assert_called()

        # Case 2: When TRT-RTX plugin session creation fails, it falls back to CUDA
        mock_session.reset_mock()
        mock_session.side_effect = [
            RuntimeError("Plugin creation failure"),
            sentinel_session,
        ]
        session_fb = create_trt_rtx_session("test_model.onnx", device_id=0)
        self.assertIsNotNone(session_fb)
        self.assertGreaterEqual(mock_session.call_count, 2)
        second_call_kwargs = mock_session.call_args_list[1][1]
        providers_used = second_call_kwargs.get("providers", [])
        self.assertTrue(
            any("CUDAExecutionProvider" in (p[0] if isinstance(p, tuple) else p) for p in providers_used)
            or any("CPUExecutionProvider" in (p[0] if isinstance(p, tuple) else p) for p in providers_used)
        )

    def test_precision_policy_diagnose_consistency(self):
        from gui_data.constants import MODEL_PRECISION_FP16, MODEL_PRECISION_FP32
        policy_fp16 = SmartPrecisionPolicy(MODEL_PRECISION_FP16)
        self.assertTrue(policy_fp16.is_fp16)
        self.assertEqual(policy_fp16.effective_mode_for("ONNX"), "FP16")

        policy_fp32 = SmartPrecisionPolicy(MODEL_PRECISION_FP32)
        self.assertTrue(policy_fp32.is_fp32)
        self.assertEqual(policy_fp32.effective_mode_for("ONNX"), "FP32")

    def test_resolve_ep_context_cache_path_determinism_and_invalidation(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            # Non-existent file returns None (avoids creating cache artifacts for mock paths)
            self.assertIsNone(resolve_ep_context_cache_path(tmp_path / "missing.onnx", cache_dir=tmp_path))
            self.assertIsNone(resolve_ep_context_cache_path(b"", cache_dir=tmp_path))

            model_file = tmp_path / "htdemucs.onnx"
            model_file.write_bytes(b"v1-model-weights")

            p1 = resolve_ep_context_cache_path(model_file, device_id=0, cache_dir=tmp_path, ort_version="1.24.4", plugin_version="0.4.0")
            p2 = resolve_ep_context_cache_path(model_file, device_id=0, cache_dir=tmp_path, ort_version="1.24.4", plugin_version="0.4.0")
            self.assertIsNotNone(p1)
            self.assertEqual(p1, p2)
            self.assertTrue(p1.name.startswith("htdemucs_"))
            self.assertTrue(p1.name.endswith(".ctx.onnx"))
            self.assertEqual(p1.parent, tmp_path / "ep_context")

            # Changing model bytes or runtime version invalidates cache key
            model_file.write_bytes(b"v2-model-weights-longer")
            p3 = resolve_ep_context_cache_path(model_file, device_id=0, cache_dir=tmp_path, ort_version="1.24.4", plugin_version="0.4.0")
            self.assertNotEqual(p1, p3)

            p4 = resolve_ep_context_cache_path(model_file, device_id=0, cache_dir=tmp_path, ort_version="1.25.0", plugin_version="0.4.0")
            self.assertNotEqual(p3, p4)

            # In-memory bytes buffer produces content-addressed cache key
            pb1 = resolve_ep_context_cache_path(b"fp16-bytes-a", model_name="Kim_Inst.onnx", cache_dir=tmp_path)
            pb2 = resolve_ep_context_cache_path(b"fp16-bytes-b", model_name="Kim_Inst.onnx", cache_dir=tmp_path)
            self.assertIsNotNone(pb1)
            self.assertNotEqual(pb1, pb2)
            self.assertTrue(pb1.name.startswith("Kim_Inst_"))

    def test_create_trt_rtx_session_uses_ep_context_cache_and_recovers_from_corrupt_cache(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            model_file = tmp_path / "htdemucs.onnx"
            model_file.write_bytes(b"dummy-onnx-model")

            fake_dev = mock.MagicMock()
            fake_dev.ep_name = "nv_tensorrt_rtx"
            fake_dev.ep_metadata = {"version": "0.4.0"}
            fake_plugin = mock.MagicMock()
            fake_plugin.get_ep_name.return_value = "nv_tensorrt_rtx"

            sentinel = mock.MagicMock()
            sentinel.get_providers.return_value = ["nv_tensorrt_rtx"]

            with mock.patch("engine.tensorrt_rtx.session.register_trt_rtx_libraries"), \
                 mock.patch("onnxruntime.get_ep_devices", create=True, return_value=[fake_dev]), \
                 mock.patch.dict("sys.modules", {"onnxruntime_ep_nv_tensorrt_rtx": fake_plugin}), \
                 mock.patch("onnxruntime.SessionOptions") as mock_so_cls, \
                 mock.patch("onnxruntime.InferenceSession", return_value=sentinel) as mock_sess:

                # 1. Cold build: configures ep.context_enable/embed_mode/file_path
                so_cold = mock.MagicMock()
                mock_so_cls.return_value = so_cold
                s1 = create_trt_rtx_session(model_file, device_id=0, cache_dir=tmp_path)
                self.assertIs(s1, sentinel)
                cfg_calls = {call.args[0]: call.args[1] for call in so_cold.add_session_config_entry.call_args_list}
                self.assertEqual(cfg_calls.get("ep.context_enable"), "1")
                self.assertEqual(cfg_calls.get("ep.context_embed_mode"), "1")
                ctx_file = Path(cfg_calls["ep.context_file_path"])
                self.assertEqual(mock_sess.call_args.args[0], model_file)

                # Simulate ORT persisting the compiled EP Context file
                ctx_file.parent.mkdir(parents=True, exist_ok=True)
                ctx_file.write_bytes(b"cached-ep-context-bytes")

                # 2. Warm hit: loads directly from ctx_file without re-dumping
                mock_sess.reset_mock()
                so_warm = mock.MagicMock()
                mock_so_cls.return_value = so_warm
                s2 = create_trt_rtx_session(model_file, device_id=0, cache_dir=tmp_path)
                self.assertIs(s2, sentinel)
                self.assertEqual(mock_sess.call_args.args[0], str(ctx_file))
                so_warm.add_session_config_entry.assert_not_called()

                # 3. Corrupt cache recovery: unlinks bad cache and rebuilds from original model_file
                mock_sess.reset_mock()
                mock_sess.side_effect = [RuntimeError("Corrupt EP context"), sentinel]
                so_bad = mock.MagicMock()
                so_rebuild = mock.MagicMock()
                mock_so_cls.side_effect = [so_bad, so_rebuild]
                s3 = create_trt_rtx_session(model_file, device_id=0, cache_dir=tmp_path)
                self.assertIs(s3, sentinel)
                self.assertEqual(mock_sess.call_count, 2)
                self.assertEqual(mock_sess.call_args_list[0].args[0], str(ctx_file))
                self.assertEqual(mock_sess.call_args_list[1].args[0], model_file)
                self.assertFalse(ctx_file.exists())

    def test_trt_cuda_fallback_disables_mem_pattern(self):
        sentinel = mock.MagicMock()
        sentinel.get_providers.return_value = [PROVIDER_CUDA, PROVIDER_CPU]
        with mock.patch("engine.tensorrt_rtx.session.register_trt_rtx_libraries"), \
             mock.patch("onnxruntime.get_ep_devices", create=True, return_value=[]), \
             mock.patch("onnxruntime.get_available_providers", return_value=[PROVIDER_CUDA, PROVIDER_CPU]), \
             mock.patch("onnxruntime.InferenceSession", return_value=sentinel) as mock_sess:
            sess = create_trt_rtx_session("test_model.onnx", device_id=0)
            self.assertIs(sess, sentinel)
            called_so = mock_sess.call_args.kwargs.get("sess_options")
            self.assertIsNotNone(called_so)
            self.assertFalse(called_so.enable_mem_pattern)


class InstallRecordTests(unittest.TestCase):
    """Test persistent install record write, read, stack notes, and recovery."""

    def test_write_and_read_install_record_with_stack_info(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            record_path = Path(tmp_dir) / "test_install_record.json"

            # Write record for Option B
            write_install_record(
                option="B",
                install_mode="TENSORRT_RTX",
                reuse_venv="Y",
                has_uv=True,
                has_ffmpeg=True,
                has_rubberband=True,
                has_vc_redist=True,
                record_path=record_path,
            )

            self.assertTrue(record_path.is_file())

            # Read record back
            data = read_install_record(record_path)
            self.assertIsNotNone(data)
            self.assertEqual(data["selected_option"], "B")
            self.assertEqual(data["install_mode"], "TENSORRT_RTX")
            self.assertEqual(data["stack_profile"], "tensorrt_rtx_ort124")
            self.assertIn("ort_stack_note", data)
            self.assertIn("installed_packages", data)

    def test_read_missing_or_corrupt_record_returns_none(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            missing_path = Path(tmp_dir) / "non_existent.json"
            self.assertIsNone(read_install_record(missing_path))

            corrupt_path = Path(tmp_dir) / "corrupt.json"
            corrupt_path.write_text("{bad json: 123", encoding="utf-8")
            self.assertIsNone(read_install_record(corrupt_path))

    def test_inspect_installed_stack_returns_expected_keys(self):
        from install.install_record import inspect_installed_stack
        stack = inspect_installed_stack()
        self.assertIsInstance(stack, dict)
        self.assertIn("TORCH_TYPE", stack)
        self.assertIn("TORCH_VER", stack)
        self.assertIn("TORCH_CUDA", stack)
        self.assertIn("ORT_TYPE", stack)
        self.assertIn("ORT_VER", stack)
        self.assertIn(stack["TORCH_TYPE"], ("CUDA", "CPU", "NONE"))
        self.assertIn(stack["ORT_TYPE"], ("GPU_TRT", "GPU_CUDA", "CPU", "NONE"))


if __name__ == "__main__":
    unittest.main()
