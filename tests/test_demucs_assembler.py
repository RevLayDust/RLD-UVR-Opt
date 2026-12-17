"""Comprehensive security, parity, lifecycle, and integration tests for engine.demucs_assembler."""

from __future__ import annotations

import ast
import gzip
import io
import json
import os
from pathlib import Path
import pickle
import shutil
import sys
import tempfile
import unittest
from unittest import mock
import zipfile

import numpy as np
import onnx
from onnx import numpy_helper

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.demucs_assembler import (
    BLUEPRINTS_DIR,
    CheckpointIntegrityError,
    CheckpointSecurityError,
    assemble_demucs_onnx,
    compute_file_sha256,
    download_and_assemble_demucs,
    ensure_demucs_onnx_from_local_th,
    find_spec_by_display_name,
    find_spec_by_identifier,
    find_spec_by_th_filename,
    generate_istft_matmul_basis,
    generate_istft_ola_envelope,
    generate_sinusoidal_pos_inv_freq,
    generate_stft_bases,
    get_spec,
    list_supported_models,
    load_th_state_dict,
)


def _tensor_payload_bytes(tensor: onnx.TensorProto) -> int:
    return (
        len(tensor.raw_data)
        + len(tensor.float_data) * 4
        + len(tensor.int32_data) * 4
        + len(tensor.int64_data) * 8
        + len(tensor.double_data) * 8
        + len(tensor.uint64_data) * 8
    )


def _write_fake_zip_checkpoint(path: Path, pkl_bytes: bytes, storages: dict[str, bytes] | None = None) -> None:
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("archive/data.pkl", pkl_bytes)
        if storages:
            for key, raw in storages.items():
                zf.writestr(f"archive/data/{key}", raw)


class TestBlueprintAuditAndZeroTorch(unittest.TestCase):
    """Verify bundled MIT blueprints contain zero pretrained weights and zero torch/tkinter imports."""

    def test_blueprints_contain_zero_pretrained_weight_bytes(self) -> None:
        expected_counts = {
            "htdemucs": (549, 6),
            "htdemucs_6s": (541, 6),
        }
        for model_id in list_supported_models():
            spec = get_spec(model_id)
            sk_path = spec.skeleton_path(BLUEPRINTS_DIR)
            wm_path = spec.weight_map_path(BLUEPRINTS_DIR)
            self.assertTrue(sk_path.is_file(), f"Missing skeleton blueprint: {sk_path}")
            self.assertTrue(wm_path.is_file(), f"Missing weight_map blueprint: {wm_path}")

            with gzip.open(sk_path, "rb") as gz:
                model = onnx.load_from_string(gz.read())

            with wm_path.open("r", encoding="utf-8") as handle:
                wm = json.load(handle)

            exp_inits, exp_dsp = expected_counts[model_id]
            self.assertEqual(len(model.graph.initializer), exp_inits)
            self.assertEqual(len(wm["initializers"]), exp_inits)
            self.assertEqual(len(wm["dsp_constants"]), exp_dsp)

            leaked_init_bytes = sum(_tensor_payload_bytes(i) for i in model.graph.initializer)
            self.assertEqual(
                leaked_init_bytes,
                0,
                f"Blueprint '{model_id}' leaked {leaked_init_bytes} bytes in graph.initializer!",
            )

            for node in model.graph.node:
                if node.op_type != "Constant":
                    continue
                for attr in node.attribute:
                    if attr.name == "value":
                        dims = list(attr.t.dims)
                        n_elem = int(np.prod(dims)) if dims else 1
                        nbytes = _tensor_payload_bytes(attr.t)
                        if n_elem > 8:
                            self.assertEqual(
                                nbytes,
                                0,
                                f"Blueprint '{model_id}' has non-empty large Constant node {node.name} ({dims}).",
                            )

    def test_zero_torch_and_zero_tkinter_imports_in_assembler(self) -> None:
        assembler_dir = REPO_ROOT / "engine" / "demucs_assembler"
        forbidden = []
        for py_file in sorted(assembler_dir.glob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0].lower()
                        if top in ("torch", "tkinter"):
                            forbidden.append((py_file.name, node.lineno, alias.name))
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0].lower()
                    if top in ("torch", "tkinter"):
                        forbidden.append((py_file.name, node.lineno, node.module))

        self.assertEqual(forbidden, [], f"Forbidden imports in engine/demucs_assembler: {forbidden}")

    def test_registry_lookup_helpers(self) -> None:
        self.assertEqual(find_spec_by_display_name("Demucs v4: htdemucs").model_id, "htdemucs")
        self.assertEqual(find_spec_by_display_name("Demucs v4: htdemucs_6s").model_id, "htdemucs_6s")
        self.assertIsNone(find_spec_by_display_name("Demucs v4: htdemucs_ft"))
        self.assertIsNone(find_spec_by_display_name("Demucs v3: mdx"))

        self.assertEqual(find_spec_by_th_filename("955717e8-8726e21a.th").model_id, "htdemucs")
        self.assertEqual(find_spec_by_th_filename("5c90dfd2-34c22ccb.th").model_id, "htdemucs_6s")
        self.assertIsNone(find_spec_by_th_filename("custom_v1.th"))

        for alias in ("htdemucs", "htdemucs.onnx", "htdemucs.yaml", "htdemucs (ONNX)", "955717e8-8726e21a.th"):
            self.assertEqual(find_spec_by_identifier(alias).model_id, "htdemucs")
        self.assertIsNone(find_spec_by_identifier("orphan_model.yaml"))


class TestSafeThLoaderSecurity(unittest.TestCase):
    """Adversarial security tests for the restricted pure-Python .th pickle loader."""

    def test_rejects_arbitrary_code_execution_pickle_payloads(self) -> None:
        class _OsSystemExploit:
            def __reduce__(self):
                return (os.system, ("echo PWNED",))

        class _EvalExploit:
            def __reduce__(self):
                return (eval, ("1 + 1",))

        with tempfile.TemporaryDirectory() as td:
            for name, payload_obj in (("os_system.th", _OsSystemExploit()), ("eval.th", _EvalExploit())):
                malicious_path = Path(td) / name
                _write_fake_zip_checkpoint(malicious_path, pickle.dumps(payload_obj, protocol=2))
                with self.assertRaises(CheckpointSecurityError):
                    load_th_state_dict(malicious_path, allow_unverified_hash=True)

    def test_rejects_path_traversal_storage_key(self) -> None:
        # Build a pickle stream invoking persistent_load with a path traversal storage key
        buf = io.BytesIO()
        pickler = pickle.Pickler(buf, protocol=2)

        class _StorageRef:
            pass

        def _persistent_id(obj):
            if isinstance(obj, _StorageRef):
                return ("storage", "FloatStorage", "../../secret", "cpu", 4)
            return None

        pickler.persistent_id = _persistent_id
        pickler.dump({"state": {"w": _StorageRef()}})

        with tempfile.TemporaryDirectory() as td:
            bad_path = Path(td) / "traversal.th"
            _write_fake_zip_checkpoint(bad_path, buf.getvalue())
            with self.assertRaises(CheckpointSecurityError):
                load_th_state_dict(bad_path, allow_unverified_hash=True)

    def test_rejects_numpy_object_dtype(self) -> None:
        payload = pickle.dumps({"dtype": np.dtype("O")}, protocol=2)
        with tempfile.TemporaryDirectory() as td:
            bad_path = Path(td) / "obj_dtype.th"
            _write_fake_zip_checkpoint(bad_path, payload)
            with self.assertRaises(CheckpointSecurityError):
                load_th_state_dict(bad_path, allow_unverified_hash=True)

    def test_rejects_sha256_mismatch_unless_explicitly_opted_in(self) -> None:
        # Build a valid benign PyTorch ZIP archive using only allowed globals
        raw_tensor = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)

        class _MockRebuild:
            def __init__(self, storage_ref):
                self.storage_ref = storage_ref

        class _StorageRef:
            pass

        # Craft minimal pickle calling torch._utils._rebuild_tensor_v2 via raw opcodes
        # Easier: verify hash mismatch fails BEFORE unpickling even runs
        with tempfile.TemporaryDirectory() as td:
            tampered_path = Path(td) / "tampered.th"
            _write_fake_zip_checkpoint(
                tampered_path,
                pickle.dumps({"state": {}}, protocol=2),
                storages={"0": raw_tensor.tobytes()},
            )
            real_hash = compute_file_sha256(tampered_path)
            wrong_hash = "0" * 64
            self.assertNotEqual(real_hash, wrong_hash)

            with self.assertRaises(CheckpointIntegrityError) as ctx:
                load_th_state_dict(tampered_path, expected_sha256=wrong_hash, allow_unverified_hash=False)
            self.assertIn("SHA-256 mismatch", str(ctx.exception))


class TestDspGenerator(unittest.TestCase):
    """Verify deterministic DSP synthesis tensors and STFT->ISTFT round-trip accuracy."""

    def test_dsp_tensor_shapes_and_properties(self) -> None:
        cos_b, neg_sin_b = generate_stft_bases(4096)
        self.assertEqual(cos_b.shape, (2049, 1, 4096))
        self.assertEqual(neg_sin_b.shape, (2049, 1, 4096))
        self.assertEqual(cos_b.dtype, np.float32)
        self.assertEqual(neg_sin_b.dtype, np.float32)

        istft_b = generate_istft_matmul_basis(4096)
        self.assertEqual(istft_b.shape, (4098, 4096))
        self.assertEqual(istft_b.dtype, np.float32)

        env = generate_istft_ola_envelope(4096, 1024, 340, 2048)
        self.assertEqual(env.shape, (347136,))
        self.assertEqual(env.dtype, np.float32)
        self.assertAlmostEqual(float(env.min()), 1.25, places=6)
        self.assertAlmostEqual(float(env.max()), 1.50, places=6)

        inv_128 = generate_sinusoidal_pos_inv_freq(128)
        inv_96 = generate_sinusoidal_pos_inv_freq(96)
        self.assertEqual(inv_128.shape, (128,))
        self.assertEqual(inv_96.shape, (96,))
        self.assertAlmostEqual(float(inv_128[0]), 1.0, places=6)
        self.assertAlmostEqual(float(inv_96[0]), 1.0, places=6)

    def test_stft_matmul_4way_ola_envelope_roundtrip(self) -> None:
        """Verify our generated STFT + MatMul + 4-way OLA + Envelope achieves exact signal reconstruction."""
        n_fft = 4096
        hop = 1024
        num_frames = 340
        sig_len = (num_frames - 1) * hop  # 347136 samples
        rng = np.random.default_rng(123)
        x = rng.standard_normal(sig_len).astype(np.float32)

        cos_b, neg_sin_b = generate_stft_bases(n_fft)
        istft_b = generate_istft_matmul_basis(n_fft)
        env = generate_istft_ola_envelope(n_fft, hop, num_frames, center_trim=n_fft // 2)

        # Reflect-pad signal by n_fft // 2 on both sides and frame with stride hop
        x_pad = np.pad(x, (n_fft // 2, n_fft // 2), mode="reflect")
        frames = np.lib.stride_tricks.sliding_window_view(x_pad, n_fft)[::hop]
        self.assertEqual(frames.shape, (num_frames, n_fft))

        # STFT projection via cos and -sin kernels
        re = frames @ cos_b[:, 0, :].T
        im = frames @ neg_sin_b[:, 0, :].T
        spec = np.concatenate([re, im], axis=1)  # (340, 4098)

        # ISTFT MatMul + 4-way Overlap-Add + Precomputed Envelope
        synth = (spec @ istft_b).reshape(num_frames, 4, hop)
        q0 = np.pad(synth[:, 0, :], ((0, 3), (0, 0)))
        q1 = np.pad(synth[:, 1, :], ((1, 2), (0, 0)))
        q2 = np.pad(synth[:, 2, :], ((2, 1), (0, 0)))
        q3 = np.pad(synth[:, 3, :], ((3, 0), (0, 0)))
        ola = (q0 + q1 + q2 + q3).reshape(-1)
        recon = ola[n_fft // 2 : len(ola) - n_fft // 2] / env

        max_err = float(np.max(np.abs(recon - x)))
        self.assertLess(max_err, 1e-5, f"STFT->ISTFT round-trip error too large: {max_err}")


class TestAssemblyLifecycleAndIntegration(unittest.TestCase):
    """End-to-end tests using the official local Meta checkpoint (skipped if .th not installed)."""

    def setUp(self) -> None:
        self.spec = get_spec("htdemucs_6s")
        self.source_th = REPO_ROOT / "models" / "Demucs_Models" / "v3_v4_repo" / self.spec.th_filename
        if not self.source_th.is_file():
            self.skipTest(f"Official checkpoint '{self.source_th}' not installed locally.")

    def test_assemble_delete_and_preserve_th_policies(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            th_copy = td_path / self.spec.th_filename
            shutil.copy2(self.source_th, th_copy)

            # Policy 1: preserve .th on success
            out_onnx = assemble_demucs_onnx(
                "htdemucs_6s",
                th_copy,
                output_path=td_path / "htdemucs_6s.onnx",
                delete_th_on_success=False,
            )
            self.assertTrue(out_onnx.is_file())
            self.assertTrue(th_copy.is_file(), "Pre-existing .th should be preserved.")
            self.assertEqual(list(td_path.glob("*.tmp")), [])

            # Policy 2: delete .th on success
            out_onnx.unlink()
            out_onnx2 = assemble_demucs_onnx(
                "htdemucs_6s",
                th_copy,
                output_path=td_path / "htdemucs_6s.onnx",
                delete_th_on_success=True,
            )
            self.assertTrue(out_onnx2.is_file())
            self.assertFalse(th_copy.is_file(), "Temporary downloaded .th should be deleted on success.")

    def test_download_and_assemble_lifecycle_with_mocked_download(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)

            def _fake_download(url, dest_path, progress_callback=None, **kwargs):
                del url, progress_callback, kwargs
                shutil.copy2(self.source_th, dest_path)
                return dest_path

            # Case A: fresh download (no pre-existing .th) -> temp .th deleted after assembly
            with mock.patch("engine.demucs_assembler.assembler._download_file_atomic", side_effect=_fake_download) as m_dl:
                assembled = download_and_assemble_demucs("htdemucs_6s", target_dir=td_path, keep_th=False)
                self.assertEqual(m_dl.call_count, 1)
                self.assertTrue(assembled.is_file())
                self.assertTrue((td_path / self.spec.yaml_filename).is_file())
                self.assertEqual(list(td_path.glob("*.th")), [], "Temp .th should be cleaned up.")

            # Case B: pre-existing user .th -> no download triggered AND user .th preserved
            assembled.unlink()
            user_th = td_path / self.spec.th_filename
            shutil.copy2(self.source_th, user_th)
            with mock.patch("engine.demucs_assembler.assembler._download_file_atomic", side_effect=_fake_download) as m_dl:
                assembled2 = download_and_assemble_demucs("htdemucs_6s", target_dir=td_path, keep_th=False)
                self.assertEqual(m_dl.call_count, 0, "Should reuse local .th without network download.")
                self.assertTrue(assembled2.is_file())
                self.assertTrue(user_th.is_file(), "Pre-existing user .th must be preserved.")

    def test_lazy_assembly_in_separate_and_cli_resolver(self) -> None:
        import separate
        from uvr_cli.cli import build_parser, handle_download_demucs
        from uvr_cli.model_resolver import resolve_model_file

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            th_copy = td_path / self.spec.th_filename
            yaml_copy = td_path / self.spec.yaml_filename
            shutil.copy2(self.source_th, th_copy)
            yaml_copy.write_text(self.spec.yaml_content, encoding="utf-8", newline="")

            # Test ensure_demucs_onnx_from_local_th directly in isolated dir
            assembled = ensure_demucs_onnx_from_local_th("htdemucs_6s.yaml", [td_path])
            self.assertIsNotNone(assembled)
            self.assertEqual(assembled, (td_path / self.spec.onnx_filename).resolve())
            self.assertTrue(th_copy.is_file())

            # Remove ONNX and test separate.resolve_demucs_model lazy path via direct .th
            assembled.unlink()
            resolved_path, fmt, _ = separate.resolve_demucs_model(str(th_copy))
            self.assertEqual(fmt, "onnx")
            self.assertEqual(Path(resolved_path).resolve(), (td_path / self.spec.onnx_filename).resolve())
            self.assertTrue(th_copy.is_file())

            # Remove ONNX and test uvr_cli.model_resolver.resolve_model_file via direct .th
            Path(resolved_path).unlink()
            cli_path, cli_arch = resolve_model_file(str(th_copy), backend="demucs")
            self.assertEqual(cli_arch, "Demucs")
            self.assertEqual(cli_path.resolve(), (td_path / self.spec.onnx_filename).resolve())
            self.assertTrue(th_copy.is_file())

            # Test CLI download-demucs --from-th subcommand
            out_dir = td_path / "cli_out"
            parser = build_parser()
            args = parser.parse_args(
                ["download-demucs", "--from-th", str(th_copy), "-o", str(out_dir)]
            )
            rc = handle_download_demucs(args)
            self.assertEqual(rc, 0)
            self.assertTrue((out_dir / self.spec.onnx_filename).is_file())
            self.assertTrue((out_dir / self.spec.yaml_filename).is_file())
            self.assertTrue(th_copy.is_file())

    def test_uvr_gui_syntax_and_assembler_wiring(self) -> None:
        uvr_source = (REPO_ROOT / "UVR.py").read_text(encoding="utf-8")
        ast.parse(uvr_source, filename="UVR.py")
        self.assertIn("download_and_assemble_demucs", uvr_source)
        self.assertIn("find_spec_by_display_name", uvr_source)


if __name__ == "__main__":
    unittest.main()
