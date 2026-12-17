# SPDX-License-Identifier: MIT
# Copyright (C) 2026 RevLayDust

"""Pure-Python local Demucs ONNX assembler from weight-less MIT blueprints."""

from .assembler import (
    AssemblyError,
    assemble_demucs_onnx,
    download_and_assemble_demucs,
    ensure_demucs_onnx_from_local_th,
)
from .dsp_generator import (
    generate_dsp_tensor,
    generate_istft_matmul_basis,
    generate_istft_ola_envelope,
    generate_sinusoidal_pos_inv_freq,
    generate_stft_bases,
)
from .registry import (
    BLUEPRINTS_DIR,
    DEFAULT_DEMUCS_REPO_DIR,
    DEMUCS_BLUEPRINT_REGISTRY,
    DemucsBlueprintSpec,
    find_spec_by_display_name,
    find_spec_by_identifier,
    find_spec_by_th_filename,
    get_spec,
    list_supported_models,
)
from .safe_th_loader import (
    CheckpointIntegrityError,
    CheckpointSecurityError,
    compute_file_sha256,
    load_th_state_dict,
    verify_checkpoint_sha256,
)

__all__ = [
    "AssemblyError",
    "BLUEPRINTS_DIR",
    "CheckpointIntegrityError",
    "CheckpointSecurityError",
    "DEFAULT_DEMUCS_REPO_DIR",
    "DEMUCS_BLUEPRINT_REGISTRY",
    "DemucsBlueprintSpec",
    "assemble_demucs_onnx",
    "compute_file_sha256",
    "download_and_assemble_demucs",
    "ensure_demucs_onnx_from_local_th",
    "find_spec_by_display_name",
    "find_spec_by_identifier",
    "find_spec_by_th_filename",
    "generate_dsp_tensor",
    "generate_istft_matmul_basis",
    "generate_istft_ola_envelope",
    "generate_sinusoidal_pos_inv_freq",
    "generate_stft_bases",
    "get_spec",
    "list_supported_models",
    "load_th_state_dict",
    "verify_checkpoint_sha256",
]
