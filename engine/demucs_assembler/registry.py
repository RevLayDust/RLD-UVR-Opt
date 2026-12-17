# SPDX-License-Identifier: MIT
# Copyright (C) 2026 RevLayDust

"""Registry of supported Demucs v4 ONNX blueprints and official Meta checkpoints."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BLUEPRINTS_DIR = PROJECT_ROOT / "models" / "Demucs_Models" / "onnx_blueprints"
DEFAULT_DEMUCS_REPO_DIR = PROJECT_ROOT / "models" / "Demucs_Models" / "v3_v4_repo"

META_HYBRID_TRANSFORMER_BASE_URL = (
    "https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/"
)


@dataclass(frozen=True)
class DemucsBlueprintSpec:
    """Metadata describing a blueprint-backed Demucs v4 ONNX model."""

    model_id: str
    display_name: str
    legacy_label: str
    th_filename: str
    th_url: str
    th_sha256: str
    onnx_filename: str
    yaml_filename: str
    yaml_content: str
    skeleton_filename: str
    weight_map_filename: str
    stems: Tuple[str, ...]

    def skeleton_path(self, blueprints_dir: Optional[Path] = None) -> Path:
        base = Path(blueprints_dir) if blueprints_dir is not None else BLUEPRINTS_DIR
        return base / self.skeleton_filename

    def weight_map_path(self, blueprints_dir: Optional[Path] = None) -> Path:
        base = Path(blueprints_dir) if blueprints_dir is not None else BLUEPRINTS_DIR
        return base / self.weight_map_filename


DEMUCS_BLUEPRINT_REGISTRY: Dict[str, DemucsBlueprintSpec] = {
    "htdemucs": DemucsBlueprintSpec(
        model_id="htdemucs",
        display_name="Demucs v4: htdemucs",
        legacy_label="v4 | htdemucs",
        th_filename="955717e8-8726e21a.th",
        th_url=f"{META_HYBRID_TRANSFORMER_BASE_URL}955717e8-8726e21a.th",
        th_sha256="8726e21a993978c7ba086d3872e7608d7d5bfca646ca4aca459ffda844faa8b4",
        onnx_filename="htdemucs.onnx",
        yaml_filename="htdemucs.yaml",
        yaml_content="models: ['955717e8']\r\n",
        skeleton_filename="htdemucs_skeleton.onnx.gz",
        weight_map_filename="htdemucs_weight_map.json",
        stems=("drums", "bass", "other", "vocals"),
    ),
    "htdemucs_6s": DemucsBlueprintSpec(
        model_id="htdemucs_6s",
        display_name="Demucs v4: htdemucs_6s",
        legacy_label="v4 | htdemucs_6s",
        th_filename="5c90dfd2-34c22ccb.th",
        th_url=f"{META_HYBRID_TRANSFORMER_BASE_URL}5c90dfd2-34c22ccb.th",
        th_sha256="34c22ccb381c6f9fdbf324f04e1e2fe21aaaf293f5ded163a162697ff9a02ddd",
        onnx_filename="htdemucs_6s.onnx",
        yaml_filename="htdemucs_6s.yaml",
        yaml_content="models: ['5c90dfd2']\r\n",
        skeleton_filename="htdemucs_6s_skeleton.onnx.gz",
        weight_map_filename="htdemucs_6s_weight_map.json",
        stems=("drums", "bass", "other", "vocals", "guitar", "piano"),
    ),
}


def list_supported_models() -> Tuple[str, ...]:
    """Return canonical model IDs supported by the local ONNX assembler."""
    return tuple(DEMUCS_BLUEPRINT_REGISTRY.keys())


def get_spec(model_id: str) -> DemucsBlueprintSpec:
    """Return the blueprint specification for a canonical Demucs model ID."""
    key = str(model_id).strip().lower()
    if key not in DEMUCS_BLUEPRINT_REGISTRY:
        supported = ", ".join(DEMUCS_BLUEPRINT_REGISTRY.keys())
        raise ValueError(
            f"Unsupported Demucs ONNX blueprint '{model_id}'. Supported models: {supported}."
        )
    return DEMUCS_BLUEPRINT_REGISTRY[key]


def find_spec_by_display_name(display_name: str) -> Optional[DemucsBlueprintSpec]:
    """Match a UVR Download Center display name (e.g. 'Demucs v4: htdemucs')."""
    if not display_name:
        return None
    norm = str(display_name).strip().lower()
    for spec in DEMUCS_BLUEPRINT_REGISTRY.values():
        if norm in (spec.display_name.lower(), spec.legacy_label.lower()):
            return spec
    return None


def find_spec_by_th_filename(filename: str) -> Optional[DemucsBlueprintSpec]:
    """Match an official Meta checkpoint filename or path."""
    if not filename:
        return None
    base = Path(str(filename).strip()).name.lower()
    for spec in DEMUCS_BLUEPRINT_REGISTRY.values():
        if base == spec.th_filename.lower():
            return spec
    return None


def find_spec_by_identifier(identifier: str) -> Optional[DemucsBlueprintSpec]:
    """Match any common Demucs model identifier (name, filename, path, or display label)."""
    if not identifier:
        return None
    raw = str(identifier).strip()
    norm = raw.lower()
    if norm.endswith(" (onnx)"):
        norm = norm[: -len(" (onnx)")].strip()
    base = Path(norm).name
    stem = Path(norm).stem

    for spec in DEMUCS_BLUEPRINT_REGISTRY.values():
        candidates = {
            spec.model_id.lower(),
            spec.display_name.lower(),
            spec.legacy_label.lower(),
            spec.onnx_filename.lower(),
            spec.yaml_filename.lower(),
            f"{spec.model_id.lower()}.yml",
            spec.th_filename.lower(),
            Path(spec.th_filename).stem.lower(),
            spec.th_filename.split("-", 1)[0].lower(),
        }
        if norm in candidates or base in candidates or stem in candidates:
            return spec
    return None
