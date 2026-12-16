"""Adapter export checks and regression (SPEC 4.6, 7, 14)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .config import (
    LORA_ALPHA,
    LORA_DROPOUT,
    LORA_R,
    LORA_TARGET_MODULES,
    MODEL_ID,
)

REQUIRED_ADAPTER_FILES = ("adapter_model.safetensors", "adapter_config.json")


class AdapterArtifactError(RuntimeError):
    pass


def assert_adapter_artifacts(adapter_dir: str | Path) -> int:
    """Verify required files exist and are non-empty. Returns the measured
    adapter_model.safetensors size in bytes (SPEC 9(b) replaces the estimate)."""
    d = Path(adapter_dir)
    missing = [f for f in REQUIRED_ADAPTER_FILES if not (d / f).is_file()]
    if missing:
        raise AdapterArtifactError(f"{d} missing: {missing}")
    size = (d / "adapter_model.safetensors").stat().st_size
    if size == 0:
        raise AdapterArtifactError("adapter_model.safetensors is empty")
    return size


def expected_adapter_hyperparams() -> dict[str, Any]:
    return {
        "r": LORA_R,
        "lora_alpha": LORA_ALPHA,
        "lora_dropout": LORA_DROPOUT,
        "target_modules": sorted(LORA_TARGET_MODULES),
        "bias": "none",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": MODEL_ID,
    }


def diff_adapter_config(actual: dict[str, Any]) -> list[str]:
    """SPEC 14 regression: compare adapter_config.json against the expected hyperparams.
    Returns a list of differences (empty = match)."""
    expected = expected_adapter_hyperparams()
    diffs: list[str] = []
    for key, want in expected.items():
        got = actual.get(key)
        if key == "target_modules" and got is not None:
            got = sorted(got)
        if got != want:
            diffs.append(f"{key}: expected {want!r}, got {got!r}")
    return diffs


def check_adapter_config_file(adapter_dir: str | Path) -> list[str]:
    cfg_path = Path(adapter_dir) / "adapter_config.json"
    with cfg_path.open(encoding="utf-8") as fh:
        return diff_adapter_config(json.load(fh))
