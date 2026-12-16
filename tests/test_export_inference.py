import json

import pytest

from qwen_lora_ft.export import (
    AdapterArtifactError,
    assert_adapter_artifacts,
    check_adapter_config_file,
    diff_adapter_config,
    expected_adapter_hyperparams,
)
from qwen_lora_ft.inference import (
    EVAL_PANEL,
    assert_panel_disjoint,
    build_prompt_messages,
    render_comparison,
)
from qwen_lora_ft.config import SYSTEM_PROMPT


# --- SPEC 4.6 adapter artifacts ------------------------------------------------

def test_missing_adapter_files_are_reported(tmp_path):
    (tmp_path / "adapter_config.json").write_text("{}")
    with pytest.raises(AdapterArtifactError, match="adapter_model.safetensors"):
        assert_adapter_artifacts(tmp_path)


def test_empty_safetensors_is_rejected(tmp_path):
    (tmp_path / "adapter_config.json").write_text("{}")
    (tmp_path / "adapter_model.safetensors").write_bytes(b"")
    with pytest.raises(AdapterArtifactError, match="empty"):
        assert_adapter_artifacts(tmp_path)


def test_valid_adapter_returns_measured_size(tmp_path):
    (tmp_path / "adapter_config.json").write_text("{}")
    (tmp_path / "adapter_model.safetensors").write_bytes(b"x" * 123)
    assert assert_adapter_artifacts(tmp_path) == 123


# --- SPEC 14 regression of adapter_config.json ----------------------------------

def _good_config():
    return dict(expected_adapter_hyperparams())


def test_matching_adapter_config_has_no_diffs():
    assert diff_adapter_config(_good_config()) == []


def test_target_module_order_does_not_matter():
    cfg = _good_config()
    cfg["target_modules"] = list(reversed(cfg["target_modules"]))
    assert diff_adapter_config(cfg) == []


def test_hyperparameter_drift_is_detected():
    cfg = _good_config()
    cfg["r"] = 8
    cfg["lora_alpha"] = 16
    diffs = diff_adapter_config(cfg)
    assert any(d.startswith("r:") for d in diffs)
    assert any(d.startswith("lora_alpha:") for d in diffs)


def test_check_adapter_config_file_reads_disk(tmp_path):
    (tmp_path / "adapter_config.json").write_text(json.dumps(_good_config()))
    assert check_adapter_config_file(tmp_path) == []


# --- SPEC 4.7 evaluation panel ----------------------------------------------------

def test_panel_has_five_questions():
    assert len(EVAL_PANEL) == 5


def test_panel_disjoint_from_training_passes():
    assert_panel_disjoint(["Something else entirely"])


def test_panel_leak_is_detected_case_insensitively():
    with pytest.raises(ValueError, match="leaked"):
        assert_panel_disjoint([EVAL_PANEL[0].upper()])


def test_build_prompt_messages_uses_spec_system_prompt():
    msgs = build_prompt_messages("What is Azure AI Foundry?")
    assert msgs[0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert msgs[1]["role"] == "user"


def test_build_prompt_messages_rejects_blank_question():
    with pytest.raises(ValueError):
        build_prompt_messages("   ")


def test_render_comparison_lists_base_and_tuned_per_question():
    out = render_comparison([("Q1", "base1", "tuned1"), ("Q2", "base2", "tuned2")])
    assert "[1] Q: Q1" in out
    assert "BASE : base1" in out
    assert "TUNED: tuned2" in out
