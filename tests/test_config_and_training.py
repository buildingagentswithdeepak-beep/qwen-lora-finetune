import math

import pytest

from qwen_lora_ft import config as C
from qwen_lora_ft.training import (
    PipelineEnvironmentError,
    assert_pinned_versions,
    build_lora_config,
    build_sft_config,
    check_pinned_versions,
    require_chat_template,
    select_precision,
    total_optimizer_steps,
    warmup_steps_for,
)

T = 40  # arbitrary total step count for config tests


# --- SPEC 4.1 version pins -------------------------------------------------

def test_pins_match_spec_section_4_1():
    assert C.PINNED_VERSIONS == {
        "transformers": "5.23.0",
        "trl": "1.18.1",
        "peft": "0.22.0",
        "datasets": "5.2.0",
        "accelerate": "1.16.0",
    }


def test_version_check_reports_every_mismatch():
    installed = dict(C.PINNED_VERSIONS)
    installed["trl"] = "1.19.0"
    installed.pop("peft")
    mismatches = check_pinned_versions(installed)
    assert len(mismatches) == 2
    assert any(m.startswith("trl:") for m in mismatches)
    assert any(m.startswith("peft:") and "installed None" in m for m in mismatches)


def test_assert_pinned_versions_fails_fast_on_drift():
    with pytest.raises(PipelineEnvironmentError, match="Version drift"):
        assert_pinned_versions({**C.PINNED_VERSIONS, "transformers": "4.57.0"})


def test_assert_pinned_versions_passes_when_exact():
    assert_pinned_versions(dict(C.PINNED_VERSIONS))


# --- SPEC 4.3 precision selection -----------------------------------------

@pytest.mark.parametrize("major, expected", [(7, "fp16"), (8, "bf16"), (9, "bf16")])
def test_precision_selected_by_compute_capability(major, expected):
    assert select_precision(major) == expected


def test_precision_without_gpu_is_a_hard_error():
    with pytest.raises(PipelineEnvironmentError, match="CUDA GPU required"):
        select_precision(None)


# --- SPEC 9(a) chat template guard ----------------------------------------

class _Tok:
    def __init__(self, template):
        self.chat_template = template


def test_missing_chat_template_fails_loud():
    with pytest.raises(PipelineEnvironmentError, match="chat_template is None"):
        require_chat_template(_Tok(None))


def test_present_chat_template_passes():
    require_chat_template(_Tok("{{ messages }}"))


# --- SPEC 4.4 LoRA config ---------------------------------------------------

def test_lora_config_matches_spec_4_4():
    cfg = build_lora_config()
    assert cfg.r == 16
    assert cfg.lora_alpha == 32
    assert cfg.lora_dropout == pytest.approx(0.05)
    assert sorted(cfg.target_modules) == sorted(
        ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )
    assert cfg.bias == "none"
    assert cfg.task_type == "CAUSAL_LM"


# --- warmup derivation (spec warmup_ratio=0.05 -> pinned API has warmup_steps) ---

def test_warmup_steps_is_five_percent_ceiling():
    assert warmup_steps_for(40) == 2
    assert warmup_steps_for(100) == 5
    assert warmup_steps_for(1) == 1  # never zero


def test_warmup_rejects_nonpositive_total():
    with pytest.raises(ValueError):
        warmup_steps_for(0)


def test_total_optimizer_steps_uses_effective_batch_16():
    # 300 examples, batch 4 x accum 4 = 16 per step -> ceil(300/16)=19 steps/epoch, x3
    assert total_optimizer_steps(300) == 19 * 3
    assert total_optimizer_steps(16) == 1 * 3


# --- SPEC 4.5 SFT config ----------------------------------------------------

def test_sft_config_matches_spec_4_5(tmp_path):
    args = build_sft_config(str(tmp_path), precision="fp16", total_steps=T)
    assert args.max_length == 1024
    assert args.per_device_train_batch_size == 4
    assert args.gradient_accumulation_steps == 4
    assert args.num_train_epochs == 3
    assert args.learning_rate == pytest.approx(2e-4)
    assert args.lr_scheduler_type.value == "cosine"
    assert args.warmup_steps == math.ceil(0.05 * T)
    assert args.logging_steps == 5
    assert args.packing is False
    assert args.gradient_checkpointing is True
    assert args.fp16 is True and args.bf16 is False
    assert args.save_strategy.value == "epoch"
    assert args.eval_strategy.value == "epoch"


def test_sft_config_bf16_path(tmp_path):
    # No GPU on this host: transformers rejects bf16 unless use_cpu is set. The flag
    # mapping is what we verify here; real bf16 needs an Ampere+ GPU (Colab L4/A100).
    args = build_sft_config(str(tmp_path), precision="bf16", total_steps=T, use_cpu=True)
    assert args.bf16 is True and args.fp16 is False


def test_sft_config_rejects_unknown_precision(tmp_path):
    with pytest.raises(ValueError, match="precision"):
        build_sft_config(str(tmp_path), precision="fp8", total_steps=T)


def test_sft_config_requires_total_steps(tmp_path):
    with pytest.raises(ValueError, match="total_steps"):
        build_sft_config(str(tmp_path), precision="fp16")


def test_smoke_flag_sets_max_steps_five(tmp_path):
    args = build_sft_config(str(tmp_path), precision="fp16", smoke=True, total_steps=5)
    assert args.max_steps == 5


def test_full_run_leaves_max_steps_unset(tmp_path):
    args = build_sft_config(str(tmp_path), precision="fp16", smoke=False, total_steps=T)
    assert args.max_steps == -1
