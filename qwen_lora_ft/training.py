"""Environment checks, LoRA config and SFT config builders (SPEC 4.1, 4.3, 4.4, 4.5, 9, 13)."""

from __future__ import annotations

import math
from importlib import metadata
from typing import Any, Optional

from .config import (
    GRAD_ACCUM,
    LEARNING_RATE,
    LOGGING_STEPS,
    LORA_ALPHA,
    LORA_DROPOUT,
    LORA_R,
    LORA_TARGET_MODULES,
    LR_SCHEDULER,
    MAX_LENGTH,
    NUM_EPOCHS,
    PER_DEVICE_BATCH,
    PINNED_VERSIONS,
    SMOKE_MAX_STEPS,
    WARMUP_RATIO,
)


class PipelineEnvironmentError(RuntimeError):
    """Raised when the runtime does not match the SPEC pins (fail fast, SPEC 13)."""


def check_pinned_versions(installed: Optional[dict[str, str]] = None) -> list[str]:
    """Return a list of mismatch descriptions; empty list means all pins match.
    `installed` may be injected for tests; otherwise importlib.metadata is queried."""
    mismatches: list[str] = []
    for pkg, pinned in PINNED_VERSIONS.items():
        if installed is not None:
            actual = installed.get(pkg)
        else:
            try:
                actual = metadata.version(pkg)
            except metadata.PackageNotFoundError:
                actual = None
        if actual != pinned:
            mismatches.append(f"{pkg}: pinned {pinned}, installed {actual}")
    return mismatches


def assert_pinned_versions(installed: Optional[dict[str, str]] = None) -> None:
    mismatches = check_pinned_versions(installed)
    if mismatches:
        raise PipelineEnvironmentError("Version drift: " + "; ".join(mismatches))


def select_precision(cuda_capability_major: Optional[int]) -> str:
    """SPEC 4.3: bf16 only on compute capability >= 8 (A100/L4); otherwise fp16 (T4).
    None means no CUDA device, which is an error for this pipeline."""
    if cuda_capability_major is None:
        raise PipelineEnvironmentError("CUDA GPU required: torch.cuda.is_available() is False")
    return "bf16" if cuda_capability_major >= 8 else "fp16"


def require_chat_template(tokenizer: Any) -> None:
    """SPEC 9(a): fail loud if the Base repo ships no chat template."""
    if getattr(tokenizer, "chat_template", None) is None:
        raise PipelineEnvironmentError(
            "tokenizer.chat_template is None; set the ChatML template or chat_template_path "
            "(SPEC 4.2 fallback) before training"
        )


def build_lora_config() -> Any:
    """SPEC 4.4 exact configuration."""
    from peft import LoraConfig, TaskType

    return LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=list(LORA_TARGET_MODULES),
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )


def warmup_steps_for(total_steps: int) -> int:
    """SPEC 4.5 specifies warmup_ratio=0.05, but transformers 5.23.0 (the pinned
    version) removed warmup_ratio from TrainingArguments/SFTConfig. We keep the intent
    by converting the ratio to an integer warmup_steps over the real step count."""
    if total_steps <= 0:
        raise ValueError("total_steps must be positive")
    return max(1, math.ceil(WARMUP_RATIO * total_steps))


def total_optimizer_steps(num_examples: int, epochs: int = NUM_EPOCHS,
                          per_device_batch: int = PER_DEVICE_BATCH,
                          grad_accum: int = GRAD_ACCUM) -> int:
    """Optimizer steps for a single-process run (drop_last=False, ceil division)."""
    if num_examples <= 0:
        raise ValueError("num_examples must be positive")
    per_step = per_device_batch * grad_accum
    return math.ceil(num_examples / per_step) * epochs


def build_sft_config(
    output_dir: str,
    precision: str = "fp16",
    smoke: bool = False,
    total_steps: Optional[int] = None,
    **overrides: Any,
) -> Any:
    """SPEC 4.5 configuration. smoke=True applies SPEC 9 smoke settings (max_steps=5).
    total_steps is needed to convert the spec's warmup_ratio into warmup_steps.
    `overrides` lets tests run on CPU (e.g. use_cpu=True, fp16=False, bf16=False)."""
    from trl import SFTConfig

    if precision not in ("bf16", "fp16"):
        raise ValueError(f"precision must be 'bf16' or 'fp16', got {precision!r}")
    if total_steps is None:
        raise ValueError("total_steps is required to derive warmup_steps (see warmup_steps_for)")
    kwargs: dict[str, Any] = dict(
        output_dir=output_dir,
        max_length=MAX_LENGTH,
        per_device_train_batch_size=PER_DEVICE_BATCH,
        gradient_accumulation_steps=GRAD_ACCUM,
        num_train_epochs=NUM_EPOCHS,
        learning_rate=LEARNING_RATE,
        lr_scheduler_type=LR_SCHEDULER,
        warmup_steps=warmup_steps_for(total_steps),
        logging_steps=LOGGING_STEPS,
        eval_strategy="epoch",
        save_strategy="epoch",  # SPEC 10/13: bounds Colab disconnect loss to one epoch
        bf16=precision == "bf16",
        fp16=precision == "fp16",
        gradient_checkpointing=True,
        report_to=[],
        packing=False,
    )
    if smoke:
        kwargs["max_steps"] = SMOKE_MAX_STEPS
    kwargs.update(overrides)
    return SFTConfig(**kwargs)


def build_trainer(model: Any, tokenizer: Any, args: Any, train_ds: Any, eval_ds: Any,
                  peft_config: Any) -> Any:
    """SPEC 4.5: pass peft_config to the trainer; do not call get_peft_model yourself."""
    from trl import SFTTrainer

    return SFTTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
