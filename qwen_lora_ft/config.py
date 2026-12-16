"""Pinned constants from SPEC.md (sections 4.1-4.7, 9, 14)."""

from __future__ import annotations

from typing import Final

MODEL_ID: Final[str] = "Qwen/Qwen2.5-0.5B"  # SPEC 4.3: Base model, not Instruct
OUTPUT_DIR: Final[str] = "qwen-azure-qa-lora"  # SPEC 4.5
ADAPTER_SUBDIR: Final[str] = "final"  # SPEC 4.6

# SPEC 4.1 — pinned versions. torch is intentionally NOT pinned (Colab's CUDA build is used).
PINNED_VERSIONS: Final[dict[str, str]] = {
    "transformers": "5.23.0",
    "trl": "1.18.1",
    "peft": "0.22.0",
    "datasets": "5.2.0",
    "accelerate": "1.16.0",
}

SYSTEM_PROMPT: Final[str] = "You are an expert Azure AI assistant."  # SPEC 4.2

# SPEC 4.4 — LoRA
LORA_R: Final[int] = 16
LORA_ALPHA: Final[int] = 32
LORA_DROPOUT: Final[float] = 0.05
LORA_TARGET_MODULES: Final[tuple[str, ...]] = (
    "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
)

# SPEC 4.5 — trainer
MAX_LENGTH: Final[int] = 1024
PER_DEVICE_BATCH: Final[int] = 4
GRAD_ACCUM: Final[int] = 4  # effective batch 16
NUM_EPOCHS: Final[int] = 3
LEARNING_RATE: Final[float] = 2e-4
LR_SCHEDULER: Final[str] = "cosine"
WARMUP_RATIO: Final[float] = 0.05
LOGGING_STEPS: Final[int] = 5

# SPEC 4.2 / 14 — split and smoke test
SPLIT_TEST_SIZE: Final[float] = 0.1
SPLIT_SEED: Final[int] = 42
SMOKE_ROWS: Final[int] = 20
SMOKE_MAX_STEPS: Final[int] = 5

# SPEC 4.7 — fixed held-out evaluation panel size
EVAL_PANEL_SIZE: Final[int] = 5
MAX_NEW_TOKENS: Final[int] = 256  # SPEC 8
