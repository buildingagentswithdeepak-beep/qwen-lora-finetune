"""Inference helpers and evaluation panel (SPEC 4.7, 8)."""

from __future__ import annotations

from typing import Any, Iterable, Sequence

from .config import EVAL_PANEL_SIZE, MAX_NEW_TOKENS, SYSTEM_PROMPT

# SPEC 4.7: fixed held-out panel. Must not appear in the training data (checked in tests).
EVAL_PANEL: tuple[str, ...] = (
    "What is Azure AI Foundry?",
    "How do I deploy a model to an Azure AI endpoint?",
    "What does an Azure AI Search index store?",
    "How can I limit access to my Azure AI resources?",
    "Where can I view token usage for an Azure OpenAI deployment?",
)
assert len(EVAL_PANEL) == EVAL_PANEL_SIZE


def build_prompt_messages(question: str) -> list[dict[str, str]]:
    if not question or not question.strip():
        raise ValueError("question must be non-empty")
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]


def render_prompt(tokenizer: Any, question: str) -> str:
    return tokenizer.apply_chat_template(
        build_prompt_messages(question), tokenize=False, add_generation_prompt=True
    )


def generate(model: Any, tokenizer: Any, question: str,
             max_new_tokens: int = MAX_NEW_TOKENS) -> str:
    """SPEC 8: returns only the newly generated text. Stops at the chat end token so the
    model does not continue by inventing the next user turn."""
    prompt = render_prompt(tokenizer, question)
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    stop_ids = [tokenizer.convert_tokens_to_ids("<|im_end|>"), tokenizer.eos_token_id]
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                         eos_token_id=stop_ids, pad_token_id=tokenizer.eos_token_id)
    new_tokens = out[0][inputs["input_ids"].shape[-1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def assert_panel_disjoint(train_questions: Iterable[str],
                          panel: Sequence[str] = EVAL_PANEL) -> None:
    """SPEC 4.7 'held-out' guarantee: no panel question may be in the training set."""
    train_set = {q.strip().lower() for q in train_questions}
    leaked = [q for q in panel if q.strip().lower() in train_set]
    if leaked:
        raise ValueError(f"evaluation panel questions leaked into training data: {leaked}")


def render_comparison(rows: Sequence[tuple[str, str, str]]) -> str:
    """SPEC 4.7 side-by-side table: rows of (question, base_answer, tuned_answer)."""
    lines = []
    for i, (q, base, tuned) in enumerate(rows, start=1):
        lines.append(f"[{i}] Q: {q}")
        lines.append(f"    BASE : {base}")
        lines.append(f"    TUNED: {tuned}")
    return "\n".join(lines)
