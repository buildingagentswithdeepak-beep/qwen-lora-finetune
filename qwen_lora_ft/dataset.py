"""Dataset module (SPEC 4.2, 7, 14): schema validation of azure_qa.jsonl rows and split."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from .config import MAX_LENGTH, SPLIT_SEED, SPLIT_TEST_SIZE

ALLOWED_ROLES = frozenset({"system", "user", "assistant"})

TokenCounter = Callable[[list[dict[str, str]]], int]


@dataclass
class RejectedRow:
    line_no: int
    reason: str


@dataclass
class ValidationReport:
    accepted: list[dict[str, Any]] = field(default_factory=list)
    rejected: list[RejectedRow] = field(default_factory=list)


def validate_messages(messages: Any) -> Optional[str]:
    """Return None if valid, else a human-readable reason (SPEC 7 constraints)."""
    if not isinstance(messages, list) or not messages:
        return "messages must be a non-empty list"
    for i, m in enumerate(messages):
        if not isinstance(m, dict):
            return f"message {i} is not an object"
        role = m.get("role")
        content = m.get("content")
        if role not in ALLOWED_ROLES:
            return f"message {i} has invalid role {role!r}"
        if not isinstance(content, str) or not content.strip():
            return f"message {i} has empty content"
    body = messages
    if body[0]["role"] == "system":
        body = body[1:]
    if any(m["role"] == "system" for m in body):
        return "system message allowed only once, at position 0"
    if not body:
        return "no user/assistant turns"
    for i, m in enumerate(body):
        expected = "user" if i % 2 == 0 else "assistant"
        if m["role"] != expected:
            return f"turns must alternate user/assistant; turn {i} is {m['role']!r}"
    if body[-1]["role"] != "assistant":
        return "final message must be assistant"
    return None


def validate_rows(
    rows: list[dict[str, Any]],
    token_counter: Optional[TokenCounter] = None,
    max_length: int = MAX_LENGTH,
) -> ValidationReport:
    """Validate parsed rows. If token_counter is given, rows whose rendered length
    exceeds max_length are rejected (SPEC 7: longer rows lose their answer)."""
    report = ValidationReport()
    for idx, row in enumerate(rows, start=1):
        messages = row.get("messages") if isinstance(row, dict) else None
        reason = validate_messages(messages)
        if reason is None and token_counter is not None and messages is not None:
            if token_counter(messages) > max_length:
                reason = f"rendered length exceeds max_length={max_length}"
        if reason is None:
            report.accepted.append(row)
        else:
            report.rejected.append(RejectedRow(line_no=idx, reason=reason))
    return report


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    row = {"_parse_error": "row is not a JSON object"}
                row["_line_no"] = line_no
            except json.JSONDecodeError as exc:
                row = {"_parse_error": f"JSON decode error: {exc.msg}", "_line_no": line_no}
            rows.append(row)
    return rows


def load_validated(
    path: str | Path,
    token_counter: Optional[TokenCounter] = None,
) -> ValidationReport:
    rows = read_jsonl(path)  # parse-error rows carry their true file line number
    report = ValidationReport()
    parsed: list[tuple[int, dict[str, Any]]] = []
    for idx, row in enumerate(rows, start=1):
        if "_parse_error" in row:
            report.rejected.append(RejectedRow(line_no=row["_line_no"], reason=row["_parse_error"]))
        else:
            parsed.append((row["_line_no"], row))
    for line_no, row in parsed:
        row.pop("_line_no", None)  # internal bookkeeping must not leak into training rows
        inner = validate_rows([row], token_counter=token_counter)
        if inner.accepted:
            report.accepted.append(row)
        else:
            reason = inner.rejected[0].reason
            report.rejected.append(RejectedRow(line_no=line_no, reason=reason))
    return report


def split_dataset(ds: Any, test_size: float = SPLIT_TEST_SIZE, seed: int = SPLIT_SEED) -> Any:
    """SPEC 4.2: 90/10 split, seed 42. ds is a datasets.Dataset."""
    return ds.train_test_split(test_size=test_size, seed=seed)


def smoke_slice(ds: Any, n: int) -> Any:
    """SPEC 9/14: deterministic first-n slice used by the SMOKE_TEST flag."""
    return ds.select(range(min(n, len(ds))))
