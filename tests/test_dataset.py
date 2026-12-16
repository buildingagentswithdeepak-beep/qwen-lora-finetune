import json

import pytest

from qwen_lora_ft.config import SYSTEM_PROMPT
from qwen_lora_ft.dataset import (
    load_validated,
    read_jsonl,
    validate_messages,
    validate_rows,
)


def conv(q="What is Azure AI Foundry?", a="A platform for building AI apps.", system=True):
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}] if system else []
    msgs += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
    return {"messages": msgs}


def test_valid_conversation_with_system_is_accepted():
    assert validate_messages(conv()["messages"]) is None


def test_valid_conversation_without_system_is_accepted():
    assert validate_messages(conv(system=False)["messages"]) is None


def test_multi_turn_alternation_is_accepted():
    msgs = [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "q2"},
        {"role": "assistant", "content": "a2"},
    ]
    assert validate_messages(msgs) is None


@pytest.mark.parametrize(
    "messages, fragment",
    [
        ([], "non-empty"),
        ("not a list", "non-empty"),
        ([{"role": "bot", "content": "x"}], "invalid role"),
        ([{"role": "user", "content": "   "}, {"role": "assistant", "content": "a"}], "empty content"),
        ([{"role": "user", "content": "q"}], "final message must be assistant"),
        ([{"role": "assistant", "content": "a"}], "alternate"),
        ([{"role": "user", "content": "q"}, {"role": "user", "content": "q2"}], "alternate"),
        ([{"role": "system", "content": "s"}], "no user/assistant"),
        (
            [
                {"role": "system", "content": "s"},
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": "a"},
                {"role": "system", "content": "late"},
            ],
            "system message allowed only once",
        ),
        ([{"role": "user", "content": "q"}, "oops"], "not an object"),
    ],
)
def test_invalid_conversations_report_specific_reason(messages, fragment):
    reason = validate_messages(messages)
    assert reason is not None
    assert fragment in reason


def test_validate_rows_splits_accepted_and_rejected_with_line_numbers():
    rows = [conv(), {"messages": [{"role": "user", "content": "lonely"}]}, conv(q="Q2")]
    report = validate_rows(rows)
    assert len(report.accepted) == 2
    assert [r.line_no for r in report.rejected] == [2]


def test_token_counter_rejects_rows_over_max_length():
    rows = [conv(), conv(q="long")]
    report = validate_rows(rows, token_counter=lambda m: 2000 if "long" in m[-2]["content"] else 10,
                           max_length=1024)
    assert len(report.accepted) == 1
    assert "max_length=1024" in report.rejected[0].reason


def test_read_jsonl_skips_blank_lines_and_flags_parse_errors(tmp_path):
    p = tmp_path / "azure_qa.jsonl"
    p.write_text(json.dumps(conv()) + "\n\n{not json\n", encoding="utf-8")
    report = load_validated(p)
    assert len(report.accepted) == 1
    assert "_line_no" not in report.accepted[0]
    assert len(report.rejected) == 1
    assert report.rejected[0].line_no == 3  # true file line, blank line 2 counted
    assert "JSON decode error" in report.rejected[0].reason


def test_load_validated_end_to_end_counts(tmp_path):
    p = tmp_path / "q.jsonl"
    lines = [json.dumps(conv(q=f"Q{i}")) for i in range(5)]
    lines.append(json.dumps({"messages": []}))
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    report = load_validated(p)
    assert len(report.accepted) == 5
    assert len(report.rejected) == 1
    assert len(read_jsonl(p)) == 6
