"""Offline end-to-end smoke test for the qwen_lora_ft package (SPEC 14).

Uses a tiny random Qwen2-architecture model and a local tokenizer so no network or GPU
is needed. This exercises OUR code paths (validation -> split -> SFT config -> trainer ->
save -> artifact checks -> reload -> generate), not the real Qwen2.5-0.5B weights.
The real-model run is the Colab notebook.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from datasets import Dataset  # noqa: E402
from peft import PeftModel  # noqa: E402
from tokenizers import Tokenizer, models, pre_tokenizers, trainers  # noqa: E402
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM  # noqa: E402

from qwen_lora_ft.config import SYSTEM_PROMPT  # noqa: E402
from qwen_lora_ft.dataset import load_validated, split_dataset, smoke_slice  # noqa: E402
from qwen_lora_ft.export import assert_adapter_artifacts  # noqa: E402
from qwen_lora_ft.inference import generate  # noqa: E402
from qwen_lora_ft.training import (  # noqa: E402
    build_lora_config,
    build_sft_config,
    build_trainer,
    total_optimizer_steps,
)

QA = [
    ("What is Azure AI Foundry?", "A platform for building and operating AI apps and agents."),
    ("How do I deploy a model?", "Use the Azure AI deployment endpoint in your project."),
    ("What does Azure AI Search store?", "It stores indexed documents for retrieval."),
    ("Where do I see token usage?", "Check the metrics for your Azure OpenAI deployment."),
]


def make_tokenizer() -> PreTrainedTokenizerFast:
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    trainer = trainers.BpeTrainer(
        special_tokens=["<unk>", "<|im_start|>", "<|im_end|>", "<|endoftext|>"], vocab_size=500)
    corpus = [q + " " + a for q, a in QA] + [SYSTEM_PROMPT] * 4
    tok.train_from_iterator(corpus, trainer)
    t = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>",
                                pad_token="<|endoftext|>", eos_token="<|im_end|>",
                                additional_special_tokens=["<|im_start|>"])
    t.chat_template = (
        "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + "
        "message['content'] + '<|im_end|>' + '\n'}}{% endfor %}"
        "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}")
    return t


def main() -> None:
    work = Path(tempfile.mkdtemp(prefix="qwen-lora-smoke-"))
    print(f"[smoke] work dir: {work}")

    # 1. Data: write JSONL with one deliberately bad row, validate it.
    jsonl = work / "azure_qa.jsonl"
    lines = [json.dumps({"messages": [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": q}, {"role": "assistant", "content": a}]})
        for q, a in QA] * 5
    lines.append(json.dumps({"messages": [{"role": "user", "content": "orphan"}]}))
    jsonl.write_text("\n".join(lines) + "\n", encoding="utf-8")
    report = load_validated(jsonl)
    print(f"[smoke] validation: accepted={len(report.accepted)} rejected={len(report.rejected)}")
    for r in report.rejected:
        print(f"[smoke]   rejected line {r.line_no}: {r.reason}")
    assert len(report.accepted) == 20 and len(report.rejected) == 1

    ds = Dataset.from_list(smoke_slice(Dataset.from_list(report.accepted), 20).to_list())
    split = split_dataset(ds)
    train_n = len(split["train"])
    print(f"[smoke] split: train={train_n} eval={len(split['test'])}")

    # 2. Model + tokenizer (tiny random Qwen2 architecture, same module names).
    tokenizer = make_tokenizer()
    cfg = Qwen2Config(hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2,
                      vocab_size=len(tokenizer), max_position_embeddings=512)
    torch.manual_seed(0)
    model = Qwen2ForCausalLM(cfg)

    # 3. Train via our SFT config + trainer (smoke: max_steps=5, CPU, fp32).
    steps = min(5, total_optimizer_steps(train_n))
    args = build_sft_config(str(work / "out"), precision="fp16", smoke=True,
                            total_steps=5, use_cpu=True, fp16=False, bf16=False,
                            eval_strategy="no", save_strategy="no", max_length=256)
    trainer = build_trainer(model, tokenizer, args, split["train"], None, build_lora_config())
    result = trainer.train()
    loss = result.training_loss
    print(f"[smoke] train: steps={steps} training_loss={loss:.4f}")
    assert torch.isfinite(torch.tensor(loss)), "training loss is not finite"

    # 4. Save adapter (the deliverable) and check artifacts.
    adapter_dir = work / "adapter" / "final"
    trainer.save_model(str(adapter_dir))
    size = assert_adapter_artifacts(adapter_dir)
    print(f"[smoke] adapter artifacts OK; adapter_model.safetensors = {size} bytes")

    # 5. Reload base + adapter, generate.
    base = Qwen2ForCausalLM(cfg)
    tuned = PeftModel.from_pretrained(base, str(adapter_dir))
    tuned.eval()
    answer = generate(tuned, tokenizer, "What is Azure AI Foundry?", max_new_tokens=8)
    print(f"[smoke] generate returned {len(answer)} chars (random weights; content not meaningful)")
    assert isinstance(answer, str)
    print("[smoke] ALL OFFLINE SMOKE CHECKS PASSED")


if __name__ == "__main__":
    main()
