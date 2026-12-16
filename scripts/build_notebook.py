"""Builds finetune_qwen_lora.ipynb (SPEC 3, cells 1-8). Source lines are kept as lists so no
escape sequences are embedded in generated code. Run: .venv\\Scripts\\python.exe scripts\\build_notebook.py"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def md(*lines):
    return {"cell_type": "markdown", "metadata": {}, "source": [l + "\n" for l in lines[:-1]] + [lines[-1]]}


def code(*lines):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": [l + "\n" for l in lines[:-1]] + [lines[-1]]}


cells = [
    md("# Qwen2.5-0.5B LoRA fine-tune: Azure AI Q&A",
       "Implements SPEC.md sections 3-9. Logic lives in the tested `qwen_lora_ft` package; cells orchestrate it. Upload the `qwen_lora_ft/` folder and `azure_qa.jsonl` to /content first."),
    code("# Cell 1 - Setup (SPEC 4.1). Keep Colab's preinstalled torch; do NOT reinstall it.",
         "!pip install -q \"transformers==5.23.0\" \"trl==1.18.1\" \"peft==0.22.0\" \"datasets==5.2.0\" \"accelerate==1.16.0\"",
         "import sys, os, torch",
         "# Uploads land in /content; make sure the package folder is importable from there.",
         "if not os.path.isfile('/content/qwen_lora_ft/__init__.py'):",
         "    raise FileNotFoundError('Upload the qwen_lora_ft/ folder to /content (not a subfolder)')",
         "sys.path.insert(0, '/content')",
         "from qwen_lora_ft.training import assert_pinned_versions, select_precision",
         "assert_pinned_versions()  # fail fast on drift (SPEC 13)",
         "assert torch.cuda.is_available(), 'No GPU: Runtime > Change runtime type > T4'",
         "PRECISION = select_precision(torch.cuda.get_device_capability()[0])",
         "print('GPU:', torch.cuda.get_device_name(0), '| precision:', PRECISION)"),
    code("# Cell 2 - Data (SPEC 4.2, 7): validate every row, print rejects, 90/10 split seed 42.",
         "from qwen_lora_ft.dataset import load_validated, split_dataset",
         "from datasets import Dataset",
         "from transformers import AutoTokenizer",
         "from qwen_lora_ft.config import MODEL_ID, MAX_LENGTH",
         "tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)",
         "def token_len(messages):",
         "    text = tokenizer.apply_chat_template(messages, tokenize=False)",
         "    return len(tokenizer(text, add_special_tokens=False)['input_ids'])",
         "report = load_validated('azure_qa.jsonl', token_counter=token_len)",
         "print(f'accepted={len(report.accepted)} rejected={len(report.rejected)}')",
         "for r in report.rejected:",
         "    print(f'  rejected line {r.line_no}: {r.reason}')",
         "split = split_dataset(Dataset.from_list(report.accepted))",
         "print(split)"),
    code("# Cell 3 - Model (SPEC 4.3). Assert Base repo ships a chat template (SPEC 9a).",
         "from transformers import AutoModelForCausalLM",
         "from qwen_lora_ft.training import require_chat_template",
         "import torch",
         "require_chat_template(tokenizer)",
         "dtype = torch.bfloat16 if PRECISION == 'bf16' else torch.float16",
         "model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype, device_map='auto')",
         "print('params:', sum(p.numel() for p in model.parameters()))"),
    code("# Cell 4 - LoRA (SPEC 4.4). Passed to trainer; do not call get_peft_model yourself.",
         "from qwen_lora_ft.training import build_lora_config",
         "peft_config = build_lora_config()",
         "print(peft_config)"),
    code("# Cell 5 - Train (SPEC 4.5). Set SMOKE_TEST=True for a 5-step pipeline check (SPEC 9).",
         "from qwen_lora_ft.training import build_sft_config, build_trainer, total_optimizer_steps",
         "from qwen_lora_ft.config import OUTPUT_DIR",
         "SMOKE_TEST = False",
         "if SMOKE_TEST:",
         "    split['train'] = split['train'].select(range(min(20, len(split['train']))))",
         "steps = total_optimizer_steps(len(split['train']))",
         "args = build_sft_config(f'/content/drive/MyDrive/{OUTPUT_DIR}', precision=PRECISION,",
         "                        smoke=SMOKE_TEST, total_steps=steps)",
         "trainer = build_trainer(model, tokenizer, args, split['train'], split['test'], peft_config)",
         "result = trainer.train()",
         "print('training_loss:', result.training_loss)"),
    code("# Cell 6 - Save adapter (SPEC 4.6) and check artifacts; print MEASURED size (SPEC 9b).",
         "from qwen_lora_ft.export import assert_adapter_artifacts, check_adapter_config_file",
         "from qwen_lora_ft.config import ADAPTER_SUBDIR",
         "adapter_dir = f'/content/drive/MyDrive/{OUTPUT_DIR}/{ADAPTER_SUBDIR}'",
         "trainer.save_model(adapter_dir)",
         "size = assert_adapter_artifacts(adapter_dir)",
         "print(f'adapter_model.safetensors measured: {size/1e6:.1f} MB')",
         "print('adapter_config diffs:', check_adapter_config_file(adapter_dir) or 'none')"),
    code("# Cell 7 - Eval (SPEC 4.7): fixed 5-question panel, base vs tuned side by side.",
         "from peft import PeftModel",
         "from qwen_lora_ft.inference import EVAL_PANEL, generate, render_comparison, assert_panel_disjoint",
         "train_questions = [m['content'] for ms in split['train']['messages'] for m in ms if m['role'] == 'user']",
         "assert_panel_disjoint(train_questions)",
         "model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype, device_map='auto')",
         "# PeftModel.from_pretrained injects LoRA layers into `model` IN PLACE, so one object serves both:",
         "# base answers use disable_adapter(); tuned answers use the adapter.",
         "tuned = PeftModel.from_pretrained(model, adapter_dir).eval()",
         "rows = []",
         "for q in EVAL_PANEL:",
         "    with tuned.disable_adapter():",
         "        base_ans = generate(tuned, tokenizer, q)",
         "    tuned_ans = generate(tuned, tokenizer, q)",
         "    rows.append((q, base_ans, tuned_ans))",
         "print(render_comparison(rows))",
         "print('eval_loss per epoch:', [l.get('eval_loss') for l in trainer.state.log_history if 'eval_loss' in l])"),
    code("# Cell 8 - Export (SPEC 4.6 optional): zip adapter. Merge only if a standalone model is needed.",
         "import shutil",
         "shutil.make_archive(f'/content/{OUTPUT_DIR}-adapter', 'zip', adapter_dir)",
         "print('zipped: /content/' + OUTPUT_DIR + '-adapter.zip')",
         "# merged = tuned.merge_and_unload(); merged.save_pretrained('/content/merged')  # ~1 GB, optional"),
]

nb = {
    "cells": cells,
    "metadata": {"accelerator": "GPU", "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                 "language_info": {"name": "python"}},
    "nbformat": 4,
    "nbformat_minor": 5,
}

out = ROOT / "finetune_qwen_lora.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print(out)
