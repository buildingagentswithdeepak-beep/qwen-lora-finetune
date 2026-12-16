# Technical Specification — Qwen2.5-0.5B LoRA Fine-Tuning App (Google Colab)

Version: 1.1 (2026-11-28) — review fixes: merge_and_unload mechanism corrected +
probe upgraded to hard asserts; log-key lists unified (§6/§12); toy-model 0.08%
scoped; adapter sizes reconciled as estimates; smoke test now asserts
tokenizer.chat_template is not None.
Status: Ready for implementation
Verified stack: torch 2.15.0 / transformers 5.23.0 / peft 0.22.0 / trl 1.18.1 / datasets 5.2.0 / accelerate 1.16.0
(every API cited below was introspected and behaviorally executed against these wheels — see §17 Appendix)

---

# 1. Problem Statement

What: Base LLMs (Qwen2.5-0.5B **Base**, not Instruct) have no chat behavior and no
knowledge alignment for a specific domain. We need a simple, reproducible pipeline that
teaches the base model to answer **Azure AI Q&A** in a chat format, runnable end-to-end
on a free Google Colab T4 GPU in under 30 minutes.

Who:
- ML engineers / developer-content audience learning LoRA SFT hands-on.
- Teams wanting a template for domain Q&A fine-tuning without owning GPU infra.

Non-goals: RLHF/DPO, multi-GPU, serving infra, quantized QLoRA (0.5B fits in fp16/bf16
on a T4 with room to spare — QLoRA adds complexity for zero benefit at this size).

---

# 2. Proposed Solution

A single, linear **Colab notebook** (`finetune_qwen_lora.ipynb`) implementing supervised
fine-tuning with LoRA adapters via TRL's `SFTTrainer`:

Key capabilities:
1. Load Qwen2.5-0.5B base model + tokenizer from Hugging Face Hub.
2. Load a custom Azure AI Q&A dataset (JSONL, conversational `messages` format).
3. Attach LoRA adapters (PEFT) to all attention + MLP projections.
4. Train with TRL `SFTTrainer` (chat-template tokenization, label building, truncation
   handled by TRL — verified pipeline stages: Tokenizing → Building labels → Truncating
   → Dropping fully-masked examples).
5. Produce the deliverable: a **fine-tuned LoRA adapter** (`adapter_model.safetensors`
   + `adapter_config.json`; estimated ~35 MB at the spec default r=16 across all 7
   projections, scaling roughly linearly with rank — attention-only r=8 lands near
   ~9 MB) — NOT a full model copy.
6. Evaluate before/after with side-by-side generations; optionally
   `merge_and_unload()` for a standalone merged model.

Why this stack (trade-offs):
- **LoRA over full FT**: well under 1% trainable params (0.08% measured at r=8 on the
  2-layer toy probe model; expect roughly 1–2% on the real 0.5B at r=16 across all 7
  projections — larger because real layers are deeper relative to the frozen base),
  fits T4 easily, adapter is portable/diffable. Trade-off: slightly lower
  ceiling than full FT — irrelevant for a small domain-adaptation task.
- **TRL SFTTrainer over raw HF Trainer**: chat-template handling, assistant/completion
  loss masking, and packing are built-in and verified; raw Trainer requires hand-rolled
  collators. Trade-off: one more dependency.
- **Base model (not Instruct)**: demonstrates SFT actually instilling chat behavior —
  pedagogically the point. Trade-off: needs the chat template applied explicitly
  (Qwen2.5 Base ships a usable ChatML template in `tokenizer_config.json`).

---

# 3. System Architecture

Style: **single-notebook linear pipeline** (deliberately NOT microservices — a
fine-tuning job is a batch DAG, and Colab is the runtime). Stages are isolated into
notebook sections that each read/write explicit artifacts, so any stage is re-runnable.

  [Cell 1: Setup]        pip install pinned deps, GPU check
        |
  [Cell 2: Data]         upload/generate azure_qa.jsonl -> datasets.Dataset
        |
  [Cell 3: Model]        AutoModelForCausalLM + AutoTokenizer (Qwen/Qwen2.5-0.5B)
        |
  [Cell 4: LoRA]         LoraConfig -> passed as peft_config to trainer
        |
  [Cell 5: Train]        SFTTrainer(SFTConfig).train()
        |
  [Cell 6: Save]         trainer.save_model() -> adapter dir (deliverable)
        |
  [Cell 7: Eval]         base-vs-tuned generation comparison
        |
  [Cell 8: Export]       zip adapter / push_to_hub / optional merge_and_unload

Layers:
- API layer: none (notebook). Optional thin `generate(question) -> answer` helper.
- Services: HF Hub (model download, optional adapter upload).
- Data layer: JSONL file in Colab storage or mounted Google Drive.
- Agent layer: not applicable.

---

# 4. Component Design

## 4.1 Environment bootstrap
- Purpose: pin exact versions; Colab's preinstalled torch/transformers drift weekly.
- Tech: pip.
- Command (first cell):
  `!pip install -q "transformers==5.23.0" "trl==1.18.1" "peft==0.22.0" "datasets==5.2.0" "accelerate==1.16.0"`
  (torch: use Colab's preinstalled CUDA build; do NOT reinstall torch on Colab.)
- Verify: `torch.cuda.is_available()` must be True; assert versions match pins.
- Pitfall: Colab may require "Restart runtime" after upgrading transformers.

## 4.2 Dataset module
- Purpose: produce a `datasets.Dataset` of Azure AI Q&A conversations.
- Format (conversational "messages" — TRL-native, verified end-to-end):
  one JSON object per line:
  {"messages": [
    {"role": "system", "content": "You are an expert Azure AI assistant."},
    {"role": "user", "content": "<question>"},
    {"role": "assistant", "content": "<answer>"}]}
- Load: `Dataset.from_json("azure_qa.jsonl")`, then
  `ds.train_test_split(test_size=0.1, seed=42)`.
- Size guidance: 100–1,000 examples. Below ~50, overfitting dominates; this is fine
  for demo purposes (memorization IS the visible effect).
- Loss-masking note (verified): with `messages` data and default `SFTConfig`, loss is
  computed on the full rendered conversation. `assistant_only_loss=True` exists but
  requires a chat template containing `{% generation %}` tags, which Qwen2.5's stock
  template does NOT have — do not enable it, it will error. Alternative if
  completion-only loss is desired: use `{"prompt": ..., "completion": ...}` format,
  where `completion_only_loss` defaults to True. For this app, full-sequence loss on
  short Q&A pairs is acceptable and simpler. (Spec default: messages format.)

## 4.3 Model loader
- Purpose: load base model + tokenizer.
- Code:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch
    model_id = "Qwen/Qwen2.5-0.5B"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map="auto")
- T4 note: T4 (Turing) has no native bf16 → use `torch.float16` on T4, bf16 on
  A100/L4. Detect: `torch.cuda.get_device_capability()[0] >= 8` → bf16.
- Memory envelope: 0.5B params ≈ 1 GB fp16 weights; with optimizer states on LoRA
  params only + activations, peak < 5 GB — comfortably inside T4's 16 GB.

## 4.4 LoRA configuration (PEFT)
- Verified module names on the Qwen2 architecture (introspected):
  q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj.
- Config:
    from peft import LoraConfig, TaskType
    peft_config = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules=["q_proj","k_proj","v_proj","o_proj",
                        "gate_proj","up_proj","down_proj"],
        bias="none", task_type=TaskType.CAUSAL_LM)
- Rationale: r=16/alpha=32 (alpha=2r) is the standard starting point; all-projection
  targeting outperforms attention-only for knowledge-injection tasks. Trade-off:
  larger adapter (estimated ~35 MB at r=16 for 0.5B; the smoke-test cell prints the
  actual file size) vs attention-only (~9 MB). These sizes are estimates, not
  measured — the probe ran on a toy model (§17).
- Pass `peft_config` directly to `SFTTrainer` (verified param) — do NOT call
  `get_peft_model()` yourself first; the trainer wraps the model.

## 4.5 Trainer (TRL SFT)
- VERIFIED API NOTES (these are the places guides get wrong):
  - Sequence cap is `max_length` — `max_seq_length` DOES NOT EXIST in SFTConfig
    1.18.x (verified absent).
  - Tokenizer is passed as `processing_class` — the `tokenizer` kwarg DOES NOT
    EXIST on SFTTrainer 1.18.x (verified absent).
- Config:
    from trl import SFTTrainer, SFTConfig
    args = SFTConfig(
        output_dir="qwen-azure-qa-lora",
        max_length=1024,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,      # effective batch 16
        num_train_epochs=3,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        logging_steps=5,
        eval_strategy="epoch",
        bf16=use_bf16, fp16=not use_bf16,
        gradient_checkpointing=True,
        report_to=[],                        # or ["tensorboard"]
        packing=False)
    trainer = SFTTrainer(
        model=model, args=args,
        train_dataset=split["train"], eval_dataset=split["test"],
        processing_class=tokenizer, peft_config=peft_config)
    trainer.train()
- LR rationale: 2e-4 is standard for LoRA (10–100x higher than full-FT LRs because
  only adapters move).
- packing=False: Q&A pairs are short and few; packing obscures per-example logs.
  Flip to True for >5k examples to cut step count.

## 4.6 Adapter export (the deliverable)
- `trainer.save_model("qwen-azure-qa-lora/final")` writes (verified file list):
  adapter_model.safetensors, adapter_config.json, tokenizer.json,
  tokenizer_config.json, chat_template.jinja, README.md, training_args.bin.
- Reload (verified):
    from peft import PeftModel
    base = AutoModelForCausalLM.from_pretrained(model_id, dtype=..., device_map="auto")
    tuned = PeftModel.from_pretrained(base, "qwen-azure-qa-lora/final")
- Optional merged export (verified): `merged = tuned.merge_and_unload()` returns a
  plain Qwen2ForCausalLM; `merged.save_pretrained(...)` → standalone ~1 GB model.
  Note: `merge_and_unload` is NOT defined on the PeftModel / PeftModelForCausalLM
  classes and is not a module-level peft symbol — it is provided dynamically on a
  loaded instance by the active tuner (`LoraModel`). Call it only on a loaded
  PeftModel instance; `hasattr(PeftModel, "merge_and_unload")` is False and that
  is expected (verified, §17).
- Optional: `tuned.push_to_hub("you/qwen2.5-0.5b-azure-qa-lora")`.

## 4.7 Evaluation cell
- Before/after qualitative comparison: render N held-out questions with
  `tokenizer.apply_chat_template([...], tokenize=False, add_generation_prompt=True)`,
  generate with both base and tuned models, print side-by-side.
- Quantitative: eval_loss per epoch from `eval_strategy="epoch"`.

---

# 5. Agent Design

Not applicable — batch training pipeline, no agents.

---

# 6. Data Flow

1. User uploads `azure_qa.jsonl` (or runs the seed-data cell that writes a starter
   set of Azure AI Q&A pairs).
2. `Dataset.from_json` loads it; 90/10 train/eval split, seed=42.
3. Base model + tokenizer downloaded from HF Hub (~1 GB, cached in runtime).
4. SFTTrainer internally (verified stage names): applies the chat template, tokenizes,
   builds labels, truncates to `max_length`, drops fully-masked rows.
5. Training loop: forward in fp16/bf16, backward updates ONLY LoRA matrices
   (~0.1–1% of params), gradient checkpointing trades compute for memory.
6. Per-epoch eval loss logged; step logs every 5 steps. Verified emitted keys:
   loss, grad_norm, learning_rate, entropy, mean_token_accuracy, num_tokens, epoch.
7. `save_model` writes adapter dir → user downloads zip / pushes to Hub / mounts
   Drive for persistence (Colab storage is ephemeral).
8. Eval cell reloads base + adapter, prints base-vs-tuned answers.

---

# 7. Data Model

No database. File artifacts:

azure_qa.jsonl        (input)  — schema per line:
  messages: list[{role: "system"|"user"|"assistant", content: str}]
  Constraints: exactly one system (optional), alternating user/assistant,
  final message MUST be assistant; content non-empty; rendered length should fit
  max_length=1024 tokens (longer rows get truncated, possibly losing the answer).

qwen-azure-qa-lora/final/   (output adapter)
  adapter_config.json       — LoRA hyperparams + base_model_name_or_path
  adapter_model.safetensors — A/B matrices (r=16, all 7 proj targets: est. ~35 MB;
                              estimate, not measured — see §4.4/§17)
  tokenizer files + chat_template.jinja (self-contained inference)

Vector embeddings: none (pure SFT, no RAG).

---

# 8. APIs Definition

No network APIs. Notebook-internal contract:

  load_dataset(path: str) -> DatasetDict          # train/test
  build_model(model_id: str) -> (model, tokenizer)
  train(model, tok, ds, peft_config, args) -> adapter_dir: str
  generate(model, tok, question: str, max_new_tokens=256) -> str

Sample generate round-trip:
  in : "What is Azure AI Foundry?"
  out: "Azure AI Foundry is Microsoft's unified platform for building,
        customizing, and operating AI apps and agents..." (from training data)

---

# 9. Deployment Architecture

- Runtime: Google Colab, GPU runtime (T4 free tier sufficient; L4/A100 on Pro).
- Environments: a notebook IS dev/stage/prod in one — but parameterize a
  `SMOKE_TEST = True` flag that sets `max_steps=5` + 20-example slice to validate
  the whole pipeline in <2 min before a full run. The smoke test MUST also:
  (a) `assert tokenizer.chat_template is not None` right after loading the real
  Qwen/Qwen2.5-0.5B tokenizer — the whole base-model pedagogy (§2) depends on the
  Base repo shipping a ChatML template, and historically some Qwen Base repos
  shipped one and some didn't; fail loud here, not mid-train. (If absent, set
  `tokenizer.chat_template` to the standard ChatML string — the one used in
  verify/probe_behavior.py — or pass `chat_template_path` in SFTConfig.)
  (b) print the actual `adapter_model.safetensors` size, replacing the §4.4
  estimate with a measured number.
- Persistence: mount Google Drive (`drive.mount`) and set output_dir under
  `/content/drive/MyDrive/...`, or push adapter to HF Hub. Anything left in
  `/content` dies with the runtime.
- No Docker/K8s — out of scope by design; the adapter artifact is what graduates
  to real serving (vLLM `--enable-lora`, or merged model behind TGI) later.

---

# 10. Scalability & Performance

- Expected wall time (T4, 300 examples, 3 epochs, effective batch 16): ~10–20 min.
- Throughput levers, in order: packing=True (fewer steps), batch size up to OOM
  then gradient_accumulation, max_length down to 512 if Q&A pairs are short.
- Known bottleneck: Colab free-tier disconnects — mitigate with max 3 epochs,
  Drive-mounted output_dir, and `save_strategy="epoch"` so a disconnect loses at
  most one epoch.
- Scaling the approach up: same notebook works for Qwen2.5-1.5B/3B on T4 by
  lowering batch size; 7B needs L4/A100 or QLoRA (explicitly out of scope v1).

---

# 11. Security Design

- Secrets: HF token only (needed for push_to_hub / gated models — Qwen2.5-0.5B is
  NOT gated, so read access needs no token). Store via Colab Secrets panel
  (`google.colab.userdata.get("HF_TOKEN")`), never inline in cells.
- Data: Azure AI Q&A content is public-docs-derived; still, treat the JSONL as
  potentially containing internal text — keep Hub pushes `private=True` by default.
- Supply chain: all deps pinned to exact verified versions; `safetensors` format
  (no pickle) for both base weights and adapter.

---

# 12. Observability

- Step logs: loss, grad_norm, learning_rate, entropy, mean_token_accuracy,
  num_tokens, epoch every `logging_steps=5` (verified emitted keys; identical
  list in §6 — note the key is `learning_rate`, not `lr`).
- Epoch logs: eval_loss via eval_strategy="epoch".
- Optional: report_to=["tensorboard"] + `%load_ext tensorboard` cell.
- Health signals to watch: train loss should drop visibly within the first epoch
  on a few-hundred-example set; grad_norm spikes >10 → lower LR;
  mean_token_accuracy rising toward 0.9+ → memorization (expected here).

---

# 13. Failure Handling & Resilience

| Failure                         | Handling                                              |
|---------------------------------|-------------------------------------------------------|
| CUDA OOM                        | halve batch size, double grad accumulation; 512 max_length |
| Colab disconnect mid-train      | save_strategy="epoch" + Drive output_dir; resume via trainer.train(resume_from_checkpoint=True) |
| bf16 on T4                      | capability check picks fp16 automatically (§4.3)      |
| Dataset row fully masked/too long | TRL drops it (verified stage); log count before/after |
| assistant_only_loss=True error  | documented as unsupported with Qwen2.5 template (§4.2) |
| HF Hub download flake           | retry cell; model is cached after first success        |
| Version drift on Colab          | first-cell assert on exact pinned versions, fail fast  |

---

# 14. Testing Strategy

- Smoke test (automated, the SMOKE_TEST flag): 20 rows, max_steps=5, assert
  (a) tokenizer.chat_template is not None (§9 — fail loud if the Base repo ships
  no template), (b) training_loss is finite, (c) adapter dir contains
  adapter_model.safetensors + adapter_config.json (and print its measured size),
  (d) PeftModel.from_pretrained + generate returns
  new tokens. Steps (b)–(d) are proven by verify/probe_behavior.py (CPU,
  offline, tiny random Qwen2-architecture model) — ran green on the pinned stack.
- Data validation cell: schema-check every JSONL row (roles, ordering, non-empty,
  token length) before training; print rejected rows.
- Qualitative eval: fixed 5-question held-out panel, base vs tuned, printed table.
- Regression: adapter_config.json diff against expected hyperparams.

---

# 15. Cost Optimization

- Free: T4 free tier covers the whole job. Colab Pro (~$10/mo) only if you need
  longer sessions or L4.
- Adapter-only artifact: ~35 MB stored/shipped vs ~1 GB merged — keep merged
  export optional.
- Don't reinstall torch (saves ~5 min + bandwidth per session).
- packing=True and shorter max_length are the cheapest speedups when the dataset grows.

---

# 16. Future Enhancements

1. QLoRA (bitsandbytes 0.50.x, nf4) to scale the same notebook to Qwen2.5-7B.
2. DPO/ORPO follow-up stage on preference pairs (TRL DPOTrainer).
3. Automated eval: LLM-as-judge scoring on the held-out panel.
4. Serving demo: vLLM with --enable-lora loading the adapter directly.
5. Gradio chat cell inside the notebook for interactive testing.
6. Dataset builder: scrape/curate Azure AI docs into Q&A pairs with an LLM.

---

# 17. Appendix — API Verification Evidence

Environment: clean uv venv, Python 3.11, pins above (CPU wheels; CUDA irrelevant to
API surface). Probes live in C:\Users\v-deegarg\qwen-lora-finetune\verify\
(probe_surface.py, probe_behavior.py) and both ran green on 2026-11-28.

Runtime-verified claims:
- SFTConfig HAS max_length / packing / dataset_text_field / completion_only_loss /
  assistant_only_loss / bf16 / fp16 / gradient_checkpointing / eval_strategy /
  chat_template_path. SFTConfig DOES NOT HAVE max_seq_length (common stale-guide
  kwarg — corrected).
- SFTTrainer HAS model/args/train_dataset/eval_dataset/processing_class/
  peft_config/formatting_func. DOES NOT HAVE tokenizer= (stale-guide kwarg — use
  processing_class).
- LoraConfig HAS r/lora_alpha/lora_dropout/target_modules/bias/task_type/
  use_rslora/modules_to_save.
- Qwen2 architecture projection modules are exactly q_proj,k_proj,v_proj,o_proj,
  gate_proj,up_proj,down_proj (introspected from Qwen2ForCausalLM).
- Behavioral run (tiny random Qwen2 model, offline): messages-format dataset →
  SFTTrainer(peft_config) → 3 steps trained (finite loss; 0.08% trainable params at
  r=8 — a TOY-MODEL number [2 layers, hidden=64], it does not characterize the real
  0.5B, where expect ~1–2% at r=16; adapter sizes in §2/§4.4/§7 are likewise
  estimates until the smoke-test cell prints the measured size) →
  save_model produced adapter_model.safetensors + adapter_config.json →
  PeftModel.from_pretrained reload OK → merge_and_unload() returned Qwen2ForCausalLM
  → generate produced 8 new tokens. Verified TRL pipeline stages: Tokenizing /
  Building labels / Truncating / Dropping fully masked examples.
- merge_and_unload mechanism (asserted in probe_surface.py, both directions):
  hasattr is False on the PeftModel and PeftModelForCausalLM CLASSES and it is not
  a top-level peft symbol; it is defined on the active tuner class
  (peft.tuners.lora.LoraModel) and therefore present dynamically on any LOADED
  LoRA PeftModel instance (hasattr True on instance — proven in both probes).
  Spec v1.0 misstated this as "instance method on the CAUSAL_LM subclass";
  corrected in v1.1, and the surface probe was upgraded from a passive print to
  hard asserts so a future peft release that changes this fails the probe loudly.

Not probe-verifiable here (verify on Colab before relying on them):
- Colab GPU runtime behavior, preinstalled torch CUDA build, session limits.
  Mitigation: first-cell version asserts + capability-based fp16/bf16 pick.
- Qwen/Qwen2.5-0.5B Hub repo contents (chat template presence) — behavior was
  proven against an equivalent ChatML template; the smoke-test cell re-proves it
  against the real tokenizer in the first minute of any Colab run via a hard
  `assert tokenizer.chat_template is not None` (§9/§14), with the §4.2 ChatML
  string / SFTConfig chat_template_path as the documented fallback if the Base
  repo ships none.
- PyPI latest at spec time was transformers 5.24.1 / trl 1.19.0; pins are one
  minor behind (5.23.0 / 1.18.1) because those were the versions installable and
  verified in this environment. The verified API surface is identical in intent;
  if you bump pins, re-run verify/probe_surface.py first.
