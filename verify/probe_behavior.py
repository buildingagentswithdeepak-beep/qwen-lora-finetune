"""Probe 2: Behavioral — full offline LoRA SFT loop on a tiny random Qwen2 model.
Proves: chat-template dataset -> SFTTrainer(peft_config) -> train -> save adapter
-> reload adapter with PeftModel -> merge_and_unload -> generate.
No network, no GPU required.
"""
import json, os, tempfile, warnings
warnings.simplefilter("always")

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM, AutoTokenizer, Qwen2TokenizerFast
from datasets import Dataset
from peft import LoraConfig, PeftModel, TaskType
from trl import SFTTrainer, SFTConfig

work = tempfile.mkdtemp(prefix="hermes-verify-sft-")

# --- tiny Qwen2-architecture model, random weights (same module names as Qwen2.5-0.5B) ---
cfg = Qwen2Config(hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                  num_attention_heads=4, num_key_value_heads=2, vocab_size=151936,
                  max_position_embeddings=512)
model = Qwen2ForCausalLM(cfg)
names = [n for n, _ in model.named_modules()]
proj = sorted({n.split(".")[-1] for n in names if n.endswith("proj")})
print("projection module names:", proj)

# --- tokenizer: build a tiny local one? Qwen tokenizer needs files. Try GPT2-style fallback:
# we avoid network by constructing from scratch is hard; instead use a trivial local tokenizer.
# Use tokenizers lib to build a minimal BPE? Simpler: check if hub reachable; else use a
# local word-level tokenizer wrapped in PreTrainedTokenizerFast.
from tokenizers import Tokenizer, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

tok = Tokenizer(models.BPE(unk_token="<unk>"))
tok.pre_tokenizer = pre_tokenizers.Whitespace()
trainer = trainers.BpeTrainer(special_tokens=["<unk>", "<|im_start|>", "<|im_end|>", "<|endoftext|>"], vocab_size=500)
corpus = ["What is Azure AI Foundry? It is a platform for building AI apps.",
          "How do I deploy a model? Use the Azure AI deployment endpoint."] * 10
tok.train_from_iterator(corpus, trainer)
tokenizer = PreTrainedTokenizerFast(
    tokenizer_object=tok, unk_token="<unk>", pad_token="<|endoftext|>",
    eos_token="<|im_end|>", additional_special_tokens=["<|im_start|>"])
tokenizer.chat_template = (
    "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}")

# --- dataset in conversational (messages) format, as the spec will specify ---
rows = [{"messages": [
    {"role": "system", "content": "You are an Azure AI assistant."},
    {"role": "user", "content": "What is Azure AI Foundry?"},
    {"role": "assistant", "content": "A platform for building AI apps."}]}] * 8
ds = Dataset.from_list(rows)

peft_cfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05,
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"],
                      bias="none", task_type=TaskType.CAUSAL_LM)

args = SFTConfig(output_dir=os.path.join(work, "out"), max_length=256,
                 per_device_train_batch_size=2, gradient_accumulation_steps=1,
                 num_train_epochs=1, max_steps=3, logging_steps=1,
                 report_to=[], completion_only_loss=False, use_cpu=True)

trainer_obj = SFTTrainer(model=model, args=args, train_dataset=ds,
                         processing_class=tokenizer, peft_config=peft_cfg)
res = trainer_obj.train()
print("train ran, final loss:", round(res.training_loss, 4))

# trainable params sanity
m = trainer_obj.model
tp = sum(p.numel() for p in m.parameters() if p.requires_grad)
ap = sum(p.numel() for p in m.parameters())
print(f"trainable params: {tp} / {ap} ({100*tp/ap:.2f}%)")

# --- save adapter only ---
adapter_dir = os.path.join(work, "adapter")
trainer_obj.save_model(adapter_dir)
files = sorted(os.listdir(adapter_dir))
print("adapter dir files:", files)
assert "adapter_model.safetensors" in files and "adapter_config.json" in files
sz = os.path.getsize(os.path.join(adapter_dir, "adapter_model.safetensors"))
print(f"adapter_model.safetensors size: {sz} bytes")

# --- reload base + adapter, merge, generate ---
base2 = Qwen2ForCausalLM(cfg)
loaded = PeftModel.from_pretrained(base2, adapter_dir)
print("PeftModel reload: OK; has merge_and_unload:", hasattr(loaded, "merge_and_unload"))
merged = loaded.merge_and_unload()
print("merge_and_unload: OK, type:", type(merged).__name__)

prompt = tokenizer.apply_chat_template(
    [{"role": "user", "content": "What is Azure AI Foundry?"}],
    tokenize=False, add_generation_prompt=True)
ids = tokenizer(prompt, return_tensors="pt")
out = merged.generate(**ids, max_new_tokens=8, do_sample=False)
print("generate: OK, new tokens:", out.shape[-1] - ids["input_ids"].shape[-1])
print("\nALL BEHAVIORAL CHECKS PASSED")
