"""Probe 1: API surface introspection for the exact symbols the spec will cite."""
import inspect, sys

import torch, transformers, peft, trl, datasets, accelerate
print("torch", torch.__version__)
print("transformers", transformers.__version__)
print("peft", peft.__version__)
print("trl", trl.__version__)
print("datasets", datasets.__version__)
print("accelerate", accelerate.__version__)

from trl import SFTTrainer, SFTConfig
from peft import LoraConfig, get_peft_model, PeftModel, TaskType

print("\n-- SFTConfig params (subset) --")
sig = inspect.signature(SFTConfig.__init__)
keys = list(sig.parameters)
for k in ["max_length", "max_seq_length", "packing", "dataset_text_field",
          "completion_only_loss", "assistant_only_loss", "learning_rate",
          "per_device_train_batch_size", "gradient_accumulation_steps",
          "num_train_epochs", "bf16", "fp16", "output_dir", "report_to",
          "gradient_checkpointing", "logging_steps", "eval_strategy", "chat_template_path"]:
    print(f"  {k}: {'YES' if k in keys else 'NO'}")

print("\n-- SFTTrainer params --")
sig = inspect.signature(SFTTrainer.__init__)
for k in ["model", "args", "train_dataset", "eval_dataset", "processing_class",
          "tokenizer", "peft_config", "formatting_func"]:
    print(f"  {k}: {'YES' if k in sig.parameters else 'NO'}")

print("\n-- LoraConfig params --")
sig = inspect.signature(LoraConfig.__init__)
for k in ["r", "lora_alpha", "lora_dropout", "target_modules", "bias",
          "task_type", "use_rslora", "modules_to_save"]:
    print(f"  {k}: {'YES' if k in sig.parameters else 'NO'}")

print("\n-- misc symbols --")
from transformers import AutoModelForCausalLM, AutoTokenizer
print("  AutoModelForCausalLM: YES")
print("  AutoTokenizer: YES")
print("  PeftModel.from_pretrained:", hasattr(PeftModel, "from_pretrained"))

# merge_and_unload: NOT defined on PeftModel or PeftModelForCausalLM classes in
# peft 0.22.0 — it's provided dynamically by the active tuner (LoraModel) on a
# LOADED instance. Assert both halves of that claim.
import peft.peft_model as pm
assert not hasattr(pm.PeftModelForCausalLM, "merge_and_unload"), \
    "class-level merge_and_unload appeared; update spec §4.6/§17"
assert not hasattr(PeftModel, "merge_and_unload"), \
    "class-level merge_and_unload appeared on PeftModel; update spec §4.6/§17"
from peft.tuners.lora import LoraModel
assert hasattr(LoraModel, "merge_and_unload"), \
    "LoraModel lost merge_and_unload; spec claim broken"
# instance-level proof on a tiny model:
from transformers import Qwen2Config, Qwen2ForCausalLM
tiny = Qwen2ForCausalLM(Qwen2Config(hidden_size=32, intermediate_size=64,
                                    num_hidden_layers=1, num_attention_heads=2,
                                    num_key_value_heads=1, vocab_size=128,
                                    max_position_embeddings=64))
inst = get_peft_model(tiny, LoraConfig(r=4, target_modules=["q_proj"],
                                       task_type=TaskType.CAUSAL_LM))
assert hasattr(inst, "merge_and_unload"), "instance lacks merge_and_unload"
print("  merge_and_unload: absent on PeftModel/PeftModelForCausalLM classes,")
print("    present on LoraModel and on a live PeftModel instance: VERIFIED")
print("  TaskType.CAUSAL_LM:", TaskType.CAUSAL_LM)
