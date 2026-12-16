import torch
import pytest
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import Qwen2Config, Qwen2ForCausalLM

from qwen_lora_ft.inference import generate


class _Tok:
    eos_token_id = 3

    def convert_tokens_to_ids(self, _):
        return 3

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return " ".join(m["content"] for m in messages)

    def __call__(self, text, return_tensors=None, add_special_tokens=True):
        ids = torch.tensor([[5, 6, 7]])
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(str(int(i)) for i in ids)


@pytest.fixture
def tiny_model(tmp_path):
    torch.manual_seed(0)
    cfg = Qwen2Config(hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                      num_attention_heads=4, num_key_value_heads=2, vocab_size=100, eos_token_id=3)
    base = get_peft_model(Qwen2ForCausalLM(cfg), LoraConfig(
        r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM",
        init_lora_weights=False))
    for n, p in base.named_parameters():
        if "lora_B" in n:
            torch.nn.init.normal_(p, std=0.5)
    base.save_pretrained(tmp_path / "adapter")
    return cfg, tmp_path / "adapter"


def test_disable_adapter_gives_base_logits_distinct_from_tuned(tiny_model):
    # Regression for the cell-7 bug: base and tuned answers must come from different weights.
    cfg, adapter = tiny_model
    tuned = PeftModel.from_pretrained(Qwen2ForCausalLM(cfg), adapter).eval()
    ids = torch.tensor([[5, 6, 7]])
    with torch.no_grad():
        with tuned.disable_adapter():
            base_logits = tuned(ids).logits
        tuned_logits = tuned(ids).logits
    assert not torch.allclose(base_logits, tuned_logits)


def test_generate_stops_at_end_token_and_returns_only_new_text():
    # The untrained stub model emits token 3 (eos) at the first step -> empty answer, no run-on.
    class _StopNow:
        device = "cpu"

        def generate(self, input_ids, attention_mask, max_new_tokens, do_sample,
                     eos_token_id, pad_token_id):
            assert 3 in eos_token_id, "generation must stop on the chat end token"
            return torch.tensor([[5, 6, 7, 3]])

    assert generate(_StopNow(), _Tok(), "hi") == "3"
