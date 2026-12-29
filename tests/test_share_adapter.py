"""The shared folder, loaded with the real PEFT, gives the same model as our own adapter file added to the weights."""
import json
import sys
from pathlib import Path

import pytest
import torch

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent.parent / "scripts")]
peft = pytest.importorskip("peft")
from share_adapter import share  # noqa: E402
from transformers import LlamaConfig, LlamaForCausalLM, MistralConfig, MistralForCausalLM  # noqa: E402


@pytest.mark.parametrize("Config, Model", [(LlamaConfig, LlamaForCausalLM), (MistralConfig, MistralForCausalLM)])
def test_same_model_with_peft(tmp_path, Config, Model):
    torch.manual_seed(0); size = dict(vocab_size=50, hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2); model = Model(Config(**size)).float().eval()
    names = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and n != "lm_head"]; assert len(names) == 14
    half = lambda *s: torch.randn(*s).to(torch.bfloat16).float() / 4  # numbers that half precision keeps exactly  # noqa: E731
    state = {n: {"lora_A": half(1, m.in_features), "lora_B": half(m.out_features, 1)} for n, m in model.named_modules() if n in names}; torch.save(state, tmp_path / "a.pt")
    x = torch.arange(20)[None]; plain = model(x).logits; out = share(tmp_path / "a.pt", "some/base", tmp_path / "out", "Numbers."); cfg = json.loads((out / "adapter_config.json").read_text()); assert cfg["base_model_name_or_path"] == "some/base" and "Numbers." in (out / "README.md").read_text()
    with_peft = peft.PeftModel.from_pretrained(model, str(out)).eval(); got = with_peft(x).logits; assert sum("lora_A" in n for n, _ in with_peft.named_parameters()) == 14
    own = Model(Config(**size)).float().eval(); own.load_state_dict(with_peft.unload().state_dict())
    with torch.no_grad():
        for n in names:
            own.get_submodule(n).weight += state[n]["lora_B"] @ state[n]["lora_A"]
    assert torch.allclose(got, own(x).logits, atol=1e-4) and (got - plain).abs().max() > 0.05
