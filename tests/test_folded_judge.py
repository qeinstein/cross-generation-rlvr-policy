"""Folding an adapter into the weights gives the same model as adding it, and the arm goes through the same questions, seeds and marks as other_family.py."""
import argparse
import sys
import types
from pathlib import Path

import pytest
import torch

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent.parent / "scripts")]
import folded_judge  # noqa: E402
from transformers import LlamaConfig, LlamaForCausalLM, MistralConfig, MistralForCausalLM  # noqa: E402

NS = argparse.Namespace


@pytest.mark.parametrize("Config, Model", [(LlamaConfig, LlamaForCausalLM), (MistralConfig, MistralForCausalLM)])
def test_fold(tmp_path, Config, Model):
    torch.manual_seed(0); size = dict(vocab_size=50, hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2); model = Model(Config(**size)).to(torch.bfloat16).eval()
    model.save_pretrained(tmp_path / "base", max_shard_size="8KB"); assert len(list((tmp_path / "base").glob("model*.safetensors"))) > 1
    state = {n: {"lora_A": torch.randn(1, m.in_features) / 4, "lora_B": torch.randn(m.out_features, 1) / 4} for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and n != "lm_head"}; assert len(state) == 14
    torch.save(state, tmp_path / "a.pt"); folded_judge.fold(NS(base=tmp_path / "base", adapter=tmp_path / "a.pt", out=tmp_path / "out")); x = torch.arange(20)[None]
    got = Model.from_pretrained(tmp_path / "out", dtype=torch.float16).float()(x).logits; model = model.float(); plain = model(x).logits
    with torch.no_grad():
        for n, v in state.items():
            model.get_submodule(n).weight += v["lora_B"].bfloat16().float() @ v["lora_A"].bfloat16().float()
    assert torch.allclose(got, model(x).logits, atol=1e-2) and (got - plain).abs().max() > 0.1
    torch.save(state | {"model.layers.9.mlp.up_proj": state["model.layers.0.mlp.up_proj"]}, tmp_path / "b.pt")
    with pytest.raises(AssertionError, match="1 adapter layers were not found"):
        folded_judge.fold(NS(base=tmp_path / "base", adapter=tmp_path / "b.pt", out=tmp_path / "out2"))


@pytest.mark.parametrize("cost, ok", [(0.3521, True), (0.60, False), (float("nan"), False)])
def test_judge(tmp_path, monkeypatch, cost, ok):
    from votes import load, save
    ps = [{"id": f"p{i}", "n": i, "prompt": f"Q{i}", "gold": str(i)} for i in range(40)]; save(tmp_path / "p.json", {"problems": ps, "check": [{"ids": [1, 5, 6, 7], "p_len": 2}]}); (tmp_path / "a.pt").write_bytes(b"x"); asked = []
    Obj = types.SimpleNamespace

    class Engine:
        def generate(self, prompts, params, lora_request=None):
            assert lora_request is None
            if isinstance(prompts[0], dict):
                return [Obj(prompt_logprobs=[None] + [{t: Obj(logprob=-cost)} for t in q["prompt_token_ids"][1:]]) for q in prompts]
            asked.extend(zip(prompts, params)); return [Obj(prompt_token_ids=[1, 9], outputs=[Obj(text=f"The answer is \\boxed{{{p[1:]}}}.", token_ids=[1, 2], finish_reason="stop")]) for p in prompts]
    monkeypatch.setitem(sys.modules, "vllm", Obj(SamplingParams=lambda **k: k)); import src.eval_harness.native_adapter as na; seen = {}
    monkeypatch.setattr(na, "build_llm", lambda *x, **k: seen.update(k, model=x[0], files=x[1]) or Engine())
    a = NS(folder="F", problems=tmp_path / "p.json", out=tmp_path, arm="B", host="llama", expect=0.352, made_from=tmp_path / "a.pt", sampled=True, cards=2)
    if not ok:
        with pytest.raises(SystemExit, match="WRONG MODEL"):
            folded_judge.judge(a)
        assert not asked; return
    folded_judge.judge(a); out = load(tmp_path / "judged_B.json.gz"); assert seen["files"] == {} and seen["dtype"] == "float16" and seen["tensor_parallel_size"] == 2
    assert [x["id"] for x in out] == [p["id"] for p in ps] and all(x["samples"][0]["right"] for x in out) and [k["seed"] for _, k in asked] == list(range(40)) and {(k["temperature"], k["top_p"], k["max_tokens"]) for _, k in asked} == {(1.0, 0.95, 2048)}
    folded_judge.judge(a); assert len(asked) == 40  # nothing is asked twice
